# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for Forward-Backward marginals, OOF/K=5 60-temp calibration, PVTOPO05 (512 B) export & pure-NumPy parity."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from topo_train.constants import (
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    FEATURE_DIM_V5,
    NUM_CRF_STATES,
    NUM_CS_STATES,
    NUM_LATENT_CRF_STATES,
    NUM_STATE18_STATES,
    PVTOPO_ALIGN,
    PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    PVTOPO_HEADER_BYTES,
    PVTOPO_HEADER_CRC_END,
    PVTOPO_HEADER_CRC_OFFSET,
    PVTOPO_LEGACY_V1_MAGIC,
    PVTOPO_LEGACY_V4_MAGIC,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    PVTOPO_V5_CANONICAL_FLAGS,
    PVTOPO_VERSION_V5,
    PVTOPO_WEIGHT_DTYPE_F32,
    PVTOPO_WEIGHT_DTYPE_INT8_PER_CHANNEL,
    PVTSHD_V4_MAGIC,
    PVTSHD_V4_VERSION,
    STRUCT_3D_CHANNELS_V4,
    V5_FEATURE_CONFIG,
    ArchKind,
    CrfState,
    FeatureConfig,
    LabelSourceTier,
    LatentCrfState,
    LineageTax6,
    MembraneAssociationKind,
    ModalityRegime,
    PvtopoArchId,
    SubcellularCompartment,
    TopoProteinClass,
    V5SupervisionFlags,
    crc32c,
)
from topo_train.crf import CrfGrammar, PartialLabelCrf
from topo_train.ensemble import (
    CachedFoldEmissions,
    StreamingCalibrationAccumulator,
    _build_local_batches,
    evaluate_5fold_oof,
    evaluate_residue_calibration_on_caches,
    fit_temperature_on_oof_caches,
)
from topo_train.export_pvtopo import (
    MmapPvtopoModel,
    build_features_numpy,
    compute_member_stride_bytes,
    export_pvtopo_from_checkpoints,
    export_pvtopo_from_models,
    generate_golden_parity_fixture,
    numpy_infer_pvtopo,
    pytorch_infer_ensemble,
    verify_golden_parity_fixture_numpy,
)
from topo_train.models import TopoCrfModel, build_model


def _bruteforce_marginals(
    grammar: CrfGrammar,
    emissions: np.ndarray,
    start_s: np.ndarray,
    end_s: np.ndarray,
    trans_s: np.ndarray,
    temperature: float,
) -> tuple[np.ndarray, float]:
    """Exact enumeration over all legal paths of length L in float64."""
    seq_len, num_states = emissions.shape
    inv_t = 1.0 / float(temperature)
    e = emissions.astype(np.float64) * inv_t
    st = start_s.astype(np.float64) * inv_t
    en = end_s.astype(np.float64) * inv_t
    tr = trans_s.astype(np.float64) * inv_t

    path_scores: list[tuple[tuple[int, ...], float]] = []
    for path in itertools.product(range(num_states), repeat=seq_len):
        if not grammar.is_legal_path(list(path)):
            continue
        sc = float(st[path[0]] + e[0, path[0]])
        for t in range(1, seq_len):
            sc += float(tr[path[t - 1], path[t]] + e[t, path[t]])
        sc += float(en[path[-1]])
        path_scores.append((path, sc))

    max_sc = max(sc for _, sc in path_scores)
    weights = [math.exp(sc - max_sc) for _, sc in path_scores]
    z_shifted = sum(weights)
    log_z = max_sc + math.log(z_shifted)

    post = np.zeros((seq_len, num_states), dtype=np.float64)
    for (path, _), w in zip(path_scores, weights, strict=True):
        p = w / z_shifted
        for t, s in enumerate(path):
            post[t, s] += p
    return post, log_z


def _recompute_header_crc(raw: bytearray) -> None:
    hdr_crc = crc32c(
        raw[PVTOPO_HEADER_CRC_END:PVTOPO_HEADER_BYTES],
        init=crc32c(raw[0:PVTOPO_HEADER_CRC_OFFSET]),
    )
    struct.pack_into("<I", raw, PVTOPO_HEADER_CRC_OFFSET, hdr_crc)


def _recompute_payload_and_header_hashes(raw: bytearray) -> None:
    payload = memoryview(raw)[PVTOPO_HEADER_BYTES:]
    p_crc = crc32c(payload)
    p_sha = hashlib.sha256(payload).digest()
    struct.pack_into("<I", raw, 40, p_crc)
    raw[48:80] = p_sha
    _recompute_header_crc(raw)


def _make_seeded_a1(seed: int, grammar: CrfGrammar) -> TopoCrfModel:
    torch.manual_seed(seed)
    model = build_model(ArchKind.A1, grammar, dropout=0.0)
    with torch.no_grad():
        model.crf.start_scores.uniform_(-0.3, 0.3)
        model.crf.end_scores.uniform_(-0.3, 0.3)
        model.crf.transitions.uniform_(-0.2, 0.4)
    model.eval()
    return model


def _make_seeded_v5(
    seed: int,
    grammar: CrfGrammar,
    *,
    arch: ArchKind = ArchKind.A1_V2_LOC10,
    min_tm_duration_aa: int = PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    bigru_hidden: int = 0,
    use_aux_cleavage_head: bool = True,
    use_lupi_aux_heads: bool = True,
) -> TopoCrfModel:
    torch.manual_seed(seed)
    eff_bigru = bigru_hidden if arch is ArchKind.A1_V2_BIGRU_LOC10 else 0
    model = build_model(
        arch,
        grammar,
        in_channels=FEATURE_DIM_V5,
        dropout=0.0,
        use_multiscale_stem=True,
        use_aux_cleavage_head=use_aux_cleavage_head,
        use_lupi_aux_heads=use_lupi_aux_heads,
        min_tm_duration_aa=min_tm_duration_aa,
        bigru_hidden=eff_bigru,
        use_tax_crf_bias=True,
        use_loc10_head=True,
        loc_head_bottleneck=PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
    )
    with torch.no_grad():
        model.crf.start_scores.uniform_(-0.3, 0.3)
        model.crf.end_scores.uniform_(-0.3, 0.3)
        model.crf.transitions.uniform_(-0.2, 0.4)
        if model.crf.tax_crf_bias is not None:
            model.crf.tax_crf_bias.uniform_(-0.25, 0.25)
        for blk in model.backbone.blocks:  # type: ignore[union-attr]
            if blk.global_ctx is not None:
                blk.global_ctx.fc2.weight.uniform_(-0.25, 0.25)
                blk.global_ctx.fc2.bias.uniform_(-0.15, 0.15)
    model.eval()
    return model


def _save_v5_ckpt(
    path: Path,
    model: TopoCrfModel,
    *,
    val_fold: int,
    seed: int = 42,
    feature_config: FeatureConfig = V5_FEATURE_CONFIG,
) -> None:
    torch.save(
        {
            "arch": model.arch.value,
            "in_channels": model.in_channels,
            "feature_config": feature_config.to_dict(),
            "dilations": list(model.dilations),
            "use_multiscale_stem": model.use_multiscale_stem,
            "use_latent_cs_crf": model.use_latent_cs_crf,
            "use_aux_cleavage_head": model.use_aux_cleavage_head,
            "use_lupi_aux_heads": model.use_lupi_aux_heads,
            "min_tm_duration_aa": model.min_tm_duration_aa,
            "bigru_hidden": model.bigru_hidden,
            "use_tax_crf_bias": model.use_tax_crf_bias,
            "use_loc10_head": model.use_loc10_head,
            "loc_head_bottleneck": model.loc_head_bottleneck,
            "dropout": 0.0,
            "grammar": model.crf.grammar.to_manifest_dict(),
            "model_state_dict": model.state_dict(),
            "config": {
                "val_fold": val_fold,
                "seed": seed,
                "min_tm_duration_aa": model.min_tm_duration_aa,
            },
        },
        path,
    )


class TestStage3ExportAndCalibration(unittest.TestCase):
    def setUp(self) -> None:
        self.grammar = CrfGrammar.canonical()
        self.grammar23 = CrfGrammar.latent23()

    def test_forward_backward_marginals_exact_bruteforce_and_viterbi_invariance(self) -> None:
        torch.manual_seed(17)
        crf = PartialLabelCrf(self.grammar)
        with torch.no_grad():
            crf.start_scores.uniform_(-0.6, 0.6)
            crf.end_scores.uniform_(-0.5, 0.5)
            crf.transitions.uniform_(-0.4, 0.7)

        lengths = torch.tensor([1, 4, 5], dtype=torch.int64)
        emissions = torch.randn((3, 5, NUM_CRF_STATES), dtype=torch.float32) * 0.75
        base_viterbi = crf.viterbi_decode(emissions, lengths)

        start_np = crf.start_scores.detach().numpy()
        end_np = crf.end_scores.detach().numpy()
        trans_np = crf.transitions.detach().numpy()

        for temp in (0.5, 1.0, 2.5):
            post, log_z = crf.marginal_posteriors(emissions, lengths, temperature=temp)
            self.assertEqual(tuple(post.shape), (3, 5, NUM_CRF_STATES))
            self.assertEqual(tuple(log_z.shape), (3,))

            inv_t = 1.0 / temp
            scaled_crf = PartialLabelCrf(self.grammar)
            with torch.no_grad():
                scaled_crf.start_scores.copy_(crf.start_scores * inv_t)
                scaled_crf.end_scores.copy_(crf.end_scores * inv_t)
                scaled_crf.transitions.copy_(crf.transitions * inv_t)
            scaled_viterbi = scaled_crf.viterbi_decode(emissions * inv_t, lengths)
            self.assertEqual(scaled_viterbi, base_viterbi)

            for b, seq_len in enumerate((1, 4, 5)):
                ref_post, ref_lz = _bruteforce_marginals(
                    self.grammar,
                    emissions[b, :seq_len].numpy(),
                    start_np,
                    end_np,
                    trans_np,
                    temp,
                )
                got_post = post[b, :seq_len].numpy()
                got_lz = float(log_z[b].item())
                self.assertLess(abs(got_lz - ref_lz), 1.0e-5)
                self.assertLess(float(np.max(np.abs(got_post - ref_post))), 1.0e-5)
                row_sums = got_post.sum(axis=1)
                self.assertTrue(np.allclose(row_sums, 1.0, atol=1.0e-6))
                if seq_len < 5:
                    self.assertTrue(np.all(post[b, seq_len:].numpy() == 0.0))

        long_emit = torch.randn((1, 2048, NUM_CRF_STATES), dtype=torch.float32)
        long_lens = torch.tensor([2048], dtype=torch.int64)
        long_post, long_lz = crf.marginal_posteriors(long_emit, long_lens, temperature=1.4)
        self.assertTrue(bool(torch.isfinite(long_lz).all().item()))
        self.assertTrue(bool(torch.isfinite(long_post).all().item()))
        self.assertTrue(np.allclose(long_post[0].numpy().sum(axis=1), 1.0, atol=1.0e-6))

        with self.assertRaises(ValueError):
            crf.marginal_posteriors(torch.zeros((1, 0, NUM_CRF_STATES)), torch.tensor([0]))
        with self.assertRaises(ValueError):
            crf.marginal_posteriors(emissions, lengths, temperature=0.0)
        with self.assertRaises(ValueError):
            crf.marginal_posteriors(emissions, lengths, temperature=float("nan"))

    def test_oof_temperature_calibration_and_ece_brier_exact_math(self) -> None:
        acc = StreamingCalibrationAccumulator(num_classes=3, num_bins=15)
        probs = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.9, 0.05, 0.05],
                [0.05, 0.9, 0.05],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        targets = np.array([0, 1, 1, 0], dtype=np.int64)
        acc.update(probs, targets)
        res = acc.finalize()
        self.assertEqual(res.n_residues, 4)
        self.assertAlmostEqual(res.ece_15bin, 0.7 / 4.0, places=6)
        expected_brier = (0.015 + 1.715 + 0.015 + 0.0) / 4.0
        self.assertAlmostEqual(res.brier, expected_brier, places=6)

        m0 = _make_seeded_a1(21, self.grammar)
        m1 = _make_seeded_a1(22, self.grammar)
        rng = np.random.default_rng(99)

        def make_synthetic_caches(logit_scale: float) -> list[CachedFoldEmissions]:
            caches: list[CachedFoldEmissions] = []
            for f_idx in (0, 1):
                emits_list: list[np.ndarray] = []
                masks_list: list[np.ndarray] = []
                offsets = [0]
                lens: list[int] = []
                for s_i in range(6):
                    slen = 12
                    if s_i % 2 == 0:
                        true_states = [int(CrfState.INSIDE)] * slen
                        lmask = np.full((slen,), 1 << int(CrfState.INSIDE), dtype=np.uint16)
                        lmask[-1] = ALPHA_LOOP_MASK
                        lmask[5] = ALPHA_LOOP_MASK | ALPHA_TM_MASK
                    else:
                        true_states = [int(CrfState.SEC_SPI)] * 4 + [int(CrfState.OUTSIDE)] * 8
                        lmask = np.array([1 << st for st in true_states], dtype=np.uint16)

                    em = rng.normal(0.0, 0.35, size=(slen, NUM_CRF_STATES)).astype(np.float32)
                    confuse_seq = s_i >= 4
                    rival_states = (
                        [int(CrfState.SEC_SPI)] * 4 + [int(CrfState.OUTSIDE)] * 8
                        if s_i % 2 == 0
                        else [int(CrfState.INSIDE)] * slen
                    )
                    target_em_states = rival_states if confuse_seq else true_states
                    for t, st in enumerate(target_em_states):
                        em[t, st] += 1.6
                    em *= np.float32(logit_scale)
                    emits_list.append(em)
                    masks_list.append(lmask)
                    lens.append(slen)
                    offsets.append(offsets[-1] + slen)

                lens_arr = np.asarray(lens, dtype=np.int32)
                caches.append(
                    CachedFoldEmissions(
                        fold_idx=f_idx,
                        emit_slab=np.concatenate(emits_list, axis=0),
                        label_mask_slab=np.concatenate(masks_list, axis=0),
                        res_offsets=np.asarray(offsets, dtype=np.int64),
                        seq_lens=lens_arr,
                        eval_batches=_build_local_batches(lens_arr),
                    )
                )
            return caches

        over_caches = make_synthetic_caches(logit_scale=3.0)
        cal_over = fit_temperature_on_oof_caches([m0, m1], over_caches, regime_name="overconf")
        self.assertGreater(cal_over.temperature, 1.05)
        self.assertLessEqual(cal_over.temperature, 4.0)
        self.assertLess(cal_over.crf_nll_post_cal, cal_over.crf_nll_pre_t1)
        self.assertEqual(cal_over.exact_13state_pre.n_residues, 132)
        self.assertEqual(cal_over.superstate_9_pre.n_residues, 138)
        self.assertLess(cal_over.exact_13state_post.brier, cal_over.exact_13state_pre.brier)

        under_caches = make_synthetic_caches(logit_scale=0.35)
        cal_under = fit_temperature_on_oof_caches([m0, m1], under_caches, regime_name="underconf")
        self.assertLess(cal_under.temperature, 0.95)
        self.assertGreaterEqual(cal_under.temperature, 0.5)
        self.assertLess(cal_under.crf_nll_post_cal, cal_under.crf_nll_pre_t1)

        e13, s9 = evaluate_residue_calibration_on_caches([m0, m1], over_caches, cal_over.temperature)
        self.assertTrue(0.0 <= e13.ece_15bin <= 1.0 and 0.0 <= e13.brier <= 2.0)
        self.assertTrue(0.0 <= s9.ece_15bin <= 1.0 and 0.0 <= s9.brier <= 2.0)

    def test_pvtopo05_export_mmap_alignment_and_roundtrip_1_and_5_members(self) -> None:
        models = [_make_seeded_v5(100 + i, self.grammar23) for i in range(5)]
        with torch.no_grad():
            models[0].crf.transitions[
                int(LatentCrfState.ALPHA_TM_IN_TO_OUT), int(LatentCrfState.BETA_OMP_IN_TO_OUT)
            ] = 9.99

        temps = (1.25, 1.15, 1.35, 1.10)
        loc_temps = [[1.0 + 0.05 * c + 0.1 * r for c in range(10)] for r in range(4)]
        mem_temps = [[1.1 + 0.1 * c + 0.05 * r for c in range(4)] for r in range(4)]
        expected_stride = compute_member_stride_bytes(
            input_dim=FEATURE_DIM_V5,
            channels=128,
            stem_k1=3,
            stem_k2=9,
            kernel_size=7,
            num_blocks=6,
            expand_ratio=2,
            num_states=NUM_LATENT_CRF_STATES,
            global_ctx_block_mask=0x2A,
            global_ctx_bottleneck=16,
            bigru_hidden=0,
            loc_head_bottleneck=PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
        )
        self.assertEqual(expected_stride % PVTOPO_ALIGN, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "fold0.pvtopo"
            p5 = Path(tmpdir) / "ens5.pvtopo"
            meta1 = export_pvtopo_from_models(
                [models[0]],
                p1,
                temperatures_f32=temps,
                loc10_temperatures_f32=loc_temps,
                memassoc4_temperatures_f32=mem_temps,
            )
            meta5 = export_pvtopo_from_models(
                models,
                p5,
                temperatures_f32=temps,
                loc10_temperatures_f32=loc_temps,
                memassoc4_temperatures_f32=mem_temps,
            )

            self.assertEqual(meta1["magic"], "PVTOPO05")
            self.assertEqual(meta1["version"], PVTOPO_VERSION_V5)
            self.assertEqual(meta1["arch_id"], int(PvtopoArchId.A1_V2_LOC10))
            self.assertEqual(meta1["flags"], PVTOPO_V5_CANONICAL_FLAGS)
            self.assertEqual(meta1["weight_dtype"], PVTOPO_WEIGHT_DTYPE_F32)
            self.assertEqual(meta1["min_tm_duration_aa"], PVTOPO_DEFAULT_MIN_TM_DURATION_AA)
            self.assertEqual(meta1["global_ctx_block_mask"], 0x2A)
            self.assertEqual(meta1["global_ctx_bottleneck"], 16)
            self.assertEqual(meta1["loc_head_bottleneck"], PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK)
            self.assertEqual(meta1["bigru_hidden"], 0)
            self.assertEqual(meta1["file_bytes"], PVTOPO_HEADER_BYTES + expected_stride)
            self.assertEqual(meta5["file_bytes"], PVTOPO_HEADER_BYTES + 5 * expected_stride)

            for path, k_exp in ((p1, 1), (p5, 5)):
                with MmapPvtopoModel(path) as mm_model:
                    self.assertEqual(mm_model.header.num_members, k_exp)
                    self.assertEqual(len(mm_model.members), k_exp)
                    for idx, t_exp in enumerate(temps):
                        self.assertAlmostEqual(mm_model.header.crf_temperatures_f32[idx], t_exp, places=6)
                    for r in range(4):
                        for c in range(10):
                            self.assertAlmostEqual(
                                mm_model.header.loc10_temperatures_f32[r][c], loc_temps[r][c], places=6
                            )
                        for c in range(4):
                            self.assertAlmostEqual(
                                mm_model.header.memassoc4_temperatures_f32[r][c], mem_temps[r][c], places=6
                            )
                    for m in mm_model.members:
                        self.assertFalse(m.stem_k3_weight.flags.owndata)
                        self.assertFalse(m.stem_k9_weight.flags.owndata)
                        self.assertEqual(m.stem_k3_weight.shape, (3, 4, FEATURE_DIM_V5, 16))
                        self.assertEqual(m.stem_k9_weight.shape, (9, 4, FEATURE_DIM_V5, 16))
                        self.assertEqual(m.blocks[0].dwconv_weight.shape, (7, 128))
                        self.assertEqual(m.blocks[0].pw1_weight.shape, (16, 128, 16))
                        self.assertEqual(m.blocks[0].pw2_weight.shape, (8, 256, 16))
                        self.assertIsNone(m.blocks[0].global_ctx)
                        self.assertIsNotNone(m.blocks[1].global_ctx)
                        self.assertIsNone(m.gru)
                        self.assertEqual(m.head_weight.shape, (23, 128))
                        self.assertEqual(m.crf_transitions.shape, (23, 23))
                        self.assertEqual(m.crf_tax_bias.shape, (6, 23))
                        self.assertEqual(m.loc_head.attn_proj_weight.shape, (10, 128))
                        self.assertEqual(m.loc_head.loc_fc1_weight.shape, (24, 134))
                        self.assertEqual(m.loc_head.mem_fc2_weight.shape, (4, 24))
                        for name, off in m.tensor_offsets.items():
                            self.assertNotIn("aux_cleavage", name)
                            self.assertNotIn("lupi", name)
                            self.assertEqual(off % PVTOPO_ALIGN, 0, f"{name} offset {off} misaligned")
                        self.assertEqual(
                            float(
                                m.crf_transitions[
                                    int(LatentCrfState.ALPHA_TM_IN_TO_OUT),
                                    int(LatentCrfState.BETA_OMP_IN_TO_OUT),
                                ]
                            ),
                            0.0,
                        )

    def test_pvtopo05_fail_closed_header_and_payload_corruption_suite(self) -> None:
        model = _make_seeded_v5(55, self.grammar23)
        with tempfile.TemporaryDirectory() as tmpdir:
            good_path = Path(tmpdir) / "good.pvtopo"
            export_pvtopo_from_models([model], good_path, temperatures_f32=(1.1, 1.2, 1.3, 1.4))
            good_bytes = good_path.read_bytes()

            def expect_fail(label: str, mutated: bytes | bytearray) -> None:
                bad_path = Path(tmpdir) / f"bad_{label}.pvtopo"
                bad_path.write_bytes(mutated)
                with (
                    self.assertRaises(ValueError, msg=f"Corruption '{label}' should fail closed"),
                    MmapPvtopoModel(bad_path),
                ):
                    pass

            # 1. File < 512 B
            expect_fail("too_short", good_bytes[:300])
            # 2. Legacy PVTOPO01 and PVTOPO04 magics rejected fail-closed!
            for lbl, bad_magic in (
                ("legacy_pvtopo01_magic", PVTOPO_LEGACY_V1_MAGIC),
                ("legacy_pvtopo04_magic", PVTOPO_LEGACY_V4_MAGIC),
            ):
                b = bytearray(good_bytes)
                b[0:8] = bad_magic
                _recompute_header_crc(b)
                expect_fail(lbl, b)
            # 3. Bad magic
            b = bytearray(good_bytes)
            b[0:4] = b"XXXX"
            expect_fail("bad_magic", b)
            # 4. Unsupported version (!= 5)
            b = bytearray(good_bytes)
            struct.pack_into("<I", b, 8, 4)
            _recompute_header_crc(b)
            expect_fail("bad_version_4", b)
            # 5. Unsupported arch_id (A1=1, A1_V2=2, 99 all rejected)
            for lbl, aid in (("legacy_a1", 1), ("legacy_a1v2", 2), ("unknown_arch", 99)):
                b = bytearray(good_bytes)
                struct.pack_into("<I", b, 12, aid)
                _recompute_header_crc(b)
                expect_fail(lbl, b)
            # 6. Header CRC mismatch (offset 44..48)
            b = bytearray(good_bytes)
            b[44] ^= 0xFF
            expect_fail("bad_hdr_crc", b)
            # 7. Invalid flags (offset 424)
            b = bytearray(good_bytes)
            struct.pack_into("<I", b, 424, PVTOPO_V5_CANONICAL_FLAGS & ~1)
            _recompute_header_crc(b)
            expect_fail("missing_flag_bit", b)
            b = bytearray(good_bytes)
            struct.pack_into("<I", b, 424, PVTOPO_V5_CANONICAL_FLAGS | (1 << 20))
            _recompute_header_crc(b)
            expect_fail("unknown_flag_bit", b)
            # 8. Non-zero weight_dtype (offset 463)
            b = bytearray(good_bytes)
            b[463] = PVTOPO_WEIGHT_DTYPE_INT8_PER_CHANNEL
            _recompute_header_crc(b)
            expect_fail("nonzero_weight_dtype_int8", b)
            # 9. Non-zero reserved[48] bytes (offsets 464..512)
            b = bytearray(good_bytes)
            b[464] = 0x01
            _recompute_header_crc(b)
            expect_fail("nonzero_reserved_first", b)
            b = bytearray(good_bytes)
            b[511] = 0x80
            _recompute_header_crc(b)
            expect_fail("nonzero_reserved_last", b)
            # 10. member_stride_bytes mismatch (offset 32)
            b = bytearray(good_bytes)
            orig_stride = struct.unpack_from("<Q", b, 32)[0]
            struct.pack_into("<Q", b, 32, orig_stride + 64)
            _recompute_header_crc(b)
            expect_fail("bad_stride", b)
            # 11. channels not multiple of 32 (offset 446)
            b = bytearray(good_bytes)
            struct.pack_into("<H", b, 446, 112)
            _recompute_header_crc(b)
            expect_fail("bad_channels_mod32", b)
            # 12. bigru_hidden nonzero for A1V2Loc10 (offset 448)
            b = bytearray(good_bytes)
            struct.pack_into("<H", b, 448, 64)
            _recompute_header_crc(b)
            expect_fail("nonzero_bigru_for_conv_arch", b)
            # 13. Even stem_k1 / stem_k2 / kernel_size (offsets 454, 455, 456)
            for lbl, off in (("even_stem_k1", 454), ("even_stem_k2", 455), ("even_kernel", 456)):
                b = bytearray(good_bytes)
                b[off] = 6
                _recompute_header_crc(b)
                expect_fail(lbl, b)
            # 14. Out-of-range min_tm_duration_aa (offset 459: 0 or 33)
            for lbl, val in (("dmin_zero", 0), ("dmin_33", 33)):
                b = bytearray(good_bytes)
                b[459] = val
                _recompute_header_crc(b)
                expect_fail(lbl, b)
            # 15. Invalid global_ctx_block_mask / bottleneck / loc_head_bottleneck (offsets 460, 461, 462)
            b = bytearray(good_bytes)
            b[460] = 0x40
            _recompute_header_crc(b)
            expect_fail("bad_gctx_mask", b)
            b = bytearray(good_bytes)
            b[461] = 0
            _recompute_header_crc(b)
            expect_fail("zero_gctx_bottleneck", b)
            b = bytearray(good_bytes)
            b[462] = 0
            _recompute_header_crc(b)
            expect_fail("zero_loc_bottleneck", b)
            # 16. Non-zero inactive dilation tail (offset 428 + 6*2 = 440)
            b = bytearray(good_bytes)
            struct.pack_into("<H", b, 428 + 6 * 2, 64)
            _recompute_header_crc(b)
            expect_fail("bad_dilation_tail", b)
            # 17. Non-positive layer_norm_eps (offset 420)
            b = bytearray(good_bytes)
            struct.pack_into("<f", b, 420, 0.0)
            _recompute_header_crc(b)
            expect_fail("bad_ln_eps", b)
            # 18. Out-of-range CRF / LOC10 / MemAssoc4 temperatures (offsets 80, 96, 256)
            for lbl, off, bad_t in (
                ("crf_temp_low", 80, 0.1),
                ("crf_temp_high", 84, 5.0),
                ("loc10_temp_low", 96, 0.2),
                ("loc10_temp_nan", 120, float("nan")),
                ("memassoc4_temp_high", 256, 4.5),
            ):
                b = bytearray(good_bytes)
                struct.pack_into("<f", b, off, bad_t)
                _recompute_header_crc(b)
                expect_fail(lbl, b)
            # 19. Truncated payload & trailing byte
            expect_fail("trunc_payload", good_bytes[:-1])
            expect_fail("trailing_byte", good_bytes + b"\x00")
            # 20. Flipped payload byte -> payload CRC32C mismatch
            b = bytearray(good_bytes)
            b[PVTOPO_HEADER_BYTES + 12] ^= 0x01
            expect_fail("bad_payload_crc", b)
            # 21. Payload SHA-256 mismatch (offset 48)
            b = bytearray(good_bytes)
            b[48] ^= 0xFF
            _recompute_header_crc(b)
            expect_fail("bad_payload_sha256", b)
            # 22. Non-zero inter-tensor padding byte
            with MmapPvtopoModel(good_path) as m_good:
                hb_off = m_good.members[0].tensor_offsets["head.bias"]
            b = bytearray(good_bytes)
            b[hb_off + 95] = 0xAA
            _recompute_payload_and_header_hashes(b)
            expect_fail("nonzero_tensor_pad", b)
            # 23. NaN weight injected into payload
            b = bytearray(good_bytes)
            struct.pack_into("<f", b, PVTOPO_HEADER_BYTES, float("nan"))
            _recompute_payload_and_header_hashes(b)
            expect_fail("nan_weight", b)
            # 24. Legacy A1 rejected fail-closed by exporter
            m_legacy = _make_seeded_a1(9, self.grammar)
            with self.assertRaises(ValueError):
                export_pvtopo_from_models([m_legacy], Path(tmpdir) / "reject_a1.pvtopo")
            # 25. Mismatched FeatureConfig checkpoint rejected fail-closed
            bad_fc_ckpt = Path(tmpdir) / "bad_fc.pt"
            _save_v5_ckpt(
                bad_fc_ckpt,
                model,
                val_fold=0,
                feature_config=FeatureConfig(
                    use_slab_channels=False,
                    use_biophys_1d=True,
                    use_lineage_tax6=True,
                    use_continuous_neff=True,
                    use_pssm_profile_feats=False,
                    use_v5_motifs=False,
                ),
            )
            with self.assertRaises(ValueError):
                export_pvtopo_from_checkpoints([bad_fc_ckpt], Path(tmpdir) / "reject_fc.pvtopo")

    def test_pure_numpy_vs_pytorch_a1v2_loc10_and_bigru_parity_and_golden_fixture(self) -> None:
        models_conv = [_make_seeded_v5(200 + i, self.grammar23, min_tm_duration_aa=15) for i in range(5)]
        models_bigru = [
            _make_seeded_v5(
                250 + i,
                self.grammar23,
                arch=ArchKind.A1_V2_BIGRU_LOC10,
                bigru_hidden=64,
                min_tm_duration_aa=15,
            )
            for i in range(2)
        ]
        temps = (1.30, 1.15, 1.40, 1.05)
        loc_temps = [[1.0 + 0.03 * c + 0.08 * r for c in range(10)] for r in range(4)]
        mem_temps = [[1.05 + 0.07 * c + 0.04 * r for c in range(4)] for r in range(4)]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_paths: list[Path] = []
            for idx, m in enumerate(models_conv):
                cp = tmp / f"fold_{idx}.pt"
                _save_v5_ckpt(cp, m, val_fold=idx, seed=42 + idx)
                ckpt_paths.append(cp)

            p1 = tmp / "fold0.pvtopo"
            p5 = tmp / "ens5.pvtopo"
            p_gru = tmp / "bigru2.pvtopo"
            export_pvtopo_from_models(
                [models_conv[0]],
                p1,
                temperatures_f32=temps,
                loc10_temperatures_f32=loc_temps,
                memassoc4_temperatures_f32=mem_temps,
            )
            export_pvtopo_from_models(
                models_conv,
                p5,
                temperatures_f32=temps,
                loc10_temperatures_f32=loc_temps,
                memassoc4_temperatures_f32=mem_temps,
            )
            export_pvtopo_from_models(
                models_bigru,
                p_gru,
                temperatures_f32=temps,
                loc10_temperatures_f32=loc_temps,
                memassoc4_temperatures_f32=mem_temps,
            )

            rng = np.random.default_rng(777)
            with (
                MmapPvtopoModel(p1) as mm1,
                MmapPvtopoModel(p5) as mm5,
                MmapPvtopoModel(p_gru) as mm_gru,
            ):
                for regime_idx, (regime, seq_len, tax6, n_eff, nterm_mask) in enumerate(
                    (
                        (ModalityRegime.SEQ_1D_ONLY, 1, int(LineageTax6.UNKNOWN), 0.0, 0),
                        (ModalityRegime.SEQ_1D_MSA, 17, int(LineageTax6.BAC_GRAM_NEG), 7.5, 0),
                        (ModalityRegime.SEQ_1D_3D, 65, int(LineageTax6.EUK_PLASTID), 0.0, 20),
                        (ModalityRegime.SEQ_1D_MSA_3D, 128, int(LineageTax6.EUK_NON_PLASTID), 128.0, 0),
                    )
                ):
                    aa = rng.integers(0, 21, size=seq_len, dtype=np.uint8)
                    msa = rng.random((seq_len, 22), dtype=np.float32)
                    msa[:, 20] = 0.05
                    msa[:, 21] = 0.4
                    h_msa = np.ones((seq_len,), dtype=np.uint8)
                    s3d = rng.random((seq_len, 6), dtype=np.float32)
                    h_3d = np.ones((seq_len,), dtype=np.uint8)
                    s3d[:, 5] = h_3d.astype(np.float32)
                    feats = build_features_numpy(
                        aa,
                        msa,
                        h_msa,
                        s3d,
                        h_3d,
                        tax6,
                        n_eff=n_eff,
                        regime=regime,
                        adversarial_mask_nterm_3d_aa=nterm_mask,
                    )
                    self.assertEqual(feats.shape, (seq_len, FEATURE_DIM_V5))

                    for pt_models, mm_model in (
                        ([models_conv[0]], mm1),
                        (models_conv, mm5),
                        (models_bigru, mm_gru),
                    ):
                        pt_out = pytorch_infer_ensemble(
                            pt_models,
                            feats,
                            temperature=temps[regime_idx],
                            loc10_temperatures=loc_temps[regime_idx],
                            memassoc4_temperatures=mem_temps[regime_idx],
                            lineage_tax6=tax6,
                        )
                        np_out = numpy_infer_pvtopo(
                            mm_model, feats, regime_index=regime_idx, lineage_tax6=tax6
                        )
                        self.assertEqual(np_out.emissions_f32.shape, (seq_len, NUM_LATENT_CRF_STATES))
                        self.assertEqual(np_out.state_posteriors_f32.shape, (seq_len, NUM_CRF_STATES))
                        self.assertEqual(
                            np_out.state_posteriors_state18_f32.shape, (seq_len, NUM_STATE18_STATES)
                        )
                        self.assertEqual(np_out.cs_posteriors_f32.shape, (seq_len, NUM_CS_STATES))
                        self.assertEqual(np_out.loc10_probs_f32.shape, (PVTOPO_NUM_LOC_CLASSES,))
                        self.assertEqual(np_out.mem_assoc4_probs_f32.shape, (PVTOPO_NUM_MEM_ASSOC,))
                        self.assertLess(
                            float(np.max(np.abs(np_out.emissions_f32 - pt_out.emissions_f32))),
                            1.0e-4,
                        )
                        self.assertLess(abs(np_out.log_z - pt_out.log_z), 1.0e-4)
                        self.assertLess(
                            float(
                                np.max(
                                    np.abs(np_out.state_posteriors_f32 - pt_out.state_posteriors_f32)
                                )
                            ),
                            1.0e-4,
                        )
                        self.assertLess(
                            float(
                                np.max(
                                    np.abs(
                                        np_out.state_posteriors_state18_f32
                                        - pt_out.state_posteriors_state18_f32
                                    )
                                )
                            ),
                            1.0e-4,
                        )
                        self.assertLess(
                            float(
                                np.max(np.abs(np_out.cs_posteriors_f32 - pt_out.cs_posteriors_f32))
                            ),
                            1.0e-4,
                        )
                        self.assertLess(
                            float(
                                np.max(
                                    np.abs(np_out.class_posteriors_f32 - pt_out.class_posteriors_f32)
                                )
                            ),
                            1.0e-4,
                        )
                        self.assertLess(
                            float(np.max(np.abs(np_out.loc10_probs_f32 - pt_out.loc10_probs_f32))),
                            1.0e-4,
                        )
                        self.assertLess(
                            float(
                                np.max(
                                    np.abs(np_out.mem_assoc4_probs_f32 - pt_out.mem_assoc4_probs_f32)
                                )
                            ),
                            1.0e-4,
                        )
                        self.assertEqual(np_out.viterbi_path, pt_out.viterbi_path)
                        self.assertEqual(np_out.viterbi_path_state18, pt_out.viterbi_path_state18)
                        self.assertEqual(np_out.viterbi_path_latent23, pt_out.viterbi_path_latent23)
                        self.assertEqual(np_out.predicted_class, pt_out.predicted_class)
                        self.assertEqual(np_out.motif_spans, pt_out.motif_spans)
                        self.assertTrue(
                            np.allclose(np_out.state_posteriors_f32.sum(axis=1), 1.0, atol=1.0e-5)
                        )
                        self.assertTrue(
                            np.allclose(
                                np_out.state_posteriors_state18_f32.sum(axis=1), 1.0, atol=1.0e-5
                            )
                        )
                        self.assertAlmostEqual(float(np_out.class_posteriors_f32.sum()), 1.0, places=5)
                        if seq_len == 1:
                            self.assertEqual(
                                float(np_out.class_posteriors_f32[int(TopoProteinClass.ALPHA_TM)]),
                                0.0,
                            )

                with self.assertRaises(ValueError):
                    numpy_infer_pvtopo(
                        mm1, np.zeros((0, FEATURE_DIM_V5), dtype=np.float32), regime_index=0
                    )
                bad_feats = np.zeros((4, FEATURE_DIM_V5), dtype=np.float32)
                bad_feats[1, 3] = float("nan")
                with self.assertRaises(ValueError):
                    numpy_infer_pvtopo(mm1, bad_feats, regime_index=0)

            golden_json = tmp / "golden.json"
            summary = generate_golden_parity_fixture(
                fold_checkpoints=ckpt_paths,
                fold0_pvtopo_path=p1,
                ensemble_pvtopo_path=p5,
                out_json_path=golden_json,
                shards_dir=None,
            )
            self.assertEqual(summary["num_cases"], 8)
            self.assertTrue(summary["all_viterbi_exact"])
            self.assertTrue(summary["all_viterbi_state18_exact"])
            self.assertTrue(summary["all_motif_spans_exact"])
            self.assertLess(summary["fold0_max_abs_emissions"], 1.0e-4)
            self.assertLess(summary["ensemble_max_abs_emissions"], 1.0e-4)
            self.assertLess(summary["ensemble_max_abs_posteriors"], 1.0e-4)
            self.assertLess(summary["ensemble_max_abs_loc10_probs"], 1.0e-4)
            self.assertLess(summary["ensemble_max_abs_mem_assoc4_probs"], 1.0e-4)

            recheck = verify_golden_parity_fixture_numpy(
                fixture_path=golden_json,
                fold0_pvtopo_path=p1,
                ensemble_pvtopo_path=p5,
            )
            self.assertEqual(recheck["num_cases"], 8)
            fixture_obj = json.loads(golden_json.read_text(encoding="utf-8"))
            self.assertEqual(fixture_obj["format"], "PVTOPO05_GOLDEN_PARITY_V1")
            self.assertEqual(len(fixture_obj["cases"]), 8)

    def test_pvtshd04_oof_untouched_folds_1_to_4_k5_60temp_cal_and_pvtopo05_export(self) -> None:
        from topo_train.tests.test_dataset import _write_synthetic_shard_dir

        m_short_tm = np.full((48,), ALPHA_LOOP_MASK, dtype=np.uint16)
        m_short_tm[15:23] = ALPHA_TM_MASK  # 8-aa AlphaTM span (< D_min=15)

        specs: list[dict[str, object]] = []
        classes = [
            TopoProteinClass.GLOBULAR,
            TopoProteinClass.SEC_SPI,
            TopoProteinClass.ALPHA_TM,
            TopoProteinClass.MTP,
            TopoProteinClass.BETA_OMP,
        ]
        loc_masks = [
            1 << int(SubcellularCompartment.CYTOPLASM),
            1 << int(SubcellularCompartment.EXTRACELLULAR),
            1 << int(SubcellularCompartment.CELL_MEMBRANE),
            1 << int(SubcellularCompartment.MITOCHONDRION),
            1 << int(SubcellularCompartment.CELL_MEMBRANE),
        ]
        mem_masks = [
            1 << int(MembraneAssociationKind.SOLUBLE),
            1 << int(MembraneAssociationKind.SOLUBLE),
            1 << int(MembraneAssociationKind.TRANSMEMBRANE),
            1 << int(MembraneAssociationKind.SOLUBLE),
            1 << int(MembraneAssociationKind.TRANSMEMBRANE),
        ]
        for fold in range(5):
            for j, cls in enumerate(classes):
                idx = fold * len(classes) + j
                specs.append(
                    {
                        "acc": f"V5P{idx:05d}",
                        "seq_len": 48 if cls is TopoProteinClass.ALPHA_TM else (48 + j * 4),
                        "seq_hash64": 20_000 + idx,
                        "cluster_id": 2_000 + idx,
                        "cv_fold": fold,
                        "primary_class": int(cls),
                        "label_tier": int(LabelSourceTier.GOLD_269),
                        "lineage_tax6": int(LineageTax6.EUK_PLASTID),
                        "loc10_mask": loc_masks[j],
                        "mem_assoc4_mask": mem_masks[j],
                        "v5_supervision_flags": int(
                            V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                            | V5SupervisionFlags.HAS_LOC10_LABEL
                            | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                        ),
                        "label_masks": m_short_tm if cls is TopoProteinClass.ALPHA_TM else None,
                    }
                )

        cal_specs: list[dict[str, object]] = [
            {
                "acc": f"CAL{j:03d}",
                "seq_len": 52,
                "seq_hash64": 99_000 + j,
                "cluster_id": 9_900 + j,
                "cv_fold": 0,
                "primary_class": int(cls),
                "label_tier": int(LabelSourceTier.GOLD_269),
                "lineage_tax6": int(LineageTax6.EUK_PLASTID),
                "loc10_mask": loc_masks[j],
                "mem_assoc4_mask": mem_masks[j],
                "v5_supervision_flags": int(
                    V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                    | V5SupervisionFlags.HAS_LOC10_LABEL
                    | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                ),
            }
            for j, cls in enumerate(classes)
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shards_v4 = tmp / "shards_v4"
            cal_v4 = tmp / "cal_v4"
            _write_synthetic_shard_dir(
                shards_v4,
                specs,
                format_magic=PVTSHD_V4_MAGIC,
                format_version=PVTSHD_V4_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V4,
            )
            _write_synthetic_shard_dir(
                cal_v4,
                cal_specs,
                format_magic=PVTSHD_V4_MAGIC,
                format_version=PVTSHD_V4_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V4,
            )

            ckpts: list[Path] = []
            for f in range(5):
                m = _make_seeded_v5(300 + f, self.grammar23, min_tm_duration_aa=15)
                cp = tmp / f"v5_loc10_f{f}.pt"
                _save_v5_ckpt(cp, m, val_fold=f, seed=42 + f)
                ckpts.append(cp)

            oof_no_cal = evaluate_5fold_oof(
                ckpts, shards_v4, threads=1, verify_sha256=True, recompute_transitive_folds=False
            )
            self.assertEqual(oof_no_cal["arch"], ArchKind.A1_V2_LOC10.value)
            self.assertEqual(oof_no_cal["in_channels"], FEATURE_DIM_V5)
            self.assertEqual(len(oof_no_cal["temperatures_f32"]), 4)
            self.assertEqual(len(oof_no_cal["loc10_temperatures_f32"]), 4)
            self.assertEqual(len(oof_no_cal["loc10_temperatures_f32"][0]), 10)
            self.assertEqual(len(oof_no_cal["memassoc4_temperatures_f32"]), 4)
            self.assertEqual(len(oof_no_cal["memassoc4_temperatures_f32"][0]), 4)

            oof_with_cal = evaluate_5fold_oof(
                ckpts,
                shards_v4,
                cal_shards_dir=cal_v4,
                threads=1,
                verify_sha256=True,
                recompute_transitive_folds=False,
            )
            self.assertEqual(oof_with_cal["calibration_mode"], "heldout_k5_averaged_ensemble")

            p1 = tmp / "v5_fold0.pvtopo"
            p5 = tmp / "v5_5fold.pvtopo"
            golden = tmp / "v5_golden.json"
            raw_t = oof_with_cal["temperatures_f32"]
            temps: tuple[float, float, float, float] = (
                float(raw_t[0]),
                float(raw_t[1]),
                float(raw_t[2]),
                float(raw_t[3]),
            )
            export_pvtopo_from_checkpoints(
                [ckpts[0]],
                p1,
                temperatures_f32=temps,
                loc10_temperatures_f32=oof_with_cal["loc10_temperatures_f32"],
                memassoc4_temperatures_f32=oof_with_cal["memassoc4_temperatures_f32"],
            )
            export_pvtopo_from_checkpoints(
                ckpts,
                p5,
                temperatures_f32=temps,
                loc10_temperatures_f32=oof_with_cal["loc10_temperatures_f32"],
                memassoc4_temperatures_f32=oof_with_cal["memassoc4_temperatures_f32"],
            )
            parity = generate_golden_parity_fixture(
                fold_checkpoints=ckpts,
                fold0_pvtopo_path=p1,
                ensemble_pvtopo_path=p5,
                out_json_path=golden,
                shards_dir=shards_v4,
                verify_sha256=True,
            )
            self.assertEqual(parity["num_cases"], 8)
            self.assertTrue(parity["all_viterbi_exact"])
            self.assertTrue(parity["all_viterbi_state18_exact"])
            self.assertTrue(parity["all_motif_spans_exact"])
            self.assertLess(parity["ensemble_max_abs_emissions"], 1.0e-4)
            self.assertLess(parity["ensemble_max_abs_posteriors"], 1.0e-4)
            self.assertLess(parity["ensemble_max_abs_loc10_probs"], 1.0e-4)
            self.assertLess(parity["ensemble_max_abs_mem_assoc4_probs"], 1.0e-4)

    def test_export_pvtopo_pure_numpy_imports_zero_torch(self) -> None:
        m_conv = _make_seeded_v5(88, self.grammar23)
        m_gru = _make_seeded_v5(
            89, self.grammar23, arch=ArchKind.A1_V2_BIGRU_LOC10, bigru_hidden=64
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p_conv = Path(tmpdir) / "pure_np_conv.pvtopo"
            p_gru = Path(tmpdir) / "pure_np_gru.pvtopo"
            export_pvtopo_from_models([m_conv], p_conv, temperatures_f32=(1.1, 1.2, 1.3, 1.4))
            export_pvtopo_from_models([m_gru], p_gru, temperatures_f32=(1.1, 1.2, 1.3, 1.4))

            scripts_root = str(Path(__file__).resolve().parents[2])
            env = dict(os.environ)
            env["PYTHONPATH"] = scripts_root
            code = "\n".join(
                [
                    "import sys, numpy as np",
                    "from pathlib import Path",
                    "import topo_train.export_pvtopo as ep",
                    "from topo_train.constants import ModalityRegime, LineageTax6",
                    "assert 'torch' not in sys.modules, 'torch leaked into pure-NumPy verifier'",
                    "L = 24",
                    "aa = np.zeros(L, dtype=np.uint8)",
                    "msa = np.zeros((L, 22), dtype=np.float32)",
                    "hm = np.ones(L, dtype=np.uint8)",
                    "s3d = np.zeros((L, 6), dtype=np.float32)",
                    "h3 = np.ones(L, dtype=np.uint8)",
                    "s3d[:, 5] = 1.0",
                    "feats = ep.build_features_numpy(aa, msa, hm, s3d, h3, int(LineageTax6.EUK_NON_PLASTID), n_eff=16.0, regime=ModalityRegime.SEQ_1D_MSA_3D)",
                    "assert feats.shape == (L, 87)",
                    f"for path_s in ({str(p_conv)!r}, {str(p_gru)!r}):",
                    "    with ep.MmapPvtopoModel(Path(path_s)) as m:",
                    "        out = ep.numpy_infer_pvtopo(m, feats, regime_index=3)",
                    "    assert out.emissions_f32.shape == (L, 23)",
                    "    assert out.state_posteriors_f32.shape == (L, 13)",
                    "    assert out.state_posteriors_state18_f32.shape == (L, 18)",
                    "    assert out.cs_posteriors_f32.shape == (L, 5)",
                    "    assert out.class_posteriors_f32.shape == (8,)",
                    "    assert out.loc10_probs_f32.shape == (10,)",
                    "    assert out.mem_assoc4_probs_f32.shape == (4,)",
                    "assert 'torch' not in sys.modules, 'torch leaked during pure-NumPy inference'",
                ]
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
