# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for Stage 3 Forward-Backward marginals, OOF calibration, PVTOPO01 export & pure-NumPy parity."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from topo_train.constants import (
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    FEATURE_DIM,
    NUM_CRF_STATES,
    PVTOPO_ALIGN,
    PVTOPO_HEADER_BYTES,
    PVTOPO_VERSION_V1,
    PVTOPO_VERSION_V2,
    ArchKind,
    CoarseTaxonomy,
    CrfState,
    ModalityRegime,
    TopoProteinClass,
    crc32c,
)
from topo_train.crf import CrfGrammar, PartialLabelCrf
from topo_train.ensemble import (
    CachedFoldEmissions,
    StreamingCalibrationAccumulator,
    _build_local_batches,
    evaluate_residue_calibration_on_caches,
    fit_temperature_on_oof_caches,
)
from topo_train.export_pvtopo import (
    MmapPvtopoModel,
    PvtopoHeader,
    build_features_from_raw_numpy,
    compute_member_stride_bytes,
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
    hdr_crc = crc32c(raw[64:256], init=crc32c(raw[0:60]))
    struct.pack_into("<I", raw, 60, hdr_crc)


def _recompute_payload_and_header_hashes(raw: bytearray) -> None:
    payload = memoryview(raw)[PVTOPO_HEADER_BYTES:]
    p_crc = crc32c(payload)
    p_sha = hashlib.sha256(payload).digest()
    struct.pack_into("<I", raw, 56, p_crc)
    raw[64:96] = p_sha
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


class TestStage3ExportAndCalibration(unittest.TestCase):
    def setUp(self) -> None:
        self.grammar = CrfGrammar.canonical()

    def test_forward_backward_marginals_exact_bruteforce_and_viterbi_invariance(self) -> None:
        torch.manual_seed(17)
        crf = PartialLabelCrf(self.grammar)
        with torch.no_grad():
            crf.start_scores.uniform_(-0.6, 0.6)
            crf.end_scores.uniform_(-0.5, 0.5)
            crf.transitions.uniform_(-0.4, 0.7)

        # Padded batch with L = 1, 4, 5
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

            # Viterbi argmax invariance under uniform 1/T scaling.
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

        # Long chain L=2048 finite & normalized rows (exact to 1e-6 via direct masked softmax)
        long_emit = torch.randn((1, 2048, NUM_CRF_STATES), dtype=torch.float32)
        long_lens = torch.tensor([2048], dtype=torch.int64)
        long_post, long_lz = crf.marginal_posteriors(long_emit, long_lens, temperature=1.4)
        self.assertTrue(bool(torch.isfinite(long_lz).all().item()))
        self.assertTrue(bool(torch.isfinite(long_post).all().item()))
        self.assertTrue(np.allclose(long_post[0].numpy().sum(axis=1), 1.0, atol=1.0e-6))

        # Fail-closed edge cases
        with self.assertRaises(ValueError):
            crf.marginal_posteriors(torch.zeros((1, 0, NUM_CRF_STATES)), torch.tensor([0]))
        with self.assertRaises(ValueError):
            crf.marginal_posteriors(emissions, lengths, temperature=0.0)
        with self.assertRaises(ValueError):
            crf.marginal_posteriors(emissions, lengths, temperature=float("nan"))

    def test_oof_temperature_calibration_and_ece_brier_exact_math(self) -> None:
        # 1. Analytical check of 15-bin ECE & canonical Brier (1950) in [0, 2]
        acc = StreamingCalibrationAccumulator(num_classes=3, num_bins=15)
        probs = np.array(
            [
                [0.9, 0.05, 0.05],  # pred=0, true=0 (correct), conf=0.9 -> bin 13
                [0.9, 0.05, 0.05],  # pred=0, true=1 (wrong),   conf=0.9 -> bin 13
                [0.05, 0.9, 0.05],  # pred=1, true=1 (correct), conf=0.9 -> bin 13
                [1.0, 0.0, 0.0],    # pred=0, true=0 (correct), conf=1.0 -> bin 14
            ],
            dtype=np.float32,
        )
        targets = np.array([0, 1, 1, 0], dtype=np.int64)
        acc.update(probs, targets)
        res = acc.finalize()
        self.assertEqual(res.n_residues, 4)
        # Bin 13: 3 items, acc=2/3, conf=0.9 -> |2 - 2.7| / 4 = 0.175; Bin 14: |1 - 1| = 0
        self.assertAlmostEqual(res.ece_15bin, 0.7 / 4.0, places=6)
        # Brier (1950): [(0.01+0.0025+0.0025), (0.81+0.9025+0.0025), (0.0025+0.01+0.0025), 0] / 4
        expected_brier = (0.015 + 1.715 + 0.015 + 0.0) / 4.0
        self.assertAlmostEqual(res.brier, expected_brier, places=6)

        # 2. Multi-fold calibration: distinct per-fold CRFs, overconfident & underconfident regimes
        m0 = _make_seeded_a1(21, self.grammar)
        m1 = _make_seeded_a1(22, self.grammar)
        rng = np.random.default_rng(99)

        def make_synthetic_caches(logit_scale: float) -> list[CachedFoldEmissions]:
            caches: list[CachedFoldEmissions] = []
            for f_idx in (0, 1):
                # 6 sequences of length 12 each, with exact states + partial ALPHA_LOOP/ALPHA_TM + wildcards
                emits_list: list[np.ndarray] = []
                masks_list: list[np.ndarray] = []
                offsets = [0]
                lens: list[int] = []
                for s_i in range(6):
                    slen = 12
                    if s_i % 2 == 0:
                        # Legal Globular Inside sequence with noisy emissions
                        true_states = [int(CrfState.INSIDE)] * slen
                        lmask = np.full((slen,), 1 << int(CrfState.INSIDE), dtype=np.uint16)
                        # Make last residue a partial ALPHA_LOOP mask (belongs to superstate 0, not exact 13)
                        lmask[-1] = ALPHA_LOOP_MASK
                        # Make residue 5 a cross-superstate wildcard (excluded from both 13 and 9)
                        lmask[5] = ALPHA_LOOP_MASK | ALPHA_TM_MASK
                    else:
                        # Legal Sec/SPI -> Outside sequence
                        true_states = [int(CrfState.SEC_SPI)] * 4 + [int(CrfState.OUTSIDE)] * 8
                        lmask = np.array([1 << st for st in true_states], dtype=np.uint16)

                    em = rng.normal(0.0, 0.35, size=(slen, NUM_CRF_STATES)).astype(np.float32)
                    # Introduce sequence-level miscalibration (2 of 6 chains mimic the rival legal path).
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

        # Overconfident logits -> T* > 1.0 and strictly lower CRF NLL
        over_caches = make_synthetic_caches(logit_scale=3.0)
        cal_over = fit_temperature_on_oof_caches([m0, m1], over_caches, regime_name="overconf")
        self.assertGreater(cal_over.temperature, 1.05)
        self.assertLessEqual(cal_over.temperature, 4.0)
        self.assertLess(cal_over.crf_nll_post_cal, cal_over.crf_nll_pre_t1)
        # Verify wildcard exclusion: 6 seqs/fold * 2 folds -> 6 globular seqs each have 1 wildcard & 1 partial loop
        # Total residues = 144; exact_13 = 144 - 6 (partial) - 6 (wildcard) = 132; super_9 = 144 - 6 (wildcard) = 138
        self.assertEqual(cal_over.exact_13state_pre.n_residues, 132)
        self.assertEqual(cal_over.superstate_9_pre.n_residues, 138)
        self.assertLess(cal_over.exact_13state_post.brier, cal_over.exact_13state_pre.brier)

        # Underconfident logits -> T* < 1.0 and strictly lower CRF NLL
        under_caches = make_synthetic_caches(logit_scale=0.35)
        cal_under = fit_temperature_on_oof_caches([m0, m1], under_caches, regime_name="underconf")
        self.assertLess(cal_under.temperature, 0.95)
        self.assertGreaterEqual(cal_under.temperature, 0.5)
        self.assertLess(cal_under.crf_nll_post_cal, cal_under.crf_nll_pre_t1)

        # Sanity: evaluate_residue_calibration_on_caches returns finite values in bounds
        e13, s9 = evaluate_residue_calibration_on_caches([m0, m1], over_caches, cal_over.temperature)
        self.assertTrue(0.0 <= e13.ece_15bin <= 1.0 and 0.0 <= e13.brier <= 2.0)
        self.assertTrue(0.0 <= s9.ece_15bin <= 1.0 and 0.0 <= s9.brier <= 2.0)

    def test_pvtopo01_export_mmap_alignment_and_roundtrip_1_and_5_members(self) -> None:
        models = [_make_seeded_a1(100 + i, self.grammar) for i in range(5)]
        # Inject non-zero noise on an illegal transition to confirm export zeroes illegal entries.
        with torch.no_grad():
            models[0].crf.transitions[int(CrfState.ALPHA_TM_IN_TO_OUT), int(CrfState.BETA_OMP_IN_TO_OUT)] = 9.99

        temps = (1.25, 1.15, 1.35, 1.10)
        expected_stride = compute_member_stride_bytes(
            input_dim=FEATURE_DIM,
            channels=128,
            stem_kernel_size=5,
            kernel_size=7,
            num_blocks=6,
            expand_ratio=2,
            num_states=NUM_CRF_STATES,
        )
        self.assertEqual(expected_stride, 1_773_952)
        self.assertEqual(expected_stride % PVTOPO_ALIGN, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "fold0.pvtopo"
            p5 = Path(tmpdir) / "ens5.pvtopo"
            meta1 = export_pvtopo_from_models([models[0]], p1, temperatures_f32=temps)
            meta5 = export_pvtopo_from_models(models, p5, temperatures_f32=temps)

            self.assertEqual(meta1["file_bytes"], PVTOPO_HEADER_BYTES + expected_stride)
            self.assertEqual(meta1["file_bytes"], 1_774_208)
            self.assertEqual(meta5["file_bytes"], PVTOPO_HEADER_BYTES + 5 * expected_stride)
            self.assertEqual(meta5["file_bytes"], 8_870_016)

            for path, k_exp in ((p1, 1), (p5, 5)):
                with MmapPvtopoModel(path) as mm_model:
                    self.assertEqual(mm_model.header.num_members, k_exp)
                    self.assertEqual(len(mm_model.members), k_exp)
                    for idx, t_exp in enumerate(temps):
                        self.assertAlmostEqual(mm_model.header.temperatures_f32[idx], t_exp, places=6)
                    for m in mm_model.members:
                        # Zero-copy & exact BLIS/tap-first shapes + 64B offsets
                        self.assertFalse(m.stem_conv_weight.flags.owndata)
                        self.assertEqual(m.stem_conv_weight.shape, (5, 8, 59, 16))
                        self.assertEqual(m.blocks[0].dwconv_weight.shape, (7, 128))
                        self.assertEqual(m.blocks[0].pw1_weight.shape, (16, 128, 16))
                        self.assertEqual(m.blocks[0].pw2_weight.shape, (8, 256, 16))
                        self.assertEqual(m.head_weight.shape, (13, 128))
                        self.assertFalse(m.blocks[0].pw1_weight.flags.owndata)
                        self.assertFalse(m.crf_transitions.flags.owndata)
                        for name, off in m.tensor_offsets.items():
                            self.assertEqual(off % PVTOPO_ALIGN, 0, f"{name} offset {off} misaligned")
                        # Illegal transition entry zeroed on export
                        self.assertEqual(
                            float(
                                m.crf_transitions[
                                    int(CrfState.ALPHA_TM_IN_TO_OUT),
                                    int(CrfState.BETA_OMP_IN_TO_OUT),
                                ]
                            ),
                            0.0,
                        )

    def test_pvtopo01_fail_closed_corruption_suite(self) -> None:
        model = _make_seeded_a1(55, self.grammar)
        with tempfile.TemporaryDirectory() as tmpdir:
            good_path = Path(tmpdir) / "good.pvtopo"
            export_pvtopo_from_models([model], good_path, temperatures_f32=(1.1, 1.2, 1.3, 1.4))
            good_bytes = good_path.read_bytes()

            def expect_fail(label: str, mutated: bytes | bytearray) -> None:
                bad_path = Path(tmpdir) / f"bad_{label}.pvtopo"
                bad_path.write_bytes(mutated)
                with self.assertRaises(ValueError, msg=f"Corruption '{label}' should fail closed"), MmapPvtopoModel(bad_path):
                    pass

            # 1. File < 256 B
            expect_fail("too_short", good_bytes[:100])
            # 2. Bad magic
            b = bytearray(good_bytes)
            b[0:4] = b"XXXX"
            expect_fail("bad_magic", b)
            # 3. Unsupported version
            b = bytearray(good_bytes)
            struct.pack_into("<I", b, 8, 2)
            _recompute_header_crc(b)
            expect_fail("bad_version", b)
            # 4. Unsupported arch_id
            b = bytearray(good_bytes)
            struct.pack_into("<I", b, 12, 99)
            _recompute_header_crc(b)
            expect_fail("bad_arch", b)
            # 5. Header CRC mismatch
            b = bytearray(good_bytes)
            b[60] ^= 0xFF
            expect_fail("bad_hdr_crc", b)
            # 6. Non-zero flags (with valid header CRC)
            b = bytearray(good_bytes)
            struct.pack_into("<I", b, 156, 1)
            _recompute_header_crc(b)
            expect_fail("nonzero_flags", b)
            # 7. Non-zero reserved byte (with valid header CRC)
            b = bytearray(good_bytes)
            b[200] = 0x01
            _recompute_header_crc(b)
            expect_fail("nonzero_reserved", b)
            # 8. member_stride_bytes mismatch
            b = bytearray(good_bytes)
            struct.pack_into("<Q", b, 32, 1_773_952 + 64)
            _recompute_header_crc(b)
            expect_fail("bad_stride", b)
            # 9. channels not multiple of 16
            b = bytearray(good_bytes)
            struct.pack_into("<H", b, 114, 120)
            _recompute_header_crc(b)
            expect_fail("bad_channels", b)
            # 10. Even kernel_size
            b = bytearray(good_bytes)
            b[149] = 6
            _recompute_header_crc(b)
            expect_fail("even_kernel", b)
            # 11. Non-zero inactive dilation tail
            b = bytearray(good_bytes)
            struct.pack_into("<H", b, 96 + 6 * 2, 64)
            _recompute_header_crc(b)
            expect_fail("bad_dilation_tail", b)
            # 12. Non-positive layer_norm_eps
            b = bytearray(good_bytes)
            struct.pack_into("<f", b, 152, 0.0)
            _recompute_header_crc(b)
            expect_fail("bad_ln_eps", b)
            # 13. Out-of-range temperature
            b = bytearray(good_bytes)
            struct.pack_into("<f", b, 40, 0.1)
            _recompute_header_crc(b)
            expect_fail("bad_temp_low", b)
            b = bytearray(good_bytes)
            struct.pack_into("<f", b, 44, 5.0)
            _recompute_header_crc(b)
            expect_fail("bad_temp_high", b)
            # 14. Truncated payload & trailing byte
            expect_fail("trunc_payload", good_bytes[:-1])
            expect_fail("trailing_byte", good_bytes + b"\x00")
            # 15. Flipped payload byte -> payload CRC32C mismatch
            b = bytearray(good_bytes)
            b[PVTOPO_HEADER_BYTES + 12] ^= 0x01
            expect_fail("bad_payload_crc", b)
            # 16. Payload SHA-256 mismatch (valid payload CRC, bad SHA-256, valid header CRC)
            b = bytearray(good_bytes)
            b[64] ^= 0xFF
            _recompute_header_crc(b)
            expect_fail("bad_payload_sha256", b)
            # 17. Non-zero inter-tensor padding byte (head.bias ends at +52 B, pad bytes +52..+64)
            with MmapPvtopoModel(good_path) as m_good:
                hb_off = m_good.members[0].tensor_offsets["head.bias"]
            b = bytearray(good_bytes)
            b[hb_off + 55] = 0xAA
            _recompute_payload_and_header_hashes(b)
            expect_fail("nonzero_tensor_pad", b)
            # 18. NaN weight injected into payload (recomputed valid hashes)
            b = bytearray(good_bytes)
            struct.pack_into("<f", b, PVTOPO_HEADER_BYTES, float("nan"))
            _recompute_payload_and_header_hashes(b)
            expect_fail("nan_weight", b)

    def test_pure_numpy_vs_pytorch_parity_and_golden_fixture_1_and_5_members(self) -> None:
        models = [_make_seeded_a1(200 + i, self.grammar) for i in range(5)]
        temps = (1.30, 1.15, 1.40, 1.05)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ckpt_paths: list[Path] = []
            for idx, m in enumerate(models):
                cp = tmp / f"fold_{idx}.pt"
                torch.save(
                    {
                        "arch": ArchKind.A1.value,
                        "dropout": 0.0,
                        "grammar": self.grammar.to_manifest_dict(),
                        "model_state_dict": m.state_dict(),
                        "config": {"val_fold": idx, "seed": 42 + idx},
                    },
                    cp,
                )
                ckpt_paths.append(cp)

            p1 = tmp / "fold0.pvtopo"
            p5 = tmp / "ens5.pvtopo"
            export_pvtopo_from_models([models[0]], p1, temperatures_f32=temps)
            export_pvtopo_from_models(models, p5, temperatures_f32=temps)

            # Direct parity checks across L=1, L=17, L=128 and all 4 regimes
            rng = np.random.default_rng(777)
            with MmapPvtopoModel(p1) as mm1, MmapPvtopoModel(p5) as mm5:
                for regime_idx, (regime, seq_len, nterm_mask) in enumerate(
                    (
                        (ModalityRegime.SEQ_1D_ONLY, 1, 0),
                        (ModalityRegime.SEQ_1D_MSA, 17, 0),
                        (ModalityRegime.SEQ_1D_3D, 65, 20),
                        (ModalityRegime.SEQ_1D_MSA_3D, 128, 0),
                    )
                ):
                    aa = rng.integers(0, 21, size=seq_len, dtype=np.uint8)
                    msa = rng.random((seq_len, 22), dtype=np.float32)
                    h_msa = np.ones((seq_len,), dtype=np.uint8)
                    s3d = rng.random((seq_len, 6), dtype=np.float32)
                    h_3d = np.ones((seq_len,), dtype=np.uint8)
                    s3d[:, 5] = h_3d.astype(np.float32)
                    feats = build_features_from_raw_numpy(
                        aa,
                        msa,
                        h_msa,
                        s3d,
                        h_3d,
                        int(CoarseTaxonomy.EUK),
                        regime=regime,
                        adversarial_mask_nterm_3d_aa=nterm_mask,
                    )

                    for pt_models, mm_model in (([models[0]], mm1), (models, mm5)):
                        pt_out = pytorch_infer_ensemble(
                            pt_models, feats, temperature=temps[regime_idx]
                        )
                        np_out = numpy_infer_pvtopo(mm_model, feats, regime_index=regime_idx)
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
                        self.assertEqual(np_out.viterbi_path, pt_out.viterbi_path)
                        self.assertEqual(np_out.predicted_class, pt_out.predicted_class)

                # Fail-closed on L=0 or NaN input features
                with self.assertRaises(ValueError):
                    numpy_infer_pvtopo(mm1, np.zeros((0, FEATURE_DIM), dtype=np.float32), regime_index=0)
                bad_feats = np.zeros((4, FEATURE_DIM), dtype=np.float32)
                bad_feats[1, 3] = float("nan")
                with self.assertRaises(ValueError):
                    numpy_infer_pvtopo(mm1, bad_feats, regime_index=0)

            # End-to-end 8-case golden parity fixture generation & standalone pure-NumPy verifier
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
            self.assertLess(summary["fold0_max_abs_emissions"], 1.0e-4)
            self.assertLess(summary["ensemble_max_abs_emissions"], 1.0e-4)
            self.assertLess(summary["fold0_max_abs_posteriors"], 1.0e-4)
            self.assertLess(summary["ensemble_max_abs_posteriors"], 1.0e-4)

            # Verify re-loading JSON standalone works cleanly
            recheck = verify_golden_parity_fixture_numpy(
                fixture_path=golden_json,
                fold0_pvtopo_path=p1,
                ensemble_pvtopo_path=p5,
            )
            self.assertEqual(recheck["num_cases"], 8)
            fixture_obj = json.loads(golden_json.read_text(encoding="utf-8"))
            self.assertEqual(len(fixture_obj["cases"]), 8)

    def test_pvtshd02_oof_eval_and_pvtopo01_export_with_aux_head(self) -> None:
        from topo_train.constants import (
            FEATURE_DIM_V2,
            PVTSHD_V2_MAGIC,
            PVTSHD_V2_VERSION,
            STRUCT_3D_CHANNELS_V2,
            FeatureConfig,
            LabelSourceTier,
            TopoProteinClass,
        )
        from topo_train.ensemble import evaluate_5fold_oof
        from topo_train.export_pvtopo import export_pvtopo_from_checkpoints
        from topo_train.tests.test_dataset import _write_synthetic_shard_dir

        specs: list[dict[str, object]] = []
        classes = [
            TopoProteinClass.GLOBULAR,
            TopoProteinClass.SEC_SPI,
            TopoProteinClass.ALPHA_TM,
            TopoProteinClass.MTP,
            TopoProteinClass.BETA_OMP,
        ]
        for fold in range(5):
            for j, cls in enumerate(classes):
                idx = fold * len(classes) + j
                specs.append(
                    {
                        "acc": f"P{idx:05d}",
                        "seq_len": 48 + j * 4,
                        "seq_hash64": 1000 + idx,
                        "cluster_id": 100 + idx,
                        "cv_fold": fold,
                        "primary_class": int(cls),
                        "label_tier": int(LabelSourceTier.GOLD_269),
                    }
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shards_v2 = tmp / "shards_v2"
            _write_synthetic_shard_dir(
                shards_v2,
                specs,
                format_magic=PVTSHD_V2_MAGIC,
                format_version=PVTSHD_V2_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V2,
            )

            # 1. 59-ch A1 with training-only aux_cleavage_head on PVTSHD02 (10-ch) shards
            ckpts_59: list[Path] = []
            for f in range(5):
                torch.manual_seed(300 + f)
                m = build_model(
                    ArchKind.A1,
                    self.grammar,
                    in_channels=FEATURE_DIM,
                    dropout=0.0,
                    use_aux_cleavage_head=True,
                )
                m.eval()
                cp = tmp / f"v2_59_f{f}.pt"
                torch.save(
                    {
                        "arch": ArchKind.A1.value,
                        "in_channels": FEATURE_DIM,
                        "feature_config": FeatureConfig(
                            use_slab_channels=False, use_biophys_1d=False
                        ).to_dict(),
                        "use_aux_cleavage_head": True,
                        "dropout": 0.0,
                        "grammar": self.grammar.to_manifest_dict(),
                        "model_state_dict": m.state_dict(),
                        "config": {"val_fold": f, "seed": 42 + f},
                    },
                    cp,
                )
                ckpts_59.append(cp)

            oof_59 = evaluate_5fold_oof(
                ckpts_59, shards_v2, threads=1, verify_sha256=True, recompute_transitive_folds=True
            )
            self.assertEqual(oof_59["in_channels"], FEATURE_DIM)
            self.assertEqual(oof_59["total_proteins"], len(specs))
            self.assertIsNone(oof_59["diagnostic_no_slab_ch"])

            # Export PVTOPO01 + 8-case golden parity directly from PVTSHD02 shards + aux-head checkpoints
            p1 = tmp / "v2_fold0.pvtopo"
            p5 = tmp / "v2_5fold.pvtopo"
            golden = tmp / "v2_golden.json"
            raw_t = oof_59["temperatures_f32"]
            temps: tuple[float, float, float, float] = (
                float(raw_t[0]),
                float(raw_t[1]),
                float(raw_t[2]),
                float(raw_t[3]),
            )
            export_pvtopo_from_checkpoints([ckpts_59[0]], p1, temperatures_f32=temps)
            export_pvtopo_from_checkpoints(ckpts_59, p5, temperatures_f32=temps)
            parity = generate_golden_parity_fixture(
                fold_checkpoints=ckpts_59,
                fold0_pvtopo_path=p1,
                ensemble_pvtopo_path=p5,
                out_json_path=golden,
                shards_dir=shards_v2,
                verify_sha256=True,
            )
            self.assertEqual(parity["num_cases"], 8)
            self.assertTrue(parity["all_viterbi_exact"])
            self.assertLess(parity["ensemble_max_abs_emissions"], 1.0e-4)

            # 2. 63-ch A1 (slab channels enabled) on PVTSHD02 produces pooled diagnostic_no_slab_ch
            ckpts_63: list[Path] = []
            for f in range(5):
                torch.manual_seed(400 + f)
                m = build_model(ArchKind.A1, self.grammar, in_channels=FEATURE_DIM_V2, dropout=0.0)
                m.eval()
                cp = tmp / f"v2_63_f{f}.pt"
                torch.save(
                    {
                        "arch": ArchKind.A1.value,
                        "in_channels": FEATURE_DIM_V2,
                        "feature_config": FeatureConfig(
                            use_slab_channels=True, use_biophys_1d=False
                        ).to_dict(),
                        "dropout": 0.0,
                        "grammar": self.grammar.to_manifest_dict(),
                        "model_state_dict": m.state_dict(),
                        "config": {"val_fold": f, "seed": 42 + f},
                    },
                    cp,
                )
                ckpts_63.append(cp)

            oof_63 = evaluate_5fold_oof(
                ckpts_63, shards_v2, threads=1, verify_sha256=True, recompute_transitive_folds=True
            )
            self.assertEqual(oof_63["in_channels"], FEATURE_DIM_V2)
            self.assertIsNotNone(oof_63["diagnostic_no_slab_ch"])

            # 3. Cross-fold FeatureConfig mismatch fails closed
            with self.assertRaises(ValueError):
                evaluate_5fold_oof(
                    [ckpts_59[0], ckpts_63[1], ckpts_59[2], ckpts_59[3], ckpts_59[4]],
                    shards_v2,
                    threads=1,
                    verify_sha256=True,
                )

            # 4. A1-V2 (global_ctx) rejected fail-closed by PVTOPO01 exporter
            m_v2 = build_model(ArchKind.A1_V2, self.grammar, in_channels=FEATURE_DIM, dropout=0.0)
            with self.assertRaises(ValueError):
                export_pvtopo_from_models([m_v2], tmp / "reject_v2.pvtopo")

    def test_pvtopo_v2_d10_export_header_corruption_oof_calibration_and_parity(self) -> None:
        from topo_train.ensemble import evaluate_5fold_oof
        from topo_train.export_pvtopo import export_pvtopo_from_checkpoints
        from topo_train.tests.test_dataset import _write_synthetic_shard_dir

        # 1. Build 5 synthetic A1 checkpoints with min_tm_duration_aa=10 + shard with a <10 aa AlphaTM span!
        m_short_tm = np.full((32,), ALPHA_LOOP_MASK, dtype=np.uint16)
        m_short_tm[10:16] = ALPHA_TM_MASK  # 6-aa AlphaTM span (< D=10) to prove OOF NLL relaxation works!
        specs = [
            {
                "acc": f"D10P{i:02d}",
                "seq_len": 32,
                "seq_hash64": 88_000 + i,
                "cluster_id": 8_800 + i,
                "primary_class": TopoProteinClass.ALPHA_TM if i % 2 == 0 else TopoProteinClass.GLOBULAR,
                "label_masks": m_short_tm if i % 2 == 0 else None,
                "cv_fold": i % 5,
            }
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            shards_dir = tmp / "shards_d10"
            _write_synthetic_shard_dir(shards_dir, specs)

            ckpts_d10: list[Path] = []
            for f in range(5):
                torch.manual_seed(600 + f)
                m = build_model(
                    ArchKind.A1,
                    self.grammar,
                    in_channels=FEATURE_DIM,
                    dropout=0.0,
                    min_tm_duration_aa=10,
                )
                with torch.no_grad():
                    m.crf.start_scores.uniform_(-0.25, 0.25)
                    m.crf.end_scores.uniform_(-0.25, 0.25)
                    m.crf.transitions.uniform_(-0.2, 0.35)
                m.eval()
                cp = tmp / f"d10_f{f}.pt"
                torch.save(
                    {
                        "arch": ArchKind.A1.value,
                        "in_channels": FEATURE_DIM,
                        "min_tm_duration_aa": 10,
                        "dropout": 0.0,
                        "grammar": self.grammar.to_manifest_dict(),
                        "model_state_dict": m.state_dict(),
                        "config": {"val_fold": f, "seed": 42 + f, "min_tm_duration_aa": 10},
                    },
                    cp,
                )
                ckpts_d10.append(cp)

            # 2. OOF evaluation & temperature calibration succeeds cleanly with D=10 on <10 aa spans!
            oof = evaluate_5fold_oof(
                ckpts_d10, shards_dir, threads=1, verify_sha256=True, recompute_transitive_folds=True
            )
            self.assertEqual(oof["min_tm_duration_aa"], 10)
            raw_t2 = oof["temperatures_f32"]
            temps: tuple[float, float, float, float] = (
                float(raw_t2[0]),
                float(raw_t2[1]),
                float(raw_t2[2]),
                float(raw_t2[3]),
            )

            # 3. Cross-fold min_tm_duration_aa mismatch fails closed!
            m_d1 = build_model(ArchKind.A1, self.grammar, in_channels=FEATURE_DIM, dropout=0.0, min_tm_duration_aa=1)
            cp_d1 = tmp / "d1_f1.pt"
            torch.save(
                {
                    "arch": ArchKind.A1.value,
                    "in_channels": FEATURE_DIM,
                    "min_tm_duration_aa": 1,
                    "dropout": 0.0,
                    "grammar": self.grammar.to_manifest_dict(),
                    "model_state_dict": m_d1.state_dict(),
                    "config": {"val_fold": 1, "seed": 43, "min_tm_duration_aa": 1},
                },
                cp_d1,
            )
            with self.assertRaises(ValueError):
                evaluate_5fold_oof(
                    [ckpts_d10[0], cp_d1, ckpts_d10[2], ckpts_d10[3], ckpts_d10[4]],
                    shards_dir,
                    threads=1,
                )

            # 4. Export version=2 (.pvtopo v3, D=10) & verify PyTorch <-> Pure-NumPy parity (< 1e-4)
            p1 = tmp / "v2_d10_fold0.pvtopo"
            p5 = tmp / "v2_d10_5fold.pvtopo"
            golden = tmp / "v2_d10_golden.json"
            meta1 = export_pvtopo_from_checkpoints([ckpts_d10[0]], p1, temperatures_f32=temps)
            meta5 = export_pvtopo_from_checkpoints(ckpts_d10, p5, temperatures_f32=temps)
            self.assertEqual(meta1["version"], PVTOPO_VERSION_V2)
            self.assertEqual(meta1["min_tm_duration_aa"], 10)
            self.assertEqual(meta5["version"], PVTOPO_VERSION_V2)
            self.assertEqual(meta5["min_tm_duration_aa"], 10)

            parity = generate_golden_parity_fixture(
                fold_checkpoints=ckpts_d10,
                fold0_pvtopo_path=p1,
                ensemble_pvtopo_path=p5,
                out_json_path=golden,
                shards_dir=None,
            )
            self.assertEqual(parity["num_cases"], 8)
            self.assertTrue(parity["all_viterbi_exact"])
            self.assertLess(parity["fold0_max_abs_emissions"], 1.0e-4)
            self.assertLess(parity["ensemble_max_abs_posteriors"], 1.0e-4)
            # Confirm L=1 case in golden fixture has exact simplex class_posteriors and P(AlphaTM)=0
            golden_data = json.loads(golden.read_text(encoding="utf-8"))
            l1_cases = [c for c in golden_data["cases"] if c["seq_len"] == 1]
            self.assertEqual(len(l1_cases), 1)
            l1_cls = l1_cases[0]["ensemble_5fold_ref"]["class_posteriors"]
            self.assertAlmostEqual(sum(l1_cls), 1.0, places=5)
            self.assertEqual(l1_cls[int(TopoProteinClass.ALPHA_TM)], 0.0)

            # 5. Header corruption checks for version=1 and version=2 byte 160 & reserved[95]
            raw_v2 = bytearray(p1.read_bytes())
            # 5a. v2 with byte[160] = 0 -> fail closed
            bad_zero = bytearray(raw_v2)
            bad_zero[160] = 0
            _recompute_header_crc(bad_zero)
            with self.assertRaises(ValueError):
                PvtopoHeader.from_bytes(bad_zero)
            # 5b. v2 with byte[160] = 33 (> 32) -> fail closed
            bad_hi = bytearray(raw_v2)
            bad_hi[160] = 33
            _recompute_header_crc(bad_hi)
            with self.assertRaises(ValueError):
                PvtopoHeader.from_bytes(bad_hi)
            # 5c. v2 with reserved[95] non-zero -> fail closed
            bad_res = bytearray(raw_v2)
            bad_res[161] = 1
            _recompute_header_crc(bad_res)
            with self.assertRaises(ValueError):
                PvtopoHeader.from_bytes(bad_res)
            # 5d. v1 with byte[160] != 0 -> fail closed
            p_v1 = tmp / "v1_d1.pvtopo"
            export_pvtopo_from_models([m_d1], p_v1, temperatures_f32=temps)
            raw_v1 = bytearray(p_v1.read_bytes())
            self.assertEqual(PvtopoHeader.from_bytes(raw_v1).version, PVTOPO_VERSION_V1)
            raw_v1[160] = 10
            _recompute_header_crc(raw_v1)
            with self.assertRaises(ValueError):
                PvtopoHeader.from_bytes(raw_v1)

    def test_export_pvtopo_pure_numpy_imports_zero_torch(self) -> None:
        import os
        import subprocess
        import sys

        scripts_root = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        env["PYTHONPATH"] = scripts_root
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, topo_train.export_pvtopo as ep; "
                "assert 'torch' not in sys.modules, 'torch leaked into pure-NumPy verifier'",
            ],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
