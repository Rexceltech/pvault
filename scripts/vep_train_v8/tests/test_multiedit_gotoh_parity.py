# SPDX-License-Identifier: AGPL-3.0-or-later
"""Golden parity & Potts algebra tests for banded Gotoh multi-edit `UnifiedMdi` scoring (`INV-V83-MULTIEDIT-GOTOH-1`)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from ..constants import AA_ALPHABET, NUM_AA_CHANNELS, FusionMode, StructureModality
from ..physics.fusion import (
    EvoInferOutput,
    FusedTowerOutput,
    Struct3dInferOutput,
    fuse_pvvep08_towers_numpy,
)
from ..physics.indel_hmm import (
    durbin_del_emit_log_odds_nats_numpy,
    score_fused_indel_edit_unified_mdi_nats_numpy,
    score_tower_deletion_span_sqrtw_nats_numpy,
)
from ..physics.multiedit_gotoh import (
    decompose_sequence_edits_gotoh_numpy,
    score_fused_sequence_edit_unified_mdi_nats_numpy,
)


def build_multiedit_golden_fixture() -> tuple[np.ndarray, str, Struct3dInferOutput, EvoInferOutput, FusedTowerOutput]:
    """Deterministic `L = 72` dual-tower + Hopfield fixture mirrored verbatim in Rust `pvvep08_golden_parity.rs`."""
    seq_len = 72
    k = 4
    rank = 2
    wt_aa = np.array([(i * 7 + (i // 5) * 3 + 13) % NUM_AA_CHANNELS for i in range(seq_len)], dtype=np.int64)
    wt_str = "".join(AA_ALPHABET[int(a)] for a in wt_aa)
    assert wt_str[0] == "Q"

    nbr = np.zeros((seq_len, k), dtype=np.int32)
    emask = np.zeros((seq_len, k), dtype=np.bool_)
    for i in range(seq_len):
        if i > 0:
            nbr[i, 0], emask[i, 0] = i - 1, True
        if i + 1 < seq_len:
            nbr[i, 1], emask[i, 1] = i + 1, True
        if i < 30:
            nbr[i, 2], emask[i, 2] = i + 30, True
        elif i < 60:
            nbr[i, 2], emask[i, 2] = i - 30, True
        if i < 15:
            nbr[i, 3], emask[i, 3] = i + 15, True
        elif i < 30:
            nbr[i, 3], emask[i, 3] = i - 15, True
        elif i < 45:
            nbr[i, 3], emask[i, 3] = i + 15, True
        elif i < 60:
            nbr[i, 3], emask[i, 3] = i - 15, True

    h3 = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32)
    he = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32)
    hmm3 = np.zeros((seq_len, 4), dtype=np.float32)
    hmme = np.zeros((seq_len, 4), dtype=np.float32)
    ins3 = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32)
    inse = np.zeros((seq_len, NUM_AA_CHANNELS), dtype=np.float32)
    for i in range(seq_len):
        for a in range(NUM_AA_CHANNELS):
            h3[i, a] = np.float32(((i * 17 + a * 31) % 23) * 0.05 - 0.55)
            he[i, a] = np.float32(((i * 13 + a * 29 + 7) % 19) * 0.06 - 0.54)
            ins3[i, a] = np.float32(((i * 11 + a * 7) % 17) * 0.04 - 0.32)
            inse[i, a] = np.float32(((i * 5 + a * 13 + 3) % 17) * 0.04 - 0.30)
        h3[i, int(wt_aa[i])] += np.float32(1.4)
        he[i, int(wt_aa[i])] += np.float32(1.6)
        hmm3[i] = np.array([-3.2 + 0.01 * (i % 7), -0.6, -3.5 + 0.01 * (i % 5), -0.8], dtype=np.float32)
        hmme[i] = np.array([-3.0 + 0.01 * (i % 5), -0.5, -3.3 + 0.01 * (i % 7), -0.7], dtype=np.float32)

    j3 = np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)
    je = np.zeros((seq_len, k, NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float32)
    for i in range(seq_len):
        for s in range(k):
            if not emask[i, s]:
                continue
            j = int(nbr[i, s])
            for a in range(NUM_AA_CHANNELS):
                for b in range(NUM_AA_CHANNELS):
                    p1, a1, p2, a2 = (i, a, j, b) if i < j else (j, b, i, a)
                    j3[i, s, a, b] = np.float32((((p1 * 13 + p2 * 7 + a1 * 5 + a2 * 3) % 19) - 9) * 0.025)
                    je[i, s, a, b] = np.float32((((p1 * 11 + p2 * 17 + a1 * 3 + a2 * 7 + 5) % 19) - 9) * 0.03)

    hop_w = np.zeros((seq_len, NUM_AA_CHANNELS, rank), dtype=np.float32)
    for i in range(seq_len):
        for a in range(NUM_AA_CHANNELS):
            hop_w[i, a, 0] = np.float32((((i * 7 + a * 11) % 13) - 6) * 0.04)
            hop_w[i, a, 1] = np.float32((((i * 5 + a * 17 + 3) % 11) - 5) * 0.04)
    hop_gamma = np.array([0.25, -0.15], dtype=np.float32)

    s3d = Struct3dInferOutput(
        h_i=h3,
        j_ij=j3,
        nbr_idx=nbr,
        edge_mask=emask,
        indel_hmm_logits=hmm3,
        ins_aa_logits=ins3,
    )
    evo = EvoInferOutput(
        h_i=he,
        j_ij=je,
        nbr_idx=nbr,
        edge_mask=emask,
        hopfield_w=hop_w,
        hopfield_gamma_eff=hop_gamma,
        indel_hmm_logits=hmme,
        ins_aa_logits=inse,
    )
    all_t = np.ones((seq_len,), dtype=np.bool_)
    ts = np.tile(np.array([[0.8, 0.2, 0.05, 0.0]], dtype=np.float32), (seq_len, 1))
    fused = fuse_pvvep08_towers_numpy(
        s3d_out=s3d,
        evo_out=evo,
        wt_aa=wt_aa,
        c_3d=np.ones((seq_len,), dtype=np.float32),
        has_msa_col=all_t,
        tier_neff=200.0,
        shell_log1p_neff=(2.0, 2.5, 3.0, 3.5, 4.0),
        s3d_potts_temp=1.25,
        evo_potts_temp=0.90,
        fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
        coord_valid=all_t,
        structure_modality=StructureModality.EXPERIMENTAL,
        tier_scalars=ts,
    )
    return wt_aa, wt_str, s3d, evo, fused


def _alt_aa(ch: str) -> str:
    return "W" if ch != "W" else "A"


class TestMultieditGotohParity(unittest.TestCase):
    def test_five_canonical_patterns_and_potts_exactness(self) -> None:
        wt_aa, wt_str, s3d, evo, fused = build_multiedit_golden_fixture()

        # (a) Tsuboyama L=72 del Q1 + ins G21 (wt[20] == 'G' -> repeat-trims to ins pos 20)
        # and unambiguous del Q1 + ins G22 (len == 72)
        mut_a = wt_str[1:21] + "G" + wt_str[21:]
        mut_a22 = wt_str[1:22] + "G" + wt_str[22:]
        self.assertEqual(len(mut_a), 72)
        self.assertEqual(len(mut_a22), 72)
        dec_a = decompose_sequence_edits_gotoh_numpy(wt_aa, mut_a)
        self.assertEqual(dec_a.kind, "multi")
        self.assertEqual(dec_a.subs, ())
        self.assertEqual(dec_a.dels, ((0, 1),))
        self.assertEqual(len(dec_a.inss), 1)
        self.assertEqual(dec_a.inss[0][0], 20)

        dec_a22 = decompose_sequence_edits_gotoh_numpy(wt_aa, mut_a22)
        self.assertEqual(dec_a22.kind, "multi")
        self.assertEqual(dec_a22.subs, ())
        self.assertEqual(dec_a22.dels, ((0, 1),))
        self.assertEqual(len(dec_a22.inss), 1)
        self.assertEqual(dec_a22.inss[0][0], 22)

        # Standalone sum parity when separation >= 2*R + 1 (R = 8, gap = 21 >= 17)
        s_a22_r8 = score_fused_sequence_edit_unified_mdi_nats_numpy(
            wt_aa=wt_aa, mut_seq=mut_a22, fused=fused, s3d_out=s3d, evo_out=evo, indel_reg_half_win=8
        )
        s_del_q1 = score_fused_indel_edit_unified_mdi_nats_numpy(
            wt_aa=wt_aa, del_start=0, del_end=1, ins_aa=np.empty((0,), dtype=np.int64),
            fused=fused, s3d_out=s3d, evo_out=evo, indel_reg_half_win=8,
        )
        s_ins_g22 = score_fused_indel_edit_unified_mdi_nats_numpy(
            wt_aa=wt_aa, del_start=22, del_end=22, ins_aa=np.array([5], dtype=np.int64),
            fused=fused, s3d_out=s3d, evo_out=evo, indel_reg_half_win=8,
        )
        self.assertAlmostEqual(s_a22_r8, s_del_q1 + s_ins_g22, places=10)

        # (b) sub(5) + del(35..38)
        sub5 = _alt_aa(wt_str[5])
        mut_b = wt_str[:5] + sub5 + wt_str[6:35] + wt_str[38:]
        dec_b = decompose_sequence_edits_gotoh_numpy(wt_aa, mut_b)
        self.assertEqual(dec_b.kind, "single_with_subs")
        self.assertEqual(dec_b.dels, ((35, 38),))
        self.assertEqual(len(dec_b.subs), 1)
        self.assertEqual(dec_b.subs[0][0], 5)

        # (c) sub(5) + ins(35, "AG")
        mut_c = wt_str[:5] + sub5 + wt_str[6:35] + "AG" + wt_str[35:]
        dec_c = decompose_sequence_edits_gotoh_numpy(wt_aa, mut_c)
        self.assertEqual(dec_c.kind, "single_with_subs")
        self.assertEqual(len(dec_c.inss), 1)
        self.assertEqual(dec_c.inss[0][0], 35)

        # (d) del_a(10..13) + del_b(40..43) + sub(5) (cross-deletion J_ij + Hopfield + M x D)
        mut_d = wt_str[:5] + sub5 + wt_str[6:10] + wt_str[13:40] + wt_str[43:]
        dec_d = decompose_sequence_edits_gotoh_numpy(wt_aa, mut_d)
        self.assertEqual(dec_d.kind, "multi")
        self.assertEqual(dec_d.dels, ((10, 13), (40, 43)))
        self.assertEqual(len(dec_d.subs), 1)

        # (e) CAPSD_AAV2S pattern: sub(12) + sub(18) + del(24..26) + ins(36, "KW")
        sub12 = _alt_aa(wt_str[12])
        sub18 = _alt_aa(wt_str[18])
        mut_e = wt_str[:12] + sub12 + wt_str[13:18] + sub18 + wt_str[19:24] + wt_str[26:36] + "KW" + wt_str[36:]
        dec_e = decompose_sequence_edits_gotoh_numpy(wt_aa, mut_e)
        self.assertEqual(dec_e.kind, "multi")
        self.assertEqual(dec_e.dels, ((24, 26),))
        self.assertEqual(len(dec_e.inss), 1)
        self.assertEqual(dec_e.inss[0][0], 36)
        self.assertEqual(len(dec_e.subs), 2)

        # Verify all 5 canonical cases (+ unambiguous G22) match locked Rust golden values (< 1e-6)
        expected_r0 = {
            "a": -7.396688358968,
            "a22": -7.460284608803,
            "b": -9.514750500800,
            "c": -6.091596160447,
            "d": -17.904553897753,
            "e": -13.856293600694,
        }
        expected_r8 = {
            "a": -6.086066702219,
            "a22": -6.683787185866,
            "b": -8.992388205033,
            "c": -5.169360995654,
            "d": -16.579399031017,
            "e": -12.569826976058,
        }
        case_seqs = [("a", mut_a), ("a22", mut_a22), ("b", mut_b), ("c", mut_c), ("d", mut_d), ("e", mut_e)]
        for name, mseq in case_seqs:
            got_r0 = score_fused_sequence_edit_unified_mdi_nats_numpy(
                wt_aa=wt_aa, mut_seq=mseq, fused=fused, s3d_out=s3d, evo_out=evo, indel_reg_half_win=0
            )
            got_r8 = score_fused_sequence_edit_unified_mdi_nats_numpy(
                wt_aa=wt_aa, mut_seq=mseq, fused=fused, s3d_out=s3d, evo_out=evo, indel_reg_half_win=8
            )
            self.assertAlmostEqual(got_r0, expected_r0[name], delta=1e-9, msg=f"R=0 {name}")
            self.assertAlmostEqual(got_r8, expected_r8[name], delta=1e-9, msg=f"R=8 {name}")

        # Verify WT identity == 0.0 and zero truncation inversion
        self.assertEqual(
            score_fused_sequence_edit_unified_mdi_nats_numpy(
                wt_aa=wt_aa, mut_seq=wt_str, fused=fused, s3d_out=s3d, evo_out=evo, indel_reg_half_win=8
            ),
            0.0,
        )
        trunc_mut = wt_str[:20] + wt_str[35:50]
        self.assertLess(
            score_fused_sequence_edit_unified_mdi_nats_numpy(
                wt_aa=wt_aa, mut_seq=trunc_mut, fused=fused, s3d_out=s3d, evo_out=evo, indel_reg_half_win=8
            ),
            0.0,
        )

    def test_durbin_del_emit_invariants_and_single_tower_parity(self) -> None:
        ln20 = math.log(float(NUM_AA_CHANNELS))
        # Uniform -> exact 0.0
        self.assertEqual(durbin_del_emit_log_odds_nats_numpy(np.zeros((20,), dtype=np.float64), 3), 0.0)
        # Conserved -> exact -ln(20) without underflow
        cons = np.full((20,), -1000.0, dtype=np.float64)
        cons[4] = 1000.0
        self.assertAlmostEqual(durbin_del_emit_log_odds_nats_numpy(cons, 4), -ln20, places=12)
        # WT at uniform background p=1/20 despite 18 disallowed AAs at -100 -> exact 0.0 (no D_KL drift!)
        disallowed = np.full((20,), -100.0, dtype=np.float64)
        disallowed[0] = 0.0
        disallowed[1] = math.log(19.0)
        self.assertAlmostEqual(durbin_del_emit_log_odds_nats_numpy(disallowed, 0), 0.0, places=12)
        # Shift invariance & T_potts monotonicity
        row = np.linspace(-2.0, 1.0, 20, dtype=np.float64)
        row[7] = 4.0
        base = durbin_del_emit_log_odds_nats_numpy(row, 7, potts_temp=1.2)
        shifted = durbin_del_emit_log_odds_nats_numpy(row + 123.45, 7, potts_temp=1.2)
        self.assertAlmostEqual(base, shifted, places=12)
        prev = -math.inf
        for temp in (0.5, 1.0, 2.0, 4.0):
            val = durbin_del_emit_log_odds_nats_numpy(row, 7, potts_temp=temp)
            self.assertLessEqual(val, 0.0)
            self.assertGreater(val, prev)
            prev = val
        # Non-finite fail-closed
        bad = row.copy()
        bad[2] = float("nan")
        self.assertEqual(durbin_del_emit_log_odds_nats_numpy(bad, 7), 0.0)

        # Single-tower standalone parity with fused scorer (s3d-only and evo-only)
        wt_aa, _wt_str, s3d, evo, _fused_dual = build_multiedit_golden_fixture()
        seq_len = int(wt_aa.size)
        all_t = np.ones((seq_len,), dtype=np.bool_)
        ts = np.tile(np.array([[0.8, 0.2, 0.05, 0.0]], dtype=np.float32), (seq_len, 1))
        fused_evo = fuse_pvvep08_towers_numpy(
            s3d_out=None, evo_out=evo, wt_aa=wt_aa, c_3d=np.zeros((seq_len,), dtype=np.float32),
            has_msa_col=all_t, tier_neff=200.0, shell_log1p_neff=(2.0, 2.5, 3.0, 3.5, 4.0),
            s3d_potts_temp=1.25, evo_potts_temp=0.90, fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            coord_valid=np.zeros((seq_len,), dtype=np.bool_), structure_modality=StructureModality.NONE,
            tier_scalars=ts,
        )
        assert fused_evo.evo_cond_w is not None
        s_standalone = score_tower_deletion_span_sqrtw_nats_numpy(
            fused_evo.evo_cond_w, evo.j_ij, evo.nbr_idx, evo.edge_mask,
            evo.indel_hmm_logits, fused_evo.beta_evo, wt_aa, 10, 14,
            potts_temp=0.90, hopfield_w=evo.hopfield_w, hopfield_gamma_eff=evo.hopfield_gamma_eff,
        )
        s_fused_single = score_fused_indel_edit_unified_mdi_nats_numpy(
            wt_aa=wt_aa, del_start=10, del_end=14, ins_aa=np.empty((0,), dtype=np.int64),
            fused=fused_evo, s3d_out=None, evo_out=evo, indel_reg_half_win=0,
        )
        self.assertAlmostEqual(s_standalone, s_fused_single, places=12)

        fused_s3d = fuse_pvvep08_towers_numpy(
            s3d_out=s3d, evo_out=None, wt_aa=wt_aa, c_3d=np.ones((seq_len,), dtype=np.float32),
            has_msa_col=np.zeros((seq_len,), dtype=np.bool_), tier_neff=0.0, shell_log1p_neff=(0.0,) * 5,
            s3d_potts_temp=1.25, evo_potts_temp=0.90, fusion_mode=FusionMode.ADDITIVE_BAYESIAN_POE_V82,
            coord_valid=all_t, structure_modality=StructureModality.EXPERIMENTAL, tier_scalars=ts,
        )
        assert fused_s3d.s3d_cond_w is not None
        s3d_standalone = score_tower_deletion_span_sqrtw_nats_numpy(
            fused_s3d.s3d_cond_w, s3d.j_ij, s3d.nbr_idx, s3d.edge_mask,
            s3d.indel_hmm_logits, fused_s3d.alpha_3d, wt_aa, 10, 14, potts_temp=1.25,
        )
        s3d_fused_single = score_fused_indel_edit_unified_mdi_nats_numpy(
            wt_aa=wt_aa, del_start=10, del_end=14, ins_aa=np.empty((0,), dtype=np.int64),
            fused=fused_s3d, s3d_out=s3d, evo_out=None, indel_reg_half_win=0,
        )
        self.assertAlmostEqual(s3d_standalone, s3d_fused_single, places=12)


if __name__ == "__main__":
    unittest.main()
