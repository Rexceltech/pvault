# SPDX-License-Identifier: AGPL-3.0-or-later
"""Comprehensive unit tests for RM-197 PVTOPO05 / PVTSHD04 / 87-ch features / LOC10+MemAssoc4 / 18-state decode / 60-temp calibration / BiGRU / OOF distill."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from topo_train.augment import (
    RawProteinSample,
    apply_mature_core_crop,
    apply_nterm_3d_jitter_or_dropout,
    apply_synthetic_chimera,
)
from topo_train.biophys_1d import (
    compute_biophys_1d_features,
    compute_pssm_profile_features,
)
from topo_train.constants import (
    BIOPHYS_1D_CHANNELS_V4,
    BIOPHYS_1D_CHANNELS_V5,
    FEATURE_DIM_V4,
    FEATURE_DIM_V5,
    LOC10_TAX_MASK,
    MSA_PROFILE_CHANNELS,
    NUM_CRF_STATES,
    NUM_LATENT_CRF_STATES,
    NUM_STATE18_STATES,
    PVTOPO05_HEADER_FIELD_OFFSETS,
    PVTOPO05_HEADER_FORMAT,
    PVTOPO_HEADER_BYTES,
    PVTOPO_NUM_LOC_CLASSES,
    PVTOPO_NUM_MEM_ASSOC,
    PVTSHD_V4_MAGIC,
    PVTSHD_V4_VERSION,
    RAW_TOPO_RECORD_DTYPE,
    SLICE_3D_V5,
    STRUCT_3D_CHANNELS_V4,
    V4_FEATURE_CONFIG,
    V5_FEATURE_CONFIG,
    ArchKind,
    ColFlags,
    CrfState,
    LatentCrfState,
    LineageTax6,
    MembraneAssociationKind,
    ModalityRegime,
    PresenceFlags,
    State18,
    SubcellularCompartment,
    TopoProteinClass,
    V5SupervisionFlags,
)
from topo_train.crf import (
    CrfGrammar,
    PartialLabelCrf,
    collapse_marginals_to_state18,
    collapse_state18_marginals_to_canon13,
    posterior_viterbi_decode_state18,
)
from topo_train.dataset import (
    ClusterBalancedEpochSampler,
    SamplerConfig,
    TopoShardCorpus,
    collate_protein_batch,
    verify_mask_satisfiable_with_min_tm_duration,
)
from topo_train.distill import (
    FoldExclusionFilter,
    build_student_1d_or_shallow_msa_batch,
    compute_distill_batch_loss,
    generate_fold_oof_teacher_targets,
    load_holdout_fasta_sequences,
    train_distilled_student_fold,
)
from topo_train.ensemble import (
    CachedFoldLocLogits,
    fit_ensemble_temperature_on_averaged_logits,
    fit_loc10_memassoc_temperatures_on_oof,
)
from topo_train.evaluate import evaluate_checkpoint_full, load_checkpoint
from topo_train.export_pvtopo import (
    MmapPvtopoModel,
    _numpy_forward_member,
    compute_member_stride_bytes,
    export_pvtopo_from_models,
)
from topo_train.models import (
    DilatedConvBackbone,
    Loc10HeadOutput,
    build_model,
    compute_loc10_memassoc_loss,
    compute_loc10_motif_spans,
    compute_model_flops_and_budget,
)
from topo_train.tests.test_dataset import _write_synthetic_shard_dir
from topo_train.tests.test_stage3_export import _make_seeded_v5, _save_v5_ckpt

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_TO_IDX = {ch: i for i, ch in enumerate(_AA_ORDER)}


def _encode_seq(seq: str) -> np.ndarray:
    return np.asarray([_AA_TO_IDX.get(ch, 20) for ch in seq], dtype=np.uint8)


class TestV5Pvtopo05Loc10AndDistill(unittest.TestCase):
    def setUp(self) -> None:
        self.grammar23 = CrfGrammar.latent23()

    def test_pvtshd04_64b_layout_roundtrip_and_fail_closed_validation(self) -> None:
        self.assertEqual(RAW_TOPO_RECORD_DTYPE.itemsize, 64)
        self.assertEqual(RAW_TOPO_RECORD_DTYPE.fields["loc10_mask"][1], 56)  # type: ignore[index]
        self.assertEqual(RAW_TOPO_RECORD_DTYPE.fields["mem_assoc4_mask"][1], 58)  # type: ignore[index]
        self.assertEqual(RAW_TOPO_RECORD_DTYPE.fields["v5_supervision_flags"][1], 59)  # type: ignore[index]
        self.assertEqual(RAW_TOPO_RECORD_DTYPE.fields["reserved_v4"][1], 60)  # type: ignore[index]

        specs = [
            {
                "acc": "P_FULL_V4",
                "seq_len": 40,
                "seq_hash64": 1001,
                "cluster_id": 101,
                "cv_fold": 0,
                "primary_class": int(TopoProteinClass.ALPHA_TM),
                "lineage_tax6": int(LineageTax6.EUK_NON_PLASTID),
                "loc10_mask": (1 << int(SubcellularCompartment.ER))
                | (1 << int(SubcellularCompartment.GOLGI)),
                "mem_assoc4_mask": 1 << int(MembraneAssociationKind.TRANSMEMBRANE),
                "v5_supervision_flags": int(
                    V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                    | V5SupervisionFlags.HAS_LOC10_LABEL
                    | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                    | V5SupervisionFlags.IS_PARTIAL_GOLD_SP_TM
                ),
            },
            {
                "acc": "P_LOC10_ONLY",
                "seq_len": 35,
                "seq_hash64": 1002,
                "cluster_id": 102,
                "cv_fold": 1,
                "primary_class": int(TopoProteinClass.GLOBULAR),
                "lineage_tax6": int(LineageTax6.EUK_PLASTID),
                "loc10_mask": 1 << int(SubcellularCompartment.PLASTID),
                "mem_assoc4_mask": 1 << int(MembraneAssociationKind.PERIPHERAL),
                "v5_supervision_flags": int(
                    V5SupervisionFlags.HAS_LOC10_LABEL
                    | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                    | V5SupervisionFlags.IS_HARD_NEG_SOLENOID
                ),
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            d_ok = tmp / "ok_v4"
            _write_synthetic_shard_dir(
                d_ok,
                specs,
                format_magic=PVTSHD_V4_MAGIC,
                format_version=PVTSHD_V4_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V4,
            )
            with TopoShardCorpus(d_ok, verify_sha256=True) as corpus:
                self.assertEqual(len(corpus.refs), 2)
                r0, r1 = corpus.refs
                self.assertTrue(r0.has_topology_crf)
                self.assertTrue(r0.has_loc10)
                self.assertTrue(r0.has_mem_assoc4)
                self.assertTrue(r0.is_partial_gold_sp_tm)
                self.assertEqual(
                    r0.loc10_mask,
                    (1 << int(SubcellularCompartment.ER))
                    | (1 << int(SubcellularCompartment.GOLGI)),
                )
                self.assertFalse(r1.has_topology_crf)
                self.assertTrue(r1.has_loc10)
                self.assertTrue(r1.has_mem_assoc4)
                self.assertTrue(r1.is_hard_neg_solenoid)

            bad_cases: list[tuple[str, dict[str, object]]] = [
                ("bad_loc10_reserved_bit", {"loc10_mask": 1 << 10}),
                ("bad_mem4_reserved_bit", {"mem_assoc4_mask": 1 << 4}),
                ("bad_v5_flag_reserved_bit", {"v5_supervision_flags": 1 << 5}),
                ("bad_reserved_v4_nonzero", {"reserved_v4": [0, 0, 1, 0]}),
                (
                    "loc10_flag_with_zero_mask",
                    {
                        "loc10_mask": 0,
                        "v5_supervision_flags": int(V5SupervisionFlags.HAS_LOC10_LABEL),
                    },
                ),
                (
                    "mem4_flag_with_zero_mask",
                    {
                        "mem_assoc4_mask": 0,
                        "v5_supervision_flags": int(V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL),
                    },
                ),
            ]
            for name, override in bad_cases:
                bad_spec = dict(specs[0])
                bad_spec.update(override)
                d_bad = tmp / name
                _write_synthetic_shard_dir(
                    d_bad,
                    [bad_spec],
                    format_magic=PVTSHD_V4_MAGIC,
                    format_version=PVTSHD_V4_VERSION,
                    struct3d_channels=STRUCT_3D_CHANNELS_V4,
                )
                with (
                    self.assertRaises(ValueError, msg=f"{name} must fail closed"),
                    TopoShardCorpus(d_bad, verify_sha256=True),
                ):
                    pass

    def test_biophys_1d_23ch_v5_motifs_and_79ch_arm0_compatibility(self) -> None:
        self.assertEqual(V4_FEATURE_CONFIG.resolve_layout(6, format_version=4).feature_dim, FEATURE_DIM_V4)
        self.assertEqual(V5_FEATURE_CONFIG.resolve_layout(6, format_version=4).feature_dim, FEATURE_DIM_V5)

        # Ch 18: ER retention ([KH]DEL$, KKXX$, KXKXX$)
        f_kdel = compute_biophys_1d_features(_encode_seq("MAAAAAGGGGGKDEL"))
        self.assertEqual(f_kdel.shape, (15, BIOPHYS_1D_CHANNELS_V5))
        self.assertEqual(float(f_kdel[-1, 18]), 1.0)
        self.assertEqual(float(f_kdel[-4, 18]), 1.0)
        self.assertEqual(float(f_kdel[0, 18]), 0.0)
        f_kkxx = compute_biophys_1d_features(_encode_seq("MAAAAAGGGKKAA"))
        self.assertAlmostEqual(float(f_kkxx[-1, 18]), 0.75, places=6)
        f_kxkxx = compute_biophys_1d_features(_encode_seq("MAAAAAGGKAKAA"))
        self.assertAlmostEqual(float(f_kxkxx[-1, 18]), 0.75, places=6)

        # Ch 19: Peroxisomal PTS1 ([SAC][KRH][LM]$) + PTS2 (N-term [RK][LVI]xxxxx[HQ][LA])
        f_pts1 = compute_biophys_1d_features(_encode_seq("MAAAAAGGGGSKL"))
        self.assertEqual(float(f_pts1[-1, 19]), 1.0)
        self.assertEqual(float(f_pts1[-3, 19]), 1.0)
        f_pts2 = compute_biophys_1d_features(_encode_seq("MAAARLGAGGQHLAAAAAGGGG"))
        self.assertAlmostEqual(float(f_pts2[4, 19]), 0.75, places=6)

        # Ch 20: Signed monopartite/bipartite NLS (>0) and NES (<0)
        f_nls = compute_biophys_1d_features(_encode_seq("MAAAGGGPKKKRKVGGGG"))
        self.assertGreater(float(np.max(f_nls[:, 20])), 0.5)
        f_bi_nls = compute_biophys_1d_features(_encode_seq("MAAAKRGGGGGGGGGGKKKRKAAA"))
        self.assertGreater(float(np.max(f_bi_nls[:, 20])), 0.5)
        f_nes = compute_biophys_1d_features(_encode_seq("MAAAGGLAAALAALALGGGG"))
        self.assertLess(float(np.min(f_nes[:, 20])), -0.5)

        # Ch 21: C-term GPI-anchor omega + hydrophobic tail
        f_gpi = compute_biophys_1d_features(
            _encode_seq("M" + "E" * 20 + "GASGGS" + "LLLLIVVVAALLLLIIVV")
        )
        self.assertGreater(float(np.max(f_gpi[-35:, 21])), 0.25)
        f_no_gpi = compute_biophys_1d_features(_encode_seq("M" + "E" * 44))
        self.assertEqual(float(np.max(f_no_gpi[:, 21])), 0.0)

        # Ch 22: SPase-I +1 Proline blocker (seq[t+1] == 'P')
        f_pro = compute_biophys_1d_features(_encode_seq("MAPAP"))
        np.testing.assert_allclose(f_pro[:, 22], [0.0, 1.0, 0.0, 1.0, 0.0], atol=1e-6)

        # 18-ch Arm 0 compatibility matches first 18 channels byte-for-byte
        aa = _encode_seq("MAAAGGGPKKKRKVGGGGSKL")
        f18 = compute_biophys_1d_features(aa, include_v5_motifs=False)
        f23 = compute_biophys_1d_features(aa, include_v5_motifs=True)
        self.assertEqual(f18.shape, (len(aa), BIOPHYS_1D_CHANNELS_V4))
        np.testing.assert_array_equal(f18, f23[:, :BIOPHYS_1D_CHANNELS_V4])

    def test_pssm_profile_3ch_partial_missingness_and_zero_beta_moment_on_constant_hydrophobicity(
        self,
    ) -> None:
        seq_len = 40
        rng = np.random.default_rng(1234)
        base_dist = np.full(20, 0.02, dtype=np.float32)
        base_dist[_AA_TO_IDX["L"]] = 0.62
        msa_const = np.zeros((seq_len, MSA_PROFILE_CHANNELS), dtype=np.float32)
        msa_const[:, :20] = base_dist[None, :]
        msa_const[:, 20] = 0.05
        msa_const[:, 21] = 0.35
        has_msa = np.ones((seq_len,), dtype=np.uint8)
        has_msa[[2, 5, 11, 14, 19, 25, 33]] = 0
        msa_const[7, 20] = 1.0
        msa_const[21, :20] = 0.0
        pssm_const = compute_pssm_profile_features(msa_const, has_msa)
        self.assertEqual(pssm_const.shape, (seq_len, 3))
        # Parity-balanced PSSM beta-moment MUST cancel constant hydrophobicity to machine epsilon (0.0)!
        np.testing.assert_allclose(pssm_const[:, 1], 0.0, atol=1e-7)
        for bad_idx in (2, 5, 7, 11, 14, 19, 21, 25, 33):
            self.assertEqual(float(pssm_const[bad_idx, 0]), 0.0)
        # PSSM-Hessa uses tanh(-dG_kcal / 5.0): hydrophobic Leu-rich > 0, polar Arg-rich < 0
        self.assertGreater(float(pssm_const[15, 0]), 0.2)
        msa_polar = np.zeros((30, MSA_PROFILE_CHANNELS), dtype=np.float32)
        msa_polar[:, _AA_TO_IDX["R"]] = 0.8
        msa_polar[:, _AA_TO_IDX["D"]] = 0.2
        msa_polar[:, 20] = 0.05
        msa_polar[:, 21] = 0.2
        pssm_polar = compute_pssm_profile_features(msa_polar, np.ones((30,), dtype=np.uint8))
        self.assertLess(float(pssm_polar[15, 0]), -0.3)

        msa_alt = np.zeros((30, MSA_PROFILE_CHANNELS), dtype=np.float32)
        for j in range(30):
            msa_alt[j, _AA_TO_IDX["I"] if j % 2 == 0 else _AA_TO_IDX["R"]] = 1.0
            msa_alt[j, 20] = 0.0
            msa_alt[j, 21] = 0.1 if j < 15 else 0.9
        pssm_alt = compute_pssm_profile_features(msa_alt, np.ones((30,), dtype=np.uint8))
        self.assertGreater(float(pssm_alt[15, 1]), 0.8)
        self.assertAlmostEqual(float(pssm_alt[15, 2]), 0.8, places=5)

        has_sparse = np.zeros((30,), dtype=np.uint8)
        has_sparse[12:18] = 1
        pssm_sparse = compute_pssm_profile_features(msa_alt, has_sparse)
        self.assertEqual(float(pssm_sparse[15, 0]), 0.0)
        self.assertEqual(float(pssm_sparse[15, 2]), 0.0)

        pssm_empty = compute_pssm_profile_features(
            rng.random((20, MSA_PROFILE_CHANNELS), dtype=np.float32),
            np.zeros((20,), dtype=np.uint8),
        )
        np.testing.assert_array_equal(pssm_empty, np.zeros((20, 3), dtype=np.float32))

    def test_synthetic_chimera_augmentation_and_nterm_3d_jitter(self) -> None:
        rng = np.random.default_rng(42)
        sol_len = 80
        tm_len = 90
        sol_masks = np.full((sol_len,), 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        tm_masks = np.full((tm_len,), 1 << int(CrfState.OUTSIDE), dtype=np.uint16)
        tm_masks[35:57] = 1 << int(CrfState.ALPHA_TM_OUT_TO_IN)
        tm_masks[57:] = 1 << int(CrfState.INSIDE)

        sol_msa = np.full((sol_len, MSA_PROFILE_CHANNELS), 0.04, dtype=np.float32)
        sol_msa[:, 20] = 0.1
        sol_msa[:, 21] = 0.4
        tm_msa = np.full((tm_len, MSA_PROFILE_CHANNELS), 0.04, dtype=np.float32)
        tm_msa[:, 20] = 0.2
        tm_msa[:, 21] = 0.6

        sol = RawProteinSample(
            aa_u8=rng.integers(0, 20, size=sol_len, dtype=np.uint8),
            label_mask_u16=sol_masks,
            col_flags_u8=np.full(
                (sol_len,), int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL), dtype=np.uint8
            ),
            msa_f32=sol_msa,
            s3d_f32=np.ones((sol_len, 6), dtype=np.float32) * 0.5,
            n_eff=48.0,
            cleavage_pos=0,
            primary_class=int(TopoProteinClass.GLOBULAR),
            presence_flags=int(PresenceFlags.HAS_MSA_PROFILE | PresenceFlags.HAS_3D_FEATURES),
            loc10_mask=1 << int(SubcellularCompartment.EXTRACELLULAR),
            mem_assoc4_mask=1 << int(MembraneAssociationKind.SOLUBLE),
            v5_supervision_flags=int(
                V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                | V5SupervisionFlags.HAS_LOC10_LABEL
                | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
            ),
        )
        tm = RawProteinSample(
            aa_u8=rng.integers(0, 20, size=tm_len, dtype=np.uint8),
            label_mask_u16=tm_masks,
            col_flags_u8=np.full(
                (tm_len,), int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL), dtype=np.uint8
            ),
            msa_f32=tm_msa,
            s3d_f32=np.ones((tm_len, 6), dtype=np.float32) * 0.8,
            n_eff=24.0,
            cleavage_pos=0,
            primary_class=int(TopoProteinClass.ALPHA_TM),
            presence_flags=int(
                PresenceFlags.HAS_ALPHA_TM
                | PresenceFlags.HAS_MSA_PROFILE
                | PresenceFlags.HAS_3D_FEATURES
            ),
            loc10_mask=1 << int(SubcellularCompartment.CELL_MEMBRANE),
            mem_assoc4_mask=1 << int(MembraneAssociationKind.TRANSMEMBRANE),
            v5_supervision_flags=int(
                V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                | V5SupervisionFlags.HAS_LOC10_LABEL
                | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
            ),
        )

        chim, applied = apply_synthetic_chimera(sol, tm, rng, min_tm_duration_aa=15)
        self.assertTrue(applied)
        self.assertTrue(chim.is_synthetic_chimera)
        # Strict zeroing of LOC10 and MemAssoc4 supervision on every synthetic chimera!
        self.assertEqual(chim.loc10_mask, 0)
        self.assertEqual(chim.mem_assoc4_mask, 0)
        self.assertEqual(chim.v5_supervision_flags & int(V5SupervisionFlags.HAS_LOC10_LABEL), 0)
        self.assertEqual(chim.v5_supervision_flags & int(V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL), 0)
        self.assertNotEqual(
            chim.v5_supervision_flags & int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL), 0
        )
        self.assertTrue(
            verify_mask_satisfiable_with_min_tm_duration(
                chim.label_mask_u16, CrfGrammar.canonical(), 15
            )
        )

        dummy_loc_out = Loc10HeadOutput(
            loc10_logits=torch.randn((2, PVTOPO_NUM_LOC_CLASSES)),
            mem_assoc4_logits=torch.randn((2, PVTOPO_NUM_MEM_ASSOC)),
            attn_weights=torch.full((2, 10, PVTOPO_NUM_LOC_CLASSES), 0.1),
        )
        loc_loss, mem_loss = compute_loc10_memassoc_loss(
            dummy_loc_out,
            torch.ones((2, PVTOPO_NUM_LOC_CLASSES)),
            torch.tensor([False, False]),
            torch.ones((2, PVTOPO_NUM_MEM_ASSOC)),
            torch.tensor([False, False]),
            torch.tensor([int(LineageTax6.EUK_NON_PLASTID), int(LineageTax6.EUK_PLASTID)]),
        )
        self.assertEqual(float(loc_loss.item()), 0.0)
        self.assertEqual(float(mem_loss.item()), 0.0)

        # N-term 1..45 aa 3D jitter/dropout only modifies residues < 45
        s3d_orig = np.full((70, 6), 0.7, dtype=np.float32)
        s3d_orig[:, 5] = 1.0
        s3d_work = s3d_orig.copy()
        has_3d = np.ones((70,), dtype=np.bool_)
        start_i, end_i, _dropped = apply_nterm_3d_jitter_or_dropout(
            s3d_work, has_3d, rng, min_width=1, max_width=45
        )
        self.assertEqual(start_i, 0)
        self.assertGreaterEqual(end_i, 1)
        self.assertLessEqual(end_i, 45)
        np.testing.assert_array_equal(s3d_work[45:], s3d_orig[45:])

    def test_beta_omp_oversampling_and_loc10_only_zero_crf_dp_execution(self) -> None:
        specs: list[dict[str, object]] = []
        for idx in range(20):
            cls = TopoProteinClass.BETA_OMP if idx < 2 else TopoProteinClass.GLOBULAR
            specs.append(
                {
                    "acc": f"T{idx:03d}",
                    "seq_len": 40,
                    "seq_hash64": 5000 + idx,
                    "cluster_id": 500 + idx,
                    "cv_fold": 0,
                    "primary_class": int(cls),
                    "lineage_tax6": int(LineageTax6.BAC_GRAM_NEG),
                    "loc10_mask": 1 << int(SubcellularCompartment.CELL_MEMBRANE),
                    "mem_assoc4_mask": 1 << int(MembraneAssociationKind.TRANSMEMBRANE),
                    "v5_supervision_flags": int(
                        V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                        | V5SupervisionFlags.HAS_LOC10_LABEL
                        | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                    ),
                }
            )
        for idx in range(6):
            specs.append(
                {
                    "acc": f"LOCONLY{idx:02d}",
                    "seq_len": 36,
                    "seq_hash64": 8000 + idx,
                    "cluster_id": 800 + idx,
                    "cv_fold": 0,
                    "primary_class": int(TopoProteinClass.GLOBULAR),
                    "lineage_tax6": int(LineageTax6.EUK_NON_PLASTID),
                    "loc10_mask": 1 << int(SubcellularCompartment.NUCLEUS),
                    "mem_assoc4_mask": 1 << int(MembraneAssociationKind.SOLUBLE),
                    "v5_supervision_flags": int(
                        V5SupervisionFlags.HAS_LOC10_LABEL
                        | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                    ),
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir) / "s4"
            _write_synthetic_shard_dir(
                d,
                specs,
                format_magic=PVTSHD_V4_MAGIC,
                format_version=PVTSHD_V4_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V4,
            )
            with TopoShardCorpus(d, verify_sha256=True) as corpus:
                base_sampler = ClusterBalancedEpochSampler(
                    corpus.refs,
                    SamplerConfig(
                        epoch_samples=40,
                        loc_only_epoch_samples=0,
                        max_tokens_per_batch=1024,
                        max_batch_size=8,
                        beta_omp_oversample=1.0,
                    ),
                )
                over_sampler = ClusterBalancedEpochSampler(
                    corpus.refs,
                    SamplerConfig(
                        epoch_samples=40,
                        loc_only_epoch_samples=6,
                        max_tokens_per_batch=1024,
                        max_batch_size=8,
                        beta_omp_oversample=3.0,
                    ),
                )
                base_omp = sum(
                    1
                    for b in base_sampler.sample_epoch_batches(0)
                    for r in b
                    if r.primary_class == int(TopoProteinClass.BETA_OMP)
                )
                over_batches = over_sampler.sample_epoch_batches(0)
                over_omp = sum(
                    1
                    for b in over_batches
                    for r in b
                    if r.primary_class == int(TopoProteinClass.BETA_OMP)
                )
                self.assertGreater(over_omp, base_omp)

                loc_only_batches = [
                    b for b in over_batches if all(not r.has_topology_crf for r in b)
                ]
                self.assertGreaterEqual(len(loc_only_batches), 1)

                batch = collate_protein_batch(
                    corpus,
                    loc_only_batches[0],
                    regime=ModalityRegime.SEQ_1D_ONLY,
                    feature_cfg=V5_FEATURE_CONFIG,
                )
                self.assertFalse(bool(batch.has_topology_crf.any().item()))
                model = _make_seeded_v5(71, self.grammar23)
                model.train()
                with mock.patch.object(
                    model.crf, "weighted_loss", wraps=model.crf.weighted_loss
                ) as spy_crf:
                    _emit, _aux, _lupi, loc_out = model.forward_trunk_and_heads(
                        batch.features, batch.lengths, lineage_tax6=batch.lineage_tax6
                    )
                    crf_idx = torch.nonzero(batch.has_topology_crf, as_tuple=False).squeeze(-1)
                    self.assertEqual(int(crf_idx.numel()), 0)
                    assert loc_out is not None
                    loc_loss, mem_loss = compute_loc10_memassoc_loss(
                        loc_out,
                        batch.loc10_targets,
                        batch.loc10_loss_mask,
                        batch.mem_assoc4_targets,
                        batch.mem_assoc4_loss_mask,
                        batch.lineage_tax6,
                    )
                    (loc_loss + mem_loss).backward()  # type: ignore[no-untyped-call]
                    self.assertEqual(spy_crf.call_count, 0)
                    self.assertTrue(torch.isfinite(loc_loss))
                    assert model.loc_head is not None
                    self.assertIsNotNone(model.loc_head.attn_proj.weight.grad)

    def test_o1_tax_crf_bias_start_only_uniform_temp_scaling(self) -> None:
        torch.manual_seed(33)
        crf = PartialLabelCrf(self.grammar23, use_tax_crf_bias=True)
        with torch.no_grad():
            crf.start_scores.uniform_(-0.5, 0.5)
            crf.end_scores.uniform_(-0.4, 0.4)
            crf.transitions.uniform_(-0.3, 0.3)
            assert crf.tax_crf_bias is not None
            crf.tax_crf_bias.uniform_(-0.8, 0.8)

        emissions = torch.randn((6, 12, NUM_LATENT_CRF_STATES), dtype=torch.float32)
        lengths = torch.tensor([6, 8, 10, 12, 9, 7], dtype=torch.int64)
        tax6 = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)

        for temp in (0.5, 1.0, 2.3):
            post, log_z = crf.marginal_posteriors(
                emissions, lengths, temperature=temp, lineage_tax6=tax6
            )
            vit = crf.viterbi_decode(emissions, lengths, lineage_tax6=tax6)

            for b in range(6):
                ref_crf = PartialLabelCrf(self.grammar23, use_tax_crf_bias=False)
                with torch.no_grad():
                    assert crf.tax_crf_bias is not None
                    ref_crf.start_scores.copy_(crf.start_scores + crf.tax_crf_bias[b])
                    ref_crf.end_scores.copy_(crf.end_scores)
                    ref_crf.transitions.copy_(crf.transitions)
                ref_p, ref_lz = ref_crf.marginal_posteriors(
                    emissions[b : b + 1, : int(lengths[b])],
                    lengths[b : b + 1],
                    temperature=temp,
                )
                ref_v = ref_crf.viterbi_decode(
                    emissions[b : b + 1, : int(lengths[b])],
                    lengths[b : b + 1],
                )
                self.assertLess(
                    float(torch.max(torch.abs(post[b, : int(lengths[b])] - ref_p[0]))), 1e-6
                )
                self.assertLess(abs(float(log_z[b].item()) - float(ref_lz[0].item())), 1e-5)
                self.assertEqual(vit[b], ref_v[0])

    def test_decoupled_loc10_memassoc4_head_tax_mask_motif_span_and_bigru64(self) -> None:
        model = _make_seeded_v5(101, self.grammar23)
        feats = torch.randn((3, 25, FEATURE_DIM_V5), dtype=torch.float32)
        lengths = torch.tensor([25, 10, 18], dtype=torch.int64)
        tax6 = torch.tensor(
            [
                int(LineageTax6.BAC_GRAM_NEG),
                int(LineageTax6.EUK_NON_PLASTID),
                int(LineageTax6.EUK_PLASTID),
            ],
            dtype=torch.int64,
        )

        with torch.no_grad():
            _, _, _, loc_a = model.forward_trunk_and_heads(feats, lengths, lineage_tax6=tax6)
            # Mutate CRF + topology emission head wildly — LOC10/MemAssoc4 must stay BIT-IDENTICAL!
            model.crf.start_scores.fill_(99.0)
            model.crf.transitions.fill_(-50.0)
            head_w = model.backbone.head.weight  # type: ignore[union-attr]
            assert isinstance(head_w, torch.Tensor)
            head_w.fill_(7.0)
            _, _, _, loc_b = model.forward_trunk_and_heads(feats, lengths, lineage_tax6=tax6)

        assert loc_a is not None and loc_b is not None
        torch.testing.assert_close(loc_a.loc10_logits, loc_b.loc10_logits, rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            loc_a.mem_assoc4_logits, loc_b.mem_assoc4_logits, rtol=0.0, atol=0.0
        )

        probs_bac = (
            torch.sigmoid(loc_a.loc10_logits[0]).numpy()
            * np.asarray(LOC10_TAX_MASK[int(LineageTax6.BAC_GRAM_NEG)], dtype=np.float32)
        )
        for euk_c in (
            SubcellularCompartment.NUCLEUS,
            SubcellularCompartment.MITOCHONDRION,
            SubcellularCompartment.PLASTID,
            SubcellularCompartment.ER,
            SubcellularCompartment.GOLGI,
            SubcellularCompartment.LYSOSOME_VACUOLE,
            SubcellularCompartment.PEROXISOME,
        ):
            self.assertEqual(float(probs_bac[int(euk_c)]), 0.0)

        # Deterministic motif_span: W_eff = min(15, L), smallest-index tie break, < 0.30 & mask suppression
        attn_tie = np.full((20, 10), 0.05, dtype=np.float32)
        probs_hi = np.full((10,), 0.80, dtype=np.float32)
        probs_hi[0] = 0.29
        spans_euk_np = compute_loc10_motif_spans(
            attn_tie, probs_hi, lineage_tax6=int(LineageTax6.EUK_NON_PLASTID)
        )
        self.assertIsNone(spans_euk_np[0])
        self.assertEqual(spans_euk_np[1], (1, 15))
        self.assertIsNone(spans_euk_np[int(SubcellularCompartment.PLASTID)])

        attn_short = np.full((7, 10), 1.0 / 7.0, dtype=np.float32)
        spans_short = compute_loc10_motif_spans(
            attn_short,
            np.full((10,), 0.90, dtype=np.float32),
            lineage_tax6=int(LineageTax6.UNKNOWN),
        )
        self.assertEqual(spans_short[0], (1, 7))

        # Optional BiGRU(64) architecture forward/backward & FLOPs budget
        m_gru = _make_seeded_v5(
            102, self.grammar23, arch=ArchKind.A1_V2_BIGRU_LOC10, bigru_hidden=64
        )
        m_gru.train()
        emit_gru, _, _, loc_gru = m_gru.forward_trunk_and_heads(feats, lengths, lineage_tax6=tax6)
        self.assertEqual(tuple(emit_gru.shape), (3, 25, NUM_LATENT_CRF_STATES))
        assert loc_gru is not None
        (emit_gru.sum() + loc_gru.loc10_logits.sum()).backward()  # type: ignore[no-untyped-call]
        budget = compute_model_flops_and_budget(m_gru)
        self.assertGreater(budget.inference_params, 0)
        self.assertGreater(budget.mflops_k1, 0.0)

    def test_state18_cs_posterior_viterbi_and_canon13_recollapse(self) -> None:
        seq_len = 30
        post23 = np.full((seq_len, NUM_LATENT_CRF_STATES), 1.0e-5, dtype=np.float32)
        for t in range(19):
            st = (
                LatentCrfState.SP_N
                if t < 5
                else (LatentCrfState.SP_H if t < 15 else LatentCrfState.SP_C)
            )
            post23[t, int(st)] = 0.95
        post23[19, int(LatentCrfState.SP_CS)] = 0.96
        for t in range(20, seq_len):
            post23[t, int(LatentCrfState.OUTSIDE)] = 0.95
        post23 /= post23.sum(axis=1, keepdims=True)

        p18_t = collapse_marginals_to_state18(torch.from_numpy(post23).unsqueeze(0), self.grammar23)
        p18 = p18_t[0].numpy()
        self.assertEqual(p18.shape, (seq_len, NUM_STATE18_STATES))
        np.testing.assert_allclose(p18.sum(axis=1), 1.0, atol=1e-5)
        self.assertGreater(float(p18[19, int(State18.SEC_SPI_CS)]), 0.90)

        paths13, paths18 = posterior_viterbi_decode_state18(
            p18_t, torch.tensor([seq_len], dtype=torch.int64), min_tm_duration_aa=15
        )
        path18 = paths18[0]
        path13 = paths13[0]
        self.assertEqual(len(path18), seq_len)
        self.assertEqual(path18[19], int(State18.SEC_SPI_CS))
        self.assertEqual(path18[20], int(State18.OUTSIDE))
        self.assertEqual(path13[19], int(CrfState.SEC_SPI))
        self.assertEqual(path13[20], int(CrfState.OUTSIDE))

        p13_t, cs5_t = collapse_state18_marginals_to_canon13(p18_t)
        p13 = p13_t[0].numpy()
        cs5 = cs5_t[0].numpy()
        self.assertEqual(p13.shape, (seq_len, NUM_CRF_STATES))
        self.assertEqual(cs5.shape, (seq_len, 5))
        np.testing.assert_allclose(p13.sum(axis=1), 1.0, atol=1e-5)
        self.assertAlmostEqual(
            float(p13[19, int(CrfState.SEC_SPI)]),
            float(p18[19, int(State18.SEC_SPI_BODY)] + p18[19, int(State18.SEC_SPI_CS)]),
            places=6,
        )
        self.assertAlmostEqual(float(cs5[19, 0]), float(p18[19, int(State18.SEC_SPI_CS)]), places=6)

    def test_taxonomy_masked_60_temp_oof_calibration_ignores_masked_rows(self) -> None:
        rng = np.random.default_rng(77)
        n = 40
        tax6 = np.array(
            [int(LineageTax6.BAC_GRAM_NEG)] * 20 + [int(LineageTax6.EUK_PLASTID)] * 20,
            dtype=np.int64,
        )
        loc_targets = rng.integers(0, 2, size=(n, 10)).astype(np.float32)
        loc_logits = (loc_targets * 2.0 - 1.0) * 3.5 + rng.normal(0.0, 0.8, size=(n, 10)).astype(
            np.float32
        )
        mem_targets = rng.integers(0, 2, size=(n, 4)).astype(np.float32)
        mem_logits = (mem_targets * 2.0 - 1.0) * 3.0 + rng.normal(0.0, 0.7, size=(n, 4)).astype(
            np.float32
        )

        def make_loc_cache(logits_loc: np.ndarray) -> list[CachedFoldLocLogits]:
            return [
                CachedFoldLocLogits(
                    fold_idx=0,
                    loc10_logits=logits_loc.astype(np.float32),
                    loc10_targets=loc_targets,
                    loc10_mask=np.ones((n,), dtype=np.bool_),
                    lineage_tax6=tax6,
                    mem4_logits=mem_logits.astype(np.float32),
                    mem4_targets=mem_targets,
                    mem4_mask=np.ones((n,), dtype=np.bool_),
                )
            ]

        res_clean = fit_loc10_memassoc_temperatures_on_oof(
            make_loc_cache(loc_logits), regime_name="1D-only"
        )
        loc_logits_corrupt = loc_logits.copy()
        loc_logits_corrupt[:20, int(SubcellularCompartment.NUCLEUS)] = 50.0
        loc_logits_corrupt[:20, int(SubcellularCompartment.PLASTID)] = -50.0
        res_corrupt = fit_loc10_memassoc_temperatures_on_oof(
            make_loc_cache(loc_logits_corrupt), regime_name="1D-only"
        )

        # Fitted temperatures and ECE MUST be bit-identical because masked rows are strictly excluded!
        self.assertEqual(res_clean["loc10_temperatures_f32"], res_corrupt["loc10_temperatures_f32"])
        self.assertEqual(res_clean["loc10_macro_ece_post"], res_corrupt["loc10_macro_ece_post"])
        for c_fit in res_clean["loc10_per_compartment"]:
            self.assertLessEqual(c_fit["nll_post_cal"], c_fit["nll_pre_t1"] + 1e-6)
        for m_fit in res_clean["memassoc4_per_class"]:
            self.assertLessEqual(m_fit["nll_post_cal"], m_fit["nll_pre_t1"] + 1e-6)

    def test_leak_free_per_fold_oof_distill_pipeline(self) -> None:
        val_seq = _encode_seq("MKVTWYRQDFGHNPACSTEVWYRQDFGHNPACSTEVW" + "A" * 40)
        low_cplx_seq = _encode_seq("M" + "LLLLLLLLLLLLLLLLLLLLLLLL" + "GGGGGGGGGGGGGG")

        specs: list[dict[str, object]] = []
        for f in range(2):
            for j in range(4):
                idx = f * 4 + j
                if idx == 0:
                    aa_seq = val_seq[:40]
                elif idx == 1:
                    aa_seq = low_cplx_seq[:36]
                else:
                    aa_seq = _encode_seq(
                        "M" + "".join(_AA_ORDER[(idx * 7 + k * 3) % 20] for k in range(31))
                    )
                specs.append(
                    {
                        "acc": f"D{idx:03d}",
                        "seq_len": int(aa_seq.size),
                        "aa_u8": aa_seq,
                        "seq_hash64": 7000 + idx,
                        "cluster_id": 700 + idx,
                        "cv_fold": f,
                        "primary_class": int(TopoProteinClass.GLOBULAR),
                        "lineage_tax6": int(LineageTax6.EUK_NON_PLASTID),
                        "loc10_mask": 1 << int(SubcellularCompartment.CYTOPLASM),
                        "mem_assoc4_mask": 1 << int(MembraneAssociationKind.SOLUBLE),
                        "v5_supervision_flags": int(
                            V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                            | V5SupervisionFlags.HAS_LOC10_LABEL
                            | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                        ),
                    }
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            d_lab = tmp / "distill_lab"
            _write_synthetic_shard_dir(
                d_lab,
                specs,
                format_magic=PVTSHD_V4_MAGIC,
                format_version=PVTSHD_V4_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V4,
            )

            # Build unlabelled shard containing: (a) fold-0 exact clone, (b) N-term 70aa homolog,
            # (c) low-complexity LLLL chain (must NOT be falsely excluded!), and (d) clean novel chains.
            unlab_specs: list[dict[str, object]] = [
                {
                    "acc": "UNLAB_CLONE",
                    "seq_len": 32,
                    "seq_hash64": 7000,  # exact fold-0 seq_hash64
                    "cluster_id": 9001,
                    "cv_fold": 1,
                    "primary_class": int(TopoProteinClass.GLOBULAR),
                    "lineage_tax6": int(LineageTax6.EUK_NON_PLASTID),
                },
                {
                    "acc": "UNLAB_NTERM_HOMOLOG",
                    "seq_len": 40,
                    "aa_u8": _encode_seq("MKVTWYRQDFGHNPACST" + "Q" * 22),
                    "seq_hash64": 9101,
                    "cluster_id": 9002,
                    "cv_fold": 1,
                    "primary_class": int(TopoProteinClass.GLOBULAR),
                    "lineage_tax6": int(LineageTax6.EUK_NON_PLASTID),
                },
                {
                    "acc": "UNLAB_LOW_COMPLEXITY_OK",
                    "seq_len": 32,
                    "aa_u8": _encode_seq("M" + "LLLLLLLLLLLLLLLLLLLL" + "CCCCCCCCCCC"),
                    "seq_hash64": 9102,
                    "cluster_id": 9003,
                    "cv_fold": 1,
                    "primary_class": int(TopoProteinClass.GLOBULAR),
                    "lineage_tax6": int(LineageTax6.EUK_NON_PLASTID),
                },
                {
                    "acc": "UNLAB_NOVEL_1",
                    "seq_len": 32,
                    "aa_u8": _encode_seq("M" + "CWYHFQNDETPKRGS" * 2 + "A"),
                    "seq_hash64": 9103,
                    "cluster_id": 9004,
                    "cv_fold": 1,
                    "primary_class": int(TopoProteinClass.GLOBULAR),
                    "lineage_tax6": int(LineageTax6.EUK_NON_PLASTID),
                },
            ]
            d_unlab = tmp / "distill_unlab"
            _write_synthetic_shard_dir(
                d_unlab,
                unlab_specs,
                format_magic=PVTSHD_V4_MAGIC,
                format_version=PVTSHD_V4_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V4,
            )

            teacher = _make_seeded_v5(123, self.grammar23)
            ckpt_f0 = tmp / "teacher_f0.pt"
            ckpt_f1 = tmp / "teacher_f1.pt"
            _save_v5_ckpt(ckpt_f0, teacher, val_fold=0)
            _save_v5_ckpt(ckpt_f1, teacher, val_fold=1)

            with TopoShardCorpus(d_lab, verify_sha256=True) as lab:
                val_refs_f0 = [r for r in lab.refs if r.cv_fold == 0]
                val_seqs_f0 = [lab.slice_protein_views(r)[0].copy() for r in val_refs_f0]
                excl_f0 = FoldExclusionFilter.from_refs_and_sequences(0, val_refs_f0, val_seqs_f0)

            npz_f0 = tmp / "targets_f0.npz"
            # Fail-closed when teacher val_fold != target fold_idx
            with self.assertRaises(ValueError):
                generate_fold_oof_teacher_targets(
                    teacher_ckpt_path=ckpt_f1,
                    unlabelled_shards_dir=d_unlab,
                    out_npz_path=npz_f0,
                    fold_idx=0,
                    exclusion_filter=excl_f0,
                    threads=1,
                )

            cache, receipt = generate_fold_oof_teacher_targets(
                teacher_ckpt_path=ckpt_f0,
                unlabelled_shards_dir=d_unlab,
                out_npz_path=npz_f0,
                fold_idx=0,
                exclusion_filter=excl_f0,
                threads=1,
            )
            # Exact clone & N-term homolog excluded; low-complexity & novel chain kept!
            self.assertEqual(receipt["num_excluded"], 2)
            self.assertEqual(receipt["num_kept"], 2)
            self.assertEqual(cache.num_proteins, 2)

            # Student batch MUST be strictly 3D-free (SLICE_3D_V5 == 0.0)
            d_batch = build_student_1d_or_shallow_msa_batch(
                cache,
                [0, 1],
                feature_cfg=V5_FEATURE_CONFIG,
                p_shallow_msa=0.5,
                rng=np.random.default_rng(7),
            )
            self.assertEqual(
                float(d_batch["features"][:, :, SLICE_3D_V5].abs().max().item()), 0.0
            )

            summary = train_distilled_student_fold(
                teacher_ckpt_path=ckpt_f0,
                distill_npz_path=npz_f0,
                out_dir=tmp / "distill_out",
                fold_idx=0,
                epochs=1,
                lr=1.0e-3,
                batch_size=2,
                threads=1,
            )
            self.assertEqual(summary["fold_idx"], 0)
            self.assertTrue(Path(summary["student_checkpoint"]).is_file())
            self.assertEqual(summary["num_distill_proteins"], 2)

    def test_pvtopo05_512b_header_field_offset_contract(self) -> None:
        self.assertEqual(struct.calcsize(PVTOPO05_HEADER_FORMAT), PVTOPO_HEADER_BYTES)
        self.assertEqual(PVTOPO_HEADER_BYTES, 512)
        model = _make_seeded_v5(
            505, self.grammar23, arch=ArchKind.A1_V2_BIGRU_LOC10, bigru_hidden=64
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_p = Path(tmpdir) / "header_check.pvtopo"
            export_pvtopo_from_models([model], out_p, temperatures_f32=(1.2, 1.3, 1.4, 1.5))
            raw = out_p.read_bytes()[:PVTOPO_HEADER_BYTES]
            offsets = {name: (off, sz) for name, off, sz, _ in PVTOPO05_HEADER_FIELD_OFFSETS}
            self.assertEqual(raw[offsets["magic"][0] : offsets["magic"][0] + 8], b"PVTOPO05")
            self.assertEqual(struct.unpack_from("<I", raw, offsets["version"][0])[0], 5)
            self.assertEqual(struct.unpack_from("<I", raw, offsets["arch_id"][0])[0], 4)
            self.assertEqual(struct.unpack_from("<Q", raw, offsets["payload_offset"][0])[0], 512)
            self.assertEqual(struct.unpack_from("<H", raw, offsets["input_dim"][0])[0], 87)
            self.assertEqual(struct.unpack_from("<H", raw, offsets["channels"][0])[0], 128)
            self.assertEqual(struct.unpack_from("<H", raw, offsets["bigru_hidden"][0])[0], 64)
            self.assertEqual(raw[offsets["num_states"][0]], 23)
            self.assertEqual(raw[offsets["num_loc_classes"][0]], 10)
            self.assertEqual(raw[offsets["num_mem_assoc"][0]], 4)
            self.assertEqual(raw[offsets["min_tm_duration_aa"][0]], 15)
            self.assertEqual(raw[offsets["loc_head_bottleneck"][0]], 24)
            self.assertEqual(raw[offsets["weight_dtype"][0]], 0)
            self.assertEqual(raw[offsets["reserved"][0] : 512], b"\x00" * 48)

    def test_round1_review_regressions_crop_jitter_crf_distill_eval_cal(self) -> None:
        rng = np.random.default_rng(2026)

        # 1. apply_mature_core_crop: never crops LOC10-only rows; clears LOC10/MemAssoc4 on cropped Globular
        loc_only_sample = RawProteinSample(
            aa_u8=rng.integers(0, 20, size=100, dtype=np.uint8),
            label_mask_u16=np.zeros((100,), dtype=np.uint16),
            col_flags_u8=np.zeros((100,), dtype=np.uint8),
            msa_f32=np.zeros((100, MSA_PROFILE_CHANNELS), dtype=np.float32),
            s3d_f32=np.zeros((100, 6), dtype=np.float32),
            n_eff=0.0,
            cleavage_pos=0,
            presence_flags=0,
            primary_class=int(TopoProteinClass.GLOBULAR),
            loc10_mask=1 << int(SubcellularCompartment.NUCLEUS),
            mem_assoc4_mask=1 << int(MembraneAssociationKind.SOLUBLE),
            v5_supervision_flags=int(
                V5SupervisionFlags.HAS_LOC10_LABEL | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
            ),
        )
        uncropped = apply_mature_core_crop(loc_only_sample, rng, min_len=40)
        self.assertEqual(uncropped.aa_u8.size, 100)
        self.assertEqual(uncropped.loc10_mask, loc_only_sample.loc10_mask)

        glob_loc_sample = RawProteinSample(
            aa_u8=rng.integers(0, 20, size=120, dtype=np.uint8),
            label_mask_u16=np.full((120,), 1 << int(CrfState.INSIDE), dtype=np.uint16),
            col_flags_u8=np.zeros((120,), dtype=np.uint8),
            msa_f32=np.zeros((120, MSA_PROFILE_CHANNELS), dtype=np.float32),
            s3d_f32=np.zeros((120, 6), dtype=np.float32),
            n_eff=0.0,
            cleavage_pos=0,
            presence_flags=0,
            primary_class=int(TopoProteinClass.GLOBULAR),
            loc10_mask=1 << int(SubcellularCompartment.ER),
            mem_assoc4_mask=1 << int(MembraneAssociationKind.SOLUBLE),
            v5_supervision_flags=int(
                V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL
                | V5SupervisionFlags.HAS_LOC10_LABEL
                | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
            ),
        )
        cropped_glob = apply_mature_core_crop(glob_loc_sample, rng, min_len=40)
        self.assertLess(cropped_glob.aa_u8.size, 120)
        self.assertEqual(cropped_glob.loc10_mask, 0)
        self.assertEqual(cropped_glob.mem_assoc4_mask, 0)
        self.assertEqual(
            cropped_glob.v5_supervision_flags & int(V5SupervisionFlags.HAS_LOC10_LABEL), 0
        )

        # 2. apply_nterm_3d_jitter_or_dropout never writes into already-masked (s3d[:, 5] == 0) residues
        s3d_masked = np.full((60, 6), 0.8, dtype=np.float32)
        s3d_masked[:, 5] = 1.0
        s3d_masked[:25, :] = 0.0  # already zeroed by apply_nterm_3d_prefix_mask
        has_3d_orig = np.ones((60,), dtype=np.bool_)
        for trial in range(10):
            work = s3d_masked.copy()
            apply_nterm_3d_jitter_or_dropout(
                work, has_3d_orig, np.random.default_rng(100 + trial), min_width=1, max_width=45
            )
            np.testing.assert_array_equal(work[:25, :], np.zeros((25, 6), dtype=np.float32))

        # 3. Exact CRF-consistent distillation: zero double-counting & exact class_log_posteriors parity
        model = _make_seeded_v5(606, self.grammar23)
        feats = torch.randn((2, 30, FEATURE_DIM_V5), dtype=torch.float32)
        lens = torch.tensor([30, 12], dtype=torch.int64)
        tax6 = torch.tensor(
            [int(LineageTax6.EUK_NON_PLASTID), int(LineageTax6.BAC_GRAM_NEG)], dtype=torch.int64
        )
        emit_fixed = model.emit(feats, lens).detach().requires_grad_(True)
        with torch.no_grad():
            q23_exact, _ = model.crf.marginal_posteriors(
                emit_fixed, lens, temperature=1.25, lineage_tax6=tax6
            )
            p_cls8_ref = model.crf.class_posteriors(
                emit_fixed, lens, temperature=1.25, lineage_tax6=tax6
            )
        log_p_cls8, valid_cls8 = model.crf.class_log_posteriors(
            emit_fixed, lens, temperature=1.25, lineage_tax6=tax6, detach_potentials=True
        )
        p_cls8_got = torch.where(valid_cls8, torch.exp(log_p_cls8), torch.zeros_like(log_p_cls8))
        self.assertLess(float(torch.max(torch.abs(p_cls8_got - p_cls8_ref)).item()), 1.0e-5)

        # Stationary-point test: when student emissions == teacher emissions, d(loss_crf_marg)/d(emit) == 0!
        lz = model.crf.log_partition(
            emit_fixed, lens, temperature=1.25, lineage_tax6=tax6, detach_potentials=True
        )
        loss_stat = ((lz - (q23_exact * (emit_fixed / 1.25)).sum(dim=(1, 2))) / lens.float()).mean()
        (grad_emit,) = torch.autograd.grad(loss_stat, emit_fixed)
        self.assertLess(float(torch.max(torch.abs(grad_emit)).item()), 1.0e-5)

        # Verify compute_distill_batch_loss runs cleanly with soft_state23 and preserves 3D stem weights
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fasta_p = tmp / "blind_holdout.fa"
            fasta_p.write_text(">HOLD1\nMKVTWYRQDFGHNPACSTEVWYRQDFGHNPACSTEVW\n", encoding="utf-8")
            h_seqs = load_holdout_fasta_sequences([fasta_p])
            self.assertEqual(len(h_seqs), 1)
            self.assertEqual(int(h_seqs[0].size), 37)

            specs = [
                {
                    "acc": f"R1_{i}",
                    "seq_len": 32,
                    "seq_hash64": 60_000 + i,
                    "cluster_id": 6_000 + i,
                    "cv_fold": 0 if i < 3 else 1,
                    "primary_class": int(TopoProteinClass.GLOBULAR),
                    "lineage_tax6": int(LineageTax6.EUK_PLASTID),
                    "loc10_mask": 1 << int(SubcellularCompartment.CYTOPLASM),
                    "mem_assoc4_mask": 1 << int(MembraneAssociationKind.SOLUBLE),
                    "v5_supervision_flags": int(
                        (V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL if i % 2 == 0 else 0)
                        | V5SupervisionFlags.HAS_LOC10_LABEL
                        | V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL
                    ),
                }
                for i in range(6)
            ]
            s_dir = tmp / "s4_mixed"
            _write_synthetic_shard_dir(
                s_dir,
                specs,
                format_magic=PVTSHD_V4_MAGIC,
                format_version=PVTSHD_V4_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V4,
            )
            ckpt_p = tmp / "f0.pt"
            _save_v5_ckpt(ckpt_p, model, val_fold=0)

            # evaluate_checkpoint_full reports use_state18_decode & loc10_regimes across all 4 regimes
            eval_rep = evaluate_checkpoint_full(
                ckpt_p,
                s_dir,
                val_fold=0,
                threads=1,
                eval_int8=False,
                verify_sha256=True,
                recompute_transitive_folds=False,
                run_fold0_probes=False,
            )
            self.assertTrue(eval_rep["use_state18_decode"])
            self.assertIsNotNone(eval_rep["loc10_regimes"])
            assert eval_rep["loc10_regimes"] is not None
            self.assertEqual(len(eval_rep["loc10_regimes"]), 4)

            # fit_ensemble_temperature_on_averaged_logits cleanly filters out LOC10-only rows
            with TopoShardCorpus(s_dir, verify_sha256=True) as cal_c:
                cal_fit = fit_ensemble_temperature_on_averaged_logits(
                    [model],
                    cal_c,
                    cal_c.refs,
                    regime=ModalityRegime.SEQ_1D_ONLY,
                    feature_cfg=V5_FEATURE_CONFIG,
                )
                self.assertTrue(0.5 <= cal_fit.temperature <= 4.0)

            # Pure 3D-free distillation preserves 3D stem weights bit-for-bit!
            assert isinstance(model.backbone, DilatedConvBackbone)
            assert model.backbone.stem_k3 is not None and model.backbone.stem_k9 is not None
            orig_k3_3d = model.backbone.stem_k3.weight.detach()[:, SLICE_3D_V5, :].clone()
            orig_k9_3d = model.backbone.stem_k9.weight.detach()[:, SLICE_3D_V5, :].clone()
            excl = FoldExclusionFilter.from_refs_and_sequences(0, [], h_seqs)
            npz_p = tmp / "t_f0.npz"
            cache, rec = generate_fold_oof_teacher_targets(
                teacher_ckpt_path=ckpt_p,
                unlabelled_shards_dir=s_dir,
                out_npz_path=npz_p,
                fold_idx=0,
                exclusion_filter=excl,
                holdout_sources=[str(fasta_p)],
                num_holdout_sequences=len(h_seqs),
                threads=1,
            )
            self.assertEqual(rec["num_holdout_sequences"], 1)
            d_b = build_student_1d_or_shallow_msa_batch(
                cache, [0, 1], feature_cfg=V5_FEATURE_CONFIG, rng=np.random.default_rng(1)
            )
            loss_d, stats_d = compute_distill_batch_loss(model, d_b)
            self.assertTrue(bool(torch.isfinite(loss_d).item()))
            self.assertIn("loss_crf_marg", stats_d)

            dist_out = train_distilled_student_fold(
                teacher_ckpt_path=ckpt_p,
                distill_npz_path=npz_p,
                out_dir=tmp / "stu_out",
                fold_idx=0,
                epochs=2,
                lr=1.0e-3,
                batch_size=3,
                threads=1,
            )
            self.assertTrue(dist_out["preserved_3d_stem_weights"])
            stu_model, _ = load_checkpoint(Path(dist_out["student_checkpoint"]))
            assert isinstance(stu_model.backbone, DilatedConvBackbone)
            assert stu_model.backbone.stem_k3 is not None and stu_model.backbone.stem_k9 is not None
            torch.testing.assert_close(
                stu_model.backbone.stem_k3.weight.detach()[:, SLICE_3D_V5, :],
                orig_k3_3d,
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                stu_model.backbone.stem_k9.weight.detach()[:, SLICE_3D_V5, :],
                orig_k9_3d,
                rtol=0.0,
                atol=0.0,
            )

    def test_round2_review_regressions_pvtshd04_folds_native_cls8_and_homolog_filter(self) -> None:
        import topo_train.crf as crf_mod
        from topo_train.crf_native import is_native_crf_available
        from topo_train.dataset import ProteinIndexRef

        # 1. PVTSHD04 preserves precomputed shard folds by default (recompute_transitive_folds=None)
        specs = [
            {
                "acc": f"FOLD_PRESERVE_{i}",
                "seq_len": 32,
                "seq_hash64": 77_000 + i,
                "cluster_id": 7_700 + i,
                "cv_fold": i % 5,
                "primary_class": int(TopoProteinClass.GLOBULAR),
                "lineage_tax6": int(LineageTax6.EUK_NON_PLASTID),
                "v5_supervision_flags": int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL),
            }
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            d4 = Path(tmpdir) / "s4_folds"
            _write_synthetic_shard_dir(
                d4,
                specs,
                format_magic=PVTSHD_V4_MAGIC,
                format_version=PVTSHD_V4_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V4,
            )
            with TopoShardCorpus(d4, verify_sha256=True) as corpus:
                train_r, val_r = corpus.split_train_val(val_fold=2, recompute_transitive_folds=None)
                self.assertEqual(sorted(r.seq_hash64 for r in val_r), [77_002, 77_007])
                self.assertTrue(all(r.cv_fold != 2 for r in train_r))

        # 2. PartialLabelCrf.class_log_posteriors uses bitmask reachability (0 _crf_forward_dp_script calls)
        model = _make_seeded_v5(808, self.grammar23, min_tm_duration_aa=15)
        emit = torch.randn((2, 24, NUM_LATENT_CRF_STATES), dtype=torch.float32)
        lens = torch.tensor([10, 24], dtype=torch.int64)  # L=10 < D_min=15 cannot reach AlphaTM
        tax6 = torch.tensor([int(LineageTax6.EUK_NON_PLASTID), int(LineageTax6.BAC_GRAM_NEG)])
        p_ref = model.crf.class_posteriors(emit, lens, temperature=1.3, lineage_tax6=tax6)

        with mock.patch.object(
            crf_mod, "_crf_forward_dp_script", wraps=crf_mod._crf_forward_dp_script
        ) as spy_script:
            log_p, valid_m = model.crf.class_log_posteriors(
                emit, lens, temperature=1.3, lineage_tax6=tax6, detach_potentials=True
            )
            if is_native_crf_available():
                self.assertEqual(spy_script.call_count, 0)

        self.assertFalse(bool(valid_m[0, int(TopoProteinClass.ALPHA_TM)].item()))
        self.assertTrue(bool(valid_m[1, int(TopoProteinClass.ALPHA_TM)].item()))
        p_got = torch.where(valid_m, torch.exp(log_p), torch.zeros_like(log_p))
        self.assertLess(float(torch.max(torch.abs(p_got - p_ref)).item()), 1.0e-5)

        # 3. FoldExclusionFilter catches 50%-ID full-length ortholog & 100%-ID 80aa embedded domain
        rng = np.random.default_rng(909)
        polar_pool = np.array([_AA_TO_IDX[c] for c in "ACDEFGHKNPQRSTWY"], dtype=np.uint8)
        holdout_seq = rng.choice(polar_pool, size=240)
        excl = FoldExclusionFilter.from_refs_and_sequences(0, [], [holdout_seq])
        dummy_ref = ProteinIndexRef(
            shard_idx=0,
            rec_idx=0,
            seq_len=240,
            primary_class=0,
            label_tier=0,
            coarse_tax=1,
            cv_fold=1,
            presence_flags=0,
            cleavage_pos=0,
            seq_hash64=999_999,
            cluster_key=(0, 999_999),
            u30_cid=None,
            sprot_cid=None,
            slab_orientation_score=0.0,
            n_eff=0.0,
            lineage_tax6=1,
        )

        # (a) ~55%-ID full-length ortholog with completely divergent N-term 70aa
        ortholog = holdout_seq.copy()
        ortholog[:70] = rng.choice(polar_pool, size=70)
        # Mutate ~40% of remaining 170 aa in scattered positions (leaving intact >=4/5-mer blocks)
        for pos in range(70, 240, 10):
            ortholog[pos : pos + 4] = (ortholog[pos : pos + 4] + 3) % 20
        is_ex_orth, reason_orth = excl.is_excluded(dummy_ref, ortholog)
        self.assertTrue(is_ex_orth, f"Ortholog should be excluded, got {reason_orth!r}")

        # (b) 100%-ID 80-aa embedded domain inside a 300-aa multi-domain chimera
        chimera_300 = rng.choice(polar_pool, size=300)
        chimera_300[110:190] = holdout_seq[120:200]
        is_ex_dom, reason_dom = excl.is_excluded(dummy_ref, chimera_300)
        self.assertTrue(is_ex_dom, f"Embedded 80aa domain should be excluded, got {reason_dom!r}")

        # (c) Low-complexity hydrophobic chain must NOT be falsely excluded
        low_cplx = _encode_seq("M" + "L" * 120 + "I" * 80 + "V" * 40)
        is_ex_lc, _ = excl.is_excluded(dummy_ref, low_cplx)
        self.assertFalse(is_ex_lc)

        # (d) Realistic Swiss-Prot AA frequency 3,144-aa HTT_HUMAN-scale holdout:
        #     unrelated 400-aa and 800-aa chains must experience ~0% false exclusion!
        sprot_freqs = np.asarray(
            [
                0.0825,  # A
                0.0138,  # C
                0.0546,  # D
                0.0672,  # E
                0.0386,  # F
                0.0707,  # G
                0.0227,  # H
                0.0591,  # I
                0.0580,  # K
                0.0965,  # L
                0.0241,  # M
                0.0406,  # N
                0.0474,  # P
                0.0393,  # Q
                0.0553,  # R
                0.0664,  # S
                0.0535,  # T
                0.0686,  # V
                0.0110,  # W
                0.0292,  # Y
            ],
            dtype=np.float64,
        )
        sprot_freqs /= sprot_freqs.sum()
        rng_htt = np.random.default_rng(42858)
        htt_mock = rng_htt.choice(20, size=3144, p=sprot_freqs).astype(np.uint8)
        excl_htt = FoldExclusionFilter.from_refs_and_sequences(0, [], [htt_mock])
        fp_400 = sum(
            1
            for _ in range(50)
            if excl_htt.is_excluded(
                dummy_ref, rng_htt.choice(20, size=400, p=sprot_freqs).astype(np.uint8)
            )[0]
        )
        fp_800 = sum(
            1
            for _ in range(50)
            if excl_htt.is_excluded(
                dummy_ref, rng_htt.choice(20, size=800, p=sprot_freqs).astype(np.uint8)
            )[0]
        )
        self.assertLessEqual(fp_400, 1, f"Excessive false exclusion on L=400 vs 3144-aa: {fp_400}/50")
        self.assertLessEqual(fp_800, 1, f"Excessive false exclusion on L=800 vs 3144-aa: {fp_800}/50")
        # True 45%-ID ortholog of a 200-aa segment of HTT_HUMAN MUST still be excluded!
        htt_orth = htt_mock[500:700].copy()
        for pos in range(0, 200, 10):
            htt_orth[pos : pos + 5] = rng_htt.choice(20, size=5, p=sprot_freqs).astype(np.uint8)
        self.assertTrue(excl_htt.is_excluded(dummy_ref, htt_orth)[0])

    def test_loc10_head_dropout_and_detach_trunk_zero_grad(self) -> None:
        torch.manual_seed(7)
        grammar = CrfGrammar.latent23()
        model = build_model(
            ArchKind.A1_V2_LOC10,
            grammar,
            in_channels=FEATURE_DIM_V5,
            dropout=0.0,
            use_multiscale_stem=True,
            use_tax_crf_bias=True,
            use_loc10_head=True,
            loc_head_bottleneck=32,
            loc_head_dropout=0.35,
            min_tm_duration_aa=15,
        )
        feats = torch.randn(2, 48, FEATURE_DIM_V5)
        lengths = torch.tensor([48, 32], dtype=torch.int64)
        tax6 = torch.tensor([1, 2], dtype=torch.int64)

        # In eval() mode, loc_head_dropout must be a deterministic no-op.
        model.eval()
        with torch.no_grad():
            _, _, _, lo_a = model.forward_trunk_and_heads(feats, lengths, tax6)
            _, _, _, lo_b = model.forward_trunk_and_heads(feats, lengths, tax6)
        assert lo_a is not None and lo_b is not None
        self.assertTrue(torch.allclose(lo_a.loc10_logits, lo_b.loc10_logits, atol=0.0))
        self.assertTrue(torch.allclose(lo_a.mem_assoc4_logits, lo_b.mem_assoc4_logits, atol=0.0))

        # With detach_loc10_trunk=True, LOC10/MemAssoc4 backward must leave all trunk grads None.
        model.train()
        model.zero_grad(set_to_none=True)
        _, _, _, lo_det = model.forward_trunk_and_heads(
            feats, lengths, tax6, detach_loc10_trunk=True
        )
        assert lo_det is not None
        loss = lo_det.loc10_logits.sum() + lo_det.mem_assoc4_logits.sum()
        torch.autograd.backward(loss)
        for p in model.backbone.parameters():
            self.assertIsNone(p.grad)
        assert model.loc_head is not None
        self.assertTrue(
            any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.loc_head.parameters())
        )

    def test_loc10_global_ctx_export_and_numpy_parity(self) -> None:
        torch.manual_seed(19)
        grammar = CrfGrammar.latent23()
        model = build_model(
            ArchKind.A1_V2_LOC10,
            grammar,
            in_channels=FEATURE_DIM_V5,
            dropout=0.0,
            use_multiscale_stem=True,
            use_tax_crf_bias=True,
            use_loc10_head=True,
            loc_head_bottleneck=64,
            loc_head_dropout=0.25,
            use_loc_global_ctx=True,
            min_tm_duration_aa=15,
        )
        model.eval()
        # Verify 5-fold exported size stays strictly <= 10.5 MiB
        stride = compute_member_stride_bytes(
            loc_head_bottleneck=64,
            use_loc_global_ctx=True,
        )
        total_5fold_mib = (512 + 5 * stride) / (1024.0 * 1024.0)
        self.assertLessEqual(total_5fold_mib, 10.5, f"5-fold size {total_5fold_mib:.3f} MiB > 10.5 MiB")

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "gctx_test.pvtopo"
            export_pvtopo_from_models([model], out_path)
            with MmapPvtopoModel(out_path) as mm:
                self.assertTrue(mm.header.use_loc_global_ctx)
                self.assertEqual(mm.members[0].loc_head.loc_fc1_weight.shape, (64, 3 * 128 + 6))
                feats_np = np.random.default_rng(77).standard_normal((53, FEATURE_DIM_V5)).astype(np.float32)
                tax_code = int(LineageTax6.EUK_NON_PLASTID)
                with torch.no_grad():
                    em_pt, _, _, lo_pt = model.forward_trunk_and_heads(
                        torch.from_numpy(feats_np[None, :, :]),
                        torch.tensor([53], dtype=torch.int64),
                        torch.tensor([tax_code], dtype=torch.int64),
                    )
                assert lo_pt is not None
                em_np, loc_np, mem_np, attn_np = _numpy_forward_member(
                    mm.members[0], feats_np, mm.header, tax_code
                )
                self.assertLess(float(np.max(np.abs(em_pt[0].numpy() - em_np))), 1.0e-4)
                self.assertLess(float(np.max(np.abs(lo_pt.loc10_logits[0].numpy() - loc_np))), 1.0e-4)
                self.assertLess(float(np.max(np.abs(lo_pt.mem_assoc4_logits[0].numpy() - mem_np))), 1.0e-4)
                self.assertLess(float(np.max(np.abs(lo_pt.attn_weights[0].numpy() - attn_np))), 1.0e-4)

    def test_d5_h1_banded_sw_vertical_horizontal_gap_symmetry_and_holdout_fasta_hash_exclusion(self) -> None:
        from topo_train.dataset import ProteinIndexRef
        from topo_train.distill import (
            _banded_sw_local_verify,
            compute_seq_hash64_from_aa_u8,
            compute_seq_hash64_from_ascii,
            load_holdout_fasta_sequences_with_hashes,
        )

        # (a) Multi-residue vertical vs. horizontal gap symmetry in _banded_sw_local_verify:
        # seq_short = left_block (12 aa) + right_block (12 aa);
        # seq_long  = left_block (12 aa) + 5-aa insertion + right_block (12 aa).
        # Exact identity across the 29-col alignment is 24 / 29 = 82.8% (>= 30%) and score >> 48.
        # Also test a borderline 30%-ID pair with a 5-aa multi-residue gap where corrupting E's
        # length/identity buffers previously broke align(A, B) == align(B, A)!
        left = "ACDEFGHIKLMN"
        right = "PQRSTVWYACDE"
        ins = "GGGGK"
        seq_short = _encode_seq(left + right)
        seq_long = _encode_seq(left + ins + right)
        self.assertTrue(
            _banded_sw_local_verify(seq_long, seq_short, diag=0, anchor_q=6, min_aligned_aa=20, min_score=48.0)
        )
        self.assertTrue(
            _banded_sw_local_verify(seq_short, seq_long, diag=0, anchor_q=6, min_aligned_aa=20, min_score=48.0)
        )

        # Borderline 30%-ID multi-residue gap symmetry check across swapped (Q, T):
        # Force the local alignment to cross a 7-aa multi-residue gap (`min_aligned_aa=28`)
        # where both sequences have length >= 28 (`nt = 28, nq = 35`) and neither flank reaches
        # 28 aa on its own. Using `CCCCCCC` (`C vs E = -4`, `-28 < -17` gap cost) guarantees
        # the affine-gap DP chooses a 7-aa gap over substitutions!
        # Left flank: 14 D vs E (+28, 0 id). Gap: 7 C (-17, net +11 > 0).
        # Right flank: 8 W exact (+88) + 6 D vs E (+12) => at most 8 identical residues anywhere,
        # so ANY alignment of length >= 28 has identity <= 8/28 = 28.6% < 30% (False symmetrically!).
        left_a = "D" * 14
        left_b = "E" * 14
        gap_ins = "C" * 7
        right_fail_a = "W" * 8 + "DDDDDD"
        right_fail_b = "W" * 8 + "EEEEEE"
        q_border = _encode_seq(left_a + gap_ins + right_fail_a)
        t_border = _encode_seq(left_b + right_fail_b)
        res_qt = _banded_sw_local_verify(
            q_border, t_border, diag=0, anchor_q=14, min_aligned_aa=28, min_score=48.0
        )
        res_tq = _banded_sw_local_verify(
            t_border, q_border, diag=0, anchor_q=14, min_aligned_aa=28, min_score=48.0
        )
        self.assertEqual(
            res_qt,
            res_tq,
            f"Vertical vs horizontal gap symmetry broken: align(Q,T)={res_qt} vs align(T,Q)={res_tq}",
        )
        self.assertFalse(res_qt, "8/28 = 28.6% < 30% must reject symmetrically in both orientations")

        # Increase exact matches by 1 (9 W => local gapped alignment len=28 hits 9/28 = 32.1% >= 30%):
        # BOTH orientations (vertical gap in (Q,T) and horizontal gap in (T,Q)) must accept!
        right_pass_a = "W" * 9 + "DDDDD"
        right_pass_b = "W" * 9 + "EEEEE"
        q_pass = _encode_seq(left_a + gap_ins + right_pass_a)
        t_pass = _encode_seq(left_b + right_pass_b)
        self.assertTrue(
            _banded_sw_local_verify(q_pass, t_pass, diag=0, anchor_q=14, min_aligned_aa=28, min_score=48.0)
        )
        self.assertTrue(
            _banded_sw_local_verify(t_pass, q_pass, diag=0, anchor_q=14, min_aligned_aa=28, min_score=48.0)
        )

        # (b) --holdout-fasta exact SeqHash64 population (including short / low-complexity sequences
        # that emit zero high-complexity 5-mer seeds and sequences with X/U):
        with tempfile.TemporaryDirectory() as tmp:
            fasta_path = Path(tmp) / "holdout.fa"
            short_lc_seq = "MLLLLLLLLLL"  # 11 aa low-complexity: 0 seeds, must exclude by seq_hash64!
            sec_seq = "MACDUXWY"
            fasta_path.write_text(
                f">short_lc\n{short_lc_seq}\n>sec_entry\n{sec_seq}\n",
                encoding="utf-8",
            )
            h_seqs, h_hashes = load_holdout_fasta_sequences_with_hashes([fasta_path])
            self.assertEqual(len(h_seqs), 2)
            self.assertEqual(len(h_hashes), 2)
            expected_short_hash = compute_seq_hash64_from_ascii(short_lc_seq)
            expected_sec_hash = compute_seq_hash64_from_ascii(sec_seq)
            assert expected_short_hash is not None
            assert expected_sec_hash is not None
            self.assertEqual(expected_short_hash, compute_seq_hash64_from_aa_u8(h_seqs[0]))

            excl = FoldExclusionFilter.from_refs_and_sequences(
                0,
                [],
                h_seqs,
                extra_seq_hashes=h_hashes,
            )
            self.assertIn(expected_short_hash, excl.excluded_seq_hashes)
            self.assertIn(expected_sec_hash, excl.excluded_seq_hashes)

            # Even with aa_u8=None (or 0-seed short low-complexity sequence), ref.seq_hash64 is excluded!
            ref_short = ProteinIndexRef(
                shard_idx=0,
                rec_idx=0,
                seq_len=len(short_lc_seq),
                primary_class=0,
                label_tier=0,
                coarse_tax=1,
                cv_fold=1,
                presence_flags=0,
                cleavage_pos=0,
                seq_hash64=expected_short_hash,
                cluster_key=(0, 1),
                u30_cid=None,
                sprot_cid=None,
                slab_orientation_score=0.0,
                n_eff=0.0,
                lineage_tax6=1,
            )
            is_ex, reason = excl.is_excluded(ref_short, aa_u8=None)
            self.assertTrue(is_ex)
            self.assertEqual(reason, "seq_hash64")

            ref_sec = ProteinIndexRef(
                shard_idx=0,
                rec_idx=1,
                seq_len=len(sec_seq),
                primary_class=0,
                label_tier=0,
                coarse_tax=1,
                cv_fold=1,
                presence_flags=0,
                cleavage_pos=0,
                seq_hash64=expected_sec_hash,
                cluster_key=(0, 2),
                u30_cid=None,
                sprot_cid=None,
                slab_orientation_score=0.0,
                n_eff=0.0,
                lineage_tax6=1,
            )
            is_ex_sec, reason_sec = excl.is_excluded(ref_sec, aa_u8=None)
            self.assertTrue(is_ex_sec)
            self.assertEqual(reason_sec, "seq_hash64")


if __name__ == "__main__":
    unittest.main()
