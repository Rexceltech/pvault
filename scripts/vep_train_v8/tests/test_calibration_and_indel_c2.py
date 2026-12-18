# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for 48-cell stratified HT sampling, WT-cond Hop-OFF skip recalibration, and `PVVEP08` `C2` wire."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ..calibration.evo_skip_fold import (
    RecalibParamMode,
    SkipGateParamMode,
    SkipRecalibScope,
    apply_evo_recalib_to_state_dict_and_cfg,
)
from ..calibration.evo_skip_recalib import solve_evo_skip_recalib
from ..calibration.option_a_bins import collect_stratified_val_indices
from ..calibration.s3d_mj_calib import (
    S3D_MJ_CALIB_SCHEMA_VERSION,
    ExtractedS3dMjBases,
    S3dMjCalibMode,
    solve_s3d_mj_fixed_point,
    solve_s3d_mj_fixed_point_from_bases,
)
from ..constants import (
    EVO_V6_MODEL_ARCH,
    STRUCT3D_V4_MODEL_ARCH,
    AuxPresenceFlags,
    IndelPhysicsMode,
    VepCorpusStratum,
)
from ..data.evo_features import build_evo_v6_sample_for_cfg, build_evo_v6_sample_numpy
from ..data.fold_override import load_fold_override
from ..data.shards import PvvshdCorpus
from ..models.evo import EvoTowerV6, EvoV6Config
from ..models.struct3d import Struct3dTowerV4, Struct3dV4Config
from ..wire.export import export_pvvep08_binary
from ..wire.format import MmapPvvep08Model, Pvvep08Header, compute_pvvep08_header_crc32c
from ._synth_shards import (
    write_pvg34s01_sidecar,
    write_synthetic_option_a_override,
    write_synthetic_pvvshd04_corpus,
)


class TestStratifiedCalibrationAndIndelC2(unittest.TestCase):
    def test_stratified_48cell_sampling_covers_all_3_strata_and_ht_scales(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd_dir = root / "shards"
            # Put all PDB100 first, then AFDB_SWISSPROT, then MSA_ONLY (plus 2 ineligible 0-homolog rows)
            specs: list[tuple[str, int, int, float]] = []
            strata: list[VepCorpusStratum] = []
            hom_cnts: list[int] = []
            for i in range(12):
                specs.append((f"PDB{i:03d}", 24, 1, 120.0))
                strata.append(VepCorpusStratum.PDB100)
                hom_cnts.append(12)
            for i in range(6):
                specs.append((f"AFDB{i:03d}", 26, 1, 200.0))
                strata.append(VepCorpusStratum.AFDB_SWISSPROT)
                hom_cnts.append(12)
            for i in range(6):
                specs.append((f"MSA{i:03d}", 28, 1, 300.0))
                strata.append(VepCorpusStratum.MSA_ONLY)
                hom_cnts.append(12)
            # Ineligible 0-homolog records in PDB100
            for i in range(2):
                specs.append((f"NOHOM{i:03d}", 24, 1, 120.0))
                strata.append(VepCorpusStratum.PDB100)
                hom_cnts.append(0)
            # Fold 0 training record
            specs.append(("TRAIN0", 24, 0, 120.0))
            strata.append(VepCorpusStratum.PDB100)
            hom_cnts.append(12)

            write_synthetic_pvvshd04_corpus(shd_dir, specs=specs, strata=strata, homolog_counts=hom_cnts, seed=101)
            fo_p = write_synthetic_option_a_override(shd_dir, root / "fo.json", skew_weights=False)
            fo = load_fold_override(fo_p, expected_num_folds=None)

            # Budget smaller than PDB100 count (12): sequential walk would pick 0 AFDB and 0 MSA_ONLY!
            idx1, ht1, diag1 = collect_stratified_val_indices(
                shd_dir, fo, val_fold=1, max_val=9,
                required_aux_flag=int(AuxPresenceFlags.HAS_MSA), require_homologs=True, seed=42,
            )
            idx2, ht2, _ = collect_stratified_val_indices(
                shd_dir, fo, val_fold=1, max_val=9,
                required_aux_flag=int(AuxPresenceFlags.HAS_MSA), require_homologs=True, seed=42,
            )
            self.assertEqual(idx1, idx2, "Stratified sampler must be 100% deterministic for fixed seed")
            self.assertTrue(np.allclose(ht1, ht2))
            self.assertEqual(len(idx1), 9)
            self.assertEqual(diag1["stratum_counts"], {"pdb100": 3, "afdb_swissprot": 3, "msa_only": 3})
            self.assertEqual(diag1["total_eligible_val"], 24, "0-homolog records must be excluded when require_homologs=True")
            self.assertTrue(diag1["horvitz_thompson_applied"])
            # Verify Horvitz-Thompson sum of selected_c * ht_scale_c == eligible_c
            elig = np.array(diag1["cell_eligible_counts"], dtype=np.float64)
            sel = np.array(diag1["cell_selected_counts"], dtype=np.float64)
            self.assertTrue(np.allclose(sel * ht1, elig))

            # Full coverage (max_val=None) keeps all 24 eligible records with ht_scale == 1.0
            idx_all, ht_all, diag_all = collect_stratified_val_indices(
                shd_dir, fo, val_fold=1, max_val=None,
                required_aux_flag=int(AuxPresenceFlags.HAS_MSA), require_homologs=True,
            )
            self.assertEqual(len(idx_all), 24)
            self.assertFalse(diag_all["horvitz_thompson_applied"])
            self.assertTrue(np.allclose(ht_all, 1.0))

    def test_unsupervised_skip_recalib_1t_2t_export_parity_and_fail_closed_guards(self) -> None:
        torch.manual_seed(123)
        evo_cfg = EvoV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=4,
            use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
        )
        model = EvoTowerV6(evo_cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd_dir = root / "shards"
            sidecar_dir = root / "sidecar"
            specs = [
                ("P001", 24, 1, 80.0),
                ("P002", 26, 1, 180.0),
                ("P003", 28, 1, 320.0),
                ("P004", 22, 0, 100.0),
            ]
            strata = [VepCorpusStratum.PDB100, VepCorpusStratum.AFDB_SWISSPROT, VepCorpusStratum.MSA_ONLY, VepCorpusStratum.PDB100]
            write_synthetic_pvvshd04_corpus(shd_dir, specs=specs, strata=strata, seed=303)
            write_pvg34s01_sidecar(shd_dir / "shard_0000.pvvshd", sidecar_dir, seed=404)
            fo_p = write_synthetic_option_a_override(shd_dir, root / "fo.json", skew_weights=True)
            ckpt = root / "evo.pt"
            torch.save({"model_arch": EVO_V6_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt)

            for pm in (RecalibParamMode.ONE_TEMP_SKIPS, RecalibParamMode.TWO_TEMP_SKIPS):
                rec = solve_evo_skip_recalib(
                    checkpoint_path=ckpt, shards_dir=shd_dir, fold_override_path=fo_p,
                    param_mode=pm, val_fold=1, max_val_samples=3, gemme_ind_sidecar_dir=sidecar_dir, device_str="cpu",
                )
                self.assertLessEqual(rec["selected_solution"]["weighted_nll"], rec["baseline_frozen_gates"]["nll_tstar_1t"] + 1.0e-5)
                self.assertLess(rec["folded_pytorch_max_abs_logit_diff"], 1.0e-4)
                rec_p = root / f"recalib_{pm.value}.json"
                rec_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")

                out_bin = root / f"model_{pm.value}_c2.pvvep"
                meta = export_pvvep08_binary(
                    evo_checkpoints=[ckpt], out_path=out_bin,
                    indel_phys_mode=IndelPhysicsMode.C2_FIX_INS_BBVOL_ANMCLOS,
                    evo_recalib_json=rec_p, drop_hopfield=True, parity_tol=1.0e-4,
                )
                self.assertEqual(meta["indel_phys_mode"], "c2_fix_ins_bbvol_anmclos")
                self.assertLess(meta["parity"]["evo_v6"]["max_abs_h_diff"], 1.0e-4)
                self.assertLess(meta["parity"]["evo_v6"]["max_abs_j_diff"], 1.0e-4)
                with MmapPvvep08Model(out_bin) as mm:
                    self.assertEqual(mm.header.indel_phys_mode, 1)
                    self.assertIs(mm.header.indel_phys_mode_enum, IndelPhysicsMode.C2_FIX_INS_BBVOL_ANMCLOS)

                # Fail-closed guard 1: Hop-OFF recalib without --drop-hopfield rejected
                with self.assertRaisesRegex(ValueError, "drop-hopfield"):
                    export_pvvep08_binary(evo_checkpoints=[ckpt], out_path=root / "bad1.pvvep", evo_recalib_json=rec_p, drop_hopfield=False)
                # Fail-closed guard 2: conflicting explicit --evo-potts-temp rejected
                with self.assertRaisesRegex(ValueError, "evo-potts-temp"):
                    export_pvvep08_binary(evo_checkpoints=[ckpt], out_path=root / "bad2.pvvep", evo_recalib_json=rec_p, evo_potts_temp=2.0, drop_hopfield=True)
                # Fail-closed guard 3: no evo checkpoints rejected
                with self.assertRaisesRegex(ValueError, "evo checkpoint"):
                    export_pvvep08_binary(evo_checkpoints=[], out_path=root / "bad3.pvvep", evo_recalib_json=rec_p, drop_hopfield=True)

            # Fail-closed guard 4: J_gdca rescaling on use_gauss_dca_skip=False rejected
            raw_sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
            rec_2t = json.loads((root / "recalib_two_temp_skips.json").read_text(encoding="utf-8"))
            cfg_no_gdca = {**evo_cfg.to_dict(), "use_gauss_dca_skip": False}
            with self.assertRaisesRegex(ValueError, "use_gauss_dca_skip"):
                apply_evo_recalib_to_state_dict_and_cfg(raw_sd, cfg_no_gdca, rec_2t, drop_hopfield=True)
            # Also verify BIAS_SHIFTED 2-T folding scales gauss_dca_skip_max_scale cleanly
            rec_2t_bias = {**rec_2t, "selected_solution": rec_2t["candidates"]["bias_shifted"]}
            self.assertEqual(rec_2t_bias["selected_solution"]["gate_mode"], SkipGateParamMode.BIAS_SHIFTED.value)
            _, folded_cfg, _ = apply_evo_recalib_to_state_dict_and_cfg(raw_sd, evo_cfg.to_dict(), rec_2t_bias, drop_hopfield=True)
            self.assertGreater(float(np.float32(folded_cfg["gauss_dca_skip_max_scale"])), 0.0)

    def test_pvvep08_header_config_pad_fail_closed_and_c1_default(self) -> None:
        torch.manual_seed(7)
        evo_cfg = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=0)
        model = EvoTowerV6(evo_cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "evo.pt"
            torch.save({"model_arch": EVO_V6_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt)
            out_c1 = root / "c1.pvvep"
            export_pvvep08_binary(evo_checkpoints=[ckpt], out_path=out_c1)
            raw = bytearray(out_c1.read_bytes())
            self.assertEqual(raw[302], 0)
            self.assertEqual(raw[303], 0)
            hdr = Pvvep08Header.unpack_checked(bytes(raw))
            self.assertIs(hdr.indel_phys_mode_enum, IndelPhysicsMode.C1_V721)

            # Mutating config_pad[0] = 2 or config_pad[1] = 1 (with recomputed CRC) must fail closed
            for off, bad_val in ((302, 2), (303, 1)):
                mut = bytearray(raw)
                mut[off] = bad_val
                hcrc = compute_pvvep08_header_crc32c(bytes(mut[:512]))
                mut[68:72] = struct.pack("<I", hcrc)
                with self.assertRaises(ValueError):
                    Pvvep08Header.unpack_checked(bytes(mut))

    def test_build_evo_v6_sample_for_cfg_propagates_gdca_and_pca4_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            shd_dir = Path(td) / "shards"
            write_synthetic_pvvshd04_corpus(shd_dir, specs=[("P001", 28, 1, 250.0)], strata=[VepCorpusStratum.PDB100], seed=55)
            cfg_on = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, use_gauss_dca_skip=True, use_blosum_pca4_edge=True)
            cfg_off = EvoV6Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=10, use_gauss_dca_skip=False, use_blosum_pca4_edge=False)
            with PvvshdCorpus(shd_dir) as corpus:
                view = corpus[0]
                s_on = build_evo_v6_sample_for_cfg(view, cfg_on, is_training=False)
                s_ref = build_evo_v6_sample_numpy(view, is_training=False, k_neighbors=10, use_gauss_dca_skip=True, use_blosum_pca4_edge=True)
                s_off = build_evo_v6_sample_for_cfg(view, cfg_off, is_training=False)
            self.assertGreater(int(s_on.gdca_u.shape[0]), 0, "use_gauss_dca_skip=True must populate gdca_u")
            self.assertIsNotNone(s_on.blosum_pca4_edge, "use_blosum_pca4_edge=True must populate blosum_pca4_edge")
            assert s_on.blosum_pca4_edge is not None and s_ref.blosum_pca4_edge is not None
            self.assertGreater(float(np.max(np.abs(s_on.blosum_pca4_edge))), 0.0)
            self.assertTrue(np.array_equal(s_on.gdca_u, s_ref.gdca_u))
            self.assertTrue(np.array_equal(s_on.blosum_pca4_edge, s_ref.blosum_pca4_edge))
            self.assertEqual(int(s_off.gdca_u.shape[0]), 0)
            self.assertIsNone(s_off.blosum_pca4_edge)

    def test_s3d_mj_fixed_point_calibration_and_export_guardrail(self) -> None:
        torch.manual_seed(77)
        s3d_cfg = Struct3dV4Config.for_hidden_dim(hidden_dim=32, num_layers=2, k_neighbors=8, partner_k_neighbors=4, dropout=0.0)
        model = Struct3dTowerV4(s3d_cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd_dir = root / "shards"
            specs = [("S001", 24, 1, 90.0), ("S002", 26, 1, 180.0), ("S003", 28, 1, 300.0), ("S004", 22, 0, 120.0)]
            strata = [VepCorpusStratum.PDB100, VepCorpusStratum.AFDB_SWISSPROT, VepCorpusStratum.PDB100, VepCorpusStratum.PDB100]
            write_synthetic_pvvshd04_corpus(shd_dir, specs=specs, strata=strata, seed=606)
            fo_p = write_synthetic_option_a_override(shd_dir, root / "fo.json", skew_weights=False)
            # Fit neural head with frozen MJ=0.10 so CE optimum is T=1.0, then scale 1.4x so true T*_s3d sits ~1.4
            from ..data.batching import collate_struct3d_batch
            from ..data.struct3d_features import DEFAULT_MODALITY_DROPOUT, build_struct3d_v4_sample_numpy
            from ..models.layers import potts_conditional_logits_multi
            from ..models.struct3d import quarantine_struct3d_query_edges

            with PvvshdCorpus(shd_dir) as corp:
                smps = [
                    build_struct3d_v4_sample_numpy(
                        corp[i], is_training=False, k_neighbors=s3d_cfg.k_neighbors,
                        partner_k_neighbors=s3d_cfg.partner_k_neighbors, max_partner_nodes=s3d_cfg.max_partner_nodes,
                        dropout_cfg=DEFAULT_MODALITY_DROPOUT, partner_dropout_prob=0.0, pocket_dropout_prob=0.0,
                    )
                    for i in range(3)
                ]
            batch_fit = collate_struct3d_batch(smps)
            with torch.no_grad():
                model.phys_skip_weight_raw.data[:2] = float(np.log(np.expm1(0.10)))
            opt = torch.optim.Adam([p for n, p in model.named_parameters() if n != "phys_skip_weight_raw"], lr=0.05)
            for _ in range(40):
                opt.zero_grad()
                out_f = model(batch_fit)
                assert out_f.j_ij is not None
                nbr_q, em_q, _ = quarantine_struct3d_query_edges(
                    batch_fit["nbr_idx"], batch_fit["edge_mask"], batch_fit["rev_edge_slot"],
                    batch_fit["same_chain"], batch_fit["query_lengths"], int(out_f.j_ij.shape[2]),
                )
                l_q = int(nbr_q.shape[1])
                c_wt = potts_conditional_logits_multi(out_f.h_i.float(), out_f.j_ij.float(), nbr_q, em_q, batch_fit["aa_u8"][:, :l_q].long().unsqueeze(1))[:, 0]
                hom_all = batch_fit["homolog_aa_u8"][:, :, :l_q].long()
                qm = batch_fit["query_mask"][:, :l_q].bool()
                losses = [
                    torch.nn.functional.cross_entropy(c_wt[(hom_all[:, hk] < 20) & qm], hom_all[:, hk][(hom_all[:, hk] < 20) & qm])
                    for hk in range(int(hom_all.shape[1]))
                    if bool(((hom_all[:, hk] < 20) & qm).any().item())
                ]
                loss = torch.stack(losses).mean()
                loss.backward()  # type: ignore[no-untyped-call]
                opt.step()
            with torch.no_grad():
                model.head_h.weight.mul_(1.4)
                model.head_h.bias.mul_(1.4)
                model.head_j2.weight.mul_(1.4)
                model.head_j2.bias.mul_(1.4)
                model.phys_skip_weight_raw.data[2:] = torch.log(torch.expm1(torch.nn.functional.softplus(model.phys_skip_weight_raw.data[2:]) * 1.4))
            model.eval()
            ckpt = root / "s3d.pt"
            ckpt_other = root / "s3d_other.pt"
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save({"model_arch": STRUCT3D_V4_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": sd, "ema_state_dict": sd, "epoch": 12}, ckpt)
            torch.save({"model_arch": STRUCT3D_V4_MODEL_ARCH, "model_config": s3d_cfg.to_dict(), "model_state_dict": sd, "epoch": 12}, ckpt_other)

            rec0 = solve_s3d_mj_fixed_point(
                checkpoint_path=ckpt, shards_dir=shd_dir, fold_override_path=fo_p,
                lambda_mj=0.0, val_fold=1, max_val_samples=3, device_str="cpu",
            )
            self.assertLess(abs(rec0["fixed_point_residual"]), 1.0e-4)
            self.assertLess(abs(rec0["t_hat_post_div"] - 1.0), 1.0e-4)
            self.assertLess(rec0["batch0_linearity_max_abs_diff"], 1.0e-4)

            rec_pre = solve_s3d_mj_fixed_point(
                checkpoint_path=ckpt, shards_dir=shd_dir, fold_override_path=fo_p,
                lambda_mj_pre=0.10, val_fold=1, max_val_samples=3, device_str="cpu",
            )
            self.assertEqual(rec_pre["calib_mode"], S3dMjCalibMode.PRE_TEMP_FIXED.value)
            self.assertAlmostEqual(rec_pre["effective_pre_temp_lambda_mj"], 0.10, places=9)
            self.assertAlmostEqual(rec_pre["lambda_mj"], 0.10 / rec_pre["t_star_s3d"], places=7)
            self.assertLess(abs(rec_pre["t_hat_post_div"] - 1.0), 1.0e-5)
            self.assertLess(abs(rec_pre["fixed_point_residual"]), 1.0e-5)
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                solve_s3d_mj_fixed_point(
                    checkpoint_path=ckpt, shards_dir=shd_dir, fold_override_path=fo_p,
                    lambda_mj=0.10, lambda_mj_pre=0.10, val_fold=1, max_val_samples=3, device_str="cpu",
                )
            rec_pre_p = root / "s3d_pre010.json"
            rec_pre_p.write_text(json.dumps(rec_pre, indent=2), encoding="utf-8")
            out_pre = root / "s3d_pre010.pvvep"
            meta_pre = export_pvvep08_binary(struct3d_checkpoints=[ckpt], out_path=out_pre, s3d_calib_json=rec_pre_p, parity_tol=1.0e-3)
            self.assertEqual(meta_pre["s3d_calib"]["calib_mode"], "pre_temp_fixed")
            self.assertAlmostEqual(meta_pre["s3d_boltz_mj_prior"]["effective_pre_temp_lambda_mj"], 0.10, places=6)
            with MmapPvvep08Model(out_pre) as mm_pre:
                self.assertAlmostEqual(mm_pre.header.s3d_potts_temp, rec_pre["t_star_s3d"], places=5)
                slab_pre = mm_pre.s3d_members[0].tensors["s3d_phys_skip_weights"]
                self.assertAlmostEqual(float(slab_pre[0]), 0.10, places=4)
                self.assertAlmostEqual(float(slab_pre[1]), 0.10, places=4)

            rec = solve_s3d_mj_fixed_point(
                checkpoint_path=ckpt, shards_dir=shd_dir, fold_override_path=fo_p,
                lambda_mj=0.10, val_fold=1, max_val_samples=3, device_str="cpu",
            )
            self.assertEqual(rec["calib_mode"], S3dMjCalibMode.POST_TEMP_FIXED_POINT.value)
            self.assertEqual(rec["schema_version"], S3D_MJ_CALIB_SCHEMA_VERSION)
            self.assertLess(abs(rec["fixed_point_residual"]), 1.0e-4)
            self.assertLess(abs(rec["t_hat_post_div"] - 1.0), 1.0e-4)
            self.assertLess(rec["batch0_linearity_max_abs_diff"], 1.0e-4)
            self.assertAlmostEqual(rec["effective_pre_temp_lambda_mj"], 0.10 * rec["t_star_s3d"], places=7)

            rec_p = root / "s3d_calib.json"
            rec_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            out_bin = root / "s3d_fp.pvvep"
            meta = export_pvvep08_binary(struct3d_checkpoints=[ckpt], out_path=out_bin, s3d_calib_json=rec_p, parity_tol=1.0e-3)
            self.assertAlmostEqual(meta["s3d_potts_temp"], rec["t_star_s3d"], places=6)
            self.assertAlmostEqual(meta["s3d_boltz_mj_prior"]["lambda_mj"], 0.10, places=6)
            self.assertIsNotNone(meta["s3d_calib"])
            with MmapPvvep08Model(out_bin) as mm:
                self.assertAlmostEqual(mm.header.s3d_potts_temp, rec["t_star_s3d"], places=5)
                slab = mm.s3d_members[0].tensors["s3d_phys_skip_weights"]
                self.assertAlmostEqual(float(slab[0]), rec["effective_pre_temp_lambda_mj"], places=4)
                self.assertAlmostEqual(float(slab[1]), rec["effective_pre_temp_lambda_mj"], places=4)

            # Fail-closed export guards
            with self.assertRaisesRegex(ValueError, "s3d-potts-temp"):
                export_pvvep08_binary(struct3d_checkpoints=[ckpt], out_path=root / "b1.pvvep", s3d_calib_json=rec_p, s3d_potts_temp=1.5)
            with self.assertRaisesRegex(ValueError, "s3d-boltz-mj-prior"):
                export_pvvep08_binary(struct3d_checkpoints=[ckpt], out_path=root / "b2.pvvep", s3d_calib_json=rec_p, s3d_boltz_mj_prior=0.10)
            with self.assertRaisesRegex(ValueError, "struct3d checkpoint"):
                export_pvvep08_binary(struct3d_checkpoints=[], evo_checkpoints=[ckpt], out_path=root / "b3.pvvep", s3d_calib_json=rec_p)
            with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
                export_pvvep08_binary(struct3d_checkpoints=[ckpt_other], out_path=root / "b4.pvvep", s3d_calib_json=rec_p)
            with self.assertRaisesRegex(ValueError, "weights_source"):
                export_pvvep08_binary(struct3d_checkpoints=[ckpt], out_path=root / "b5.pvvep", s3d_calib_json=rec_p, use_raw_weights=True)

            for field, bad_val, regex in (
                ("schema_version", "BAD_V0", "schema_version"),
                ("fixed_point_residual", 0.401, "fixed_point_residual"),
                ("t_hat_post_div", 1.22, "t_hat_post_div"),
            ):
                bad_rec = {**rec, field: bad_val}
                if field == "t_hat_post_div":
                    bad_rec["fixed_point_residual"] = 0.0
                bad_p = root / f"bad_{field}.json"
                bad_p.write_text(json.dumps(bad_rec), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, regex):
                    export_pvvep08_binary(struct3d_checkpoints=[ckpt], out_path=root / f"bf_{field}.pvvep", s3d_calib_json=bad_p)

            # Pathological huge lambda_mj with no fixed point in [0.1, 10.0] must fail closed (never fabricate clamped zero)
            rng = np.random.default_rng(11)
            q_syn = np.zeros((64, 20), dtype=np.float32)
            q_syn[np.arange(64), rng.integers(0, 20, size=64)] = 1.0
            mj_syn = rng.normal(0.0, 2.0, size=(64, 20)).astype(np.float32)
            nn_syn = rng.normal(0.0, 1.0, size=(64, 20)).astype(np.float32)
            bases_bad = ExtractedS3dMjBases(
                cond_nn=nn_syn, cond_mj_unit=mj_syn, cond_orig=nn_syn, q_targets=q_syn,
                w_imp=np.ones(64, dtype=np.float64), w_unw=np.ones(64, dtype=np.float64),
                orig_lambda_mj=(0.0, 0.0), batch0_linearity_max_abs_diff=0.0,
                num_proteins=2, num_positions=64, num_homolog_sites=64, sampling_diagnostics={},
            )
            with self.assertRaisesRegex(RuntimeError, "No post-MJ 1-T fixed point"):
                solve_s3d_mj_fixed_point_from_bases(bases_bad, lambda_mj=50.0)

            # Two-root saddle-node branch test: T*_1 in (0.1, 0.5) (stable +->-) and T*_2 in (0.5, 5.0) (unstable -->+)
            # Primary bracket [0.5, 5.0] has g(0.5) < 0 < g(5.0) and MUST fall through to grid search returning T*_1 < 0.5.
            from ..calibration.s3d_mj_calib import _soft_nll_grad_hess_linear

            rng2 = np.random.default_rng(29)
            n_r = 256
            y_idx = rng2.integers(0, 20, size=n_r)
            q_two = np.full((n_r, 20), 0.25 / 20.0, dtype=np.float32)
            q_two[np.arange(n_r), y_idx] += 0.75
            nn_two = np.zeros((n_r, 20), dtype=np.float32)
            nn_two[np.arange(n_r), y_idx] = 1.0
            nn_two += rng2.normal(0.0, 0.05, size=(n_r, 20)).astype(np.float32)
            mj_two = rng2.normal(0.0, 2.5, size=(n_r, 20)).astype(np.float32)
            lam_two = 0.25
            g_05 = _soft_nll_grad_hess_linear(nn_two, mj_two, lam_two * 0.5, q_two, np.ones(n_r), 1.0, inv_z_scale=2.0)[1]
            g_50 = _soft_nll_grad_hess_linear(nn_two, mj_two, lam_two * 5.0, q_two, np.ones(n_r), 1.0, inv_z_scale=0.2)[1]
            self.assertLess(g_05, 0.0, "Precondition: g(0.5) must be < 0 so [0.5, 5.0] brackets upward unstable crossing")
            self.assertGreater(g_50, 0.0, "Precondition: g(5.0) must be > 0 so [0.5, 5.0] brackets upward unstable crossing")
            bases_two = ExtractedS3dMjBases(
                cond_nn=nn_two, cond_mj_unit=mj_two, cond_orig=nn_two, q_targets=q_two,
                w_imp=np.ones(n_r, dtype=np.float64), w_unw=np.ones(n_r, dtype=np.float64),
                orig_lambda_mj=(0.0, 0.0), batch0_linearity_max_abs_diff=0.0,
                num_proteins=4, num_positions=n_r, num_homolog_sites=n_r, sampling_diagnostics={},
            )
            sol_two = solve_s3d_mj_fixed_point_from_bases(bases_two, lambda_mj=lam_two)
            self.assertLess(sol_two["t_star_s3d"], 0.5, "Must select stable lower branch T*_1 < 0.5, not unstable T*_2 in (0.5, 5.0)")
            self.assertLess(abs(sol_two["fixed_point_residual"]), 1.0e-5)
            self.assertLess(abs(sol_two["t_hat_post_div"] - 1.0), 1.0e-5)

    def test_evo_skip_recalib_e34_only_preserves_5_skips_bit_exact_and_reports_hit_bounds(self) -> None:
        torch.manual_seed(321)
        evo_cfg = EvoV6Config.for_hidden_dim(
            hidden_dim=32, num_layers=2, k_neighbors=8, j_low_rank=4, hopfield_rank=4,
            use_gauss_dca_skip=True, use_blosum_pca4_edge=True,
        )
        model = EvoTowerV6(evo_cfg).eval()
        raw_sd = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shd_dir, sidecar_dir = root / "shards", root / "sidecar"
            specs = [("E001", 24, 1, 80.0), ("E002", 26, 1, 180.0), ("E003", 28, 1, 320.0), ("E004", 22, 0, 100.0)]
            strata = [VepCorpusStratum.PDB100, VepCorpusStratum.AFDB_SWISSPROT, VepCorpusStratum.MSA_ONLY, VepCorpusStratum.PDB100]
            write_synthetic_pvvshd04_corpus(shd_dir, specs=specs, strata=strata, seed=707)
            write_pvg34s01_sidecar(shd_dir / "shard_0000.pvvshd", sidecar_dir, seed=808)
            fo_p = write_synthetic_option_a_override(shd_dir, root / "fo.json", skew_weights=True)
            ckpt = root / "evo.pt"
            torch.save({"model_arch": EVO_V6_MODEL_ARCH, "model_config": evo_cfg.to_dict(), "model_state_dict": model.state_dict()}, ckpt)

            for pm in (RecalibParamMode.ONE_TEMP_SKIPS, RecalibParamMode.TWO_TEMP_SKIPS):
                rec = solve_evo_skip_recalib(
                    checkpoint_path=ckpt, shards_dir=shd_dir, fold_override_path=fo_p,
                    param_mode=pm, skip_scope=SkipRecalibScope.E34_ONLY, val_fold=1, max_val_samples=3,
                    gemme_ind_sidecar_dir=sidecar_dir, device_str="cpu",
                )
                self.assertEqual(rec["skip_scope"], "e34_only")
                self.assertIsInstance(rec["hit_bounds"], list)
                self.assertLess(rec["folded_pytorch_max_abs_logit_diff"], 1.0e-5)
                self.assertLessEqual(rec["selected_solution"]["weighted_nll"], rec["baseline_frozen_gates"]["nll_tstar_1t"] + 1.0e-5)

                # Verify BOTH constant and bias_shifted leave the 5 frozen skip gates bit-exact untouched
                for cand_key in ("constant", "bias_shifted"):
                    cand_rec = {**rec, "selected_solution": rec["candidates"][cand_key]}
                    folded_sd, _, _ = apply_evo_recalib_to_state_dict_and_cfg(raw_sd, evo_cfg.to_dict(), cand_rec, drop_hopfield=True)
                    for frozen_k in ("pssm_gate_fc2.weight", "pssm_gate_fc2.bias", "clade_gate_fc2.weight", "clade_gate_fc2.bias"):
                        self.assertTrue(np.array_equal(folded_sd[frozen_k], raw_sd[frozen_k]), f"{frozen_k} mutated under e34_only ({cand_key})")
                    self.assertTrue(np.array_equal(folded_sd["boltz_gate_fc2.weight"][:2, :], raw_sd["boltz_gate_fc2.weight"][:2, :]))
                    self.assertTrue(np.array_equal(folded_sd["boltz_gate_fc2.bias"][:2], raw_sd["boltz_gate_fc2.bias"][:2]))
                    if cand_key == "bias_shifted":
                        self.assertTrue(np.array_equal(folded_sd["boltz_gate_fc2.weight"][2, :], raw_sd["boltz_gate_fc2.weight"][2, :]))
                    else:
                        self.assertTrue(np.all(folded_sd["boltz_gate_fc2.weight"][2, :] == 0.0))

            # Fail-closed guards on tampered e34_only receipts
            rec_1t = solve_evo_skip_recalib(
                checkpoint_path=ckpt, shards_dir=shd_dir, fold_override_path=fo_p,
                param_mode=RecalibParamMode.ONE_TEMP_SKIPS, skip_scope=SkipRecalibScope.E34_ONLY,
                val_fold=1, max_val_samples=3, gemme_ind_sidecar_dir=sidecar_dir, device_str="cpu",
            )
            bad_keys = {**rec_1t, "selected_solution": {**rec_1t["selected_solution"], "site_skip_params": {"boltz_e34": 0.5, "pssm": 1.0}}}
            with self.assertRaisesRegex(ValueError, "boltz_e34"):
                apply_evo_recalib_to_state_dict_and_cfg(raw_sd, evo_cfg.to_dict(), bad_keys, drop_hopfield=True)
            bad_scope = {**rec_1t, "selected_solution": {**rec_1t["selected_solution"], "skip_scope": "all"}}
            with self.assertRaisesRegex(ValueError, "skip_scope"):
                apply_evo_recalib_to_state_dict_and_cfg(raw_sd, evo_cfg.to_dict(), bad_scope, drop_hopfield=True)

            # Backwards-compat: legacy receipt omitting skip_scope defaults to ALL
            rec_all = solve_evo_skip_recalib(
                checkpoint_path=ckpt, shards_dir=shd_dir, fold_override_path=fo_p,
                param_mode=RecalibParamMode.ONE_TEMP_SKIPS, skip_scope=SkipRecalibScope.ALL,
                val_fold=1, max_val_samples=3, gemme_ind_sidecar_dir=sidecar_dir, device_str="cpu",
            )
            legacy_rec = {k: v for k, v in rec_all.items() if k != "skip_scope"}
            legacy_rec["selected_solution"] = {k: v for k, v in rec_all["selected_solution"].items() if k != "skip_scope"}
            sd_leg, _, t_leg = apply_evo_recalib_to_state_dict_and_cfg(raw_sd, evo_cfg.to_dict(), legacy_rec, drop_hopfield=True)
            sd_new, _, t_new = apply_evo_recalib_to_state_dict_and_cfg(raw_sd, evo_cfg.to_dict(), rec_all, drop_hopfield=True)
            self.assertEqual(t_leg, t_new)
            self.assertTrue(np.array_equal(sd_leg["boltz_gate_fc2.bias"], sd_new["boltz_gate_fc2.bias"]))


if __name__ == "__main__":
    unittest.main()
