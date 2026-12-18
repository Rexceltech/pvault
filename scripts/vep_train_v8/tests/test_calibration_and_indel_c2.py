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
    apply_evo_recalib_to_state_dict_and_cfg,
)
from ..calibration.evo_skip_recalib import solve_evo_skip_recalib
from ..calibration.option_a_bins import collect_stratified_val_indices
from ..constants import (
    EVO_V6_MODEL_ARCH,
    AuxPresenceFlags,
    IndelPhysicsMode,
    VepCorpusStratum,
)
from ..data.fold_override import load_fold_override
from ..models.evo import EvoTowerV6, EvoV6Config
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


if __name__ == "__main__":
    unittest.main()
