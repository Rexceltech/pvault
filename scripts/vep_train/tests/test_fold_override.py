# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for canonical fail-closed `--fold-override` (`INV-W1-FOLD-OVERRIDE-1`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from vep_train.dataset import PvvshdShard
from vep_train.fold_override import (
    FOLD_OVERRIDE_SCHEMA_VERSION,
    compute_seq_hash64_sha256,
    load_fold_override,
    validate_fold_override_sha256_match,
)
from vep_train.tests.test_pvvshd02 import _write_v2_corpus

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _build_override_json(
    shard_dir: Path,
    override_folds_by_shard: list[list[int]],
    *,
    out_path: Path,
    num_folds: int = 5,
    allowed_val_folds: list[int] | None = None,
    include_manifest_sha: bool = True,
    corrupt_seq_sha_shard: int | None = None,
) -> Path:
    manifest_bytes = (shard_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    shard_entries = []
    total_records = 0
    for s_idx, entry in enumerate(manifest["shards"]):
        fname = str(entry["filename"])
        with PvvshdShard(shard_dir / fname) as shard:
            seq_sha = compute_seq_hash64_sha256(shard.records["seq_hash64"])
            n_rec = len(shard)
        if corrupt_seq_sha_shard == s_idx:
            seq_sha = "0" * 64
        fids = list(override_folds_by_shard[s_idx])
        assert len(fids) == n_rec
        shard_entries.append(
            {
                "shard_index": s_idx,
                "filename": fname,
                "num_records": n_rec,
                "seq_hash64_sha256": seq_sha,
                "fold_ids": fids,
            }
        )
        total_records += n_rec

    payload: dict[str, object] = {
        "schema_version": FOLD_OVERRIDE_SCHEMA_VERSION,
        "num_folds": num_folds,
        "total_records": total_records,
        "num_shards": len(shard_entries),
        "source_manifest_sha256": (
            hashlib.sha256(manifest_bytes).hexdigest() if include_manifest_sha else None
        ),
        "shards": shard_entries,
    }
    if allowed_val_folds is not None:
        payload["allowed_val_folds"] = allowed_val_folds
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


class TestFoldOverrideLoader(unittest.TestCase):
    def test_valid_override_loads_and_validates_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            _write_v2_corpus(shard_dir, fold_ids=[0, 0, 0])
            ov_path = _build_override_json(shard_dir, [[1, 2, 4]], out_path=root / "ov.json")

            ov = load_fold_override(ov_path, expected_num_folds=5)
            self.assertEqual(ov.total_records, 3)
            self.assertEqual(ov.num_shards, 1)
            self.assertEqual(len(ov.sha256_hex), 64)

            manifest_bytes = (shard_dir / "manifest.json").read_bytes()
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            shard_files = [str(e["filename"]) for e in manifest["shards"]]
            resolved = ov.validate_corpus_complete(
                shard_dir, shard_files, manifest_bytes=manifest_bytes
            )
            self.assertEqual(resolved[shard_files[0]], [1, 2, 4])

    def test_rejects_bad_schema_and_out_of_range_folds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            _write_v2_corpus(shard_dir, fold_ids=[0, 1, 2])
            ov_path = _build_override_json(shard_dir, [[0, 1, 2]], out_path=root / "ov.json")

            # Bad schema version
            data = json.loads(ov_path.read_text(encoding="utf-8"))
            bad_schema = root / "bad_schema.json"
            bad_schema.write_text(
                json.dumps({**data, "schema_version": "LEGACY_V1"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "schema_version"):
                load_fold_override(bad_schema)

            # Out-of-range fold ID
            bad_fold_data = json.loads(ov_path.read_text(encoding="utf-8"))
            bad_fold_data["shards"][0]["fold_ids"][1] = 5
            bad_fold = root / "bad_fold.json"
            bad_fold.write_text(json.dumps(bad_fold_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "out-of-range"):
                load_fold_override(bad_fold)

            # Boolean fold ID must not silently pass as int
            bool_fold_data = json.loads(ov_path.read_text(encoding="utf-8"))
            bool_fold_data["shards"][0]["fold_ids"][0] = True
            bool_fold = root / "bool_fold.json"
            bool_fold.write_text(json.dumps(bool_fold_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "out-of-range"):
                load_fold_override(bool_fold)

            # Total record count mismatch
            bad_cnt_data = json.loads(ov_path.read_text(encoding="utf-8"))
            bad_cnt_data["total_records"] = 99
            bad_cnt = root / "bad_cnt.json"
            bad_cnt.write_text(json.dumps(bad_cnt_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "total_records"):
                load_fold_override(bad_cnt)

    def test_rejects_seq_hash64_and_manifest_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            _write_v2_corpus(shard_dir, fold_ids=[0, 0, 0])
            bad_seq_ov = _build_override_json(
                shard_dir,
                [[1, 2, 3]],
                out_path=root / "bad_seq.json",
                corrupt_seq_sha_shard=0,
            )
            ov = load_fold_override(bad_seq_ov)
            manifest_bytes = (shard_dir / "manifest.json").read_bytes()
            shard_files = [str(e["filename"]) for e in json.loads(manifest_bytes)["shards"]]
            with self.assertRaisesRegex(ValueError, "seq_hash64 SHA-256 mismatch"):
                ov.validate_corpus_complete(shard_dir, shard_files, manifest_bytes=manifest_bytes)

            good_ov_path = _build_override_json(
                shard_dir, [[1, 2, 3]], out_path=root / "good.json"
            )
            good_ov = load_fold_override(good_ov_path)
            with self.assertRaisesRegex(ValueError, "source_manifest_sha256 mismatch"):
                good_ov.validate_corpus_complete(
                    shard_dir, shard_files, manifest_bytes=manifest_bytes + b" "
                )

    def test_sha256_match_helper_is_fail_closed(self) -> None:
        a = "a" * 64
        b = "b" * 64
        validate_fold_override_sha256_match(None, None)
        validate_fold_override_sha256_match(a, a.upper())
        with self.assertRaisesRegex(ValueError, "fold_override_sha256 mismatch"):
            validate_fold_override_sha256_match(a, b)
        with self.assertRaisesRegex(ValueError, "fold_override_sha256 mismatch"):
            validate_fold_override_sha256_match(a, None)
        with self.assertRaisesRegex(ValueError, "fold_override_sha256 mismatch"):
            validate_fold_override_sha256_match(None, a)


@unittest.skipUnless(HAS_TORCH, "PyTorch required for train_v2 integration tests")
class TestTrainV2FoldOverrideIntegration(unittest.TestCase):
    def test_scan_v2_corpus_metadata_overrides_embedded_folds_and_fails_closed(self) -> None:
        from vep_train.model_v2 import IndependentTowerKind
        from vep_train.train_v2 import scan_v2_corpus_metadata

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            # Embed ALL 3 records in fold 0 on disk.
            _write_v2_corpus(shard_dir, fold_ids=[0, 0, 0])
            # Reassign record 0 -> fold 1 (val), records 1,2 -> folds 2,3 (train).
            ov_path = _build_override_json(shard_dir, [[1, 2, 3]], out_path=root / "ov.json")

            # Without override, fold 1 has 0 records.
            _, val_no_ov = scan_v2_corpus_metadata(
                shard_dir, tower_kind=IndependentTowerKind.STRUCT_3D, folds={1}
            )
            self.assertEqual(len(val_no_ov), 0)

            # With override, record 0 (which has 3D) moves cleanly into fold 1.
            _, val_ov = scan_v2_corpus_metadata(
                shard_dir,
                tower_kind=IndependentTowerKind.STRUCT_3D,
                folds={1},
                fold_override=ov_path,
            )
            self.assertEqual([m.record_idx for m in val_ov], [0])
            self.assertEqual([m.fold_id for m in val_ov], [1])

            # Corrupt seq_hash64 MUST fail closed even when max_samples=1.
            bad_ov = _build_override_json(
                shard_dir,
                [[1, 2, 3]],
                out_path=root / "bad_ov.json",
                corrupt_seq_sha_shard=0,
            )
            with self.assertRaisesRegex(ValueError, "seq_hash64 SHA-256 mismatch"):
                scan_v2_corpus_metadata(
                    shard_dir,
                    tower_kind=IndependentTowerKind.STRUCT_3D,
                    folds={1},
                    max_samples=1,
                    fold_override=bad_ov,
                )

    def test_resume_compatibility_enforces_fold_override_sha256(self) -> None:
        from vep_train.model_v2 import IndependentTowerKind, Struct3dTowerV2Config
        from vep_train.train_v2 import (
            V2TrainConfig,
            is_authoritative_v2_eval_best,
            validate_v2_resume_compat,
        )
        import torch

        model_cfg = Struct3dTowerV2Config.for_hidden_dim(hidden_dim=32, num_layers=1)
        sha_a = "1" * 64
        sha_b = "2" * 64

        # Stamping fold_override_sha256 without fold_override path MUST fail closed.
        with self.assertRaisesRegex(ValueError, "fold_override_sha256 cannot be set"):
            V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=1,
                fold_override=None,
                fold_override_sha256=sha_a,
            )

        train_cfg = V2TrainConfig(
            tower_kind=IndependentTowerKind.STRUCT_3D,
            val_fold=1,
            fold_override="/dummy/fold_override.json",
            fold_override_sha256=sha_a,
        )
        ckpt = {
            "model_arch": model_cfg.model_arch,
            "tower_kind": IndependentTowerKind.STRUCT_3D.value,
            "select_metric_name": train_cfg.resolved_select_metric.value,
            "fold_override_sha256": sha_a,
            "model_config": model_cfg.to_dict(),
            "train_config": train_cfg.to_dict(),
            "best_epoch": 1,
            "best_step": 10,
        }

        # Exact match passes.
        validate_v2_resume_compat(ckpt, model_cfg, train_cfg, current_fold_override_sha256=sha_a)

        # Different override fails closed.
        with self.assertRaisesRegex(ValueError, "fold_override_sha256 mismatch"):
            validate_v2_resume_compat(ckpt, model_cfg, train_cfg, current_fold_override_sha256=sha_b)

        # Resuming an override checkpoint WITHOUT --fold-override fails closed.
        train_cfg_no_ov = V2TrainConfig(
            tower_kind=IndependentTowerKind.STRUCT_3D,
            val_fold=1,
            fold_override=None,
            fold_override_sha256=None,
        )
        with self.assertRaisesRegex(ValueError, "fold_override_sha256 mismatch"):
            validate_v2_resume_compat(ckpt, model_cfg, train_cfg_no_ov, current_fold_override_sha256=None)

        # is_authoritative_v2_eval_best must also verify fold_override_sha256 match.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            best_pt = root / "best.pt"
            eval_json = root / "eval_best.json"
            torch.save(ckpt, best_pt)
            eval_payload = {
                "checkpoint_meta": {
                    "model_arch": model_cfg.model_arch,
                    "select_metric_name": train_cfg.resolved_select_metric.value,
                    "best_epoch": 1,
                    "best_step": 10,
                    "fold_override_sha256": sha_a,
                }
            }
            eval_json.write_text(json.dumps(eval_payload), encoding="utf-8")
            self.assertTrue(
                is_authoritative_v2_eval_best(
                    eval_json,
                    best_pt,
                    expected_arch=model_cfg.model_arch,
                    expected_select_metric=train_cfg.resolved_select_metric.value,
                )
            )
            eval_payload["checkpoint_meta"]["fold_override_sha256"] = sha_b
            eval_json.write_text(json.dumps(eval_payload), encoding="utf-8")
            self.assertFalse(
                is_authoritative_v2_eval_best(
                    eval_json,
                    best_pt,
                    expected_arch=model_cfg.model_arch,
                    expected_select_metric=train_cfg.resolved_select_metric.value,
                )
            )


class TestEvalDisjointDevFoldOverrideGuard(unittest.TestCase):
    def test_eval_disjoint_dev_fails_closed_on_invalid_or_mismatched_fold_override(self) -> None:
        from vep_train.eval_disjoint_dev import evaluate_disjoint_dev

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing override file fails closed before loading shards or model.
            with self.assertRaises(FileNotFoundError):
                evaluate_disjoint_dev(
                    dev_dir=root / "nonexistent_dev",
                    pvvep_path=root / "nonexistent.pvvep",
                    fold_override=root / "missing_override.json",
                )

            # Malformed override JSON fails closed before loading shards or model.
            bad_ov = root / "bad_override.json"
            bad_ov.write_text(json.dumps({"schema_version": "WRONG"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema_version"):
                evaluate_disjoint_dev(
                    dev_dir=root / "nonexistent_dev",
                    pvvep_path=root / "nonexistent.pvvep",
                    fold_override=bad_ov,
                )

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for checkpoint provenance tests")
    def test_eval_disjoint_dev_rejects_none_fold_override_sha256_on_ckpt_and_manifest(self) -> None:
        from unittest import mock

        from vep_train.eval_disjoint_dev import DisjointDevDataset, evaluate_disjoint_dev

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            _write_v2_corpus(shard_dir, fold_ids=[0, 1, 2])
            ov_path = _build_override_json(shard_dir, [[1, 2, 3]], out_path=root / "ov.json")
            ov = load_fold_override(ov_path)

            # 1. PyTorch checkpoint with fold_override_sha256=None MUST fail closed.
            fake_meta_none = {
                "model_arch": "pvvep02_struct3d",
                "model_config": {"max_partner_nodes": 256},
                "fold_override_sha256": None,
            }
            with mock.patch(
                "vep_train.eval_disjoint_dev._load_pytorch_checkpoint_model",
                return_value=(object(), object(), fake_meta_none),
            ):
                with self.assertRaisesRegex(ValueError, "--fold-override vs checkpoint"):
                    evaluate_disjoint_dev(
                        dev_dir=root / "dev",
                        checkpoint_path=root / "legacy.pt",
                        pvvshd_subdir="pvvshd02",
                        fold_override=ov_path,
                    )

            # 2. PyTorch checkpoint with matching sha256, but dev manifest with fold_override_sha256=None MUST fail closed.
            fake_meta_match = {
                "model_arch": "pvvep02_struct3d",
                "model_config": {"max_partner_nodes": 256},
                "fold_override_sha256": ov.sha256_hex,
            }
            fake_ds = DisjointDevDataset(
                dev_dir=root / "dev",
                manifest={"schema_version": "LEGACY_NO_FO_SHA"},
                pvvshd01_dir=root / "dev" / "pvvshd02",
                proteins={},
                s669_mutations=(),
                clinvar_mutations=(),
                pvvshd_dir=root / "dev" / "pvvshd02",
            )
            with (
                mock.patch(
                    "vep_train.eval_disjoint_dev._load_pytorch_checkpoint_model",
                    return_value=(object(), object(), fake_meta_match),
                ),
                mock.patch(
                    "vep_train.eval_disjoint_dev.load_disjoint_dev_dataset",
                    return_value=fake_ds,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "--fold-override vs dev manifest"):
                    evaluate_disjoint_dev(
                        dev_dir=root / "dev",
                        checkpoint_path=root / "v2.pt",
                        pvvshd_subdir="pvvshd02",
                        fold_override=ov_path,
                    )

    def test_v2_backwards_compat_and_v3_allowed_val_folds_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            _write_v2_corpus(shard_dir, fold_ids=[0, 1, 2])

            # 1. Legacy v2 (num_folds=5, no allowed_val_folds) remains 100% compatible.
            v2_path = _build_override_json(
                shard_dir, [[0, 1, 4]], out_path=root / "fold_override_v2.json", num_folds=5
            )
            ov_v2 = load_fold_override(v2_path, expected_num_folds=None)
            self.assertEqual(ov_v2.num_folds, 5)
            self.assertIsNone(ov_v2.allowed_val_folds)
            for f in range(5):
                ov_v2.validate_val_fold(f)
            with self.assertRaisesRegex(ValueError, "out of range"):
                ov_v2.validate_val_fold(5)

            # 2. Option-A v3 (num_folds=2, allowed_val_folds=[1]) passes val_fold=1 and rejects val_fold=0.
            v3_path = _build_override_json(
                shard_dir,
                [[0, 0, 1]],
                out_path=root / "fold_override_v3.json",
                num_folds=2,
                allowed_val_folds=[1],
            )
            ov_v3 = load_fold_override(v3_path, expected_num_folds=None)
            self.assertEqual(ov_v3.num_folds, 2)
            self.assertEqual(ov_v3.allowed_val_folds, (1,))
            self.assertEqual(ov_v3.to_metadata_dict()["allowed_val_folds"], [1])
            ov_v3.validate_val_fold(1)
            with self.assertRaisesRegex(ValueError, "forbidden by fold override"):
                ov_v3.validate_val_fold(0)
            with self.assertRaisesRegex(ValueError, "out of range"):
                ov_v3.validate_val_fold(2)
            with self.assertRaisesRegex(ValueError, "expected integer"):
                ov_v3.validate_val_fold(True)  # type: ignore[arg-type]

            # 3. Malformed allowed_val_folds fail closed at load time.
            base = json.loads(v3_path.read_text(encoding="utf-8"))
            for label, bad_val in [
                ("empty", []),
                ("all_folds", [0, 1]),
                ("bool_val", [True]),
                ("out_of_range", [2]),
                ("duplicate", [1, 1]),
                ("not_list", 1),
            ]:
                bad_p = root / f"bad_allowed_{label}.json"
                bad_p.write_text(
                    json.dumps({**base, "allowed_val_folds": bad_val}), encoding="utf-8"
                )
                with self.assertRaises(ValueError, msg=f"expected failure for {label}"):
                    load_fold_override(bad_p)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for train_v2 allowed_val_folds test")
    def test_train_v2_accepts_v3_val_fold_1_and_rejects_val_fold_0(self) -> None:
        from vep_train.train_v2 import (
            IndependentTowerKind,
            Struct3dTowerV2Config,
            V2TrainConfig,
            run_v2_smoke_step,
            scan_v2_corpus_metadata,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_dir = root / "shards"
            shard_dir.mkdir()
            _write_v2_corpus(shard_dir, fold_ids=[0, 1, 2])
            v3_path = _build_override_json(
                shard_dir,
                [[0, 0, 1]],
                out_path=root / "fold_override_v3.json",
                num_folds=2,
                allowed_val_folds=[1],
            )
            _, train_metas = scan_v2_corpus_metadata(
                shard_dir,
                tower_kind=IndependentTowerKind.STRUCT_3D,
                folds={0},
                fold_override=v3_path,
            )
            self.assertEqual(len(train_metas), 2)
            bad_cfg = V2TrainConfig(
                tower_kind=IndependentTowerKind.STRUCT_3D,
                val_fold=0,
                fold_override=str(v3_path),
            )
            with self.assertRaisesRegex(ValueError, "forbidden by fold override"):
                run_v2_smoke_step(
                    shards_dir=shard_dir,
                    model_cfg=Struct3dTowerV2Config(d_model=32, num_layers=1, max_partner_nodes=16),
                    train_cfg=bad_cfg,
                )


if __name__ == "__main__":
    unittest.main()
