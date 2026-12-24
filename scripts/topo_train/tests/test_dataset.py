# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy PVTSHD01 shard loader, integrity, CV disjointness, and dropout tests."""

from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from topo_train.constants import (
    ALPHA_LOOP_MASK,
    ALPHA_TM_MASK,
    ALPHA_WILDCARD_MASK,
    BETA_OMP_MASK,
    FEATURE_DIM_V1,
    FEATURE_DIM_V2,
    IDX_HAS_MSA,
    MSA_PROFILE_CHANNELS,
    OMP_LOOP_MASK,
    OMP_WILDCARD_MASK,
    PVTSHD_HEADER_BYTES,
    PVTSHD_MAGIC,
    PVTSHD_NUM_SECTIONS,
    PVTSHD_RECORD_BYTES,
    PVTSHD_SECTION_ALIGN,
    PVTSHD_V2_MAGIC,
    PVTSHD_V2_VERSION,
    PVTSHD_VERSION,
    RAW_TOPO_RECORD_DTYPE,
    SLICE_3D,
    SLICE_3D_V2,
    SLICE_MSA,
    STRUCT_3D_CHANNELS,
    STRUCT_3D_CHANNELS_V2,
    ClusterSourceKind,
    CoarseTaxonomy,
    ColFlags,
    CrfState,
    FeatureConfig,
    LabelSourceTier,
    ModalityRegime,
    PresenceFlags,
    SlabSourceKind,
    TopoProteinClass,
    V5SupervisionFlags,
    neff_to_confidence,
)
from topo_train.crf import CrfGrammar
from topo_train.dataset import (
    ClusterBalancedEpochSampler,
    ModalityDropoutConfig,
    ProteinIndexRef,
    SamplerConfig,
    TopoShardCorpus,
    apply_silver_slab_non_tm_mask,
    build_protein_feature_array,
    collate_protein_batch,
    crc32c,
    ensure_mask_satisfiable_for_min_tm_duration,
    open_pvtshd_shard,
    verify_mask_satisfiable_with_min_tm_duration,
)

_HEADER_PREFIX_STRUCT = struct.Struct("<8sIIIIQHHI20sI")
_SECTION_DESC_STRUCT = struct.Struct("<QQII")


def _align64(n: int) -> int:
    return (n + (PVTSHD_SECTION_ALIGN - 1)) & ~(PVTSHD_SECTION_ALIGN - 1)


def _write_synthetic_shard_dir(
    out_dir: Path,
    records_spec: Sequence[Mapping[str, Any]],
    *,
    format_magic: bytes = PVTSHD_MAGIC,
    format_version: int = PVTSHD_VERSION,
    struct3d_channels: int = STRUCT_3D_CHANNELS,
    manifest_magic: str | None = None,
    manifest_version: int | None = None,
    manifest_s3d_ch: int | None = None,
) -> tuple[Path, Path]:
    """Writes a byte-exact PVTSHD01/02/03 shard_000.pvtshd and manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_rec = len(records_spec)
    records = np.zeros(num_rec, dtype=RAW_TOPO_RECORD_DTYPE)
    acc_offsets = [0]
    acc_bytes = bytearray()
    aa_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    flag_parts: list[np.ndarray] = []
    msa_parts: list[np.ndarray] = []
    s3d_parts: list[np.ndarray] = []

    res_cursor = 0
    for idx, spec in enumerate(records_spec):
        seq_len = int(spec["seq_len"])
        acc = str(spec["acc"]).encode("utf-8")
        acc_bytes.extend(acc)
        acc_offsets.append(len(acc_bytes))

        rec = records[idx]
        rec["res_offset"] = res_cursor
        rec["seq_hash64"] = int(spec["seq_hash64"])
        rec["cluster_id"] = int(spec["cluster_id"])
        rec["sprot_cluster_id"] = 0xFFFFFFFF
        rec["tax_id"] = 9606
        rec["msa_depth"] = 10
        rec["n_eff"] = float(spec.get("n_eff", 5.0))
        rec["slab_orientation_score"] = float(spec.get("slab_orientation_score", 0.0))
        rec["seq_len"] = seq_len
        rec["cleavage_pos"] = int(spec.get("cleavage_pos", 0))
        rec["presence_flags"] = int(spec.get("presence_flags", 0))
        rec["tm_span_count"] = int(spec.get("tm_span_count", 0))
        rec["primary_class"] = int(spec["primary_class"])
        rec["label_tier"] = int(spec.get("label_tier", LabelSourceTier.GOLD_269))
        rec["coarse_tax"] = int(spec.get("coarse_tax", CoarseTaxonomy.EUK))
        rec["cv_fold"] = int(spec["cv_fold"])
        rec["afdb_mean_plddt"] = 90
        rec["slab_source"] = int(SlabSourceKind.NONE)
        rec["cluster_source"] = int(ClusterSourceKind.UNIREF30)
        rec["lineage_tax6"] = int(spec.get("lineage_tax6", 0))
        rec["loc10_mask"] = int(spec.get("loc10_mask", 0))
        rec["mem_assoc4_mask"] = int(spec.get("mem_assoc4_mask", 0))
        if "v5_supervision_flags" in spec:
            rec["v5_supervision_flags"] = int(spec["v5_supervision_flags"])
        elif format_version >= 4:
            v5_flags = int(V5SupervisionFlags.HAS_TOPOLOGY_CRF_LABEL)
            if int(rec["loc10_mask"]) != 0:
                v5_flags |= int(V5SupervisionFlags.HAS_LOC10_LABEL)
            if int(rec["mem_assoc4_mask"]) != 0:
                v5_flags |= int(V5SupervisionFlags.HAS_MEM_ASSOC4_LABEL)
            rec["v5_supervision_flags"] = v5_flags
        else:
            rec["v5_supervision_flags"] = 0
        if "reserved_v4" in spec:
            rec["reserved_v4"] = np.asarray(spec["reserved_v4"], dtype=np.uint8)

        aa_custom = spec.get("aa_u8")
        if aa_custom is not None:
            aa_parts.append(np.asarray(aa_custom, dtype=np.uint8))
        else:
            aa_parts.append(np.full(seq_len, idx % 20, dtype=np.uint8))
        mask_arr = spec.get("label_masks")
        if mask_arr is None:
            mask_parts.append(np.full(seq_len, 1 << int(CrfState.INSIDE), dtype="<u2"))
        else:
            mask_parts.append(np.asarray(mask_arr, dtype="<u2"))
        flags_custom = spec.get("col_flags_u8")
        if flags_custom is not None:
            flag_parts.append(np.asarray(flags_custom, dtype=np.uint8))
        else:
            flag_parts.append(
                np.full(seq_len, int(ColFlags.HAS_MSA_COL | ColFlags.HAS_3D_COL), dtype=np.uint8)
            )
        msa_custom = spec.get("msa_profile")
        if msa_custom is not None:
            msa = np.asarray(msa_custom, dtype="<f4")
        else:
            msa = np.full((seq_len, MSA_PROFILE_CHANNELS), 0.05, dtype="<f4")
            msa[:, 20] = 0.1
            msa[:, 21] = 0.5
        msa_parts.append(msa)
        s3d_custom = spec.get("struct_3d")
        if s3d_custom is not None:
            s3d = np.asarray(s3d_custom, dtype="<f4")
        else:
            s3d = np.zeros((seq_len, struct3d_channels), dtype="<f4")
            s3d[:, 0] = 1.0
            s3d[:, 3] = 0.5
            s3d[:, 4] = 0.9
            s3d[:, 5] = 1.0
            if struct3d_channels == STRUCT_3D_CHANNELS_V2:
                s3d[:, 6] = 0.25
                s3d[:, 7] = -0.40
                s3d[:, 8] = 0.75
                s3d[:, 9] = 0.0
        s3d_parts.append(s3d)
        res_cursor += seq_len

    payloads = [
        (records.tobytes(), 64),
        (np.asarray(acc_offsets, dtype="<u4").tobytes(), 4),
        (bytes(acc_bytes), 1),
        (np.concatenate(aa_parts).tobytes() if aa_parts else b"", 1),
        (np.concatenate(mask_parts).tobytes() if mask_parts else b"", 2),
        (np.concatenate(flag_parts).tobytes() if flag_parts else b"", 1),
        (np.concatenate(msa_parts, axis=0).tobytes() if msa_parts else b"", 4),
        (np.concatenate(s3d_parts, axis=0).tobytes() if s3d_parts else b"", 4),
    ]

    cursor = PVTSHD_HEADER_BYTES
    sec_descs = bytearray()
    offsets: list[int] = []
    for raw_bytes, elem_size in payloads:
        cursor = _align64(cursor)
        offsets.append(cursor)
        sec_descs.extend(_SECTION_DESC_STRUCT.pack(cursor, len(raw_bytes), crc32c(raw_bytes), elem_size))
        cursor += _align64(len(raw_bytes))

    hdr_prefix_no_crc = _HEADER_PREFIX_STRUCT.pack(
        format_magic,
        format_version,
        0,
        num_rec,
        0,
        res_cursor,
        MSA_PROFILE_CHANNELS,
        struct3d_channels,
        PVTSHD_NUM_SECTIONS,
        b"\x00" * 20,
        0,
    )
    hdr_crc = crc32c(sec_descs, init=crc32c(hdr_prefix_no_crc[:60]))
    hdr_prefix = _HEADER_PREFIX_STRUCT.pack(
        format_magic,
        format_version,
        0,
        num_rec,
        0,
        res_cursor,
        MSA_PROFILE_CHANNELS,
        struct3d_channels,
        PVTSHD_NUM_SECTIONS,
        b"\x00" * 20,
        hdr_crc,
    )

    buf = bytearray(hdr_prefix + sec_descs)
    for (raw_bytes, _), off in zip(payloads, offsets, strict=True):
        if off > len(buf):
            buf.extend(b"\x00" * (off - len(buf)))
        buf.extend(raw_bytes)
        padded = _align64(len(buf))
        if padded > len(buf):
            buf.extend(b"\x00" * (padded - len(buf)))

    shard_path = out_dir / "shard_000.pvtshd"
    shard_path.write_bytes(buf)
    sha_hex = hashlib.sha256(buf).hexdigest()

    manifest = {
        "format_magic": manifest_magic if manifest_magic is not None else format_magic.decode("ascii"),
        "format_version": manifest_version if manifest_version is not None else format_version,
        "record_byte_size": PVTSHD_RECORD_BYTES,
        "header_byte_size": PVTSHD_HEADER_BYTES,
        "msa_channels": MSA_PROFILE_CHANNELS,
        "struct3d_channels": manifest_s3d_ch if manifest_s3d_ch is not None else struct3d_channels,
        "crf_grammar": CrfGrammar.canonical().to_manifest_dict(),
        "shards": [
            {
                "filename": "shard_000.pvtshd",
                "shard_index": 0,
                "num_records": num_rec,
                "total_residues": res_cursor,
                "byte_len": len(buf),
                "sha256_hex": sha_hex,
                "header_crc32c": hdr_crc,
            }
        ],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return shard_path, manifest_path


class TestTopoShardDataset(unittest.TestCase):
    def _sample_specs(self) -> list[dict[str, object]]:
        return [
            {
                "acc": "P00001",
                "seq_len": 40,
                "seq_hash64": 1001,
                "cluster_id": 10,
                "primary_class": TopoProteinClass.GLOBULAR,
                "cv_fold": 0,
            },
            {
                "acc": "P00002",
                "seq_len": 50,
                "seq_hash64": 1002,
                "cluster_id": 11,
                "primary_class": TopoProteinClass.GLOBULAR,
                "cv_fold": 1,
            },
            {
                "acc": "P00003",
                "seq_len": 60,
                "seq_hash64": 1003,
                "cluster_id": 12,
                "primary_class": TopoProteinClass.SEC_SPI,
                "cv_fold": 2,
                "cleavage_pos": 20,
                "presence_flags": int(PresenceFlags.HAS_SEC_SPI | PresenceFlags.HAS_EXACT_CLEAVAGE),
            },
            {
                "acc": "P00004",
                "seq_len": 80,
                "seq_hash64": 1004,
                "cluster_id": 13,
                "primary_class": TopoProteinClass.ALPHA_TM,
                "label_tier": LabelSourceTier.SILVER_SLAB_3D,
                "cv_fold": 3,
            },
        ]

    def test_zero_copy_roundtrip_and_disjoint_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_synthetic_shard_dir(d, self._sample_specs())
            with TopoShardCorpus(d, verify_sha256=True, verify_section_crc32c=True) as corpus:
                shard = corpus.shards[0]
                self.assertFalse(shard.records.flags.owndata)
                self.assertFalse(shard.msa_profile_f32.flags.owndata)
                self.assertFalse(shard.struct_3d_f32.flags.owndata)
                self.assertEqual(shard.accession(0), "P00001")
                self.assertEqual(shard.accession(3), "P00004")

                train_refs, val_refs = corpus.split_train_val(val_fold=0)
                self.assertEqual(len(val_refs), 1)
                self.assertEqual(len(train_refs), 3)

                # Modality regimes zeroing parity
                f_1d, _ = build_protein_feature_array(corpus, val_refs[0], regime=ModalityRegime.SEQ_1D_ONLY)
                self.assertEqual(float(np.abs(f_1d[:, SLICE_MSA]).max()), 0.0)
                self.assertEqual(float(np.abs(f_1d[:, IDX_HAS_MSA]).max()), 0.0)
                self.assertEqual(float(np.abs(f_1d[:, SLICE_3D]).max()), 0.0)

                f_all, _ = build_protein_feature_array(corpus, val_refs[0], regime=ModalityRegime.SEQ_1D_MSA_3D)
                self.assertAlmostEqual(
                    float(f_all[:, IDX_HAS_MSA].min()), neff_to_confidence(val_refs[0].n_eff), places=5
                )
                self.assertEqual(float(f_all[:, SLICE_3D][:, 5].min()), 1.0)

                # Adversarial missing-N-term-3D guard zeros 0..30 only
                f_adv, _ = build_protein_feature_array(
                    corpus, val_refs[0], regime=ModalityRegime.SEQ_1D_3D, adversarial_mask_nterm_3d_aa=30
                )
                self.assertEqual(float(np.abs(f_adv[:30, SLICE_3D]).max()), 0.0)
                self.assertEqual(float(f_adv[30:, SLICE_3D][:, 5].min()), 1.0)

                # Contiguous 3D span masking zeros a non-empty strict sub-span when p_span_mask_3d=1.0
                rng = np.random.default_rng(1)
                drop_cfg = ModalityDropoutConfig(p_drop_msa=0.0, p_drop_3d=0.0, p_span_mask_3d=1.0, p_drop_tax=0.0)
                f_span, _ = build_protein_feature_array(corpus, val_refs[0], dropout_cfg=drop_cfg, rng=rng)
                has3d_col = f_span[:, SLICE_3D][:, 5]
                self.assertGreater(int(np.sum(has3d_col == 0.0)), 0)
                self.assertGreater(int(np.sum(has3d_col == 1.0)), 0)
                # Release temporary mmap-backed label_mask view before closing corpus
                del _

                # Sampler determinism & token budget
                sampler = ClusterBalancedEpochSampler(
                    train_refs, config=SamplerConfig(epoch_samples=16, max_tokens_per_batch=150, max_batch_size=4), seed=42
                )
                b1 = sampler.sample_epoch_batches(0)
                b2 = sampler.sample_epoch_batches(0)
                self.assertEqual([[r.rec_idx for r in b] for b in b1], [[r.rec_idx for r in b] for b in b2])
                self.assertEqual(sum(len(b) for b in b1), 16)
                for b in b1:
                    self.assertLessEqual(len(b), 4)
                    if len(b) > 1:
                        self.assertLessEqual(len(b) * max(r.seq_len for r in b), 150)

    def test_cv_leakage_detected_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            specs = self._sample_specs()
            specs[1]["cluster_id"] = specs[0]["cluster_id"]  # leak same cluster into fold 0 and fold 1
            _write_synthetic_shard_dir(d, specs)
            with TopoShardCorpus(d) as corpus:
                with self.assertRaisesRegex(ValueError, "CV leakage"):
                    corpus.split_train_val(val_fold=0, recompute_transitive_folds=False)
                # Transitive closure merges identical clusters/hashes cleanly with zero overlap
                train_refs, val_refs = corpus.split_train_val(val_fold=0, recompute_transitive_folds=True)
                self.assertEqual(len(train_refs) + len(val_refs), len(specs))
                self.assertEqual(
                    {r.seq_hash64 for r in train_refs} & {r.seq_hash64 for r in val_refs},
                    set(),
                )

    def test_corrupted_shards_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shard_path, _ = _write_synthetic_shard_dir(d, self._sample_specs())
            raw = bytearray(shard_path.read_bytes())

            # 1. Flip a byte inside Section 0 (records) payload -> section CRC fails
            bad1 = d / "bad_sha.pvtshd"
            mut = bytearray(raw)
            mut[256] ^= 0xFF
            bad1.write_bytes(mut)
            with self.assertRaisesRegex(ValueError, "CRC32C mismatch"):
                open_pvtshd_shard(bad1, verify_section_crc32c=True)

            # 2. Truncated header
            bad2 = d / "trunc.pvtshd"
            bad2.write_bytes(raw[:100])
            with self.assertRaisesRegex(ValueError, "truncated"):
                open_pvtshd_shard(bad2)

            # 3. Corrupted record with seq_len == 0 (rebuild header CRC so relational validator catches it)
            specs_zero = self._sample_specs()
            specs_zero[0]["seq_len"] = 0
            d_zero = d / "zero_len"
            sp_zero, _ = _write_synthetic_shard_dir(d_zero, specs_zero)
            with self.assertRaisesRegex(ValueError, "seq_len == 0"):
                open_pvtshd_shard(sp_zero)

            # 4. Out-of-range primary_class discriminant
            specs_cls = self._sample_specs()
            specs_cls[0]["primary_class"] = 9
            d_cls = d / "bad_cls"
            sp_cls, _ = _write_synthetic_shard_dir(d_cls, specs_cls)
            with self.assertRaisesRegex(ValueError, "primary_class"):
                open_pvtshd_shard(sp_cls)

            # 5. Invalid label_mask_u16 == 0
            specs_mask = self._sample_specs()
            specs_mask[0]["label_masks"] = np.zeros(40, dtype="<u2")
            d_mask = d / "bad_mask"
            sp_mask, _ = _write_synthetic_shard_dir(d_mask, specs_mask)
            with self.assertRaisesRegex(ValueError, "label_mask_u16"):
                open_pvtshd_shard(sp_mask)

    def test_pvtshd02_10ch_dual_read_and_gold269_cleavage_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            specs = self._sample_specs()
            specs[2]["presence_flags"] = int(
                PresenceFlags.HAS_SEC_SPI
                | PresenceFlags.HAS_EXACT_CLEAVAGE
                | PresenceFlags.HAS_GOLD269_CLEAVAGE
            )
            _write_synthetic_shard_dir(
                d,
                specs,
                format_magic=PVTSHD_V2_MAGIC,
                format_version=PVTSHD_V2_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V2,
            )
            with TopoShardCorpus(d, verify_sha256=True, verify_section_crc32c=True) as corpus:
                self.assertEqual(corpus.format_version, PVTSHD_V2_VERSION)
                self.assertEqual(corpus.struct3d_channels, STRUCT_3D_CHANNELS_V2)
                self.assertEqual(corpus.feature_dim, FEATURE_DIM_V2)

                shard = corpus.shards[0]
                self.assertEqual(shard.format_version, PVTSHD_V2_VERSION)
                self.assertEqual(shard.struct3d_channels, STRUCT_3D_CHANNELS_V2)
                self.assertFalse(shard.struct_3d_f32.flags.owndata)
                self.assertEqual(shard.struct_3d_f32.shape, (230, STRUCT_3D_CHANNELS_V2))

                # Verify HAS_GOLD269_CLEAVAGE bit 14 is readable on ProteinIndexRef
                self.assertNotEqual(
                    corpus.refs[2].presence_flags & int(PresenceFlags.HAS_GOLD269_CLEAVAGE),
                    0,
                )
                self.assertEqual(
                    corpus.refs[0].presence_flags & int(PresenceFlags.HAS_GOLD269_CLEAVAGE),
                    0,
                )

                # Default FeatureConfig disables 3D slab channels (59-ch) even on PVTSHD02
                f_default, _ = build_protein_feature_array(
                    corpus, corpus.refs[0], regime=ModalityRegime.SEQ_1D_MSA_3D
                )
                self.assertEqual(f_default.shape, (40, FEATURE_DIM_V1))

                # Opt-in legacy 63-channel feature construction & 10-channel 3D slab values
                slab_cfg = FeatureConfig(use_slab_channels=True)
                f_all, _ = build_protein_feature_array(
                    corpus,
                    corpus.refs[0],
                    regime=ModalityRegime.SEQ_1D_MSA_3D,
                    feature_cfg=slab_cfg,
                )
                self.assertEqual(f_all.shape, (40, FEATURE_DIM_V2))
                self.assertAlmostEqual(float(f_all[0, SLICE_3D_V2][6]), 0.25, places=6)
                self.assertAlmostEqual(float(f_all[0, SLICE_3D_V2][7]), -0.40, places=6)
                self.assertAlmostEqual(float(f_all[0, SLICE_3D_V2][8]), 0.75, places=6)
                self.assertAlmostEqual(float(f_all[0, SLICE_3D_V2][9]), 0.0, places=6)

                # Verify 1D-only zeros ALL 10 3D channels including ch6..9
                f_1d, _ = build_protein_feature_array(
                    corpus,
                    corpus.refs[0],
                    regime=ModalityRegime.SEQ_1D_ONLY,
                    feature_cfg=slab_cfg,
                )
                self.assertEqual(f_1d.shape, (40, FEATURE_DIM_V2))
                self.assertEqual(float(np.abs(f_1d[:, SLICE_3D_V2]).max()), 0.0)

                # Verify adversarial N-term 3D mask zeros ch0..9 on 0..20 only
                f_adv, _ = build_protein_feature_array(
                    corpus,
                    corpus.refs[0],
                    regime=ModalityRegime.SEQ_1D_3D,
                    adversarial_mask_nterm_3d_aa=20,
                    feature_cfg=slab_cfg,
                )
                self.assertEqual(float(np.abs(f_adv[:20, SLICE_3D_V2]).max()), 0.0)
                self.assertAlmostEqual(float(f_adv[20, SLICE_3D_V2][8]), 0.75, places=6)
                del _

                batch = collate_protein_batch(
                    corpus,
                    corpus.refs[:2],
                    regime=ModalityRegime.SEQ_1D_MSA_3D,
                    feature_cfg=slab_cfg,
                )
                self.assertEqual(tuple(batch.features.shape), (2, 50, FEATURE_DIM_V2))

    def test_pvtshd_mismatched_version_and_channels_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            specs = self._sample_specs()

            # 1. PVTSHD02 claiming 6 3D channels fails closed
            sp_bad_v2, _ = _write_synthetic_shard_dir(
                d / "bad_v2_6ch",
                specs,
                format_magic=PVTSHD_V2_MAGIC,
                format_version=PVTSHD_V2_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS,
            )
            with self.assertRaisesRegex(ValueError, "unexpected channel dims"):
                open_pvtshd_shard(sp_bad_v2)

            # 2. PVTSHD01 claiming 10 3D channels fails closed
            sp_bad_v1, _ = _write_synthetic_shard_dir(
                d / "bad_v1_10ch",
                specs,
                format_magic=PVTSHD_MAGIC,
                format_version=PVTSHD_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V2,
            )
            with self.assertRaisesRegex(ValueError, "unexpected channel dims"):
                open_pvtshd_shard(sp_bad_v1)

            # 3. Non-finite float in PVTSHD02 ch7 fails closed
            specs_nan = self._sample_specs()
            nan_s3d = np.zeros((40, STRUCT_3D_CHANNELS_V2), dtype="<f4")
            nan_s3d[5, 7] = np.nan
            specs_nan[0]["struct_3d"] = nan_s3d
            sp_nan, _ = _write_synthetic_shard_dir(
                d / "bad_v2_nan",
                specs_nan,
                format_magic=PVTSHD_V2_MAGIC,
                format_version=PVTSHD_V2_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS_V2,
            )
            with self.assertRaisesRegex(ValueError, "non-finite value in struct_3d_f32"):
                open_pvtshd_shard(sp_nan)

            # 4. Mixed v1 shard under v2 manifest fails closed
            mixed_dir = d / "mixed_corpus"
            _write_synthetic_shard_dir(
                mixed_dir,
                specs,
                format_magic=PVTSHD_MAGIC,
                format_version=PVTSHD_VERSION,
                struct3d_channels=STRUCT_3D_CHANNELS,
                manifest_magic="PVTSHD02",
                manifest_version=PVTSHD_V2_VERSION,
                manifest_s3d_ch=STRUCT_3D_CHANNELS_V2,
            )
            with self.assertRaisesRegex(ValueError, "mismatches manifest"):
                TopoShardCorpus(mixed_dir, verify_sha256=True)

            # 5. Legacy PVTSHD01 corpus still reports feature_dim == 59
            v1_dir = d / "v1_ok"
            _write_synthetic_shard_dir(v1_dir, specs)
            with TopoShardCorpus(v1_dir, verify_sha256=True) as v1_corpus:
                self.assertEqual(v1_corpus.format_version, PVTSHD_VERSION)
                self.assertEqual(v1_corpus.struct3d_channels, STRUCT_3D_CHANNELS)
                self.assertEqual(v1_corpus.feature_dim, FEATURE_DIM_V1)

    def test_silver_slab_non_tm_partial_masking_idempotence_and_gold_strictness(self) -> None:
        # 1. SilverSlab3d AlphaTM: collar [28..30) and [50..52) stay ALPHA_LOOP_MASK; >=3 aa widen.
        alpha_raw = np.full((100,), ALPHA_LOOP_MASK, dtype=np.uint16)
        alpha_raw[30:50] = ALPHA_TM_MASK
        ref_alpha_silver = ProteinIndexRef(
            shard_idx=0,
            rec_idx=0,
            seq_len=100,
            primary_class=int(TopoProteinClass.ALPHA_TM),
            label_tier=int(LabelSourceTier.SILVER_SLAB_3D),
            coarse_tax=int(CoarseTaxonomy.EUK),
            cv_fold=1,
            presence_flags=0,
            cleavage_pos=0,
            seq_hash64=1,
            cluster_key=(1, 1),
        )
        masked = apply_silver_slab_non_tm_mask(alpha_raw, ref_alpha_silver)
        self.assertEqual(int(masked[10]), ALPHA_WILDCARD_MASK)
        self.assertEqual(int(masked[27]), ALPHA_WILDCARD_MASK)
        self.assertEqual(int(masked[28]), ALPHA_LOOP_MASK)
        self.assertEqual(int(masked[29]), ALPHA_LOOP_MASK)
        self.assertEqual(int(masked[30]), ALPHA_TM_MASK)
        self.assertEqual(int(masked[49]), ALPHA_TM_MASK)
        self.assertEqual(int(masked[50]), ALPHA_LOOP_MASK)
        self.assertEqual(int(masked[51]), ALPHA_LOOP_MASK)
        self.assertEqual(int(masked[52]), ALPHA_WILDCARD_MASK)
        # Zero leakage into BetaOMP bits
        self.assertEqual(int(np.bitwise_or.reduce(masked) & OMP_WILDCARD_MASK), 0)
        # Bit-identical idempotence on already-masked shards
        masked_twice = apply_silver_slab_non_tm_mask(masked, ref_alpha_silver)
        self.assertTrue(np.array_equal(masked, masked_twice))

        # 2. SilverSlab3d BetaOMP: barrel [25..80) widens >=3 aa from strands; outside stays OMP_LOOP_MASK.
        beta_raw = np.full((100,), OMP_LOOP_MASK, dtype=np.uint16)
        beta_raw[25:35] = BETA_OMP_MASK
        beta_raw[70:80] = BETA_OMP_MASK
        ref_beta_silver = ProteinIndexRef(
            shard_idx=0,
            rec_idx=1,
            seq_len=100,
            primary_class=int(TopoProteinClass.BETA_OMP),
            label_tier=int(LabelSourceTier.SILVER_SLAB_3D),
            coarse_tax=int(CoarseTaxonomy.BAC),
            cv_fold=1,
            presence_flags=0,
            cleavage_pos=0,
            seq_hash64=2,
            cluster_key=(1, 2),
        )
        b_masked = apply_silver_slab_non_tm_mask(beta_raw, ref_beta_silver)
        self.assertEqual(int(b_masked[5]), OMP_LOOP_MASK)
        self.assertEqual(int(b_masked[35]), OMP_LOOP_MASK)
        self.assertEqual(int(b_masked[36]), OMP_LOOP_MASK)
        self.assertEqual(int(b_masked[37]), OMP_WILDCARD_MASK)
        self.assertEqual(int(b_masked[67]), OMP_WILDCARD_MASK)
        self.assertEqual(int(b_masked[68]), OMP_LOOP_MASK)
        self.assertEqual(int(b_masked[69]), OMP_LOOP_MASK)
        self.assertEqual(int(b_masked[90]), OMP_LOOP_MASK)
        self.assertEqual(int(np.bitwise_or.reduce(b_masked) & ALPHA_WILDCARD_MASK), 0)
        self.assertTrue(np.array_equal(b_masked, apply_silver_slab_non_tm_mask(b_masked, ref_beta_silver)))

        # 3. Gold269 & SilverNonRule receive ZERO widening.
        for tier in (LabelSourceTier.GOLD_269, LabelSourceTier.SILVER_NON_RULE):
            ref_strict = ProteinIndexRef(
                shard_idx=0,
                rec_idx=2,
                seq_len=100,
                primary_class=int(TopoProteinClass.ALPHA_TM),
                label_tier=int(tier),
                coarse_tax=int(CoarseTaxonomy.EUK),
                cv_fold=1,
                presence_flags=0,
                cleavage_pos=0,
                seq_hash64=3,
                cluster_key=(1, 3),
            )
            self.assertTrue(np.array_equal(apply_silver_slab_non_tm_mask(alpha_raw, ref_strict), alpha_raw))

    def test_duration_10_mask_satisfiability_and_relaxation_edge_cases(self) -> None:
        grammar = CrfGrammar.canonical()
        # 1. Interior 6-aa TM span under D=10
        m_int = np.full((50,), ALPHA_LOOP_MASK, dtype=np.uint16)
        m_int[20:26] = ALPHA_TM_MASK
        self.assertFalse(verify_mask_satisfiable_with_min_tm_duration(m_int, grammar, 10))
        r_int = ensure_mask_satisfiable_for_min_tm_duration(
            m_int, int(TopoProteinClass.ALPHA_TM), grammar, 10
        )
        self.assertTrue(verify_mask_satisfiable_with_min_tm_duration(r_int, grammar, 10))

        # 2. Boundary-clipped 6-aa TM span at start=0
        m_clip = np.full((30,), ALPHA_LOOP_MASK, dtype=np.uint16)
        m_clip[0:6] = ALPHA_TM_MASK
        r_clip = ensure_mask_satisfiable_for_min_tm_duration(
            m_clip, int(TopoProteinClass.ALPHA_TM), grammar, 10
        )
        self.assertTrue(verify_mask_satisfiable_with_min_tm_duration(r_clip, grammar, 10))

        # 3. 0-gap adjacent 10 aa + 10 aa junction (directed In->Out + Out->In with junction wildcard)
        m_adj = np.full((60,), 1 << int(CrfState.INSIDE), dtype=np.uint16)
        m_adj[14:23] = 1 << int(CrfState.ALPHA_TM_IN_TO_OUT)
        m_adj[23:25] = ALPHA_WILDCARD_MASK
        m_adj[25:34] = 1 << int(CrfState.ALPHA_TM_OUT_TO_IN)
        self.assertFalse(verify_mask_satisfiable_with_min_tm_duration(m_adj, grammar, 10))
        r_adj = ensure_mask_satisfiable_for_min_tm_duration(
            m_adj, int(TopoProteinClass.ALPHA_TM), grammar, 10
        )
        self.assertTrue(verify_mask_satisfiable_with_min_tm_duration(r_adj, grammar, 10))

        # 4. Degenerate L < 10 synthetic sequence never crashes OOF/training
        m_short = np.full((6,), ALPHA_TM_MASK, dtype=np.uint16)
        r_short = ensure_mask_satisfiable_for_min_tm_duration(
            m_short, int(TopoProteinClass.ALPHA_TM), grammar, 10
        )
        self.assertTrue(verify_mask_satisfiable_with_min_tm_duration(r_short, grammar, 10))


if __name__ == "__main__":
    unittest.main()
