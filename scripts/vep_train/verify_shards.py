#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone zero-copy PVVSHD01 shard integrity, numerical, and zero-leakage CV verifier."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vep_train.constants import (
        MsaDepthTier,
        NO_OFFSET,
        PVVSHD_SECTION_ALIGN,
        ResidueAuxBits,
        UNMAPPED_CLUSTER_ID,
    )
    from vep_train.dataset import PvvshdShard
else:
    from .constants import (
        MsaDepthTier,
        NO_OFFSET,
        PVVSHD_SECTION_ALIGN,
        ResidueAuxBits,
        UNMAPPED_CLUSTER_ID,
    )
    from .dataset import PvvshdShard


@dataclass
class ShardVerificationSummary:
    shard_dir: str
    shards_verified: int
    total_records: int
    total_residues: int
    total_bytes: int
    zero_copy_owndata_false: bool
    overlap_u30_cid: int
    overlap_sprot_cid: int
    overlap_seq_hash64: int
    overlap_non_hub_cath_h_key: int
    overlap_non_hub_pfam_clan_id: int
    overlap_non_hub_pfam_fam_id: int


def _check_fold_map(seen: dict[int, int], leaked: set[int], key: int, fold: int) -> None:
    prev = seen.get(key)
    if prev is None:
        seen[key] = fold
    elif prev != fold:
        leaked.add(key)


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _verify_open_shard(
    shard: PvvshdShard,
    shard_path: Path,
    entry: dict,
    hub_clans: set[int],
    hub_fams: set[int],
    hub_cath: set[int],
    seen_u30: dict[int, int],
    seen_sprot: dict[int, int],
    seen_hash: dict[int, int],
    seen_cath: dict[int, int],
    seen_clan: dict[int, int],
    seen_fam: dict[int, int],
    leaked_u30: set[int],
    leaked_sprot: set[int],
    leaked_hash: set[int],
    leaked_cath: set[int],
    leaked_clan: set[int],
    leaked_fam: set[int],
) -> tuple[int, int]:
    if shard.payload_sha256.hex() != entry["payload_sha256_hex"]:
        raise ValueError(f"{shard_path}: payload_sha256_hex mismatch with manifest")

    # Assert zero-copy mmap (`owndata == False`) on every non-empty array.
    for arr in (
        shard.records,
        shard.aa_u8,
        shard.aux_site_flags_u16,
        shard.aux_cont_f16,
        shard.coord_n_ca_c_o_f32,
        shard.phylo_shells_u8,
        shard.deep_aa_target_f16,
        shard.apc_mi_row_offsets_u32,
        shard.pvtopo_posteriors_f16,
        shard.dssp_3di_u8,
        shard.hse_up_down_f16,
    ):
        if arr.flags.owndata:
            raise AssertionError(f"{shard_path}: expected zero-copy mmap (owndata == False)")

    # Assert finite values across all float32 / float16 sections.
    for name, arr in (
        ("aux_cont_f16", shard.aux_cont_f16),
        ("coord_n_ca_c_o_f32", shard.coord_n_ca_c_o_f32),
        ("coord_qual_f16", shard.coord_qual_f16),
        ("sec_conf_n_ca_c_o_f32", shard.sec_conf_n_ca_c_o_f32),
        ("phylo_tier_scalars_f16", shard.phylo_tier_scalars_f16),
        ("deep_aa_target_f16", shard.deep_aa_target_f16),
        ("phylo_kingdom_rate_f16", shard.phylo_kingdom_rate_f16),
        ("apc_mi_edge_val_f16", shard.apc_mi_edge_val_f16),
        ("pvtopo_posteriors_f16", shard.pvtopo_posteriors_f16),
        ("hse_up_down_f16", shard.hse_up_down_f16),
    ):
        if arr.size > 0 and not np.all(np.isfinite(arr)):
            raise ValueError(f"{shard_path}: non-finite values detected in {name}")

    # Validate packed DSSP (2-bit) + State3Di-v2 (5-bit in 0..=21, bit 7 == 0) and HSE in [0, 1].
    if shard.dssp_3di_u8.size > 0:
        if np.any((shard.dssp_3di_u8 & 0x80) != 0):
            raise ValueError(f"{shard_path}: dssp_3di_u8 reserved bit 7 non-zero")
        s3di_codes = (shard.dssp_3di_u8 >> 2) & 0x1F
        if np.any(s3di_codes > 21):
            raise ValueError(f"{shard_path}: dssp_3di_u8 state3di code > 21")
    if shard.hse_up_down_f16.size > 0:
        hse_f32 = shard.hse_up_down_f16.astype(np.float32)
        if np.any((hse_f32 < 0.0) | (hse_f32 > 1.0)):
            raise ValueError(f"{shard_path}: hse_up_down_f16 out of [0.0, 1.0]")

    # Vectorized simplex verification on populated shell blocks (`sum == 0` or `255`).
    if shard.phylo_shells_u8.size > 0:
        shell_sums = shard.phylo_shells_u8.sum(axis=1, dtype=np.uint32)
        if not np.all((shell_sums == 0) | (shell_sums == 255)):
            raise ValueError(f"{shard_path}: phylo_shells_u8 simplex sum not in {{0, 255}}")

    # Vectorized PVTOPO01 13-state marginal sum check (`~1.0`).
    if shard.pvtopo_posteriors_f16.size > 0:
        pv_sums = shard.pvtopo_posteriors_f16.astype(np.float32).sum(axis=1)
        if not np.all(np.abs(pv_sums - 1.0) <= 2e-2):
            raise ValueError(f"{shard_path}: pvtopo_posteriors_f16 probability sum out of tolerance")

    for r_idx in range(len(shard)):
        rec = shard.records[r_idx]
        fold = int(rec["fold_id"])
        u30 = int(rec["u30_cid"])
        sprot = int(rec["sprot_cid"])
        shash = int(rec["seq_hash64"])
        cath = int(rec["cath_h_key"])
        clan = int(rec["pfam_clan_id"])
        fam = int(rec["pfam_fam_id"])

        if u30 != UNMAPPED_CLUSTER_ID:
            _check_fold_map(seen_u30, leaked_u30, u30, fold)
        if sprot != UNMAPPED_CLUSTER_ID:
            _check_fold_map(seen_sprot, leaked_sprot, sprot, fold)
        _check_fold_map(seen_hash, leaked_hash, shash, fold)
        if cath != 0 and cath not in hub_cath:
            _check_fold_map(seen_cath, leaked_cath, cath, fold)
        if clan != 0 and clan not in hub_clans:
            _check_fold_map(seen_clan, leaked_clan, clan, fold)
        if fam != 0 and fam not in hub_fams:
            _check_fold_map(seen_fam, leaked_fam, fam, fold)

        if r_idx < 64:
            sample = shard.sample(r_idx)
            assert not sample.aa_u8.flags.owndata
            if sample.deep_aa_target_f16 is not None:
                mask = (sample.aux_site_flags_u16 & int(ResidueAuxBits.HAS_MSA_COL)) != 0
                if np.any(mask):
                    sums = sample.deep_aa_target_f16[mask].astype(np.float32).sum(axis=1)
                    if not np.all(np.abs(sums - 1.0) <= 2e-2):
                        raise ValueError(f"{shard_path}: record {r_idx} deep_aa_target_f16 sum drift")
            if int(rec["apc_row_offset"]) != NO_OFFSET:
                csr = sample.apc_mi_csr(MsaDepthTier.FULL)
                assert csr is not None
                assert not csr.row_offsets.flags.owndata
                assert not csr.edge_dst.flags.owndata
                assert not csr.edge_val_f16.flags.owndata
                assert csr.base_offset == int(csr.row_offsets[0])

    return len(shard), int(shard.total_residues)


def verify_pvvshd_corpus(shard_dir: str | Path) -> ShardVerificationSummary:
    """Independently verifies every PVVSHD01 shard sequentially one-by-one."""
    root = Path(shard_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    hub = manifest.get("hub_cap", {})
    hub_clans = set(int(x) for x in hub.get("hub_capped_pfam_clans", []))
    hub_fams = set(int(x) for x in hub.get("hub_capped_pfam_fams", []))
    hub_cath = set(int(x) for x in hub.get("hub_capped_cath_h_keys", []))

    seen_u30: dict[int, int] = {}
    seen_sprot: dict[int, int] = {}
    seen_hash: dict[int, int] = {}
    seen_cath: dict[int, int] = {}
    seen_clan: dict[int, int] = {}
    seen_fam: dict[int, int] = {}

    leaked_u30: set[int] = set()
    leaked_sprot: set[int] = set()
    leaked_hash: set[int] = set()
    leaked_cath: set[int] = set()
    leaked_clan: set[int] = set()
    leaked_fam: set[int] = set()

    total_records = 0
    total_residues = 0
    total_bytes = 0

    for entry in manifest["shards"]:
        shard_path = root / entry["filename"]
        size = shard_path.stat().st_size
        if size != int(entry["byte_len"]) or (size % PVVSHD_SECTION_ALIGN) != 0:
            raise ValueError(f"{shard_path}: byte_len mismatch ({size} != {entry['byte_len']})")
        actual_full_sha = _sha256_file_stream(shard_path)
        if actual_full_sha != entry["sha256_hex"]:
            raise ValueError(f"{shard_path}: full-file SHA-256 mismatch")

        with PvvshdShard(shard_path, verify_checksums=True) as shard:
            n_rec, n_res = _verify_open_shard(
                shard,
                shard_path,
                entry,
                hub_clans,
                hub_fams,
                hub_cath,
                seen_u30,
                seen_sprot,
                seen_hash,
                seen_cath,
                seen_clan,
                seen_fam,
                leaked_u30,
                leaked_sprot,
                leaked_hash,
                leaked_cath,
                leaked_clan,
                leaked_fam,
            )
        total_records += n_rec
        total_residues += n_res
        total_bytes += size

    summary = ShardVerificationSummary(
        shard_dir=str(root),
        shards_verified=len(manifest["shards"]),
        total_records=total_records,
        total_residues=total_residues,
        total_bytes=total_bytes,
        zero_copy_owndata_false=True,
        overlap_u30_cid=len(leaked_u30),
        overlap_sprot_cid=len(leaked_sprot),
        overlap_seq_hash64=len(leaked_hash),
        overlap_non_hub_cath_h_key=len(leaked_cath),
        overlap_non_hub_pfam_clan_id=len(leaked_clan),
        overlap_non_hub_pfam_fam_id=len(leaked_fam),
    )

    if any(
        x != 0
        for x in (
            summary.overlap_u30_cid,
            summary.overlap_sprot_cid,
            summary.overlap_seq_hash64,
            summary.overlap_non_hub_cath_h_key,
            summary.overlap_non_hub_pfam_clan_id,
            summary.overlap_non_hub_pfam_fam_id,
        )
    ):
        raise ValueError(f"Cross-fold CV leakage detected: {summary}")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify PVVSHD01 multimodal VEP training shards.")
    parser.add_argument("shard_dir", type=Path, help="Directory containing manifest.json and shard_*.pvvshd")
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args(argv)
    summary = verify_pvvshd_corpus(args.shard_dir)
    if args.json:
        print(json.dumps(asdict(summary), indent=2))
    else:
        print(
            f"[PASS] PVVSHD01 verified: {summary.shards_verified} shards, "
            f"{summary.total_records} clusters, {summary.total_residues} residues, "
            f"{summary.total_bytes / (1024**3):.3f} GiB, "
            f"zero_copy(owndata=False)={summary.zero_copy_owndata_false}, "
            f"leakage=(u30={summary.overlap_u30_cid}, sprot={summary.overlap_sprot_cid}, "
            f"hash={summary.overlap_seq_hash64}, cath={summary.overlap_non_hub_cath_h_key}, "
            f"clan={summary.overlap_non_hub_pfam_clan_id}, fam={summary.overlap_non_hub_pfam_fam_id})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
