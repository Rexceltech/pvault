# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fail-closed external fold-override loader (`PVVSHD_FOLD_OVERRIDE_V2`, zero `torch`)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from ..constants import FoldId

if TYPE_CHECKING:
    pass

FOLD_OVERRIDE_SCHEMA_VERSION: Final[str] = "PVVSHD_FOLD_OVERRIDE_V2"


def compute_seq_hash64_sha256(seq_hash64: npt.NDArray[np.uint64]) -> str:
    return hashlib.sha256(np.ascontiguousarray(seq_hash64, dtype="<u8").tobytes()).hexdigest()


def _is_sha256_hex(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def _req_int(val: object, label: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Invalid {label}={val!r}")
    if lo is not None and val < lo:
        raise ValueError(f"Invalid {label}={val!r} (< {lo})")
    if hi is not None and val >= hi:
        raise ValueError(f"Invalid {label}={val!r} (>= {hi})")
    return val


@dataclass(frozen=True, slots=True)
class ShardFoldOverride:
    shard_index: int
    filename: str
    num_records: int
    seq_hash64_sha256: str
    fold_ids: tuple[FoldId, ...]


@dataclass(frozen=True, slots=True)
class FoldOverrideMap:
    """Immutable, fail-closed fold-override artifact loaded from `fold_override_v3.json`."""

    path: Path
    sha256_hex: str
    schema_version: str
    num_folds: int
    total_records: int
    num_shards: int
    source_manifest_sha256: str | None
    shards: tuple[ShardFoldOverride, ...]
    by_filename: dict[str, ShardFoldOverride]
    allowed_val_folds: tuple[FoldId, ...] | None = None

    def validate_val_fold(self, val_fold: int) -> None:
        vf = _req_int(val_fold, f"val_fold ({self.path})", lo=0, hi=self.num_folds)
        if self.allowed_val_folds is not None and vf not in self.allowed_val_folds:
            raise ValueError(
                f"val_fold={vf} forbidden by {self.path}: allowed={[int(f) for f in self.allowed_val_folds]}"
            )

    def validate_manifest(
        self,
        shard_files: Sequence[str],
        *,
        manifest_bytes: bytes | None = None,
        expected_record_counts: Sequence[int] | None = None,
    ) -> None:
        if len(shard_files) != self.num_shards:
            raise ValueError(f"fold-override shard count mismatch ({self.path}): {self.num_shards} != {len(shard_files)}")
        if manifest_bytes is not None and self.source_manifest_sha256 is not None:
            actual = hashlib.sha256(manifest_bytes).hexdigest()
            if actual != self.source_manifest_sha256:
                raise ValueError(f"fold-override source_manifest_sha256 mismatch: {self.source_manifest_sha256} != {actual}")
        for s_idx, fname in enumerate(shard_files):
            entry = self.shards[s_idx]
            if entry.filename != fname:
                raise ValueError(f"fold-override shard[{s_idx}] filename mismatch: {entry.filename!r} != {fname!r}")
            if expected_record_counts is not None and entry.num_records != int(expected_record_counts[s_idx]):
                raise ValueError(f"fold-override shard[{s_idx}] count mismatch: {entry.num_records} != {int(expected_record_counts[s_idx])}")

    def resolve_shard_fold_ids(
        self, shard_idx: int, filename: str, seq_hash64: npt.NDArray[np.uint64]
    ) -> list[int]:
        entry = self.by_filename.get(filename)
        if entry is None:
            raise ValueError(f"fold-override ({self.path}) missing shard {filename!r} (index {shard_idx})")
        if entry.shard_index != int(shard_idx):
            raise ValueError(f"fold-override shard_index mismatch for {filename!r}: {entry.shard_index} != {shard_idx}")
        if len(seq_hash64) != entry.num_records:
            raise ValueError(f"fold-override record count mismatch in {filename!r}: {entry.num_records} != {len(seq_hash64)}")
        actual = compute_seq_hash64_sha256(seq_hash64)
        if actual != entry.seq_hash64_sha256:
            raise ValueError(f"fold-override seq_hash64 SHA-256 mismatch in {filename!r}: {entry.seq_hash64_sha256} != {actual}")
        return [int(f) for f in entry.fold_ids]

    def validate_corpus_complete(
        self,
        shard_dir: str | Path,
        shard_files: Sequence[str],
        *,
        manifest_bytes: bytes | None = None,
        verify_checksums: bool = False,
    ) -> dict[str, list[int]]:
        from .shards import PvvshdShard

        root = Path(shard_dir)
        self.validate_manifest(shard_files, manifest_bytes=manifest_bytes)
        resolved: dict[str, list[int]] = {}
        seen_total = 0
        for s_idx, fname in enumerate(shard_files):
            with PvvshdShard(root / fname, verify_checksums=verify_checksums) as shard:
                fids = self.resolve_shard_fold_ids(s_idx, fname, shard.records["seq_hash64"])
            resolved[fname] = fids
            seen_total += len(fids)
        if seen_total != self.total_records:
            raise ValueError(f"fold-override total record count mismatch ({self.path}): {self.total_records} != {seen_total}")
        return resolved

    def to_metadata_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "sha256": self.sha256_hex,
            "schema_version": self.schema_version,
            "num_folds": self.num_folds,
            "allowed_val_folds": [int(f) for f in self.allowed_val_folds] if self.allowed_val_folds is not None else None,
            "total_records": self.total_records,
            "num_shards": self.num_shards,
            "source_manifest_sha256": self.source_manifest_sha256,
        }


def load_fold_override(path: str | Path, *, expected_num_folds: int | None = None) -> FoldOverrideMap:
    """Loads and fail-closed validates a `PVVSHD_FOLD_OVERRIDE_V2` JSON file."""
    override_path = Path(path)
    if not override_path.is_file():
        raise FileNotFoundError(f"Fold override file not found: {override_path}")
    raw_bytes = override_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Fold override root must be a JSON object: {override_path}")
    if data.get("schema_version") != FOLD_OVERRIDE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported fold override schema_version={data.get('schema_version')!r}")

    num_folds = _req_int(data.get("num_folds"), "num_folds", lo=2)
    if expected_num_folds is not None and num_folds != int(expected_num_folds):
        raise ValueError(f"Fold override num_folds={num_folds} != expected {expected_num_folds}")

    allowed_val_folds: tuple[FoldId, ...] | None = None
    raw_allowed = data.get("allowed_val_folds")
    if raw_allowed is not None:
        if not isinstance(raw_allowed, list) or not raw_allowed:
            raise ValueError(f"Invalid allowed_val_folds={raw_allowed!r}")
        seen: set[int] = set()
        parsed_allowed: list[FoldId] = []
        for f_val in raw_allowed:
            fi = _req_int(f_val, "allowed_val_folds entry", lo=0, hi=num_folds)
            if fi in seen:
                raise ValueError(f"Duplicate allowed_val_folds entry {fi}")
            seen.add(fi)
            parsed_allowed.append(FoldId(fi))
        if len(parsed_allowed) >= num_folds:
            raise ValueError(f"allowed_val_folds leaves no training fold in {override_path}")
        allowed_val_folds = tuple(parsed_allowed)

    total_records = _req_int(data.get("total_records"), "total_records", lo=1)
    raw_shards = data.get("shards")
    if not isinstance(raw_shards, list) or not raw_shards:
        raise ValueError(f"Fold override missing non-empty 'shards' list: {override_path}")
    num_shards = _req_int(data.get("num_shards"), "num_shards", lo=1)
    if num_shards != len(raw_shards):
        raise ValueError(f"Fold override num_shards={num_shards} != len(shards)={len(raw_shards)}")

    source_manifest_sha: str | None = data.get("source_manifest_sha256")
    if source_manifest_sha is not None:
        if not _is_sha256_hex(source_manifest_sha):
            raise ValueError(f"Invalid source_manifest_sha256={source_manifest_sha!r}")
        source_manifest_sha = source_manifest_sha.lower()

    parsed_shards: list[ShardFoldOverride] = []
    by_filename: dict[str, ShardFoldOverride] = {}
    sum_records = 0
    for expected_idx, item in enumerate(raw_shards):
        if not isinstance(item, dict):
            raise ValueError(f"Fold override shards[{expected_idx}] must be an object")
        s_idx = _req_int(item.get("shard_index"), f"shards[{expected_idx}].shard_index", lo=0)
        if s_idx != expected_idx:
            raise ValueError(f"Fold override shards[{expected_idx}] shard_index={s_idx} != {expected_idx}")
        fname = item.get("filename")
        if not isinstance(fname, str) or not fname.strip() or fname in by_filename:
            raise ValueError(f"Fold override shards[{expected_idx}] invalid/duplicate filename={fname!r}")
        n_rec = _req_int(item.get("num_records"), f"{fname}.num_records", lo=0)
        seq_sha = item.get("seq_hash64_sha256")
        if not _is_sha256_hex(seq_sha):
            raise ValueError(f"Fold override shard {fname!r} invalid seq_hash64_sha256={seq_sha!r}")
        raw_fids = item.get("fold_ids")
        if not isinstance(raw_fids, list) or len(raw_fids) != n_rec:
            raise ValueError(f"Fold override shard {fname!r} len(fold_ids) != {n_rec}")
        fids = tuple(FoldId(_req_int(fv, f"{fname}.fold_ids[{i}]", lo=0, hi=num_folds)) for i, fv in enumerate(raw_fids))
        entry = ShardFoldOverride(s_idx, fname, n_rec, str(seq_sha).lower(), fids)
        parsed_shards.append(entry)
        by_filename[fname] = entry
        sum_records += n_rec

    if sum_records != total_records:
        raise ValueError(f"Fold override sum(num_records)={sum_records} != total_records={total_records}")
    return FoldOverrideMap(
        path=override_path, sha256_hex=sha256_hex, schema_version=FOLD_OVERRIDE_SCHEMA_VERSION,
        num_folds=num_folds, total_records=total_records, num_shards=num_shards,
        source_manifest_sha256=source_manifest_sha, shards=tuple(parsed_shards),
        by_filename=by_filename, allowed_val_folds=allowed_val_folds,
    )


def validate_fold_override_sha256_match(
    saved_sha256: str | None, current_sha256: str | None, *, context: str = "--resume"
) -> None:
    """Fails closed if checkpoint/manifest `fold_override_sha256` differs from active override."""
    norm_saved = saved_sha256.lower() if isinstance(saved_sha256, str) and saved_sha256 else None
    norm_cur = current_sha256.lower() if isinstance(current_sha256, str) and current_sha256 else None
    if norm_saved != norm_cur:
        raise ValueError(f"{context} fold_override_sha256 mismatch: saved={norm_saved!r}, current={norm_cur!r}")
