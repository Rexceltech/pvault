"""Canonical fail-closed external fold-override loader (`PVVSHD_FOLD_OVERRIDE_V2`).

Single source of truth shared by `train_v2.py` and `eval_disjoint_dev.py` (`INV-W1-FOLD-OVERRIDE-1`).
Allows reassigning balanced 5-fold CV splits over immutable `PVVSHD01`–`PVVSHD04` shards without
rebuilding or mutating any `.pvvshd` file.

Fail-closed guarantees:
- Validates schema version, fold bounds, exact shard count & filenames, exact per-shard & total
  record counts, and exact per-shard `seq_hash64` SHA-256 digests before sampling any batch.
- Never silently falls back to embedded shard `fold_id` when `--fold-override` is supplied.
- Exposes canonical file `sha256_hex` for checkpoint persistence and `--resume` mismatch checks.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import PvvshdShard

FOLD_OVERRIDE_SCHEMA_VERSION = "PVVSHD_FOLD_OVERRIDE_V2"


def compute_seq_hash64_sha256(seq_hash64: np.ndarray) -> str:
    """Computes the canonical SHA-256 hex digest over little-endian `u64` `seq_hash64` values."""
    arr = np.ascontiguousarray(seq_hash64, dtype="<u8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _is_valid_sha256_hex(val: Any) -> bool:
    if not isinstance(val, str) or len(val) != 64:
        return False
    return all(c in "0123456789abcdefABCDEF" for c in val)


@dataclass(frozen=True)
class ShardFoldOverride:
    """Validated per-shard fold-ID override vector with exact `seq_hash64` digest binding."""

    shard_index: int
    filename: str
    num_records: int
    seq_hash64_sha256: str
    fold_ids: tuple[int, ...]


@dataclass(frozen=True)
class FoldOverrideMap:
    """Immutable, fail-closed fold-override artifact loaded from `fold_override_v2.json` / `v3.json`."""

    path: Path
    sha256_hex: str
    schema_version: str
    num_folds: int
    total_records: int
    num_shards: int
    source_manifest_sha256: str | None
    shards: tuple[ShardFoldOverride, ...]
    by_filename: dict[str, ShardFoldOverride]
    allowed_val_folds: tuple[int, ...] | None = None

    def validate_val_fold(self, val_fold: int) -> None:
        """Fails closed if `val_fold` is out of range or forbidden by `allowed_val_folds`."""
        if isinstance(val_fold, bool) or not isinstance(val_fold, int):
            raise ValueError(
                f"Invalid val_fold={val_fold!r} for fold override {self.path}: expected integer"
            )
        if not (0 <= val_fold < self.num_folds):
            raise ValueError(
                f"val_fold={val_fold} is out of range 0..{self.num_folds - 1} for fold override "
                f"{self.path} (num_folds={self.num_folds})"
            )
        if self.allowed_val_folds is not None and val_fold not in self.allowed_val_folds:
            raise ValueError(
                f"val_fold={val_fold} is forbidden by fold override {self.path}: "
                f"allowed_val_folds={list(self.allowed_val_folds)} "
                f"(giant component / train-only fold cannot be used as validation)"
            )

    def validate_manifest(
        self,
        shard_files: Sequence[str],
        *,
        manifest_bytes: bytes | None = None,
        expected_record_counts: Sequence[int] | None = None,
    ) -> None:
        """Validates exact shard coverage, order, optional manifest digest, and record counts."""
        if len(shard_files) != self.num_shards:
            raise ValueError(
                f"fold-override shard count mismatch ({self.path}): "
                f"override has {self.num_shards} shards, corpus manifest has {len(shard_files)}"
            )
        if manifest_bytes is not None and self.source_manifest_sha256 is not None:
            actual_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            if actual_manifest_sha != self.source_manifest_sha256:
                raise ValueError(
                    f"fold-override source_manifest_sha256 mismatch ({self.path}): "
                    f"override expects {self.source_manifest_sha256}, corpus manifest.json has {actual_manifest_sha}"
                )
        for s_idx, fname in enumerate(shard_files):
            entry = self.shards[s_idx]
            if entry.filename != fname:
                raise ValueError(
                    f"fold-override shard[{s_idx}] filename mismatch ({self.path}): "
                    f"override has {entry.filename!r}, corpus manifest has {fname!r}"
                )
            if expected_record_counts is not None:
                exp_n = int(expected_record_counts[s_idx])
                if entry.num_records != exp_n:
                    raise ValueError(
                        f"fold-override shard[{s_idx}] ({fname}) record count mismatch: "
                        f"override has {entry.num_records}, manifest has {exp_n}"
                    )

    def resolve_shard_fold_ids(
        self,
        shard_idx: int,
        filename: str,
        seq_hash64: np.ndarray,
    ) -> list[int]:
        """Validates shard index, record count, and `seq_hash64` digest, returning overridden fold IDs."""
        entry = self.by_filename.get(filename)
        if entry is None:
            raise ValueError(
                f"fold-override ({self.path}) missing shard {filename!r} (index {shard_idx})"
            )
        if entry.shard_index != int(shard_idx):
            raise ValueError(
                f"fold-override shard_index mismatch for {filename!r}: "
                f"override has {entry.shard_index}, corpus has {shard_idx}"
            )
        n_rec = int(len(seq_hash64))
        if n_rec != entry.num_records:
            raise ValueError(
                f"fold-override record count mismatch in shard {filename!r}: "
                f"override has {entry.num_records}, shard has {n_rec}"
            )
        actual_sha = compute_seq_hash64_sha256(seq_hash64)
        if actual_sha != entry.seq_hash64_sha256:
            raise ValueError(
                f"fold-override seq_hash64 SHA-256 mismatch in shard {filename!r}: "
                f"override expects {entry.seq_hash64_sha256}, shard has {actual_sha}"
            )
        return list(entry.fold_ids)

    def validate_corpus_complete(
        self,
        shard_dir: str | Path,
        shard_files: Sequence[str],
        *,
        manifest_bytes: bytes | None = None,
        verify_checksums: bool = False,
    ) -> dict[str, list[int]]:
        """Validates EVERY shard in `shard_dir` fail-closed before sampling any batch."""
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
            raise ValueError(
                f"fold-override total record count mismatch ({self.path}): "
                f"override expects {self.total_records}, corpus contains {seen_total}"
            )
        return resolved

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256_hex,
            "schema_version": self.schema_version,
            "num_folds": self.num_folds,
            "allowed_val_folds": (
                list(self.allowed_val_folds) if self.allowed_val_folds is not None else None
            ),
            "total_records": self.total_records,
            "num_shards": self.num_shards,
            "source_manifest_sha256": self.source_manifest_sha256,
        }


def load_fold_override(
    path: str | Path,
    *,
    expected_num_folds: int | None = None,
) -> FoldOverrideMap:
    """Loads and fail-closed validates a `PVVSHD_FOLD_OVERRIDE_V2` JSON file."""
    override_path = Path(path)
    if not override_path.is_file():
        raise FileNotFoundError(f"Fold override file not found: {override_path}")
    raw_bytes = override_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in fold override {override_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Fold override root must be a JSON object: {override_path}")

    schema = data.get("schema_version")
    if schema != FOLD_OVERRIDE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported fold override schema_version={schema!r} in {override_path} "
            f"(expected {FOLD_OVERRIDE_SCHEMA_VERSION!r})"
        )

    num_folds = data.get("num_folds")
    if isinstance(num_folds, bool) or not isinstance(num_folds, int) or num_folds < 2:
        raise ValueError(f"Invalid num_folds={num_folds!r} in {override_path}")
    if expected_num_folds is not None and num_folds != int(expected_num_folds):
        raise ValueError(
            f"Fold override num_folds={num_folds} != expected {expected_num_folds} in {override_path}"
        )

    allowed_val_folds: tuple[int, ...] | None = None
    if "allowed_val_folds" in data and data["allowed_val_folds"] is not None:
        raw_allowed = data["allowed_val_folds"]
        if not isinstance(raw_allowed, list) or not raw_allowed:
            raise ValueError(
                f"Invalid allowed_val_folds={raw_allowed!r} in {override_path}: "
                f"must be a non-empty list of fold IDs"
            )
        seen_allowed: set[int] = set()
        parsed_allowed: list[int] = []
        for f_val in raw_allowed:
            if isinstance(f_val, bool) or not isinstance(f_val, int) or not (0 <= f_val < num_folds):
                raise ValueError(
                    f"Invalid allowed_val_folds entry {f_val!r} in {override_path} "
                    f"(expected distinct ints in 0..{num_folds - 1})"
                )
            if f_val in seen_allowed:
                raise ValueError(
                    f"Duplicate allowed_val_folds entry {f_val} in {override_path}"
                )
            seen_allowed.add(f_val)
            parsed_allowed.append(f_val)
        if len(parsed_allowed) >= num_folds:
            raise ValueError(
                f"Invalid allowed_val_folds={parsed_allowed!r} in {override_path}: "
                f"must leave at least one training fold (< num_folds={num_folds})"
            )
        allowed_val_folds = tuple(parsed_allowed)

    total_records = data.get("total_records")
    if isinstance(total_records, bool) or not isinstance(total_records, int) or total_records <= 0:
        raise ValueError(f"Invalid total_records={total_records!r} in {override_path}")

    num_shards = data.get("num_shards")
    raw_shards = data.get("shards")
    if not isinstance(raw_shards, list) or not raw_shards:
        raise ValueError(f"Fold override missing non-empty 'shards' list: {override_path}")
    if isinstance(num_shards, bool) or not isinstance(num_shards, int) or num_shards != len(raw_shards):
        raise ValueError(
            f"Fold override num_shards={num_shards!r} != len(shards)={len(raw_shards)} in {override_path}"
        )

    source_manifest_sha = data.get("source_manifest_sha256")
    if source_manifest_sha is not None:
        if not _is_valid_sha256_hex(source_manifest_sha):
            raise ValueError(
                f"Invalid source_manifest_sha256={source_manifest_sha!r} in {override_path}"
            )
        source_manifest_sha = str(source_manifest_sha).lower()

    parsed_shards: list[ShardFoldOverride] = []
    by_filename: dict[str, ShardFoldOverride] = {}
    sum_records = 0

    for expected_idx, item in enumerate(raw_shards):
        if not isinstance(item, dict):
            raise ValueError(f"Fold override shards[{expected_idx}] must be an object")
        s_idx = item.get("shard_index")
        if isinstance(s_idx, bool) or not isinstance(s_idx, int) or s_idx != expected_idx:
            raise ValueError(
                f"Fold override shards[{expected_idx}] shard_index={s_idx!r} != {expected_idx}"
            )
        fname = item.get("filename")
        if not isinstance(fname, str) or not fname.strip():
            raise ValueError(f"Fold override shards[{expected_idx}] has invalid filename={fname!r}")
        if fname in by_filename:
            raise ValueError(f"Fold override contains duplicate shard filename {fname!r}")
        n_rec = item.get("num_records")
        if isinstance(n_rec, bool) or not isinstance(n_rec, int) or n_rec < 0:
            raise ValueError(f"Fold override shard {fname!r} has invalid num_records={n_rec!r}")
        seq_sha = item.get("seq_hash64_sha256")
        if not _is_valid_sha256_hex(seq_sha):
            raise ValueError(
                f"Fold override shard {fname!r} has invalid seq_hash64_sha256={seq_sha!r}"
            )
        raw_fids = item.get("fold_ids")
        if not isinstance(raw_fids, list) or len(raw_fids) != n_rec:
            raise ValueError(
                f"Fold override shard {fname!r} len(fold_ids) != num_records ({n_rec})"
            )
        fids_checked: list[int] = []
        for r_idx, f_val in enumerate(raw_fids):
            if isinstance(f_val, bool) or not isinstance(f_val, int) or not (0 <= f_val < num_folds):
                raise ValueError(
                    f"Fold override shard {fname!r} record {r_idx} has out-of-range fold_id={f_val!r} "
                    f"(expected int in 0..{num_folds - 1})"
                )
            fids_checked.append(f_val)

        entry = ShardFoldOverride(
            shard_index=s_idx,
            filename=fname,
            num_records=n_rec,
            seq_hash64_sha256=str(seq_sha).lower(),
            fold_ids=tuple(fids_checked),
        )
        parsed_shards.append(entry)
        by_filename[fname] = entry
        sum_records += n_rec

    if sum_records != total_records:
        raise ValueError(
            f"Fold override sum(shard.num_records)={sum_records} != total_records={total_records} "
            f"in {override_path}"
        )

    return FoldOverrideMap(
        path=override_path,
        sha256_hex=sha256_hex,
        schema_version=FOLD_OVERRIDE_SCHEMA_VERSION,
        num_folds=num_folds,
        total_records=total_records,
        num_shards=num_shards,
        source_manifest_sha256=source_manifest_sha,
        shards=tuple(parsed_shards),
        by_filename=by_filename,
        allowed_val_folds=allowed_val_folds,
    )


def validate_fold_override_sha256_match(
    saved_sha256: str | None,
    current_sha256: str | None,
    *,
    context: str = "--resume",
) -> None:
    """Fails closed if checkpoint / manifest `fold_override_sha256` differs from the active override."""
    norm_saved = saved_sha256.lower() if isinstance(saved_sha256, str) and saved_sha256 else None
    norm_cur = current_sha256.lower() if isinstance(current_sha256, str) and current_sha256 else None
    if norm_saved != norm_cur:
        raise ValueError(
            f"{context} fold_override_sha256 mismatch: saved={norm_saved!r}, current={norm_cur!r}"
        )
