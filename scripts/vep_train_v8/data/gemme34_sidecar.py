# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy `PVG34S01` companion `#34` (`evo_gemme_ind_f16`) sidecar reader & `LW-I-7` purity guard.

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

import contextlib
import io
import mmap
import struct
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt

from ..constants import NUM_AA_CHANNELS, AuxPresenceFlags, MsaDepthTier, ResidueAuxBits, crc32c

PVG34S01_MAGIC: Final[bytes] = b"PVG34S01"
PVG34S01_VERSION: Final[int] = 1
PVG34S01_HEADER_BYTES: Final[int] = 64
PVG34S01_ROW_BYTES: Final[int] = NUM_AA_CHANNELS * 2
PVG34S01_HEADER_STRUCT: Final[struct.Struct] = struct.Struct("<8sIIQII32s")
if PVG34S01_HEADER_STRUCT.size != PVG34S01_HEADER_BYTES:
    raise AssertionError("PVG34S01 header struct must be 64 bytes")

# Li-Wang-Wang (2003) / Laine et al. (2019) `LW-I-7` LUT matching `gemme.rs:106-127`:
# 0={F,W,Y,H}, 1={I,L,M,V}, 2={C,A,S,T}, 3={G}, 4={P}, 5={N,Q,D,E}, 6={R,K}
LW7_CLASS_LUT: Final[tuple[int, ...]] = (2, 2, 5, 5, 0, 3, 0, 1, 6, 1, 1, 5, 4, 5, 6, 2, 2, 1, 0, 0)
_LW7_MULTI_AA_CLASSES: Final[tuple[tuple[int, ...], ...]] = tuple(
    tuple(aa for aa, cls in enumerate(LW7_CLASS_LUT) if cls == c)
    for c in range(7)
    if sum(1 for cls in LW7_CLASS_LUT if cls == c) >= 2
)


def sidecar_path_for_shard(sidecar_dir: str | Path, shard_path: str | Path) -> Path:
    """Returns canonical companion `#34` sidecar path `<sidecar_dir>/<shard_stem>.gemme34`."""
    return Path(sidecar_dir) / f"{Path(shard_path).stem}.gemme34"


class Pvg34s01Sidecar:
    """Zero-copy read-only `mmap` view over a `PVG34S01` companion `#34` sidecar."""

    def __init__(
        self, path: str | Path, *, expected_num_records: int, expected_num_tier_res: int,
        expected_parent_sec35_crc32c: int, verify_checksums: bool = False,
    ) -> None:
        self.path: Path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Missing PVG34S01 companion #34 sidecar: {self.path}")
        self._fh: io.BufferedReader | None = self.path.open("rb")
        self._mmap: mmap.mmap | None = None
        self._mv: memoryview | None = None
        self.data: npt.NDArray[np.float16]
        try:
            self._mmap = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._mv = memoryview(self._mmap)
            self._parse(int(expected_num_records), int(expected_num_tier_res), int(expected_parent_sec35_crc32c), bool(verify_checksums))
        except Exception:
            self.close()
            raise

    def _parse(self, exp_recs: int, exp_rows: int, exp_sec35_crc: int, verify_checksums: bool) -> None:
        assert self._mv is not None and self._mmap is not None
        nbytes = len(self._mv)
        if nbytes < PVG34S01_HEADER_BYTES:
            raise ValueError(f"{self.path}: PVG34S01 file too short ({nbytes} < {PVG34S01_HEADER_BYTES})")
        magic, version, num_recs, num_rows, payload_crc, sec35_crc, reserved = PVG34S01_HEADER_STRUCT.unpack_from(self._mv, 0)
        if magic != PVG34S01_MAGIC or int(version) != PVG34S01_VERSION or any(reserved):
            raise ValueError(f"{self.path}: invalid PVG34S01 header (magic={magic!r}, version={version}, reserved_nonzero={any(reserved)})")
        if int(num_recs) != exp_recs or int(num_rows) != exp_rows or int(sec35_crc) != exp_sec35_crc:
            raise ValueError(
                f"{self.path}: PVG34S01 parent mismatch recs={num_recs}/{exp_recs}, "
                f"rows={num_rows}/{exp_rows}, sec35_crc=0x{sec35_crc:08x}/0x{exp_sec35_crc:08x}"
            )
        expected_end = PVG34S01_HEADER_BYTES + int(num_rows) * PVG34S01_ROW_BYTES
        padded_end = ((expected_end + 63) // 64) * 64
        if nbytes == padded_end and padded_end > expected_end:
            with self._mv[expected_end:padded_end] as tail_mv:
                if any(tail_mv):
                    raise ValueError(f"{self.path}: non-zero trailing padding in PVG34S01 file")
        elif nbytes != expected_end:
            raise ValueError(f"{self.path}: PVG34S01 size {nbytes} != expected {expected_end} (or {padded_end})")
        if verify_checksums:
            with self._mv[PVG34S01_HEADER_BYTES:expected_end] as payload_mv:
                actual_crc = crc32c(payload_mv)
            if actual_crc != int(payload_crc):
                raise ValueError(f"{self.path}: PVG34S01 payload CRC-32C mismatch: stored=0x{payload_crc:08x}, actual=0x{actual_crc:08x}")
        self.num_records, self.num_tier_res = int(num_recs), int(num_rows)
        self.payload_crc32c, self.parent_sec35_crc32c = int(payload_crc), int(sec35_crc)
        arr: npt.NDArray[np.float16] = (
            np.frombuffer(self._mmap, dtype="<f2", count=0, offset=0).reshape(0, NUM_AA_CHANNELS)
            if self.num_tier_res == 0
            else np.ndarray((self.num_tier_res, NUM_AA_CHANNELS), dtype="<f2", buffer=self._mmap, offset=PVG34S01_HEADER_BYTES)
        )
        arr.flags.writeable = False
        self.data = arr

    def close(self) -> None:
        if hasattr(self, "data"):
            delattr(self, "data")
        if self._mv is not None:
            self._mv.release()
            self._mv = None
        if self._mmap is not None:
            with contextlib.suppress(BufferError):
                self._mmap.close()
            self._mmap = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> Pvg34s01Sidecar:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def measure_lw7_intra_class_spread(g34: npt.NDArray[Any]) -> float:
    """Returns `max |g34[i, a] - g34[i, b]|` across pairs `(a, b)` in the same `LW-I-7` class."""
    arr = np.asarray(g34, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != NUM_AA_CHANNELS or arr.shape[0] == 0:
        return 0.0
    clean = arr[np.all(np.isfinite(arr), axis=1)]
    if clean.shape[0] == 0:
        return 0.0
    return max((float(np.max(clean[:, idxs].max(axis=1) - clean[:, idxs].min(axis=1))) for idxs in _LW7_MULTI_AA_CLASSES), default=0.0)


class _GemmeSampleLike(Protocol):
    @property
    def accession(self) -> str: ...
    @property
    def record(self) -> np.void: ...
    @property
    def aux_site_flags_u16(self) -> npt.NDArray[np.uint16]: ...
    def gemme_ind_f16(self, tier: MsaDepthTier | int) -> npt.NDArray[np.float16] | None: ...


class _GemmeCorpusLike(Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> _GemmeSampleLike: ...


def verify_gemme_ind_pure_lw7(corpus: _GemmeCorpusLike, *, max_samples: int = 64, max_spread: float = 0.005) -> float:
    """Fail-closed startup guard verifying `#34` (`evo_gemme_ind_f16`) is pure `LW-I-7` piecewise-constant."""
    n_tot = len(corpus)
    if n_tot == 0 or max_samples <= 0:
        return 0.0
    step = max(1, n_tot // max(int(max_samples) * 2, 1))
    indices = list(range(0, n_tot, step))
    if len(indices) < int(max_samples) and step > 1:
        indices = list(range(n_tot))
    checked, max_obs = 0, 0.0
    for idx in indices:
        if checked >= int(max_samples):
            break
        sample = corpus[idx]
        flags = int(sample.record["aux_flags"])
        if (flags & int(AuxPresenceFlags.HAS_MSA)) == 0 or (flags & int(AuxPresenceFlags.HAS_GEMME_WTFREE)) == 0:
            continue
        g34 = next((sample.gemme_ind_f16(t) for t in (MsaDepthTier.FULL, MsaDepthTier.MID, MsaDepthTier.SHALLOW) if sample.gemme_ind_f16(t) is not None), None)
        if g34 is None or g34.shape[0] == 0:
            continue
        g32 = np.nan_to_num(g34.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        active = ((sample.aux_site_flags_u16 & int(ResidueAuxBits.HAS_MSA_COL)) != 0) & (np.abs(g32).sum(axis=-1) > 1.0e-6)
        if not bool(np.any(active)):
            continue
        checked += 1
        spread = measure_lw7_intra_class_spread(g32[active])
        max_obs = max(max_obs, spread)
        if spread > float(max_spread):
            raise ValueError(
                f"Fail-closed LW-I-7 purity check FAILED on accession={sample.accession!r}: "
                f"intra-LW-I-7 spread={spread:.6f} > max_spread={float(max_spread):.6f}. "
                "Pass --gemme-ind-sidecar-dir pointing to PVG34S01 pure-LW-I-7 companion sidecars."
            )
    return max_obs
