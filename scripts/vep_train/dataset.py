# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-copy mmap PVVSHD01 shard reader and optional PyTorch Dataset wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import mmap
from pathlib import Path
from typing import Any

import numpy as np

from .constants import (
    BACKBONE_COORD_FLOATS,
    HEADER_PREFIX_STRUCT,
    MsaDepthTier,
    NO_OFFSET,
    NO_TIER_SLOT,
    NUM_AA_CHANNELS,
    NUM_AUX_CONT_CHANNELS,
    NUM_HSE_CHANNELS,
    NUM_KINGDOM_RATE_CHANNELS,
    NUM_PHYLO_SHELLS,
    NUM_PVTOPO_STATES,
    NUM_TIER_SCALAR_CHANNELS,
    PVVSHD_HEADER_BYTES,
    PVVSHD_MAGIC,
    PVVSHD_NUM_SECTIONS,
    PVVSHD_RECORD_BYTES,
    PVVSHD_SECTION_ALIGN,
    PVVSHD_VERSION,
    RAW_VEP_RECORD_DTYPE,
    SECTION_DESC_STRUCT,
    crc32c,
)


@dataclass(frozen=True)
class ApcMiCsrView:
    """Zero-copy APC-MI CSR view with explicit `base_offset` to index `edge_dst`/`edge_val_f16`."""

    row_offsets: np.ndarray
    edge_dst: np.ndarray
    edge_val_f16: np.ndarray
    base_offset: int

    def neighbors(self, col: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns zero-copy `(dst_u16, val_f16)` slices for anchor residue `col`."""
        s = int(self.row_offsets[col]) - self.base_offset
        e = int(self.row_offsets[col + 1]) - self.base_offset
        return self.edge_dst[s:e], self.edge_val_f16[s:e]


@dataclass(frozen=True)
class PvvshdSampleView:
    """Zero-copy per-protein view (`owndata == False` on every numpy slice)."""

    accession: str
    record: np.void
    aa_u8: np.ndarray
    aux_site_flags_u16: np.ndarray
    aux_cont_f16: np.ndarray
    coord_n_ca_c_o_f32: np.ndarray | None
    coord_mask_u8: np.ndarray | None
    coord_qual_f16: np.ndarray | None
    dssp_3di_u8: np.ndarray | None
    hse_up_down_f16: np.ndarray | None
    sec_conf_n_ca_c_o_f32: np.ndarray | None
    sec_conf_mask_u8: np.ndarray | None
    deep_aa_target_f16: np.ndarray | None
    phylo_kingdom_rate_f16: np.ndarray | None
    homolog_aa_u8: np.ndarray | None
    pvtopo_posteriors_f16: np.ndarray | None
    _shard: PvvshdShard

    def shell_profile_u8(self, tier: MsaDepthTier | int, shell: int) -> np.ndarray | None:
        """Returns zero-copy `[L, 20]` uint8 simplex view for `(tier, shell)`, or `None` if unpopulated."""
        rec = self.record
        if int(rec["shell_block_offset"]) == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        bit = dt * NUM_PHYLO_SHELLS + int(shell)
        mask = int(rec["shell_present_mask"])
        if ((mask >> bit) & 1) == 0:
            return None
        slot = (mask & ((1 << bit) - 1)).bit_count()
        l_len = int(rec["seq_len"])
        base = int(rec["shell_block_offset"]) + slot * l_len
        return self._shard.phylo_shells_u8[base : base + l_len]

    def tier_scalars_f16(self, tier: MsaDepthTier | int) -> np.ndarray | None:
        """Returns zero-copy `[L, 4]` float16 view `[t_jet, branch_rate, gap_frac, ins_rate]`."""
        rec = self.record
        if int(rec["tier_scalar_offset"]) == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        base = int(rec["tier_scalar_offset"]) + dt * l_len
        return self._shard.phylo_tier_scalars_f16[base : base + l_len]

    def apc_mi_csr(self, tier: MsaDepthTier | int) -> ApcMiCsrView | None:
        """Returns zero-copy `ApcMiCsrView` (`row_offsets[L+1]`, `edge_dst[E]`, `edge_val_f16[E]`, `base_offset`)."""
        rec = self.record
        if int(rec["apc_row_offset"]) == NO_OFFSET:
            return None
        dt = int(rec["tier_dedup_map"][int(tier)])
        if dt == NO_TIER_SLOT:
            return None
        l_len = int(rec["seq_len"])
        r_base = int(rec["apc_row_offset"]) + dt * (l_len + 1)
        row_offsets = self._shard.apc_mi_row_offsets_u32[r_base : r_base + l_len + 1]
        e_start = int(row_offsets[0])
        e_end = int(row_offsets[-1])
        return ApcMiCsrView(
            row_offsets=row_offsets,
            edge_dst=self._shard.apc_mi_edge_dst_u16[e_start:e_end],
            edge_val_f16=self._shard.apc_mi_edge_val_f16[e_start:e_end],
            base_offset=e_start,
        )


class PvvshdShard:
    """Zero-copy read-only `mmap` handle over a single 64B-aligned `PVVSHD01` shard."""

    def __init__(self, path: str | Path, verify_checksums: bool = False) -> None:
        self.path = Path(path)
        self._fh = self.path.open("rb")
        try:
            self._mmap = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._mv = memoryview(self._mmap)
            self._parse_header_and_sections(verify_checksums=verify_checksums)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for attr in (
            "records",
            "accession_offsets",
            "accession_bytes",
            "aa_u8",
            "aux_site_flags_u16",
            "aux_cont_f16",
            "coord_n_ca_c_o_f32",
            "coord_mask_u8",
            "coord_qual_f16",
            "sec_conf_n_ca_c_o_f32",
            "sec_conf_mask_u8",
            "phylo_shells_u8",
            "phylo_tier_scalars_f16",
            "deep_aa_target_f16",
            "phylo_kingdom_rate_f16",
            "homolog_aa_u8",
            "apc_mi_row_offsets_u32",
            "apc_mi_edge_dst_u16",
            "apc_mi_edge_val_f16",
            "pvtopo_posteriors_f16",
            "dssp_3di_u8",
            "hse_up_down_f16",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        if hasattr(self, "_mv") and self._mv is not None:
            self._mv.release()
            self._mv = None
        if hasattr(self, "_mmap") and self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if hasattr(self, "_fh") and self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> PvvshdShard:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _parse_header_and_sections(self, verify_checksums: bool) -> None:
        nbytes = len(self._mv)
        if nbytes < PVVSHD_HEADER_BYTES or (nbytes % PVVSHD_SECTION_ALIGN) != 0:
            raise ValueError(f"{self.path}: invalid shard size {nbytes} (must be >= 1024 and 64B-aligned)")

        (
            magic,
            version,
            shard_index,
            num_records,
            num_sections,
            flags,
            record_bytes,
            total_residues,
            total_3d_residues,
            total_msa_residues,
            total_apc_edges,
            payload_sha256,
            _reserved_prefix,
            header_crc,
        ) = HEADER_PREFIX_STRUCT.unpack_from(self._mv, 0)

        if magic != PVVSHD_MAGIC:
            raise ValueError(f"{self.path}: bad magic {magic!r} != {PVVSHD_MAGIC!r}")
        if version != PVVSHD_VERSION:
            raise ValueError(f"{self.path}: unsupported version {version}")
        if num_sections != PVVSHD_NUM_SECTIONS or record_bytes != PVVSHD_RECORD_BYTES:
            raise ValueError(
                f"{self.path}: unexpected num_sections={num_sections}, record_bytes={record_bytes}"
            )

        # Always verify header CRC-32C (only 1,024 bytes, < 10 us).
        hdr_copy = bytearray(self._mv[:PVVSHD_HEADER_BYTES])
        hdr_copy[124:128] = b"\x00\x00\x00\x00"
        actual_hdr_crc = crc32c(hdr_copy)
        if actual_hdr_crc != header_crc:
            raise ValueError(f"{self.path}: header CRC-32C mismatch ({actual_hdr_crc:#x} != {header_crc:#x})")

        self.shard_index = shard_index
        self.num_records = num_records
        self.flags = flags
        self.total_residues = total_residues
        self.total_3d_residues = total_3d_residues
        self.total_msa_residues = total_msa_residues
        self.total_apc_edges = total_apc_edges
        self.payload_sha256 = payload_sha256
        self.header_crc32c = header_crc
        self.sections: list[tuple[int, int, int, int]] = []

        for idx in range(PVVSHD_NUM_SECTIONS):
            off, byte_len, sec_crc, elem_size = SECTION_DESC_STRUCT.unpack_from(
                self._mv, 128 + idx * 24
            )
            if off < PVVSHD_HEADER_BYTES or (off % PVVSHD_SECTION_ALIGN) != 0 or off + byte_len > nbytes:
                raise ValueError(f"{self.path}: section {idx} unaligned or out of bounds ({off}+{byte_len})")
            if verify_checksums:
                with self._mv[off : off + byte_len] as sec_mv:
                    actual_crc = crc32c(sec_mv)
                if actual_crc != sec_crc:
                    raise ValueError(
                        f"{self.path}: section {idx} CRC-32C mismatch ({actual_crc:#x} != {sec_crc:#x})"
                    )
            self.sections.append((off, byte_len, sec_crc, elem_size))

        if verify_checksums:
            with self._mv[PVVSHD_HEADER_BYTES:] as payload_mv:
                actual_payload_sha = hashlib.sha256(payload_mv).digest()
            if actual_payload_sha != payload_sha256:
                raise ValueError(f"{self.path}: payload_sha256 mismatch")

        # Zero-copy numpy views (`owndata == False`) directly over `self._mmap`.
        def _arr(sec_idx: int, dtype: Any) -> np.ndarray:
            off, byte_len, _, _ = self.sections[sec_idx]
            dt = np.dtype(dtype)
            return np.frombuffer(self._mmap, dtype=dt, count=byte_len // dt.itemsize, offset=off)

        self.records = _arr(0, RAW_VEP_RECORD_DTYPE)
        self.accession_offsets = _arr(1, "<u4")
        self.accession_bytes = _arr(2, np.uint8)
        self.aa_u8 = _arr(3, np.uint8)
        self.aux_site_flags_u16 = _arr(4, "<u2")
        self.aux_cont_f16 = _arr(5, "<f2").reshape(-1, NUM_AUX_CONT_CHANNELS)
        self.coord_n_ca_c_o_f32 = _arr(6, "<f4").reshape(-1, BACKBONE_COORD_FLOATS)
        self.coord_mask_u8 = _arr(7, np.uint8)
        self.coord_qual_f16 = _arr(8, "<f2")
        self.sec_conf_n_ca_c_o_f32 = _arr(9, "<f4").reshape(-1, BACKBONE_COORD_FLOATS)
        self.sec_conf_mask_u8 = _arr(10, np.uint8)
        self.phylo_shells_u8 = _arr(11, np.uint8).reshape(-1, NUM_AA_CHANNELS)
        self.phylo_tier_scalars_f16 = _arr(12, "<f2").reshape(-1, NUM_TIER_SCALAR_CHANNELS)
        self.deep_aa_target_f16 = _arr(13, "<f2").reshape(-1, NUM_AA_CHANNELS)
        self.phylo_kingdom_rate_f16 = _arr(14, "<f2").reshape(-1, NUM_KINGDOM_RATE_CHANNELS)
        self.homolog_aa_u8 = _arr(15, np.uint8)
        self.apc_mi_row_offsets_u32 = _arr(16, "<u4")
        self.apc_mi_edge_dst_u16 = _arr(17, "<u2")
        self.apc_mi_edge_val_f16 = _arr(18, "<f2")
        self.pvtopo_posteriors_f16 = _arr(19, "<f2").reshape(-1, NUM_PVTOPO_STATES)
        self.dssp_3di_u8 = _arr(20, np.uint8)
        self.hse_up_down_f16 = _arr(21, "<f2").reshape(-1, NUM_HSE_CHANNELS)

    def __len__(self) -> int:
        return int(self.num_records)

    def accession_at(self, idx: int) -> str:
        s = int(self.accession_offsets[idx])
        e = int(self.accession_offsets[idx + 1])
        return bytes(self.accession_bytes[s:e]).decode("utf-8")

    def sample(self, idx: int) -> PvvshdSampleView:
        rec = self.records[idx]
        l_len = int(rec["seq_len"])
        res_off = int(rec["res_offset"])

        c_off = int(rec["coord_offset"])
        if c_off != NO_OFFSET:
            coord = self.coord_n_ca_c_o_f32[c_off : c_off + l_len]
            cmask = self.coord_mask_u8[c_off : c_off + l_len]
            cqual = self.coord_qual_f16[c_off : c_off + l_len]
            dssp_3di = self.dssp_3di_u8[c_off : c_off + l_len]
            hse_ud = self.hse_up_down_f16[c_off : c_off + l_len]
        else:
            coord = cmask = cqual = dssp_3di = hse_ud = None

        sc_off = int(rec["sec_conf_offset"])
        extra = max(0, int(rec["num_conformers"]) - 1)
        if sc_off != NO_OFFSET and extra > 0:
            sec_coord = self.sec_conf_n_ca_c_o_f32[sc_off : sc_off + extra * l_len].reshape(
                extra, l_len, BACKBONE_COORD_FLOATS
            )
            sec_mask = self.sec_conf_mask_u8[sc_off : sc_off + extra * l_len].reshape(extra, l_len)
        else:
            sec_coord = sec_mask = None

        m_off = int(rec["msa_res_offset"])
        if m_off != NO_OFFSET:
            deep_aa = self.deep_aa_target_f16[m_off : m_off + l_len]
            krate = self.phylo_kingdom_rate_f16[m_off : m_off + l_len]
        else:
            deep_aa = krate = None

        h_off = int(rec["homolog_offset"])
        h_cnt = int(rec["homolog_count"])
        if h_off != NO_OFFSET and h_cnt > 0:
            homologs = self.homolog_aa_u8[h_off : h_off + h_cnt * l_len].reshape(h_cnt, l_len)
        else:
            homologs = None

        p_off = int(rec["pvtopo_offset"])
        pvtopo = self.pvtopo_posteriors_f16[p_off : p_off + l_len] if p_off != NO_OFFSET else None

        return PvvshdSampleView(
            accession=self.accession_at(idx),
            record=rec,
            aa_u8=self.aa_u8[res_off : res_off + l_len],
            aux_site_flags_u16=self.aux_site_flags_u16[res_off : res_off + l_len],
            aux_cont_f16=self.aux_cont_f16[res_off : res_off + l_len],
            coord_n_ca_c_o_f32=coord,
            coord_mask_u8=cmask,
            coord_qual_f16=cqual,
            dssp_3di_u8=dssp_3di,
            hse_up_down_f16=hse_ud,
            sec_conf_n_ca_c_o_f32=sec_coord,
            sec_conf_mask_u8=sec_mask,
            deep_aa_target_f16=deep_aa,
            phylo_kingdom_rate_f16=krate,
            homolog_aa_u8=homologs,
            pvtopo_posteriors_f16=pvtopo,
            _shard=self,
        )


class PvvshdCorpus:
    """Multi-shard zero-copy `mmap` corpus indexed by CV fold."""

    def __init__(
        self,
        shard_dir: str | Path,
        folds: set[int] | None = None,
        verify_checksums: bool = False,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        manifest_path = self.shard_dir / "manifest.json"
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.shards: list[PvvshdShard] = []
        self.index: list[tuple[int, int]] = []
        try:
            for s_idx, entry in enumerate(self.manifest["shards"]):
                shard = PvvshdShard(self.shard_dir / entry["filename"], verify_checksums=verify_checksums)
                self.shards.append(shard)
                fold_col = shard.records["fold_id"]
                if folds is None:
                    self.index.extend((s_idx, r_idx) for r_idx in range(len(shard)))
                else:
                    for r_idx, f_val in enumerate(fold_col.tolist()):
                        if int(f_val) in folds:
                            self.index.append((s_idx, r_idx))
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for shard in self.shards:
            shard.close()
        self.shards.clear()

    def __enter__(self) -> PvvshdCorpus:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> PvvshdSampleView:
        s_idx, r_idx = self.index[idx]
        return self.shards[s_idx].sample(r_idx)


class PvvshdTorchDataset:
    """Optional PyTorch-compatible Dataset wrapper (zero hard torch import unless instantiated)."""

    def __init__(self, corpus: PvvshdCorpus) -> None:
        import torch  # noqa: F401

        self._torch = torch
        self.corpus = corpus

    def __len__(self) -> int:
        return len(self.corpus)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        t = self._torch
        s = self.corpus[idx]
        item: dict[str, Any] = {
            "accession": s.accession,
            "fold_id": int(s.record["fold_id"]),
            "stratum": int(s.record["stratum"]),
            "aux_flags": int(s.record["aux_flags"]),
            "aa_u8": t.from_numpy(np.array(s.aa_u8, copy=True)),
            "aux_site_flags_u16": t.from_numpy(np.array(s.aux_site_flags_u16, dtype=np.int32, copy=True)),
            "aux_cont_f16": t.from_numpy(np.array(s.aux_cont_f16, copy=True)),
        }
        if s.coord_n_ca_c_o_f32 is not None:
            item["coord_n_ca_c_o_f32"] = t.from_numpy(np.array(s.coord_n_ca_c_o_f32, copy=True))
            item["coord_mask_u8"] = t.from_numpy(np.array(s.coord_mask_u8, copy=True))
            if s.dssp_3di_u8 is not None:
                item["dssp_3di_u8"] = t.from_numpy(np.array(s.dssp_3di_u8, copy=True))
            if s.hse_up_down_f16 is not None:
                item["hse_up_down_f16"] = t.from_numpy(np.array(s.hse_up_down_f16, copy=True))
        if s.deep_aa_target_f16 is not None:
            item["deep_aa_target_f16"] = t.from_numpy(np.array(s.deep_aa_target_f16, copy=True))
        if s.pvtopo_posteriors_f16 is not None:
            item["pvtopo_posteriors_f16"] = t.from_numpy(np.array(s.pvtopo_posteriors_f16, copy=True))
        return item
