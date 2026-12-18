# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed domain ADTs and byte-exact PVTSHD01 binary layout constants."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum, IntFlag
import math

import numpy as np

PVTSHD_V1_MAGIC = b"PVTSHD01"
PVTSHD_V1_VERSION = 1
PVTSHD_V2_MAGIC = b"PVTSHD02"
PVTSHD_V2_VERSION = 2

PVTSHD_MAGIC = PVTSHD_V1_MAGIC
PVTSHD_VERSION = PVTSHD_V1_VERSION
PVTSHD_HEADER_BYTES = 256
PVTSHD_RECORD_BYTES = 64
PVTSHD_SECTION_ALIGN = 64
PVTSHD_NUM_SECTIONS = 8
PVTSHD_SECTION_DESC_BYTES = 24

PVTOPO_MAGIC = b"PVTOPO01"
PVTOPO_VERSION_V1 = 1
PVTOPO_VERSION_V2 = 2
PVTOPO_VERSION = PVTOPO_VERSION_V1
PVTOPO_DEFAULT_MIN_TM_DURATION_AA = 10
PVTOPO_MAX_MIN_TM_DURATION_AA = 32
PVTOPO_HEADER_BYTES = 256
PVTOPO_ALIGN = 64
PVTOPO_MAX_MEMBERS = 5
PVTOPO_MAX_BLOCKS = 8
PVTOPO_TEMP_MIN = 0.5
PVTOPO_TEMP_MAX = 4.0
PVTOPO_DEFAULT_LN_EPS = 1.0e-5


def _build_crc32c_table() -> tuple[int, ...]:
    poly = 0x82F63B78
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Computes Castagnoli CRC32C matching Rust crc32c::crc32c."""
    crc = init ^ 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF

NUM_AA_TOKENS = 21  # 0..19 canonical amino acids, 20 = unknown/non-canonical
UNKNOWN_AA_U8 = 20
MSA_PROFILE_CHANNELS = 22  # 20 AA freqs + Ekeberg gap_frac + norm_entropy
HAS_MSA_CHANNELS = 1
STRUCT_3D_CHANNELS_V1 = 6  # dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col
STRUCT_3D_CHANNELS_V2 = 10  # V1 + slab_z_abs_norm, slab_z_signed_norm, slab_alpha_conf, slab_beta_conf
STRUCT_3D_CHANNELS = STRUCT_3D_CHANNELS_V1
COARSE_TAX_CHANNELS = 4  # Unknown, Euk, Bac, Arc
POS_ENC_CHANNELS = 5  # saturating N/C-term length-invariant encodings
BIOPHYS_1D_CHANNELS = 18  # deterministic, pure-Rust-portable 1D biophysical channels
FEATURE_DIM_V1 = (
    NUM_AA_TOKENS
    + MSA_PROFILE_CHANNELS
    + HAS_MSA_CHANNELS
    + STRUCT_3D_CHANNELS_V1
    + COARSE_TAX_CHANNELS
    + POS_ENC_CHANNELS
)  # 59
FEATURE_DIM_V2 = (
    NUM_AA_TOKENS
    + MSA_PROFILE_CHANNELS
    + HAS_MSA_CHANNELS
    + STRUCT_3D_CHANNELS_V2
    + COARSE_TAX_CHANNELS
    + POS_ENC_CHANNELS
)  # 63
FEATURE_DIM_V1_BIOPHYS = FEATURE_DIM_V1 + BIOPHYS_1D_CHANNELS  # 77
FEATURE_DIM_V2_BIOPHYS = FEATURE_DIM_V2 + BIOPHYS_1D_CHANNELS  # 81
FEATURE_DIM = FEATURE_DIM_V1

PVTSHD_SUPPORTED_FORMATS: dict[tuple[bytes, int], int] = {
    (PVTSHD_V1_MAGIC, PVTSHD_V1_VERSION): STRUCT_3D_CHANNELS_V1,
    (PVTSHD_V2_MAGIC, PVTSHD_V2_VERSION): STRUCT_3D_CHANNELS_V2,
}

# Feature channel slice boundaries (V1 = 59-dim, V2 = 63-dim; optional 18-ch 1D biophysics at tail)
SLICE_AA = slice(0, 21)
SLICE_MSA = slice(21, 43)
IDX_HAS_MSA = 43
SLICE_3D = slice(44, 50)
IDX_HAS_3D = 49
SLICE_TAX = slice(50, 54)
SLICE_POS = slice(54, 59)

SLICE_3D_V2 = slice(44, 54)
SLICE_3D_SLAB_V2 = slice(50, 54)  # ch6..9: slab_z_abs, slab_z_signed, slab_alpha_conf, slab_beta_conf
SLICE_3D_SLAB_CONF_V2 = slice(52, 54)  # ch8..9: slab_alpha_conf, slab_beta_conf
SLICE_TAX_V2 = slice(54, 58)
SLICE_POS_V2 = slice(58, 63)


@dataclass(frozen=True)
class FeatureConfig:
    """Closed feature-layout configuration preserving 100% backwards compatibility with v1 59-dim."""

    use_slab_channels: bool = True
    use_biophys_1d: bool = False

    def resolve_for_shard_channels(
        self, shard_struct3d_channels: int
    ) -> tuple[int, int, slice, slice, slice, slice | None]:
        """Returns (feature_dim, effective_s3d_ch, slice_3d, slice_tax, slice_pos, slice_biophys)."""
        if shard_struct3d_channels not in (STRUCT_3D_CHANNELS_V1, STRUCT_3D_CHANNELS_V2):
            raise ValueError(
                f"Unsupported shard struct3d_channels {shard_struct3d_channels} "
                f"(expected {STRUCT_3D_CHANNELS_V1} or {STRUCT_3D_CHANNELS_V2})"
            )
        effective_s3d = (
            STRUCT_3D_CHANNELS_V2
            if (shard_struct3d_channels == STRUCT_3D_CHANNELS_V2 and self.use_slab_channels)
            else STRUCT_3D_CHANNELS_V1
        )
        base_dim, slice_3d, slice_tax, slice_pos = feature_layout_for_struct3d_channels(effective_s3d)
        if self.use_biophys_1d:
            slice_biophys: slice | None = slice(base_dim, base_dim + BIOPHYS_1D_CHANNELS)
            return base_dim + BIOPHYS_1D_CHANNELS, effective_s3d, slice_3d, slice_tax, slice_pos, slice_biophys
        return base_dim, effective_s3d, slice_3d, slice_tax, slice_pos, None

    def to_dict(self) -> dict[str, bool]:
        return {
            "use_slab_channels": self.use_slab_channels,
            "use_biophys_1d": self.use_biophys_1d,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> FeatureConfig:
        return cls(
            use_slab_channels=bool(raw.get("use_slab_channels", True)),
            use_biophys_1d=bool(raw.get("use_biophys_1d", False)),
        )


DEFAULT_FEATURE_CONFIG = FeatureConfig()


def feature_layout_for_struct3d_channels(
    struct3d_channels: int,
) -> tuple[int, slice, slice, slice]:
    """Returns (feature_dim, slice_3d, slice_tax, slice_pos) for PVTSHD01 (6) or PVTSHD02 (10)."""
    if struct3d_channels == STRUCT_3D_CHANNELS_V1:
        return FEATURE_DIM_V1, SLICE_3D, SLICE_TAX, SLICE_POS
    if struct3d_channels == STRUCT_3D_CHANNELS_V2:
        return FEATURE_DIM_V2, SLICE_3D_V2, SLICE_TAX_V2, SLICE_POS_V2
    raise ValueError(
        f"Unsupported struct3d_channels {struct3d_channels} "
        f"(expected {STRUCT_3D_CHANNELS_V1} or {STRUCT_3D_CHANNELS_V2})"
    )

UNMAPPED_CLUSTER_ID = 0xFFFFFFFF
NO_AFDB_PLDDT_SENTINEL = 255
NUM_CV_FOLDS = 5
NUM_CRF_STATES = 13
ALL_VALID_CRF_MASK = (1 << NUM_CRF_STATES) - 1  # 0x1FFF


class TopoProteinClass(IntEnum):
    """Closed 8-class sorting & membrane topology taxonomy matching RawTopoRecord.primary_class."""

    GLOBULAR = 0
    SEC_SPI = 1
    SEC_SPII = 2
    TAT = 3
    MTP = 4
    CTP = 5
    ALPHA_TM = 6
    BETA_OMP = 7

    @property
    def display_name(self) -> str:
        return _CLASS_DISPLAY_NAMES[self]


_CLASS_DISPLAY_NAMES: dict[TopoProteinClass, str] = {
    TopoProteinClass.GLOBULAR: "Globular",
    TopoProteinClass.SEC_SPI: "Sec/SPI",
    TopoProteinClass.SEC_SPII: "Sec/SPII",
    TopoProteinClass.TAT: "Tat",
    TopoProteinClass.MTP: "mTP",
    TopoProteinClass.CTP: "cTP",
    TopoProteinClass.ALPHA_TM: "AlphaTM",
    TopoProteinClass.BETA_OMP: "BetaOMP",
}


class LabelSourceTier(IntEnum):
    """Closed 5-tier supervision provenance matching RawTopoRecord.label_tier."""

    GOLD_269 = 0
    SILVER_NON_RULE = 1
    SILVER_SLAB_3D = 2
    SILVER_LIPOBOX_MOTIF = 3
    SILVER_TAT_SPROT = 4

    @property
    def display_name(self) -> str:
        return _TIER_DISPLAY_NAMES[self]


_TIER_DISPLAY_NAMES: dict[LabelSourceTier, str] = {
    LabelSourceTier.GOLD_269: "Gold269",
    LabelSourceTier.SILVER_NON_RULE: "SilverNonRule",
    LabelSourceTier.SILVER_SLAB_3D: "SilverSlab3d",
    LabelSourceTier.SILVER_LIPOBOX_MOTIF: "SilverLipoboxMotif",
    LabelSourceTier.SILVER_TAT_SPROT: "SilverTatSprot",
}


class CoarseTaxonomy(IntEnum):
    """Closed 4-value coarse superkingdom matching RawTopoRecord.coarse_tax."""

    UNKNOWN = 0
    EUK = 1
    BAC = 2
    ARC = 3


class SlabSourceKind(IntEnum):
    """Closed 3-value 3D slab supervision provenance matching RawTopoRecord.slab_source."""

    NONE = 0
    PDB100 = 1
    AFDB = 2


class ClusterSourceKind(IntEnum):
    """Closed 3-value canonical <30%-ID cluster key source matching RawTopoRecord.cluster_source."""

    SINGLETON_HASH = 0
    UNIREF30 = 1
    SPROT2503 = 2


class PresenceFlags(IntFlag):
    """Per-protein biological feature & modality flags matching RawTopoRecord.presence_flags."""

    HAS_SEC_SPI = 1 << 0
    HAS_SEC_SPII = 1 << 1
    HAS_TAT = 1 << 2
    HAS_MTP = 1 << 3
    HAS_CTP = 1 << 4
    HAS_ALPHA_TM = 1 << 5
    HAS_BETA_OMP = 1 << 6
    HAS_ORIENTED_TOPO_DOM = 1 << 7
    HAS_EXACT_CLEAVAGE = 1 << 8
    HAS_3D_FEATURES = 1 << 9
    HAS_MSA_PROFILE = 1 << 10
    HAS_PDB_SLAB_LABEL = 1 << 11
    HAS_AFDB_SLAB_LABEL = 1 << 12
    HAS_INTRAMEM = 1 << 13
    HAS_GOLD269_CLEAVAGE = 1 << 14


class ColFlags(IntFlag):
    """Per-residue availability bits stored in Section 5 (col_flags_u8)."""

    HAS_MSA_COL = 1 << 0
    HAS_3D_COL = 1 << 1


class CrfState(IntEnum):
    """Canonical 13-state graph-disjoint linear-chain CRF state space."""

    INSIDE = 0
    OUTSIDE = 1
    OMP_PERIPLASM = 2
    OMP_OUTSIDE = 3
    SEC_SPI = 4
    SEC_SPII = 5
    TAT = 6
    MTP = 7
    CTP = 8
    ALPHA_TM_IN_TO_OUT = 9
    ALPHA_TM_OUT_TO_IN = 10
    BETA_OMP_IN_TO_OUT = 11
    BETA_OMP_OUT_TO_IN = 12


ALPHA_LOOP_MASK = (1 << CrfState.INSIDE) | (1 << CrfState.OUTSIDE)
ALPHA_TM_MASK = (1 << CrfState.ALPHA_TM_IN_TO_OUT) | (1 << CrfState.ALPHA_TM_OUT_TO_IN)
ALPHA_WILDCARD_MASK = ALPHA_LOOP_MASK | ALPHA_TM_MASK
OMP_LOOP_MASK = (1 << CrfState.OMP_PERIPLASM) | (1 << CrfState.OMP_OUTSIDE)
BETA_OMP_MASK = (1 << CrfState.BETA_OMP_IN_TO_OUT) | (1 << CrfState.BETA_OMP_OUT_TO_IN)
OMP_WILDCARD_MASK = OMP_LOOP_MASK | BETA_OMP_MASK
ALL_SORTING_MASK = (
    (1 << CrfState.SEC_SPI)
    | (1 << CrfState.SEC_SPII)
    | (1 << CrfState.TAT)
    | (1 << CrfState.MTP)
    | (1 << CrfState.CTP)
)


class TopoSuperstate(IntEnum):
    """Closed 9-superstate disjoint exhaustive partition of the 13 CRF states."""

    ALPHA_LOOP = 0
    OMP_LOOP = 1
    SEC_SPI = 2
    SEC_SPII = 3
    TAT = 4
    MTP = 5
    CTP = 6
    ALPHA_TM = 7
    BETA_OMP = 8


SUPERSTATE_STATE_MASKS: tuple[int, ...] = (
    ALPHA_LOOP_MASK,
    OMP_LOOP_MASK,
    1 << int(CrfState.SEC_SPI),
    1 << int(CrfState.SEC_SPII),
    1 << int(CrfState.TAT),
    1 << int(CrfState.MTP),
    1 << int(CrfState.CTP),
    ALPHA_TM_MASK,
    BETA_OMP_MASK,
)
assert len(SUPERSTATE_STATE_MASKS) == len(TopoSuperstate)
assert sum(SUPERSTATE_STATE_MASKS) == ALL_VALID_CRF_MASK
assert (
    SUPERSTATE_STATE_MASKS[0]
    | SUPERSTATE_STATE_MASKS[1]
    | SUPERSTATE_STATE_MASKS[2]
    | SUPERSTATE_STATE_MASKS[3]
    | SUPERSTATE_STATE_MASKS[4]
    | SUPERSTATE_STATE_MASKS[5]
    | SUPERSTATE_STATE_MASKS[6]
    | SUPERSTATE_STATE_MASKS[7]
    | SUPERSTATE_STATE_MASKS[8]
) == ALL_VALID_CRF_MASK


class PvtopoArchId(IntEnum):
    """Closed neural architecture discriminant serialized in PVTOPO01 headers."""

    A1 = 1

SORTING_STATE_TO_CLASS: dict[CrfState, TopoProteinClass] = {
    CrfState.SEC_SPI: TopoProteinClass.SEC_SPI,
    CrfState.SEC_SPII: TopoProteinClass.SEC_SPII,
    CrfState.TAT: TopoProteinClass.TAT,
    CrfState.MTP: TopoProteinClass.MTP,
    CrfState.CTP: TopoProteinClass.CTP,
}

SORTING_CLASS_TO_STATE_AND_FLAG: dict[TopoProteinClass, tuple[CrfState, PresenceFlags]] = {
    TopoProteinClass.SEC_SPI: (CrfState.SEC_SPI, PresenceFlags.HAS_SEC_SPI),
    TopoProteinClass.SEC_SPII: (CrfState.SEC_SPII, PresenceFlags.HAS_SEC_SPII),
    TopoProteinClass.TAT: (CrfState.TAT, PresenceFlags.HAS_TAT),
    TopoProteinClass.MTP: (CrfState.MTP, PresenceFlags.HAS_MTP),
    TopoProteinClass.CTP: (CrfState.CTP, PresenceFlags.HAS_CTP),
}


class ModalityRegime(Enum):
    """Closed 4-regime inference modality specification."""

    SEQ_1D_ONLY = "1D-only"
    SEQ_1D_MSA = "1D+MSA"
    SEQ_1D_3D = "1D+3D"
    SEQ_1D_MSA_3D = "1D+MSA+3D"

    @property
    def use_msa(self) -> bool:
        return self in (ModalityRegime.SEQ_1D_MSA, ModalityRegime.SEQ_1D_MSA_3D)

    @property
    def use_3d(self) -> bool:
        return self in (ModalityRegime.SEQ_1D_3D, ModalityRegime.SEQ_1D_MSA_3D)


class ArchKind(Enum):
    """Closed candidate architecture taxonomy (Stage 1 v1 + v2 Tier B-lite)."""

    A1 = "A1"
    A2 = "A2"
    B = "B"
    A2_LARGE = "A2-Large"
    A1_V2 = "A1-V2"


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")


@dataclass(frozen=True)
class TierLossWeights:
    """Per-protein multiplicative loss weights indexed by LabelSourceTier."""

    gold_269: float = 1.0
    silver_non_rule: float = 0.7
    silver_slab_3d: float = 0.35
    silver_lipobox_motif: float = 0.7
    silver_tat_sprot: float = 0.7

    def __post_init__(self) -> None:
        _require_positive_finite("gold_269", self.gold_269)
        _require_positive_finite("silver_non_rule", self.silver_non_rule)
        _require_positive_finite("silver_slab_3d", self.silver_slab_3d)
        _require_positive_finite("silver_lipobox_motif", self.silver_lipobox_motif)
        _require_positive_finite("silver_tat_sprot", self.silver_tat_sprot)

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.gold_269,
                self.silver_non_rule,
                self.silver_slab_3d,
                self.silver_lipobox_motif,
                self.silver_tat_sprot,
            ],
            dtype=np.float32,
        )


DEFAULT_TIER_WEIGHTS = TierLossWeights()


@dataclass(frozen=True)
class ClassLossWeights:
    """Per-protein multiplicative loss weights indexed by TopoProteinClass."""

    globular: float = 1.0
    sec_spi: float = 1.0
    sec_spii: float = 1.0
    tat: float = 1.0
    mtp: float = 1.0
    ctp: float = 1.0
    alpha_tm: float = 1.0
    beta_omp: float = 1.0

    def __post_init__(self) -> None:
        _require_positive_finite("globular", self.globular)
        _require_positive_finite("sec_spi", self.sec_spi)
        _require_positive_finite("sec_spii", self.sec_spii)
        _require_positive_finite("tat", self.tat)
        _require_positive_finite("mtp", self.mtp)
        _require_positive_finite("ctp", self.ctp)
        _require_positive_finite("alpha_tm", self.alpha_tm)
        _require_positive_finite("beta_omp", self.beta_omp)

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.globular,
                self.sec_spi,
                self.sec_spii,
                self.tat,
                self.mtp,
                self.ctp,
                self.alpha_tm,
                self.beta_omp,
            ],
            dtype=np.float32,
        )


DEFAULT_CLASS_WEIGHTS = ClassLossWeights()


# Byte-exact 64-byte little-endian NumPy structured dtype matching #[repr(C)] RawTopoRecord
RAW_TOPO_RECORD_DTYPE = np.dtype(
    [
        ("res_offset", "<u8"),
        ("seq_hash64", "<u8"),
        ("cluster_id", "<u4"),
        ("sprot_cluster_id", "<u4"),
        ("tax_id", "<u4"),
        ("msa_depth", "<u4"),
        ("n_eff", "<f4"),
        ("slab_orientation_score", "<f4"),
        ("seq_len", "<u2"),
        ("cleavage_pos", "<u2"),
        ("presence_flags", "<u2"),
        ("tm_span_count", "<u2"),
        ("primary_class", "u1"),
        ("label_tier", "u1"),
        ("coarse_tax", "u1"),
        ("cv_fold", "u1"),
        ("afdb_mean_plddt", "u1"),
        ("slab_source", "u1"),
        ("cluster_source", "u1"),
        ("reserved", "u1", (9,)),
    ],
    align=False,
)
assert RAW_TOPO_RECORD_DTYPE.itemsize == PVTSHD_RECORD_BYTES, (
    f"RAW_TOPO_RECORD_DTYPE must be {PVTSHD_RECORD_BYTES} bytes, got {RAW_TOPO_RECORD_DTYPE.itemsize}"
)
assert RAW_TOPO_RECORD_DTYPE.fields["slab_orientation_score"][1] == 36, (
    "slab_orientation_score must remain at byte offset 36 in RawTopoRecord"
)
