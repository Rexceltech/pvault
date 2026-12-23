# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed domain ADTs and byte-exact PVTSHD01/02/03 & PVTOPO01/04 layout constants."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, IntEnum, IntFlag
from typing import TypedDict, assert_never

import numpy as np
import numpy.typing as npt

PVTSHD_V1_MAGIC = b"PVTSHD01"
PVTSHD_V1_VERSION = 1
PVTSHD_V2_MAGIC = b"PVTSHD02"
PVTSHD_V2_VERSION = 2
PVTSHD_V3_MAGIC = b"PVTSHD03"
PVTSHD_V3_VERSION = 3

PVTSHD_MAGIC = PVTSHD_V1_MAGIC
PVTSHD_VERSION = PVTSHD_V1_VERSION
PVTSHD_HEADER_BYTES = 256
PVTSHD_RECORD_BYTES = 64
PVTSHD_SECTION_ALIGN = 64
PVTSHD_NUM_SECTIONS = 8
PVTSHD_SECTION_DESC_BYTES = 24

PVTOPO_MAGIC = b"PVTOPO04"
PVTOPO_LEGACY_V1_MAGIC = b"PVTOPO01"
PVTOPO_VERSION_V4 = 4
PVTOPO_VERSION = PVTOPO_VERSION_V4
PVTOPO_DEFAULT_MIN_TM_DURATION_AA = 15
PVTOPO_MAX_MIN_TM_DURATION_AA = 32
PVTOPO_HEADER_BYTES = 256
PVTOPO_ALIGN = 64
PVTOPO_MAX_MEMBERS = 5
PVTOPO_MAX_BLOCKS = 8
PVTOPO_TEMP_MIN = 0.5
PVTOPO_TEMP_MAX = 4.0
PVTOPO_DEFAULT_LN_EPS = 1.0e-5

PVTOPO_FLAG_MULTISCALE_STEM = 1 << 0
PVTOPO_FLAG_LATENT23_CRF = 1 << 1
PVTOPO_FLAG_BIOPHYS_1D = 1 << 2
PVTOPO_FLAG_LINEAGE_TAX6 = 1 << 3
PVTOPO_FLAG_CONTINUOUS_NEFF = 1 << 4
PVTOPO_V4_CANONICAL_FLAGS = (
    PVTOPO_FLAG_MULTISCALE_STEM
    | PVTOPO_FLAG_LATENT23_CRF
    | PVTOPO_FLAG_BIOPHYS_1D
    | PVTOPO_FLAG_LINEAGE_TAX6
    | PVTOPO_FLAG_CONTINUOUS_NEFF
)

PVTOPO_WEIGHT_DTYPE_F32 = 0
PVTOPO_WEIGHT_DTYPE_INT8_PER_CHANNEL = 1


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
STRUCT_3D_CHANNELS_V3 = STRUCT_3D_CHANNELS_V1
STRUCT_3D_CHANNELS = STRUCT_3D_CHANNELS_V1
COARSE_TAX_CHANNELS = 4  # Unknown, Euk, Bac, Arc
LINEAGE_TAX6_CHANNELS = 6  # Unknown, EukNonPlastid, EukPlastid, BacGramNeg, BacGramPos, Arc
POS_ENC_CHANNELS = 5  # saturating N/C-term length-invariant encodings
BIOPHYS_1D_CHANNELS = 18  # deterministic, pure-Rust-portable 1D biophysical channels
NUM_STATE_3DI = 20  # State3Di-v2 structural alphabet size (0..=19)
STATE_3DI_IGNORE_INDEX = -100
STATE_3DI_FLAG_SHIFT = 2
STATE_3DI_FLAG_MASK = 0x1F
COL_FLAGS_RESERVED_BIT7 = 0x80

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
FEATURE_DIM_V4_NO_BIOPHYS = (
    NUM_AA_TOKENS
    + MSA_PROFILE_CHANNELS
    + HAS_MSA_CHANNELS
    + STRUCT_3D_CHANNELS_V3
    + LINEAGE_TAX6_CHANNELS
    + POS_ENC_CHANNELS
)  # 61
FEATURE_DIM_V4 = FEATURE_DIM_V4_NO_BIOPHYS + BIOPHYS_1D_CHANNELS  # 79
FEATURE_DIM = FEATURE_DIM_V1

PVTSHD_SUPPORTED_FORMATS: dict[tuple[bytes, int], int] = {
    (PVTSHD_V1_MAGIC, PVTSHD_V1_VERSION): STRUCT_3D_CHANNELS_V1,
    (PVTSHD_V2_MAGIC, PVTSHD_V2_VERSION): STRUCT_3D_CHANNELS_V2,
    (PVTSHD_V3_MAGIC, PVTSHD_V3_VERSION): STRUCT_3D_CHANNELS_V3,
}

# Feature channel slice boundaries (V1 = 59-dim, V2 = 63-dim, V4 = 79-dim)
SLICE_AA = slice(0, 21)
SLICE_MSA = slice(21, 43)
IDX_HAS_MSA = 43
SLICE_3D = slice(44, 50)
IDX_HAS_3D = 49
SLICE_TAX = slice(50, 54)
SLICE_POS = slice(54, 59)

SLICE_TAX6 = slice(50, 56)
SLICE_POS_TAX6 = slice(56, 61)
SLICE_BIOPHYS_V4 = slice(61, 79)

SLICE_3D_V2 = slice(44, 54)
SLICE_3D_SLAB_V2 = slice(50, 54)  # ch6..9: slab_z_abs, slab_z_signed, slab_alpha_conf, slab_beta_conf
SLICE_3D_SLAB_CONF_V2 = slice(52, 54)  # ch8..9: slab_alpha_conf, slab_beta_conf
SLICE_TAX_V2 = slice(54, 58)
SLICE_POS_V2 = slice(58, 63)


def neff_to_confidence(n_eff: float) -> float:
    """Continuous MSA depth confidence clamp(log2(1 + max(n_eff, 0)) / 6.0, 0.0, 1.0)."""
    if not math.isfinite(n_eff) or n_eff <= 0.0:
        return 0.0
    val = math.log2(1.0 + n_eff) / 6.0
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return val


class FeatureConfigDict(TypedDict):
    """Typed JSON representation of FeatureConfig."""

    use_slab_channels: bool
    use_biophys_1d: bool
    use_lineage_tax6: bool
    use_continuous_neff: bool


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Closed feature-layout configuration supporting Arm 0 (59-ch), legacy V2, and PVTOPO04 (79-ch)."""

    use_slab_channels: bool = False
    use_biophys_1d: bool = False
    use_lineage_tax6: bool = False
    use_continuous_neff: bool = True

    def resolve_for_shard_channels(
        self,
        shard_struct3d_channels: int,
        *,
        format_version: int = PVTSHD_V1_VERSION,
    ) -> tuple[int, int, slice, slice, slice, slice | None]:
        """Returns (feature_dim, effective_s3d_ch, slice_3d, slice_tax, slice_pos, slice_biophys)."""
        if shard_struct3d_channels not in (STRUCT_3D_CHANNELS_V1, STRUCT_3D_CHANNELS_V2):
            raise ValueError(
                f"Unsupported shard struct3d_channels {shard_struct3d_channels} "
                f"(expected {STRUCT_3D_CHANNELS_V1} or {STRUCT_3D_CHANNELS_V2})"
            )
        if format_version == PVTSHD_V3_VERSION and self.use_slab_channels:
            raise ValueError(
                "FeatureConfig.use_slab_channels=True is forbidden on PVTSHD03 shards "
                "(INV-TOPO-V4-CLEAN-LABELS-1)"
            )
        if self.use_slab_channels and self.use_lineage_tax6:
            raise ValueError(
                "FeatureConfig cannot combine legacy slab channels (use_slab_channels=True) "
                "with 6-bucket LineageTax6 (use_lineage_tax6=True)"
            )
        effective_s3d = (
            STRUCT_3D_CHANNELS_V2
            if (shard_struct3d_channels == STRUCT_3D_CHANNELS_V2 and self.use_slab_channels)
            else STRUCT_3D_CHANNELS_V1
        )
        if self.use_lineage_tax6:
            base_dim = FEATURE_DIM_V4_NO_BIOPHYS
            slice_3d = SLICE_3D
            slice_tax = SLICE_TAX6
            slice_pos = SLICE_POS_TAX6
        else:
            base_dim, slice_3d, slice_tax, slice_pos = feature_layout_for_struct3d_channels(
                effective_s3d
            )
        if self.use_biophys_1d:
            slice_biophys: slice | None = slice(base_dim, base_dim + BIOPHYS_1D_CHANNELS)
            return (
                base_dim + BIOPHYS_1D_CHANNELS,
                effective_s3d,
                slice_3d,
                slice_tax,
                slice_pos,
                slice_biophys,
            )
        return base_dim, effective_s3d, slice_3d, slice_tax, slice_pos, None

    def to_dict(self) -> FeatureConfigDict:
        return {
            "use_slab_channels": self.use_slab_channels,
            "use_biophys_1d": self.use_biophys_1d,
            "use_lineage_tax6": self.use_lineage_tax6,
            "use_continuous_neff": self.use_continuous_neff,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> FeatureConfig:
        return cls(
            use_slab_channels=bool(raw.get("use_slab_channels", False)),
            use_biophys_1d=bool(raw.get("use_biophys_1d", False)),
            use_lineage_tax6=bool(raw.get("use_lineage_tax6", False)),
            use_continuous_neff=bool(raw.get("use_continuous_neff", True)),
        )


DEFAULT_FEATURE_CONFIG = FeatureConfig()


def feature_layout_for_struct3d_channels(
    struct3d_channels: int,
) -> tuple[int, slice, slice, slice]:
    """Returns (feature_dim, slice_3d, slice_tax, slice_pos) for 6-ch or 10-ch 3D layouts (4-ch tax)."""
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
NUM_LATENT_CRF_STATES = 23
ALL_VALID_LATENT_CRF_MASK = (1 << NUM_LATENT_CRF_STATES) - 1  # 0x7FFFFF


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
    """Closed 6-tier supervision provenance matching RawTopoRecord.label_tier."""

    GOLD_269 = 0
    SILVER_NON_RULE = 1
    SILVER_SLAB_3D = 2
    SILVER_LIPOBOX_MOTIF = 3
    SILVER_TAT_SPROT = 4
    GOLD_MEMPROTMD = 5

    @property
    def display_name(self) -> str:
        if self is LabelSourceTier.GOLD_269:
            return "Gold269"
        if self is LabelSourceTier.SILVER_NON_RULE:
            return "SilverNonRule"
        if self is LabelSourceTier.SILVER_SLAB_3D:
            return "SilverSlab3d"
        if self is LabelSourceTier.SILVER_LIPOBOX_MOTIF:
            return "SilverLipoboxMotif"
        if self is LabelSourceTier.SILVER_TAT_SPROT:
            return "SilverTatSprot"
        if self is LabelSourceTier.GOLD_MEMPROTMD:
            return "GoldMemProtMd"
        assert_never(self)


class CoarseTaxonomy(IntEnum):
    """Closed 4-value coarse superkingdom matching RawTopoRecord.coarse_tax."""

    UNKNOWN = 0
    EUK = 1
    BAC = 2
    ARC = 3


class LineageTax6(IntEnum):
    """Closed 6-bucket biological tax.pvtax lineage matching RawTopoRecord.lineage_tax6 (byte 55)."""

    UNKNOWN = 0
    EUK_NON_PLASTID = 1
    EUK_PLASTID = 2
    BAC_GRAM_NEG = 3
    BAC_GRAM_POS = 4
    ARC = 5

    @property
    def display_name(self) -> str:
        if self is LineageTax6.UNKNOWN:
            return "Unknown"
        if self is LineageTax6.EUK_NON_PLASTID:
            return "EukNonPlastid"
        if self is LineageTax6.EUK_PLASTID:
            return "EukPlastid"
        if self is LineageTax6.BAC_GRAM_NEG:
            return "BacGramNeg"
        if self is LineageTax6.BAC_GRAM_POS:
            return "BacGramPos"
        if self is LineageTax6.ARC:
            return "Arc"
        assert_never(self)


def coarse_tax_to_lineage_tax6(coarse_tax: CoarseTaxonomy) -> LineageTax6:
    """Deterministic fallback mapping legacy CoarseTaxonomy -> LineageTax6."""
    if coarse_tax is CoarseTaxonomy.UNKNOWN:
        return LineageTax6.UNKNOWN
    if coarse_tax is CoarseTaxonomy.EUK:
        return LineageTax6.EUK_NON_PLASTID
    if coarse_tax is CoarseTaxonomy.BAC:
        return LineageTax6.BAC_GRAM_NEG
    if coarse_tax is CoarseTaxonomy.ARC:
        return LineageTax6.ARC
    assert_never(coarse_tax)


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
    HAS_MEMPROTMD_LABEL = 1 << 15


ALL_SORTING_PRESENCE_FLAGS = (
    PresenceFlags.HAS_SEC_SPI
    | PresenceFlags.HAS_SEC_SPII
    | PresenceFlags.HAS_TAT
    | PresenceFlags.HAS_MTP
    | PresenceFlags.HAS_CTP
)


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


class LatentCrfState(IntEnum):
    """Closed 23-state Latent Region Sub-State semi-Markov CRF state space (PVTOPO04)."""

    INSIDE = 0
    OUTSIDE = 1
    OMP_PERIPLASM = 2
    OMP_OUTSIDE = 3
    ALPHA_TM_IN_TO_OUT = 4
    ALPHA_TM_OUT_TO_IN = 5
    BETA_OMP_IN_TO_OUT = 6
    BETA_OMP_OUT_TO_IN = 7
    SP_N = 8
    SP_H = 9
    SP_C = 10
    SP_CS = 11
    LIPO_N = 12
    LIPO_H = 13
    LIPO_CS = 14
    TAT_N = 15
    TAT_H = 16
    TAT_C = 17
    TAT_CS = 18
    MTP_BODY = 19
    MTP_CS = 20
    CTP_BODY = 21
    CTP_CS = 22


LATENT23_TO_CANON13: tuple[int, ...] = (
    int(CrfState.INSIDE),
    int(CrfState.OUTSIDE),
    int(CrfState.OMP_PERIPLASM),
    int(CrfState.OMP_OUTSIDE),
    int(CrfState.ALPHA_TM_IN_TO_OUT),
    int(CrfState.ALPHA_TM_OUT_TO_IN),
    int(CrfState.BETA_OMP_IN_TO_OUT),
    int(CrfState.BETA_OMP_OUT_TO_IN),
    int(CrfState.SEC_SPI),
    int(CrfState.SEC_SPI),
    int(CrfState.SEC_SPI),
    int(CrfState.SEC_SPI),
    int(CrfState.SEC_SPII),
    int(CrfState.SEC_SPII),
    int(CrfState.SEC_SPII),
    int(CrfState.TAT),
    int(CrfState.TAT),
    int(CrfState.TAT),
    int(CrfState.TAT),
    int(CrfState.MTP),
    int(CrfState.MTP),
    int(CrfState.CTP),
    int(CrfState.CTP),
)
assert len(LATENT23_TO_CANON13) == NUM_LATENT_CRF_STATES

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

LATENT23_ALPHA_LOOP_MASK = (1 << LatentCrfState.INSIDE) | (1 << LatentCrfState.OUTSIDE)
LATENT23_ALPHA_TM_MASK = (1 << LatentCrfState.ALPHA_TM_IN_TO_OUT) | (
    1 << LatentCrfState.ALPHA_TM_OUT_TO_IN
)
LATENT23_ALPHA_WILDCARD_MASK = LATENT23_ALPHA_LOOP_MASK | LATENT23_ALPHA_TM_MASK
LATENT23_OMP_LOOP_MASK = (1 << LatentCrfState.OMP_PERIPLASM) | (1 << LatentCrfState.OMP_OUTSIDE)
LATENT23_BETA_OMP_MASK = (1 << LatentCrfState.BETA_OMP_IN_TO_OUT) | (
    1 << LatentCrfState.BETA_OMP_OUT_TO_IN
)
LATENT23_OMP_WILDCARD_MASK = LATENT23_OMP_LOOP_MASK | LATENT23_BETA_OMP_MASK


@dataclass(frozen=True, slots=True)
class LatentSortingFamilySpec:
    """Closed specification of one sorting-signal family in the 23-state Latent-CS CRF."""

    protein_class: TopoProteinClass
    canon_state: CrfState
    presence_flag: PresenceFlags
    pre_cs_states: tuple[LatentCrfState, ...]
    cs_state: LatentCrfState

    @property
    def min_chain_len(self) -> int:
        return len(self.pre_cs_states) + 1

    @property
    def pre_cs_mask(self) -> int:
        mask = 0
        for st in self.pre_cs_states:
            mask |= 1 << int(st)
        return mask

    @property
    def cs_mask(self) -> int:
        return 1 << int(self.cs_state)

    @property
    def all_states_mask(self) -> int:
        return self.pre_cs_mask | self.cs_mask


LATENT_SORTING_FAMILIES: tuple[LatentSortingFamilySpec, ...] = (
    LatentSortingFamilySpec(
        protein_class=TopoProteinClass.SEC_SPI,
        canon_state=CrfState.SEC_SPI,
        presence_flag=PresenceFlags.HAS_SEC_SPI,
        pre_cs_states=(LatentCrfState.SP_N, LatentCrfState.SP_H, LatentCrfState.SP_C),
        cs_state=LatentCrfState.SP_CS,
    ),
    LatentSortingFamilySpec(
        protein_class=TopoProteinClass.SEC_SPII,
        canon_state=CrfState.SEC_SPII,
        presence_flag=PresenceFlags.HAS_SEC_SPII,
        pre_cs_states=(LatentCrfState.LIPO_N, LatentCrfState.LIPO_H),
        cs_state=LatentCrfState.LIPO_CS,
    ),
    LatentSortingFamilySpec(
        protein_class=TopoProteinClass.TAT,
        canon_state=CrfState.TAT,
        presence_flag=PresenceFlags.HAS_TAT,
        pre_cs_states=(LatentCrfState.TAT_N, LatentCrfState.TAT_H, LatentCrfState.TAT_C),
        cs_state=LatentCrfState.TAT_CS,
    ),
    LatentSortingFamilySpec(
        protein_class=TopoProteinClass.MTP,
        canon_state=CrfState.MTP,
        presence_flag=PresenceFlags.HAS_MTP,
        pre_cs_states=(LatentCrfState.MTP_BODY,),
        cs_state=LatentCrfState.MTP_CS,
    ),
    LatentSortingFamilySpec(
        protein_class=TopoProteinClass.CTP,
        canon_state=CrfState.CTP,
        presence_flag=PresenceFlags.HAS_CTP,
        pre_cs_states=(LatentCrfState.CTP_BODY,),
        cs_state=LatentCrfState.CTP_CS,
    ),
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
    """Closed neural architecture discriminant serialized in PVTOPO04 headers."""

    A1 = 1
    A1_V2 = 2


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
        if self is ModalityRegime.SEQ_1D_ONLY or self is ModalityRegime.SEQ_1D_3D:
            return False
        if self is ModalityRegime.SEQ_1D_MSA or self is ModalityRegime.SEQ_1D_MSA_3D:
            return True
        assert_never(self)

    @property
    def use_3d(self) -> bool:
        if self is ModalityRegime.SEQ_1D_ONLY or self is ModalityRegime.SEQ_1D_MSA:
            return False
        if self is ModalityRegime.SEQ_1D_3D or self is ModalityRegime.SEQ_1D_MSA_3D:
            return True
        assert_never(self)


class ArchKind(Enum):
    """Closed candidate architecture taxonomy (v1, v2 Tier B-lite, and PVTOPO04 ConvBiGRU)."""

    A1 = "A1"
    A2 = "A2"
    B = "B"
    A2_LARGE = "A2-Large"
    A1_V2 = "A1-V2"
    CONV_BIGRU = "ConvBiGRU"


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")


@dataclass(frozen=True, slots=True)
class TierLossWeights:
    """Per-protein multiplicative loss weights indexed by LabelSourceTier."""

    gold_269: float = 1.0
    silver_non_rule: float = 0.7
    silver_slab_3d: float = 0.35
    silver_lipobox_motif: float = 0.7
    silver_tat_sprot: float = 0.7
    gold_memprotmd: float = 1.0

    def __post_init__(self) -> None:
        _require_positive_finite("gold_269", self.gold_269)
        _require_positive_finite("silver_non_rule", self.silver_non_rule)
        _require_positive_finite("silver_slab_3d", self.silver_slab_3d)
        _require_positive_finite("silver_lipobox_motif", self.silver_lipobox_motif)
        _require_positive_finite("silver_tat_sprot", self.silver_tat_sprot)
        _require_positive_finite("gold_memprotmd", self.gold_memprotmd)

    def as_array(self) -> npt.NDArray[np.float32]:
        return np.array(
            [
                self.gold_269,
                self.silver_non_rule,
                self.silver_slab_3d,
                self.silver_lipobox_motif,
                self.silver_tat_sprot,
                self.gold_memprotmd,
            ],
            dtype=np.float32,
        )


DEFAULT_TIER_WEIGHTS = TierLossWeights()


@dataclass(frozen=True, slots=True)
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

    def as_array(self) -> npt.NDArray[np.float32]:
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
        ("lineage_tax6", "u1"),
        ("reserved", "u1", (8,)),
    ],
    align=False,
)
assert RAW_TOPO_RECORD_DTYPE.itemsize == PVTSHD_RECORD_BYTES, (
    f"RAW_TOPO_RECORD_DTYPE must be {PVTSHD_RECORD_BYTES} bytes, got {RAW_TOPO_RECORD_DTYPE.itemsize}"
)
assert RAW_TOPO_RECORD_DTYPE.fields is not None
assert RAW_TOPO_RECORD_DTYPE.fields["slab_orientation_score"][1] == 36, (
    "slab_orientation_score must remain at byte offset 36 in RawTopoRecord"
)
assert RAW_TOPO_RECORD_DTYPE.fields["lineage_tax6"][1] == 55, (
    "lineage_tax6 must reside at byte offset 55 in RawTopoRecord"
)
