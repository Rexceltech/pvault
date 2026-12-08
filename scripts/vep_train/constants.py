# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bit-exact PVVSHD01/PVVSHD02/PVVSHD03 binary layout constants, numpy dtypes, domain enums, and CRC-32C."""

from __future__ import annotations

from enum import Enum, IntEnum, IntFlag
import struct
from typing import Any
import numpy as np

PVVSHD_MAGIC: bytes = b"PVVSHD01"
PVVSHD_VERSION: int = 1
PVVSHD_V2_MAGIC: bytes = b"PVVSHD02"
PVVSHD_V2_VERSION: int = 2
PVVSHD_V3_MAGIC: bytes = b"PVVSHD03"
PVVSHD_V3_VERSION: int = 3
PVVSHD_SECTION_ALIGN: int = 64
PVVSHD_HEADER_BYTES: int = 1024
PVVSHD_RECORD_BYTES: int = 192
PVVSHD_V2_RECORD_BYTES: int = 256
PVVSHD_V3_RECORD_BYTES: int = PVVSHD_V2_RECORD_BYTES
PVVSHD_SECTION_DESC_BYTES: int = 24
PVVSHD_NUM_SECTIONS: int = 22
PVVSHD_V2_NUM_SECTIONS: int = 33
PVVSHD_V2_RESERVED_TAIL_BYTES: int = 104
PVVSHD_V3_NUM_SECTIONS: int = 35
PVVSHD_V3_RESERVED_TAIL_BYTES: int = 56

MIN_VEP_SEQ_LEN: int = 32
MAX_VEP_SEQ_LEN: int = 2048
MAX_CONFORMERS: int = 4
MAX_HOMOLOGS: int = 8
MAX_PARTNER_RESIDUES: int = 256
TOP_K_APCMI: int = 32
NUM_DEPTH_TIERS: int = 3
NUM_PHYLO_SHELLS: int = 3
# Exact shell identity ordering verified in `pvault/crates/vep-train/src/phylo_msa.rs:append_tier_phylo_shells`:
#   shell 0 (SHALLOWEST): id > 0.70 homologs (+ anchor row 0 in v1; strictly non-anchor in v2)
#   shell 1 (MID):        0.40 <= id <= 0.70 homologs only
#   shell 2 (DEEPEST):    id < 0.40 homologs only
SHALLOWEST_PHYLO_SHELL_IDX: int = 0
NUM_AA_CHANNELS: int = 20
AA_ALPHABET: str = "ACDEFGHIKLMNPQRSTVWY"
# Canonical 20x20 NCBI BLOSUM62 integer half-bit scores in `AA_ALPHABET` (`0..20`) order,
# bit-identical to `pvault_core::blosum::BLOSUM62_SCORES[0..20][0..20]`.
BLOSUM62_20X20_SCORES: tuple[tuple[int, ...], ...] = (
    (4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2),  # A
    (0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2),  # C
    (-2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3),  # D
    (-1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2),  # E
    (-2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3),  # F
    (0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3),  # G
    (-2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2),  # H
    (-1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1),  # I
    (-1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2),  # K
    (-1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1),  # L
    (-1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1),  # M
    (-2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2),  # N
    (-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3),  # P
    (-1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1),  # Q
    (-1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2),  # R
    (1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2),  # S
    (0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2),  # T
    (0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1),  # V
    (-3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2),  # W
    (-2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7),  # Y
)
assert len(BLOSUM62_20X20_SCORES) == NUM_AA_CHANNELS
assert all(len(row) == NUM_AA_CHANNELS for row in BLOSUM62_20X20_SCORES)
NUM_AUX_CONT_CHANNELS: int = 4
NUM_TIER_SCALAR_CHANNELS: int = 4
NUM_KINGDOM_RATE_CHANNELS: int = 2
NUM_PVTOPO_STATES: int = 13
NUM_HSE_CHANNELS: int = 2
NUM_INDEL_HMM_CHANNELS: int = 4
NUM_COFACTOR_GEOM_CHANNELS: int = 2
NUM_CLOSURE_3D_CHANNELS: int = 5
INDEL_HMM_VALID_KNOWN_MASK: int = 0x0F
INDEL_SS_CLASS_MAX: int = 6
INDEL_SS_CA_BRIDGE_VALID_BIT: int = 0x80
STATE3DI_UNMODELED_CODE: int = 21
BACKBONE_COORD_FLOATS: int = 12
NUM_CV_FOLDS: int = 5
UNKNOWN_OR_GAP_AA_U8: int = 20
UNMAPPED_CLUSTER_ID: int = 0xFFFF_FFFF
NO_OFFSET: int = 0xFFFF_FFFF_FFFF_FFFF
NO_TIER_SLOT: int = 0xFF

# ---------------------------------------------------------------------------
# Phase 2 Trainer & PVVEP01 Zero-Copy BLIS Binary Weight Format Constants
# ---------------------------------------------------------------------------

PVVEP_MAGIC: bytes = b"PVVEP01\x00"
PVVEP_VERSION: int = 1
PVVEP_ALIGN: int = 64
PVVEP_HEADER_BYTES: int = 256
PVVEP_MAX_MEMBERS: int = 5
PVVEP_DEFAULT_LN_EPS: float = 1.0e-5
PVVEP_ENSEMBLE_MEAN_POTTS: int = 0

# ---------------------------------------------------------------------------
# Stage 2 PVVEP02 Independent Dual-Tower Zero-Copy BLIS Binary Format Constants
# ---------------------------------------------------------------------------

PVVEP02_MAGIC: bytes = b"PVVEP02\x00"
PVVEP02_VERSION: int = 2
PVVEP02_ALIGN: int = 64
PVVEP02_HEADER_BYTES: int = 512
PVVEP02_MAX_MEMBERS: int = 5
PVVEP02_HEADER_RESERVED_BYTES: int = 200

PVVEP02_FLAG_HAS_STRUCT3D: int = 1 << 0
PVVEP02_FLAG_HAS_EVO: int = 1 << 1
PVVEP02_FLAG_EVO_USE_PSSM_SKIP: int = 1 << 2
PVVEP02_FLAG_EVO_USE_CLADE_SKIP: int = 1 << 3
PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM: int = 1 << 4
PVVEP02_FLAG_EVO_USE_JS_SHRINK: int = 1 << 5
PVVEP02_FLAG_EVO_USE_GEMME_WTFREE: int = 1 << 6
PVVEP02_FLAG_EVO_USE_CTMC_PRIOR: int = 1 << 7
PVVEP02_FLAG_EVO_USE_LOW_RANK_J: int = 1 << 8
PVVEP02_KNOWN_FLAGS_MASK: int = (
    PVVEP02_FLAG_HAS_STRUCT3D
    | PVVEP02_FLAG_HAS_EVO
    | PVVEP02_FLAG_EVO_USE_PSSM_SKIP
    | PVVEP02_FLAG_EVO_USE_CLADE_SKIP
    | PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM
    | PVVEP02_FLAG_EVO_USE_JS_SHRINK
    | PVVEP02_FLAG_EVO_USE_GEMME_WTFREE
    | PVVEP02_FLAG_EVO_USE_CTMC_PRIOR
    | PVVEP02_FLAG_EVO_USE_LOW_RANK_J
)

PVVEP02_FUSION_GLOBAL: int = 0
PVVEP02_FUSION_PER_RESIDUE_CONVEX: int = 1
PVVEP02_FUSION_C3D_GATED_ADDITIVE: int = 2
PVVEP02_FUSION_MODE_C3D_GATED_ADDITIVE: int = PVVEP02_FUSION_C3D_GATED_ADDITIVE
PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS: int = 3
PVVEP02_FUSION_MODE_C3D_GATED_ADDITIVE_CONS: int = PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS
PVVEP02_ENSEMBLE_MEAN_POTTS: int = 0
PVVEP02_WEIGHT_DTYPE_FP32_BLIS: int = 0

PVVEP02_DEFAULT_FUSION_WEIGHT: float = 2.0
PVVEP02_DEFAULT_NEFF_RAMP_K: float = 8.0
PVVEP02_DEFAULT_RMS_EPS: float = 1.0e-6
PVVEP02_DEFAULT_RMS_MIN_SCALE: float = 1.0e-3
PVVEP02_DEFAULT_FUSION_CONS_LAMBDA: float = 0.5
PVVEP02_DEFAULT_FUSION_GEMME_ALPHA: float = 0.0

PVVEP02_STRUCT3D_NODE_IN_DIM: int = 76
PVVEP02_STRUCT3D_EDGE_SCALAR_DIM: int = 3
PVVEP02_EVO_NODE_IN_DIM: int = 119
PVVEP02_EVO_GEMME_WTFREE_DIM: int = 40
PVVEP02_EVO_NODE_IN_DIM_V3: int = PVVEP02_EVO_NODE_IN_DIM + PVVEP02_EVO_GEMME_WTFREE_DIM
PVVEP02_EVO_EDGE_SCALAR_DIM: int = 4
PVVEP02_EVO_SKIP_GATE_IN_DIM: int = 6
PVVEP02_DEFAULT_PARTNER_K_NEIGHBORS: int = 8
PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM: float = 22.0
PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN: int = 16
PVVEP02_DEFAULT_PSSM_SKIP_EPS: float = 1.0e-3
PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE: float = 2.0
PVVEP02_DEFAULT_PSSM_BLOSUM_K: float = 16.0
PVVEP02_DEFAULT_EVO_CTMC_K: float = 16.0
PVVEP02_DEFAULT_JS_SHRINK_K: float = 64.0
PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN: int = 16
PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE: float = 2.0
PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN: int = 16
PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE: float = 3.0

VEP_DEFAULT_K_NEIGHBORS: int = 32
VEP_DUAL_3D_NEIGHBORS: int = 24
VEP_DUAL_APCMI_NEIGHBORS: int = 8
VEP_MSA_LOCAL_NEIGHBORS: int = 12
VEP_MSA_APCMI_NEIGHBORS: int = 20
VEP_DEFAULT_NUM_RBF: int = 16
VEP_DEFAULT_MAX_REL_POS: int = 32
VEP_RBF_D_MIN: float = 2.0
VEP_RBF_D_MAX: float = 22.0
VEP_NUM_PAIR_ATOMS: int = 25
VEP_SE3_EDGE_DIM: int = 15
VEP_EDGE_SCALAR_DIM: int = 4

# Strict zero-WT-leakage / zero-target-leakage encoder channel layout:
# Base (CPU-emitted): 35 (3D local geom + AFDB-only pLDDT) + 73 (MSA phylo) + 9 (1D pos + regime) = 117
# On-device backbone torsions: 9 (sin/cos phi,psi,omega + 3 valid masks) -> Total node_in_dim = 126.
VEP_BASE_NODE_DIM: int = 117
VEP_TORSION_DIM: int = 9
VEP_NODE_IN_DIM: int = VEP_BASE_NODE_DIM + VEP_TORSION_DIM
VEP_NUM_FUNC_SITE_CHANNELS: int = 7
VEP_NUM_INDEL_CHANNELS: int = 2


class ModalityRegime(IntEnum):
    """Closed 3-regime inference & modality-dropout domain discriminant."""

    DUAL_3D_MSA = 0
    STRUCT_3D_ONLY = 1
    MSA_ONLY = 2


class MsaSupervisionPolicy(str, Enum):
    """Explicit policy controlling which tokens receive deep-MSA KL & indel BCE supervision."""

    ALL_VALID_TOKENS = "all_valid"
    NO_UNMASKED_FULL_COPY = "no_unmasked_full_copy"


def compute_vep_edge_in_dim(
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> int:
    """Computes exact on-device edge feature width for `(num_rbf, max_rel_pos)`."""
    return (
        VEP_NUM_PAIR_ATOMS * int(num_rbf)
        + VEP_SE3_EDGE_DIM
        + (2 * int(max_rel_pos) + 1)
        + VEP_EDGE_SCALAR_DIM
    )


def compute_pvvep02_struct3d_edge_in_dim(
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> int:
    """Computes exact `Struct3dTowerV2` edge feature width (`483` at `num_rbf=16, max_rel_pos=32`)."""
    return (
        VEP_NUM_PAIR_ATOMS * int(num_rbf)
        + VEP_SE3_EDGE_DIM
        + (2 * int(max_rel_pos) + 1)
        + PVVEP02_STRUCT3D_EDGE_SCALAR_DIM
    )


def compute_pvvep02_evo_edge_in_dim(
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> int:
    """Computes exact `EvoTowerV2` edge feature width (`69` at `max_rel_pos=32`)."""
    return (2 * int(max_rel_pos) + 1) + PVVEP02_EVO_EDGE_SCALAR_DIM

HEADER_PREFIX_STRUCT = struct.Struct("<8sIIIIIIQQQQ32s28sI")
SECTION_DESC_STRUCT = struct.Struct("<QQII")
assert HEADER_PREFIX_STRUCT.size == 128
assert SECTION_DESC_STRUCT.size == PVVSHD_SECTION_DESC_BYTES
assert 128 + PVVSHD_NUM_SECTIONS * PVVSHD_SECTION_DESC_BYTES + 368 == PVVSHD_HEADER_BYTES
assert (
    128 + PVVSHD_V2_NUM_SECTIONS * PVVSHD_SECTION_DESC_BYTES + PVVSHD_V2_RESERVED_TAIL_BYTES
    == PVVSHD_HEADER_BYTES
)
assert (
    128 + PVVSHD_V3_NUM_SECTIONS * PVVSHD_SECTION_DESC_BYTES + PVVSHD_V3_RESERVED_TAIL_BYTES
    == PVVSHD_HEADER_BYTES
)

SECTION_NAMES: tuple[str, ...] = (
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
)
assert len(SECTION_NAMES) == PVVSHD_NUM_SECTIONS

SECTION_NAMES_V2: tuple[str, ...] = SECTION_NAMES + (
    "evo_clade_jump_u8",
    "evo_clade_depth_u8",
    "indel_hmm_trans_f16",
    "indel_hmm_valid_u8",
    "indel_ins_aa_u8",
    "partner_coord_n_ca_c_o_f32",
    "partner_meta_u32",
    "cofactor_class_mask_u16",
    "cofactor_geom_f16",
    "closure_3d_f16",
    "indel_ss_class_u8",
)
assert len(SECTION_NAMES_V2) == PVVSHD_V2_NUM_SECTIONS

SECTION_NAMES_V3: tuple[str, ...] = SECTION_NAMES_V2 + (
    "evo_gemme_epi_f16",
    "evo_gemme_ind_f16",
)
assert len(SECTION_NAMES_V3) == PVVSHD_V3_NUM_SECTIONS

_RAW_VEP_RECORD_V1_FIELDS: list[tuple[Any, ...]] = [
    ("res_offset", "<u8"),
    ("coord_offset", "<u8"),
    ("sec_conf_offset", "<u8"),
    ("msa_res_offset", "<u8"),
    ("shell_block_offset", "<u8"),
    ("tier_scalar_offset", "<u8"),
    ("homolog_offset", "<u8"),
    ("apc_row_offset", "<u8"),
    ("pvtopo_offset", "<u8"),
    ("seq_hash64", "<u8"),
    ("cath_h_key", "<u8"),
    ("u30_cid", "<u4"),
    ("sprot_cid", "<u4"),
    ("pfam_fam_id", "<u4"),
    ("pfam_clan_id", "<u4"),
    ("tax_id", "<u4"),
    ("msa_depth_full", "<u4"),
    ("aux_flags", "<u4"),
    ("seq_len", "<u2"),
    ("resolution_hundredths", "<u2"),
    ("mean_plddt_x100", "<u2"),
    ("shell_present_mask", "<u2"),
    ("n_eff_tier_f16", "<f2", (NUM_DEPTH_TIERS,)),
    ("shell_log1p_neff_f16", "<f2", (NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS,)),
    ("fold_id", "u1"),
    ("stratum", "u1"),
    ("modality", "u1"),
    ("num_conformers", "u1"),
    ("num_distinct_tiers", "u1"),
    ("tier_dedup_map", "u1", (NUM_DEPTH_TIERS,)),
    ("homolog_count", "u1"),
    ("kingdom_breadth_mask", "u1"),
    ("coarse_tax", "u1"),
    ("msa_source", "u1"),
    ("reserved", "u1", (32,)),
]

RAW_VEP_RECORD_DTYPE = np.dtype(_RAW_VEP_RECORD_V1_FIELDS, align=False)
assert RAW_VEP_RECORD_DTYPE.itemsize == PVVSHD_RECORD_BYTES

RAW_VEP_RECORD_V2_DTYPE = np.dtype(
    _RAW_VEP_RECORD_V1_FIELDS
    + [
        ("partner_offset", "<u8"),
        ("evo_tier_res_offset", "<u8"),
        ("partner_count", "<u2"),
        ("reserved_v2", "u1", (46,)),
    ],
    align=False,
)
assert RAW_VEP_RECORD_V2_DTYPE.itemsize == PVVSHD_V2_RECORD_BYTES
assert RAW_VEP_RECORD_V2_DTYPE.fields is not None
assert RAW_VEP_RECORD_V2_DTYPE.fields["partner_offset"][1] == 192
assert RAW_VEP_RECORD_V2_DTYPE.fields["evo_tier_res_offset"][1] == 200
assert RAW_VEP_RECORD_V2_DTYPE.fields["partner_count"][1] == 208
assert RAW_VEP_RECORD_V2_DTYPE.fields["reserved_v2"][1] == 210


class VepCorpusStratum(IntEnum):
    PDB100 = 1
    AFDB_SWISSPROT = 2
    MSA_ONLY = 3


class StructureModality(IntEnum):
    NONE = 0
    EXPERIMENTAL = 1
    ALPHAFOLD = 2


class MsaDepthTier(IntEnum):
    SHALLOW = 0
    MID = 1
    FULL = 2


class MsaSourceKind(IntEnum):
    NONE = 0
    UNIREF30 = 1
    PFAM_A = 2
    UNIREF30_PLUS_PFAM_A = 3


class AuxPresenceFlags(IntFlag):
    NONE = 0
    HAS_3D_COORDS = 1 << 0
    CONFORMER_RMSF = 1 << 1
    NORM_BFACTOR = 1 << 2
    BIOASSEMBLY_INTERFACE = 1 << 3
    BIOLIP2_LIGAND_METAL = 1 << 4
    SPROT_ACTIVE_SITE = 1 << 5
    PVTOPO_V2 = 1 << 6
    PHYLO_KINGDOM_RATE = 1 << 7
    HAS_MSA = 1 << 8
    HAS_HOMOLOGS = 1 << 9
    HAS_POSITIVE_INTERFACE = 1 << 10
    HAS_POSITIVE_LIGAND_OR_METAL = 1 << 11
    HAS_POSITIVE_SPROT_SITE = 1 << 12
    HAS_POSITIVE_SPROT_DISULFID = 1 << 13
    HAS_POSITIVE_SPROT_PTM = 1 << 14
    HAS_POSITIVE_SPROT_NUCLEIC_BIND = 1 << 15
    HAS_3D_GEOM_TRACKS = 1 << 16
    HAS_PARTNER_3D = 1 << 17
    HAS_COFACTOR_3D = 1 << 18
    HAS_CLADE_JUMP = 1 << 19
    HAS_INDEL_HMM = 1 << 20
    HAS_GEMME_WTFREE = 1 << 21


class CofactorPocketBits(IntFlag):
    """Typed 10-bit AA-agnostic PV3DCOF2 pocket bitmask (`bits 0..=9`)."""

    NONE = 0
    PROSTHETIC_METAL_OR_REDOX = 1 << 0
    CATALYTIC_METAL = 1 << 1
    PORPHYRIN_HEME = 1 << 2
    FE_S_CLUSTER = 1 << 3
    FOLDING_ESSENTIAL_LIGAND = 1 << 4
    REVERSIBLE_SUBSTRATE = 1 << 5
    SMALL_MOLECULE_LIGAND = 1 << 6
    COVALENT_LINK = 1 << 7
    INTERCHAIN_BRIDGE = 1 << 8
    HAS_BACKBONE_DONOR = 1 << 9
    KNOWN_MASK = 0x03FF


class ResidueAuxBits(IntFlag):
    BIOASSEMBLY_INTERFACE = 1 << 0
    BIOLIP2_LIGAND = 1 << 1
    BIOLIP2_METAL = 1 << 2
    SPROT_ACT_SITE = 1 << 3
    SPROT_BINDING = 1 << 4
    SPROT_DISULFID = 1 << 5
    SPROT_PTM = 1 << 6
    SPROT_NUCLEIC_BIND = 1 << 7
    RMSF_VALID = 1 << 8
    BFACTOR_VALID = 1 << 9
    HAS_MSA_COL = 1 << 10


def _build_crc32c_tables() -> tuple[list[int], list[list[int]]]:
    """Builds Castagnoli CRC-32C slicing-by-8 lookup tables (pure Python, zero C deps)."""
    poly = 0x82F63B78
    t0 = [0] * 256
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        t0[i] = c
    tables = [t0]
    for _ in range(7):
        prev = tables[-1]
        tables.append([t0[val & 0xFF] ^ (val >> 8) for val in prev])
    return t0, tables


_CRC32C_T0, _CRC32C_S8 = _build_crc32c_tables()


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    """Computes exact Castagnoli CRC-32C matching Rust `crc32c::crc32c`."""
    try:
        import google_crc32c  # type: ignore[import-not-found]

        if init == 0:
            return int(google_crc32c.value(data))
        return int(google_crc32c.extend(init, data))
    except ImportError:
        pass

    view = memoryview(data)
    n = len(view)
    crc = (~init) & 0xFFFF_FFFF
    t0, t1, t2, t3, t4, t5, t6, t7 = _CRC32C_S8
    rem = n & 7
    n8 = n - rem
    if n8 > 0:
        for lo, hi in struct.iter_unpack("<II", view[:n8]):
            lo ^= crc
            crc = (
                t7[lo & 0xFF]
                ^ t6[(lo >> 8) & 0xFF]
                ^ t5[(lo >> 16) & 0xFF]
                ^ t4[(lo >> 24) & 0xFF]
                ^ t3[hi & 0xFF]
                ^ t2[(hi >> 8) & 0xFF]
                ^ t1[(hi >> 16) & 0xFF]
                ^ t0[(hi >> 24) & 0xFF]
            )
    for b in view[n8:]:
        crc = t0[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFF_FFFF
