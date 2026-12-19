# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bit-exact PVVSHD01/PVVSHD02/PVVSHD03/PVVSHD04 binary layout constants, numpy dtypes, domain enums, and CRC-32C."""

from __future__ import annotations

from enum import Enum, IntEnum, IntFlag
import math
import struct
from typing import Any
import numpy as np

PVVSHD_MAGIC: bytes = b"PVVSHD01"
PVVSHD_VERSION: int = 1
PVVSHD_V2_MAGIC: bytes = b"PVVSHD02"
PVVSHD_V2_VERSION: int = 2
PVVSHD_V3_MAGIC: bytes = b"PVVSHD03"
PVVSHD_V3_VERSION: int = 3
PVVSHD_V4_MAGIC: bytes = b"PVVSHD04"
PVVSHD_V4_VERSION: int = 4
PVVSHD_SECTION_ALIGN: int = 64
PVVSHD_HEADER_BYTES: int = 1024
PVVSHD_V4_HEADER_BYTES: int = 2048
PVVSHD_RECORD_BYTES: int = 192
PVVSHD_V2_RECORD_BYTES: int = 256
PVVSHD_V3_RECORD_BYTES: int = PVVSHD_V2_RECORD_BYTES
PVVSHD_V4_RECORD_BYTES: int = 320
PVVSHD_SECTION_DESC_BYTES: int = 24
PVVSHD_NUM_SECTIONS: int = 22
PVVSHD_V2_NUM_SECTIONS: int = 33
PVVSHD_V2_RESERVED_TAIL_BYTES: int = 104
PVVSHD_V3_NUM_SECTIONS: int = 35
PVVSHD_V3_RESERVED_TAIL_BYTES: int = 56
PVVSHD_V4_NUM_SECTIONS: int = 44
PVVSHD_V4_RESERVED_TAIL_BYTES: int = 864

MIN_VEP_SEQ_LEN: int = 32
MAX_VEP_SEQ_LEN: int = 2048
MAX_CONFORMERS: int = 4
MAX_HOMOLOGS: int = 8
MAX_HOMOLOGS_V4: int = 32
MAX_PARTNER_RESIDUES: int = 256
TOP_K_APCMI: int = 32
NUM_DEPTH_TIERS: int = 3
NUM_PHYLO_SHELLS: int = 3
NUM_PHYLO_SHELLS_V4: int = 5
NUM_TKF91_INDEL_CHANNELS: int = 4
NUM_GNM_DYNAMICS_CHANNELS: int = 3
GAUSS_DCA_MIN_NEFF: float = 64.0
GAUSS_DCA_J_PAIR_BYTES: int = 408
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

# ---------------------------------------------------------------------------
# Stage 7 PVVEP07 Clean-Break Struct3dTowerV3 (80D + RM-184) + EvoTowerV5 (238D/75E) Constants
# ---------------------------------------------------------------------------

PVVEP07_MAGIC: bytes = b"PVVEP07\x00"
PVVEP07_VERSION: int = 7
PVVEP07_ALIGN: int = 64
PVVEP07_HEADER_BYTES: int = 512
PVVEP07_MAX_MEMBERS: int = 5
PVVEP07_HEADER_RESERVED_BYTES: int = 140
PVVEP07_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA: float = 0.0
PVVEP07_DEFAULT_POTTS_TEMP: float = 1.0
PVVEP07_MAX_POTTS_TEMP: float = 10.0
PVVEP07_MAX_FILE_BYTES: int = 128 * 1024 * 1024  # 128.0 MiB multi-member ceiling (1+1 = ~16.81 MiB)

PVVEP07_FLAG_HAS_STRUCT3D: int = 1 << 0
PVVEP07_FLAG_HAS_EVO: int = 1 << 1
PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP: int = 1 << 2
PVVEP07_KNOWN_FLAGS_MASK: int = (
    PVVEP07_FLAG_HAS_STRUCT3D
    | PVVEP07_FLAG_HAS_EVO
    | PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP
)

PVVEP07_ENSEMBLE_MEAN_POTTS: int = 0
PVVEP07_WEIGHT_DTYPE_FP32_BLIS: int = 0
PVVEP07_INDEL_MODE_UNIFIED_MDI: int = 2
PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI: int = PVVEP07_INDEL_MODE_UNIFIED_MDI
PVVEP07_UNIFIED_MDI_PROB_EPS: float = 1.0e-6
PVVEP07_UNIFIED_MDI_TARGET_HMM_EPS: float = 1.0e-3
PVVEP07_UNIFIED_MDI_TARGET_DEEP_EPS: float = 5.0e-3

PVVEP07_STRUCT3D_GNM_DIM: int = 4
PVVEP07_STRUCT3D_BASE_NODE_DIM: int = 71  # 67D Struct3dTowerV2 base + 4D sequence-free GNM [67..71)
PVVEP07_STRUCT3D_NODE_IN_DIM: int = 80  # 71D base + 9D on-device backbone torsions [71..80)
PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS: int = 2
PVVEP07_EVO_NODE_IN_DIM: int = 238
PVVEP07_EVO_V4_EDGE_SCALAR_DIM: int = 6
PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM: int = 4
PVVEP07_EVO_EDGE_SCALAR_DIM: int = PVVEP07_EVO_V4_EDGE_SCALAR_DIM + PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM  # 10
PVVEP07_EVO_DEFAULT_NUM_LAYERS: int = 4
PVVEP07_EVO_DEFAULT_K_NEIGHBORS: int = 24
PVVEP07_EVO_SKIP_GATE_IN_DIM: int = 10
PVVEP07_EVO_CTMC_NUM_GAMMA_RATES: int = 4
PVVEP07_DEFAULT_J_LOW_RANK: int = 16
PVVEP07_EVO_V4_DEFAULT_J_LOW_RANK: int = 8
PVVEP07_DEFAULT_HOPFIELD_RANK: int = 8
PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN: int = 16
PVVEP07_DEFAULT_PSSM_SKIP_EPS: float = 1.0e-3
PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE: float = 2.0
PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN: int = 16
PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE: float = 2.0
PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN: int = 16
PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE: float = 3.0
PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN: int = 16
PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE: float = 1.0
PVVEP07_DEFAULT_CTMC_K: float = 16.0
PVVEP07_DEFAULT_JS_SHRINK_K: float = 64.0
PVVEP07_DEFAULT_FUSION_WEIGHT: float = 2.0
PVVEP07_DEFAULT_NEFF_RAMP_K: float = 8.0
PVVEP07_DEFAULT_RMS_EPS: float = 1.0e-6
PVVEP07_DEFAULT_RMS_MIN_SCALE: float = 1.0e-3
PVVEP07_DEFAULT_FUSION_CONS_LAMBDA: float = 0.5
PVVEP07_DEFAULT_BOLTZ_WT_GAMMA0: float = 0.0
PVVEP07_DEFAULT_INDEL_REG_BETA: float = 0.5
PVVEP07_DEFAULT_INDEL_REG_HALF_WIN: int = 3
# PVVEP07 Hierarchical 3-Pillar Fusion & Gating header defaults [332..360)
PVVEP07_DEFAULT_FUSION_GEMME_ALPHA_MAX: float = 0.0
PVVEP07_DEFAULT_FUSION_GEMME_NEFF_MID: float = 16.0
PVVEP07_DEFAULT_FUSION_GEMME_GAP_POWER: float = 0.0
PVVEP07_DEFAULT_FUSION_PHYS_DDG_ALPHA: float = 0.0
PVVEP07_DEFAULT_FUSION_MSA_IC_FLOOR: float = 1.0
PVVEP07_DEFAULT_FUSION_AFDB_PACK_K: float = 0.0
PVVEP07_DEFAULT_INDEL_MODE: int = PVVEP07_INDEL_MODE_UNIFIED_MDI

# ---------------------------------------------------------------------------
# Stage 8 PVVEP08 Zero-OOF Dual-Tower (`Struct3dTowerV4` + `EvoTowerV6`) Constants
# ---------------------------------------------------------------------------

PVVEP08_MAGIC: bytes = b"PVVEP08\x00"
PVVEP08_VERSION: int = 8
PVVEP08_ALIGN: int = 64
PVVEP08_HEADER_BYTES: int = 512
PVVEP08_HEADER_RESERVED_BYTES: int = 180
PVVEP08_MAX_INFO_GAIN_NATS: float = float(np.float32(np.log(20.0)))
PVVEP08_V81_NEFF_RAMP_K: float = 8.0
PVVEP08_EVO_NODE_IN_DIM: int = 218
PVVEP08_EVO_BOLTZ_GATE_OUT_DIM: int = 2
PVVEP08_EVO_DEFAULT_D_MODEL: int = 160
PVVEP08_EVO_DEFAULT_NUM_LAYERS: int = 4
PVVEP08_EVO_BLOSUM_PCA4_RANK: int = 4
PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM: int = PVVEP08_EVO_BLOSUM_PCA4_RANK * PVVEP08_EVO_BLOSUM_PCA4_RANK  # 16
PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS: int = 16  # 64 B aligned
PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN: int = 5  # [lambda_MJ_h, lambda_MJ_J, lambda_helix, lambda_sheet, lambda_pos_phi]

EVO_V8_OFF_GAUSS_DCA_SUMMARY: int = 209  # [209..212) (dropped #34 e_ind [209..229))
EVO_V8_OFF_POS: int = 212  # [212..218)
EVO_V8_MSA_ALL_DIM: int = 212  # [0..212)
EVO_V8_NODE_IN_DIM: int = PVVEP08_EVO_NODE_IN_DIM  # 218

PVVEP08_DIV_SHELL_WEIGHTS: tuple[float, ...] = (0.05, 0.20, 0.40, 0.60, 0.80)


class Pvvep08FusionMode(IntEnum):
    """Closed analytical Convex LoP / v8.1 reliability / v8.2 additive Bayesian PoE fusion mode."""

    EQUAL_CONVEX_LOP = 0  # D3-eq
    SHANNON_DIV_K1_CONVEX_LOP = 1  # D4-div-k1
    FIRST_PRINCIPLES_RELIABILITY_V81 = 2  # v8.1-fp
    ADDITIVE_BAYESIAN_POE_V82 = 3  # v8.2-poe


# Hardcoded 20 x 4 orthonormal BLOSUM62 PCA-4 eigenvector matrix U (`INV-V80-EVOV6-CLEAN-218D-PCA4-4`).
# Bit-identical literal to Rust `pvault_core::biophysics::pvvep::types::BLOSUM62_PCA4_U`.
BLOSUM62_PCA4_U: tuple[tuple[float, float, float, float], ...] = (
    (0.02066510317217251, -0.21049362040696307, 0.09472328450382528, 0.02471209363620551),  # A
    (-0.19825084221497227, -0.2556172267368534, 0.34356732725705486, 0.2934625854503397),  # C
    (0.307255768042827, 0.0005161333094047294, 0.04015783482690907, 0.15275909425117248),  # D
    (0.29067524040078413, 0.05209863244562516, -0.21343258286624545, -0.10177447173400506),  # E
    (-0.30263895595809737, 0.23028796898984613, -0.13356043167918766, 0.19653985594642495),  # F
    (0.17447657377678, 0.03929593464986259, 0.39421143110475915, 0.05384105132689823),  # G
    (0.14426909021867534, 0.35448080617320277, -0.25407335602369907, 0.4742673524300357),  # H
    (-0.2717916292602634, -0.2588234979303886, -0.2506832176385758, 0.11862443084406178),  # I
    (0.22485097904635878, -0.009501220918238377, -0.2502126103620125, -0.23922480979256336),  # K
    (-0.26153715358696816, -0.19690628172830268, -0.2813677901543758, -0.041234547771469274),  # L
    (-0.1801615484085964, -0.13453216770007467, -0.28968880585147455, -0.15011304932989997),  # M
    (0.29741645767205416, 0.04879230905133506, -0.05736338497259401, 0.3212624023961857),  # N
    (0.1804813212406061, -0.1555028211880356, 0.05814570717465461, -0.2665385889665307),  # P
    (0.21544976019071493, 0.06739845767015792, -0.26457512395919397, -0.20305229132271738),  # Q
    (0.2028497512795338, 0.042902295596597646, -0.2725707847474017, -0.1614810696251457),  # R
    (0.16689347474537375, -0.1029937204727498, 0.06999432695178824, 0.11972213494378309),  # S
    (0.04168575690705918, -0.16853288918734946, 0.0027546585320670962, 0.01793114539209823),  # T
    (-0.20891714085848687, -0.2818557173336107, -0.2102666985312037, 0.022924513825566737),  # V
    (-0.29284928171394065, 0.5226512316054392, 0.24830686395257956, -0.4544657046712493),  # W
    (-0.21363980888018283, 0.3986107595130789, -0.19429670480975406, 0.23303780427550214),  # Y
)
BLOSUM62_PCA4_U_F64: np.ndarray = np.asarray(BLOSUM62_PCA4_U, dtype=np.float64)
assert BLOSUM62_PCA4_U_F64.shape == (NUM_AA_CHANNELS, PVVEP08_EVO_BLOSUM_PCA4_RANK)

# Struct3dTowerV4 WT-Free Physics Skip Constants (`INV-V80-S3D-WTFREE-PHYS-SKIP-3`)
# Bit-identical to Rust `pvault_core::biophysics::pvvep::struct_physics`.
RT_300K_KCAL_PER_MOL: float = 0.59616
S3D_V4_SIN_15_DEG: float = float(np.float32(0.25881904))
S3D_V4_POS_PHI_GLY_KCAL: float = 2.5
S3D_V4_CB_CUTOFF_SQ: float = 64.0  # 8.0 A squared
S3D_V4_INIT_LAMBDA_MJ_H: float = 0.10
S3D_V4_INIT_LAMBDA_MJ_J: float = 0.10
S3D_V4_INIT_LAMBDA_BB_INV_RT: float = float(np.float32(0.7 / RT_300K_KCAL_PER_MOL))
S3D_V4_PHYS_SKIP_L2_ANCHOR: float = 1.0e-2
S3D_V4_PHYS_SKIP_INIT_TUPLE: tuple[float, float, float, float, float] = (
    S3D_V4_INIT_LAMBDA_MJ_H,
    S3D_V4_INIT_LAMBDA_MJ_J,
    S3D_V4_INIT_LAMBDA_BB_INV_RT,
    S3D_V4_INIT_LAMBDA_BB_INV_RT,
    S3D_V4_INIT_LAMBDA_BB_INV_RT,
)


def _build_s3d_v4_physics_basis_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Constructs exact zero-sum MJ Table 3 + Pace-Scholtz + Kim-Berg + PosPhi-Gly basis tables."""
    order = (1, 10, 4, 7, 9, 17, 18, 19, 0, 5, 16, 15, 11, 13, 2, 3, 6, 14, 8, 12)
    upper = (
        (-5.44, -4.99, -5.80, -5.50, -5.83, -4.96, -4.95, -4.16, -3.57, -3.16, -3.11, -2.86, -2.59, -2.85, -2.41, -2.27, -3.60, -2.57, -1.95, -3.07),
        (-5.46, -6.56, -6.02, -6.41, -5.32, -5.55, -4.91, -3.94, -3.39, -3.51, -3.03, -2.95, -3.30, -2.57, -2.89, -3.98, -3.12, -2.48, -3.45),
        (-7.26, -6.84, -7.28, -6.29, -6.16, -5.66, -4.81, -4.13, -4.28, -4.02, -3.75, -4.10, -3.48, -3.56, -4.77, -3.98, -3.36, -4.25),
        (-6.54, -7.04, -6.05, -5.78, -5.25, -4.58, -3.78, -4.03, -3.52, -3.24, -3.67, -3.17, -3.27, -4.14, -3.63, -3.01, -3.76),
        (-7.37, -6.48, -6.14, -5.67, -4.91, -4.16, -4.34, -3.92, -3.74, -4.04, -3.40, -3.59, -4.54, -4.03, -3.37, -4.20),
        (-5.52, -5.18, -4.62, -4.04, -3.38, -3.46, -3.05, -2.83, -3.07, -2.48, -2.67, -3.58, -3.07, -2.49, -3.32),
        (-5.06, -4.66, -3.82, -3.42, -3.22, -2.99, -3.07, -3.11, -2.84, -2.99, -3.98, -3.41, -2.69, -3.73),
        (-4.17, -3.36, -3.01, -3.01, -2.78, -2.76, -2.97, -2.76, -2.79, -3.52, -3.16, -2.60, -3.19),
        (-2.72, -2.31, -2.32, -2.01, -1.84, -1.89, -1.70, -1.51, -2.41, -1.83, -1.31, -2.03),
        (-2.24, -2.08, -1.82, -1.74, -1.66, -1.59, -1.22, -2.15, -1.72, -1.15, -1.87),
        (-2.12, -1.96, -1.88, -1.90, -1.80, -1.74, -2.42, -1.90, -1.31, -1.90),
        (-1.67, -1.58, -1.49, -1.63, -1.48, -2.11, -1.62, -1.05, -1.57),
        (-1.68, -1.71, -1.68, -1.51, -2.08, -1.64, -1.21, -1.53),
        (-1.54, -1.46, -1.42, -1.98, -1.80, -1.29, -1.73),
        (-1.21, -1.02, -2.32, -2.29, -1.68, -1.33),
        (-0.91, -2.15, -2.27, -1.80, -1.26),
        (-3.05, -2.16, -1.35, -2.25),
        (-1.55, -0.59, -1.70),
        (-0.12, -0.97),
        (-1.75,),
    )
    mj_energy = np.zeros((NUM_AA_CHANNELS, NUM_AA_CHANNELS), dtype=np.float64)
    for i, row in enumerate(upper):
        ai = order[i]
        for off, val in enumerate(row):
            aj = order[i + off]
            mj_energy[ai, aj] = val
            mj_energy[aj, ai] = val
    # Fitness orientation (higher = fitter): M_fit = -MJ_MAT
    m_fit = -mj_energy
    row_mean = m_fit.mean(axis=1)  # [20]
    grand_mean = float(row_mean.mean())
    mj_1body = (row_mean - grand_mean).astype(np.float32)
    mj_2body_dc = (m_fit - row_mean[:, None] - row_mean[None, :] + grand_mean).astype(np.float32)

    helix_pen = np.array(
        [0.00, 0.68, 0.69, 0.40, 0.54, 1.00, 0.61, 0.41, 0.26, 0.21, 0.24, 0.65, 3.16, 0.39, 0.21, 0.50, 0.66, 0.61, 0.49, 0.53],
        dtype=np.float64,
    )
    sheet_pen = np.array(
        [0.80, 0.48, 1.38, 0.99, 0.14, 1.80, 0.82, 0.00, 0.73, 0.49, 0.28, 0.92, 3.00, 0.77, 0.55, 0.30, 0.17, 0.18, 0.46, 0.04],
        dtype=np.float64,
    )
    helix_basis = (-(helix_pen - helix_pen.mean())).astype(np.float32)
    sheet_basis = (-(sheet_pen - sheet_pen.mean())).astype(np.float32)
    pos_phi_gly = np.full((NUM_AA_CHANNELS,), -S3D_V4_POS_PHI_GLY_KCAL / float(NUM_AA_CHANNELS), dtype=np.float64)
    pos_phi_gly[5] += S3D_V4_POS_PHI_GLY_KCAL  # Glycine index = 5
    return mj_1body, mj_2body_dc, helix_basis, sheet_basis, pos_phi_gly.astype(np.float32)


(
    MJ_1BODY_R_MINUS_MU_F32,
    MJ_2BODY_J_DC_F32,
    HELIX_BASIS_KCAL_F32,
    SHEET_BASIS_KCAL_F32,
    POS_PHI_GLY_BASIS_KCAL_F32,
) = _build_s3d_v4_physics_basis_tables()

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


def compute_pvvep07_struct3d_edge_in_dim(
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> int:
    """Computes exact `Struct3dTowerV3` edge feature width (`483` at `num_rbf=16, max_rel_pos=32`)."""
    return compute_pvvep02_struct3d_edge_in_dim(num_rbf=num_rbf, max_rel_pos=max_rel_pos)


def compute_pvvep07_evo_v4_edge_in_dim(
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> int:
    """Computes legacy `EvoTowerV4` edge feature width (`71` at `max_rel_pos=32`)."""
    return (2 * int(max_rel_pos) + 1) + PVVEP07_EVO_V4_EDGE_SCALAR_DIM


def compute_pvvep07_evo_edge_in_dim(
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> int:
    """Computes exact `PVVEP07` `EvoTowerV5` edge feature width (`75` at `max_rel_pos=32`)."""
    return (2 * int(max_rel_pos) + 1) + PVVEP07_EVO_EDGE_SCALAR_DIM


def compute_pvvep08_evo_edge_in_dim(
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    *,
    use_blosum_pca4: bool = False,
) -> int:
    """Computes exact `PVVEP08` `EvoTowerV6` edge feature width (`75` or `91` at `max_rel_pos=32`)."""
    return compute_pvvep07_evo_edge_in_dim(max_rel_pos) + (
        PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM if use_blosum_pca4 else 0
    )


def encode_struct3d_v3_gnm_block_numpy(
    gnm_dynamics: np.ndarray | None,  # [L_q, 3] float16/float32 or None
    coord_mask: np.ndarray,  # [L_q] bool
    *,
    has_gnm_flag: bool = True,
) -> np.ndarray:
    """Exact pinned `[67..71)` sequence-free GNM 4D feature block (`INV-V50-FORMAT-1`).

    Per-residue validity:
        `site_has_gnm[i] = has_gnm_flag & coord_mask[i] & all_finite(gnm[i, 0..3]) & (gnm[i, 1] > 0.0)`
    If `site_has_gnm[i]`:
        `[clip(gnm[i, 0], 0, 10), clip(log1p(max(gnm[i, 1], 0)), 0, 10), clip(gnm[i, 2], 0, 10), 1.0]`
    Else:
        `[0.0, 0.0, 0.0, 0.0]`.
    """
    cm = np.asarray(coord_mask, dtype=np.bool_)
    seq_len = int(cm.shape[0])
    out = np.zeros((seq_len, PVVEP07_STRUCT3D_GNM_DIM), dtype=np.float32)
    if (not has_gnm_flag) or gnm_dynamics is None or seq_len == 0 or (not np.any(cm)):
        return out
    g = np.asarray(gnm_dynamics, dtype=np.float32)
    if g.shape != (seq_len, NUM_GNM_DYNAMICS_CHANNELS):
        raise ValueError(
            f"gnm_dynamics shape mismatch: expected ({seq_len}, {NUM_GNM_DYNAMICS_CHANNELS}), got {g.shape}"
        )
    site_has_gnm = cm & np.all(np.isfinite(g), axis=-1) & (g[:, 1] > np.float32(0.0))
    if not np.any(site_has_gnm):
        return out
    g_safe = np.where(site_has_gnm[:, None], g, np.float32(0.0))
    zero_f32 = np.float32(0.0)
    ten_f32 = np.float32(10.0)
    out[:, 0] = np.where(site_has_gnm, np.clip(g_safe[:, 0], zero_f32, ten_f32), zero_f32)
    out[:, 1] = np.where(
        site_has_gnm,
        np.clip(np.log1p(np.maximum(g_safe[:, 1], zero_f32)), zero_f32, ten_f32),
        zero_f32,
    )
    out[:, 2] = np.where(site_has_gnm, np.clip(g_safe[:, 2], zero_f32, ten_f32), zero_f32)
    out[:, 3] = site_has_gnm.astype(np.float32)
    return out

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
assert (
    128 + PVVSHD_V4_NUM_SECTIONS * PVVSHD_SECTION_DESC_BYTES + PVVSHD_V4_RESERVED_TAIL_BYTES
    == PVVSHD_V4_HEADER_BYTES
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

SECTION_NAMES_V4: tuple[str, ...] = SECTION_NAMES_V3 + (
    "evo_boltz_loo_b4_f16",
    "evo_boltz_loo_b16_f16",
    "evo_tkf91_indel_f16",
    "gauss_dca_row_offsets_u32",
    "gauss_dca_edge_dst_u16",
    "gauss_dca_edge_frob_f16",
    "gauss_dca_j_pairs",
    "gnm_dynamics_f16",
    "phys_ddg_f16",
)
assert len(SECTION_NAMES_V4) == PVVSHD_V4_NUM_SECTIONS

GAUSS_DCA_J_PAIR_DTYPE = np.dtype(
    [
        ("src", "<u2"),
        ("dst", "<u2"),
        ("scale_f16", "<f2"),
        ("pad", "<u2"),
        ("j_i8", "i1", (NUM_AA_CHANNELS * NUM_AA_CHANNELS,)),
    ],
    align=False,
)
assert GAUSS_DCA_J_PAIR_DTYPE.itemsize == GAUSS_DCA_J_PAIR_BYTES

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

RAW_VEP_RECORD_V4_DTYPE = np.dtype(
    _RAW_VEP_RECORD_V1_FIELDS
    + [
        ("partner_offset", "<u8"),
        ("evo_tier_res_offset", "<u8"),
        ("partner_count", "<u2"),
        ("shell_log1p_neff_v4_f16", "<f2", (NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS_V4,)),
        ("gauss_dca_row_offset", "<u8"),
        ("gauss_dca_j_offset", "<u8"),
        ("gauss_dca_j_count", "<u4"),
        ("reserved_v4", "u1", (60,)),
    ],
    align=False,
)
assert RAW_VEP_RECORD_V4_DTYPE.itemsize == PVVSHD_V4_RECORD_BYTES
assert RAW_VEP_RECORD_V4_DTYPE.fields is not None
assert RAW_VEP_RECORD_V4_DTYPE.fields["partner_offset"][1] == 192
assert RAW_VEP_RECORD_V4_DTYPE.fields["evo_tier_res_offset"][1] == 200
assert RAW_VEP_RECORD_V4_DTYPE.fields["partner_count"][1] == 208
assert RAW_VEP_RECORD_V4_DTYPE.fields["shell_log1p_neff_v4_f16"][1] == 210
assert RAW_VEP_RECORD_V4_DTYPE.fields["gauss_dca_row_offset"][1] == 240
assert RAW_VEP_RECORD_V4_DTYPE.fields["gauss_dca_j_offset"][1] == 248
assert RAW_VEP_RECORD_V4_DTYPE.fields["gauss_dca_j_count"][1] == 256
assert RAW_VEP_RECORD_V4_DTYPE.fields["reserved_v4"][1] == 260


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
    HAS_BOLTZ_LOO = 1 << 22
    HAS_TKF91_INDEL = 1 << 23
    HAS_GAUSS_DCA = 1 << 24
    HAS_GNM_DYNAMICS = 1 << 25
    HAS_PHYS_DDG = 1 << 26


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


# ---------------------------------------------------------------------------
# PVVEP04 Pure-NumPy Mathematical Primitives (Zero Torch Dependency)
# ---------------------------------------------------------------------------


def _reg_lower_gamma_f64(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) in fp64 (exact to < 1e-14, zero scipy dep)."""
    if x <= 0.0:
        return 0.0
    if a <= 0.0:
        raise ValueError(f"Gamma shape a must be > 0, got {a}")
    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1.0e-15:
                break
        val = total * math.exp(log_pref)
        return min(max(val, 0.0), 1.0)
    fpmin = 1.0e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) >= fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 301):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1.0e-15:
            break
    q = math.exp(log_pref) * h
    return min(max(1.0 - q, 0.0), 1.0)


def _reg_lower_gamma_inv_f64(a: float, p: float) -> float:
    """Inverse regularized lower incomplete gamma P^{-1}(a, p) in fp64 via safeguarded Newton."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Quantile p must be in (0, 1), got {p}")
    lo = 0.0
    hi = max(a, 1.0)
    for _ in range(120):
        if _reg_lower_gamma_f64(a, hi) >= p:
            break
        lo = hi
        hi *= 2.0
    x = 0.5 * (lo + hi)
    if x <= 0.0:
        x = 0.5 * hi
    lgamma_a = math.lgamma(a)
    for _ in range(80):
        f = _reg_lower_gamma_f64(a, x) - p
        if abs(f) <= 1.0e-14:
            break
        if f < 0.0:
            lo = x
        else:
            hi = x
        log_df = (a - 1.0) * math.log(max(x, 1.0e-300)) - x - lgamma_a
        if log_df > -690.0:
            df = math.exp(log_df)
            x_new = x - f / df if df > 1.0e-300 else 0.5 * (lo + hi)
        else:
            x_new = 0.5 * (lo + hi)
        if not (lo < x_new < hi):
            x_new = 0.5 * (lo + hi)
        if abs(x_new - x) <= 1.0e-14 * max(1.0, x):
            x = x_new
            break
        x = x_new
    return float(x)


def compute_yang_gamma4_rates_numpy(alpha: float) -> np.ndarray:
    """Yang (1994) exact unit-mean 4-category discrete Gamma rates in fp64 (`INV-V40-HETERO-CTMC-4`)."""
    a = float(alpha)
    if (not math.isfinite(a)) or a <= 0.0:
        raise ValueError(f"Discrete-Gamma alpha must be finite > 0, got {alpha!r}")
    b1 = _reg_lower_gamma_inv_f64(a, 0.25)
    b2 = _reg_lower_gamma_inv_f64(a, 0.50)
    b3 = _reg_lower_gamma_inv_f64(a, 0.75)
    c1 = _reg_lower_gamma_f64(a + 1.0, b1)
    c2 = _reg_lower_gamma_f64(a + 1.0, b2)
    c3 = _reg_lower_gamma_f64(a + 1.0, b3)
    rates = np.array([4.0 * c1, 4.0 * (c2 - c1), 4.0 * (c3 - c2), 4.0 * (1.0 - c3)], dtype=np.float64)
    rates = np.maximum(rates, 1.0e-12)
    rates *= 4.0 / float(rates.sum())
    return rates


def dequantize_gauss_dca_j_pair(j_i8: np.ndarray, scale_f16: np.ndarray | float) -> np.ndarray:
    """Dequantizes `#41 gauss_dca_j_pairs` int8 coupling block(s) to double-centered fp32 `[..., 20, 20]`."""
    arr = np.asarray(j_i8, dtype=np.float32)
    if arr.shape[-1] == NUM_AA_CHANNELS * NUM_AA_CHANNELS:
        arr = arr.reshape(*arr.shape[:-1], NUM_AA_CHANNELS, NUM_AA_CHANNELS)
    sc = np.nan_to_num(np.asarray(scale_f16, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc = sc * np.float32(1.0 / 127.0)
    while sc.ndim < arr.ndim:
        sc = sc[..., None]
    j = arr * sc
    j = j - j.mean(axis=-1, keepdims=True)
    j = j - j.mean(axis=-2, keepdims=True)
    return j.astype(np.float32)


def apply_boltz_wt_gamma0_numpy(
    phi0: np.ndarray,  # [L, 20] float32 WT-free Boltzmann-LOO potential
    wt_aa_u8: np.ndarray,  # [L] uint8
    t_jet: np.ndarray,  # [L] float32 in [0, 1]
    *,
    beta: float,
    gamma0: float = 0.0,
) -> np.ndarray:
    """Applies optional inference-time Bayesian WT prior `gamma0` to WT-free Boltzmann-LOO `phi0`.

    Exact no-op when `gamma0 <= 0.0` (`PVVEP04` default). When `gamma0 > 0.0`, updates only the
    WT entry at each valid AA site via `logaddexp(s * phi0[i, wt_i], log(gamma0)) / s` with
    `s = beta / max(t_jet[i], 1/33)` (`INV-V40-BOLTZ-WT-PRIOR`).
    """
    out = np.array(phi0, dtype=np.float32, copy=True)
    g0 = float(gamma0)
    if g0 <= 0.0 or out.shape[0] == 0:
        return out
    log_g0 = math.log(g0)
    t_eff = np.maximum(
        np.clip(np.nan_to_num(np.asarray(t_jet, dtype=np.float64), nan=0.0), 0.0, 1.0),
        1.0 / 33.0,
    )
    scale = float(beta) / t_eff
    wt = np.asarray(wt_aa_u8, dtype=np.int64)
    valid = (wt >= 0) & (wt < NUM_AA_CHANNELS)
    if np.any(valid):
        idx = np.nonzero(valid)[0]
        w_aa = wt[idx]
        s_val = scale[idx]
        z_wt = s_val * out[idx, w_aa].astype(np.float64)
        out[idx, w_aa] = (np.logaddexp(z_wt, log_g0) / s_val).astype(np.float32)
    return out


def compute_evo_v4_cross_shell_jsd_dh_numpy(
    shell_probs: np.ndarray,  # [L, 5, 20] float32 simplex probabilities (NOT sqrt!)
    shell_present: np.ndarray,  # [L, 5] bool
) -> tuple[np.ndarray, np.ndarray]:
    """Computes adjacent 5-shell base-2 JSD `[L, 4]` in `[0, 1]` and ΔH `[L, 4]` in `[-1, 1]`."""
    seq_len = int(shell_probs.shape[0])
    jsd_out = np.zeros((seq_len, NUM_PHYLO_SHELLS_V4 - 1), dtype=np.float32)
    dh_out = np.zeros((seq_len, NUM_PHYLO_SHELLS_V4 - 1), dtype=np.float32)
    if seq_len == 0:
        return jsd_out, dh_out

    p = np.maximum(np.asarray(shell_probs, dtype=np.float32), np.float32(0.0))
    pres = np.asarray(shell_present, dtype=np.bool_)
    p_sum = p.sum(axis=-1, keepdims=True)
    p_valid = pres & (p_sum[..., 0] > np.float32(1.0e-6))
    p_norm = np.where(p_valid[..., None], p / np.maximum(p_sum, np.float32(1.0e-6)), np.float32(0.0))

    inv_log2_20 = np.float32(1.0 / math.log2(float(NUM_AA_CHANNELS)))
    h_bits = -np.where(
        p_norm > np.float32(0.0),
        p_norm * np.log2(np.maximum(p_norm, np.float32(1.0e-30))),
        np.float32(0.0),
    ).sum(axis=-1)
    h_norm = np.clip(h_bits * inv_log2_20, np.float32(0.0), np.float32(1.0))

    for s in range(NUM_PHYLO_SHELLS_V4 - 1):
        both = p_valid[:, s] & p_valid[:, s + 1]
        if not np.any(both):
            continue
        p0 = p_norm[:, s, :]
        p1 = p_norm[:, s + 1, :]
        m = np.float32(0.5) * (p0 + p1)
        m_safe = np.maximum(m, np.float32(1.0e-30))
        kl0 = np.where(
            p0 > np.float32(0.0),
            p0 * np.log2(np.maximum(p0, np.float32(1.0e-30)) / m_safe),
            np.float32(0.0),
        ).sum(axis=-1)
        kl1 = np.where(
            p1 > np.float32(0.0),
            p1 * np.log2(np.maximum(p1, np.float32(1.0e-30)) / m_safe),
            np.float32(0.0),
        ).sum(axis=-1)
        jsd = np.clip(np.float32(0.5) * (kl0 + kl1), np.float32(0.0), np.float32(1.0))
        dh = np.clip(h_norm[:, s + 1] - h_norm[:, s], np.float32(-1.0), np.float32(1.0))
        jsd_out[:, s] = np.where(both, jsd, np.float32(0.0))
        dh_out[:, s] = np.where(both, dh, np.float32(0.0))
    return jsd_out, dh_out


def compute_evo_v4_shell_conservation_from_node_feat_numpy(node_feat: np.ndarray) -> np.ndarray:
    """Computes WT-free 5-shell conservation `shell_cons[i] = clamp(1 - H(p_bar_i)/ln(20), 0, 1)` from v4 Hellinger features."""
    nf32 = np.asarray(node_feat, dtype=np.float32)
    seq_len = int(nf32.shape[0])
    if seq_len == 0:
        return np.zeros((0,), dtype=np.float32)
    shells_sqrt = np.maximum(
        nf32[:, : NUM_PHYLO_SHELLS_V4 * NUM_AA_CHANNELS].reshape(seq_len, NUM_PHYLO_SHELLS_V4, NUM_AA_CHANNELS),
        np.float32(0.0),
    )
    shells = shells_sqrt * shells_sqrt
    has_col = nf32[:, 115] > 0.5
    sh_pres = (nf32[:, 100:105] > 0.5) & has_col[:, None]
    sh_pres_f = sh_pres.astype(np.float32)
    raw_log = np.clip(
        np.nan_to_num(nf32[:, 105:110], nan=0.0, posinf=2.0, neginf=0.0),
        np.float32(0.0),
        np.float32(2.0),
    )
    w_sh = np.expm1(np.float32(6.0) * raw_log).astype(np.float32) * sh_pres_f
    w_sum = w_sh.sum(axis=-1, keepdims=True)
    pres_cnt = sh_pres_f.sum(axis=-1, keepdims=True)
    use_neff = w_sum > np.float32(1.0e-6)
    eff_w = np.where(
        use_neff,
        w_sh / np.maximum(w_sum, np.float32(1.0e-6)),
        np.where(pres_cnt > np.float32(0.0), sh_pres_f / np.maximum(pres_cnt, np.float32(1.0)), np.float32(0.0)),
    )
    p_bar = np.maximum((shells * eff_w[:, :, None]).sum(axis=1), np.float32(0.0))
    p_sum = p_bar.sum(axis=-1)
    valid = has_col & (p_sum > np.float32(1.0e-6))
    p_norm = np.where(valid[:, None], p_bar / np.maximum(p_sum[:, None], np.float32(1.0e-6)), np.float32(0.0))
    ent = -np.where(
        p_norm > np.float32(0.0),
        p_norm * np.log(np.maximum(p_norm, np.float32(1.0e-30))),
        np.float32(0.0),
    ).sum(axis=-1)
    inv_ln20 = np.float32(1.0 / math.log(float(NUM_AA_CHANNELS)))
    cons = np.clip(np.float32(1.0) - ent * inv_ln20, np.float32(0.0), np.float32(1.0))
    return np.where(valid, cons, np.float32(0.0)).astype(np.float32)
