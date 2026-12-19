# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed ADTs, biophysical/wire constants, `PVVSHD04` dtypes, and Castagnoli CRC-32C.

Strictly ZERO `torch` imports (`INV-V8-ZERO-TORCH-1`).
"""

from __future__ import annotations

import struct
import sys
from enum import Enum, IntEnum, IntFlag
from typing import Final, NewType

if sys.version_info >= (3, 11):
    from enum import StrEnum as StrEnum
else:
    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)

import numpy as np
import numpy.typing as npt

from .math_utils import (
    compute_cross_shell_jsd_dh_numpy as compute_cross_shell_jsd_dh_numpy,
    compute_yang_gamma4_rates_numpy as compute_yang_gamma4_rates_numpy,
    crc32c as crc32c,
    dequantize_gauss_dca_j_pair as dequantize_gauss_dca_j_pair,
    encode_struct3d_gnm_block_numpy as encode_struct3d_gnm_block_numpy,
)

# ---------------------------------------------------------------------------
# Domain NewTypes & Closed Enums
# ---------------------------------------------------------------------------

FoldId = NewType("FoldId", int)
CellId48 = NewType("CellId48", int)
PottsTemp = NewType("PottsTemp", float)

STRUCT3D_V4_MODEL_ARCH: Final[str] = "pvvep08_struct3d"
EVO_V6_MODEL_ARCH: Final[str] = "pvvep08_evo"


class TowerKind(StrEnum):
    """Closed `PVVEP08` independent tower discriminant."""

    STRUCT3D_V4 = "struct3d_v4"
    EVO_V6 = "evo_v6"


class FusionMode(IntEnum):
    """Closed analytical Convex LoP / v8.1 reliability / v8.2 additive Bayesian PoE fusion mode."""

    EQUAL_CONVEX_LOP = 0  # D3-eq
    SHANNON_DIV_K1_CONVEX_LOP = 1  # D4-div-k1
    FIRST_PRINCIPLES_RELIABILITY_V81 = 2  # v8.1-fp
    ADDITIVE_BAYESIAN_POE_V82 = 3  # v8.2-poe


class EvalRegime(StrEnum):
    """Closed evaluation regime for `PVVEP08` `.pvvep` binaries."""

    STRUCT3D_ONLY = "3d_only"
    MSA_ONLY = "msa_only"
    DUAL = "dual"


class IndelPhysicsMode(StrEnum):
    """Closed pure-3D structural indel physics mode (`C0`/`C1`/`C2`)."""

    C0_NONE = "c0_none"
    C1_V721 = "c1_v721"
    C2_FIX_INS_BBVOL_ANMCLOS = "c2_fix_ins_bbvol_anmclos"


class AmpDtype(StrEnum):
    """Closed mixed-precision mode."""

    NONE = "none"
    BF16 = "bf16"


class OptimizerKind(StrEnum):
    """Closed optimizer selector."""

    MUON = "muon"
    ADAMW = "adamw"


class SchedulerKind(StrEnum):
    """Closed LR schedule selector."""

    WSD = "wsd"
    COSINE = "cosine"


class SelectMetric(StrEnum):
    """Closed validation checkpoint selection metric."""

    STRUCT3D_WT_NLL = "struct3d_wt_nll"
    EVO_MASKED_COMPOSITE = "evo_masked_composite"
    EVO_POTTS_NLL = "evo_potts_nll"
    EVO_HOPOFF_MASKED_COMPOSITE = "evo_hopoff_masked_composite"
    EVO_POTTS_NLL_HOPOFF = "evo_potts_nll_hopoff"


class CalibTargetMode(StrEnum):
    """Closed target-sequence mode for unsupervised Potts temperature calibration."""

    HOMOLOG = "homolog"
    WT = "wt"


class CalibCondContext(StrEnum):
    """Closed conditioning context sequence for unsupervised Potts temperature calibration."""

    WT = "wt"
    HOMOLOG = "homolog"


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
    """10-bit AA-agnostic cofactor pocket bitmask (`bits 0..=9`)."""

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


# ---------------------------------------------------------------------------
# Amino Acid Alphabet, BLOSUM62 & Biophysical Tables
# ---------------------------------------------------------------------------

NUM_AA_CHANNELS: Final[int] = 20
AA_ALPHABET: Final[str] = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX: Final[dict[str, int]] = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
GLY_AA_IDX: Final[int] = 5
PRO_AA_IDX: Final[int] = 12
CHARGED_AA_SET: Final[frozenset[int]] = frozenset((2, 3, 8, 14))  # D, E, K, R
UNKNOWN_OR_GAP_AA_U8: Final[int] = 20

# Hardcoded 20x4 orthonormal BLOSUM62 PCA-4 eigenvector matrix U (bit-identical to Rust)
BLOSUM62_PCA4_U: Final[tuple[tuple[float, float, float, float], ...]] = (
    (0.02066510317217251, -0.21049362040696307, 0.09472328450382528, 0.02471209363620551),
    (-0.19825084221497227, -0.2556172267368534, 0.34356732725705486, 0.2934625854503397),
    (0.307255768042827, 0.0005161333094047294, 0.04015783482690907, 0.15275909425117248),
    (0.29067524040078413, 0.05209863244562516, -0.21343258286624545, -0.10177447173400506),
    (-0.30263895595809737, 0.23028796898984613, -0.13356043167918766, 0.19653985594642495),
    (0.17447657377678, 0.03929593464986259, 0.39421143110475915, 0.05384105132689823),
    (0.14426909021867534, 0.35448080617320277, -0.25407335602369907, 0.4742673524300357),
    (-0.2717916292602634, -0.2588234979303886, -0.2506832176385758, 0.11862443084406178),
    (0.22485097904635878, -0.009501220918238377, -0.2502126103620125, -0.23922480979256336),
    (-0.26153715358696816, -0.19690628172830268, -0.2813677901543758, -0.041234547771469274),
    (-0.1801615484085964, -0.13453216770007467, -0.28968880585147455, -0.15011304932989997),
    (0.29741645767205416, 0.04879230905133506, -0.05736338497259401, 0.3212624023961857),
    (0.1804813212406061, -0.1555028211880356, 0.05814570717465461, -0.2665385889665307),
    (0.21544976019071493, 0.06739845767015792, -0.26457512395919397, -0.20305229132271738),
    (0.2028497512795338, 0.042902295596597646, -0.2725707847474017, -0.1614810696251457),
    (0.16689347474537375, -0.1029937204727498, 0.06999432695178824, 0.11972213494378309),
    (0.04168575690705918, -0.16853288918734946, 0.0027546585320670962, 0.01793114539209823),
    (-0.20891714085848687, -0.2818557173336107, -0.2102666985312037, 0.022924513825566737),
    (-0.29284928171394065, 0.5226512316054392, 0.24830686395257956, -0.4544657046712493),
    (-0.21363980888018283, 0.3986107595130789, -0.19429670480975406, 0.23303780427550214),
)
BLOSUM62_PCA4_U_F64: Final[npt.NDArray[np.float64]] = np.asarray(BLOSUM62_PCA4_U, dtype=np.float64)

# Canonical Pace-Scholtz (1998) helix & Kim-Berg (1993) sheet penalties (kcal/mol)
PACE_SCHOLTZ_HELIX_KCAL: Final[tuple[float, ...]] = (
    0.00, 0.68, 0.69, 0.40, 0.54, 1.00, 0.61, 0.41, 0.26, 0.21,
    0.24, 0.65, 3.16, 0.39, 0.21, 0.50, 0.66, 0.61, 0.49, 0.53,
)
KIM_BERG_SHEET_KCAL: Final[tuple[float, ...]] = (
    0.80, 0.48, 1.38, 0.99, 0.14, 1.80, 0.82, 0.00, 0.73, 0.49,
    0.28, 0.92, 3.00, 0.77, 0.55, 0.30, 0.17, 0.18, 0.46, 0.04,
)
# Zamyatnin (1972) amino-acid partial specific residue volumes (A^3)
ZAMYATNIN_VOL_A3: Final[tuple[float, ...]] = (
    88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7,
    162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6,
)
GLY_ZAMYATNIN_VOL_A3: Final[float] = 60.1

RT_300K_KCAL_PER_MOL: Final[float] = 0.59616
RT_298K_KCAL_PER_MOL: Final[float] = 0.59248
INV_RT_298K_NATS_PER_KCAL: Final[float] = 1.0 / RT_298K_KCAL_PER_MOL
S3D_V4_SIN_15_DEG: Final[float] = float(np.float32(0.25881904))
S3D_V4_POS_PHI_GLY_KCAL: Final[float] = 2.5
S3D_V4_CB_CUTOFF_SQ: Final[float] = 64.0
S3D_V4_INIT_LAMBDA_MJ_H: Final[float] = 0.10
S3D_V4_INIT_LAMBDA_MJ_J: Final[float] = 0.10
S3D_V4_INIT_LAMBDA_BB_INV_RT: Final[float] = float(np.float32(0.7 / RT_300K_KCAL_PER_MOL))
S3D_V4_PHYS_SKIP_L2_ANCHOR: Final[float] = 1.0e-2
S3D_V4_PHYS_SKIP_INIT_TUPLE: Final[tuple[float, float, float, float, float]] = (
    S3D_V4_INIT_LAMBDA_MJ_H,
    S3D_V4_INIT_LAMBDA_MJ_J,
    S3D_V4_INIT_LAMBDA_BB_INV_RT,
    S3D_V4_INIT_LAMBDA_BB_INV_RT,
    S3D_V4_INIT_LAMBDA_BB_INV_RT,
)


def _build_s3d_v4_physics_basis_tables() -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
]:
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
    m_fit = -mj_energy
    row_mean = m_fit.mean(axis=1)
    grand_mean = float(row_mean.mean())
    mj_1body = (row_mean - grand_mean).astype(np.float32)
    mj_2body_dc = (m_fit - row_mean[:, None] - row_mean[None, :] + grand_mean).astype(np.float32)

    helix_pen = np.array(PACE_SCHOLTZ_HELIX_KCAL, dtype=np.float64)
    sheet_pen = np.array(KIM_BERG_SHEET_KCAL, dtype=np.float64)
    helix_basis = (-(helix_pen - helix_pen.mean())).astype(np.float32)
    sheet_basis = (-(sheet_pen - sheet_pen.mean())).astype(np.float32)
    pos_phi_gly = np.full((NUM_AA_CHANNELS,), -S3D_V4_POS_PHI_GLY_KCAL / float(NUM_AA_CHANNELS), dtype=np.float64)
    pos_phi_gly[GLY_AA_IDX] += S3D_V4_POS_PHI_GLY_KCAL
    return mj_1body, mj_2body_dc, helix_basis, sheet_basis, pos_phi_gly.astype(np.float32)


(
    MJ_1BODY_R_MINUS_MU_F32,
    MJ_2BODY_J_DC_F32,
    HELIX_BASIS_KCAL_F32,
    SHEET_BASIS_KCAL_F32,
    POS_PHI_GLY_BASIS_KCAL_F32,
) = _build_s3d_v4_physics_basis_tables()

# ---------------------------------------------------------------------------
# PVVSHD04 Binary Layout & Option-A 48-Cell Constants
# ---------------------------------------------------------------------------

PVVSHD_V4_MAGIC: Final[bytes] = b"PVVSHD04"
PVVSHD_V4_VERSION: Final[int] = 4
PVVSHD_SECTION_ALIGN: Final[int] = 64
PVVSHD_V4_HEADER_BYTES: Final[int] = 2048
PVVSHD_V4_RECORD_BYTES: Final[int] = 320
PVVSHD_V4_NUM_SECTIONS: Final[int] = 44
PVVSHD_V4_RESERVED_TAIL_BYTES: Final[int] = 864
PVVSHD_SECTION_DESC_BYTES: Final[int] = 24

MIN_VEP_SEQ_LEN: Final[int] = 32
MAX_VEP_SEQ_LEN: Final[int] = 2048
MAX_HOMOLOGS_V4: Final[int] = 32
MAX_PARTNER_RESIDUES: Final[int] = 256
NUM_DEPTH_TIERS: Final[int] = 3
NUM_PHYLO_SHELLS: Final[int] = 3
NUM_PHYLO_SHELLS_V4: Final[int] = 5
NUM_AUX_CONT_CHANNELS: Final[int] = 4
NUM_TIER_SCALAR_CHANNELS: Final[int] = 4
NUM_KINGDOM_RATE_CHANNELS: Final[int] = 2
NUM_PVTOPO_STATES: Final[int] = 13
NUM_HSE_CHANNELS: Final[int] = 2
NUM_INDEL_HMM_CHANNELS: Final[int] = 4
NUM_COFACTOR_GEOM_CHANNELS: Final[int] = 2
NUM_CLOSURE_3D_CHANNELS: Final[int] = 5
NUM_TKF91_INDEL_CHANNELS: Final[int] = 4
NUM_GNM_DYNAMICS_CHANNELS: Final[int] = 3
BACKBONE_COORD_FLOATS: Final[int] = 12
GAUSS_DCA_MIN_NEFF: Final[float] = 64.0
GAUSS_DCA_J_PAIR_BYTES: Final[int] = 408
INDEL_HMM_VALID_KNOWN_MASK: Final[int] = 0x0F
INDEL_SS_CLASS_MAX: Final[int] = 6
INDEL_SS_CA_BRIDGE_VALID_BIT: Final[int] = 0x80
STATE3DI_UNMODELED_CODE: Final[int] = 21
NUM_CV_FOLDS: Final[int] = 5
NO_OFFSET: Final[int] = 0xFFFF_FFFF_FFFF_FFFF
NO_TIER_SLOT: Final[int] = 0xFF
OPTION_A_NUM_CELLS: Final[int] = 48

HEADER_PREFIX_STRUCT: Final[struct.Struct] = struct.Struct("<8sIIIIIIQQQQ32s28sI")
SECTION_DESC_STRUCT: Final[struct.Struct] = struct.Struct("<QQII")

GAUSS_DCA_J_PAIR_DTYPE: Final[np.dtype[np.void]] = np.dtype(
    [
        ("src", "<u2"),
        ("dst", "<u2"),
        ("scale_f16", "<f2"),
        ("pad", "<u2"),
        ("j_i8", "i1", (NUM_AA_CHANNELS * NUM_AA_CHANNELS,)),
    ],
    align=False,
)

RAW_VEP_RECORD_V4_DTYPE: Final[np.dtype[np.void]] = np.dtype(
    [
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

# ---------------------------------------------------------------------------
# PVVEP08 Wire Format & Tower Hyperparameter Constants
# ---------------------------------------------------------------------------

PVVEP08_MAGIC: Final[bytes] = b"PVVEP08\x00"
PVVEP08_VERSION: Final[int] = 8
PVVEP08_ALIGN: Final[int] = 64
PVVEP08_HEADER_BYTES: Final[int] = 512
PVVEP08_HEADER_RESERVED_BYTES: Final[int] = 180
PVVEP08_MAX_INFO_GAIN_NATS: Final[float] = float(np.float32(np.log(20.0)))
PVVEP08_V81_NEFF_RAMP_K: Final[float] = 8.0
PVVEP08_MAX_MEMBERS: Final[int] = 5
PVVEP08_MAX_FILE_BYTES: Final[int] = 128 * 1024 * 1024
PVVEP08_ENSEMBLE_MEAN_POTTS: Final[int] = 0
PVVEP08_WEIGHT_DTYPE_FP32_BLIS: Final[int] = 0

PVVEP08_FLAG_HAS_STRUCT3D: Final[int] = 1 << 0
PVVEP08_FLAG_HAS_EVO: Final[int] = 1 << 1
PVVEP08_FLAG_EVO_USE_GAUSS_DCA_SKIP: Final[int] = 1 << 2
PVVEP08_KNOWN_FLAGS_MASK: Final[int] = (
    PVVEP08_FLAG_HAS_STRUCT3D | PVVEP08_FLAG_HAS_EVO | PVVEP08_FLAG_EVO_USE_GAUSS_DCA_SKIP
)

PVVEP08_STRUCT3D_GNM_DIM: Final[int] = 4
PVVEP08_STRUCT3D_BASE_NODE_DIM: Final[int] = 71
PVVEP08_STRUCT3D_NODE_IN_DIM: Final[int] = 80
PVVEP08_STRUCT3D_EDGE_SCALAR_DIM: Final[int] = 3
PVVEP08_NUM_S3D_INDEL_HB_WEIGHTS: Final[int] = 2
PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS: Final[int] = 16
PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN: Final[int] = 5
S3D_OFF_GEOM: Final[int] = 0
S3D_OFF_COORD_MASK: Final[int] = 34
S3D_OFF_POS: Final[int] = 35
S3D_OFF_COFACTOR: Final[int] = 41
S3D_OFF_CLOSURE_SS: Final[int] = 53
S3D_OFF_IS_PARTNER: Final[int] = 66
S3D_OFF_GNM: Final[int] = 67
FRAME_EPS: Final[float] = 1.0e-6
PAIR_25_SRC_ATOM: Final[tuple[int, ...]] = (
    1, 0, 2, 3, 4,
    1, 1, 1, 1,
    0, 0, 0,
    4, 4, 3,
    0, 2, 3, 4,
    2, 3, 4,
    2, 3, 2,
)
PAIR_25_DST_ATOM: Final[tuple[int, ...]] = (
    1, 0, 2, 3, 4,
    0, 2, 3, 4,
    2, 3, 4,
    2, 3, 2,
    1, 1, 1, 1,
    0, 0, 0,
    4, 4, 3,
)
PAIR_25_SRC_NP: Final[npt.NDArray[np.int64]] = np.asarray(PAIR_25_SRC_ATOM, dtype=np.int64)
PAIR_25_DST_NP: Final[npt.NDArray[np.int64]] = np.asarray(PAIR_25_DST_ATOM, dtype=np.int64)

PVVEP08_EVO_NODE_IN_DIM: Final[int] = 238
PVVEP08_EVO_EDGE_SCALAR_DIM: Final[int] = 10
PVVEP08_EVO_BLOSUM_PCA4_RANK: Final[int] = 4
PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM: Final[int] = 16
PVVEP08_EVO_BOLTZ_GATE_OUT_DIM: Final[int] = 3
PVVEP08_EVO_SKIP_GATE_IN_DIM: Final[int] = 10
PVVEP08_EVO_CTMC_NUM_GAMMA_RATES: Final[int] = 4
PVVEP08_EVO_DEFAULT_D_MODEL: Final[int] = 160
PVVEP08_EVO_DEFAULT_NUM_LAYERS: Final[int] = 4
PVVEP08_EVO_DEFAULT_K_NEIGHBORS: Final[int] = 24
PVVEP08_DEFAULT_J_LOW_RANK: Final[int] = 16
PVVEP08_DEFAULT_HOPFIELD_RANK: Final[int] = 0
PVVEP08_MAX_HOPFIELD_RANK: Final[int] = 64
PVVEP08_DEFAULT_PSSM_SKIP_HIDDEN: Final[int] = 16
PVVEP08_DEFAULT_PSSM_SKIP_EPS: Final[float] = 1.0e-3
PVVEP08_DEFAULT_PSSM_SKIP_MAX_SCALE: Final[float] = 2.0
PVVEP08_DEFAULT_CLADE_SKIP_HIDDEN: Final[int] = 16
PVVEP08_DEFAULT_CLADE_SKIP_MAX_SCALE: Final[float] = 2.0
PVVEP08_DEFAULT_BOLTZ_SKIP_HIDDEN: Final[int] = 16
PVVEP08_DEFAULT_BOLTZ_SKIP_MAX_SCALE: Final[float] = 3.0
PVVEP08_DEFAULT_GAUSS_DCA_SKIP_HIDDEN: Final[int] = 16
PVVEP08_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE: Final[float] = 1.0
PVVEP08_DEFAULT_CTMC_K: Final[float] = 16.0
PVVEP08_DEFAULT_JS_SHRINK_K: Final[float] = 64.0
PVVEP08_DEFAULT_LN_EPS: Final[float] = 1.0e-5
PVVEP08_DEFAULT_RMS_EPS: Final[float] = 1.0e-6
PVVEP08_DEFAULT_RMS_MIN_SCALE: Final[float] = 1.0e-3
PVVEP08_DEFAULT_POTTS_TEMP: Final[float] = 1.0
PVVEP08_MAX_POTTS_TEMP: Final[float] = 10.0
PVVEP08_MAX_FUSION_INDEL_PHYS3D_ALPHA: Final[float] = 2.0
PVVEP08_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA: Final[float] = 1.0
PVVEP08_DEFAULT_INDEL_REG_HALF_WIN: Final[int] = 3
PVVEP08_UNIFIED_MDI_PROB_EPS: Final[float] = 1.0e-6
PVVEP08_UNIFIED_MDI_TARGET_HMM_EPS: Final[float] = 1.0e-3
PVVEP08_UNIFIED_MDI_TARGET_DEEP_EPS: Final[float] = 5.0e-3

EVO_V8_OFF_SHELL_PRES: Final[int] = 100
EVO_V8_OFF_SHELL_NEFF: Final[int] = 105
EVO_V8_OFF_TIER_NEFF: Final[int] = 110
EVO_V8_OFF_SCALARS: Final[int] = 111
EVO_V8_OFF_HAS_MSA_COL: Final[int] = 115
EVO_V8_OFF_HAS_MSA: Final[int] = 116
EVO_V8_OFF_JSD: Final[int] = 117
EVO_V8_OFF_DH: Final[int] = 121
EVO_V8_OFF_TKF91: Final[int] = 125
EVO_V8_OFF_CLADE_JUMP: Final[int] = 129
EVO_V8_OFF_CLADE_DEPTH: Final[int] = 149
EVO_V8_OFF_BOLTZ_B4: Final[int] = 169
EVO_V8_OFF_BOLTZ_B16: Final[int] = 189
EVO_V8_OFF_E_IND: Final[int] = 209
EVO_V8_OFF_GAUSS_DCA_SUMMARY: Final[int] = 229
EVO_V8_OFF_POS: Final[int] = 232
EVO_V8_MSA_ALL_DIM: Final[int] = 232
EVO_V8_NODE_IN_DIM: Final[int] = PVVEP08_EVO_NODE_IN_DIM

PVVEP08_DIV_SHELL_WEIGHTS: Final[tuple[float, float, float, float, float]] = (0.05, 0.20, 0.40, 0.60, 0.80)

VEP_DEFAULT_K_NEIGHBORS: Final[int] = 32
VEP_DEFAULT_PARTNER_K_NEIGHBORS: Final[int] = 8
VEP_DEFAULT_PARTNER_CUTOFF_ANGSTROM: Final[float] = 22.0
VEP_DEFAULT_NUM_RBF: Final[int] = 16
VEP_DEFAULT_MAX_REL_POS: Final[int] = 32
VEP_RBF_D_MIN: Final[float] = 2.0
VEP_RBF_D_MAX: Final[float] = 22.0
VEP_NUM_PAIR_ATOMS: Final[int] = 25
VEP_SE3_EDGE_DIM: Final[int] = 15
VEP_TORSION_DIM: Final[int] = 9


def compute_struct3d_edge_in_dim(
    num_rbf: int = VEP_DEFAULT_NUM_RBF,
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
) -> int:
    """Exact `Struct3dTowerV4` edge feature width (`483` at `num_rbf=16, max_rel_pos=32`)."""
    return (
        VEP_NUM_PAIR_ATOMS * int(num_rbf)
        + VEP_SE3_EDGE_DIM
        + (2 * int(max_rel_pos) + 1)
        + PVVEP08_STRUCT3D_EDGE_SCALAR_DIM
    )


def compute_evo_v6_edge_in_dim(
    max_rel_pos: int = VEP_DEFAULT_MAX_REL_POS,
    *,
    use_blosum_pca4: bool = False,
) -> int:
    """Exact `EvoTowerV6` edge feature width (`75` or `91` at `max_rel_pos=32`)."""
    base = (2 * int(max_rel_pos) + 1) + PVVEP08_EVO_EDGE_SCALAR_DIM
    return base + (PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM if use_blosum_pca4 else 0)
