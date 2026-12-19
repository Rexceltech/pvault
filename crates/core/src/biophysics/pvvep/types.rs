//! Domain ADTs, Wire Constants, Error Taxonomy, and Canonical IEEE-754 `f16` / Simplex Helpers
//! (`pvault_core::biophysics::pvvep::types`, `INV-VEP-RUST-WIRE-1`).

use crate::epistasis::GaussDcaPairRecord;
use crate::types::{CofactorClass, CofactorCode, RawLigandChemistryDesc};
use core::fmt;
use serde::{Deserialize, Serialize};

/// 8-byte `PVVEP01` magic header (`b"PVVEP01\x00"`).
pub const PVVEP_MAGIC: [u8; 8] = *b"PVVEP01\0";
/// Supported `PVVEP01` wire format version (`1`).
pub const PVVEP_VERSION: u32 = 1;
/// Mandatory cache-line alignment in bytes for header, members, and every tensor slab (`64 B`).
pub const PVVEP_ALIGN: usize = 64;
/// Exact fixed wire header size in bytes (`256 B`).
pub const PVVEP_HEADER_BYTES: usize = 256;
/// Maximum supported ensemble members (`5` folds).
pub const PVVEP_MAX_MEMBERS: usize = 5;
/// Default `LayerNorm` epsilon (`1e-5`).
pub const PVVEP_DEFAULT_LN_EPS: f32 = 1.0e-5;
/// Canonical ensemble combination mode tag (`0` = `MEAN_POTTS_PARAMETERS`).
pub const PVVEP_ENSEMBLE_MEAN_POTTS: u32 = 0;

/// Strict upper bounds guarding against malformed header memory-amplification bombs.
pub const PVVEP_MAX_DIM: usize = 4_096;
pub const PVVEP_MAX_LAYERS: usize = 64;
pub const PVVEP_MAX_K_NEIGHBORS: usize = 128;
pub const PVVEP_MAX_NUM_RBF: usize = 128;
pub const PVVEP_MAX_MAX_REL_POS: usize = 256;

/// Fail-closed maximum single-pass sequence length (`INV-VEP-RUST-SEQ-BOUNDS-1`).
pub const MAX_VEP_SEQ_LEN: usize = 2_048;

/// Canonical amino-acid channel count (`A..=Y`).
pub const NUM_AA_CHANNELS: usize = 20;
/// Number of phylogenetic sequence-identity shells (`Close > 70%`, `Mid 40-70%`, `Deep < 40%`).
pub const NUM_PHYLO_SHELLS: usize = 3;
/// Number of per-tier MSA scalar channels (`t_jet`, `branch_rate`, `gap_frac`, `ins_rate`).
pub const NUM_TIER_SCALAR_CHANNELS: usize = 4;
/// Canonical unknown / gap amino-acid token (`20`).
pub const UNKNOWN_OR_GAP_AA_U8: u8 = 20;
/// Unmodeled / invalid 5-bit `State3Di-v2` sentinel code packed into `dssp_3di_u8`.
pub const STATE3DI_UNMODELED_CODE: u8 = 21;

/// Default graph and geometry constants matching `pvault/scripts/vep_train/constants.py`.
pub const VEP_DEFAULT_K_NEIGHBORS: usize = 32;
pub const VEP_DUAL_3D_NEIGHBORS: usize = 24;
pub const VEP_DUAL_APCMI_NEIGHBORS: usize = 8;
pub const VEP_MSA_LOCAL_NEIGHBORS: usize = 12;
pub const VEP_MSA_APCMI_NEIGHBORS: usize = 20;
pub const VEP_DEFAULT_NUM_RBF: usize = 16;
pub const VEP_DEFAULT_MAX_REL_POS: usize = 32;
pub const VEP_RBF_D_MIN: f32 = 2.0;
pub const VEP_RBF_D_MAX: f32 = 22.0;
pub const VEP_NUM_PAIR_ATOMS: usize = 25;
pub const VEP_SE3_EDGE_DIM: usize = 15;
pub const VEP_EDGE_SCALAR_DIM: usize = 4;

/// Strict zero-WT-leakage encoder channel layout: `117` base + `9` backbone torsions = `126`.
pub const VEP_BASE_NODE_DIM: usize = 117;
pub const VEP_TORSION_DIM: usize = 9;
pub const VEP_NODE_IN_DIM: usize = VEP_BASE_NODE_DIM + VEP_TORSION_DIM;
pub const VEP_NUM_INDEL_CHANNELS: usize = 2;

/// Exact edge input width for `(num_rbf, max_rel_pos)` matching `constants.py::compute_vep_edge_in_dim`.
#[inline]
#[must_use]
pub const fn compute_vep_edge_in_dim(num_rbf: usize, max_rel_pos: usize) -> usize {
    VEP_NUM_PAIR_ATOMS * num_rbf + VEP_SE3_EDGE_DIM + (2 * max_rel_pos + 1) + VEP_EDGE_SCALAR_DIM
}

// ---------------------------------------------------------------------------
// Stage 5 `PVVEP07` Clean-Break Dual-Tower Wire & Architecture Constants
// ---------------------------------------------------------------------------

/// Number of phylogenetic sequence-identity shells in `PVVEP07` / `EvoTowerV4`:
/// `0 (>90%)`, `1 (70-90%)`, `2 (50-70%)`, `3 (30-50%)`, `4 (<30%)`.
pub const NUM_PHYLO_SHELLS_V4: usize = 5;
/// Number of per-residue Boltzmann-weighted MSA flank indel persistence channels
/// (`PVVSHD04` section `#37`: `[del_persist, ins_persist, span_gap_open, span_ins_open]`).
pub const NUM_TKF91_INDEL_CHANNELS: usize = 4;

/// 8-byte `PVVEP07` magic header (`b"PVVEP07\x00"`).
pub const PVVEP07_MAGIC: [u8; 8] = *b"PVVEP07\0";
/// Supported `PVVEP07` wire format version (`7`).
pub const PVVEP07_VERSION: u32 = 7;
/// Mandatory cache-line alignment in bytes for `PVVEP07` header, members, and tensor slabs (`64 B`).
pub const PVVEP07_ALIGN: usize = 64;
/// Exact fixed `PVVEP07` wire header size in bytes (`512 B`).
pub const PVVEP07_HEADER_BYTES: usize = 512;
/// Exact reserved tail bytes at `[372..512)` in `RawPvvep07Header` (`140 B`).
pub const PVVEP07_HEADER_RESERVED_BYTES: usize = 140;
/// Default `PVVEP07` pure-3D thermodynamic indel prior weight (`0.0` = pure neural `UnifiedMdi`).
pub const PVVEP07_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA: f32 = 0.0;
/// Default unsupervised `val_fold_1` Potts likelihood calibration temperature (`1.0` = unscaled).
pub const PVVEP07_DEFAULT_POTTS_TEMP: f32 = 1.0;
/// Fail-closed upper ceiling for Potts calibration temperature (`(0.0, 10.0]`, `0.0` legacy -> `1.0`).
pub const PVVEP07_MAX_POTTS_TEMP: f32 = 10.0;
/// Maximum supported ensemble members per tower in `PVVEP07` (`5` folds).
pub const PVVEP07_MAX_MEMBERS: usize = 5;
/// Multi-member file footprint ceiling (`128.0 MiB`; single `1+1` Option 1A binary is `~16.81 MiB`).
pub const PVVEP07_MAX_FILE_BYTES: usize = 128 * 1024 * 1024;

/// `PVVEP07` header flag bit 0: file contains `Struct3dTowerV3` members (`num_members_3d > 0`).
pub const PVVEP07_FLAG_HAS_STRUCT3D: u32 = 1 << 0;
/// `PVVEP07` header flag bit 1: file contains `EvoTowerV4` members (`num_members_evo > 0`).
pub const PVVEP07_FLAG_HAS_EVO: u32 = 1 << 1;
/// `PVVEP07` header flag bit 2: `EvoTowerV4` includes Arm B gated `GaussDCA` pairwise skip.
pub const PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP: u32 = 1 << 2;
/// Bitmask of all 3 known `PVVEP07` header flags (`bits 0..=2`, `0x07`; bits `3..=31` must be 0).
pub const PVVEP07_KNOWN_FLAGS_MASK: u32 =
    PVVEP07_FLAG_HAS_STRUCT3D | PVVEP07_FLAG_HAS_EVO | PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP;

/// Typed 3-bit `PVVEP07` header feature flags (`INV-V50-FORMAT-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Pvvep07HeaderFlags(u32);

impl Pvvep07HeaderFlags {
    /// Validates raw `u32` header flags fail-closed against `PVVEP07_KNOWN_FLAGS_MASK`.
    #[inline]
    pub const fn from_raw_checked(raw: u32) -> Result<Self, PvvepError> {
        if (raw & !PVVEP07_KNOWN_FLAGS_MASK) != 0 {
            Err(PvvepError::UnsupportedFlags(raw))
        } else {
            Ok(Self(raw))
        }
    }

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn has_struct3d(self) -> bool {
        (self.0 & PVVEP07_FLAG_HAS_STRUCT3D) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_evo(self) -> bool {
        (self.0 & PVVEP07_FLAG_HAS_EVO) != 0
    }

    #[inline]
    #[must_use]
    pub const fn evo_use_gauss_dca_skip(self) -> bool {
        (self.0 & PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP) != 0
    }
}

/// Canonical `PVVEP07` ensemble combination mode tag (`0` = `MEAN_POTTS_PARAMETERS`).
pub const PVVEP07_ENSEMBLE_MEAN_POTTS: u32 = 0;
/// Canonical `PVVEP07` weight dtype tag (`0` = `FP32_BLIS`).
pub const PVVEP07_WEIGHT_DTYPE_FP32_BLIS: u32 = 0;

/// Wire tag for `default_indel_mode` (`[356..360)`): `UnifiedMdi` (sole `PVVEP07` indel engine;
/// legacy tags `0` = `PurePotts` and `1` = `HybridS2` are retired and rejected fail-closed).
pub const PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI: u32 = 2;

/// Default `PVVEP07` hierarchical 3-pillar fusion, targeted gating, & `UnifiedMdi` indel hyperparameters.
pub const PVVEP07_DEFAULT_FUSION_WEIGHT: f32 = 2.0;
pub const PVVEP07_DEFAULT_NEFF_RAMP_K: f32 = 8.0;
pub const PVVEP07_DEFAULT_RMS_EPS: f32 = 1.0e-6;
pub const PVVEP07_DEFAULT_RMS_MIN_SCALE: f32 = 1.0e-3;
pub const PVVEP07_DEFAULT_FUSION_CONS_LAMBDA: f32 = 0.5;
pub const PVVEP07_DEFAULT_BOLTZ_WT_GAMMA0: f32 = 0.0;
pub const PVVEP07_DEFAULT_INDEL_REG_BETA: f32 = 0.5;
/// Exact thermodynamic inverse temperature (`beta = 1.0 nat^-1`) enforced by `UnifiedMdi`
/// Durbin (1998) Forward `log_sum_exp` register-shift marginalization over calibrated physical-nat
/// candidate free energies (`INV-W25-UMDI-BOLTZMANN-BETA1-3`, `INV-W26-DURBIN-FORWARD-LSE-1`).
pub const PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS: f64 = 1.0;
pub const PVVEP07_DEFAULT_INDEL_REG_HALF_WIN: u8 = 3;
/// Maximum allowed `UnifiedMdi` register shift half-window (`<= 16`).
pub const PVVEP07_MAX_INDEL_REG_HALF_WIN: usize = 16;

/// Default `PVVEP07` `[332..360)` 3-pillar fusion & targeted gating hyperparameters.
pub const PVVEP07_DEFAULT_FUSION_GEMME_ALPHA_MAX: f32 = 0.0;
pub const PVVEP07_DEFAULT_FUSION_GEMME_NEFF_MID: f32 = 16.0;
pub const PVVEP07_DEFAULT_FUSION_GEMME_GAP_POWER: f32 = 0.0;
pub const PVVEP07_DEFAULT_FUSION_PHYS_DDG_ALPHA: f32 = 0.0;
pub const PVVEP07_DEFAULT_FUSION_MSA_IC_FLOOR: f32 = 1.0;
pub const PVVEP07_DEFAULT_FUSION_AFDB_PACK_K: f32 = 0.0;

/// `Struct3dTowerV3` exact node & edge channel widths (`67` base + `4` GNM at `[67..71)` + `9` torsions = `80`).
pub const PVVEP07_STRUCT3D_GNM_DIM: usize = 4;
pub const PVVEP07_STRUCT3D_BASE_NODE_DIM: usize = 71;
pub const PVVEP07_STRUCT3D_NODE_IN_DIM: usize = PVVEP07_STRUCT3D_BASE_NODE_DIM + VEP_TORSION_DIM;
pub const PVVEP07_STRUCT3D_EDGE_SCALAR_DIM: usize = 3;

/// `EvoTowerV5` exact node & edge channel widths (`238` node / `75` edge / `10` skip-gate).
pub const PVVEP07_EVO_NODE_IN_DIM: usize = 238;
/// Number of strictly WT-free 4D `GaussDCA` coupling edge scalar statistics appended to `EvoTowerV5` edges (`INV-V70-EVOV5-GDCA-EDGE-1`).
pub const PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM: usize = 4;
/// Total `EvoTowerV5` edge scalar channels (`6` base + `4` WT-free `GaussDCA` J statistics = `10`).
pub const PVVEP07_EVO_EDGE_SCALAR_DIM: usize = 6 + PVVEP07_EVO_GAUSS_DCA_EDGE_STATS_DIM;
/// Option 1A default `EvoTowerV5` MPNN layer count (`4`).
pub const PVVEP07_EVO_DEFAULT_NUM_LAYERS: usize = 4;
/// Option 1A default `EvoTowerV5` kNN degree (`24` = `12` local + `12` coev).
pub const PVVEP07_EVO_DEFAULT_K_NEIGHBORS: usize = 24;
pub const PVVEP07_EVO_SKIP_GATE_IN_DIM: usize = 10;
pub const PVVEP07_EVO_CTMC_NUM_GAMMA_RATES: usize = 4;
pub const PVVEP07_EVO_BOLTZ_CLAMP_ABS: f32 = 20.0;
pub const PVVEP07_EVO_TKF91_CLAMP_ABS: f32 = 10.0;

/// `PVVEP07` affine Durbin Profile-HMM, pocket, closure, skip-gate, rank, and partner limits.
pub const PVVEP07_NUM_INDEL_HMM_CHANNELS: usize = 4;
/// Number of frozen non-negative 3D buried backbone H-bond residual weights (`[w_hb_del, w_hb_ins]`)
/// inside `Struct3dTowerV3`'s `indel_hmm` head (`RM-184`, `INV-V70-3D-HBOND-INDEL-1`).
pub const PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS: usize = 2;
pub const PVVEP07_NUM_COFACTOR_GEOM_CHANNELS: usize = 2;
pub const PVVEP07_NUM_CLOSURE_3D_CHANNELS: usize = 5;
pub const PVVEP07_INDEL_SS_CLASS_MAX: u8 = 6;
pub const PVVEP07_INDEL_SS_CA_BRIDGE_VALID_BIT: u8 = 0x80;
pub const PVVEP07_MAX_PARTNER_RESIDUES: usize = 256;
pub const PVVEP07_DEFAULT_PARTNER_K_NEIGHBORS: usize = 8;
pub const PVVEP07_DEFAULT_PARTNER_CUTOFF_ANGSTROM: f32 = 22.0;
pub const PVVEP07_MAX_PARTNER_K_NEIGHBORS: usize = 64;
pub const PVVEP07_MAX_SKIP_HIDDEN: usize = 256;
pub const PVVEP07_DEFAULT_J_LOW_RANK: usize = 16;
pub const PVVEP07_DEFAULT_HOPFIELD_RANK: usize = 8;
pub const PVVEP07_MAX_HOPFIELD_RANK: usize = 64;
pub const PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN: usize = 16;
pub const PVVEP07_DEFAULT_PSSM_SKIP_EPS: f32 = 1.0e-3;
pub const PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE: f32 = 2.0;
pub const PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN: usize = 16;
pub const PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE: f32 = 2.0;
pub const PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN: usize = 16;
pub const PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE: f32 = 3.0;
pub const PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN: usize = 16;
pub const PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE: f32 = 1.0;
pub const PVVEP07_DEFAULT_CTMC_K: f32 = 16.0;
pub const PVVEP07_DEFAULT_JS_SHRINK_K: f32 = 64.0;

/// Computes exact `Struct3dTowerV3` edge input width (`483` at `num_rbf=16, max_rel_pos=32`).
#[inline]
#[must_use]
pub const fn compute_pvvep07_struct3d_edge_in_dim(num_rbf: usize, max_rel_pos: usize) -> usize {
    VEP_NUM_PAIR_ATOMS * num_rbf
        + VEP_SE3_EDGE_DIM
        + (2 * max_rel_pos + 1)
        + PVVEP07_STRUCT3D_EDGE_SCALAR_DIM
}

/// Computes exact `EvoTowerV5` edge input width (`75` at `max_rel_pos=32`),
/// matching `constants.py::compute_pvvep07_evo_edge_in_dim`.
#[inline]
#[must_use]
pub const fn compute_pvvep07_evo_edge_in_dim(max_rel_pos: usize) -> usize {
    (2 * max_rel_pos + 1) + PVVEP07_EVO_EDGE_SCALAR_DIM
}

// ---------------------------------------------------------------------------
// `PVVEP08` (`v8.0`) Zero-OOF Dual-Tower Wire & Architecture Constants (`RM-191`)
// ---------------------------------------------------------------------------

/// 8-byte `PVVEP08` magic header (`b"PVVEP08\x00"`).
pub const PVVEP08_MAGIC: [u8; 8] = *b"PVVEP08\0";
/// Supported `PVVEP08` wire format version (`8`).
pub const PVVEP08_VERSION: u32 = 8;
/// Mandatory cache-line alignment in bytes for `PVVEP08` header, members, and tensor slabs (`64 B`).
pub const PVVEP08_ALIGN: usize = 64;
/// Exact fixed `PVVEP08` wire header size in bytes (`512 B`).
pub const PVVEP08_HEADER_BYTES: usize = 512;
/// Exact reserved tail bytes at `[332..512)` in `RawPvvep08Header` (`180 B`).
pub const PVVEP08_HEADER_RESERVED_BYTES: usize = 180;
/// Exact IEEE-754 `f32` ceiling `ln(20)` (`0x403f_ba14`) for `PVVEP08` `v8.1` tower information-gain priors (nats).
pub const PVVEP08_MAX_INFO_GAIN_NATS: f32 = 2.995_732_3_f32;
/// `EvoTowerV6` node input width (`238`: includes pure-`LW-I-7` `#34` `e_ind` 20D at `[209..229)`).
pub const PVVEP08_EVO_NODE_IN_DIM: usize = 238;
/// `EvoTowerV6` `boltz_gate_fc2` output width (`3`: `[b4, b16, #34]`).
pub const PVVEP08_EVO_BOLTZ_GATE_OUT_DIM: usize = 3;
/// Fixed BLOSUM62 PCA-4 bilinear rank (`4` principal components, `75.61%` covariance variance).
pub const PVVEP08_EVO_BLOSUM_PCA4_RANK: usize = 4;
/// Fixed BLOSUM62 PCA-4 bilinear edge summary dimension (`4 * 4 = 16`, `B_uv = U^T J_uv U`).
pub const PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM: usize =
    PVVEP08_EVO_BLOSUM_PCA4_RANK * PVVEP08_EVO_BLOSUM_PCA4_RANK;
/// `Struct3dTowerV4` trailing `s3d_phys_skip_weights` slab width (`16` `f32` = `64 B` aligned).
pub const PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS: usize = 16;
/// Number of active decoupled physical skip scalars in `s3d_phys_skip_weights[0..5]`:
/// `[λ_MJ_h, λ_MJ_J, λ_helix, λ_sheet, λ_pos_phi]`.
pub const PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN: usize = 5;

/// Computes exact `EvoTowerV6` edge input width (`75` when `use_blosum_pca4 = false`,
/// `91` when `use_blosum_pca4 = true` at `max_rel_pos = 32`), matching `constants.py::compute_pvvep08_evo_edge_in_dim`.
#[inline]
#[must_use]
pub const fn compute_pvvep08_evo_edge_in_dim(max_rel_pos: usize, use_blosum_pca4: bool) -> usize {
    compute_pvvep07_evo_edge_in_dim(max_rel_pos)
        + if use_blosum_pca4 {
            PVVEP08_EVO_BLOSUM_PCA4_EDGE_DIM
        } else {
            0
        }
}

/// Hardcoded `20 × 4` orthonormal BLOSUM62 PCA-4 eigenvector matrix `U` (`INV-V80-EVOV6-CLEAN-218D-PCA4-4`).
///
/// Top-4 eigenvectors of the column-centered `BLOSUM62_20X20_SCORES` covariance matrix (`B_c^T B_c`,
/// canonical `ACDEFGHIKLMNPQRSTVWY` order) with deterministic sign convention (largest-magnitude
/// entry in each column strictly positive). Frozen identically as a numeric literal in both Rust
/// and Python (`constants.py::BLOSUM62_PCA4_U`) so LAPACK sign ambiguity can never break bit-parity.
pub const BLOSUM62_PCA4_U: [[f64; PVVEP08_EVO_BLOSUM_PCA4_RANK]; NUM_AA_CHANNELS] = [
    [
        0.020_665_103_172_172_51,
        -0.210_493_620_406_963_07,
        0.094_723_284_503_825_28,
        0.024_712_093_636_205_51,
    ], // A
    [
        -0.198_250_842_214_972_27,
        -0.255_617_226_736_853_4,
        0.343_567_327_257_054_86,
        0.293_462_585_450_339_7,
    ], // C
    [
        0.307_255_768_042_827,
        0.000_516_133_309_404_729_4,
        0.040_157_834_826_909_07,
        0.152_759_094_251_172_48,
    ], // D
    [
        0.290_675_240_400_784_13,
        0.052_098_632_445_625_16,
        -0.213_432_582_866_245_45,
        -0.101_774_471_734_005_06,
    ], // E
    [
        -0.302_638_955_958_097_37,
        0.230_287_968_989_846_13,
        -0.133_560_431_679_187_66,
        0.196_539_855_946_424_95,
    ], // F
    [
        0.174_476_573_776_78,
        0.039_295_934_649_862_59,
        0.394_211_431_104_759_15,
        0.053_841_051_326_898_23,
    ], // G
    [
        0.144_269_090_218_675_34,
        0.354_480_806_173_202_77,
        -0.254_073_356_023_699_07,
        0.474_267_352_430_035_7,
    ], // H
    [
        -0.271_791_629_260_263_4,
        -0.258_823_497_930_388_6,
        -0.250_683_217_638_575_8,
        0.118_624_430_844_061_78,
    ], // I
    [
        0.224_850_979_046_358_78,
        -0.009_501_220_918_238_377,
        -0.250_212_610_362_012_5,
        -0.239_224_809_792_563_36,
    ], // K
    [
        -0.261_537_153_586_968_16,
        -0.196_906_281_728_302_68,
        -0.281_367_790_154_375_8,
        -0.041_234_547_771_469_274,
    ], // L
    [
        -0.180_161_548_408_596_4,
        -0.134_532_167_700_074_67,
        -0.289_688_805_851_474_55,
        -0.150_113_049_329_899_97,
    ], // M
    [
        0.297_416_457_672_054_16,
        0.048_792_309_051_335_06,
        -0.057_363_384_972_594_01,
        0.321_262_402_396_185_7,
    ], // N
    [
        0.180_481_321_240_606_1,
        -0.155_502_821_188_035_6,
        0.058_145_707_174_654_61,
        -0.266_538_588_966_530_7,
    ], // P
    [
        0.215_449_760_190_714_93,
        0.067_398_457_670_157_92,
        -0.264_575_123_959_193_97,
        -0.203_052_291_322_717_38,
    ], // Q
    [
        0.202_849_751_279_533_8,
        0.042_902_295_596_597_646,
        -0.272_570_784_747_401_7,
        -0.161_481_069_625_145_7,
    ], // R
    [
        0.166_893_474_745_373_75,
        -0.102_993_720_472_749_8,
        0.069_994_326_951_788_24,
        0.119_722_134_943_783_09,
    ], // S
    [
        0.041_685_756_907_059_18,
        -0.168_532_889_187_349_46,
        0.002_754_658_532_067_096_2,
        0.017_931_145_392_098_23,
    ], // T
    [
        -0.208_917_140_858_486_87,
        -0.281_855_717_333_610_7,
        -0.210_266_698_531_203_7,
        0.022_924_513_825_566_737,
    ], // V
    [
        -0.292_849_281_713_940_65,
        0.522_651_231_605_439_2,
        0.248_306_863_952_579_56,
        -0.454_465_704_671_249_3,
    ], // W
    [
        -0.213_639_808_880_182_83,
        0.398_610_759_513_078_9,
        -0.194_296_704_809_754_06,
        0.233_037_804_275_502_14,
    ], // Y
];

/// Closed analytical Convex `LoP` / first-principles reliability / additive Bayesian `PoE` fusion
/// rule discriminant for `PVVEP08` (`INV-PVVEP08-ZERO-OOF-SCALARS-1`,
/// `INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`, `INV-V81-FP-RELIABILITY-FUSION-1`,
/// `INV-V82-POE-FUSION-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pvvep08FusionMode {
    /// `D3-eq`: Equal coverage-proportional Convex `LoP` (`m_evo = I[has_msa_col && N_eff > 0]`).
    #[default]
    EqualConvexLop = 0,
    /// `D4-div-k1`: Shannon information gain + canonical Laplace `k = 1` molecular-clock `N_eff_div`.
    ShannonDivK1ConvexLop = 1,
    /// `v8.1-fp`: First-principles pLDDT `[40, 70]` + `N_eff / (N_eff + 8)` reliability fusion
    /// with optional unsupervised tower information-gain prior ratio and continuous orphan IDR floor.
    FirstPrinciplesReliabilityV81 = 2,
    /// `v8.2-poe`: Additive Bayesian Product-of-Experts (`PoE`) fusion with `N2` sitewise-max-sum
    /// protein scaling, Bayesian-shrunk per-site conservation modulation (`gap_frac < 1.0` guard),
    /// and continuous `v8.1` orphan IDR floor.
    AdditiveBayesianPoeV82 = 3,
}

const _: () = assert!(core::mem::size_of::<Pvvep08FusionMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Pvvep08FusionMode>>() == 1);
const _: () = assert!(PVVEP08_MAX_INFO_GAIN_NATS.to_bits() == 0x403f_ba14_u32);

impl Pvvep08FusionMode {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::EqualConvexLop),
            1 => Some(Self::ShannonDivK1ConvexLop),
            2 => Some(Self::FirstPrinciplesReliabilityV81),
            3 => Some(Self::AdditiveBayesianPoeV82),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Decoupled 5-scalar strictly WT-free physics skip weights for one `Struct3dTowerV4` member
/// (`INV-V80-S3D-WTFREE-PHYS-SKIP-3`), stored post-`softplus` in the 64B-aligned trailing slab.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pvvep08Struct3dPhysSkipWeights {
    /// 1-body Miyazawa–Jernigan Table 3 hydrophobic burial scalar (`deg_{8Å} * (r_a - μ)`).
    pub lambda_mj_h: f32,
    /// 2-body Miyazawa–Jernigan Table 3 double-centered contact scalar (`A_ij * J_dc`).
    pub lambda_mj_j: f32,
    /// DSSP $\alpha$-helix propensity scalar (`nats / (kcal/mol)`).
    pub lambda_helix: f32,
    /// DSSP $\beta$-sheet propensity scalar (`nats / (kcal/mol)`).
    pub lambda_sheet: f32,
    /// Positive-$\phi$ Glycine backbone preference scalar (`nats / (kcal/mol)`).
    pub lambda_pos_phi: f32,
}

impl Default for Pvvep08Struct3dPhysSkipWeights {
    fn default() -> Self {
        Self {
            lambda_mj_h: super::struct_physics::S3D_V4_INIT_LAMBDA_MJ_H,
            lambda_mj_j: super::struct_physics::S3D_V4_INIT_LAMBDA_MJ_J,
            lambda_helix: super::struct_physics::S3D_V4_INIT_LAMBDA_BB_INV_RT,
            lambda_sheet: super::struct_physics::S3D_V4_INIT_LAMBDA_BB_INV_RT,
            lambda_pos_phi: super::struct_physics::S3D_V4_INIT_LAMBDA_BB_INV_RT,
        }
    }
}

impl Pvvep08Struct3dPhysSkipWeights {
    /// Validates and unpacks a 16-float (`64 B`) `s3d_phys_skip_weights` slab fail-closed
    /// (slots `0..5` finite `>= 0.0`, reserved slots `5..16` strictly `0.0`).
    pub fn from_slab_checked(slab: &[f32]) -> Result<Self, PvvepError> {
        if slab.len() != PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS {
            return Err(PvvepError::InvalidDimensions(
                "s3d_phys_skip_weights slab must have exactly 16 f32 entries (64 B)",
            ));
        }
        for &w in &slab[..PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN] {
            if !w.is_finite() || w < 0.0_f32 {
                return Err(PvvepError::InvalidDimensions(
                    "s3d_phys_skip_weights[0..5] must be finite and >= 0.0",
                ));
            }
        }
        for &pad in &slab[PVVEP08_S3D_PHYS_SKIP_ACTIVE_LEN..] {
            if pad.to_bits() != 0u32 {
                return Err(PvvepError::InvalidDimensions(
                    "s3d_phys_skip_weights[5..16] reserved tail must be strictly zero",
                ));
            }
        }
        Ok(Self {
            lambda_mj_h: slab[0],
            lambda_mj_j: slab[1],
            lambda_helix: slab[2],
            lambda_sheet: slab[3],
            lambda_pos_phi: slab[4],
        })
    }

    /// Encodes the 5 active scalars into a 64B-aligned 16-float slab with zeroed tail `[5..16)`.
    #[inline]
    #[must_use]
    pub const fn to_slab(self) -> [f32; PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS] {
        [
            self.lambda_mj_h,
            self.lambda_mj_j,
            self.lambda_helix,
            self.lambda_sheet,
            self.lambda_pos_phi,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
            0.0_f32,
        ]
    }
}

/// Typed 10-bit AA-agnostic `PV3DCOF2` pocket bitmask packed into `cofactor_class_mask_u16`
/// (`bits 0..=9`; matches `constants.py::CofactorPocketBits`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CofactorPocketBits(pub u16);

impl CofactorPocketBits {
    pub const NONE: Self = Self(0);
    pub const PROSTHETIC_METAL_OR_REDOX: u16 = 1 << 0;
    pub const CATALYTIC_METAL: u16 = 1 << 1;
    pub const PORPHYRIN_HEME: u16 = 1 << 2;
    pub const FE_S_CLUSTER: u16 = 1 << 3;
    pub const FOLDING_ESSENTIAL_LIGAND: u16 = 1 << 4;
    pub const REVERSIBLE_SUBSTRATE: u16 = 1 << 5;
    pub const SMALL_MOLECULE_LIGAND: u16 = 1 << 6;
    pub const COVALENT_LINK: u16 = 1 << 7;
    pub const INTERCHAIN_BRIDGE: u16 = 1 << 8;
    pub const HAS_BACKBONE_DONOR: u16 = 1 << 9;
    /// Mask of all 10 valid wire bits (`0x03FF`).
    pub const KNOWN_MASK: u16 = 0x03FF;

    /// Strictly AA-identity-free admission gate for `PVVSHD02` / `PVVEP02` encoder pocket features.
    ///
    /// Admits an entry iff `!code.is_non_biological_hetatm()` AND (if
    /// `code.is_non_porphyrin_metal_or_cluster()`, `chemistry.donor_atom_count >= 2 && !chemistry.is_interchain_bridge()`).
    /// Explicitly never reads `is_coord_valence_verified()`, `cys_donors`, or `his_asp_glu_donors`.
    #[inline]
    #[must_use]
    pub fn is_vetted_aa_agnostic_entry(
        code: CofactorCode,
        chemistry: RawLigandChemistryDesc,
    ) -> bool {
        if code.is_non_biological_hetatm() {
            return false;
        }
        if code.is_non_porphyrin_metal_or_cluster() {
            return chemistry.donor_atom_count >= 2 && !chemistry.is_interchain_bridge();
        }
        true
    }

    /// Encodes a vetted `PV3DCOF2` entry into its 10-bit AA-agnostic pocket bitmask (`bits 0..=9`).
    #[inline]
    #[must_use]
    pub fn from_vetted_entry(code: CofactorCode, chemistry: RawLigandChemistryDesc) -> Self {
        let mut bits = 0u16;
        match code.classify_cofactor() {
            Some(CofactorClass::ProstheticMetalOrRedox) => {
                bits |= Self::PROSTHETIC_METAL_OR_REDOX;
            }
            Some(CofactorClass::FoldingEssentialLigand) => {
                bits |= Self::FOLDING_ESSENTIAL_LIGAND;
            }
            Some(CofactorClass::ReversibleCatalyticSubstrate) => {
                bits |= Self::REVERSIBLE_SUBSTRATE;
            }
            Some(CofactorClass::SmallMoleculeLigandOrInhibitor) | None => {
                bits |= Self::SMALL_MOLECULE_LIGAND;
            }
        }
        if code.is_structural_transition_metal() {
            bits |= Self::PROSTHETIC_METAL_OR_REDOX;
        }
        if code.is_alkaline_earth_cation() || code.is_redox_manganese_metal() {
            bits |= Self::CATALYTIC_METAL;
        }
        if code.is_porphyrin_heme() {
            bits |= Self::PORPHYRIN_HEME;
        }
        if code.is_polynuclear_fe_s_cluster() {
            bits |= Self::FE_S_CLUSTER;
        }
        if chemistry.is_covalent_link() {
            bits |= Self::COVALENT_LINK;
        }
        if chemistry.is_interchain_bridge() {
            bits |= Self::INTERCHAIN_BRIDGE;
        }
        if chemistry.has_backbone_donor() {
            bits |= Self::HAS_BACKBONE_DONOR;
        }
        Self(bits & Self::KNOWN_MASK)
    }

    /// Returns the raw masked 10-bit integer value.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0 & Self::KNOWN_MASK
    }
}

/// Closed `UnifiedMdi` thermodynamic indel register-shift policy (`INV-W25-UMDI-BOLTZMANN-BETA1-3`,
/// `INV-W26-DURBIN-FORWARD-LSE-1`).
///
/// `UnifiedMdi` unconditionally enforces exact Durbin (1998) Profile-HMM Forward `log_sum_exp`
/// register marginalization at exact thermodynamic inverse temperature `beta = 1.0 nat^-1`
/// (`PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS`) in calibrated physical nats before dividing by
/// `sigma_cal_ref_nats`, while preserving binary load compatibility with existing `.pvvep` headers
/// storing legacy `indel_reg_beta = 0.5`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum IndelRegisterPolicy {
    /// Exact `(2 * half_window + 1)`-point Durbin Forward `log_sum_exp` register marginalization
    /// over shifts `δ ∈ [-half_window, +half_window]` (header `beta` retained for wire roundtrip
    /// fidelity; runtime enforces exact physical `beta = 1.0 nat^-1`).
    BoltzmannMarginalized { half_window: u8, beta: f64 },
}

impl Default for IndelRegisterPolicy {
    fn default() -> Self {
        Self::BoltzmannMarginalized {
            half_window: PVVEP07_DEFAULT_INDEL_REG_HALF_WIN,
            beta: f64::from(PVVEP07_DEFAULT_INDEL_REG_BETA),
        }
    }
}

/// Closed 3-regime inference & modality-dropout domain discriminant (`1 byte`, niche-optimized).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PvvepModalityRegime {
    /// Both 3D structure and phylogenetic MSA are active (`24` 3D + `8` APC-MI edges).
    Dual3dMsa = 0,
    /// Only 3D structure is active (`32` 3D Cα edges; MSA channels zeroed).
    Struct3dOnly = 1,
    /// Only phylogenetic MSA is active (`12` local seq + `20` APC-MI edges; 3D channels zeroed).
    MsaOnly = 2,
}

const _: () = assert!(core::mem::size_of::<PvvepModalityRegime>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvvepModalityRegime>>() == 1);

impl PvvepModalityRegime {
    /// Decodes a raw `u8` discriminant.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Dual3dMsa),
            1 => Some(Self::Struct3dOnly),
            2 => Some(Self::MsaOnly),
            _ => None,
        }
    }

    /// Returns `0`, `1`, or `2` matching `modality_emb.weight` row order.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns `true` iff 3D coordinates and 3D local geometry are active in this regime.
    #[inline]
    #[must_use]
    pub const fn uses_3d(self) -> bool {
        matches!(self, Self::Dual3dMsa | Self::Struct3dOnly)
    }

    /// Returns `true` iff phylogenetic MSA profiles and APC-MI edges are active in this regime.
    #[inline]
    #[must_use]
    pub const fn uses_msa(self) -> bool {
        matches!(self, Self::Dual3dMsa | Self::MsaOnly)
    }

    /// Canonical wire label matching `PVVEP01_GOLDEN_PARITY_V1`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dual3dMsa => "DUAL_3D_MSA",
            Self::Struct3dOnly => "STRUCT_3D_ONLY",
            Self::MsaOnly => "MSA_ONLY",
        }
    }
}

/// Closed 3-variant 3D structure provenance discriminant (`1 byte`, niche-optimized).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PvvepStructureModality {
    #[default]
    None = 0,
    Experimental = 1,
    AlphaFold = 2,
}

const _: () = assert!(core::mem::size_of::<PvvepStructureModality>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvvepStructureModality>>() == 1);

impl PvvepStructureModality {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Experimental),
            2 => Some(Self::AlphaFold),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Closed ensemble parameter combination mode discriminant (`1 byte`, niche-optimized).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PvvepEnsembleMode {
    /// Average `(h_i, J_ij, indel_logits)` in `f64` across members and cast to `f32`.
    #[default]
    MeanPottsParameters = 0,
}

const _: () = assert!(core::mem::size_of::<PvvepEnsembleMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvvepEnsembleMode>>() == 1);

impl PvvepEnsembleMode {
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            PVVEP_ENSEMBLE_MEAN_POTTS => Some(Self::MeanPottsParameters),
            _ => None,
        }
    }
}

/// Borrowed CSR view over per-residue APC-MI coevolution edges (`row_offsets.len() == L + 1`).
#[derive(Copy, Clone, Debug)]
pub struct PvvepApcMiCsr<'a> {
    /// CSR row offsets (relative to `base_offset`), length `>= eff_crop + seq_len + 1`.
    pub row_offsets: &'a [u32],
    /// Base offset subtracted from `row_offsets` entries (`0` for standalone local CSR).
    pub base_offset: u32,
    /// Destination residue indices (in window-local `0..seq_len` coordinates when `is_window_local`,
    /// or full-sequence global coordinates when `!is_window_local`).
    pub edge_dst: &'a [u16],
    /// Positive APC-MI values (`f32`).
    pub edge_val: &'a [f32],
    /// When `true`, `row_offsets` and `edge_dst` are already indexed in window-local `[0..seq_len)`
    /// coordinates even when `crop_start > 0` (e.g., live giant-protein windows `L > 2048`).
    /// When `false`, `crop_start` is applied to both `row_offsets` and `edge_dst` (`PVVSHD01` shards).
    pub is_window_local: bool,
}

/// Borrowed 3D structure inputs aligned to `[0..seq_len)` (`INV-VEP-RUST-ZERO-LEAK-1`).
#[derive(Copy, Clone, Debug)]
pub struct PvvepStruct3dInput<'a> {
    /// Flat `[L * 12]` `f32` backbone coordinates (`N, CA, C, O × 3`).
    pub coord_n_ca_c_o: &'a [f32],
    /// Per-residue finite backbone mask (`len == L`).
    pub coord_mask: &'a [bool],
    /// Packed `DSSP` (`bits 0..2`) | `(State3Di-v2 << 2)` (`bits 2..7`), optional (`len == L` if present).
    pub dssp_3di_u8: Option<&'a [u8]>,
    /// Flat `[L * 2]` normalized `[hse_up, hse_down]`, optional.
    pub hse_up_down: Option<&'a [f32]>,
    /// Per-residue `AlphaFold` `pLDDT` in `[0, 100]` (ignored unless `modality == AlphaFold`).
    pub plddt: Option<&'a [f32]>,
    /// Structure provenance (`Experimental` vs `AlphaFold`).
    pub modality: PvvepStructureModality,
    /// Experimental resolution in hundredths of an Angstrom (`0` if absent/AlphaFold).
    pub resolution_hundredths: u16,
}

/// Borrowed Full-tier phylogenetic MSA inputs aligned to `[0..seq_len)`.
#[derive(Copy, Clone, Debug)]
pub struct PvvepPhyloMsaInput<'a> {
    /// Per-shell `[L * 20]` quantized simplex (`0..=255`) profiles for shells `0` (>70%), `1` (40–70%), `2` (<40%).
    pub shell_profiles_u8: [Option<&'a [u8]>; NUM_PHYLO_SHELLS],
    /// Per-shell `log1p(N_eff_shell)` values for shells `0, 1, 2`.
    pub shell_log1p_neff: [f32; NUM_PHYLO_SHELLS],
    /// Full-tier effective sequence count `N_eff`.
    pub tier_neff: f32,
    /// Flat `[L * 4]` per-residue scalars (`t_jet`, `branch_rate`, `gap_frac`, `ins_rate`).
    pub tier_scalars: Option<&'a [f32]>,
    /// Per-column MSA validity (`>= 2` positively weighted rows; `len == L`).
    pub has_msa_col: &'a [bool],
    /// Optional bounded APC-MI coevolution CSR graph.
    pub apc_mi: Option<PvvepApcMiCsr<'a>>,
}

/// Complete single-protein input to [`crate::biophysics::pvvep::infer_pvvep`].
#[derive(Copy, Clone, Debug)]
pub struct PvvepProteinInput<'a> {
    /// Active sequence window length (`1 <= seq_len <= MAX_VEP_SEQ_LEN`).
    pub seq_len: usize,
    /// Starting 0-based offset within full-length sequence (`0` for uncropped proteins).
    pub crop_start: usize,
    /// Original full-length protein length (`>= crop_start + seq_len`; equals `seq_len` when uncropped).
    pub orig_len: usize,
    /// Optional 3D backbone coordinates and canonical local-geometry tracks.
    pub struct_3d: Option<PvvepStruct3dInput<'a>>,
    /// Optional Full-tier phylogenetic MSA features and APC-MI CSR.
    pub phylo_msa: Option<PvvepPhyloMsaInput<'a>>,
    /// Optional explicit regime override (e.g., `Some(MsaOnly)` for `--msa-only` or ablation parity).
    pub regime_override: Option<PvvepModalityRegime>,
}

/// Borrowed `BioAssembly` 1 static partner-chain backbone residues for `PVVEP07` `Struct3dTowerV3`.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07PartnerInput<'a> {
    /// Flat `[P * 12]` `f32` backbone coordinates (`N, CA, C, O × 3`).
    pub coords_n_ca_c_o_f32: &'a [f32],
    /// Per-partner-residue validity mask (`len == P`; `!= 0` means valid).
    pub coord_mask_u8: &'a [u8],
    /// Packed `[P]` partner chain/residue metadata (`chain_id = meta & 0xFFFF`, `res_idx = meta >> 16`)
    /// used strictly to guard seam-free intra-chain partner torsions.
    pub partner_meta_u32: &'a [u32],
}

/// Optional `PVVEP07` `Struct3dTowerV3` auxiliary 3D geometric inputs (cofactor pocket, 3D closure,
/// secondary-structure indel class, sequence-free GNM spectral dynamics, static partner chains)
/// plus the fusion-only analytical `phys_ddg_f16` track (`INV-V50-WTFREE-2`).
///
/// `gnm_dynamics_f16` is 100% sequence-free and enters `Struct3dTowerV3` at node indices `[67..71)`.
/// `phys_ddg_f16` is strictly FORBIDDEN from entering the neural encoder and is used exclusively
/// in hierarchical 3-pillar fusion (`fuse_pvvep07_towers`).
#[derive(Copy, Clone, Debug, Default)]
pub struct Pvvep07Struct3dExtra<'a> {
    /// Per-residue 10-bit `PV3DCOF2` pocket bitmask (`len == L`; see [`CofactorPocketBits`]).
    pub cofactor_class_mask_u16: Option<&'a [u16]>,
    /// Flat `[L * 2]` IEEE-754 binary16 bits for pocket geometry (`[min_dist_norm, donor_density_norm]`).
    pub cofactor_geom_f16: Option<&'a [u16]>,
    /// Flat `[L * 5]` IEEE-754 binary16 bits for sequence-free 3D closure & H-bond features.
    pub closure_3d_f16: Option<&'a [u16]>,
    /// Per-residue packed secondary-structure indel class (`bits 0..=6`, `0..=6`) | `ca_bridge_valid` (`0x80`).
    pub indel_ss_class_u8: Option<&'a [u8]>,
    /// Flat `[L * 3]` IEEE-754 binary16 bits for sequence-free bounded GNM spectral dynamics
    /// (`[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`).
    pub gnm_dynamics_f16: Option<&'a [u16]>,
    /// Flat `[L * 20]` IEEE-754 binary16 bits for pure-physics side-chain `ΔΔG` (`WT -> 0.0`),
    /// used strictly in 3-pillar late fusion (never in neural `Struct3dTowerV3`).
    pub phys_ddg_f16: Option<&'a [u16]>,
    /// Optional `BioAssembly` 1 static partner-chain residues.
    pub partners: Option<Pvvep07PartnerInput<'a>>,
}

/// Borrowed CSR view over homolog-only `GaussDCA(λ=0.8)` direct-contact edges (`row_offsets.len() == L + 1`).
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07GaussDcaCsr<'a> {
    /// CSR row offsets (relative to `base_offset`).
    pub row_offsets: &'a [u32],
    /// Base offset subtracted from `row_offsets` entries (`0` for standalone local CSR).
    pub base_offset: u32,
    /// Destination residue indices (window-local if `is_window_local`, else full-sequence global).
    pub edge_dst: &'a [u16],
    /// IEEE-754 binary16 bits of positive Dunn APC-corrected Frobenius norm $F_{ij}^{\text{APC}}$.
    pub edge_frob_f16: &'a [u16],
    /// When `true`, `row_offsets` and `edge_dst` are already indexed in window-local `[0..seq_len)`.
    pub is_window_local: bool,
}

/// Borrowed `PVVEP07` `EvoTowerV4` Full-tier phylogenetic MSA, `Boltzmann-LOO`,
/// Boltzmann-weighted flank indel persistence (`PVVSHD04` `#37`), `GaussDCA(λ=0.8)`,
/// and fusion-only analytical `prod_gemme_delta_e` bundle aligned to `[0..seq_len)`.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07EvoMsaInput<'a> {
    /// Per-shell `[L * 20]` quantized simplex (`0..=255`) profiles for 5 shells:
    /// `0 (>90%)`, `1 (70-90%)`, `2 (50-70%)`, `3 (30-50%)`, `4 (<30%)`.
    pub shell_profiles_u8: [Option<&'a [u8]>; NUM_PHYLO_SHELLS_V4],
    /// Per-shell `log1p(N_eff_shell)` values for shells `0..5`.
    pub shell_log1p_neff: [f32; NUM_PHYLO_SHELLS_V4],
    /// Full-tier effective sequence count `N_eff`.
    pub tier_neff: f32,
    /// Flat `[L * 4]` per-residue scalars (`t_hom`, `hom_div_rate`, `gap_frac`, `ins_rate`).
    pub tier_scalars: Option<&'a [f32]>,
    /// Per-column homolog-only MSA validity (`len == L`).
    pub has_msa_col: &'a [bool],
    /// Flat `[L * 4]` IEEE-754 binary16 bits Boltzmann-weighted MSA flank indel persistence
    /// log-odds (`PVVSHD04` section `#37`; `None` if absent).
    pub tkf91_indel_f16: Option<&'a [u16]>,
    /// Flat `[L * 20]` quantized `0..=255` evolutionary clade-jump signal per AA.
    pub evo_clade_jump_u8: Option<&'a [u8]>,
    /// Flat `[L * 20]` quantized `0..=255` evolutionary clade-depth signal per AA.
    pub evo_clade_depth_u8: Option<&'a [u8]>,
    /// Flat `[L * 20]` IEEE-754 binary16 bits WT-free Boltzmann-LOO potential (`β = 4.0`).
    pub boltz_loo_b4_f16: Option<&'a [u16]>,
    /// Flat `[L * 20]` IEEE-754 binary16 bits WT-free Boltzmann-LOO potential (`β = 16.0`).
    pub boltz_loo_b16_f16: Option<&'a [u16]>,
    /// Flat `[L * 20]` IEEE-754 binary16 bits WT-free homolog-only `E_ind` potential.
    pub e_ind_wtfree_f16: Option<&'a [u16]>,
    /// Optional bounded APC-MI coevolution CSR graph (fallback for `G_evo_msa`).
    pub apc_mi: Option<PvvepApcMiCsr<'a>>,
    /// Optional bounded homolog-only `GaussDCA(λ=0.8)` direct-contact CSR graph (`N_eff >= 64`).
    pub gauss_dca: Option<Pvvep07GaussDcaCsr<'a>>,
    /// Optional canonical undirected (`src < dst`) top-8 reciprocal quantized `J_Gauss` blocks (Arm B).
    pub gauss_dca_j_pairs: Option<&'a [GaussDcaPairRecord]>,
    /// Whether `GaussDCA` direct-contact graph & Arm B blocks are active for this protein.
    pub has_gauss_dca: bool,
    /// Optional analytical `prod_gemme` combined `ΔE` (`[L, 20]`, `WT -> 0.0`, higher = fitter),
    /// used strictly in hierarchical 3-pillar late fusion (never in neural `EvoTowerV4`).
    pub prod_gemme_delta_e: Option<&'a [[f32; NUM_AA_CHANNELS]]>,
}

/// Complete single-protein input to [`crate::biophysics::pvvep::infer_pvvep07`].
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07ProteinInput<'a> {
    /// Active sequence window length (`1 <= seq_len <= MAX_VEP_SEQ_LEN`).
    pub seq_len: usize,
    /// Starting 0-based offset within full-length sequence (`0` for uncropped proteins).
    pub crop_start: usize,
    /// Original full-length protein length (`>= crop_start + seq_len`; equals `seq_len` when uncropped).
    pub orig_len: usize,
    /// Optional 3D backbone coordinates and canonical local-geometry tracks.
    pub struct_3d: Option<PvvepStruct3dInput<'a>>,
    /// Optional `Struct3dTowerV3` auxiliary 3D geometric tracks (cofactor, closure, GNM, partners) & fusion-only `phys_ddg_f16`.
    pub struct_3d_extra: Option<Pvvep07Struct3dExtra<'a>>,
    /// Optional `EvoTowerV4` Full-tier phylogenetic MSA + `Boltzmann-LOO` + weighted flank indel persistence + `GaussDCA` + fusion-only `prod_gemme` bundle.
    pub evo_msa: Option<Pvvep07EvoMsaInput<'a>>,
    /// Optional explicit regime override (`MsaOnly` / `Struct3dOnly` / `Dual3dMsa`).
    pub regime_override: Option<PvvepModalityRegime>,
}

/// Fail-closed validation & inference errors for `PVVEP01`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PvvepError {
    BufferTooShort {
        actual: usize,
        min_required: usize,
    },
    UnalignedBuffer {
        addr: usize,
        required_align: usize,
    },
    InvalidMagic([u8; 8]),
    UnsupportedVersion {
        found: u32,
        expected: u32,
    },
    UnsupportedFlags(u32),
    NonZeroReservedBytes,
    AuxHeadsExportedNotZero(u32),
    UnsupportedEnsembleMode(u32),
    UnsupportedWeightDtype(u32),
    TowerNotPresent(&'static str),
    HeaderCrcMismatch {
        stored: u32,
        actual: u32,
    },
    PayloadCrcMismatch {
        stored: u32,
        actual: u32,
    },
    PayloadSha256Mismatch,
    InvalidDimensions(&'static str),
    LengthMismatch {
        actual: usize,
        expected: u64,
    },
    NonZeroTailPadding {
        member_idx: usize,
        tensor_idx: usize,
    },
    NonFiniteWeight {
        member_idx: usize,
        tensor_idx: usize,
        elem_idx: usize,
    },
    ProofMismatch(&'static str),
    EmptySequence,
    SequenceTooLong {
        len: usize,
        max: usize,
    },
    InvalidCropBounds {
        crop_start: usize,
        seq_len: usize,
        orig_len: usize,
    },
    FeatureShapeMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
}

impl fmt::Display for PvvepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BufferTooShort {
                actual,
                min_required,
            } => write!(f, "PVVEP01 buffer too short: {actual} B < {min_required} B"),
            Self::UnalignedBuffer {
                addr,
                required_align,
            } => write!(
                f,
                "PVVEP01 buffer address {addr:#x} is not {required_align}-byte aligned"
            ),
            Self::InvalidMagic(m) => write!(f, "PVVEP01 invalid magic: {m:?}"),
            Self::UnsupportedVersion { found, expected } => {
                write!(
                    f,
                    "PVVEP01 unsupported version {found} (expected {expected})"
                )
            }
            Self::UnsupportedFlags(fl) => write!(f, "PVVEP01 unsupported non-zero flags {fl:#x}"),
            Self::NonZeroReservedBytes => {
                write!(f, "PVVEP01 header reserved[108] bytes must all be zero")
            }
            Self::AuxHeadsExportedNotZero(v) => {
                write!(
                    f,
                    "PVVEP01 invariant violated: aux_heads_exported must be 0, got {v}"
                )
            }
            Self::UnsupportedEnsembleMode(m) => {
                write!(f, "PVVEP unsupported ensemble_combine_mode {m}")
            }
            Self::UnsupportedWeightDtype(d) => {
                write!(f, "PVVEP07 unsupported weight_dtype {d}")
            }
            Self::TowerNotPresent(tower) => {
                write!(f, "PVVEP07 model does not contain {tower} tower members")
            }
            Self::HeaderCrcMismatch { stored, actual } => write!(
                f,
                "PVVEP01 header CRC-32C mismatch (stored {stored:#010x}, actual {actual:#010x})"
            ),
            Self::PayloadCrcMismatch { stored, actual } => write!(
                f,
                "PVVEP01 payload CRC-32C mismatch (stored {stored:#010x}, actual {actual:#010x})"
            ),
            Self::PayloadSha256Mismatch => write!(f, "PVVEP01 payload SHA-256 mismatch"),
            Self::InvalidDimensions(msg) => write!(f, "PVVEP01 invalid dimensions: {msg}"),
            Self::LengthMismatch { actual, expected } => write!(
                f,
                "PVVEP01 byte length mismatch: actual {actual} B != expected {expected} B"
            ),
            Self::NonZeroTailPadding {
                member_idx,
                tensor_idx,
            } => write!(
                f,
                "PVVEP01 member {member_idx} tensor {tensor_idx} has non-zero 64B tail padding"
            ),
            Self::NonFiniteWeight {
                member_idx,
                tensor_idx,
                elem_idx,
            } => write!(
                f,
                "PVVEP01 member {member_idx} tensor {tensor_idx} has non-finite weight at element {elem_idx}"
            ),
            Self::ProofMismatch(msg) => write!(f, "PVVEP01 proof mismatch: {msg}"),
            Self::EmptySequence => write!(f, "PVVEP01 sequence length must be >= 1"),
            Self::SequenceTooLong { len, max } => {
                write!(f, "PVVEP01 sequence length {len} exceeds maximum {max}")
            }
            Self::InvalidCropBounds {
                crop_start,
                seq_len,
                orig_len,
            } => write!(
                f,
                "PVVEP01 invalid crop bounds: crop_start={crop_start} + seq_len={seq_len} > orig_len={orig_len}"
            ),
            Self::FeatureShapeMismatch {
                field,
                actual,
                expected,
            } => write!(
                f,
                "PVVEP01 feature '{field}' length mismatch: actual {actual} != expected {expected}"
            ),
        }
    }
}

impl std::error::Error for PvvepError {}

/// Packs canonical 2-bit DSSP (`0=None/Unmodeled, 1=Helix, 2=Sheet, 3=Coil`) and 5-bit `State3Di-v2`
/// (`0..=19` canonical states, `20` `State3Di::Unknown`, `21` unmodeled/invalid) into 1 byte.
#[inline]
#[must_use]
pub const fn pack_dssp_3di_u8(dssp_2bit: u8, state3di_5bit: u8) -> u8 {
    (dssp_2bit & 0x03) | ((state3di_5bit & 0x1F) << 2)
}

/// Unpacks `(dssp_2bit, state3di_5bit)` from a packed `dssp_3di_u8` byte.
#[inline]
#[must_use]
pub const fn unpack_dssp_3di_u8(packed: u8) -> (u8, u8) {
    (packed & 0x03, (packed >> 2) & 0x1F)
}

/// Converts a finite `f32` to IEEE-754 binary16 (`u16` bits), clamping overflow to `±65504.0`
/// and mapping any non-finite input defensively to `+0.0` (`0x0000`).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.clamp(-65_504.0, 65_504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let frac = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7BFF;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp).cast_unsigned();
        let round_bit = 1u32 << (shift - 1);
        let sticky_mask = round_bit - 1;
        let shifted = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let round_up = rem > round_bit || (rem == round_bit && (shifted & 1) == 1);
        let mut h_frac = shifted + u32::from(round_up);
        if (mant & sticky_mask) == 0 && rem == round_bit && (shifted & 1) == 0 {
            h_frac = shifted;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "subnormal f16 mantissa after rounding is strictly <= 1024 (<= 0x0400)"
        )]
        {
            return sign | (h_frac as u16);
        }
    }

    let round_bit = 0x0000_1000u32;
    let rem = frac & 0x0000_1FFF;
    let mut h_mant = frac >> 13;
    let mut h_exp = half_exp.cast_unsigned();
    if rem > round_bit || (rem == round_bit && (h_mant & 1) == 1) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7BFF;
            }
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "h_exp <= 30 and h_mant <= 1023 strictly fit in 15 bits"
    )]
    {
        sign | ((h_exp as u16) << 10) | (h_mant as u16)
    }
}

/// Converts IEEE-754 binary16 (`u16` bits) to `f32` in pure safe Rust.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x001F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        #[expect(
            clippy::cast_sign_loss,
            reason = "subnormal f16 exponent e is in [-24, -15], so e + 127 is strictly in [103, 112]"
        )]
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

/// Returns `true` iff `bits` encodes a finite IEEE-754 binary16 value (not NaN or Inf).
#[inline]
#[must_use]
pub const fn f16_bits_is_finite(bits: u16) -> bool {
    (bits & 0x7C00) != 0x7C00
}

/// Quantizes a 20-AA probability distribution `probs` (non-negative, summing to `~1.0`) onto the
/// exact integer simplex `[u8; 20]` summing to exactly `255` via Hamilton largest-remainder
/// apportionment. Returns `[0u8; 20]` when `probs` has zero positive mass.
#[must_use]
pub fn quantize_simplex_20_u8(probs: &[f64; NUM_AA_CHANNELS]) -> [u8; NUM_AA_CHANNELS] {
    let mut sum = 0.0f64;
    for &p in probs {
        if p.is_finite() && p > 0.0 {
            sum += p;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        return [0u8; NUM_AA_CHANNELS];
    }
    let scale = 255.0 / sum;
    let mut out = [0u8; NUM_AA_CHANNELS];
    let mut rem = [0.0f64; NUM_AA_CHANNELS];
    let mut total: u16 = 0;

    for i in 0..NUM_AA_CHANNELS {
        let p = if probs[i].is_finite() && probs[i] > 0.0 {
            probs[i]
        } else {
            0.0
        };
        let scaled = (p * scale).clamp(0.0, 255.0);
        let floor_val = scaled.floor();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "floor_val is strictly clamped to [0.0, 255.0]"
        )]
        let q = floor_val as u8;
        out[i] = q;
        total += u16::from(q);
        rem[i] = scaled - floor_val;
    }

    let deficit = usize::from(255u16.saturating_sub(total));
    if deficit > 0 {
        let mut order: [usize; NUM_AA_CHANNELS] = core::array::from_fn(|i| i);
        order.sort_by(|&a, &b| rem[b].total_cmp(&rem[a]).then_with(|| a.cmp(&b)));
        for &idx in order.iter().take(deficit) {
            out[idx] = out[idx].saturating_add(1);
        }
    }
    out
}
