//! Zero-Copy 64-Byte-Aligned `PVVEP07` Clean-Break Dual-Tower Binary Format (`Struct3dTowerV3` +
//! `EvoTowerV4`), Two-Stage Proof-Token Validator, and Unified `PVVEP01`/`PVVEP07` Dispatch
//! (`pvault_core::biophysics::pvvep::format_v2`, `INV-V40-WIRE-CLEANBREAK-1`).

use super::format::{
    AlignedPvvepBuf, MemberTensorCursor, PvvepLayerNormView, PvvepLayerView, PvvepLinearView,
    PvvepWeightsProof, PvvepWeightsView, SyntheticRng, align64_u64, check_64b_ptr_alignment,
    check_blis_dim, validate_pvvep_bytes,
};
use super::pvvep08_format::{Pvvep08WeightsProof, Pvvep08WeightsView, validate_pvvep08_bytes};
use super::types::{
    IndelRegisterPolicy, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS_V4, PVVEP_DEFAULT_LN_EPS,
    PVVEP_HEADER_BYTES, PVVEP_MAGIC, PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS,
    PVVEP_MAX_MAX_REL_POS, PVVEP_MAX_NUM_RBF, PVVEP07_ALIGN, PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN,
    PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE, PVVEP07_DEFAULT_BOLTZ_WT_GAMMA0,
    PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN, PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_CTMC_K, PVVEP07_DEFAULT_FUSION_AFDB_PACK_K, PVVEP07_DEFAULT_FUSION_CONS_LAMBDA,
    PVVEP07_DEFAULT_FUSION_GEMME_ALPHA_MAX, PVVEP07_DEFAULT_FUSION_GEMME_GAP_POWER,
    PVVEP07_DEFAULT_FUSION_GEMME_NEFF_MID, PVVEP07_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA,
    PVVEP07_DEFAULT_FUSION_MSA_IC_FLOOR, PVVEP07_DEFAULT_FUSION_PHYS_DDG_ALPHA,
    PVVEP07_DEFAULT_FUSION_WEIGHT, PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
    PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE, PVVEP07_DEFAULT_HOPFIELD_RANK,
    PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI, PVVEP07_DEFAULT_INDEL_REG_BETA,
    PVVEP07_DEFAULT_INDEL_REG_HALF_WIN, PVVEP07_DEFAULT_J_LOW_RANK, PVVEP07_DEFAULT_JS_SHRINK_K,
    PVVEP07_DEFAULT_NEFF_RAMP_K, PVVEP07_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
    PVVEP07_DEFAULT_POTTS_TEMP, PVVEP07_DEFAULT_PSSM_SKIP_EPS, PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE, PVVEP07_DEFAULT_RMS_EPS, PVVEP07_DEFAULT_RMS_MIN_SCALE,
    PVVEP07_ENSEMBLE_MEAN_POTTS, PVVEP07_EVO_CTMC_NUM_GAMMA_RATES, PVVEP07_EVO_NODE_IN_DIM,
    PVVEP07_EVO_SKIP_GATE_IN_DIM, PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP, PVVEP07_FLAG_HAS_EVO,
    PVVEP07_FLAG_HAS_STRUCT3D, PVVEP07_HEADER_BYTES, PVVEP07_HEADER_RESERVED_BYTES, PVVEP07_MAGIC,
    PVVEP07_MAX_FILE_BYTES, PVVEP07_MAX_HOPFIELD_RANK, PVVEP07_MAX_INDEL_REG_HALF_WIN,
    PVVEP07_MAX_MEMBERS, PVVEP07_MAX_PARTNER_K_NEIGHBORS, PVVEP07_MAX_PARTNER_RESIDUES,
    PVVEP07_MAX_POTTS_TEMP, PVVEP07_MAX_SKIP_HIDDEN, PVVEP07_NUM_INDEL_HMM_CHANNELS,
    PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS, PVVEP07_STRUCT3D_NODE_IN_DIM, PVVEP07_VERSION,
    PVVEP07_WEIGHT_DTYPE_FP32_BLIS, PVVEP08_MAGIC, Pvvep07HeaderFlags, PvvepEnsembleMode,
    PvvepError, VEP_DEFAULT_MAX_REL_POS, VEP_DEFAULT_NUM_RBF, VEP_RBF_D_MAX, VEP_RBF_D_MIN,
    compute_pvvep07_evo_edge_in_dim, compute_pvvep07_struct3d_edge_in_dim,
};
use crate::sha256::Sha256Hasher;
use core::num::NonZeroU8;

/// Exact 512-byte naturally aligned `#[repr(C, align(64))]` wire header matching
/// `pvault/scripts/vep_train/export_pvvep.py` (`_PVVEP07_HEADER_STRUCT`) byte-for-byte.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvvep07Header {
    // Prefix & payload layout [0..104)
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub s3d_payload_offset: u64,
    pub s3d_member_stride_bytes: u64,
    pub evo_payload_offset: u64,
    pub evo_member_stride_bytes: u64,
    pub payload_crc32c: u32,
    pub header_crc32c: u32,
    pub payload_sha256: [u8; 32],
    // Struct3dTowerV3 block [104..184) (16*u32 + 4*f32 = 80 B)
    pub num_members_3d: u32,
    pub s3d_hidden_dim: u32,
    pub s3d_msg_dim: u32,
    pub s3d_ffn_dim: u32,
    pub s3d_j_head_hidden: u32,
    pub s3d_global_ctx_bottleneck: u32,
    pub s3d_num_layers: u32,
    pub s3d_k_neighbors: u32,
    pub s3d_partner_k_neighbors: u32,
    pub s3d_max_partner_nodes: u32,
    pub s3d_num_rbf: u32,
    pub s3d_max_rel_pos: u32,
    pub s3d_node_in_dim: u32,
    pub s3d_edge_in_dim: u32,
    pub s3d_num_indel_hmm_channels: u32,
    pub s3d_aux_exported: u32,
    pub s3d_rbf_d_min: f32,
    pub s3d_rbf_d_max: f32,
    pub s3d_partner_cutoff_angstrom: f32,
    pub s3d_ln_eps: f32,
    // EvoTowerV4 block [184..292) (18*u32 + 9*f32 = 108 B)
    pub num_members_evo: u32,
    pub evo_hidden_dim: u32,
    pub evo_msg_dim: u32,
    pub evo_ffn_dim: u32,
    pub evo_j_head_hidden: u32,
    pub evo_global_ctx_bottleneck: u32,
    pub evo_num_layers: u32,
    pub evo_k_neighbors: u32,
    pub evo_node_in_dim: u32,
    pub evo_edge_in_dim: u32,
    pub evo_max_rel_pos: u32,
    pub evo_j_low_rank: u32,
    pub evo_hopfield_rank: u32,
    pub evo_pssm_skip_hidden: u32,
    pub evo_clade_skip_hidden: u32,
    pub evo_boltz_skip_hidden: u32,
    pub evo_gauss_dca_skip_hidden: u32,
    pub evo_aux_exported: u32,
    pub evo_ln_eps: f32,
    pub evo_pssm_skip_eps: f32,
    pub evo_pssm_skip_max_scale: f32,
    pub evo_clade_skip_max_scale: f32,
    pub evo_boltz_skip_max_scale: f32,
    pub evo_gauss_dca_skip_max_scale: f32,
    pub evo_ctmc_k: f32,
    pub evo_js_shrink_k: f32,
    pub evo_reserved_f32: f32,
    // Fusion & S2 Indel block [292..332) (3*u32 + 7*f32 = 40 B)
    pub ensemble_combine_mode: u32,
    pub weight_dtype: u32,
    pub indel_reg_half_win: u32,
    pub fusion_weight: f32,
    pub neff_ramp_k: f32,
    pub rms_eps: f32,
    pub rms_min_scale: f32,
    pub fusion_cons_lambda: f32,
    pub boltz_wt_gamma0: f32,
    pub indel_reg_beta: f32,
    // PVVEP07 Hierarchical 3-Pillar Fusion & Targeted Gating block [332..360) (6*f32 + 1*u32 = 28 B)
    pub fusion_gemme_alpha_max: f32,
    pub fusion_gemme_neff_mid: f32,
    pub fusion_gemme_gap_power: f32,
    pub fusion_phys_ddg_alpha: f32,
    pub fusion_msa_ic_floor: f32,
    pub fusion_afdb_pack_k: f32,
    pub default_indel_mode: u32,
    pub fusion_indel_phys3d_alpha: f32,
    // Unsupervised held-out Potts likelihood temperatures [364..372) (0.0 legacy -> 1.0)
    pub s3d_potts_temp: f32,
    pub evo_potts_temp: f32,
    // Zero reserved tail [372..512) (140 B)
    pub reserved: [u8; PVVEP07_HEADER_RESERVED_BYTES],
}

const _: () = assert!(core::mem::size_of::<RawPvvep07Header>() == PVVEP07_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawPvvep07Header>() == PVVEP07_ALIGN);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, version) == 8);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, flags) == 12);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, payload_offset) == 16);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, payload_bytes) == 24);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, s3d_payload_offset) == 32);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, s3d_member_stride_bytes) == 40);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, evo_payload_offset) == 48);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, evo_member_stride_bytes) == 56);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, payload_crc32c) == 64);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, header_crc32c) == 68);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, payload_sha256) == 72);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, num_members_3d) == 104);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, s3d_num_rbf) == 144);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, s3d_rbf_d_min) == 168);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, s3d_ln_eps) == 180);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, num_members_evo) == 184);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, evo_j_low_rank) == 228);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, evo_aux_exported) == 252);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, evo_ln_eps) == 256);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, evo_reserved_f32) == 288);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, ensemble_combine_mode) == 292);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, fusion_weight) == 304);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, boltz_wt_gamma0) == 324);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, indel_reg_beta) == 328);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, fusion_gemme_alpha_max) == 332);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, fusion_gemme_neff_mid) == 336);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, fusion_gemme_gap_power) == 340);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, fusion_phys_ddg_alpha) == 344);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, fusion_msa_ic_floor) == 348);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, fusion_afdb_pack_k) == 352);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, default_indel_mode) == 356);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, fusion_indel_phys3d_alpha) == 360);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, s3d_potts_temp) == 364);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, evo_potts_temp) == 368);
const _: () = assert!(core::mem::offset_of!(RawPvvep07Header, reserved) == 372);

/// Computes exact 508-byte `header_crc32c` over `header[0..68] || header[72..512]` matching
/// `export_pvvep.py::Pvvep07Header.pack`.
#[inline]
#[must_use]
pub fn compute_pvvep07_header_crc32c(header_bytes: &[u8]) -> u32 {
    let prefix = crc32c::crc32c(&header_bytes[0..68]);
    crc32c::crc32c_append(prefix, &header_bytes[72..PVVEP07_HEADER_BYTES])
}

/// Validated frozen `Struct3dTowerV3` hyperparameters extracted from [`RawPvvep07Header`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep07Struct3dConfig {
    pub num_members: usize,
    pub hidden_dim: usize,
    pub msg_dim: usize,
    pub ffn_dim: usize,
    pub j_head_hidden: usize,
    pub global_ctx_bottleneck: usize,
    pub num_layers: usize,
    pub k_neighbors: usize,
    pub partner_k_neighbors: usize,
    pub max_partner_nodes: usize,
    pub node_in_dim: usize,
    pub edge_in_dim: usize,
    pub num_rbf: usize,
    pub max_rel_pos: usize,
    pub ln_eps: f32,
    pub rbf_d_min: f32,
    pub rbf_d_max: f32,
    pub partner_cutoff_angstrom: f32,
    pub payload_offset: usize,
    pub member_stride_bytes: usize,
}

impl Pvvep07Struct3dConfig {
    /// Total per-query edge slots (`k_neighbors + partner_k_neighbors`).
    #[inline]
    #[must_use]
    pub const fn total_k_neighbors(&self) -> usize {
        self.k_neighbors + self.partner_k_neighbors
    }
}

/// Validated `EvoTowerV4` architectural hyperparameters extracted from [`RawPvvep07Header`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep07EvoConfig {
    pub num_members: usize,
    pub hidden_dim: usize,
    pub msg_dim: usize,
    pub ffn_dim: usize,
    pub j_head_hidden: usize,
    pub global_ctx_bottleneck: usize,
    pub num_layers: usize,
    pub k_neighbors: usize,
    pub node_in_dim: usize,
    pub edge_in_dim: usize,
    pub max_rel_pos: usize,
    pub j_low_rank: NonZeroU8,
    pub hopfield_rank: NonZeroU8,
    pub pssm_skip_hidden: usize,
    pub pssm_skip_eps: f32,
    pub pssm_skip_max_scale: f32,
    pub clade_skip_hidden: usize,
    pub clade_skip_max_scale: f32,
    pub boltz_skip_hidden: usize,
    pub boltz_skip_max_scale: f32,
    /// Present (`Some`) iff `PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP` is set (Arm B).
    pub gauss_dca_skip: Option<Pvvep07GaussDcaSkipConfig>,
    pub ctmc_k: f32,
    pub js_shrink_k: f32,
    pub ln_eps: f32,
    pub payload_offset: usize,
    pub member_stride_bytes: usize,
}

/// Shared non-Hopfield `EvoTower` runtime/parser hyperparameters used by both `PVVEP07` and `PVVEP08`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct EvoConfigCore {
    pub hidden_dim: usize,
    pub msg_dim: usize,
    pub ffn_dim: usize,
    pub j_head_hidden: usize,
    pub global_ctx_bottleneck: usize,
    pub num_layers: usize,
    pub node_in_dim: usize,
    pub edge_in_dim: usize,
    pub max_rel_pos: usize,
    pub j_low_rank: NonZeroU8,
    pub pssm_skip_hidden: usize,
    pub pssm_skip_eps: f32,
    pub pssm_skip_max_scale: f32,
    pub clade_skip_hidden: usize,
    pub clade_skip_max_scale: f32,
    pub boltz_skip_hidden: usize,
    pub boltz_skip_max_scale: f32,
    pub gauss_dca_skip: Option<Pvvep07GaussDcaSkipConfig>,
    pub ctmc_k: f32,
    pub ln_eps: f32,
}

impl Pvvep07EvoConfig {
    #[inline]
    pub(super) const fn as_core(self) -> EvoConfigCore {
        EvoConfigCore {
            hidden_dim: self.hidden_dim,
            msg_dim: self.msg_dim,
            ffn_dim: self.ffn_dim,
            j_head_hidden: self.j_head_hidden,
            global_ctx_bottleneck: self.global_ctx_bottleneck,
            num_layers: self.num_layers,
            node_in_dim: self.node_in_dim,
            edge_in_dim: self.edge_in_dim,
            max_rel_pos: self.max_rel_pos,
            j_low_rank: self.j_low_rank,
            pssm_skip_hidden: self.pssm_skip_hidden,
            pssm_skip_eps: self.pssm_skip_eps,
            pssm_skip_max_scale: self.pssm_skip_max_scale,
            clade_skip_hidden: self.clade_skip_hidden,
            clade_skip_max_scale: self.clade_skip_max_scale,
            boltz_skip_hidden: self.boltz_skip_hidden,
            boltz_skip_max_scale: self.boltz_skip_max_scale,
            gauss_dca_skip: self.gauss_dca_skip,
            ctmc_k: self.ctmc_k,
            ln_eps: self.ln_eps,
        }
    }
}

/// Validated Arm B `GaussDCA` pairwise skip hyperparameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep07GaussDcaSkipConfig {
    pub hidden: usize,
    pub max_scale: f32,
}

/// Validated `PVVEP07` hierarchical 3-pillar fusion, targeted AF2/MSA gating, `boltz_wt_gamma0`,
/// and `UnifiedMdi` thermodynamic indel parameters (`INV-V50-FORMAT-1`, `INV-V50-FUSION-3`,
/// `INV-W26-SINGLE-PVVEP07-INDEL-ENGINE-2`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep07FusionConfig {
    pub ensemble_mode: PvvepEnsembleMode,
    pub fusion_weight: f32,
    pub neff_ramp_k: f32,
    pub rms_eps: f32,
    pub rms_min_scale: f32,
    pub fusion_cons_lambda: f32,
    /// Optional inference-time Bayesian WT survival prior (`0.0` = strictly WT-free).
    pub boltz_wt_gamma0: f32,
    /// `UnifiedMdi` Durbin Forward `log_sum_exp` register-shift marginalization policy.
    pub indel_reg_policy: IndelRegisterPolicy,
    /// Max blend weight (`in [0, 1]`) for analytical `prod_gemme` inside the unified MSA pillar.
    pub fusion_gemme_alpha_max: f32,
    /// Depth midpoint `N_eff_mid > 0` for `prod_gemme` gating (`neff / (neff + neff_mid)`).
    pub fusion_gemme_neff_mid: f32,
    /// Gap attenuation exponent `>= 0` (`(1 - gap_frac)^p`; `0.0` disables gap attenuation).
    pub fusion_gemme_gap_power: f32,
    /// Blend weight (`in [0, 1]`) for analytical `Phys ΔΔG` inside the unified 3D pillar.
    pub fusion_phys_ddg_alpha: f32,
    /// MSA information-content gate floor (`in [0, 1]`; `1.0` = neutral/disabled).
    pub fusion_msa_ic_floor: f32,
    /// AF2 non-local packing contact gate scale (`>= 0`; `0.0` = disabled).
    pub fusion_afdb_pack_k: f32,
    /// Pure-3D thermodynamic indel prior weight (`[0.0, 2.0]`, `0.0` = pure neural `UnifiedMdi`) encoded in `[360..364)`.
    pub fusion_indel_phys3d_alpha: f32,
    /// Unsupervised `val_fold_1` `Struct3dTowerV3` Potts likelihood temperature (`(0, 10]`, `0.0` legacy -> `1.0`) at `[364..368)`.
    pub s3d_potts_temp: f32,
    /// Unsupervised `val_fold_1` `EvoTowerV5` Potts likelihood temperature (`(0, 10]`, `0.0` legacy -> `1.0`) at `[368..372)`.
    pub evo_potts_temp: f32,
}

impl Default for Pvvep07FusionConfig {
    fn default() -> Self {
        Self {
            ensemble_mode: PvvepEnsembleMode::MeanPottsParameters,
            fusion_weight: PVVEP07_DEFAULT_FUSION_WEIGHT,
            neff_ramp_k: PVVEP07_DEFAULT_NEFF_RAMP_K,
            rms_eps: PVVEP07_DEFAULT_RMS_EPS,
            rms_min_scale: PVVEP07_DEFAULT_RMS_MIN_SCALE,
            fusion_cons_lambda: PVVEP07_DEFAULT_FUSION_CONS_LAMBDA,
            boltz_wt_gamma0: PVVEP07_DEFAULT_BOLTZ_WT_GAMMA0,
            indel_reg_policy: IndelRegisterPolicy::default(),
            fusion_gemme_alpha_max: PVVEP07_DEFAULT_FUSION_GEMME_ALPHA_MAX,
            fusion_gemme_neff_mid: PVVEP07_DEFAULT_FUSION_GEMME_NEFF_MID,
            fusion_gemme_gap_power: PVVEP07_DEFAULT_FUSION_GEMME_GAP_POWER,
            fusion_phys_ddg_alpha: PVVEP07_DEFAULT_FUSION_PHYS_DDG_ALPHA,
            fusion_msa_ic_floor: PVVEP07_DEFAULT_FUSION_MSA_IC_FLOOR,
            fusion_afdb_pack_k: PVVEP07_DEFAULT_FUSION_AFDB_PACK_K,
            fusion_indel_phys3d_alpha: PVVEP07_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA,
            s3d_potts_temp: PVVEP07_DEFAULT_POTTS_TEMP,
            evo_potts_temp: PVVEP07_DEFAULT_POTTS_TEMP,
        }
    }
}

/// Validated full `PVVEP07` dual-tower model configuration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep07Config {
    pub flags: Pvvep07HeaderFlags,
    pub struct3d: Option<Pvvep07Struct3dConfig>,
    pub evo: Option<Pvvep07EvoConfig>,
    pub fusion: Pvvep07FusionConfig,
}

impl Pvvep07Config {
    #[inline]
    #[must_use]
    pub const fn has_struct3d(&self) -> bool {
        self.struct3d.is_some()
    }

    #[inline]
    #[must_use]
    pub const fn has_evo(&self) -> bool {
        self.evo.is_some()
    }

    #[inline]
    #[must_use]
    pub const fn evo_use_gauss_dca_skip(&self) -> bool {
        self.flags.evo_use_gauss_dca_skip()
    }

    #[inline]
    #[must_use]
    pub const fn num_members_3d(&self) -> usize {
        match self.struct3d {
            Some(c) => c.num_members,
            None => 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn num_members_evo(&self) -> usize {
        match self.evo {
            Some(c) => c.num_members,
            None => 0,
        }
    }
}

/// Unforgeable proof token certifying that a `PVVEP07` byte image passed full fail-closed
/// validation (header CRC-32C, payload CRC-32C, payload SHA-256, 64B tensor offsets, zero tail
/// padding, zero aux heads, and finite `f32` weights).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep07WeightsProof {
    config: Pvvep07Config,
    expected_len: usize,
    header_crc32c: u32,
    payload_crc32c: u32,
    payload_sha256: [u8; 32],
}

impl Pvvep07WeightsProof {
    #[inline]
    #[must_use]
    pub const fn config(&self) -> Pvvep07Config {
        self.config
    }

    #[inline]
    #[must_use]
    pub const fn payload_sha256(&self) -> [u8; 32] {
        self.payload_sha256
    }

    #[inline]
    #[must_use]
    pub const fn expected_len(&self) -> usize {
        self.expected_len
    }
}

/// Unified proof token for opening `PVVEP01`, `PVVEP07`, or zero-OOF `PVVEP08` weight images.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PvvepAnyWeightsProof {
    V1(PvvepWeightsProof),
    V7(Pvvep07WeightsProof),
    V8(Pvvep08WeightsProof),
}

impl PvvepAnyWeightsProof {
    #[inline]
    #[must_use]
    pub const fn payload_sha256(&self) -> [u8; 32] {
        match self {
            Self::V1(p) => p.payload_sha256(),
            Self::V7(p) => p.payload_sha256(),
            Self::V8(p) => p.payload_sha256(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn expected_len(&self) -> usize {
        match self {
            Self::V1(p) => p.expected_len(),
            Self::V7(p) => p.expected_len(),
            Self::V8(p) => p.expected_len(),
        }
    }
}

/// Zero-copy read-only view of one frozen `Struct3dTowerV3` ensemble member inside `PVVEP07`.
#[derive(Clone, Debug)]
pub struct Pvvep07Struct3dMemberView<'a> {
    pub node_proj: PvvepLinearView<'a>,
    pub node_ln: PvvepLayerNormView<'a>,
    pub edge_proj: PvvepLinearView<'a>,
    pub edge_ln: PvvepLayerNormView<'a>,
    pub layers: Vec<PvvepLayerView<'a>>,
    pub out_node_ln: PvvepLayerNormView<'a>,
    pub out_edge_ln: PvvepLayerNormView<'a>,
    pub head_h: PvvepLinearView<'a>,
    pub head_j1: PvvepLinearView<'a>,
    pub head_j2: PvvepLinearView<'a>,
    pub head_indel_hmm: PvvepLinearView<'a>,
    /// Frozen non-negative 3D buried backbone H-bond residual weights `[w_hb_del, w_hb_ins]`
    /// (`RM-184`, `INV-V70-3D-HBOND-INDEL-1`).
    pub indel_hb_weights: &'a [f32],
    pub head_ins_aa: PvvepLinearView<'a>,
}

/// Zero-copy view of `EvoTowerV4` low-rank reciprocal bilinear local Potts coupling head (`r = 8`).
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07LowRankCouplingView<'a> {
    pub rank: NonZeroU8,
    /// Double-centered AA factor matrix `[20, r]` (`20 * r` `f32`).
    pub u_dc: &'a [f32],
    /// `[r*(r+1)/2, j_head_hidden]` symmetric upper-triangle projection (with bias).
    pub head_c_sym: PvvepLinearView<'a>,
    /// `[r*(r-1)/2, j_head_hidden]` skew-symmetric strict upper-triangle projection (no bias).
    pub head_c_anti: Option<PvvepLinearView<'a>>,
}

/// Zero-copy view of `EvoTowerV4` Global Rank-`r_phy` Hopfield/RBM Potts mode (`INV-V40-HOPFIELD-GAUGE-5`).
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07HopfieldHeadView<'a> {
    pub rank: NonZeroU8,
    /// `[20 * r_phy, hidden_dim]` per-site Hopfield factor projection (with bias).
    pub head_hopfield: PvvepLinearView<'a>,
    /// Post-softplus positive mode weights `[r_phy]`.
    pub hopfield_gamma: &'a [f32],
}

/// Zero-copy view of `EvoTowerV4` Discrete-$\Gamma_4$ Heterotachy Reversible CTMC skip (`INV-V40-HETERO-CTMC-4`).
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07HeteroCtmcSkipView<'a> {
    /// Raw `[5]` softmax logits over the 5 phylogenetic identity shells.
    pub pssm_shell_logits: &'a [f32],
    /// `[pssm_skip_hidden, 10]` gate MLP input layer.
    pub gate_fc1: PvvepLinearView<'a>,
    /// `[1, pssm_skip_hidden]` gate MLP output layer.
    pub gate_fc2: PvvepLinearView<'a>,
    /// Row-major orthogonal eigenvectors `V [20, 20]` (`400` `f32`).
    pub ctmc_v: &'a [f32],
    /// Non-positive eigenvalues `lambda [20]` (`20` `f32`).
    pub ctmc_lambda: &'a [f32],
    /// Stationary distribution `pi [20]` (`20` `f32`).
    pub ctmc_pi: &'a [f32],
    /// Unit-mean Yang (1994) 4-category discrete Gamma rates `[4]` (`f32`).
    pub ctmc_gamma_rates: &'a [f32],
    /// Heterotachy time-scale vector `[tau_0, tau_jsd, tau_dh]` (`3` `f32`).
    pub ctmc_tau: &'a [f32],
}

/// Zero-copy view of `EvoTowerV4` signed 10-dim gated clade-jump/depth skip.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07CladeSkipView<'a> {
    /// `[clade_skip_hidden, 10]` gate MLP input layer.
    pub gate_fc1: PvvepLinearView<'a>,
    /// `[2, clade_skip_hidden]` gate MLP output layer (`[g_jump, g_depth]`).
    pub gate_fc2: PvvepLinearView<'a>,
}

/// Zero-copy view of `EvoTowerV4` non-negative 10-dim gated `Boltzmann-LOO (β=4,16) + E_ind` skip.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep07BoltzSkipView<'a> {
    /// `[boltz_skip_hidden, 10]` gate MLP input layer.
    pub gate_fc1: PvvepLinearView<'a>,
    /// `[3, boltz_skip_hidden]` gate MLP output layer (`[g_b4, g_b16, g_eind]`).
    pub gate_fc2: PvvepLinearView<'a>,
}

/// Closed ADT for optional Arm B gated `GaussDCA` pairwise skip (`INV-V40-WIRE-CLEANBREAK-1`).
#[derive(Copy, Clone, Debug)]
pub enum Pvvep07GaussDcaSkipView<'a> {
    /// Arm A: no `GaussDCA` pairwise residual skip weights stored.
    Absent,
    /// Arm B: 10-dim site-gated James–Stein shrunk analytical `J_Gauss` residual skip.
    Enabled {
        /// `[gauss_dca_skip_hidden, 10]` gate MLP input layer.
        gate_fc1: PvvepLinearView<'a>,
        /// `[1, gauss_dca_skip_hidden]` gate MLP output layer.
        gate_fc2: PvvepLinearView<'a>,
    },
}

/// Zero-copy read-only view of one `PVVEP07` `EvoTowerV4` ensemble member.
#[derive(Clone, Debug)]
pub struct Pvvep07EvoMemberView<'a> {
    pub node_proj: PvvepLinearView<'a>,
    pub node_ln: PvvepLayerNormView<'a>,
    pub edge_proj: PvvepLinearView<'a>,
    pub edge_ln: PvvepLayerNormView<'a>,
    pub layers: Vec<PvvepLayerView<'a>>,
    pub out_node_ln: PvvepLayerNormView<'a>,
    pub out_edge_ln: PvvepLayerNormView<'a>,
    pub head_h: PvvepLinearView<'a>,
    pub head_j1: PvvepLinearView<'a>,
    pub coupling_head: Pvvep07LowRankCouplingView<'a>,
    pub hopfield_head: Pvvep07HopfieldHeadView<'a>,
    pub head_indel_hmm: PvvepLinearView<'a>,
    pub head_ins_aa: PvvepLinearView<'a>,
    pub hetero_ctmc_skip: Pvvep07HeteroCtmcSkipView<'a>,
    pub clade_skip: Pvvep07CladeSkipView<'a>,
    pub boltz_skip: Pvvep07BoltzSkipView<'a>,
    pub gauss_dca_skip: Pvvep07GaussDcaSkipView<'a>,
}

/// Borrowed non-Hopfield `EvoTower` member view shared by `PVVEP07` and `PVVEP08` kernels.
#[derive(Copy, Clone, Debug)]
pub(super) struct EvoMemberCoreRef<'a> {
    pub node_proj: PvvepLinearView<'a>,
    pub node_ln: PvvepLayerNormView<'a>,
    pub edge_proj: PvvepLinearView<'a>,
    pub edge_ln: PvvepLayerNormView<'a>,
    pub out_node_ln: PvvepLayerNormView<'a>,
    pub out_edge_ln: PvvepLayerNormView<'a>,
    pub head_h: PvvepLinearView<'a>,
    pub head_j1: PvvepLinearView<'a>,
    pub coupling_head: Pvvep07LowRankCouplingView<'a>,
    pub hetero_ctmc_skip: Pvvep07HeteroCtmcSkipView<'a>,
    pub clade_skip: Pvvep07CladeSkipView<'a>,
    pub boltz_skip: Pvvep07BoltzSkipView<'a>,
    pub gauss_dca_skip: Pvvep07GaussDcaSkipView<'a>,
}

impl<'a> Pvvep07EvoMemberView<'a> {
    #[inline]
    pub(super) const fn as_core_ref(&self) -> EvoMemberCoreRef<'a> {
        EvoMemberCoreRef {
            node_proj: self.node_proj,
            node_ln: self.node_ln,
            edge_proj: self.edge_proj,
            edge_ln: self.edge_ln,
            out_node_ln: self.out_node_ln,
            out_edge_ln: self.out_edge_ln,
            head_h: self.head_h,
            head_j1: self.head_j1,
            coupling_head: self.coupling_head,
            hetero_ctmc_skip: self.hetero_ctmc_skip,
            clade_skip: self.clade_skip,
            boltz_skip: self.boltz_skip,
            gauss_dca_skip: self.gauss_dca_skip,
        }
    }
}

/// Parsed `EvoTower` member view with optional Global Hopfield head (used by both `PVVEP07` and `PVVEP08`).
#[derive(Clone, Debug)]
pub(super) struct ParsedEvoMember<'a> {
    pub node_proj: PvvepLinearView<'a>,
    pub node_ln: PvvepLayerNormView<'a>,
    pub edge_proj: PvvepLinearView<'a>,
    pub edge_ln: PvvepLayerNormView<'a>,
    pub layers: Vec<PvvepLayerView<'a>>,
    pub out_node_ln: PvvepLayerNormView<'a>,
    pub out_edge_ln: PvvepLayerNormView<'a>,
    pub head_h: PvvepLinearView<'a>,
    pub head_j1: PvvepLinearView<'a>,
    pub coupling_head: Pvvep07LowRankCouplingView<'a>,
    pub hopfield_head: Option<Pvvep07HopfieldHeadView<'a>>,
    pub head_indel_hmm: PvvepLinearView<'a>,
    pub head_ins_aa: PvvepLinearView<'a>,
    pub hetero_ctmc_skip: Pvvep07HeteroCtmcSkipView<'a>,
    pub clade_skip: Pvvep07CladeSkipView<'a>,
    pub boltz_skip: Pvvep07BoltzSkipView<'a>,
    pub gauss_dca_skip: Pvvep07GaussDcaSkipView<'a>,
}

/// Zero-copy view over a validated 64-byte-aligned `PVVEP07` dual-tower weight image.
#[derive(Clone, Debug)]
pub struct Pvvep07WeightsView<'a> {
    config: Pvvep07Config,
    struct3d_members: [Option<Pvvep07Struct3dMemberView<'a>>; PVVEP07_MAX_MEMBERS],
    evo_members: [Option<Pvvep07EvoMemberView<'a>>; PVVEP07_MAX_MEMBERS],
}

impl<'a> Pvvep07WeightsView<'a> {
    /// Runs full fail-closed validation and borrows a zero-copy `PVVEP07` view.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PvvepError> {
        let proof = validate_pvvep07_bytes(bytes)?;
        Self::from_validated_bytes(bytes, proof)
    }

    /// Strict `< 1 µs` zero-copy view constructor using a previously validated
    /// [`Pvvep07WeightsProof`] without re-hashing the multi-megabyte payload.
    pub fn from_validated_bytes(
        bytes: &'a [u8],
        proof: Pvvep07WeightsProof,
    ) -> Result<Self, PvvepError> {
        check_64b_ptr_alignment(bytes)?;
        if bytes.len() != proof.expected_len || bytes.len() < PVVEP07_HEADER_BYTES {
            return Err(PvvepError::ProofMismatch(
                "PVVEP07 buffer length differs from proof",
            ));
        }
        let raw_hdr = cast_v5_header_ref(bytes)?;
        if raw_hdr.magic != PVVEP07_MAGIC
            || raw_hdr.header_crc32c != proof.header_crc32c
            || raw_hdr.payload_crc32c != proof.payload_crc32c
            || raw_hdr.payload_sha256 != proof.payload_sha256
        {
            return Err(PvvepError::ProofMismatch(
                "PVVEP07 header magic/checksums differ from validated proof",
            ));
        }

        let cfg = proof.config;
        let mut struct3d_members: [Option<Pvvep07Struct3dMemberView<'a>>; PVVEP07_MAX_MEMBERS] =
            core::array::from_fn(|_| None);
        if let Some(s3d_cfg) = cfg.struct3d {
            for (m_idx, slot) in struct3d_members
                .iter_mut()
                .enumerate()
                .take(s3d_cfg.num_members)
            {
                let base = s3d_cfg
                    .payload_offset
                    .checked_add(
                        m_idx
                            .checked_mul(s3d_cfg.member_stride_bytes)
                            .ok_or(PvvepError::InvalidDimensions("s3d member offset overflow"))?,
                    )
                    .ok_or(PvvepError::InvalidDimensions("s3d member offset overflow"))?;
                let slice = &bytes[base..base + s3d_cfg.member_stride_bytes];
                *slot = Some(parse_s3d_member(slice, m_idx, false, s3d_cfg)?);
            }
        }

        let mut evo_members: [Option<Pvvep07EvoMemberView<'a>>; PVVEP07_MAX_MEMBERS] =
            core::array::from_fn(|_| None);
        if let Some(evo_cfg) = cfg.evo {
            for (m_idx, slot) in evo_members.iter_mut().enumerate().take(evo_cfg.num_members) {
                let base = evo_cfg
                    .payload_offset
                    .checked_add(
                        m_idx
                            .checked_mul(evo_cfg.member_stride_bytes)
                            .ok_or(PvvepError::InvalidDimensions("evo member offset overflow"))?,
                    )
                    .ok_or(PvvepError::InvalidDimensions("evo member offset overflow"))?;
                let slice = &bytes[base..base + evo_cfg.member_stride_bytes];
                *slot = Some(parse_evo_v4_member(slice, m_idx, false, evo_cfg)?);
            }
        }

        Ok(Self {
            config: cfg,
            struct3d_members,
            evo_members,
        })
    }

    #[inline]
    #[must_use]
    pub const fn config(&self) -> Pvvep07Config {
        self.config
    }

    #[inline]
    #[must_use]
    pub const fn num_members_3d(&self) -> usize {
        self.config.num_members_3d()
    }

    #[inline]
    #[must_use]
    pub const fn num_members_evo(&self) -> usize {
        self.config.num_members_evo()
    }

    #[inline]
    #[must_use]
    pub fn struct3d_member(&self, idx: usize) -> Option<&Pvvep07Struct3dMemberView<'a>> {
        if idx < self.num_members_3d() {
            self.struct3d_members[idx].as_ref()
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub fn evo_member(&self, idx: usize) -> Option<&Pvvep07EvoMemberView<'a>> {
        if idx < self.num_members_evo() {
            self.evo_members[idx].as_ref()
        } else {
            None
        }
    }
}

/// Unified zero-copy weight view over a `PVVEP01`, `PVVEP07`, or `PVVEP08` image.
#[derive(Clone, Debug)]
pub enum PvvepAnyWeightsView<'a> {
    V1(Box<PvvepWeightsView<'a>>),
    V7(Box<Pvvep07WeightsView<'a>>),
    V8(Box<Pvvep08WeightsView<'a>>),
}

impl<'a> PvvepAnyWeightsView<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PvvepError> {
        let proof = validate_pvvep_any_bytes(bytes)?;
        Self::from_validated_bytes(bytes, proof)
    }

    pub fn from_validated_bytes(
        bytes: &'a [u8],
        proof: PvvepAnyWeightsProof,
    ) -> Result<Self, PvvepError> {
        match proof {
            PvvepAnyWeightsProof::V1(p) => {
                PvvepWeightsView::from_validated_bytes(bytes, p).map(|v| Self::V1(Box::new(v)))
            }
            PvvepAnyWeightsProof::V7(p) => {
                Pvvep07WeightsView::from_validated_bytes(bytes, p).map(|v| Self::V7(Box::new(v)))
            }
            PvvepAnyWeightsProof::V8(p) => {
                Pvvep08WeightsView::from_validated_bytes(bytes, p).map(|v| Self::V8(Box::new(v)))
            }
        }
    }
}

#[inline]
fn cast_v5_header_ref(bytes: &[u8]) -> Result<&RawPvvep07Header, PvvepError> {
    bytemuck::try_from_bytes::<RawPvvep07Header>(&bytes[..PVVEP07_HEADER_BYTES]).map_err(|_| {
        PvvepError::UnalignedBuffer {
            addr: bytes.as_ptr() as usize,
            required_align: PVVEP07_ALIGN,
        }
    })
}

pub(super) fn add_tensor_bytes(acc: u64, numel: u64) -> Result<u64, PvvepError> {
    let raw = numel
        .checked_mul(4)
        .ok_or(PvvepError::InvalidDimensions("tensor bytes overflow"))?;
    let aligned = align64_u64(raw).ok_or(PvvepError::InvalidDimensions("align64 overflow"))?;
    acc.checked_add(aligned)
        .ok_or(PvvepError::InvalidDimensions("member stride overflow"))
}

pub(super) fn add_linear_bytes(
    acc: u64,
    out_d: u64,
    in_d: u64,
    has_bias: bool,
) -> Result<u64, PvvepError> {
    let w = out_d
        .checked_mul(in_d)
        .ok_or(PvvepError::InvalidDimensions("linear weight overflow"))?;
    let acc = add_tensor_bytes(acc, w)?;
    if has_bias {
        add_tensor_bytes(acc, out_d)
    } else {
        Ok(acc)
    }
}

fn add_ln_bytes(acc: u64, width: u64) -> Result<u64, PvvepError> {
    let acc = add_tensor_bytes(acc, width)?;
    add_tensor_bytes(acc, width)
}

#[derive(Copy, Clone)]
pub(super) struct BackboneDimsU64 {
    pub d: u64,
    pub m: u64,
    pub ffn: u64,
    pub jh: u64,
    pub gb: u64,
    pub num_layers: u32,
    pub node_in: u64,
    pub edge_in: u64,
}

pub(super) fn compute_mpnn_backbone_bytes_u64(dims: BackboneDimsU64) -> Result<u64, PvvepError> {
    let mut total = 0u64;
    total = add_linear_bytes(total, dims.d, dims.node_in, true)?;
    total = add_ln_bytes(total, dims.d)?;
    total = add_linear_bytes(total, dims.d, dims.edge_in, true)?;
    total = add_ln_bytes(total, dims.d)?;

    let two_d = dims
        .d
        .checked_mul(2)
        .ok_or(PvvepError::InvalidDimensions("2*d overflow"))?;
    for _ in 0..dims.num_layers {
        total = add_ln_bytes(total, dims.d)?;
        total = add_ln_bytes(total, dims.d)?;
        total = add_linear_bytes(total, dims.m, dims.d, true)?;
        total = add_linear_bytes(total, dims.m, dims.d, false)?;
        total = add_linear_bytes(total, dims.m, dims.d, false)?;
        total = add_linear_bytes(total, dims.m, dims.m, true)?;
        total = add_linear_bytes(total, dims.d, dims.m, true)?;
        total = add_linear_bytes(total, dims.d, dims.m, true)?;
        total = add_linear_bytes(total, dims.gb, two_d, true)?;
        total = add_ln_bytes(total, dims.gb)?;
        total = add_linear_bytes(total, two_d, dims.gb, true)?;
        total = add_ln_bytes(total, dims.d)?;
        total = add_linear_bytes(total, dims.ffn, dims.d, true)?;
        total = add_linear_bytes(total, dims.d, dims.ffn, true)?;
        total = add_ln_bytes(total, dims.d)?;
        total = add_linear_bytes(total, dims.m, dims.d, true)?;
        total = add_linear_bytes(total, dims.m, dims.d, false)?;
        total = add_linear_bytes(total, dims.m, dims.d, false)?;
        total = add_linear_bytes(total, dims.d, dims.m, true)?;
    }

    total = add_ln_bytes(total, dims.d)?;
    total = add_ln_bytes(total, dims.d)?;
    total = add_linear_bytes(total, NUM_AA_CHANNELS as u64, dims.d, true)?;
    total = add_linear_bytes(total, dims.jh, dims.d, true)?;
    Ok(total)
}

/// Computes exact 64B-aligned byte stride for one frozen `Struct3dTowerV3` member inside `PVVEP07`.
pub fn compute_pvvep07_struct3d_member_stride_u64(
    hdr: &RawPvvep07Header,
) -> Result<u64, PvvepError> {
    let dims = BackboneDimsU64 {
        d: u64::from(hdr.s3d_hidden_dim),
        m: u64::from(hdr.s3d_msg_dim),
        ffn: u64::from(hdr.s3d_ffn_dim),
        jh: u64::from(hdr.s3d_j_head_hidden),
        gb: u64::from(hdr.s3d_global_ctx_bottleneck),
        num_layers: hdr.s3d_num_layers,
        node_in: u64::from(hdr.s3d_node_in_dim),
        edge_in: u64::from(hdr.s3d_edge_in_dim),
    };
    let aa = NUM_AA_CHANNELS as u64;
    let ind_hmm = PVVEP07_NUM_INDEL_HMM_CHANNELS as u64;
    let mut total = compute_mpnn_backbone_bytes_u64(dims)?;
    total = add_linear_bytes(total, aa * aa, dims.jh, true)?;
    total = add_linear_bytes(total, ind_hmm, dims.d, true)?;
    total = add_tensor_bytes(total, PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS as u64)?;
    total = add_linear_bytes(total, aa, dims.d, true)?;
    Ok(total)
}

/// Computes exact 64B-aligned byte stride for one `EvoTowerV4` member inside `PVVEP07`
/// (matches `export_pvvep.py::_tensor_specs_for_pvvep07_evo` byte-for-byte).
pub fn compute_pvvep07_evo_member_stride_u64(
    hdr: &RawPvvep07Header,
    use_gauss_dca_skip: bool,
) -> Result<u64, PvvepError> {
    let dims = BackboneDimsU64 {
        d: u64::from(hdr.evo_hidden_dim),
        m: u64::from(hdr.evo_msg_dim),
        ffn: u64::from(hdr.evo_ffn_dim),
        jh: u64::from(hdr.evo_j_head_hidden),
        gb: u64::from(hdr.evo_global_ctx_bottleneck),
        num_layers: hdr.evo_num_layers,
        node_in: u64::from(hdr.evo_node_in_dim),
        edge_in: u64::from(hdr.evo_edge_in_dim),
    };
    let aa = NUM_AA_CHANNELS as u64;
    let ind_hmm = PVVEP07_NUM_INDEL_HMM_CHANNELS as u64;
    let gate_in = PVVEP07_EVO_SKIP_GATE_IN_DIM as u64;

    let r = u64::from(hdr.evo_j_low_rank);
    let r_phy = u64::from(hdr.evo_hopfield_rank);
    let sym_r = r * (r + 1) / 2;
    let anti_r = r * (r - 1) / 2;

    let mut total = compute_mpnn_backbone_bytes_u64(dims)?;

    // Low-rank r=8 local bilinear Potts
    total = add_tensor_bytes(total, aa * r)?;
    total = add_linear_bytes(total, sym_r, dims.jh, true)?;
    if anti_r > 0 {
        total = add_linear_bytes(total, anti_r, dims.jh, false)?;
    }

    // Global Rank-8 Hopfield / RBM mode
    total = add_linear_bytes(total, aa * r_phy, dims.d, true)?;
    total = add_tensor_bytes(total, r_phy)?;

    // Indel heads
    total = add_linear_bytes(total, ind_hmm, dims.d, true)?;
    total = add_linear_bytes(total, aa, dims.d, true)?;

    // 1. Discrete-Gamma4 Heterotachy Reversible CTMC skip
    let pssm_h = u64::from(hdr.evo_pssm_skip_hidden);
    total = add_tensor_bytes(total, NUM_PHYLO_SHELLS_V4 as u64)?;
    total = add_linear_bytes(total, pssm_h, gate_in, true)?;
    total = add_linear_bytes(total, 1, pssm_h, true)?;
    total = add_tensor_bytes(total, aa * aa)?; // ctmc_v
    total = add_tensor_bytes(total, aa)?; // ctmc_lambda
    total = add_tensor_bytes(total, aa)?; // ctmc_pi
    total = add_tensor_bytes(total, PVVEP07_EVO_CTMC_NUM_GAMMA_RATES as u64)?; // ctmc_gamma_rates
    total = add_tensor_bytes(total, 3)?; // ctmc_tau

    // 2. Clade skip
    let clade_h = u64::from(hdr.evo_clade_skip_hidden);
    total = add_linear_bytes(total, clade_h, gate_in, true)?;
    total = add_linear_bytes(total, 2, clade_h, true)?;

    // 3. Boltzmann-LOO + E_ind skip
    let boltz_h = u64::from(hdr.evo_boltz_skip_hidden);
    total = add_linear_bytes(total, boltz_h, gate_in, true)?;
    total = add_linear_bytes(total, 3, boltz_h, true)?;

    // 4. Optional Arm B GaussDCA pairwise skip
    if use_gauss_dca_skip {
        let gdca_h = u64::from(hdr.evo_gauss_dca_skip_hidden);
        total = add_linear_bytes(total, gdca_h, gate_in, true)?;
        total = add_linear_bytes(total, 1, gdca_h, true)?;
    }

    Ok(total)
}

pub(super) fn check_u32_range(
    val: u32,
    lo: usize,
    hi: usize,
    label: &'static str,
) -> Result<usize, PvvepError> {
    let v = usize::try_from(val).map_err(|_| PvvepError::InvalidDimensions(label))?;
    if !(lo..=hi).contains(&v) {
        return Err(PvvepError::InvalidDimensions(label));
    }
    Ok(v)
}

pub(super) fn check_blis_5(
    dims: [u32; 5],
    label: &'static str,
) -> Result<(usize, usize, usize, usize, usize), PvvepError> {
    Ok((
        check_blis_dim(dims[0], label)?,
        check_blis_dim(dims[1], label)?,
        check_blis_dim(dims[2], label)?,
        check_blis_dim(dims[3], label)?,
        check_blis_dim(dims[4], label)?,
    ))
}

fn validate_s3d_floats_and_stride(hdr: &RawPvvep07Header) -> Result<(usize, usize), PvvepError> {
    if !(hdr.s3d_ln_eps.is_finite()
        && hdr.s3d_ln_eps > 0.0
        && hdr.s3d_rbf_d_min.is_finite()
        && hdr.s3d_rbf_d_max.is_finite()
        && hdr.s3d_rbf_d_max > hdr.s3d_rbf_d_min
        && hdr.s3d_partner_cutoff_angstrom.is_finite()
        && hdr.s3d_partner_cutoff_angstrom > 0.0)
    {
        return Err(PvvepError::InvalidDimensions(
            "invalid s3d float hyperparameters",
        ));
    }
    let expected_stride = compute_pvvep07_struct3d_member_stride_u64(hdr)?;
    if hdr.s3d_member_stride_bytes != expected_stride
        || !hdr
            .s3d_member_stride_bytes
            .is_multiple_of(PVVEP07_ALIGN as u64)
        || hdr.s3d_payload_offset != PVVEP07_HEADER_BYTES as u64
    {
        return Err(PvvepError::InvalidDimensions(
            "s3d_payload_offset or s3d_member_stride_bytes mismatch",
        ));
    }
    let payload_offset = usize::try_from(hdr.s3d_payload_offset)
        .map_err(|_| PvvepError::InvalidDimensions("s3d_payload_offset exceeds usize"))?;
    let member_stride_bytes = usize::try_from(expected_stride)
        .map_err(|_| PvvepError::InvalidDimensions("s3d_member_stride_bytes exceeds usize"))?;
    Ok((payload_offset, member_stride_bytes))
}

fn validate_s3d_header_block(hdr: &RawPvvep07Header) -> Result<Pvvep07Struct3dConfig, PvvepError> {
    let num_members =
        check_u32_range(hdr.num_members_3d, 1, PVVEP07_MAX_MEMBERS, "num_members_3d")?;
    let (hidden_dim, msg_dim, ffn_dim, j_head_hidden, global_ctx_bottleneck) = check_blis_5(
        [
            hdr.s3d_hidden_dim,
            hdr.s3d_msg_dim,
            hdr.s3d_ffn_dim,
            hdr.s3d_j_head_hidden,
            hdr.s3d_global_ctx_bottleneck,
        ],
        "s3d BLIS dim must be % 16 in 16..=4096",
    )?;
    let num_layers = check_u32_range(hdr.s3d_num_layers, 1, PVVEP_MAX_LAYERS, "s3d_num_layers")?;
    let k_neighbors = check_u32_range(
        hdr.s3d_k_neighbors,
        4,
        PVVEP_MAX_K_NEIGHBORS,
        "s3d_k_neighbors",
    )?;
    let partner_k_neighbors = check_u32_range(
        hdr.s3d_partner_k_neighbors,
        0,
        PVVEP07_MAX_PARTNER_K_NEIGHBORS,
        "s3d_partner_k_neighbors",
    )?;
    let max_partner_nodes = check_u32_range(
        hdr.s3d_max_partner_nodes,
        0,
        PVVEP07_MAX_PARTNER_RESIDUES,
        "s3d_max_partner_nodes",
    )?;
    let num_rbf = check_u32_range(hdr.s3d_num_rbf, 4, PVVEP_MAX_NUM_RBF, "s3d_num_rbf")?;
    let max_rel_pos = check_u32_range(
        hdr.s3d_max_rel_pos,
        4,
        PVVEP_MAX_MAX_REL_POS,
        "s3d_max_rel_pos",
    )?;
    let node_in_dim = check_u32_range(
        hdr.s3d_node_in_dim,
        PVVEP07_STRUCT3D_NODE_IN_DIM,
        PVVEP07_STRUCT3D_NODE_IN_DIM,
        "s3d_node_in_dim != 80",
    )?;
    let exp_edge = compute_pvvep07_struct3d_edge_in_dim(num_rbf, max_rel_pos);
    let edge_in_dim = check_u32_range(
        hdr.s3d_edge_in_dim,
        exp_edge,
        exp_edge,
        "s3d_edge_in_dim mismatch",
    )?;
    let _ = check_u32_range(
        hdr.s3d_num_indel_hmm_channels,
        PVVEP07_NUM_INDEL_HMM_CHANNELS,
        PVVEP07_NUM_INDEL_HMM_CHANNELS,
        "s3d_num_indel_hmm_channels != 4",
    )?;
    let (payload_offset, member_stride_bytes) = validate_s3d_floats_and_stride(hdr)?;

    Ok(Pvvep07Struct3dConfig {
        num_members,
        hidden_dim,
        msg_dim,
        ffn_dim,
        j_head_hidden,
        global_ctx_bottleneck,
        num_layers,
        k_neighbors,
        partner_k_neighbors,
        max_partner_nodes,
        node_in_dim,
        edge_in_dim,
        num_rbf,
        max_rel_pos,
        ln_eps: hdr.s3d_ln_eps,
        rbf_d_min: hdr.s3d_rbf_d_min,
        rbf_d_max: hdr.s3d_rbf_d_max,
        partner_cutoff_angstrom: hdr.s3d_partner_cutoff_angstrom,
        payload_offset,
        member_stride_bytes,
    })
}

fn validate_evo_v4_skips_and_floats(
    hdr: &RawPvvep07Header,
    use_gauss_dca_skip: bool,
) -> Result<(usize, usize, usize, Option<Pvvep07GaussDcaSkipConfig>), PvvepError> {
    let pssm_skip_hidden = check_u32_range(
        hdr.evo_pssm_skip_hidden,
        1,
        PVVEP07_MAX_SKIP_HIDDEN,
        "evo_pssm_skip_hidden",
    )?;
    let clade_skip_hidden = check_u32_range(
        hdr.evo_clade_skip_hidden,
        1,
        PVVEP07_MAX_SKIP_HIDDEN,
        "evo_clade_skip_hidden",
    )?;
    let boltz_skip_hidden = check_u32_range(
        hdr.evo_boltz_skip_hidden,
        1,
        PVVEP07_MAX_SKIP_HIDDEN,
        "evo_boltz_skip_hidden",
    )?;

    if !(hdr.evo_ln_eps.is_finite()
        && hdr.evo_ln_eps > 0.0
        && hdr.evo_pssm_skip_eps.is_finite()
        && hdr.evo_pssm_skip_eps > 0.0
        && hdr.evo_pssm_skip_max_scale.is_finite()
        && hdr.evo_pssm_skip_max_scale > 0.0
        && hdr.evo_clade_skip_max_scale.is_finite()
        && hdr.evo_clade_skip_max_scale > 0.0
        && hdr.evo_boltz_skip_max_scale.is_finite()
        && hdr.evo_boltz_skip_max_scale > 0.0
        && hdr.evo_ctmc_k.is_finite()
        && hdr.evo_ctmc_k > 0.0
        && hdr.evo_js_shrink_k.is_finite()
        && hdr.evo_js_shrink_k > 0.0)
    {
        return Err(PvvepError::InvalidDimensions(
            "invalid evo v4 float hyperparameters",
        ));
    }

    let gauss_dca_skip = if use_gauss_dca_skip {
        let hidden = check_u32_range(
            hdr.evo_gauss_dca_skip_hidden,
            1,
            PVVEP07_MAX_SKIP_HIDDEN,
            "evo_gauss_dca_skip_hidden",
        )?;
        if !hdr.evo_gauss_dca_skip_max_scale.is_finite() || hdr.evo_gauss_dca_skip_max_scale <= 0.0
        {
            return Err(PvvepError::InvalidDimensions(
                "evo_gauss_dca_skip_max_scale must be finite > 0 when EVO_USE_GAUSS_DCA_SKIP is set",
            ));
        }
        Some(Pvvep07GaussDcaSkipConfig {
            hidden,
            max_scale: hdr.evo_gauss_dca_skip_max_scale,
        })
    } else {
        if hdr.evo_gauss_dca_skip_hidden != 0 || hdr.evo_gauss_dca_skip_max_scale.to_bits() != 0u32
        {
            return Err(PvvepError::InvalidDimensions(
                "evo_gauss_dca_skip fields must be 0 when EVO_USE_GAUSS_DCA_SKIP is unset",
            ));
        }
        None
    };

    Ok((
        pssm_skip_hidden,
        clade_skip_hidden,
        boltz_skip_hidden,
        gauss_dca_skip,
    ))
}

fn validate_evo_v4_ranks_and_stride(
    hdr: &RawPvvep07Header,
    expected_evo_offset_u64: u64,
    use_gauss_dca_skip: bool,
) -> Result<(NonZeroU8, NonZeroU8, usize, usize), PvvepError> {
    let j_r = check_u32_range(hdr.evo_j_low_rank, 1, NUM_AA_CHANNELS, "evo_j_low_rank")?;
    let hop_r = check_u32_range(
        hdr.evo_hopfield_rank,
        1,
        PVVEP07_MAX_HOPFIELD_RANK,
        "evo_hopfield_rank",
    )?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "j_r <= 20 and hop_r <= 64 validated immediately above"
    )]
    let j_low_rank =
        NonZeroU8::new(j_r as u8).ok_or(PvvepError::InvalidDimensions("evo_j_low_rank == 0"))?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "hop_r <= 64 validated immediately above"
    )]
    let hopfield_rank = NonZeroU8::new(hop_r as u8)
        .ok_or(PvvepError::InvalidDimensions("evo_hopfield_rank == 0"))?;

    let expected_stride = compute_pvvep07_evo_member_stride_u64(hdr, use_gauss_dca_skip)?;
    if hdr.evo_member_stride_bytes != expected_stride
        || !hdr
            .evo_member_stride_bytes
            .is_multiple_of(PVVEP07_ALIGN as u64)
        || hdr.evo_payload_offset != expected_evo_offset_u64
        || !hdr.evo_payload_offset.is_multiple_of(PVVEP07_ALIGN as u64)
    {
        return Err(PvvepError::InvalidDimensions(
            "evo_payload_offset or evo_member_stride_bytes mismatch",
        ));
    }
    let payload_offset = usize::try_from(hdr.evo_payload_offset)
        .map_err(|_| PvvepError::InvalidDimensions("evo_payload_offset exceeds usize"))?;
    let member_stride_bytes = usize::try_from(expected_stride)
        .map_err(|_| PvvepError::InvalidDimensions("evo_member_stride_bytes exceeds usize"))?;
    Ok((
        j_low_rank,
        hopfield_rank,
        payload_offset,
        member_stride_bytes,
    ))
}

fn validate_evo_v4_header_block(
    hdr: &RawPvvep07Header,
    expected_evo_offset_u64: u64,
    use_gauss_dca_skip: bool,
) -> Result<Pvvep07EvoConfig, PvvepError> {
    let num_members = check_u32_range(
        hdr.num_members_evo,
        1,
        PVVEP07_MAX_MEMBERS,
        "num_members_evo",
    )?;
    let (hidden_dim, msg_dim, ffn_dim, j_head_hidden, global_ctx_bottleneck) = check_blis_5(
        [
            hdr.evo_hidden_dim,
            hdr.evo_msg_dim,
            hdr.evo_ffn_dim,
            hdr.evo_j_head_hidden,
            hdr.evo_global_ctx_bottleneck,
        ],
        "evo BLIS dim must be % 16 in 16..=4096",
    )?;
    let num_layers = check_u32_range(hdr.evo_num_layers, 1, PVVEP_MAX_LAYERS, "evo_num_layers")?;
    let k_neighbors = check_u32_range(
        hdr.evo_k_neighbors,
        4,
        PVVEP_MAX_K_NEIGHBORS,
        "evo_k_neighbors",
    )?;
    let max_rel_pos = check_u32_range(
        hdr.evo_max_rel_pos,
        4,
        PVVEP_MAX_MAX_REL_POS,
        "evo_max_rel_pos",
    )?;
    let node_in_dim = check_u32_range(
        hdr.evo_node_in_dim,
        PVVEP07_EVO_NODE_IN_DIM,
        PVVEP07_EVO_NODE_IN_DIM,
        "evo_node_in_dim != 238",
    )?;
    let exp_edge = compute_pvvep07_evo_edge_in_dim(max_rel_pos);
    let edge_in_dim = check_u32_range(
        hdr.evo_edge_in_dim,
        exp_edge,
        exp_edge,
        "evo_edge_in_dim mismatch",
    )?;
    let (j_low_rank, hopfield_rank, payload_offset, member_stride_bytes) =
        validate_evo_v4_ranks_and_stride(hdr, expected_evo_offset_u64, use_gauss_dca_skip)?;
    let (pssm_skip_hidden, clade_skip_hidden, boltz_skip_hidden, gauss_dca_skip) =
        validate_evo_v4_skips_and_floats(hdr, use_gauss_dca_skip)?;

    Ok(Pvvep07EvoConfig {
        num_members,
        hidden_dim,
        msg_dim,
        ffn_dim,
        j_head_hidden,
        global_ctx_bottleneck,
        num_layers,
        k_neighbors,
        node_in_dim,
        edge_in_dim,
        max_rel_pos,
        j_low_rank,
        hopfield_rank,
        pssm_skip_hidden,
        pssm_skip_eps: hdr.evo_pssm_skip_eps,
        pssm_skip_max_scale: hdr.evo_pssm_skip_max_scale,
        clade_skip_hidden,
        clade_skip_max_scale: hdr.evo_clade_skip_max_scale,
        boltz_skip_hidden,
        boltz_skip_max_scale: hdr.evo_boltz_skip_max_scale,
        gauss_dca_skip,
        ctmc_k: hdr.evo_ctmc_k,
        js_shrink_k: hdr.evo_js_shrink_k,
        ln_eps: hdr.evo_ln_eps,
        payload_offset,
        member_stride_bytes,
    })
}

fn v5_fusion_floats_valid(hdr: &RawPvvep07Header) -> bool {
    hdr.fusion_weight.is_finite()
        && hdr.fusion_weight >= 0.0
        && hdr.neff_ramp_k.is_finite()
        && hdr.neff_ramp_k > 0.0
        && hdr.rms_eps.is_finite()
        && hdr.rms_eps > 0.0
        && hdr.rms_min_scale.is_finite()
        && hdr.rms_min_scale > 0.0
        && hdr.fusion_cons_lambda.is_finite()
        && (0.0_f32..=1.0_f32).contains(&hdr.fusion_cons_lambda)
        && hdr.boltz_wt_gamma0.is_finite()
        && hdr.boltz_wt_gamma0 >= 0.0
        && hdr.indel_reg_beta.is_finite()
        && hdr.indel_reg_beta > 0.0
        && hdr.fusion_gemme_alpha_max.is_finite()
        && (0.0_f32..=1.0_f32).contains(&hdr.fusion_gemme_alpha_max)
        && hdr.fusion_gemme_neff_mid.is_finite()
        && hdr.fusion_gemme_neff_mid > 0.0
        && hdr.fusion_gemme_gap_power.is_finite()
        && hdr.fusion_gemme_gap_power >= 0.0
        && hdr.fusion_phys_ddg_alpha.is_finite()
        && (0.0_f32..=1.0_f32).contains(&hdr.fusion_phys_ddg_alpha)
        && hdr.fusion_msa_ic_floor.is_finite()
        && (0.0_f32..=1.0_f32).contains(&hdr.fusion_msa_ic_floor)
        && hdr.fusion_afdb_pack_k.is_finite()
        && hdr.fusion_afdb_pack_k >= 0.0
        && hdr.fusion_indel_phys3d_alpha.is_finite()
        && (0.0_f32..=2.0_f32).contains(&hdr.fusion_indel_phys3d_alpha)
        && hdr.s3d_potts_temp.is_finite()
        && (0.0_f32..=PVVEP07_MAX_POTTS_TEMP).contains(&hdr.s3d_potts_temp)
        && hdr.evo_potts_temp.is_finite()
        && (0.0_f32..=PVVEP07_MAX_POTTS_TEMP).contains(&hdr.evo_potts_temp)
}

fn validate_v5_header_meta(
    hdr: &RawPvvep07Header,
) -> Result<(Pvvep07HeaderFlags, Pvvep07FusionConfig), PvvepError> {
    if hdr.magic != PVVEP07_MAGIC {
        return Err(PvvepError::InvalidMagic(hdr.magic));
    }
    if hdr.version != PVVEP07_VERSION {
        return Err(PvvepError::UnsupportedVersion {
            found: hdr.version,
            expected: PVVEP07_VERSION,
        });
    }
    let flags = Pvvep07HeaderFlags::from_raw_checked(hdr.flags)?;
    if hdr.reserved.iter().any(|&b| b != 0) || hdr.evo_reserved_f32.to_bits() != 0u32 {
        return Err(PvvepError::NonZeroReservedBytes);
    }
    if hdr.s3d_aux_exported != 0 {
        return Err(PvvepError::AuxHeadsExportedNotZero(hdr.s3d_aux_exported));
    }
    if hdr.evo_aux_exported != 0 {
        return Err(PvvepError::AuxHeadsExportedNotZero(hdr.evo_aux_exported));
    }
    let ensemble_mode = PvvepEnsembleMode::from_u32(hdr.ensemble_combine_mode).ok_or(
        PvvepError::UnsupportedEnsembleMode(hdr.ensemble_combine_mode),
    )?;
    if hdr.weight_dtype != PVVEP07_WEIGHT_DTYPE_FP32_BLIS {
        return Err(PvvepError::UnsupportedWeightDtype(hdr.weight_dtype));
    }
    let half_win = check_u32_range(
        hdr.indel_reg_half_win,
        0,
        PVVEP07_MAX_INDEL_REG_HALF_WIN,
        "indel_reg_half_win",
    )?;
    if !v5_fusion_floats_valid(hdr) {
        return Err(PvvepError::InvalidDimensions(
            "invalid PVVEP07 fusion/gating/indel float hyperparameters",
        ));
    }
    if hdr.default_indel_mode != PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI {
        let msg = match hdr.default_indel_mode {
            0 | 1 => {
                "default_indel_mode=0/1 (legacy PurePotts/HybridS2) has been retired in favor of UnifiedMdi (2)"
            }
            _ => {
                "default_indel_mode must be 2 (UnifiedMdi); legacy 0 (PurePotts) and 1 (HybridS2) are retired"
            }
        };
        return Err(PvvepError::InvalidDimensions(msg));
    }
    if hdr.payload_offset != PVVEP07_HEADER_BYTES as u64 {
        return Err(PvvepError::InvalidDimensions("payload_offset != 512"));
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "half_win <= 16 validated immediately above"
    )]
    let indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: half_win as u8,
        beta: f64::from(hdr.indel_reg_beta),
    };
    Ok((
        flags,
        Pvvep07FusionConfig {
            ensemble_mode,
            fusion_weight: hdr.fusion_weight,
            neff_ramp_k: hdr.neff_ramp_k,
            rms_eps: hdr.rms_eps,
            rms_min_scale: hdr.rms_min_scale,
            fusion_cons_lambda: hdr.fusion_cons_lambda,
            boltz_wt_gamma0: hdr.boltz_wt_gamma0,
            indel_reg_policy,
            fusion_gemme_alpha_max: hdr.fusion_gemme_alpha_max,
            fusion_gemme_neff_mid: hdr.fusion_gemme_neff_mid,
            fusion_gemme_gap_power: hdr.fusion_gemme_gap_power,
            fusion_phys_ddg_alpha: hdr.fusion_phys_ddg_alpha,
            fusion_msa_ic_floor: hdr.fusion_msa_ic_floor,
            fusion_afdb_pack_k: hdr.fusion_afdb_pack_k,
            fusion_indel_phys3d_alpha: hdr.fusion_indel_phys3d_alpha,
            s3d_potts_temp: if hdr.s3d_potts_temp == 0.0_f32 {
                PVVEP07_DEFAULT_POTTS_TEMP
            } else {
                hdr.s3d_potts_temp
            },
            evo_potts_temp: if hdr.evo_potts_temp == 0.0_f32 {
                PVVEP07_DEFAULT_POTTS_TEMP
            } else {
                hdr.evo_potts_temp
            },
        },
    ))
}

fn validate_v5_header_fields(hdr: &RawPvvep07Header) -> Result<Pvvep07Config, PvvepError> {
    let (flags, fusion) = validate_v5_header_meta(hdr)?;

    let n_3d = check_u32_range(hdr.num_members_3d, 0, PVVEP07_MAX_MEMBERS, "num_members_3d")?;
    let n_evo = check_u32_range(
        hdr.num_members_evo,
        0,
        PVVEP07_MAX_MEMBERS,
        "num_members_evo",
    )?;
    if n_3d == 0 && n_evo == 0 {
        return Err(PvvepError::InvalidDimensions(
            "PVVEP07 requires at least one Struct3d or Evo member",
        ));
    }
    if flags.has_struct3d() != (n_3d > 0)
        || flags.has_evo() != (n_evo > 0)
        || (!flags.has_evo() && flags.evo_use_gauss_dca_skip())
    {
        return Err(PvvepError::UnsupportedFlags(hdr.flags));
    }

    let s3d_cfg = if n_3d > 0 {
        Some(validate_s3d_header_block(hdr)?)
    } else {
        if hdr.s3d_payload_offset != 0 || hdr.s3d_member_stride_bytes != 0 {
            return Err(PvvepError::InvalidDimensions(
                "s3d offsets/strides must be 0 when num_members_3d == 0",
            ));
        }
        None
    };

    let s3d_total_bytes_u64 = u64::from(hdr.num_members_3d)
        .checked_mul(hdr.s3d_member_stride_bytes)
        .ok_or(PvvepError::InvalidDimensions("s3d total bytes overflow"))?;
    let expected_evo_off = if n_3d > 0 {
        hdr.s3d_payload_offset
            .checked_add(s3d_total_bytes_u64)
            .ok_or(PvvepError::InvalidDimensions("evo_payload_offset overflow"))?
    } else {
        PVVEP07_HEADER_BYTES as u64
    };

    let evo_cfg = if n_evo > 0 {
        Some(validate_evo_v4_header_block(
            hdr,
            expected_evo_off,
            flags.evo_use_gauss_dca_skip(),
        )?)
    } else {
        if hdr.evo_payload_offset != 0 || hdr.evo_member_stride_bytes != 0 {
            return Err(PvvepError::InvalidDimensions(
                "evo offsets/strides must be 0 when num_members_evo == 0",
            ));
        }
        None
    };

    let evo_total_bytes_u64 = u64::from(hdr.num_members_evo)
        .checked_mul(hdr.evo_member_stride_bytes)
        .ok_or(PvvepError::InvalidDimensions("evo total bytes overflow"))?;
    let expected_payload_u64 = s3d_total_bytes_u64
        .checked_add(evo_total_bytes_u64)
        .ok_or(PvvepError::InvalidDimensions("payload_bytes overflow"))?;
    if hdr.payload_bytes != expected_payload_u64
        || !hdr.payload_bytes.is_multiple_of(PVVEP07_ALIGN as u64)
    {
        return Err(PvvepError::InvalidDimensions("payload_bytes mismatch"));
    }

    Ok(Pvvep07Config {
        flags,
        struct3d: s3d_cfg,
        evo: evo_cfg,
        fusion,
    })
}

pub(super) fn parse_s3d_member_from_cursor<'a>(
    cur: &mut MemberTensorCursor<'a>,
    verify: bool,
    cfg: Pvvep07Struct3dConfig,
) -> Result<Pvvep07Struct3dMemberView<'a>, PvvepError> {
    let d = cfg.hidden_dim;
    let m = cfg.msg_dim;
    let ffn = cfg.ffn_dim;
    let jh = cfg.j_head_hidden;
    let gb = cfg.global_ctx_bottleneck;

    let node_proj = cur.next_linear(d, cfg.node_in_dim, true)?;
    let node_ln = cur.next_ln(d)?;
    let edge_proj = cur.next_linear(d, cfg.edge_in_dim, true)?;
    let edge_ln = cur.next_ln(d)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for _ in 0..cfg.num_layers {
        layers.push(cur.next_mpnn_layer(d, m, ffn, gb)?);
    }

    let out_node_ln = cur.next_ln(d)?;
    let out_edge_ln = cur.next_ln(d)?;
    let head_h = cur.next_linear(NUM_AA_CHANNELS, d, true)?;
    let head_j1 = cur.next_linear(jh, d, true)?;
    let head_j2 = cur.next_linear(NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, true)?;
    let head_indel_hmm = cur.next_linear(PVVEP07_NUM_INDEL_HMM_CHANNELS, d, true)?;
    let indel_hb_weights = cur.next_f32(PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS)?;
    if verify
        && indel_hb_weights
            .iter()
            .any(|&v| !v.is_finite() || v < 0.0_f32)
    {
        return Err(PvvepError::InvalidDimensions(
            "s3d indel_hb_weights must be finite >= 0",
        ));
    }
    let head_ins_aa = cur.next_linear(NUM_AA_CHANNELS, d, true)?;

    Ok(Pvvep07Struct3dMemberView {
        node_proj,
        node_ln,
        edge_proj,
        edge_ln,
        layers,
        out_node_ln,
        out_edge_ln,
        head_h,
        head_j1,
        head_j2,
        head_indel_hmm,
        indel_hb_weights,
        head_ins_aa,
    })
}

fn parse_s3d_member(
    bytes: &[u8],
    member_idx: usize,
    verify: bool,
    cfg: Pvvep07Struct3dConfig,
) -> Result<Pvvep07Struct3dMemberView<'_>, PvvepError> {
    let mut cur = MemberTensorCursor::new(bytes, member_idx, verify);
    let view = parse_s3d_member_from_cursor(&mut cur, verify, cfg)?;
    if cur.cursor() != cur.bytes_len() {
        return Err(PvvepError::InvalidDimensions("s3d member cursor != stride"));
    }
    Ok(view)
}

struct ParsedEvoV4Skips<'a> {
    hetero_ctmc: Pvvep07HeteroCtmcSkipView<'a>,
    clade: Pvvep07CladeSkipView<'a>,
    boltz: Pvvep07BoltzSkipView<'a>,
    gauss_dca: Pvvep07GaussDcaSkipView<'a>,
}

fn parse_evo_v4_skip_heads<'a>(
    cur: &mut MemberTensorCursor<'a>,
    cfg: EvoConfigCore,
    boltz_out_dim: usize,
    verify: bool,
) -> Result<ParsedEvoV4Skips<'a>, PvvepError> {
    let pssm_shell_logits = cur.next_f32(NUM_PHYLO_SHELLS_V4)?;
    let pssm_fc1 = cur.next_linear(cfg.pssm_skip_hidden, PVVEP07_EVO_SKIP_GATE_IN_DIM, true)?;
    let pssm_fc2 = cur.next_linear(1, cfg.pssm_skip_hidden, true)?;
    let ctmc_v = cur.next_f32(NUM_AA_CHANNELS * NUM_AA_CHANNELS)?;
    let ctmc_lambda = cur.next_f32(NUM_AA_CHANNELS)?;
    let ctmc_pi = cur.next_f32(NUM_AA_CHANNELS)?;
    let ctmc_gamma_rates = cur.next_f32(PVVEP07_EVO_CTMC_NUM_GAMMA_RATES)?;
    let ctmc_tau = cur.next_f32(3)?;
    if verify {
        if ctmc_pi.iter().any(|&v| v <= 0.0) {
            return Err(PvvepError::InvalidDimensions(
                "ctmc_pi stationary distribution must be strictly positive",
            ));
        }
        if ctmc_lambda.iter().any(|&v| v > 1.0e-5) {
            return Err(PvvepError::InvalidDimensions(
                "ctmc_lambda eigenvalues must be non-positive (<= 1e-5)",
            ));
        }
        if ctmc_gamma_rates.iter().any(|&v| v <= 0.0) {
            return Err(PvvepError::InvalidDimensions(
                "ctmc_gamma_rates must be strictly positive",
            ));
        }
    }
    let hetero_ctmc = Pvvep07HeteroCtmcSkipView {
        pssm_shell_logits,
        gate_fc1: pssm_fc1,
        gate_fc2: pssm_fc2,
        ctmc_v,
        ctmc_lambda,
        ctmc_pi,
        ctmc_gamma_rates,
        ctmc_tau,
    };

    let clade = Pvvep07CladeSkipView {
        gate_fc1: cur.next_linear(cfg.clade_skip_hidden, PVVEP07_EVO_SKIP_GATE_IN_DIM, true)?,
        gate_fc2: cur.next_linear(2, cfg.clade_skip_hidden, true)?,
    };
    let boltz = Pvvep07BoltzSkipView {
        gate_fc1: cur.next_linear(cfg.boltz_skip_hidden, PVVEP07_EVO_SKIP_GATE_IN_DIM, true)?,
        gate_fc2: cur.next_linear(boltz_out_dim, cfg.boltz_skip_hidden, true)?,
    };
    let gauss_dca = if let Some(gdca_cfg) = cfg.gauss_dca_skip {
        let gate_fc1 = cur.next_linear(gdca_cfg.hidden, PVVEP07_EVO_SKIP_GATE_IN_DIM, true)?;
        let gate_fc2 = cur.next_linear(1, gdca_cfg.hidden, true)?;
        Pvvep07GaussDcaSkipView::Enabled { gate_fc1, gate_fc2 }
    } else {
        Pvvep07GaussDcaSkipView::Absent
    };
    Ok(ParsedEvoV4Skips {
        hetero_ctmc,
        clade,
        boltz,
        gauss_dca,
    })
}

pub(super) fn parse_evo_member_core(
    bytes: &[u8],
    member_idx: usize,
    verify: bool,
    cfg: EvoConfigCore,
    hopfield_rank: Option<NonZeroU8>,
    boltz_out_dim: usize,
) -> Result<ParsedEvoMember<'_>, PvvepError> {
    let mut cur = MemberTensorCursor::new(bytes, member_idx, verify);
    let d = cfg.hidden_dim;
    let m = cfg.msg_dim;
    let ffn = cfg.ffn_dim;
    let jh = cfg.j_head_hidden;
    let gb = cfg.global_ctx_bottleneck;

    let node_proj = cur.next_linear(d, cfg.node_in_dim, true)?;
    let node_ln = cur.next_ln(d)?;
    let edge_proj = cur.next_linear(d, cfg.edge_in_dim, true)?;
    let edge_ln = cur.next_ln(d)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for _ in 0..cfg.num_layers {
        layers.push(cur.next_mpnn_layer(d, m, ffn, gb)?);
    }

    let out_node_ln = cur.next_ln(d)?;
    let out_edge_ln = cur.next_ln(d)?;
    let head_h = cur.next_linear(NUM_AA_CHANNELS, d, true)?;
    let head_j1 = cur.next_linear(jh, d, true)?;

    let r = usize::from(cfg.j_low_rank.get());
    let sym_r = r * (r + 1) / 2;
    let anti_r = r * (r - 1) / 2;
    let u_dc = cur.next_f32(NUM_AA_CHANNELS * r)?;
    let head_c_sym = cur.next_linear(sym_r, jh, true)?;
    let head_c_anti = if anti_r > 0 {
        Some(cur.next_linear(anti_r, jh, false)?)
    } else {
        None
    };
    let coupling_head = Pvvep07LowRankCouplingView {
        rank: cfg.j_low_rank,
        u_dc,
        head_c_sym,
        head_c_anti,
    };

    let hopfield_head = if let Some(rank_nz) = hopfield_rank {
        let r_phy = usize::from(rank_nz.get());
        let head_hopfield = cur.next_linear(NUM_AA_CHANNELS * r_phy, d, true)?;
        let hopfield_gamma = cur.next_f32(r_phy)?;
        if verify && hopfield_gamma.iter().any(|&v| v < 0.0) {
            return Err(PvvepError::InvalidDimensions(
                "hopfield_gamma scales must be non-negative",
            ));
        }
        Some(Pvvep07HopfieldHeadView {
            rank: rank_nz,
            head_hopfield,
            hopfield_gamma,
        })
    } else {
        None
    };

    let head_indel_hmm = cur.next_linear(PVVEP07_NUM_INDEL_HMM_CHANNELS, d, true)?;
    let head_ins_aa = cur.next_linear(NUM_AA_CHANNELS, d, true)?;
    let skips = parse_evo_v4_skip_heads(&mut cur, cfg, boltz_out_dim, verify)?;

    if cur.cursor() != cur.bytes_len() {
        return Err(PvvepError::InvalidDimensions("evo member cursor != stride"));
    }

    Ok(ParsedEvoMember {
        node_proj,
        node_ln,
        edge_proj,
        edge_ln,
        layers,
        out_node_ln,
        out_edge_ln,
        head_h,
        head_j1,
        coupling_head,
        hopfield_head,
        head_indel_hmm,
        head_ins_aa,
        hetero_ctmc_skip: skips.hetero_ctmc,
        clade_skip: skips.clade,
        boltz_skip: skips.boltz,
        gauss_dca_skip: skips.gauss_dca,
    })
}

fn parse_evo_v4_member(
    bytes: &[u8],
    member_idx: usize,
    verify: bool,
    cfg: Pvvep07EvoConfig,
) -> Result<Pvvep07EvoMemberView<'_>, PvvepError> {
    let parsed = parse_evo_member_core(
        bytes,
        member_idx,
        verify,
        cfg.as_core(),
        Some(cfg.hopfield_rank),
        3,
    )?;
    let hopfield_head = parsed.hopfield_head.ok_or(PvvepError::InvalidDimensions(
        "missing PVVEP07 hopfield head",
    ))?;
    Ok(Pvvep07EvoMemberView {
        node_proj: parsed.node_proj,
        node_ln: parsed.node_ln,
        edge_proj: parsed.edge_proj,
        edge_ln: parsed.edge_ln,
        layers: parsed.layers,
        out_node_ln: parsed.out_node_ln,
        out_edge_ln: parsed.out_edge_ln,
        head_h: parsed.head_h,
        head_j1: parsed.head_j1,
        coupling_head: parsed.coupling_head,
        hopfield_head,
        head_indel_hmm: parsed.head_indel_hmm,
        head_ins_aa: parsed.head_ins_aa,
        hetero_ctmc_skip: parsed.hetero_ctmc_skip,
        clade_skip: parsed.clade_skip,
        boltz_skip: parsed.boltz_skip,
        gauss_dca_skip: parsed.gauss_dca_skip,
    })
}

/// Performs one-time fail-closed validation of a 64-byte-aligned `PVVEP07` byte slice and
/// returns a reusable [`Pvvep07WeightsProof`] for `< 1 µs` [`Pvvep07WeightsView::from_validated_bytes`].
pub fn validate_pvvep07_bytes(bytes: &[u8]) -> Result<Pvvep07WeightsProof, PvvepError> {
    if bytes.len() < PVVEP07_HEADER_BYTES {
        return Err(PvvepError::BufferTooShort {
            actual: bytes.len(),
            min_required: PVVEP07_HEADER_BYTES,
        });
    }
    check_64b_ptr_alignment(bytes)?;
    let hdr = cast_v5_header_ref(bytes)?;
    if hdr.magic != PVVEP07_MAGIC {
        return Err(PvvepError::InvalidMagic(hdr.magic));
    }
    let actual_hdr_crc = compute_pvvep07_header_crc32c(&bytes[..PVVEP07_HEADER_BYTES]);
    if actual_hdr_crc != hdr.header_crc32c {
        return Err(PvvepError::HeaderCrcMismatch {
            stored: hdr.header_crc32c,
            actual: actual_hdr_crc,
        });
    }
    let config = validate_v5_header_fields(hdr)?;
    let expected_total_u64 = hdr
        .payload_offset
        .checked_add(hdr.payload_bytes)
        .ok_or(PvvepError::InvalidDimensions("total file size overflow"))?;
    let expected_len = usize::try_from(expected_total_u64)
        .map_err(|_| PvvepError::InvalidDimensions("total size exceeds platform usize"))?;
    if expected_len > PVVEP07_MAX_FILE_BYTES || bytes.len() > PVVEP07_MAX_FILE_BYTES {
        return Err(PvvepError::InvalidDimensions(
            "PVVEP07 binary exceeds 16 MiB L3 file budget",
        ));
    }
    if bytes.len() != expected_len {
        return Err(PvvepError::LengthMismatch {
            actual: bytes.len(),
            expected: expected_total_u64,
        });
    }

    let payload = &bytes[PVVEP07_HEADER_BYTES..expected_len];
    let actual_payload_crc = crc32c::crc32c(payload);
    if actual_payload_crc != hdr.payload_crc32c {
        return Err(PvvepError::PayloadCrcMismatch {
            stored: hdr.payload_crc32c,
            actual: actual_payload_crc,
        });
    }
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    if sha.finalize_raw() != hdr.payload_sha256 {
        return Err(PvvepError::PayloadSha256Mismatch);
    }

    if let Some(s3d_cfg) = config.struct3d {
        for m_idx in 0..s3d_cfg.num_members {
            let base = s3d_cfg.payload_offset + m_idx * s3d_cfg.member_stride_bytes;
            let member_slice = &bytes[base..base + s3d_cfg.member_stride_bytes];
            let _ = parse_s3d_member(member_slice, m_idx, true, s3d_cfg)?;
        }
    }
    if let Some(evo_cfg) = config.evo {
        for m_idx in 0..evo_cfg.num_members {
            let base = evo_cfg.payload_offset + m_idx * evo_cfg.member_stride_bytes;
            let member_slice = &bytes[base..base + evo_cfg.member_stride_bytes];
            let _ = parse_evo_v4_member(member_slice, m_idx, true, evo_cfg)?;
        }
    }

    Ok(Pvvep07WeightsProof {
        config,
        expected_len,
        header_crc32c: hdr.header_crc32c,
        payload_crc32c: hdr.payload_crc32c,
        payload_sha256: hdr.payload_sha256,
    })
}

/// Unified fail-closed validator accepting `PVVEP01`, `PVVEP07`, or zero-OOF `PVVEP08` images
/// (rejecting retired `PVVEP02` and `PVVEP04` binaries fail-closed with [`PvvepError::InvalidMagic`]).
pub fn validate_pvvep_any_bytes(bytes: &[u8]) -> Result<PvvepAnyWeightsProof, PvvepError> {
    if bytes.len() < 8 {
        return Err(PvvepError::BufferTooShort {
            actual: bytes.len(),
            min_required: PVVEP_HEADER_BYTES,
        });
    }
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&bytes[..8]);
    if magic == PVVEP_MAGIC {
        validate_pvvep_bytes(bytes).map(PvvepAnyWeightsProof::V1)
    } else if magic == PVVEP07_MAGIC {
        validate_pvvep07_bytes(bytes).map(PvvepAnyWeightsProof::V7)
    } else if magic == PVVEP08_MAGIC {
        validate_pvvep08_bytes(bytes).map(PvvepAnyWeightsProof::V8)
    } else {
        Err(PvvepError::InvalidMagic(magic))
    }
}

/// Configuration for deterministic synthetic `PVVEP07` buffer construction in unit tests.
#[derive(Copy, Clone, Debug)]
pub struct SyntheticPvvep07Spec {
    pub num_members_3d: usize,
    pub num_members_evo: usize,
    pub hidden_dim: usize,
    pub s3d_num_layers: usize,
    pub evo_num_layers: usize,
    pub k_neighbors: usize,
    pub partner_k_neighbors: usize,
    pub evo_j_low_rank: u32,
    pub evo_hopfield_rank: u32,
    pub evo_use_gauss_dca_skip: bool,
    pub fusion_weight: f32,
    pub neff_ramp_k: f32,
    pub fusion_cons_lambda: f32,
    pub boltz_wt_gamma0: f32,
    pub indel_reg_half_win: u8,
    pub indel_reg_beta: f32,
    pub fusion_gemme_alpha_max: f32,
    pub fusion_gemme_neff_mid: f32,
    pub fusion_gemme_gap_power: f32,
    pub fusion_phys_ddg_alpha: f32,
    pub fusion_msa_ic_floor: f32,
    pub fusion_afdb_pack_k: f32,
    pub fusion_indel_phys3d_alpha: f32,
    pub s3d_potts_temp: f32,
    pub evo_potts_temp: f32,
    pub s3d_indel_hb_weights: [f32; PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS],
    pub seed: u64,
}

impl Default for SyntheticPvvep07Spec {
    fn default() -> Self {
        Self {
            num_members_3d: 1,
            num_members_evo: 1,
            hidden_dim: 32,
            s3d_num_layers: 2,
            evo_num_layers: 2,
            k_neighbors: 16,
            partner_k_neighbors: 4,
            evo_j_low_rank: u32::try_from(PVVEP07_DEFAULT_J_LOW_RANK).unwrap_or(8),
            evo_hopfield_rank: u32::try_from(PVVEP07_DEFAULT_HOPFIELD_RANK).unwrap_or(8),
            evo_use_gauss_dca_skip: false,
            fusion_weight: PVVEP07_DEFAULT_FUSION_WEIGHT,
            neff_ramp_k: PVVEP07_DEFAULT_NEFF_RAMP_K,
            fusion_cons_lambda: PVVEP07_DEFAULT_FUSION_CONS_LAMBDA,
            boltz_wt_gamma0: PVVEP07_DEFAULT_BOLTZ_WT_GAMMA0,
            indel_reg_half_win: PVVEP07_DEFAULT_INDEL_REG_HALF_WIN,
            indel_reg_beta: PVVEP07_DEFAULT_INDEL_REG_BETA,
            fusion_gemme_alpha_max: PVVEP07_DEFAULT_FUSION_GEMME_ALPHA_MAX,
            fusion_gemme_neff_mid: PVVEP07_DEFAULT_FUSION_GEMME_NEFF_MID,
            fusion_gemme_gap_power: PVVEP07_DEFAULT_FUSION_GEMME_GAP_POWER,
            fusion_phys_ddg_alpha: PVVEP07_DEFAULT_FUSION_PHYS_DDG_ALPHA,
            fusion_msa_ic_floor: PVVEP07_DEFAULT_FUSION_MSA_IC_FLOOR,
            fusion_afdb_pack_k: PVVEP07_DEFAULT_FUSION_AFDB_PACK_K,
            fusion_indel_phys3d_alpha: PVVEP07_DEFAULT_FUSION_INDEL_PHYS3D_ALPHA,
            s3d_potts_temp: PVVEP07_DEFAULT_POTTS_TEMP,
            evo_potts_temp: PVVEP07_DEFAULT_POTTS_TEMP,
            s3d_indel_hb_weights: [0.5_f32, 0.5_f32],
            seed: 42,
        }
    }
}

pub(super) fn push_synthetic_mpnn_backbone(
    rng: &mut SyntheticRng,
    payload: &mut Vec<u8>,
    d: usize,
    num_layers: usize,
    node_in_dim: usize,
    edge_in_dim: usize,
) {
    let m = d * 2;
    let ffn = d * 4;
    let jh = d * 2;
    let gb = 16usize;
    rng.push_lin(payload, d, node_in_dim, true);
    rng.push_ln(payload, d);
    rng.push_lin(payload, d, edge_in_dim, true);
    rng.push_ln(payload, d);
    for _ in 0..num_layers {
        rng.push_mpnn_layer(payload, d, m, ffn, gb);
    }
    rng.push_ln(payload, d);
    rng.push_ln(payload, d);
    rng.push_lin(payload, NUM_AA_CHANNELS, d, true);
    rng.push_lin(payload, jh, d, true);
}

pub(super) fn push_synthetic_hetero_ctmc(rng: &mut SyntheticRng, payload: &mut Vec<u8>) {
    let logits: Vec<f32> = (0..NUM_PHYLO_SHELLS_V4)
        .map(|_| rng.next_f32(0.15))
        .collect();
    SyntheticRng::push_f32_slab(payload, &logits);
    rng.push_lin(
        payload,
        PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN,
        PVVEP07_EVO_SKIP_GATE_IN_DIM,
        true,
    );
    rng.push_lin(payload, 1, PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN, true);

    // Exact reversible orthogonal Householder basis H mapping e_19 -> [1/sqrt(20); 20]
    let inv_sqrt_20 = (NUM_AA_CHANNELS as f64).sqrt().recip();
    let mut w = [-inv_sqrt_20; NUM_AA_CHANNELS];
    w[NUM_AA_CHANNELS - 1] += 1.0_f64;
    let w_norm_sq: f64 = w.iter().map(|v| v * v).sum();
    let mut v_mat = Vec::with_capacity(NUM_AA_CHANNELS * NUM_AA_CHANNELS);
    for r in 0..NUM_AA_CHANNELS {
        for c in 0..NUM_AA_CHANNELS {
            let eye = if r == c { 1.0_f64 } else { 0.0_f64 };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Orthogonal eigenvector entries in [-1, 1] intentionally stored as f32"
            )]
            let val = (eye - 2.0_f64 * w[r] * w[c] / w_norm_sq) as f32;
            v_mat.push(val);
        }
    }
    let mut lambda = Vec::with_capacity(NUM_AA_CHANNELS);
    for k in 0..(NUM_AA_CHANNELS - 1) {
        lambda.push(-2.0_f32 + 0.1_f32 * (k as f32));
    }
    lambda.push(0.0_f32);
    let pi = vec![1.0_f32 / (NUM_AA_CHANNELS as f32); NUM_AA_CHANNELS];
    let gamma_rates = [0.25_f32, 0.75, 1.25, 1.75];
    let tau = [0.5_f32, 0.15, -0.1];
    SyntheticRng::push_f32_slab(payload, &v_mat);
    SyntheticRng::push_f32_slab(payload, &lambda);
    SyntheticRng::push_f32_slab(payload, &pi);
    SyntheticRng::push_f32_slab(payload, &gamma_rates);
    SyntheticRng::push_f32_slab(payload, &tau);
}

fn push_synthetic_evo_v4_member(
    spec: SyntheticPvvep07Spec,
    evo_edge_in: usize,
    rng: &mut SyntheticRng,
    payload: &mut Vec<u8>,
) {
    let d = spec.hidden_dim;
    let jh = d * 2;
    push_synthetic_mpnn_backbone(
        rng,
        payload,
        d,
        spec.evo_num_layers,
        PVVEP07_EVO_NODE_IN_DIM,
        evo_edge_in,
    );

    let r = spec.evo_j_low_rank as usize;
    let sym_r = r * (r + 1) / 2;
    let anti_r = r * (r - 1) / 2;
    let scale = 0.25_f32 / (r as f32).sqrt();
    let mut u_dc = vec![0.0_f32; NUM_AA_CHANNELS * r];
    for v in &mut u_dc {
        *v = rng.next_f32(scale);
    }
    let inv_20 = 1.0_f32 / (NUM_AA_CHANNELS as f32);
    for k in 0..r {
        let mut sum = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            sum += u_dc[a * r + k];
        }
        let mean = sum * inv_20;
        for a in 0..NUM_AA_CHANNELS {
            u_dc[a * r + k] -= mean;
        }
    }
    SyntheticRng::push_f32_slab(payload, &u_dc);
    rng.push_lin(payload, sym_r, jh, true);
    if anti_r > 0 {
        rng.push_lin(payload, anti_r, jh, false);
    }

    let r_phy = spec.evo_hopfield_rank as usize;
    rng.push_lin(payload, NUM_AA_CHANNELS * r_phy, d, true);
    let hop_gamma: Vec<f32> = (0..r_phy)
        .map(|k| 0.35_f32 + 0.05_f32 * (k as f32))
        .collect();
    SyntheticRng::push_f32_slab(payload, &hop_gamma);

    rng.push_lin(payload, PVVEP07_NUM_INDEL_HMM_CHANNELS, d, true);
    rng.push_lin(payload, NUM_AA_CHANNELS, d, true);

    push_synthetic_hetero_ctmc(rng, payload);

    rng.push_lin(
        payload,
        PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN,
        PVVEP07_EVO_SKIP_GATE_IN_DIM,
        true,
    );
    rng.push_lin(payload, 2, PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN, true);

    rng.push_lin(
        payload,
        PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN,
        PVVEP07_EVO_SKIP_GATE_IN_DIM,
        true,
    );
    rng.push_lin(payload, 3, PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN, true);

    if spec.evo_use_gauss_dca_skip {
        rng.push_lin(
            payload,
            PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
            PVVEP07_EVO_SKIP_GATE_IN_DIM,
            true,
        );
        rng.push_lin(payload, 1, PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN, true);
    }
}

#[derive(Copy, Clone)]
struct SyntheticV5Layout {
    s3d_off: usize,
    s3d_stride: usize,
    evo_off: usize,
    evo_stride: usize,
    s3d_edge_in: usize,
    evo_edge_in: usize,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Synthetic test builder dimensions are small (< 4096)"
)]
fn fill_synthetic_s3d_header(
    hdr: &mut RawPvvep07Header,
    spec: SyntheticPvvep07Spec,
    lay: SyntheticV5Layout,
) {
    if spec.num_members_3d == 0 {
        return;
    }
    let d = spec.hidden_dim as u32;
    hdr.num_members_3d = spec.num_members_3d as u32;
    hdr.s3d_hidden_dim = d;
    hdr.s3d_msg_dim = d * 2;
    hdr.s3d_ffn_dim = d * 4;
    hdr.s3d_j_head_hidden = d * 2;
    hdr.s3d_global_ctx_bottleneck = 16;
    hdr.s3d_num_layers = spec.s3d_num_layers as u32;
    hdr.s3d_k_neighbors = spec.k_neighbors as u32;
    hdr.s3d_partner_k_neighbors = spec.partner_k_neighbors as u32;
    hdr.s3d_max_partner_nodes = PVVEP07_MAX_PARTNER_RESIDUES as u32;
    hdr.s3d_num_rbf = VEP_DEFAULT_NUM_RBF as u32;
    hdr.s3d_max_rel_pos = VEP_DEFAULT_MAX_REL_POS as u32;
    hdr.s3d_node_in_dim = PVVEP07_STRUCT3D_NODE_IN_DIM as u32;
    hdr.s3d_edge_in_dim = lay.s3d_edge_in as u32;
    hdr.s3d_num_indel_hmm_channels = PVVEP07_NUM_INDEL_HMM_CHANNELS as u32;
    hdr.s3d_rbf_d_min = VEP_RBF_D_MIN;
    hdr.s3d_rbf_d_max = VEP_RBF_D_MAX;
    hdr.s3d_partner_cutoff_angstrom = PVVEP07_DEFAULT_PARTNER_CUTOFF_ANGSTROM;
    hdr.s3d_ln_eps = PVVEP_DEFAULT_LN_EPS;
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Synthetic test builder dimensions are small (< 4096)"
)]
fn fill_synthetic_evo_header(
    hdr: &mut RawPvvep07Header,
    spec: SyntheticPvvep07Spec,
    lay: SyntheticV5Layout,
) {
    if spec.num_members_evo == 0 {
        return;
    }
    let d = spec.hidden_dim as u32;
    hdr.num_members_evo = spec.num_members_evo as u32;
    hdr.evo_hidden_dim = d;
    hdr.evo_msg_dim = d * 2;
    hdr.evo_ffn_dim = d * 4;
    hdr.evo_j_head_hidden = d * 2;
    hdr.evo_global_ctx_bottleneck = 16;
    hdr.evo_num_layers = spec.evo_num_layers as u32;
    hdr.evo_k_neighbors = spec.k_neighbors as u32;
    hdr.evo_node_in_dim = PVVEP07_EVO_NODE_IN_DIM as u32;
    hdr.evo_edge_in_dim = lay.evo_edge_in as u32;
    hdr.evo_max_rel_pos = VEP_DEFAULT_MAX_REL_POS as u32;
    hdr.evo_j_low_rank = spec.evo_j_low_rank;
    hdr.evo_hopfield_rank = spec.evo_hopfield_rank;
    hdr.evo_pssm_skip_hidden = PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN as u32;
    hdr.evo_clade_skip_hidden = PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN as u32;
    hdr.evo_boltz_skip_hidden = PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN as u32;
    hdr.evo_ln_eps = PVVEP_DEFAULT_LN_EPS;
    hdr.evo_pssm_skip_eps = PVVEP07_DEFAULT_PSSM_SKIP_EPS;
    hdr.evo_pssm_skip_max_scale = PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE;
    hdr.evo_clade_skip_max_scale = PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE;
    hdr.evo_boltz_skip_max_scale = PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE;
    hdr.evo_ctmc_k = PVVEP07_DEFAULT_CTMC_K;
    hdr.evo_js_shrink_k = PVVEP07_DEFAULT_JS_SHRINK_K;
    if spec.evo_use_gauss_dca_skip {
        hdr.evo_gauss_dca_skip_hidden = PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN as u32;
        hdr.evo_gauss_dca_skip_max_scale = PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE;
    }
}

fn build_synthetic_pvvep07_header(
    spec: SyntheticPvvep07Spec,
    payload: &[u8],
    lay: SyntheticV5Layout,
) -> RawPvvep07Header {
    let has_3d = spec.num_members_3d > 0;
    let has_evo = spec.num_members_evo > 0;
    let mut flags = 0u32;
    if has_3d {
        flags |= PVVEP07_FLAG_HAS_STRUCT3D;
    }
    if has_evo {
        flags |= PVVEP07_FLAG_HAS_EVO;
    }
    if has_evo && spec.evo_use_gauss_dca_skip {
        flags |= PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP;
    }

    let payload_crc = crc32c::crc32c(payload);
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    let payload_sha256 = sha.finalize_raw();

    let mut hdr: RawPvvep07Header = bytemuck::Zeroable::zeroed();
    hdr.magic = PVVEP07_MAGIC;
    hdr.version = PVVEP07_VERSION;
    hdr.flags = flags;
    hdr.payload_offset = PVVEP07_HEADER_BYTES as u64;
    hdr.payload_bytes = payload.len() as u64;
    hdr.s3d_payload_offset = lay.s3d_off as u64;
    hdr.s3d_member_stride_bytes = lay.s3d_stride as u64;
    hdr.evo_payload_offset = lay.evo_off as u64;
    hdr.evo_member_stride_bytes = lay.evo_stride as u64;
    hdr.payload_crc32c = payload_crc;
    hdr.payload_sha256 = payload_sha256;
    fill_synthetic_s3d_header(&mut hdr, spec, lay);
    fill_synthetic_evo_header(&mut hdr, spec, lay);
    hdr.ensemble_combine_mode = PVVEP07_ENSEMBLE_MEAN_POTTS;
    hdr.weight_dtype = PVVEP07_WEIGHT_DTYPE_FP32_BLIS;
    hdr.indel_reg_half_win = u32::from(spec.indel_reg_half_win);
    hdr.fusion_weight = spec.fusion_weight;
    hdr.neff_ramp_k = spec.neff_ramp_k;
    hdr.rms_eps = PVVEP07_DEFAULT_RMS_EPS;
    hdr.rms_min_scale = PVVEP07_DEFAULT_RMS_MIN_SCALE;
    hdr.fusion_cons_lambda = spec.fusion_cons_lambda;
    hdr.boltz_wt_gamma0 = spec.boltz_wt_gamma0;
    hdr.indel_reg_beta = spec.indel_reg_beta;
    hdr.fusion_gemme_alpha_max = spec.fusion_gemme_alpha_max;
    hdr.fusion_gemme_neff_mid = spec.fusion_gemme_neff_mid;
    hdr.fusion_gemme_gap_power = spec.fusion_gemme_gap_power;
    hdr.fusion_phys_ddg_alpha = spec.fusion_phys_ddg_alpha;
    hdr.fusion_msa_ic_floor = spec.fusion_msa_ic_floor;
    hdr.fusion_afdb_pack_k = spec.fusion_afdb_pack_k;
    hdr.default_indel_mode = PVVEP07_DEFAULT_INDEL_MODE_UNIFIED_MDI;
    hdr.fusion_indel_phys3d_alpha = spec.fusion_indel_phys3d_alpha;
    hdr.s3d_potts_temp = spec.s3d_potts_temp;
    hdr.evo_potts_temp = spec.evo_potts_temp;
    hdr.header_crc32c = compute_pvvep07_header_crc32c(bytemuck::bytes_of(&hdr));
    hdr
}

/// Builds a deterministic, valid 64B-aligned `PVVEP07` synthetic buffer for unit tests covering
/// Struct3d-only, Evo-only, dual-tower ensembles, Arm A & Arm B `GaussDCA` skip, and fail-closed
/// header corruption.
#[must_use]
pub fn build_synthetic_pvvep07_buf(spec: SyntheticPvvep07Spec) -> AlignedPvvepBuf {
    let d = spec.hidden_dim;
    let jh = d * 2;
    let s3d_edge_in =
        compute_pvvep07_struct3d_edge_in_dim(VEP_DEFAULT_NUM_RBF, VEP_DEFAULT_MAX_REL_POS);
    let evo_edge_in = compute_pvvep07_evo_edge_in_dim(VEP_DEFAULT_MAX_REL_POS);

    let mut rng = SyntheticRng(spec.seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut payload: Vec<u8> = Vec::new();

    let s3d_off = if spec.num_members_3d > 0 {
        PVVEP07_HEADER_BYTES
    } else {
        0
    };
    let mut s3d_stride = 0usize;
    for idx in 0..spec.num_members_3d {
        let start = payload.len();
        push_synthetic_mpnn_backbone(
            &mut rng,
            &mut payload,
            d,
            spec.s3d_num_layers,
            PVVEP07_STRUCT3D_NODE_IN_DIM,
            s3d_edge_in,
        );
        rng.push_lin(&mut payload, NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, true);
        rng.push_lin(&mut payload, PVVEP07_NUM_INDEL_HMM_CHANNELS, d, true);
        SyntheticRng::push_f32_slab(&mut payload, &spec.s3d_indel_hb_weights);
        rng.push_lin(&mut payload, NUM_AA_CHANNELS, d, true);
        if idx == 0 {
            s3d_stride = payload.len() - start;
        }
    }

    let evo_off = if spec.num_members_evo > 0 {
        PVVEP07_HEADER_BYTES + payload.len()
    } else {
        0
    };
    let mut evo_stride = 0usize;
    for idx in 0..spec.num_members_evo {
        let start = payload.len();
        push_synthetic_evo_v4_member(spec, evo_edge_in, &mut rng, &mut payload);
        if idx == 0 {
            evo_stride = payload.len() - start;
        }
    }

    let hdr = build_synthetic_pvvep07_header(
        spec,
        &payload,
        SyntheticV5Layout {
            s3d_off,
            s3d_stride,
            evo_off,
            evo_stride,
            s3d_edge_in,
            evo_edge_in,
        },
    );
    let mut full = Vec::with_capacity(PVVEP07_HEADER_BYTES + payload.len());
    full.extend_from_slice(bytemuck::bytes_of(&hdr));
    full.extend_from_slice(&payload);
    AlignedPvvepBuf::from_slice(&full)
}
