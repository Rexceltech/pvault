//! Zero-Copy 64-Byte-Aligned `PVVEP08` (`v8.0`) Zero-OOF Dual-Tower Binary Format
//! (`Struct3dTowerV4` + `EvoTowerV6`), Two-Stage Proof-Token Validator, and Synthetic Builder
//! (`pvault_core::biophysics::pvvep::pvvep08_format`, `INV-V80-FORMAT-ZERO-OOF-1`).

use super::format::{
    AlignedPvvepBuf, MemberTensorCursor, PvvepLayerNormView, PvvepLayerView, PvvepLinearView,
    SyntheticRng, check_64b_ptr_alignment,
};
use super::format_v2::{
    BackboneDimsU64, EvoConfigCore, EvoMemberCoreRef, Pvvep07BoltzSkipView, Pvvep07CladeSkipView,
    Pvvep07GaussDcaSkipConfig, Pvvep07GaussDcaSkipView, Pvvep07HeteroCtmcSkipView,
    Pvvep07HopfieldHeadView, Pvvep07LowRankCouplingView, Pvvep07Struct3dConfig,
    Pvvep07Struct3dMemberView, add_linear_bytes, add_tensor_bytes, check_blis_5, check_u32_range,
    compute_mpnn_backbone_bytes_u64, parse_evo_member_core, parse_s3d_member_from_cursor,
    push_synthetic_hetero_ctmc, push_synthetic_mpnn_backbone,
};
use super::types::{
    IndelRegisterPolicy, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS_V4, PVVEP_DEFAULT_LN_EPS,
    PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS, PVVEP_MAX_MAX_REL_POS, PVVEP_MAX_NUM_RBF,
    PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN, PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN, PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP07_DEFAULT_CTMC_K, PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN,
    PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE, PVVEP07_DEFAULT_HOPFIELD_RANK,
    PVVEP07_DEFAULT_INDEL_REG_HALF_WIN, PVVEP07_DEFAULT_J_LOW_RANK, PVVEP07_DEFAULT_JS_SHRINK_K,
    PVVEP07_DEFAULT_PARTNER_CUTOFF_ANGSTROM, PVVEP07_DEFAULT_POTTS_TEMP,
    PVVEP07_DEFAULT_PSSM_SKIP_EPS, PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE, PVVEP07_DEFAULT_RMS_EPS, PVVEP07_DEFAULT_RMS_MIN_SCALE,
    PVVEP07_ENSEMBLE_MEAN_POTTS, PVVEP07_EVO_CTMC_NUM_GAMMA_RATES, PVVEP07_EVO_SKIP_GATE_IN_DIM,
    PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP, PVVEP07_FLAG_HAS_EVO, PVVEP07_FLAG_HAS_STRUCT3D,
    PVVEP07_MAX_FILE_BYTES, PVVEP07_MAX_HOPFIELD_RANK, PVVEP07_MAX_INDEL_REG_HALF_WIN,
    PVVEP07_MAX_MEMBERS, PVVEP07_MAX_PARTNER_K_NEIGHBORS, PVVEP07_MAX_PARTNER_RESIDUES,
    PVVEP07_MAX_POTTS_TEMP, PVVEP07_MAX_SKIP_HIDDEN, PVVEP07_NUM_INDEL_HMM_CHANNELS,
    PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS, PVVEP07_STRUCT3D_NODE_IN_DIM,
    PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS, PVVEP07_WEIGHT_DTYPE_FP32_BLIS, PVVEP08_ALIGN,
    PVVEP08_EVO_BOLTZ_GATE_OUT_DIM, PVVEP08_EVO_NODE_IN_DIM, PVVEP08_HEADER_BYTES,
    PVVEP08_HEADER_RESERVED_BYTES, PVVEP08_MAGIC, PVVEP08_MAX_INFO_GAIN_NATS,
    PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS, PVVEP08_VERSION, Pvvep07HeaderFlags, Pvvep08FusionMode,
    Pvvep08Struct3dPhysSkipWeights, PvvepEnsembleMode, PvvepError, VEP_DEFAULT_MAX_REL_POS,
    VEP_DEFAULT_NUM_RBF, VEP_RBF_D_MAX, VEP_RBF_D_MIN, compute_pvvep07_struct3d_edge_in_dim,
    compute_pvvep08_evo_edge_in_dim,
};
use crate::epistasis::Pvvep08IndelPhysMode;
use crate::sha256::Sha256Hasher;
use core::num::NonZeroU8;

/// Exact 512-byte naturally aligned `#[repr(C, align(64))]` zero-OOF `PVVEP08` wire header
/// matching `pvault/scripts/vep_train/pvvep08.py` (`_PVVEP08_HEADER_STRUCT`) byte-for-byte.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvvep08Header {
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
    // Struct3dTowerV4 block [104..184) (16*u32 + 4*f32 = 80 B)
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
    // EvoTowerV6 block [184..288) (18*u32 + 8*f32 = 104 B)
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
    // Zero-OOF PVVEP08 Fusion & Indel block [288..324) (3*u32 + 4*u8 + 5*f32 = 36 B)
    pub ensemble_combine_mode: u32,
    pub weight_dtype: u32,
    pub indel_reg_half_win: u32,
    pub fusion_mode: u8,
    pub evo_use_blosum_pca4_edge: u8,
    /// `config_pad[0]` carries `Pvvep08IndelPhysMode` (`0 = C1V721`, `1 = C2FixInsBbvolAnmclos`);
    /// `config_pad[1]` is strictly reserved `0`.
    pub config_pad: [u8; 2],
    pub rms_eps: f32,
    pub rms_min_scale: f32,
    pub fusion_indel_phys3d_alpha: f32,
    pub s3d_potts_temp: f32,
    pub evo_potts_temp: f32,
    // v8.1 First-Principles Fusion information-gain priors [324..332) (2*f32 = 8 B; 0.0 for v8.0 modes 0/1)
    pub s3d_info_gain_nats: f32,
    pub evo_info_gain_nats: f32,
    // Zero reserved tail [332..512) (180 B)
    pub reserved: [u8; PVVEP08_HEADER_RESERVED_BYTES],
}

const _: () = assert!(core::mem::size_of::<RawPvvep08Header>() == PVVEP08_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawPvvep08Header>() == PVVEP08_ALIGN);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, version) == 8);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, flags) == 12);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, payload_offset) == 16);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, payload_crc32c) == 64);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, header_crc32c) == 68);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, payload_sha256) == 72);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, num_members_3d) == 104);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, s3d_ln_eps) == 180);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, num_members_evo) == 184);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, evo_ln_eps) == 256);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, evo_js_shrink_k) == 284);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, ensemble_combine_mode) == 288);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, indel_reg_half_win) == 296);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, fusion_mode) == 300);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, evo_use_blosum_pca4_edge) == 301);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, config_pad) == 302);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, rms_eps) == 304);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, rms_min_scale) == 308);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, fusion_indel_phys3d_alpha) == 312);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, s3d_potts_temp) == 316);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, evo_potts_temp) == 320);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, s3d_info_gain_nats) == 324);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, evo_info_gain_nats) == 328);
const _: () = assert!(core::mem::offset_of!(RawPvvep08Header, reserved) == 332);

/// Computes exact 508-byte `header_crc32c` over `header[0..68] || header[72..512]` matching
/// `pvvep08.py::Pvvep08Header.pack`.
#[inline]
#[must_use]
pub fn compute_pvvep08_header_crc32c(header_bytes: &[u8]) -> u32 {
    let prefix = crc32c::crc32c(&header_bytes[0..68]);
    crc32c::crc32c_append(prefix, &header_bytes[72..PVVEP08_HEADER_BYTES])
}

/// Validated `PVVEP08` `EvoTowerV6` hyperparameters (`238D` node with pure-`LW-I-7` `#34`,
/// 3-channel `boltz_gate_fc2`, native optional `hopfield_rank == 0`, & optional `91D` BLOSUM62 PCA-4 edge).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep08EvoConfig {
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
    /// `None` when `evo_hopfield_rank == 0` (Hopfield head omitted from wire payload & forward pass).
    pub hopfield_rank: Option<NonZeroU8>,
    pub pssm_skip_hidden: usize,
    pub pssm_skip_eps: f32,
    pub pssm_skip_max_scale: f32,
    pub clade_skip_hidden: usize,
    pub clade_skip_max_scale: f32,
    pub boltz_skip_hidden: usize,
    pub boltz_skip_max_scale: f32,
    pub gauss_dca_skip: Option<Pvvep07GaussDcaSkipConfig>,
    pub ctmc_k: f32,
    pub js_shrink_k: f32,
    pub ln_eps: f32,
    pub payload_offset: usize,
    pub member_stride_bytes: usize,
    pub use_blosum_pca4_edge: bool,
}

impl Pvvep08EvoConfig {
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

/// Validated zero-OOF `PVVEP08` fusion & `UnifiedMdi` configuration (`INV-V80-FORMAT-ZERO-OOF-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep08FusionConfig {
    pub ensemble_mode: PvvepEnsembleMode,
    pub fusion_mode: Pvvep08FusionMode,
    pub indel_phys_mode: Pvvep08IndelPhysMode,
    pub indel_reg_policy: IndelRegisterPolicy,
    pub rms_eps: f32,
    pub rms_min_scale: f32,
    pub fusion_indel_phys3d_alpha: f32,
    pub s3d_potts_temp: f32,
    pub evo_potts_temp: f32,
    pub s3d_info_gain_nats: f32,
    pub evo_info_gain_nats: f32,
}

impl Default for Pvvep08FusionConfig {
    fn default() -> Self {
        Self {
            ensemble_mode: PvvepEnsembleMode::MeanPottsParameters,
            fusion_mode: Pvvep08FusionMode::EqualConvexLop,
            indel_phys_mode: Pvvep08IndelPhysMode::C1V721,
            indel_reg_policy: IndelRegisterPolicy::default(),
            rms_eps: PVVEP07_DEFAULT_RMS_EPS,
            rms_min_scale: PVVEP07_DEFAULT_RMS_MIN_SCALE,
            fusion_indel_phys3d_alpha: 1.0_f32,
            s3d_potts_temp: PVVEP07_DEFAULT_POTTS_TEMP,
            evo_potts_temp: PVVEP07_DEFAULT_POTTS_TEMP,
            s3d_info_gain_nats: 0.0_f32,
            evo_info_gain_nats: 0.0_f32,
        }
    }
}

/// Validated full `PVVEP08` dual-tower model configuration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep08Config {
    pub flags: Pvvep07HeaderFlags,
    pub struct3d: Option<Pvvep07Struct3dConfig>,
    pub evo: Option<Pvvep08EvoConfig>,
    pub fusion: Pvvep08FusionConfig,
}

impl Pvvep08Config {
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

/// Unforgeable proof token certifying that a `PVVEP08` byte image passed full fail-closed validation.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep08WeightsProof {
    config: Pvvep08Config,
    expected_len: usize,
    header_crc32c: u32,
    payload_crc32c: u32,
    payload_sha256: [u8; 32],
}

impl Pvvep08WeightsProof {
    #[inline]
    #[must_use]
    pub const fn config(&self) -> Pvvep08Config {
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

/// Zero-copy view of one `Struct3dTowerV4` member inside `PVVEP08` (`Struct3dTowerV3` + 64B `s3d_phys_skip_weights`).
#[derive(Clone, Debug)]
pub struct Pvvep08Struct3dMemberView<'a> {
    pub core: Pvvep07Struct3dMemberView<'a>,
    pub phys_skip_weights: Pvvep08Struct3dPhysSkipWeights,
}

/// Zero-copy view of one `EvoTowerV6` member inside `PVVEP08` (`hopfield_head: None` when `evo_hopfield_rank == 0`).
#[derive(Clone, Debug)]
pub struct Pvvep08EvoMemberView<'a> {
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

impl<'a> Pvvep08EvoMemberView<'a> {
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

/// Zero-copy view over a validated 64-byte-aligned `PVVEP08` dual-tower weight image.
#[derive(Clone, Debug)]
pub struct Pvvep08WeightsView<'a> {
    config: Pvvep08Config,
    struct3d_members: [Option<Pvvep08Struct3dMemberView<'a>>; PVVEP07_MAX_MEMBERS],
    evo_members: [Option<Pvvep08EvoMemberView<'a>>; PVVEP07_MAX_MEMBERS],
}

impl<'a> Pvvep08WeightsView<'a> {
    /// Runs full fail-closed validation and borrows a zero-copy `PVVEP08` view.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PvvepError> {
        let proof = validate_pvvep08_bytes(bytes)?;
        Self::from_validated_bytes(bytes, proof)
    }

    /// Strict `< 1 µs` zero-copy view constructor using a previously validated [`Pvvep08WeightsProof`].
    pub fn from_validated_bytes(
        bytes: &'a [u8],
        proof: Pvvep08WeightsProof,
    ) -> Result<Self, PvvepError> {
        check_64b_ptr_alignment(bytes)?;
        if bytes.len() != proof.expected_len || bytes.len() < PVVEP08_HEADER_BYTES {
            return Err(PvvepError::ProofMismatch(
                "PVVEP08 buffer length differs from proof",
            ));
        }
        let raw_hdr = cast_v8_header_ref(bytes)?;
        if raw_hdr.magic != PVVEP08_MAGIC
            || raw_hdr.header_crc32c != proof.header_crc32c
            || raw_hdr.payload_crc32c != proof.payload_crc32c
            || raw_hdr.payload_sha256 != proof.payload_sha256
        {
            return Err(PvvepError::ProofMismatch(
                "PVVEP08 header magic/checksums differ from validated proof",
            ));
        }

        let cfg = proof.config;
        let mut struct3d_members: [Option<Pvvep08Struct3dMemberView<'a>>; PVVEP07_MAX_MEMBERS] =
            core::array::from_fn(|_| None);
        if let Some(s3d_cfg) = cfg.struct3d {
            for (m_idx, slot) in struct3d_members
                .iter_mut()
                .enumerate()
                .take(s3d_cfg.num_members)
            {
                let base = member_slice_offset(
                    s3d_cfg.payload_offset,
                    m_idx,
                    s3d_cfg.member_stride_bytes,
                )?;
                let slice = &bytes[base..base + s3d_cfg.member_stride_bytes];
                *slot = Some(parse_s3d_v4_member(slice, m_idx, false, s3d_cfg)?);
            }
        }

        let mut evo_members: [Option<Pvvep08EvoMemberView<'a>>; PVVEP07_MAX_MEMBERS] =
            core::array::from_fn(|_| None);
        if let Some(evo_cfg) = cfg.evo {
            for (m_idx, slot) in evo_members.iter_mut().enumerate().take(evo_cfg.num_members) {
                let base = member_slice_offset(
                    evo_cfg.payload_offset,
                    m_idx,
                    evo_cfg.member_stride_bytes,
                )?;
                let slice = &bytes[base..base + evo_cfg.member_stride_bytes];
                *slot = Some(parse_evo_v6_member(slice, m_idx, false, evo_cfg)?);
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
    pub const fn config(&self) -> Pvvep08Config {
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
    pub fn struct3d_member(&self, idx: usize) -> Option<&Pvvep08Struct3dMemberView<'a>> {
        if idx < self.num_members_3d() {
            self.struct3d_members[idx].as_ref()
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub fn evo_member(&self, idx: usize) -> Option<&Pvvep08EvoMemberView<'a>> {
        if idx < self.num_members_evo() {
            self.evo_members[idx].as_ref()
        } else {
            None
        }
    }
}

#[inline]
fn member_slice_offset(
    payload_offset: usize,
    member_idx: usize,
    stride: usize,
) -> Result<usize, PvvepError> {
    payload_offset
        .checked_add(
            member_idx
                .checked_mul(stride)
                .ok_or(PvvepError::InvalidDimensions("member offset overflow"))?,
        )
        .ok_or(PvvepError::InvalidDimensions("member offset overflow"))
}

#[inline]
fn cast_v8_header_ref(bytes: &[u8]) -> Result<&RawPvvep08Header, PvvepError> {
    bytemuck::try_from_bytes::<RawPvvep08Header>(&bytes[..PVVEP08_HEADER_BYTES]).map_err(|_| {
        PvvepError::UnalignedBuffer {
            addr: bytes.as_ptr() as usize,
            required_align: PVVEP08_ALIGN,
        }
    })
}

/// Computes exact 64B-aligned byte stride for one `Struct3dTowerV4` member inside `PVVEP08`.
pub fn compute_pvvep08_s3d_member_stride_u64(hdr: &RawPvvep08Header) -> Result<u64, PvvepError> {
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
    total = add_tensor_bytes(total, PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS as u64)?;
    Ok(total)
}

/// Computes exact 64B-aligned byte stride for one `EvoTowerV6` member inside `PVVEP08`.
pub fn compute_pvvep08_evo_member_stride_u64(
    hdr: &RawPvvep08Header,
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
    total = add_tensor_bytes(total, aa * r)?;
    total = add_linear_bytes(total, sym_r, dims.jh, true)?;
    if anti_r > 0 {
        total = add_linear_bytes(total, anti_r, dims.jh, false)?;
    }
    if r_phy > 0 {
        total = add_linear_bytes(total, aa * r_phy, dims.d, true)?;
        total = add_tensor_bytes(total, r_phy)?;
    }
    total = add_linear_bytes(total, ind_hmm, dims.d, true)?;
    total = add_linear_bytes(total, aa, dims.d, true)?;

    let pssm_h = u64::from(hdr.evo_pssm_skip_hidden);
    total = add_tensor_bytes(total, NUM_PHYLO_SHELLS_V4 as u64)?;
    total = add_linear_bytes(total, pssm_h, gate_in, true)?;
    total = add_linear_bytes(total, 1, pssm_h, true)?;
    total = add_tensor_bytes(total, aa * aa)?;
    total = add_tensor_bytes(total, aa)?;
    total = add_tensor_bytes(total, aa)?;
    total = add_tensor_bytes(total, PVVEP07_EVO_CTMC_NUM_GAMMA_RATES as u64)?;
    total = add_tensor_bytes(total, 3)?;

    let clade_h = u64::from(hdr.evo_clade_skip_hidden);
    total = add_linear_bytes(total, clade_h, gate_in, true)?;
    total = add_linear_bytes(total, 2, clade_h, true)?;

    // EvoTowerV6: 3-channel boltz_gate_fc2 ([b4, b16, #34])
    let boltz_h = u64::from(hdr.evo_boltz_skip_hidden);
    total = add_linear_bytes(total, boltz_h, gate_in, true)?;
    total = add_linear_bytes(total, PVVEP08_EVO_BOLTZ_GATE_OUT_DIM as u64, boltz_h, true)?;

    if use_gauss_dca_skip {
        let gdca_h = u64::from(hdr.evo_gauss_dca_skip_hidden);
        total = add_linear_bytes(total, gdca_h, gate_in, true)?;
        total = add_linear_bytes(total, 1, gdca_h, true)?;
    }
    Ok(total)
}

fn validate_v8_header_meta(
    hdr: &RawPvvep08Header,
) -> Result<(Pvvep07HeaderFlags, Pvvep08FusionConfig, bool), PvvepError> {
    if hdr.magic != PVVEP08_MAGIC {
        return Err(PvvepError::InvalidMagic(hdr.magic));
    }
    if hdr.version != PVVEP08_VERSION {
        return Err(PvvepError::UnsupportedVersion {
            found: hdr.version,
            expected: PVVEP08_VERSION,
        });
    }
    let flags = Pvvep07HeaderFlags::from_raw_checked(hdr.flags)?;
    if hdr.payload_offset != PVVEP08_HEADER_BYTES as u64 {
        return Err(PvvepError::InvalidDimensions("payload_offset != 512"));
    }
    if hdr.s3d_aux_exported != 0 {
        return Err(PvvepError::AuxHeadsExportedNotZero(hdr.s3d_aux_exported));
    }
    if hdr.evo_aux_exported != 0 {
        return Err(PvvepError::AuxHeadsExportedNotZero(hdr.evo_aux_exported));
    }
    let indel_phys_mode = Pvvep08IndelPhysMode::from_u8(hdr.config_pad[0]).ok_or(
        PvvepError::InvalidDimensions("invalid PVVEP08 indel_phys_mode in config_pad[0]"),
    )?;
    if hdr.config_pad[1] != 0 || hdr.reserved.iter().any(|&b| b != 0) {
        return Err(PvvepError::InvalidDimensions(
            "non-zero config_pad[1] or reserved bytes in PVVEP08 header",
        ));
    }
    if hdr.ensemble_combine_mode != PVVEP07_ENSEMBLE_MEAN_POTTS {
        return Err(PvvepError::UnsupportedEnsembleMode(
            hdr.ensemble_combine_mode,
        ));
    }
    if hdr.weight_dtype != PVVEP07_WEIGHT_DTYPE_FP32_BLIS {
        return Err(PvvepError::UnsupportedWeightDtype(hdr.weight_dtype));
    }
    let fusion_mode = Pvvep08FusionMode::from_u8(hdr.fusion_mode)
        .ok_or(PvvepError::InvalidDimensions("invalid PVVEP08 fusion_mode"))?;
    validate_v8_info_gain_priors(fusion_mode, hdr.s3d_info_gain_nats, hdr.evo_info_gain_nats)?;
    let use_blosum_pca4 = match hdr.evo_use_blosum_pca4_edge {
        0 => false,
        1 => true,
        _ => {
            return Err(PvvepError::InvalidDimensions(
                "evo_use_blosum_pca4_edge must be 0 or 1",
            ));
        }
    };
    let half_win = check_u32_range(
        hdr.indel_reg_half_win,
        0,
        PVVEP07_MAX_INDEL_REG_HALF_WIN,
        "indel_reg_half_win",
    )?;
    if !(hdr.rms_eps.is_finite()
        && hdr.rms_eps > 0.0_f32
        && hdr.rms_min_scale.is_finite()
        && hdr.rms_min_scale > 0.0_f32
        && hdr.fusion_indel_phys3d_alpha.is_finite()
        && (0.0_f32..=2.0_f32).contains(&hdr.fusion_indel_phys3d_alpha)
        && hdr.s3d_potts_temp.is_finite()
        && hdr.s3d_potts_temp > 0.0_f32
        && hdr.s3d_potts_temp <= PVVEP07_MAX_POTTS_TEMP
        && hdr.evo_potts_temp.is_finite()
        && hdr.evo_potts_temp > 0.0_f32
        && hdr.evo_potts_temp <= PVVEP07_MAX_POTTS_TEMP)
    {
        return Err(PvvepError::InvalidDimensions(
            "invalid PVVEP08 float fusion/temperature hyperparameters",
        ));
    }
    let half_win_u8 = u8::try_from(half_win)
        .map_err(|_| PvvepError::InvalidDimensions("indel_reg_half_win exceeds u8"))?;
    let indel_reg_policy = IndelRegisterPolicy::BoltzmannMarginalized {
        half_window: half_win_u8,
        beta: PVVEP07_UNIFIED_MDI_PHYSICAL_BETA_NATS,
    };
    let fusion = Pvvep08FusionConfig {
        ensemble_mode: PvvepEnsembleMode::MeanPottsParameters,
        fusion_mode,
        indel_phys_mode,
        indel_reg_policy,
        rms_eps: hdr.rms_eps,
        rms_min_scale: hdr.rms_min_scale,
        fusion_indel_phys3d_alpha: hdr.fusion_indel_phys3d_alpha,
        s3d_potts_temp: hdr.s3d_potts_temp,
        evo_potts_temp: hdr.evo_potts_temp,
        s3d_info_gain_nats: hdr.s3d_info_gain_nats,
        evo_info_gain_nats: hdr.evo_info_gain_nats,
    };
    Ok((flags, fusion, use_blosum_pca4))
}

fn validate_v8_info_gain_priors(
    fusion_mode: Pvvep08FusionMode,
    s3d_info_gain_nats: f32,
    evo_info_gain_nats: f32,
) -> Result<(), PvvepError> {
    let both_pos_zero = s3d_info_gain_nats.to_bits() == 0 && evo_info_gain_nats.to_bits() == 0;
    match fusion_mode {
        Pvvep08FusionMode::EqualConvexLop | Pvvep08FusionMode::ShannonDivK1ConvexLop => {
            if !both_pos_zero {
                return Err(PvvepError::InvalidDimensions(
                    "s3d_info_gain_nats and evo_info_gain_nats must be +0.0 for fusion_mode in {0, 1}",
                ));
            }
            Ok(())
        }
        Pvvep08FusionMode::FirstPrinciplesReliabilityV81
        | Pvvep08FusionMode::AdditiveBayesianPoeV82 => {
            if both_pos_zero {
                return Ok(());
            }
            let valid_pair = s3d_info_gain_nats.is_finite()
                && evo_info_gain_nats.is_finite()
                && s3d_info_gain_nats > 0.0_f32
                && s3d_info_gain_nats <= PVVEP08_MAX_INFO_GAIN_NATS
                && evo_info_gain_nats > 0.0_f32
                && evo_info_gain_nats <= PVVEP08_MAX_INFO_GAIN_NATS;
            if !valid_pair {
                return Err(PvvepError::InvalidDimensions(
                    "fusion_mode in {2, 3} requires (s3d_info_gain_nats, evo_info_gain_nats) both +0.0 or both finite in (0.0, ln(20)]",
                ));
            }
            Ok(())
        }
    }
}

fn validate_v8_s3d_floats_and_stride(hdr: &RawPvvep08Header) -> Result<(usize, usize), PvvepError> {
    if !(hdr.s3d_ln_eps.is_finite()
        && hdr.s3d_ln_eps > 0.0_f32
        && hdr.s3d_rbf_d_min.is_finite()
        && hdr.s3d_rbf_d_max.is_finite()
        && hdr.s3d_rbf_d_max > hdr.s3d_rbf_d_min
        && hdr.s3d_partner_cutoff_angstrom.is_finite()
        && hdr.s3d_partner_cutoff_angstrom > 0.0_f32)
    {
        return Err(PvvepError::InvalidDimensions(
            "invalid s3d float hyperparameters",
        ));
    }
    let expected_stride = compute_pvvep08_s3d_member_stride_u64(hdr)?;
    if hdr.s3d_member_stride_bytes != expected_stride
        || !hdr
            .s3d_member_stride_bytes
            .is_multiple_of(PVVEP08_ALIGN as u64)
        || hdr.s3d_payload_offset != PVVEP08_HEADER_BYTES as u64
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

fn validate_v8_s3d_header_block(
    hdr: &RawPvvep08Header,
) -> Result<Pvvep07Struct3dConfig, PvvepError> {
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
    let (payload_offset, member_stride_bytes) = validate_v8_s3d_floats_and_stride(hdr)?;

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

fn validate_v8_evo_skips(
    hdr: &RawPvvep08Header,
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
        && hdr.evo_ln_eps > 0.0_f32
        && hdr.evo_pssm_skip_eps.is_finite()
        && hdr.evo_pssm_skip_eps > 0.0_f32
        && hdr.evo_pssm_skip_max_scale.is_finite()
        && hdr.evo_pssm_skip_max_scale > 0.0_f32
        && hdr.evo_clade_skip_max_scale.is_finite()
        && hdr.evo_clade_skip_max_scale > 0.0_f32
        && hdr.evo_boltz_skip_max_scale.is_finite()
        && hdr.evo_boltz_skip_max_scale > 0.0_f32
        && hdr.evo_ctmc_k.is_finite()
        && hdr.evo_ctmc_k > 0.0_f32
        && hdr.evo_js_shrink_k.is_finite()
        && hdr.evo_js_shrink_k > 0.0_f32)
    {
        return Err(PvvepError::InvalidDimensions(
            "invalid evo v6 float hyperparameters",
        ));
    }
    let gauss_dca_skip = if use_gauss_dca_skip {
        let hidden = check_u32_range(
            hdr.evo_gauss_dca_skip_hidden,
            1,
            PVVEP07_MAX_SKIP_HIDDEN,
            "evo_gauss_dca_skip_hidden",
        )?;
        if !hdr.evo_gauss_dca_skip_max_scale.is_finite()
            || hdr.evo_gauss_dca_skip_max_scale <= 0.0_f32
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

fn validate_v8_evo_ranks_and_stride(
    hdr: &RawPvvep08Header,
    expected_evo_offset_u64: u64,
    use_gauss_dca_skip: bool,
) -> Result<(NonZeroU8, Option<NonZeroU8>, usize, usize), PvvepError> {
    let j_r = check_u32_range(hdr.evo_j_low_rank, 1, NUM_AA_CHANNELS, "evo_j_low_rank")?;
    let hop_r = check_u32_range(
        hdr.evo_hopfield_rank,
        0,
        PVVEP07_MAX_HOPFIELD_RANK,
        "evo_hopfield_rank",
    )?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "j_r <= 20 validated immediately above"
    )]
    let j_low_rank =
        NonZeroU8::new(j_r as u8).ok_or(PvvepError::InvalidDimensions("evo_j_low_rank == 0"))?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "hop_r <= 64 validated immediately above"
    )]
    let hopfield_rank = NonZeroU8::new(hop_r as u8);

    let expected_stride = compute_pvvep08_evo_member_stride_u64(hdr, use_gauss_dca_skip)?;
    if hdr.evo_member_stride_bytes != expected_stride
        || !hdr
            .evo_member_stride_bytes
            .is_multiple_of(PVVEP08_ALIGN as u64)
        || hdr.evo_payload_offset != expected_evo_offset_u64
        || !hdr.evo_payload_offset.is_multiple_of(PVVEP08_ALIGN as u64)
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

fn validate_v8_evo_header_block(
    hdr: &RawPvvep08Header,
    expected_evo_offset_u64: u64,
    use_gauss_dca_skip: bool,
    use_blosum_pca4_edge: bool,
) -> Result<Pvvep08EvoConfig, PvvepError> {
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
        PVVEP08_EVO_NODE_IN_DIM,
        PVVEP08_EVO_NODE_IN_DIM,
        "evo_node_in_dim != 238",
    )?;
    let exp_edge = compute_pvvep08_evo_edge_in_dim(max_rel_pos, use_blosum_pca4_edge);
    let edge_in_dim = check_u32_range(
        hdr.evo_edge_in_dim,
        exp_edge,
        exp_edge,
        "evo_edge_in_dim mismatch for PVVEP08",
    )?;
    let (j_low_rank, hopfield_rank, payload_offset, member_stride_bytes) =
        validate_v8_evo_ranks_and_stride(hdr, expected_evo_offset_u64, use_gauss_dca_skip)?;
    let (pssm_skip_hidden, clade_skip_hidden, boltz_skip_hidden, gauss_dca_skip) =
        validate_v8_evo_skips(hdr, use_gauss_dca_skip)?;

    Ok(Pvvep08EvoConfig {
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
        use_blosum_pca4_edge,
    })
}

fn validate_v8_header_fields(hdr: &RawPvvep08Header) -> Result<Pvvep08Config, PvvepError> {
    let (flags, fusion, use_blosum_pca4) = validate_v8_header_meta(hdr)?;
    let n_3d = check_u32_range(hdr.num_members_3d, 0, PVVEP07_MAX_MEMBERS, "num_members_3d")?;
    let n_evo = check_u32_range(
        hdr.num_members_evo,
        0,
        PVVEP07_MAX_MEMBERS,
        "num_members_evo",
    )?;
    if n_3d == 0 && n_evo == 0 {
        return Err(PvvepError::InvalidDimensions(
            "PVVEP08 requires at least one Struct3d or Evo member",
        ));
    }
    if flags.has_struct3d() != (n_3d > 0)
        || flags.has_evo() != (n_evo > 0)
        || (!flags.has_evo() && flags.evo_use_gauss_dca_skip())
    {
        return Err(PvvepError::UnsupportedFlags(hdr.flags));
    }
    if !flags.has_evo() && use_blosum_pca4 {
        return Err(PvvepError::InvalidDimensions(
            "evo_use_blosum_pca4_edge must be 0 when HAS_EVO is unset",
        ));
    }

    let s3d_cfg = if n_3d > 0 {
        Some(validate_v8_s3d_header_block(hdr)?)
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
        PVVEP08_HEADER_BYTES as u64
    };

    let evo_cfg = if n_evo > 0 {
        Some(validate_v8_evo_header_block(
            hdr,
            expected_evo_off,
            flags.evo_use_gauss_dca_skip(),
            use_blosum_pca4,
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
        || !hdr.payload_bytes.is_multiple_of(PVVEP08_ALIGN as u64)
    {
        return Err(PvvepError::InvalidDimensions("payload_bytes mismatch"));
    }

    Ok(Pvvep08Config {
        flags,
        struct3d: s3d_cfg,
        evo: evo_cfg,
        fusion,
    })
}

fn parse_s3d_v4_member(
    bytes: &[u8],
    member_idx: usize,
    verify: bool,
    cfg: Pvvep07Struct3dConfig,
) -> Result<Pvvep08Struct3dMemberView<'_>, PvvepError> {
    let mut cur = MemberTensorCursor::new(bytes, member_idx, verify);
    let core = parse_s3d_member_from_cursor(&mut cur, verify, cfg)?;
    let skip_slab = cur.next_f32(PVVEP08_S3D_PHYS_SKIP_SLAB_FLOATS)?;
    let phys_skip_weights = Pvvep08Struct3dPhysSkipWeights::from_slab_checked(skip_slab)?;
    if cur.cursor() != cur.bytes_len() {
        return Err(PvvepError::InvalidDimensions(
            "s3d v4 member cursor != stride",
        ));
    }
    Ok(Pvvep08Struct3dMemberView {
        core,
        phys_skip_weights,
    })
}

fn parse_evo_v6_member(
    bytes: &[u8],
    member_idx: usize,
    verify: bool,
    cfg: Pvvep08EvoConfig,
) -> Result<Pvvep08EvoMemberView<'_>, PvvepError> {
    let parsed = parse_evo_member_core(
        bytes,
        member_idx,
        verify,
        cfg.as_core(),
        cfg.hopfield_rank,
        PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
    )?;
    Ok(Pvvep08EvoMemberView {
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
        hopfield_head: parsed.hopfield_head,
        head_indel_hmm: parsed.head_indel_hmm,
        head_ins_aa: parsed.head_ins_aa,
        hetero_ctmc_skip: parsed.hetero_ctmc_skip,
        clade_skip: parsed.clade_skip,
        boltz_skip: parsed.boltz_skip,
        gauss_dca_skip: parsed.gauss_dca_skip,
    })
}

/// Full fail-closed validation of a `PVVEP08` byte image (`INV-V80-FORMAT-ZERO-OOF-1`).
pub fn validate_pvvep08_bytes(bytes: &[u8]) -> Result<Pvvep08WeightsProof, PvvepError> {
    check_64b_ptr_alignment(bytes)?;
    if bytes.len() < PVVEP08_HEADER_BYTES {
        return Err(PvvepError::BufferTooShort {
            actual: bytes.len(),
            min_required: PVVEP08_HEADER_BYTES,
        });
    }
    if bytes.len() > PVVEP07_MAX_FILE_BYTES {
        return Err(PvvepError::InvalidDimensions(
            "PVVEP08 file exceeds 128 MiB cap",
        ));
    }
    let hdr = cast_v8_header_ref(bytes)?;
    let computed_hdr_crc = compute_pvvep08_header_crc32c(&bytes[..PVVEP08_HEADER_BYTES]);
    if computed_hdr_crc != hdr.header_crc32c {
        return Err(PvvepError::HeaderCrcMismatch {
            stored: hdr.header_crc32c,
            actual: computed_hdr_crc,
        });
    }

    let config = validate_v8_header_fields(hdr)?;
    let expected_len = PVVEP08_HEADER_BYTES
        .checked_add(
            usize::try_from(hdr.payload_bytes)
                .map_err(|_| PvvepError::InvalidDimensions("payload_bytes exceeds usize"))?,
        )
        .ok_or(PvvepError::InvalidDimensions("expected_len overflow"))?;
    if bytes.len() != expected_len {
        return Err(PvvepError::BufferTooShort {
            actual: bytes.len(),
            min_required: expected_len,
        });
    }

    let payload = &bytes[PVVEP08_HEADER_BYTES..];
    let actual_crc = crc32c::crc32c(payload);
    if actual_crc != hdr.payload_crc32c {
        return Err(PvvepError::PayloadCrcMismatch {
            stored: hdr.payload_crc32c,
            actual: actual_crc,
        });
    }
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    let actual_sha = sha.finalize_raw();
    if actual_sha != hdr.payload_sha256 {
        return Err(PvvepError::PayloadSha256Mismatch);
    }

    if let Some(s3d_cfg) = config.struct3d {
        for m_idx in 0..s3d_cfg.num_members {
            let base =
                member_slice_offset(s3d_cfg.payload_offset, m_idx, s3d_cfg.member_stride_bytes)?;
            let slice = &bytes[base..base + s3d_cfg.member_stride_bytes];
            let _ = parse_s3d_v4_member(slice, m_idx, true, s3d_cfg)?;
        }
    }
    if let Some(evo_cfg) = config.evo {
        for m_idx in 0..evo_cfg.num_members {
            let base =
                member_slice_offset(evo_cfg.payload_offset, m_idx, evo_cfg.member_stride_bytes)?;
            let slice = &bytes[base..base + evo_cfg.member_stride_bytes];
            let _ = parse_evo_v6_member(slice, m_idx, true, evo_cfg)?;
        }
    }

    Ok(Pvvep08WeightsProof {
        config,
        expected_len,
        header_crc32c: hdr.header_crc32c,
        payload_crc32c: hdr.payload_crc32c,
        payload_sha256: hdr.payload_sha256,
    })
}

/// Configuration for deterministic synthetic `PVVEP08` buffer construction in tests & benchmarks.
#[derive(Copy, Clone, Debug)]
pub struct SyntheticPvvep08Spec {
    pub num_members_3d: usize,
    pub num_members_evo: usize,
    pub s3d_hidden_dim: usize,
    pub evo_hidden_dim: usize,
    pub s3d_num_layers: usize,
    pub evo_num_layers: usize,
    pub s3d_k_neighbors: usize,
    pub evo_k_neighbors: usize,
    pub partner_k_neighbors: usize,
    pub evo_j_low_rank: u32,
    pub evo_hopfield_rank: u32,
    pub evo_use_gauss_dca_skip: bool,
    pub evo_use_blosum_pca4_edge: bool,
    pub fusion_mode: Pvvep08FusionMode,
    pub indel_phys_mode: Pvvep08IndelPhysMode,
    pub indel_reg_half_win: u8,
    pub fusion_indel_phys3d_alpha: f32,
    pub s3d_potts_temp: f32,
    pub evo_potts_temp: f32,
    pub s3d_info_gain_nats: f32,
    pub evo_info_gain_nats: f32,
    pub s3d_indel_hb_weights: [f32; PVVEP07_NUM_S3D_INDEL_HB_WEIGHTS],
    pub s3d_phys_skip_weights: Pvvep08Struct3dPhysSkipWeights,
    pub seed: u64,
}

impl Default for SyntheticPvvep08Spec {
    fn default() -> Self {
        Self {
            num_members_3d: 1,
            num_members_evo: 1,
            s3d_hidden_dim: 32,
            evo_hidden_dim: 32,
            s3d_num_layers: 2,
            evo_num_layers: 2,
            s3d_k_neighbors: 16,
            evo_k_neighbors: 16,
            partner_k_neighbors: 4,
            evo_j_low_rank: u32::try_from(PVVEP07_DEFAULT_J_LOW_RANK).unwrap_or(16),
            evo_hopfield_rank: u32::try_from(PVVEP07_DEFAULT_HOPFIELD_RANK).unwrap_or(8),
            evo_use_gauss_dca_skip: false,
            evo_use_blosum_pca4_edge: false,
            fusion_mode: Pvvep08FusionMode::EqualConvexLop,
            indel_phys_mode: Pvvep08IndelPhysMode::C1V721,
            indel_reg_half_win: PVVEP07_DEFAULT_INDEL_REG_HALF_WIN,
            fusion_indel_phys3d_alpha: 1.0_f32,
            s3d_potts_temp: PVVEP07_DEFAULT_POTTS_TEMP,
            evo_potts_temp: PVVEP07_DEFAULT_POTTS_TEMP,
            s3d_info_gain_nats: 0.0_f32,
            evo_info_gain_nats: 0.0_f32,
            s3d_indel_hb_weights: [0.5_f32, 0.5_f32],
            s3d_phys_skip_weights: Pvvep08Struct3dPhysSkipWeights::default(),
            seed: 42,
        }
    }
}

fn push_synthetic_s3d_v4_member(
    spec: SyntheticPvvep08Spec,
    s3d_edge_in: usize,
    rng: &mut SyntheticRng,
    payload: &mut Vec<u8>,
) {
    let d = spec.s3d_hidden_dim;
    let jh = d * 2;
    push_synthetic_mpnn_backbone(
        rng,
        payload,
        d,
        spec.s3d_num_layers,
        PVVEP07_STRUCT3D_NODE_IN_DIM,
        s3d_edge_in,
    );
    rng.push_lin(payload, NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, true);
    rng.push_lin(payload, PVVEP07_NUM_INDEL_HMM_CHANNELS, d, true);
    SyntheticRng::push_f32_slab(payload, &spec.s3d_indel_hb_weights);
    rng.push_lin(payload, NUM_AA_CHANNELS, d, true);
    let phys_slab = spec.s3d_phys_skip_weights.to_slab();
    SyntheticRng::push_f32_slab(payload, &phys_slab);
}

fn push_synthetic_evo_v6_member(
    spec: SyntheticPvvep08Spec,
    evo_edge_in: usize,
    rng: &mut SyntheticRng,
    payload: &mut Vec<u8>,
) {
    let d = spec.evo_hidden_dim;
    let jh = d * 2;
    push_synthetic_mpnn_backbone(
        rng,
        payload,
        d,
        spec.evo_num_layers,
        PVVEP08_EVO_NODE_IN_DIM,
        evo_edge_in,
    );
    let r = spec.evo_j_low_rank as usize;
    let sym_r = r * (r + 1) / 2;
    let anti_r = r * (r - 1) / 2;
    let mut u_dc = vec![0.0_f32; NUM_AA_CHANNELS * r];
    for c in 0..r {
        let mut sum = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            let v = rng.next_f32(0.2);
            u_dc[a * r + c] = v;
            sum += v;
        }
        let mean = sum / (NUM_AA_CHANNELS as f32);
        for a in 0..NUM_AA_CHANNELS {
            u_dc[a * r + c] -= mean;
        }
    }
    SyntheticRng::push_f32_slab(payload, &u_dc);
    rng.push_lin(payload, sym_r, jh, true);
    if anti_r > 0 {
        rng.push_lin(payload, anti_r, jh, false);
    }
    let r_phy = spec.evo_hopfield_rank as usize;
    if r_phy > 0 {
        rng.push_lin(payload, NUM_AA_CHANNELS * r_phy, d, true);
        let gamma = vec![0.12_f32; r_phy];
        SyntheticRng::push_f32_slab(payload, &gamma);
    }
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
    rng.push_lin(
        payload,
        PVVEP08_EVO_BOLTZ_GATE_OUT_DIM,
        PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN,
        true,
    );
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

#[inline]
fn usize_to_u32_sat(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

fn build_synthetic_v8_header(
    spec: SyntheticPvvep08Spec,
    s3d_edge_in: usize,
    evo_edge_in: usize,
) -> RawPvvep08Header {
    let mut flags = 0u32;
    if spec.num_members_3d > 0 {
        flags |= PVVEP07_FLAG_HAS_STRUCT3D;
    }
    if spec.num_members_evo > 0 {
        flags |= PVVEP07_FLAG_HAS_EVO;
        if spec.evo_use_gauss_dca_skip {
            flags |= PVVEP07_FLAG_EVO_USE_GAUSS_DCA_SKIP;
        }
    }
    let has_evo = spec.num_members_evo > 0;
    let d3 = spec.s3d_hidden_dim;
    let de = spec.evo_hidden_dim;
    RawPvvep08Header {
        magic: PVVEP08_MAGIC,
        version: PVVEP08_VERSION,
        flags,
        payload_offset: PVVEP08_HEADER_BYTES as u64,
        payload_bytes: 0,
        s3d_payload_offset: 0,
        s3d_member_stride_bytes: 0,
        evo_payload_offset: 0,
        evo_member_stride_bytes: 0,
        payload_crc32c: 0,
        header_crc32c: 0,
        payload_sha256: [0u8; 32],
        num_members_3d: usize_to_u32_sat(spec.num_members_3d),
        s3d_hidden_dim: usize_to_u32_sat(d3),
        s3d_msg_dim: usize_to_u32_sat(d3 * 2),
        s3d_ffn_dim: usize_to_u32_sat(d3 * 4),
        s3d_j_head_hidden: usize_to_u32_sat(d3 * 2),
        s3d_global_ctx_bottleneck: 16,
        s3d_num_layers: usize_to_u32_sat(spec.s3d_num_layers),
        s3d_k_neighbors: usize_to_u32_sat(spec.s3d_k_neighbors),
        s3d_partner_k_neighbors: usize_to_u32_sat(spec.partner_k_neighbors),
        s3d_max_partner_nodes: usize_to_u32_sat(PVVEP07_MAX_PARTNER_RESIDUES),
        s3d_num_rbf: usize_to_u32_sat(VEP_DEFAULT_NUM_RBF),
        s3d_max_rel_pos: usize_to_u32_sat(VEP_DEFAULT_MAX_REL_POS),
        s3d_node_in_dim: usize_to_u32_sat(PVVEP07_STRUCT3D_NODE_IN_DIM),
        s3d_edge_in_dim: usize_to_u32_sat(s3d_edge_in),
        s3d_num_indel_hmm_channels: usize_to_u32_sat(PVVEP07_NUM_INDEL_HMM_CHANNELS),
        s3d_aux_exported: 0,
        s3d_rbf_d_min: VEP_RBF_D_MIN,
        s3d_rbf_d_max: VEP_RBF_D_MAX,
        s3d_partner_cutoff_angstrom: PVVEP07_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
        s3d_ln_eps: PVVEP_DEFAULT_LN_EPS,
        num_members_evo: usize_to_u32_sat(spec.num_members_evo),
        evo_hidden_dim: usize_to_u32_sat(de),
        evo_msg_dim: usize_to_u32_sat(de * 2),
        evo_ffn_dim: usize_to_u32_sat(de * 4),
        evo_j_head_hidden: usize_to_u32_sat(de * 2),
        evo_global_ctx_bottleneck: 16,
        evo_num_layers: usize_to_u32_sat(spec.evo_num_layers),
        evo_k_neighbors: usize_to_u32_sat(spec.evo_k_neighbors),
        evo_node_in_dim: usize_to_u32_sat(PVVEP08_EVO_NODE_IN_DIM),
        evo_edge_in_dim: usize_to_u32_sat(evo_edge_in),
        evo_max_rel_pos: usize_to_u32_sat(VEP_DEFAULT_MAX_REL_POS),
        evo_j_low_rank: spec.evo_j_low_rank,
        evo_hopfield_rank: spec.evo_hopfield_rank,
        evo_pssm_skip_hidden: usize_to_u32_sat(PVVEP07_DEFAULT_PSSM_SKIP_HIDDEN),
        evo_clade_skip_hidden: usize_to_u32_sat(PVVEP07_DEFAULT_CLADE_SKIP_HIDDEN),
        evo_boltz_skip_hidden: usize_to_u32_sat(PVVEP07_DEFAULT_BOLTZ_SKIP_HIDDEN),
        evo_gauss_dca_skip_hidden: if has_evo && spec.evo_use_gauss_dca_skip {
            usize_to_u32_sat(PVVEP07_DEFAULT_GAUSS_DCA_SKIP_HIDDEN)
        } else {
            0
        },
        evo_aux_exported: 0,
        evo_ln_eps: PVVEP_DEFAULT_LN_EPS,
        evo_pssm_skip_eps: PVVEP07_DEFAULT_PSSM_SKIP_EPS,
        evo_pssm_skip_max_scale: PVVEP07_DEFAULT_PSSM_SKIP_MAX_SCALE,
        evo_clade_skip_max_scale: PVVEP07_DEFAULT_CLADE_SKIP_MAX_SCALE,
        evo_boltz_skip_max_scale: PVVEP07_DEFAULT_BOLTZ_SKIP_MAX_SCALE,
        evo_gauss_dca_skip_max_scale: if has_evo && spec.evo_use_gauss_dca_skip {
            PVVEP07_DEFAULT_GAUSS_DCA_SKIP_MAX_SCALE
        } else {
            0.0_f32
        },
        evo_ctmc_k: PVVEP07_DEFAULT_CTMC_K,
        evo_js_shrink_k: PVVEP07_DEFAULT_JS_SHRINK_K,
        ensemble_combine_mode: PVVEP07_ENSEMBLE_MEAN_POTTS,
        weight_dtype: PVVEP07_WEIGHT_DTYPE_FP32_BLIS,
        indel_reg_half_win: u32::from(spec.indel_reg_half_win),
        fusion_mode: spec.fusion_mode.as_u8(),
        evo_use_blosum_pca4_edge: u8::from(has_evo && spec.evo_use_blosum_pca4_edge),
        config_pad: [spec.indel_phys_mode.as_u8(), 0u8],
        rms_eps: PVVEP07_DEFAULT_RMS_EPS,
        rms_min_scale: PVVEP07_DEFAULT_RMS_MIN_SCALE,
        fusion_indel_phys3d_alpha: spec.fusion_indel_phys3d_alpha,
        s3d_potts_temp: spec.s3d_potts_temp,
        evo_potts_temp: spec.evo_potts_temp,
        s3d_info_gain_nats: spec.s3d_info_gain_nats,
        evo_info_gain_nats: spec.evo_info_gain_nats,
        reserved: [0u8; PVVEP08_HEADER_RESERVED_BYTES],
    }
}

/// Builds a deterministic, valid, 64B-aligned synthetic `PVVEP08` binary image for tests & benchmarks.
#[must_use]
pub fn build_synthetic_pvvep08_buf(spec: SyntheticPvvep08Spec) -> AlignedPvvepBuf {
    let s3d_edge_in =
        compute_pvvep07_struct3d_edge_in_dim(VEP_DEFAULT_NUM_RBF, VEP_DEFAULT_MAX_REL_POS);
    let has_evo = spec.num_members_evo > 0;
    let evo_edge_in = compute_pvvep08_evo_edge_in_dim(
        VEP_DEFAULT_MAX_REL_POS,
        has_evo && spec.evo_use_blosum_pca4_edge,
    );
    let mut hdr = build_synthetic_v8_header(spec, s3d_edge_in, evo_edge_in);
    let mut rng = SyntheticRng(spec.seed);
    let mut payload = Vec::new();

    if spec.num_members_3d > 0 {
        let s3d_start = payload.len();
        hdr.s3d_payload_offset = (PVVEP08_HEADER_BYTES + s3d_start) as u64;
        for _ in 0..spec.num_members_3d {
            let m0 = payload.len();
            push_synthetic_s3d_v4_member(spec, s3d_edge_in, &mut rng, &mut payload);
            hdr.s3d_member_stride_bytes = (payload.len() - m0) as u64;
        }
    }
    if has_evo {
        let evo_start = payload.len();
        hdr.evo_payload_offset = (PVVEP08_HEADER_BYTES + evo_start) as u64;
        for _ in 0..spec.num_members_evo {
            let m0 = payload.len();
            push_synthetic_evo_v6_member(spec, evo_edge_in, &mut rng, &mut payload);
            hdr.evo_member_stride_bytes = (payload.len() - m0) as u64;
        }
    }

    hdr.payload_bytes = payload.len() as u64;
    hdr.payload_crc32c = crc32c::crc32c(&payload);
    let mut sha = Sha256Hasher::new();
    sha.update(&payload);
    hdr.payload_sha256 = sha.finalize_raw();
    let hdr_bytes_pre = bytemuck::bytes_of(&hdr);
    hdr.header_crc32c = compute_pvvep08_header_crc32c(hdr_bytes_pre);

    let mut full = Vec::with_capacity(PVVEP08_HEADER_BYTES + payload.len());
    full.extend_from_slice(bytemuck::bytes_of(&hdr));
    full.extend_from_slice(&payload);
    AlignedPvvepBuf::from_slice(&full)
}
