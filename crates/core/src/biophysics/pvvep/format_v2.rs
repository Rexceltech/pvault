//! Zero-Copy 64-Byte-Aligned `PVVEP02` Independent Dual-Tower Binary Format, Two-Stage
//! Proof-Token Validator, and Unified `PVVEP01`/`PVVEP02` Dispatch
//! (`pvault_core::biophysics::pvvep::format_v2`).

use super::format::{
    AlignedPvvepBuf, MemberTensorCursor, PvvepLayerNormView, PvvepLayerView, PvvepLinearView,
    PvvepWeightsProof, PvvepWeightsView, SyntheticRng, align64_u64, check_64b_ptr_alignment,
    check_blis_dim, validate_pvvep_bytes,
};
use super::types::{
    NUM_AA_CHANNELS, NUM_PHYLO_SHELLS, PVVEP_DEFAULT_LN_EPS, PVVEP_HEADER_BYTES, PVVEP_MAGIC,
    PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS, PVVEP_MAX_MAX_REL_POS, PVVEP_MAX_NUM_RBF,
    PVVEP02_ALIGN, PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN, PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE,
    PVVEP02_DEFAULT_FUSION_WEIGHT, PVVEP02_DEFAULT_JS_SHRINK_K, PVVEP02_DEFAULT_NEFF_RAMP_K,
    PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM, PVVEP02_DEFAULT_PSSM_BLOSUM_K,
    PVVEP02_DEFAULT_PSSM_SKIP_EPS, PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN,
    PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE, PVVEP02_DEFAULT_RMS_EPS, PVVEP02_DEFAULT_RMS_MIN_SCALE,
    PVVEP02_ENSEMBLE_MEAN_POTTS, PVVEP02_EVO_NODE_IN_DIM, PVVEP02_EVO_SKIP_GATE_IN_DIM,
    PVVEP02_FLAG_EVO_USE_CLADE_SKIP, PVVEP02_FLAG_EVO_USE_JS_SHRINK,
    PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM, PVVEP02_FLAG_EVO_USE_PSSM_SKIP, PVVEP02_FLAG_HAS_EVO,
    PVVEP02_FLAG_HAS_STRUCT3D, PVVEP02_HEADER_BYTES, PVVEP02_HEADER_RESERVED_BYTES,
    PVVEP02_KNOWN_FLAGS_MASK, PVVEP02_MAGIC, PVVEP02_MAX_MEMBERS, PVVEP02_MAX_PARTNER_K_NEIGHBORS,
    PVVEP02_MAX_PARTNER_RESIDUES, PVVEP02_MAX_SKIP_HIDDEN, PVVEP02_NUM_INDEL_HMM_CHANNELS,
    PVVEP02_STRUCT3D_NODE_IN_DIM, PVVEP02_VERSION, PVVEP02_WEIGHT_DTYPE_FP32_BLIS,
    Pvvep02FusionMode, PvvepEnsembleMode, PvvepError, VEP_DEFAULT_MAX_REL_POS, VEP_DEFAULT_NUM_RBF,
    VEP_RBF_D_MAX, VEP_RBF_D_MIN, compute_pvvep02_evo_edge_in_dim,
    compute_pvvep02_struct3d_edge_in_dim,
};
use crate::sha256::Sha256Hasher;

/// Exact 512-byte naturally aligned `#[repr(C, align(64))]` wire header matching
/// `pvault/scripts/vep_train/export_pvvep.py` (`_PVVEP02_HEADER_STRUCT`) byte-for-byte.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvvep02Header {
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
    // Struct3dTowerV2 block [104..184) (16*u32 + 4*f32 = 80 B)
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
    pub s3d_node_in_dim: u32,
    pub s3d_edge_in_dim: u32,
    pub s3d_num_rbf: u32,
    pub s3d_max_rel_pos: u32,
    pub s3d_aux_heads_exported: u32,
    pub s3d_reserved_u32: u32,
    pub s3d_ln_eps: f32,
    pub s3d_rbf_d_min: f32,
    pub s3d_rbf_d_max: f32,
    pub s3d_partner_cutoff_angstrom: f32,
    // EvoTowerV2 block [184..252) (13*u32 + 4*f32 = 68 B)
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
    pub evo_pssm_skip_hidden: u32,
    pub evo_clade_skip_hidden: u32,
    pub evo_ln_eps: f32,
    pub evo_pssm_skip_eps: f32,
    pub evo_pssm_skip_max_scale: f32,
    pub evo_clade_skip_max_scale: f32,
    // Fusion & Metadata block [252..280) (3*u32 + 4*f32 = 28 B)
    pub fusion_mode: u32,
    pub ensemble_combine_mode: u32,
    pub weight_dtype: u32,
    pub fusion_weight: f32,
    pub neff_ramp_k: f32,
    pub rms_eps: f32,
    pub rms_min_scale: f32,
    // EvoTowerV2.1 extension block [280..288) (2*f32 = 8 B)
    pub evo_pssm_blosum_k: f32,
    pub evo_js_shrink_k: f32,
    // Zero reserved tail [288..512)
    pub reserved: [u8; PVVEP02_HEADER_RESERVED_BYTES],
}

const _: () = assert!(core::mem::size_of::<RawPvvep02Header>() == PVVEP02_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawPvvep02Header>() == PVVEP02_ALIGN);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, version) == 8);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, flags) == 12);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, payload_offset) == 16);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, payload_bytes) == 24);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, s3d_payload_offset) == 32);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, s3d_member_stride_bytes) == 40);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, evo_payload_offset) == 48);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, evo_member_stride_bytes) == 56);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, payload_crc32c) == 64);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, header_crc32c) == 68);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, payload_sha256) == 72);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, num_members_3d) == 104);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, s3d_ln_eps) == 168);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, num_members_evo) == 184);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, evo_ln_eps) == 236);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, fusion_mode) == 252);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, fusion_weight) == 264);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, evo_pssm_blosum_k) == 280);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, evo_js_shrink_k) == 284);
const _: () = assert!(core::mem::offset_of!(RawPvvep02Header, reserved) == 288);

/// Computes exact 508-byte `header_crc32c` over `header[0..68] || header[72..512]` matching
/// `export_pvvep.py` (`crc32c(buf[72:512], init=crc32c(buf[0:68]))`).
#[inline]
#[must_use]
pub fn compute_pvvep02_header_crc32c(header_bytes: &[u8]) -> u32 {
    let prefix = crc32c::crc32c(&header_bytes[0..68]);
    crc32c::crc32c_append(prefix, &header_bytes[72..PVVEP02_HEADER_BYTES])
}

/// Validated `Struct3dTowerV2` architectural hyperparameters extracted from [`RawPvvep02Header`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep02Struct3dConfig {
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

impl Pvvep02Struct3dConfig {
    /// Total per-query edge slots (`k_neighbors + partner_k_neighbors`).
    #[inline]
    #[must_use]
    pub const fn total_k_neighbors(&self) -> usize {
        self.k_neighbors + self.partner_k_neighbors
    }
}

/// Validated `EvoTowerV2.1` depth-adaptive `20x20` BLOSUM62 `pssm_skip` transition configuration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep02PssmBlosumConfig {
    /// Positive finite depth-adaptive pseudocount constant (`lambda = k_pssm / (neff + k_pssm)`).
    pub k_pssm: f32,
}

/// Validated `EvoTowerV2` architectural hyperparameters extracted from [`RawPvvep02Header`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep02EvoConfig {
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
    pub use_pssm_skip: bool,
    pub pssm_skip_hidden: usize,
    pub pssm_skip_eps: f32,
    pub pssm_skip_max_scale: f32,
    /// Optional `v2.1` depth-adaptive `20x20` BLOSUM62 `pssm_skip` transition config (`0x10`).
    pub pssm_blosum: Option<Pvvep02PssmBlosumConfig>,
    /// Optional `v2.1` active-tier `N_eff` James–Stein `J_ij` shrinkage constant `k_j > 0` (`0x20`).
    pub js_shrink_k: Option<f32>,
    pub use_clade_skip: bool,
    pub clade_skip_hidden: usize,
    pub clade_skip_max_scale: f32,
    pub ln_eps: f32,
    pub payload_offset: usize,
    pub member_stride_bytes: usize,
}

/// Validated `PVVEP02` late-fusion & RMS normalization hyperparameters.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep02FusionConfig {
    pub fusion_mode: Pvvep02FusionMode,
    pub ensemble_mode: PvvepEnsembleMode,
    pub fusion_weight: f32,
    pub neff_ramp_k: f32,
    pub rms_eps: f32,
    pub rms_min_scale: f32,
}

/// Validated full `PVVEP02` dual-tower model configuration.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep02Config {
    pub flags: u32,
    pub struct3d: Option<Pvvep02Struct3dConfig>,
    pub evo: Option<Pvvep02EvoConfig>,
    pub fusion: Pvvep02FusionConfig,
}

impl Pvvep02Config {
    /// Returns `true` iff this `PVVEP02` model contains `Struct3dTowerV2` members.
    #[inline]
    #[must_use]
    pub const fn has_struct3d(&self) -> bool {
        self.struct3d.is_some()
    }

    /// Returns `true` iff this `PVVEP02` model contains `EvoTowerV2` members.
    #[inline]
    #[must_use]
    pub const fn has_evo(&self) -> bool {
        self.evo.is_some()
    }

    /// Number of `Struct3dTowerV2` ensemble members (`0..=5`).
    #[inline]
    #[must_use]
    pub const fn num_members_3d(&self) -> usize {
        match self.struct3d {
            Some(c) => c.num_members,
            None => 0,
        }
    }

    /// Number of `EvoTowerV2` ensemble members (`0..=5`).
    #[inline]
    #[must_use]
    pub const fn num_members_evo(&self) -> usize {
        match self.evo {
            Some(c) => c.num_members,
            None => 0,
        }
    }
}

/// Unforgeable proof token certifying that a `PVVEP02` byte image passed full fail-closed
/// validation (header CRC-32C, payload CRC-32C, payload SHA-256, 64B tensor offsets, zero tail
/// padding, zero aux heads, and finite `f32` weights). Enables `< 1 µs` zero-copy
/// [`Pvvep02WeightsView::from_validated_bytes`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Pvvep02WeightsProof {
    config: Pvvep02Config,
    expected_len: usize,
    header_crc32c: u32,
    payload_crc32c: u32,
    payload_sha256: [u8; 32],
}

impl Pvvep02WeightsProof {
    /// Validated dual-tower architectural hyperparameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> Pvvep02Config {
        self.config
    }

    /// Validated payload SHA-256 digest.
    #[inline]
    #[must_use]
    pub const fn payload_sha256(&self) -> [u8; 32] {
        self.payload_sha256
    }

    /// Expected total byte length of the `PVVEP02` file.
    #[inline]
    #[must_use]
    pub const fn expected_len(&self) -> usize {
        self.expected_len
    }
}

/// Unified proof token for opening either `PVVEP01` or `PVVEP02` weight images seamlessly.
#[expect(
    clippy::large_enum_variant,
    reason = "Copy proof token created once at model open; boxing V2 would break Copy"
)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum PvvepAnyWeightsProof {
    V1(PvvepWeightsProof),
    V2(Pvvep02WeightsProof),
}

impl PvvepAnyWeightsProof {
    /// Validated payload SHA-256 digest regardless of wire version.
    #[inline]
    #[must_use]
    pub const fn payload_sha256(&self) -> [u8; 32] {
        match self {
            Self::V1(p) => p.payload_sha256(),
            Self::V2(p) => p.payload_sha256(),
        }
    }

    /// Expected total file length in bytes.
    #[inline]
    #[must_use]
    pub const fn expected_len(&self) -> usize {
        match self {
            Self::V1(p) => p.expected_len(),
            Self::V2(p) => p.expected_len(),
        }
    }
}

/// Zero-copy read-only view of one `PVVEP02` `Struct3dTowerV2` ensemble member (no `modality_emb`,
/// no training-only `aux_*` heads).
#[derive(Clone, Debug)]
pub struct Pvvep02Struct3dMemberView<'a> {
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
    pub head_ins_aa: PvvepLinearView<'a>,
}

/// Zero-copy view of `EvoTowerV2` optional depth- & `t_jet`-gated 3-shell PSSM skip weights.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep02PssmSkipView<'a> {
    /// Raw `[3]` softmax logits over the 3 phylogenetic identity shells.
    pub shell_logits: &'a [f32],
    /// `[pssm_skip_hidden, 6]` gate MLP input layer.
    pub gate_fc1: PvvepLinearView<'a>,
    /// `[1, pssm_skip_hidden]` gate MLP output layer.
    pub gate_fc2: PvvepLinearView<'a>,
}

/// Zero-copy view of `EvoTowerV2` optional signed depth- & `t_jet`-gated clade-jump/depth skip weights.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep02CladeSkipView<'a> {
    /// `[clade_skip_hidden, 6]` gate MLP input layer.
    pub gate_fc1: PvvepLinearView<'a>,
    /// `[2, clade_skip_hidden]` gate MLP output layer (`[g_jump, g_depth]`).
    pub gate_fc2: PvvepLinearView<'a>,
}

/// Zero-copy read-only view of one `PVVEP02` `EvoTowerV2` ensemble member.
#[derive(Clone, Debug)]
pub struct Pvvep02EvoMemberView<'a> {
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
    pub head_ins_aa: PvvepLinearView<'a>,
    pub pssm_skip: Option<Pvvep02PssmSkipView<'a>>,
    /// Optional `v2.1` `[20, 20]` (`400` `f32`, 64B-aligned `1,600 B`) BLOSUM62 transition logits (`0x10`).
    pub pssm_blosum_logits: Option<&'a [f32]>,
    pub clade_skip: Option<Pvvep02CladeSkipView<'a>>,
}

/// Zero-copy view over a validated 64-byte-aligned `PVVEP02` independent dual-tower weight image.
#[derive(Clone, Debug)]
pub struct Pvvep02WeightsView<'a> {
    config: Pvvep02Config,
    struct3d_members: [Option<Pvvep02Struct3dMemberView<'a>>; PVVEP02_MAX_MEMBERS],
    evo_members: [Option<Pvvep02EvoMemberView<'a>>; PVVEP02_MAX_MEMBERS],
}

impl<'a> Pvvep02WeightsView<'a> {
    /// Runs full fail-closed validation and borrows a zero-copy `PVVEP02` view.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PvvepError> {
        let proof = validate_pvvep02_bytes(bytes)?;
        Self::from_validated_bytes(bytes, proof)
    }

    /// Strict `< 1 µs` zero-copy view constructor using a previously validated
    /// [`Pvvep02WeightsProof`] without re-hashing the multi-megabyte payload.
    pub fn from_validated_bytes(
        bytes: &'a [u8],
        proof: Pvvep02WeightsProof,
    ) -> Result<Self, PvvepError> {
        check_64b_ptr_alignment(bytes)?;
        if bytes.len() != proof.expected_len || bytes.len() < PVVEP02_HEADER_BYTES {
            return Err(PvvepError::ProofMismatch(
                "PVVEP02 buffer length differs from proof",
            ));
        }
        let raw_hdr = cast_v2_header_ref(bytes)?;
        if raw_hdr.magic != PVVEP02_MAGIC
            || raw_hdr.header_crc32c != proof.header_crc32c
            || raw_hdr.payload_crc32c != proof.payload_crc32c
            || raw_hdr.payload_sha256 != proof.payload_sha256
        {
            return Err(PvvepError::ProofMismatch(
                "PVVEP02 header magic/checksums differ from validated proof",
            ));
        }

        let cfg = proof.config;
        let mut struct3d_members: [Option<Pvvep02Struct3dMemberView<'a>>; PVVEP02_MAX_MEMBERS] =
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

        let mut evo_members: [Option<Pvvep02EvoMemberView<'a>>; PVVEP02_MAX_MEMBERS] =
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
                *slot = Some(parse_evo_member(slice, m_idx, false, evo_cfg)?);
            }
        }

        Ok(Self {
            config: cfg,
            struct3d_members,
            evo_members,
        })
    }

    /// Validated `PVVEP02` dual-tower configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> Pvvep02Config {
        self.config
    }

    /// Number of `Struct3dTowerV2` ensemble members (`0..=5`).
    #[inline]
    #[must_use]
    pub const fn num_members_3d(&self) -> usize {
        self.config.num_members_3d()
    }

    /// Number of `EvoTowerV2` ensemble members (`0..=5`).
    #[inline]
    #[must_use]
    pub const fn num_members_evo(&self) -> usize {
        self.config.num_members_evo()
    }

    /// Borrows `Struct3dTowerV2` ensemble member `idx` (`0..num_members_3d`).
    #[inline]
    #[must_use]
    pub fn struct3d_member(&self, idx: usize) -> Option<&Pvvep02Struct3dMemberView<'a>> {
        if idx < self.num_members_3d() {
            self.struct3d_members[idx].as_ref()
        } else {
            None
        }
    }

    /// Borrows `EvoTowerV2` ensemble member `idx` (`0..num_members_evo`).
    #[inline]
    #[must_use]
    pub fn evo_member(&self, idx: usize) -> Option<&Pvvep02EvoMemberView<'a>> {
        if idx < self.num_members_evo() {
            self.evo_members[idx].as_ref()
        } else {
            None
        }
    }
}

/// Unified zero-copy weight view over either a `PVVEP01` or `PVVEP02` image.
#[derive(Clone, Debug)]
pub enum PvvepAnyWeightsView<'a> {
    V1(Box<PvvepWeightsView<'a>>),
    V2(Box<Pvvep02WeightsView<'a>>),
}

impl<'a> PvvepAnyWeightsView<'a> {
    /// Validates and opens either a `PVVEP01` or `PVVEP02` byte buffer.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PvvepError> {
        let proof = validate_pvvep_any_bytes(bytes)?;
        Self::from_validated_bytes(bytes, proof)
    }

    /// Strict `< 1 µs` zero-copy view constructor from a unified proof token.
    pub fn from_validated_bytes(
        bytes: &'a [u8],
        proof: PvvepAnyWeightsProof,
    ) -> Result<Self, PvvepError> {
        match proof {
            PvvepAnyWeightsProof::V1(p) => {
                PvvepWeightsView::from_validated_bytes(bytes, p).map(|v| Self::V1(Box::new(v)))
            }
            PvvepAnyWeightsProof::V2(p) => {
                Pvvep02WeightsView::from_validated_bytes(bytes, p).map(|v| Self::V2(Box::new(v)))
            }
        }
    }
}

#[inline]
fn cast_v2_header_ref(bytes: &[u8]) -> Result<&RawPvvep02Header, PvvepError> {
    bytemuck::try_from_bytes::<RawPvvep02Header>(&bytes[..PVVEP02_HEADER_BYTES]).map_err(|_| {
        PvvepError::UnalignedBuffer {
            addr: bytes.as_ptr() as usize,
            required_align: PVVEP02_ALIGN,
        }
    })
}

fn add_tensor_bytes(acc: u64, numel: u64) -> Result<u64, PvvepError> {
    let raw = numel
        .checked_mul(4)
        .ok_or(PvvepError::InvalidDimensions("tensor bytes overflow"))?;
    let aligned = align64_u64(raw).ok_or(PvvepError::InvalidDimensions("align64 overflow"))?;
    acc.checked_add(aligned)
        .ok_or(PvvepError::InvalidDimensions("member stride overflow"))
}

fn add_linear_bytes(acc: u64, out_d: u64, in_d: u64, has_bias: bool) -> Result<u64, PvvepError> {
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

#[expect(
    clippy::too_many_arguments,
    reason = "Matches shared backbone tensor layout across Struct3dTowerV2 and EvoTowerV2"
)]
fn compute_v2_backbone_and_heads_stride_u64(
    hidden_dim: u32,
    msg_dim: u32,
    ffn_dim: u32,
    j_head_hidden: u32,
    global_ctx_bottleneck: u32,
    num_layers: u32,
    node_in_dim: u32,
    edge_in_dim: u32,
) -> Result<u64, PvvepError> {
    let d = u64::from(hidden_dim);
    let m = u64::from(msg_dim);
    let ffn = u64::from(ffn_dim);
    let jh = u64::from(j_head_hidden);
    let gb = u64::from(global_ctx_bottleneck);
    let n_in = u64::from(node_in_dim);
    let e_in = u64::from(edge_in_dim);
    let aa = NUM_AA_CHANNELS as u64;
    let ind_hmm = PVVEP02_NUM_INDEL_HMM_CHANNELS as u64;

    let mut total = 0u64;
    total = add_linear_bytes(total, d, n_in, true)?;
    total = add_ln_bytes(total, d)?;
    total = add_linear_bytes(total, d, e_in, true)?;
    total = add_ln_bytes(total, d)?;

    let two_d = d
        .checked_mul(2)
        .ok_or(PvvepError::InvalidDimensions("2*d overflow"))?;
    for _ in 0..num_layers {
        total = add_ln_bytes(total, d)?;
        total = add_ln_bytes(total, d)?;
        total = add_linear_bytes(total, m, d, true)?;
        total = add_linear_bytes(total, m, d, false)?;
        total = add_linear_bytes(total, m, d, false)?;
        total = add_linear_bytes(total, m, m, true)?;
        total = add_linear_bytes(total, d, m, true)?;
        total = add_linear_bytes(total, d, m, true)?;
        total = add_linear_bytes(total, gb, two_d, true)?;
        total = add_ln_bytes(total, gb)?;
        total = add_linear_bytes(total, two_d, gb, true)?;
        total = add_ln_bytes(total, d)?;
        total = add_linear_bytes(total, ffn, d, true)?;
        total = add_linear_bytes(total, d, ffn, true)?;
        total = add_ln_bytes(total, d)?;
        total = add_linear_bytes(total, m, d, true)?;
        total = add_linear_bytes(total, m, d, false)?;
        total = add_linear_bytes(total, m, d, false)?;
        total = add_linear_bytes(total, d, m, true)?;
    }

    total = add_ln_bytes(total, d)?;
    total = add_ln_bytes(total, d)?;
    total = add_linear_bytes(total, aa, d, true)?;
    total = add_linear_bytes(total, jh, d, true)?;
    total = add_linear_bytes(total, aa * aa, jh, true)?;
    total = add_linear_bytes(total, ind_hmm, d, true)?;
    total = add_linear_bytes(total, aa, d, true)?;
    Ok(total)
}

/// Computes exact 64B-aligned byte stride for one inference-only `PVVEP02` `Struct3dTowerV2`
/// member (matches `export_pvvep.py::compute_pvvep02_struct3d_member_stride_bytes` byte-for-byte).
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit raw u32 wire hyperparameters before Pvvep02Struct3dConfig construction"
)]
pub fn compute_pvvep02_struct3d_member_stride_u64(
    hidden_dim: u32,
    msg_dim: u32,
    ffn_dim: u32,
    j_head_hidden: u32,
    global_ctx_bottleneck: u32,
    num_layers: u32,
    node_in_dim: u32,
    edge_in_dim: u32,
) -> Result<u64, PvvepError> {
    compute_v2_backbone_and_heads_stride_u64(
        hidden_dim,
        msg_dim,
        ffn_dim,
        j_head_hidden,
        global_ctx_bottleneck,
        num_layers,
        node_in_dim,
        edge_in_dim,
    )
}

/// Computes exact 64B-aligned byte stride for one inference-only `PVVEP02` `EvoTowerV2`
/// member (matches `export_pvvep.py::compute_pvvep02_evo_member_stride_bytes` byte-for-byte).
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit raw u32 wire hyperparameters before Pvvep02EvoConfig construction"
)]
pub fn compute_pvvep02_evo_member_stride_u64(
    hidden_dim: u32,
    msg_dim: u32,
    ffn_dim: u32,
    j_head_hidden: u32,
    global_ctx_bottleneck: u32,
    num_layers: u32,
    node_in_dim: u32,
    edge_in_dim: u32,
    use_pssm_skip: bool,
    pssm_skip_hidden: u32,
    use_pssm_blosum: bool,
    use_clade_skip: bool,
    clade_skip_hidden: u32,
) -> Result<u64, PvvepError> {
    if use_pssm_blosum && !use_pssm_skip {
        return Err(PvvepError::InvalidDimensions(
            "use_pssm_blosum requires use_pssm_skip",
        ));
    }
    let mut total = compute_v2_backbone_and_heads_stride_u64(
        hidden_dim,
        msg_dim,
        ffn_dim,
        j_head_hidden,
        global_ctx_bottleneck,
        num_layers,
        node_in_dim,
        edge_in_dim,
    )?;
    let gate_in = PVVEP02_EVO_SKIP_GATE_IN_DIM as u64;
    if use_pssm_skip {
        let ph = u64::from(pssm_skip_hidden);
        total = add_tensor_bytes(total, NUM_PHYLO_SHELLS as u64)?;
        total = add_linear_bytes(total, ph, gate_in, true)?;
        total = add_linear_bytes(total, 1, ph, true)?;
        if use_pssm_blosum {
            total = add_tensor_bytes(total, (NUM_AA_CHANNELS * NUM_AA_CHANNELS) as u64)?;
        }
    }
    if use_clade_skip {
        let ch = u64::from(clade_skip_hidden);
        total = add_linear_bytes(total, ch, gate_in, true)?;
        total = add_linear_bytes(total, 2, ch, true)?;
    }
    Ok(total)
}

fn check_u32_range(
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

fn check_blis_5(
    h: u32,
    m: u32,
    ffn: u32,
    jh: u32,
    gb: u32,
    label: &'static str,
) -> Result<(usize, usize, usize, usize, usize), PvvepError> {
    Ok((
        check_blis_dim(h, label)?,
        check_blis_dim(m, label)?,
        check_blis_dim(ffn, label)?,
        check_blis_dim(jh, label)?,
        check_blis_dim(gb, label)?,
    ))
}

fn validate_s3d_float_params(hdr: &RawPvvep02Header) -> Result<(), PvvepError> {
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
    Ok(())
}

fn validate_s3d_header_block(hdr: &RawPvvep02Header) -> Result<Pvvep02Struct3dConfig, PvvepError> {
    let num_members =
        check_u32_range(hdr.num_members_3d, 1, PVVEP02_MAX_MEMBERS, "num_members_3d")?;
    let (hidden_dim, msg_dim, ffn_dim, j_head_hidden, global_ctx_bottleneck) = check_blis_5(
        hdr.s3d_hidden_dim,
        hdr.s3d_msg_dim,
        hdr.s3d_ffn_dim,
        hdr.s3d_j_head_hidden,
        hdr.s3d_global_ctx_bottleneck,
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
        PVVEP02_MAX_PARTNER_K_NEIGHBORS,
        "s3d_partner_k_neighbors",
    )?;
    let max_partner_nodes = check_u32_range(
        hdr.s3d_max_partner_nodes,
        0,
        PVVEP02_MAX_PARTNER_RESIDUES,
        "s3d_max_partner_nodes",
    )?;
    let node_in_dim = check_u32_range(
        hdr.s3d_node_in_dim,
        PVVEP02_STRUCT3D_NODE_IN_DIM,
        PVVEP02_STRUCT3D_NODE_IN_DIM,
        "s3d_node_in_dim != 76",
    )?;
    let num_rbf = check_u32_range(hdr.s3d_num_rbf, 4, PVVEP_MAX_NUM_RBF, "s3d_num_rbf")?;
    let max_rel_pos = check_u32_range(
        hdr.s3d_max_rel_pos,
        4,
        PVVEP_MAX_MAX_REL_POS,
        "s3d_max_rel_pos",
    )?;
    let exp_edge = compute_pvvep02_struct3d_edge_in_dim(num_rbf, max_rel_pos);
    let edge_in_dim = check_u32_range(
        hdr.s3d_edge_in_dim,
        exp_edge,
        exp_edge,
        "s3d_edge_in_dim mismatch",
    )?;
    validate_s3d_float_params(hdr)?;

    let expected_stride = compute_pvvep02_struct3d_member_stride_u64(
        hdr.s3d_hidden_dim,
        hdr.s3d_msg_dim,
        hdr.s3d_ffn_dim,
        hdr.s3d_j_head_hidden,
        hdr.s3d_global_ctx_bottleneck,
        hdr.s3d_num_layers,
        hdr.s3d_node_in_dim,
        hdr.s3d_edge_in_dim,
    )?;
    if hdr.s3d_member_stride_bytes != expected_stride
        || !hdr
            .s3d_member_stride_bytes
            .is_multiple_of(PVVEP02_ALIGN as u64)
        || hdr.s3d_payload_offset != PVVEP02_HEADER_BYTES as u64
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

fn validate_s3d_header_block(hdr: &RawPvvep02Header) -> Result<Pvvep02Struct3dConfig, PvvepError> {
    let num_members =
        check_u32_range(hdr.num_members_3d, 1, PVVEP02_MAX_MEMBERS, "num_members_3d")?;
    let (hidden_dim, msg_dim, ffn_dim, j_head_hidden, global_ctx_bottleneck) = check_blis_5(
        hdr.s3d_hidden_dim,
        hdr.s3d_msg_dim,
        hdr.s3d_ffn_dim,
        hdr.s3d_j_head_hidden,
        hdr.s3d_global_ctx_bottleneck,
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
        PVVEP02_MAX_PARTNER_K_NEIGHBORS,
        "s3d_partner_k_neighbors",
    )?;
    let max_partner_nodes = check_u32_range(
        hdr.s3d_max_partner_nodes,
        0,
        PVVEP02_MAX_PARTNER_RESIDUES,
        "s3d_max_partner_nodes",
    )?;
    let node_in_dim = check_u32_range(
        hdr.s3d_node_in_dim,
        PVVEP02_STRUCT3D_NODE_IN_DIM,
        PVVEP02_STRUCT3D_NODE_IN_DIM,
        "s3d_node_in_dim != 76",
    )?;
    let num_rbf = check_u32_range(hdr.s3d_num_rbf, 4, PVVEP_MAX_NUM_RBF, "s3d_num_rbf")?;
    let max_rel_pos = check_u32_range(
        hdr.s3d_max_rel_pos,
        4,
        PVVEP_MAX_MAX_REL_POS,
        "s3d_max_rel_pos",
    )?;
    let exp_edge = compute_pvvep02_struct3d_edge_in_dim(num_rbf, max_rel_pos);
    let edge_in_dim = check_u32_range(
        hdr.s3d_edge_in_dim,
        exp_edge,
        exp_edge,
        "s3d_edge_in_dim mismatch",
    )?;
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

    let (payload_offset, member_stride_bytes) = validate_s3d_stride_and_offsets(hdr)?;

    Ok(Pvvep02Struct3dConfig {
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

fn validate_evo_skip_fields(
    hdr: &RawPvvep02Header,
    use_pssm_skip: bool,
    use_clade_skip: bool,
) -> Result<(usize, usize), PvvepError> {
    let pssm_skip_hidden = if use_pssm_skip {
        if !hdr.evo_pssm_skip_eps.is_finite()
            || hdr.evo_pssm_skip_eps <= 0.0
            || !hdr.evo_pssm_skip_max_scale.is_finite()
            || hdr.evo_pssm_skip_max_scale <= 0.0
        {
            return Err(PvvepError::InvalidDimensions(
                "invalid evo pssm skip params",
            ));
        }
        check_u32_range(
            hdr.evo_pssm_skip_hidden,
            1,
            PVVEP02_MAX_SKIP_HIDDEN,
            "evo_pssm_skip_hidden",
        )?
    } else {
        usize::try_from(hdr.evo_pssm_skip_hidden).unwrap_or(0)
    };
    let clade_skip_hidden = if use_clade_skip {
        if !hdr.evo_clade_skip_max_scale.is_finite() || hdr.evo_clade_skip_max_scale <= 0.0 {
            return Err(PvvepError::InvalidDimensions(
                "invalid evo clade skip params",
            ));
        }
        check_u32_range(
            hdr.evo_clade_skip_hidden,
            1,
            PVVEP02_MAX_SKIP_HIDDEN,
            "evo_clade_skip_hidden",
        )?
    } else {
        usize::try_from(hdr.evo_clade_skip_hidden).unwrap_or(0)
    };
    Ok((pssm_skip_hidden, clade_skip_hidden))
}

fn validate_evo_payload_layout(
    hdr: &RawPvvep02Header,
    expected_evo_offset_u64: u64,
    use_pssm_skip: bool,
    use_pssm_blosum: bool,
    use_clade_skip: bool,
) -> Result<(usize, usize), PvvepError> {
    let expected_stride = compute_pvvep02_evo_member_stride_u64(
        hdr.evo_hidden_dim,
        hdr.evo_msg_dim,
        hdr.evo_ffn_dim,
        hdr.evo_j_head_hidden,
        hdr.evo_global_ctx_bottleneck,
        hdr.evo_num_layers,
        hdr.evo_node_in_dim,
        hdr.evo_edge_in_dim,
        use_pssm_skip,
        hdr.evo_pssm_skip_hidden,
        use_pssm_blosum,
        use_clade_skip,
        hdr.evo_clade_skip_hidden,
    )?;
    if hdr.evo_member_stride_bytes != expected_stride
        || !hdr
            .evo_member_stride_bytes
            .is_multiple_of(PVVEP02_ALIGN as u64)
        || hdr.evo_payload_offset != expected_evo_offset_u64
        || !hdr.evo_payload_offset.is_multiple_of(PVVEP02_ALIGN as u64)
    {
        return Err(PvvepError::InvalidDimensions(
            "evo_payload_offset or evo_member_stride_bytes mismatch",
        ));
    }
    let payload_offset = usize::try_from(hdr.evo_payload_offset)
        .map_err(|_| PvvepError::InvalidDimensions("evo_payload_offset exceeds usize"))?;
    let member_stride_bytes = usize::try_from(expected_stride)
        .map_err(|_| PvvepError::InvalidDimensions("evo_member_stride_bytes exceeds usize"))?;
    Ok((payload_offset, member_stride_bytes))
}

fn validate_evo_header_block(
    hdr: &RawPvvep02Header,
    expected_evo_offset_u64: u64,
) -> Result<Pvvep02EvoConfig, PvvepError> {
    let num_members = check_u32_range(
        hdr.num_members_evo,
        1,
        PVVEP02_MAX_MEMBERS,
        "num_members_evo",
    )?;
    let (hidden_dim, msg_dim, ffn_dim, j_head_hidden, global_ctx_bottleneck) = check_blis_5(
        hdr.evo_hidden_dim,
        hdr.evo_msg_dim,
        hdr.evo_ffn_dim,
        hdr.evo_j_head_hidden,
        hdr.evo_global_ctx_bottleneck,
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
        PVVEP02_EVO_NODE_IN_DIM,
        PVVEP02_EVO_NODE_IN_DIM,
        "evo_node_in_dim != 119",
    )?;
    let exp_edge = compute_pvvep02_evo_edge_in_dim(max_rel_pos);
    let edge_in_dim = check_u32_range(
        hdr.evo_edge_in_dim,
        exp_edge,
        exp_edge,
        "evo_edge_in_dim mismatch",
    )?;
    if !hdr.evo_ln_eps.is_finite() || hdr.evo_ln_eps <= 0.0 {
        return Err(PvvepError::InvalidDimensions(
            "evo_ln_eps must be finite > 0",
        ));
    }

    let use_pssm_skip = (hdr.flags & PVVEP02_FLAG_EVO_USE_PSSM_SKIP) != 0;
    let use_pssm_blosum = (hdr.flags & PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM) != 0;
    let use_js_shrink = (hdr.flags & PVVEP02_FLAG_EVO_USE_JS_SHRINK) != 0;
    let use_clade_skip = (hdr.flags & PVVEP02_FLAG_EVO_USE_CLADE_SKIP) != 0;
    let (pssm_skip_hidden, clade_skip_hidden) =
        validate_evo_skip_fields(hdr, use_pssm_skip, use_clade_skip)?;

    let pssm_blosum = use_pssm_blosum.then_some(Pvvep02PssmBlosumConfig {
        k_pssm: hdr.evo_pssm_blosum_k,
    });
    let js_shrink_k = use_js_shrink.then_some(hdr.evo_js_shrink_k);
    let (payload_offset, member_stride_bytes) = validate_evo_payload_layout(
        hdr,
        expected_evo_offset_u64,
        use_pssm_skip,
        use_pssm_blosum,
        use_clade_skip,
    )?;

    Ok(Pvvep02EvoConfig {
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
        use_pssm_skip,
        pssm_skip_hidden,
        pssm_skip_eps: hdr.evo_pssm_skip_eps,
        pssm_skip_max_scale: hdr.evo_pssm_skip_max_scale,
        pssm_blosum,
        js_shrink_k,
        use_clade_skip,
        clade_skip_hidden,
        clade_skip_max_scale: hdr.evo_clade_skip_max_scale,
        ln_eps: hdr.evo_ln_eps,
        payload_offset,
        member_stride_bytes,
    })
}

fn validate_v2_header_meta(hdr: &RawPvvep02Header) -> Result<Pvvep02FusionConfig, PvvepError> {
    if hdr.magic != PVVEP02_MAGIC {
        return Err(PvvepError::InvalidMagic(hdr.magic));
    }
    if hdr.version != PVVEP02_VERSION {
        return Err(PvvepError::UnsupportedVersion {
            found: hdr.version,
            expected: PVVEP02_VERSION,
        });
    }
    if (hdr.flags & !PVVEP02_KNOWN_FLAGS_MASK) != 0 {
        return Err(PvvepError::UnsupportedFlags(hdr.flags));
    }
    if hdr.reserved.iter().any(|&b| b != 0) || hdr.s3d_reserved_u32 != 0 {
        return Err(PvvepError::NonZeroReservedBytes);
    }
    if hdr.s3d_aux_heads_exported != 0 {
        return Err(PvvepError::AuxHeadsExportedNotZero(
            hdr.s3d_aux_heads_exported,
        ));
    }
    let fusion_mode = Pvvep02FusionMode::from_u32(hdr.fusion_mode)
        .ok_or(PvvepError::UnsupportedFusionMode(hdr.fusion_mode))?;
    let ensemble_mode = PvvepEnsembleMode::from_u32(hdr.ensemble_combine_mode).ok_or(
        PvvepError::UnsupportedEnsembleMode(hdr.ensemble_combine_mode),
    )?;
    if hdr.weight_dtype != PVVEP02_WEIGHT_DTYPE_FP32_BLIS {
        return Err(PvvepError::UnsupportedWeightDtype(hdr.weight_dtype));
    }
    if !hdr.fusion_weight.is_finite()
        || hdr.fusion_weight < 0.0
        || !hdr.neff_ramp_k.is_finite()
        || hdr.neff_ramp_k <= 0.0
        || !hdr.rms_eps.is_finite()
        || hdr.rms_eps <= 0.0
        || !hdr.rms_min_scale.is_finite()
        || hdr.rms_min_scale <= 0.0
    {
        return Err(PvvepError::InvalidDimensions(
            "invalid fusion hyperparameters",
        ));
    }
    if hdr.payload_offset != PVVEP02_HEADER_BYTES as u64 {
        return Err(PvvepError::InvalidDimensions("payload_offset != 512"));
    }
    Ok(Pvvep02FusionConfig {
        fusion_mode,
        ensemble_mode,
        fusion_weight: hdr.fusion_weight,
        neff_ramp_k: hdr.neff_ramp_k,
        rms_eps: hdr.rms_eps,
        rms_min_scale: hdr.rms_min_scale,
    })
}

fn validate_evo_v21_extension_flags(
    hdr: &RawPvvep02Header,
    n_evo: usize,
) -> Result<(), PvvepError> {
    if n_evo == 0
        && (hdr.flags
            & (PVVEP02_FLAG_EVO_USE_PSSM_SKIP
                | PVVEP02_FLAG_EVO_USE_CLADE_SKIP
                | PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM
                | PVVEP02_FLAG_EVO_USE_JS_SHRINK))
            != 0
    {
        return Err(PvvepError::UnsupportedFlags(hdr.flags));
    }
    let use_pssm_skip_flag = (hdr.flags & PVVEP02_FLAG_EVO_USE_PSSM_SKIP) != 0;
    let use_pssm_blosum_flag = (hdr.flags & PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM) != 0;
    let use_js_shrink_flag = (hdr.flags & PVVEP02_FLAG_EVO_USE_JS_SHRINK) != 0;
    if use_pssm_blosum_flag && !use_pssm_skip_flag {
        return Err(PvvepError::UnsupportedFlags(hdr.flags));
    }
    if use_pssm_blosum_flag {
        if !hdr.evo_pssm_blosum_k.is_finite() || hdr.evo_pssm_blosum_k <= 0.0_f32 {
            return Err(PvvepError::InvalidDimensions(
                "evo_pssm_blosum_k must be finite > 0 when EVO_USE_PSSM_BLOSUM is set",
            ));
        }
    } else if hdr.evo_pssm_blosum_k != 0.0_f32 {
        return Err(PvvepError::InvalidDimensions(
            "evo_pssm_blosum_k must be 0.0 when EVO_USE_PSSM_BLOSUM is unset",
        ));
    }
    if use_js_shrink_flag {
        if !hdr.evo_js_shrink_k.is_finite() || hdr.evo_js_shrink_k <= 0.0_f32 {
            return Err(PvvepError::InvalidDimensions(
                "evo_js_shrink_k must be finite > 0 when EVO_USE_JS_SHRINK is set",
            ));
        }
    } else if hdr.evo_js_shrink_k != 0.0_f32 {
        return Err(PvvepError::InvalidDimensions(
            "evo_js_shrink_k must be 0.0 when EVO_USE_JS_SHRINK is unset",
        ));
    }
    Ok(())
}

fn validate_v2_header_fields(hdr: &RawPvvep02Header) -> Result<Pvvep02Config, PvvepError> {
    let fusion = validate_v2_header_meta(hdr)?;

    let n_3d = check_u32_range(hdr.num_members_3d, 0, PVVEP02_MAX_MEMBERS, "num_members_3d")?;
    let n_evo = check_u32_range(
        hdr.num_members_evo,
        0,
        PVVEP02_MAX_MEMBERS,
        "num_members_evo",
    )?;
    if n_3d == 0 && n_evo == 0 {
        return Err(PvvepError::InvalidDimensions(
            "PVVEP02 requires at least one Struct3d or Evo member",
        ));
    }
    let has_s3d_flag = (hdr.flags & PVVEP02_FLAG_HAS_STRUCT3D) != 0;
    let has_evo_flag = (hdr.flags & PVVEP02_FLAG_HAS_EVO) != 0;
    if has_s3d_flag != (n_3d > 0) || has_evo_flag != (n_evo > 0) {
        return Err(PvvepError::UnsupportedFlags(hdr.flags));
    }
    validate_evo_v21_extension_flags(hdr, n_evo)?;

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
        PVVEP02_HEADER_BYTES as u64
    };

    let evo_cfg = if n_evo > 0 {
        Some(validate_evo_header_block(hdr, expected_evo_off)?)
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
        || !hdr.payload_bytes.is_multiple_of(PVVEP02_ALIGN as u64)
    {
        return Err(PvvepError::InvalidDimensions("payload_bytes mismatch"));
    }

    Ok(Pvvep02Config {
        flags: hdr.flags,
        struct3d: s3d_cfg,
        evo: evo_cfg,
        fusion,
    })
}

fn parse_s3d_member(
    bytes: &[u8],
    member_idx: usize,
    verify: bool,
    cfg: Pvvep02Struct3dConfig,
) -> Result<Pvvep02Struct3dMemberView<'_>, PvvepError> {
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
    let head_j2 = cur.next_linear(NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, true)?;
    let head_indel_hmm = cur.next_linear(PVVEP02_NUM_INDEL_HMM_CHANNELS, d, true)?;
    let head_ins_aa = cur.next_linear(NUM_AA_CHANNELS, d, true)?;

    if cur.cursor() != cur.bytes_len() {
        return Err(PvvepError::InvalidDimensions("s3d member cursor != stride"));
    }

    Ok(Pvvep02Struct3dMemberView {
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
        head_ins_aa,
    })
}

fn parse_evo_member(
    bytes: &[u8],
    member_idx: usize,
    verify: bool,
    cfg: Pvvep02EvoConfig,
) -> Result<Pvvep02EvoMemberView<'_>, PvvepError> {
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
    let head_j2 = cur.next_linear(NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, true)?;
    let head_indel_hmm = cur.next_linear(PVVEP02_NUM_INDEL_HMM_CHANNELS, d, true)?;
    let head_ins_aa = cur.next_linear(NUM_AA_CHANNELS, d, true)?;

    let (pssm_skip, pssm_blosum_logits) = if cfg.use_pssm_skip {
        let shell_logits = cur.next_f32(NUM_PHYLO_SHELLS)?;
        let gate_fc1 = cur.next_linear(cfg.pssm_skip_hidden, PVVEP02_EVO_SKIP_GATE_IN_DIM, true)?;
        let gate_fc2 = cur.next_linear(1, cfg.pssm_skip_hidden, true)?;
        let blosum_logits = if cfg.pssm_blosum.is_some() {
            Some(cur.next_f32(NUM_AA_CHANNELS * NUM_AA_CHANNELS)?)
        } else {
            None
        };
        (
            Some(Pvvep02PssmSkipView {
                shell_logits,
                gate_fc1,
                gate_fc2,
            }),
            blosum_logits,
        )
    } else {
        (None, None)
    };

    let clade_skip = if cfg.use_clade_skip {
        let gate_fc1 =
            cur.next_linear(cfg.clade_skip_hidden, PVVEP02_EVO_SKIP_GATE_IN_DIM, true)?;
        let gate_fc2 = cur.next_linear(2, cfg.clade_skip_hidden, true)?;
        Some(Pvvep02CladeSkipView { gate_fc1, gate_fc2 })
    } else {
        None
    };

    if cur.cursor() != cur.bytes_len() {
        return Err(PvvepError::InvalidDimensions("evo member cursor != stride"));
    }

    Ok(Pvvep02EvoMemberView {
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
        head_ins_aa,
        pssm_skip,
        pssm_blosum_logits,
        clade_skip,
    })
}

/// Performs one-time fail-closed validation of a 64-byte-aligned `PVVEP02` byte slice and
/// returns a reusable [`Pvvep02WeightsProof`] for `< 1 µs` [`Pvvep02WeightsView::from_validated_bytes`].
pub fn validate_pvvep02_bytes(bytes: &[u8]) -> Result<Pvvep02WeightsProof, PvvepError> {
    if bytes.len() < PVVEP02_HEADER_BYTES {
        return Err(PvvepError::BufferTooShort {
            actual: bytes.len(),
            min_required: PVVEP02_HEADER_BYTES,
        });
    }
    check_64b_ptr_alignment(bytes)?;
    let hdr = cast_v2_header_ref(bytes)?;
    if hdr.magic != PVVEP02_MAGIC {
        return Err(PvvepError::InvalidMagic(hdr.magic));
    }
    let actual_hdr_crc = compute_pvvep02_header_crc32c(&bytes[..PVVEP02_HEADER_BYTES]);
    if actual_hdr_crc != hdr.header_crc32c {
        return Err(PvvepError::HeaderCrcMismatch {
            stored: hdr.header_crc32c,
            actual: actual_hdr_crc,
        });
    }
    let config = validate_v2_header_fields(hdr)?;
    let expected_total_u64 = hdr
        .payload_offset
        .checked_add(hdr.payload_bytes)
        .ok_or(PvvepError::InvalidDimensions("total file size overflow"))?;
    let expected_len = usize::try_from(expected_total_u64)
        .map_err(|_| PvvepError::InvalidDimensions("total size exceeds platform usize"))?;
    if bytes.len() != expected_len {
        return Err(PvvepError::LengthMismatch {
            actual: bytes.len(),
            expected: expected_total_u64,
        });
    }

    let payload = &bytes[PVVEP02_HEADER_BYTES..expected_len];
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
            let _ = parse_evo_member(member_slice, m_idx, true, evo_cfg)?;
        }
    }

    Ok(Pvvep02WeightsProof {
        config,
        expected_len,
        header_crc32c: hdr.header_crc32c,
        payload_crc32c: hdr.payload_crc32c,
        payload_sha256: hdr.payload_sha256,
    })
}

/// Unified fail-closed validator accepting either `PVVEP01` or `PVVEP02` 64-byte-aligned images.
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
    } else if magic == PVVEP02_MAGIC {
        validate_pvvep02_bytes(bytes).map(PvvepAnyWeightsProof::V2)
    } else {
        Err(PvvepError::InvalidMagic(magic))
    }
}

/// Configuration for deterministic synthetic `PVVEP02` buffer construction in unit tests.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Test fixture spec mirrors independent PVVEP02 wire feature flag bits"
)]
#[derive(Copy, Clone, Debug)]
pub struct SyntheticPvvep02Spec {
    pub num_members_3d: usize,
    pub num_members_evo: usize,
    pub hidden_dim: usize,
    pub s3d_num_layers: usize,
    pub evo_num_layers: usize,
    pub k_neighbors: usize,
    pub partner_k_neighbors: usize,
    pub evo_use_pssm_skip: bool,
    pub evo_use_pssm_blosum: bool,
    pub evo_pssm_blosum_k: f32,
    pub evo_use_js_shrink: bool,
    pub evo_js_shrink_k: f32,
    pub evo_use_clade_skip: bool,
    pub fusion_mode: Pvvep02FusionMode,
    pub fusion_weight: f32,
    pub neff_ramp_k: f32,
    pub seed: u64,
}

impl Default for SyntheticPvvep02Spec {
    fn default() -> Self {
        Self {
            num_members_3d: 1,
            num_members_evo: 1,
            hidden_dim: 32,
            s3d_num_layers: 2,
            evo_num_layers: 2,
            k_neighbors: 16,
            partner_k_neighbors: 4,
            evo_use_pssm_skip: true,
            evo_use_pssm_blosum: false,
            evo_pssm_blosum_k: PVVEP02_DEFAULT_PSSM_BLOSUM_K,
            evo_use_js_shrink: false,
            evo_js_shrink_k: PVVEP02_DEFAULT_JS_SHRINK_K,
            evo_use_clade_skip: true,
            fusion_mode: Pvvep02FusionMode::PerResidueConvex,
            fusion_weight: PVVEP02_DEFAULT_FUSION_WEIGHT,
            neff_ramp_k: PVVEP02_DEFAULT_NEFF_RAMP_K,
            seed: 42,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Synthetic member emitter matching exact PVVEP02 BLIS slab order"
)]
fn push_synthetic_v2_backbone_and_heads(
    rng: &mut SyntheticRng,
    payload: &mut Vec<u8>,
    hidden_dim: usize,
    msg_dim: usize,
    ffn_dim: usize,
    j_head_hidden: usize,
    gb: usize,
    num_layers: usize,
    node_in_dim: usize,
    edge_in_dim: usize,
) {
    rng.push_lin(payload, hidden_dim, node_in_dim, true);
    rng.push_ln(payload, hidden_dim);
    rng.push_lin(payload, hidden_dim, edge_in_dim, true);
    rng.push_ln(payload, hidden_dim);

    for _ in 0..num_layers {
        rng.push_mpnn_layer(payload, hidden_dim, msg_dim, ffn_dim, gb);
    }

    rng.push_ln(payload, hidden_dim);
    rng.push_ln(payload, hidden_dim);
    rng.push_lin(payload, NUM_AA_CHANNELS, hidden_dim, true);
    rng.push_lin(payload, j_head_hidden, hidden_dim, true);
    rng.push_lin(
        payload,
        NUM_AA_CHANNELS * NUM_AA_CHANNELS,
        j_head_hidden,
        true,
    );
    rng.push_lin(payload, PVVEP02_NUM_INDEL_HMM_CHANNELS, hidden_dim, true);
    rng.push_lin(payload, NUM_AA_CHANNELS, hidden_dim, true);
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Synthetic test builder dimensions are small (< 4096)"
)]
fn populate_synthetic_s3d_header_fields(
    hdr: &mut RawPvvep02Header,
    spec: SyntheticPvvep02Spec,
    s3d_edge_in: usize,
) {
    let d = spec.hidden_dim as u32;
    hdr.s3d_hidden_dim = d;
    hdr.s3d_msg_dim = d * 2;
    hdr.s3d_ffn_dim = d * 4;
    hdr.s3d_j_head_hidden = d * 2;
    hdr.s3d_global_ctx_bottleneck = 16;
    hdr.s3d_num_layers = spec.s3d_num_layers as u32;
    hdr.s3d_k_neighbors = spec.k_neighbors as u32;
    hdr.s3d_partner_k_neighbors = spec.partner_k_neighbors as u32;
    hdr.s3d_max_partner_nodes = PVVEP02_MAX_PARTNER_RESIDUES as u32;
    hdr.s3d_node_in_dim = PVVEP02_STRUCT3D_NODE_IN_DIM as u32;
    hdr.s3d_edge_in_dim = s3d_edge_in as u32;
    hdr.s3d_num_rbf = VEP_DEFAULT_NUM_RBF as u32;
    hdr.s3d_max_rel_pos = VEP_DEFAULT_MAX_REL_POS as u32;
    hdr.s3d_ln_eps = PVVEP_DEFAULT_LN_EPS;
    hdr.s3d_rbf_d_min = VEP_RBF_D_MIN;
    hdr.s3d_rbf_d_max = VEP_RBF_D_MAX;
    hdr.s3d_partner_cutoff_angstrom = PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM;
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Synthetic test builder dimensions are small (< 4096)"
)]
fn populate_synthetic_evo_header_fields(
    hdr: &mut RawPvvep02Header,
    spec: SyntheticPvvep02Spec,
    evo_edge_in: usize,
) {
    let d = spec.hidden_dim as u32;
    hdr.evo_hidden_dim = d;
    hdr.evo_msg_dim = d * 2;
    hdr.evo_ffn_dim = d * 4;
    hdr.evo_j_head_hidden = d * 2;
    hdr.evo_global_ctx_bottleneck = 16;
    hdr.evo_num_layers = spec.evo_num_layers as u32;
    hdr.evo_k_neighbors = spec.k_neighbors as u32;
    hdr.evo_node_in_dim = PVVEP02_EVO_NODE_IN_DIM as u32;
    hdr.evo_edge_in_dim = evo_edge_in as u32;
    hdr.evo_max_rel_pos = VEP_DEFAULT_MAX_REL_POS as u32;
    hdr.evo_ln_eps = PVVEP_DEFAULT_LN_EPS;
    if spec.evo_use_pssm_skip {
        hdr.evo_pssm_skip_hidden = PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN as u32;
        hdr.evo_pssm_skip_eps = PVVEP02_DEFAULT_PSSM_SKIP_EPS;
        hdr.evo_pssm_skip_max_scale = PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE;
    }
    if spec.evo_use_clade_skip {
        hdr.evo_clade_skip_hidden = PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN as u32;
        hdr.evo_clade_skip_max_scale = PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE;
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Populates all 512B RawPvvep02Header fields for deterministic synthetic test fixtures"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Synthetic test builder dimensions are small (< 4096)"
)]
fn build_synthetic_pvvep02_header(
    spec: SyntheticPvvep02Spec,
    payload: &[u8],
    s3d_off: usize,
    s3d_stride: usize,
    evo_off: usize,
    evo_stride: usize,
    s3d_edge_in: usize,
    evo_edge_in: usize,
) -> RawPvvep02Header {
    let has_3d = spec.num_members_3d > 0;
    let has_evo = spec.num_members_evo > 0;
    let use_pssm = has_evo && spec.evo_use_pssm_skip;
    let use_blosum = use_pssm && spec.evo_use_pssm_blosum;
    let use_js = has_evo && spec.evo_use_js_shrink;
    let use_clade = has_evo && spec.evo_use_clade_skip;

    let mut flags = 0u32;
    if has_3d {
        flags |= PVVEP02_FLAG_HAS_STRUCT3D;
    }
    if has_evo {
        flags |= PVVEP02_FLAG_HAS_EVO;
    }
    if use_pssm {
        flags |= PVVEP02_FLAG_EVO_USE_PSSM_SKIP;
    }
    if use_clade {
        flags |= PVVEP02_FLAG_EVO_USE_CLADE_SKIP;
    }
    if use_blosum {
        flags |= PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM;
    }
    if use_js {
        flags |= PVVEP02_FLAG_EVO_USE_JS_SHRINK;
    }

    let payload_crc = crc32c::crc32c(payload);
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    let payload_sha256 = sha.finalize_raw();

    let mut hdr = RawPvvep02Header {
        magic: PVVEP02_MAGIC,
        version: PVVEP02_VERSION,
        flags,
        payload_offset: PVVEP02_HEADER_BYTES as u64,
        payload_bytes: payload.len() as u64,
        s3d_payload_offset: s3d_off as u64,
        s3d_member_stride_bytes: s3d_stride as u64,
        evo_payload_offset: evo_off as u64,
        evo_member_stride_bytes: evo_stride as u64,
        payload_crc32c: payload_crc,
        payload_sha256,
        num_members_3d: spec.num_members_3d as u32,
        s3d_hidden_dim: if has_3d { d } else { 0 },
        s3d_msg_dim: if has_3d { m } else { 0 },
        s3d_ffn_dim: if has_3d { ffn } else { 0 },
        s3d_j_head_hidden: if has_3d { jh } else { 0 },
        s3d_global_ctx_bottleneck: if has_3d { gb } else { 0 },
        s3d_num_layers: if has_3d {
            spec.s3d_num_layers as u32
        } else {
            0
        },
        s3d_k_neighbors: if has_3d { spec.k_neighbors as u32 } else { 0 },
        s3d_partner_k_neighbors: if has_3d {
            spec.partner_k_neighbors as u32
        } else {
            0
        },
        s3d_max_partner_nodes: if has_3d {
            PVVEP02_MAX_PARTNER_RESIDUES as u32
        } else {
            0
        },
        s3d_node_in_dim: if has_3d {
            PVVEP02_STRUCT3D_NODE_IN_DIM as u32
        } else {
            0
        },
        s3d_edge_in_dim: if has_3d { s3d_edge_in as u32 } else { 0 },
        s3d_num_rbf: if has_3d {
            VEP_DEFAULT_NUM_RBF as u32
        } else {
            0
        },
        s3d_max_rel_pos: if has_3d {
            VEP_DEFAULT_MAX_REL_POS as u32
        } else {
            0
        },
        s3d_aux_heads_exported: 0,
        s3d_reserved_u32: 0,
        s3d_ln_eps: if has_3d { PVVEP_DEFAULT_LN_EPS } else { 0.0 },
        s3d_rbf_d_min: if has_3d { VEP_RBF_D_MIN } else { 0.0 },
        s3d_rbf_d_max: if has_3d { VEP_RBF_D_MAX } else { 0.0 },
        s3d_partner_cutoff_angstrom: if has_3d {
            PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM
        } else {
            0.0
        },
        num_members_evo: spec.num_members_evo as u32,
        evo_hidden_dim: if has_evo { d } else { 0 },
        evo_msg_dim: if has_evo { m } else { 0 },
        evo_ffn_dim: if has_evo { ffn } else { 0 },
        evo_j_head_hidden: if has_evo { jh } else { 0 },
        evo_global_ctx_bottleneck: if has_evo { gb } else { 0 },
        evo_num_layers: if has_evo {
            spec.evo_num_layers as u32
        } else {
            0
        },
        evo_k_neighbors: if has_evo { spec.k_neighbors as u32 } else { 0 },
        evo_node_in_dim: if has_evo {
            PVVEP02_EVO_NODE_IN_DIM as u32
        } else {
            0
        },
        evo_edge_in_dim: if has_evo { evo_edge_in as u32 } else { 0 },
        evo_max_rel_pos: if has_evo {
            VEP_DEFAULT_MAX_REL_POS as u32
        } else {
            0
        },
        evo_pssm_skip_hidden: if use_pssm {
            PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN as u32
        } else {
            0
        },
        evo_clade_skip_hidden: if use_clade {
            PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN as u32
        } else {
            0
        },
        evo_ln_eps: if has_evo { PVVEP_DEFAULT_LN_EPS } else { 0.0 },
        evo_pssm_skip_eps: if use_pssm {
            PVVEP02_DEFAULT_PSSM_SKIP_EPS
        } else {
            0.0
        },
        evo_pssm_skip_max_scale: if use_pssm {
            PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE
        } else {
            0.0
        },
        evo_clade_skip_max_scale: if use_clade {
            PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE
        } else {
            0.0
        },
        fusion_mode: u32::from(spec.fusion_mode as u8),
        ensemble_combine_mode: PVVEP02_ENSEMBLE_MEAN_POTTS,
        weight_dtype: PVVEP02_WEIGHT_DTYPE_FP32_BLIS,
        fusion_weight: spec.fusion_weight,
        neff_ramp_k: spec.neff_ramp_k,
        rms_eps: PVVEP02_DEFAULT_RMS_EPS,
        rms_min_scale: PVVEP02_DEFAULT_RMS_MIN_SCALE,
        evo_pssm_blosum_k: if use_blosum {
            spec.evo_pssm_blosum_k
        } else {
            0.0
        },
        evo_js_shrink_k: if use_js { spec.evo_js_shrink_k } else { 0.0 },
        reserved: [0u8; PVVEP02_HEADER_RESERVED_BYTES],
    };
    if has_3d {
        populate_synthetic_s3d_header_fields(&mut hdr, spec, s3d_edge_in);
    }
    if has_evo {
        populate_synthetic_evo_header_fields(&mut hdr, spec, evo_edge_in);
    }
    hdr.header_crc32c = compute_pvvep02_header_crc32c(bytemuck::bytes_of(&hdr));
    hdr
}

fn push_synthetic_evo_skips(
    spec: SyntheticPvvep02Spec,
    rng: &mut SyntheticRng,
    payload: &mut Vec<u8>,
) {
    if spec.evo_use_pssm_skip {
        let logits: Vec<f32> = (0..NUM_PHYLO_SHELLS).map(|_| rng.next_f32(0.15)).collect();
        SyntheticRng::push_f32_slab(payload, &logits);
        rng.push_lin(
            payload,
            PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN,
            PVVEP02_EVO_SKIP_GATE_IN_DIM,
            true,
        );
        rng.push_lin(payload, 1, PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN, true);
        if spec.evo_use_pssm_blosum {
            let mut blosum_logits = Vec::with_capacity(NUM_AA_CHANNELS * NUM_AA_CHANNELS);
            for a in 0..NUM_AA_CHANNELS {
                for b in 0..NUM_AA_CHANNELS {
                    let base = if a == b { 1.5_f32 } else { -0.5_f32 };
                    blosum_logits.push(base + rng.next_f32(0.25));
                }
            }
            SyntheticRng::push_f32_slab(payload, &blosum_logits);
        }
    }
    if spec.evo_use_clade_skip {
        rng.push_lin(
            payload,
            PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN,
            PVVEP02_EVO_SKIP_GATE_IN_DIM,
            true,
        );
        rng.push_lin(payload, 2, PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN, true);
    }
}

/// Builds a deterministic, valid 64B-aligned `PVVEP02` synthetic buffer for unit tests covering
/// Struct3d-only, Evo-only, dual-tower ensembles, PSSM/Clade/BLOSUM skips, JS shrinkage, and fail-closed corruption.
#[must_use]
pub fn build_synthetic_pvvep02_buf(spec: SyntheticPvvep02Spec) -> AlignedPvvepBuf {
    let d = spec.hidden_dim;
    let m = d * 2;
    let ffn = d * 4;
    let jh = d * 2;
    let gb = 16usize;
    let s3d_edge_in =
        compute_pvvep02_struct3d_edge_in_dim(VEP_DEFAULT_NUM_RBF, VEP_DEFAULT_MAX_REL_POS);
    let evo_edge_in = compute_pvvep02_evo_edge_in_dim(VEP_DEFAULT_MAX_REL_POS);

    let mut rng = SyntheticRng(spec.seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut payload: Vec<u8> = Vec::new();

    let s3d_off = if spec.num_members_3d > 0 {
        PVVEP02_HEADER_BYTES
    } else {
        0
    };
    let mut s3d_stride = 0usize;
    for idx in 0..spec.num_members_3d {
        let start = payload.len();
        push_synthetic_v2_backbone_and_heads(
            &mut rng,
            &mut payload,
            d,
            m,
            ffn,
            jh,
            gb,
            spec.s3d_num_layers,
            PVVEP02_STRUCT3D_NODE_IN_DIM,
            s3d_edge_in,
        );
        if idx == 0 {
            s3d_stride = payload.len() - start;
        }
    }

    let evo_off = if spec.num_members_evo > 0 {
        PVVEP02_HEADER_BYTES + payload.len()
    } else {
        0
    };
    let mut evo_stride = 0usize;
    for idx in 0..spec.num_members_evo {
        let start = payload.len();
        push_synthetic_v2_backbone_and_heads(
            &mut rng,
            &mut payload,
            d,
            m,
            ffn,
            jh,
            gb,
            spec.evo_num_layers,
            PVVEP02_EVO_NODE_IN_DIM,
            evo_edge_in,
        );
        push_synthetic_evo_skips(spec, &mut rng, &mut payload);
        if idx == 0 {
            evo_stride = payload.len() - start;
        }
    }

    let hdr = build_synthetic_pvvep02_header(
        spec,
        &payload,
        s3d_off,
        s3d_stride,
        evo_off,
        evo_stride,
        s3d_edge_in,
        evo_edge_in,
    );
    let mut full = Vec::with_capacity(PVVEP02_HEADER_BYTES + payload.len());
    full.extend_from_slice(bytemuck::bytes_of(&hdr));
    full.extend_from_slice(&payload);
    AlignedPvvepBuf::from_slice(&full)
}
