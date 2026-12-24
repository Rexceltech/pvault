//! Zero-Copy 64-Byte-Aligned `512 B` `PVTOPO05` Binary Format, Two-Stage Proof-Token Validator &
//! Safe `AlignedPvTopoBuf` (`pvault_core::biophysics::pvtopo::format`,
//! `INV-TOPO-V5-WIRE-AND-PARITY-7`).

use super::types::{
    LatentCrfState, PVTOPO_ALIGN, PVTOPO_ALL_VALID_LATENT_CRF_MASK,
    PVTOPO_DEFAULT_GLOBAL_CTX_BLOCK_MASK, PVTOPO_DEFAULT_GLOBAL_CTX_BOTTLENECK,
    PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK, PVTOPO_DEFAULT_MIN_TM_DURATION_AA, PVTOPO_FEATURE_DIM,
    PVTOPO_FLAG_LOC10_GLOBAL_CTX, PVTOPO_HEADER_BYTES, PVTOPO_HEADER_CRC_END,
    PVTOPO_HEADER_CRC_OFFSET, PVTOPO_LINEAGE_TAX6_CHANNELS, PVTOPO_MAGIC, PVTOPO_MAX_BIGRU_HIDDEN,
    PVTOPO_MAX_BLOCKS, PVTOPO_MAX_CHANNELS, PVTOPO_MAX_EXPAND_RATIO, PVTOPO_MAX_KERNEL_SIZE,
    PVTOPO_MAX_MEMBERS, PVTOPO_MAX_MIN_TM_DURATION_AA, PVTOPO_NUM_LATENT_CRF_STATES,
    PVTOPO_NUM_LOC_CLASSES, PVTOPO_NUM_MEM_ASSOC, PVTOPO_TEMP_MAX, PVTOPO_TEMP_MIN,
    PVTOPO_V5_CANONICAL_FLAGS, PVTOPO_V5_VALID_FLAGS_MASK, PVTOPO_VERSION_V5,
    PVTOPO_WEIGHT_DTYPE_F32, PvTopoArchId, PvTopoError, TemperatureTableKind,
};
use crate::sha256::Sha256Hasher;

const S_LATENT: usize = PVTOPO_NUM_LATENT_CRF_STATES;
const TAX6_N: usize = PVTOPO_LINEAGE_TAX6_CHANNELS;
const LOC10_N: usize = PVTOPO_NUM_LOC_CLASSES;
const MEM4_N: usize = PVTOPO_NUM_MEM_ASSOC;

/// Exact 512-byte (8 × 64 B) naturally aligned `#[repr(C, align(64))]` wire header matching
/// `pvault/scripts/topo_train/constants.py::PVTOPO05_HEADER_FORMAT` byte-for-byte with zero
/// implicit padding.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvTopo5Header {
    pub magic: [u8; 8],
    pub version: u32,
    pub arch_id: u32,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub member_stride_bytes: u64,
    pub payload_crc32c: u32,
    pub header_crc32c: u32,
    pub payload_sha256: [u8; 32],
    pub crf_temperatures_f32: [f32; 4],
    pub loc10_temperatures_f32: [[f32; LOC10_N]; 4],
    pub memassoc4_temperatures_f32: [[f32; MEM4_N]; 4],
    pub legal_start_mask: u32,
    pub legal_end_mask: u32,
    pub next_state_masks: [u32; S_LATENT],
    pub layer_norm_eps: f32,
    pub flags: u32,
    pub dilations: [u16; PVTOPO_MAX_BLOCKS],
    pub input_dim: u16,
    pub channels: u16,
    pub bigru_hidden: u16,
    pub num_members: u8,
    pub num_states: u8,
    pub num_loc_classes: u8,
    pub num_mem_assoc: u8,
    pub stem_k1: u8,
    pub stem_k2: u8,
    pub kernel_size: u8,
    pub num_blocks: u8,
    pub expand_ratio: u8,
    pub min_tm_duration_aa: u8,
    pub global_ctx_block_mask: u8,
    pub global_ctx_bottleneck: u8,
    pub loc_head_bottleneck: u8,
    pub weight_dtype: u8,
    pub reserved: [u8; 48],
}

const _: () = assert!(core::mem::size_of::<RawPvTopo5Header>() == PVTOPO_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawPvTopo5Header>() == PVTOPO_ALIGN);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, magic) == 0);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, version) == 8);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, arch_id) == 12);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, payload_offset) == 16);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, payload_bytes) == 24);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, member_stride_bytes) == 32);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, payload_crc32c) == 40);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, header_crc32c) == 44);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, payload_sha256) == 48);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, crf_temperatures_f32) == 80);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, loc10_temperatures_f32) == 96);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, memassoc4_temperatures_f32) == 256);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, legal_start_mask) == 320);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, legal_end_mask) == 324);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, next_state_masks) == 328);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, layer_norm_eps) == 420);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, flags) == 424);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, dilations) == 428);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, input_dim) == 444);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, channels) == 446);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, bigru_hidden) == 448);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, num_members) == 450);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, num_states) == 451);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, num_loc_classes) == 452);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, num_mem_assoc) == 453);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, stem_k1) == 454);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, stem_k2) == 455);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, kernel_size) == 456);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, num_blocks) == 457);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, expand_ratio) == 458);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, min_tm_duration_aa) == 459);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, global_ctx_block_mask) == 460);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, global_ctx_bottleneck) == 461);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, loc_head_bottleneck) == 462);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, weight_dtype) == 463);
const _: () = assert!(core::mem::offset_of!(RawPvTopo5Header, reserved) == 464);

/// Computes the exact 508-byte `header_crc32c` over `header[0..44] || header[48..512]` matching
/// `export_pvtopo.py` (`crc32c(buf[48:512], init=crc32c(buf[0:44]))`).
#[inline]
#[must_use]
pub fn compute_header_crc32c(header_bytes: &[u8]) -> u32 {
    let prefix = crc32c::crc32c(&header_bytes[0..PVTOPO_HEADER_CRC_OFFSET]);
    crc32c::crc32c_append(
        prefix,
        &header_bytes[PVTOPO_HEADER_CRC_END..PVTOPO_HEADER_BYTES],
    )
}

/// Validated architectural hyperparameters extracted from [`RawPvTopo5Header`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PvTopoConfig {
    pub format_version: u32,
    pub arch_id: PvTopoArchId,
    pub num_members: usize,
    pub input_dim: usize,
    pub channels: usize,
    pub bigru_hidden: usize,
    pub stem_k1: usize,
    pub stem_k2: usize,
    pub kernel_size: usize,
    pub num_blocks: usize,
    pub expand_ratio: usize,
    pub dilations: [usize; PVTOPO_MAX_BLOCKS],
    pub layer_norm_eps: f32,
    pub member_stride_bytes: usize,
    pub min_tm_duration_aa: usize,
    pub global_ctx_block_mask: u8,
    pub global_ctx_bottleneck: usize,
    pub loc_head_bottleneck: usize,
    pub flags: u32,
}

impl PvTopoConfig {
    /// Active dilation factors (`len == num_blocks`).
    #[inline]
    #[must_use]
    pub fn active_dilations(&self) -> &[usize] {
        &self.dilations[..self.num_blocks]
    }

    /// Returns `true` iff block `b` carries a `MaskedGlobalContextGate` `FiLM` module.
    #[inline]
    #[must_use]
    pub const fn block_has_global_ctx(&self, b: usize) -> bool {
        b < PVTOPO_MAX_BLOCKS && ((self.global_ctx_block_mask >> b) & 1) != 0
    }

    /// Output dimension of the trunk (`2 * bigru_hidden` when `BiGRU` is present, else `channels`).
    #[inline]
    #[must_use]
    pub const fn trunk_dim(&self) -> usize {
        if self.bigru_hidden > 0 {
            2 * self.bigru_hidden
        } else {
            self.channels
        }
    }

    /// Returns `true` iff `PVTOPO_FLAG_LOC10_GLOBAL_CTX` (bit 10) is set (`loc_fc1` input `3*D + 6`).
    #[inline]
    #[must_use]
    pub const fn use_loc_global_ctx(&self) -> bool {
        (self.flags & PVTOPO_FLAG_LOC10_GLOBAL_CTX) != 0
    }

    /// Input dimension of `loc_head.loc_fc1` (`(3*D if use_loc_global_ctx else D) + 6`).
    #[inline]
    #[must_use]
    pub const fn loc_fc1_in_dim(&self) -> usize {
        let d = self.trunk_dim();
        (if self.use_loc_global_ctx() { 3 * d } else { d }) + TAX6_N
    }
}

/// Validated 23-state Latent Region Sub-State graph-disjoint CRF transition grammar (`PVTOPO05`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PvTopoGrammar {
    pub legal_start_mask: u32,
    pub legal_end_mask: u32,
    pub next_state_masks: [u32; S_LATENT],
}

const fn state_bit(s: LatentCrfState) -> u32 {
    1u32 << (s as u32)
}

impl PvTopoGrammar {
    /// Canonical 23-state Latent Region Sub-State graph-disjoint CRF grammar matching
    /// `CrfGrammar.latent23()` bit-for-bit.
    pub const CANONICAL: Self = {
        use LatentCrfState as S;
        Self {
            legal_start_mask: state_bit(S::Inside)
                | state_bit(S::Outside)
                | state_bit(S::OmpPeriplasm)
                | state_bit(S::OmpOutside)
                | state_bit(S::AlphaTmInToOut)
                | state_bit(S::AlphaTmOutToIn)
                | state_bit(S::BetaOmpInToOut)
                | state_bit(S::BetaOmpOutToIn)
                | state_bit(S::SpN)
                | state_bit(S::LipoN)
                | state_bit(S::TatN)
                | state_bit(S::MtpBody)
                | state_bit(S::CtpBody),
            legal_end_mask: state_bit(S::Inside)
                | state_bit(S::Outside)
                | state_bit(S::OmpPeriplasm)
                | state_bit(S::OmpOutside)
                | state_bit(S::AlphaTmInToOut)
                | state_bit(S::AlphaTmOutToIn)
                | state_bit(S::BetaOmpInToOut)
                | state_bit(S::BetaOmpOutToIn),
            next_state_masks: [
                state_bit(S::Inside) | state_bit(S::AlphaTmInToOut),
                state_bit(S::Outside) | state_bit(S::AlphaTmOutToIn),
                state_bit(S::OmpPeriplasm) | state_bit(S::BetaOmpInToOut),
                state_bit(S::OmpOutside) | state_bit(S::BetaOmpOutToIn),
                state_bit(S::AlphaTmInToOut) | state_bit(S::Outside),
                state_bit(S::AlphaTmOutToIn) | state_bit(S::Inside),
                state_bit(S::BetaOmpInToOut) | state_bit(S::OmpOutside),
                state_bit(S::BetaOmpOutToIn) | state_bit(S::OmpPeriplasm),
                state_bit(S::SpN) | state_bit(S::SpH),
                state_bit(S::SpH) | state_bit(S::SpC),
                state_bit(S::SpC) | state_bit(S::SpCs),
                state_bit(S::Outside)
                    | state_bit(S::OmpPeriplasm)
                    | state_bit(S::AlphaTmOutToIn)
                    | state_bit(S::BetaOmpInToOut),
                state_bit(S::LipoN) | state_bit(S::LipoH),
                state_bit(S::LipoH) | state_bit(S::LipoCs),
                state_bit(S::Outside),
                state_bit(S::TatN) | state_bit(S::TatH),
                state_bit(S::TatH) | state_bit(S::TatC),
                state_bit(S::TatC) | state_bit(S::TatCs),
                state_bit(S::Outside),
                state_bit(S::MtpBody) | state_bit(S::MtpCs),
                state_bit(S::Inside)
                    | state_bit(S::Outside)
                    | state_bit(S::AlphaTmInToOut)
                    | state_bit(S::AlphaTmOutToIn),
                state_bit(S::CtpBody) | state_bit(S::CtpCs),
                state_bit(S::Inside)
                    | state_bit(S::Outside)
                    | state_bit(S::AlphaTmInToOut)
                    | state_bit(S::AlphaTmOutToIn),
            ],
        }
    };

    #[inline]
    #[must_use]
    pub const fn start_allowed(&self, s: usize) -> bool {
        s < S_LATENT && ((self.legal_start_mask >> s) & 1) != 0
    }

    #[inline]
    #[must_use]
    pub const fn end_allowed(&self, s: usize) -> bool {
        s < S_LATENT && ((self.legal_end_mask >> s) & 1) != 0
    }

    #[inline]
    #[must_use]
    pub const fn trans_allowed(&self, u: usize, v: usize) -> bool {
        u < S_LATENT && v < S_LATENT && ((self.next_state_masks[u] >> v) & 1) != 0
    }

    /// Returns `true` iff `self` is a valid graph-disjoint subgraph of [`Self::CANONICAL`].
    #[inline]
    #[must_use]
    pub const fn is_canonical_subgraph(&self) -> bool {
        if (self.legal_start_mask & !Self::CANONICAL.legal_start_mask) != 0 {
            return false;
        }
        if (self.legal_end_mask & !Self::CANONICAL.legal_end_mask) != 0 {
            return false;
        }
        let mut u = 0usize;
        while u < S_LATENT {
            if (self.next_state_masks[u] & !Self::CANONICAL.next_state_masks[u]) != 0 {
                return false;
            }
            u += 1;
        }
        true
    }
}

/// All `60` validated per-regime OOF calibration temperatures serialized in [`RawPvTopo5Header`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PvTopoTemperatureTables {
    pub crf: [f32; 4],
    pub loc10: [[f32; LOC10_N]; 4],
    pub memassoc4: [[f32; MEM4_N]; 4],
}

impl Default for PvTopoTemperatureTables {
    fn default() -> Self {
        Self {
            crf: [1.0; 4],
            loc10: [[1.0; LOC10_N]; 4],
            memassoc4: [[1.0; MEM4_N]; 4],
        }
    }
}

/// Opaque proof token certifying that a `PVTOPO05` byte image passed full fail-closed validation.
/// Enables $O(1)$ zero-copy [`PvTopoWeightsView::from_validated_bytes`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PvTopoWeightsProof {
    config: PvTopoConfig,
    grammar: PvTopoGrammar,
    temperatures: PvTopoTemperatureTables,
    expected_len: usize,
    header_crc32c: u32,
    payload_crc32c: u32,
    payload_sha256: [u8; 32],
}

impl PvTopoWeightsProof {
    /// Validated architectural hyperparameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> PvTopoConfig {
        self.config
    }

    /// Validated per-regime CRF Gibbs temperatures `[1D, 1D+MSA, 1D+3D, 1D+MSA+3D]`.
    #[inline]
    #[must_use]
    pub const fn crf_temperatures_f32(&self) -> [f32; 4] {
        self.temperatures.crf
    }

    /// Validated per-regime `LOC10` calibration temperatures `[[f32; 10]; 4]`.
    #[inline]
    #[must_use]
    pub const fn loc10_temperatures_f32(&self) -> [[f32; LOC10_N]; 4] {
        self.temperatures.loc10
    }

    /// Validated per-regime `MemAssoc4` calibration temperatures `[[f32; 4]; 4]`.
    #[inline]
    #[must_use]
    pub const fn memassoc4_temperatures_f32(&self) -> [[f32; MEM4_N]; 4] {
        self.temperatures.memassoc4
    }
}

/// Single 64-byte cache-line-aligned block backing [`AlignedPvTopoBuf`].
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedBlock64([u8; PVTOPO_ALIGN]);

const _: () = assert!(core::mem::size_of::<AlignedBlock64>() == PVTOPO_ALIGN);
const _: () = assert!(core::mem::align_of::<AlignedBlock64>() == PVTOPO_ALIGN);

/// Safe 64-byte-aligned owned byte buffer for loading `PVTOPO05` weights from arbitrary byte
/// streams or `wasm32` `Uint8Array`s without `unsafe`.
#[derive(Clone, Debug)]
pub struct AlignedPvTopoBuf {
    blocks: Vec<AlignedBlock64>,
    len: usize,
}

impl AlignedPvTopoBuf {
    /// Copies `bytes` into a guaranteed 64-byte-aligned allocation.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        let num_blocks = bytes.len().div_ceil(PVTOPO_ALIGN);
        let mut blocks = vec![AlignedBlock64([0u8; PVTOPO_ALIGN]); num_blocks];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        dst[..bytes.len()].copy_from_slice(bytes);
        Self {
            blocks,
            len: bytes.len(),
        }
    }

    /// Borrows the exact byte slice (64-byte aligned when non-empty).
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        let all: &[u8] = bytemuck::cast_slice(&self.blocks);
        &all[..self.len]
    }

    /// Mutably borrows the exact byte slice (useful for negative corruption tests).
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let all: &mut [u8] = bytemuck::cast_slice_mut(&mut self.blocks);
        &mut all[..self.len]
    }

    /// Runs full fail-closed validation and returns a reusable [`PvTopoWeightsProof`].
    pub fn validate(&self) -> Result<PvTopoWeightsProof, PvTopoError> {
        validate_pvtopo_bytes(self.as_bytes())
    }

    /// Validates and borrows a zero-copy [`PvTopoWeightsView`] over this buffer.
    pub fn as_view(&self) -> Result<PvTopoWeightsView<'_>, PvTopoError> {
        PvTopoWeightsView::from_bytes(self.as_bytes())
    }
}

/// Zero-copy read-only view of one `MaskedGlobalContextGate` `FiLM` module (`[g_mean, g_max]` -> `(gamma, beta)`).
#[derive(Copy, Clone, Debug)]
pub struct PvTopoGlobalCtxView<'a> {
    pub fc1_weight: &'a [f32],
    pub fc1_bias: &'a [f32],
    pub ln_weight: &'a [f32],
    pub ln_bias: &'a [f32],
    pub fc2_weight: &'a [f32],
    pub fc2_bias: &'a [f32],
}

/// Zero-copy read-only view of one dilated depthwise-separable residual block with optional Global `FiLM`.
#[derive(Copy, Clone, Debug)]
pub struct PvTopoBlockView<'a> {
    pub dwconv_weight: &'a [f32],
    pub dwconv_bias: &'a [f32],
    pub ln_weight: &'a [f32],
    pub ln_bias: &'a [f32],
    pub pw1_panels: &'a [[f32; 16]],
    pub pw1_bias: &'a [f32],
    pub pw2_panels: &'a [[f32; 16]],
    pub pw2_bias: &'a [f32],
    pub global_ctx: Option<PvTopoGlobalCtxView<'a>>,
}

/// Zero-copy read-only view of an optional 1-layer bidirectional GRU (`arch_id == A1V2BiGruLoc10`).
#[derive(Copy, Clone, Debug)]
pub struct PvTopoBiGruView<'a> {
    pub weight_ih_l0: &'a [f32],
    pub weight_hh_l0: &'a [f32],
    pub bias_ih_l0: &'a [f32],
    pub bias_hh_l0: &'a [f32],
    pub weight_ih_l0_reverse: &'a [f32],
    pub weight_hh_l0_reverse: &'a [f32],
    pub bias_ih_l0_reverse: &'a [f32],
    pub bias_hh_l0_reverse: &'a [f32],
}

/// Zero-copy read-only view of the decoupled `Loc10MemAssocHead` (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[derive(Copy, Clone, Debug)]
pub struct PvTopoLocHeadView<'a> {
    /// Row-major `[10, D]`.
    pub attn_proj_weight: &'a [f32],
    /// `[10]`.
    pub attn_proj_bias: &'a [f32],
    /// Row-major `[bn, (3*D if use_loc_global_ctx else D) + 6]`.
    pub loc_fc1_weight: &'a [f32],
    /// `[bn]`.
    pub loc_fc1_bias: &'a [f32],
    /// `[bn]`.
    pub loc_ln_weight: &'a [f32],
    /// `[bn]`.
    pub loc_ln_bias: &'a [f32],
    /// Row-major `[10, bn]`.
    pub loc_out_weight: &'a [f32],
    /// `[10]`.
    pub loc_out_bias: &'a [f32],
    /// Row-major `[bn, 2*D + 6]`.
    pub mem_fc1_weight: &'a [f32],
    /// `[bn]`.
    pub mem_fc1_bias: &'a [f32],
    /// `[bn]`.
    pub mem_ln_weight: &'a [f32],
    /// `[bn]`.
    pub mem_ln_bias: &'a [f32],
    /// Row-major `[4, bn]`.
    pub mem_fc2_weight: &'a [f32],
    /// `[4]`.
    pub mem_fc2_bias: &'a [f32],
}

/// Zero-copy read-only view of one complete `PVTOPO05` ensemble member.
#[derive(Copy, Clone, Debug)]
pub struct PvTopoMemberView<'a> {
    pub stem_k1_panels: &'a [[f32; 16]],
    pub stem_k1_bias: &'a [f32],
    pub stem_k2_panels: &'a [[f32; 16]],
    pub stem_k2_bias: &'a [f32],
    pub stem_ln_weight: &'a [f32],
    pub stem_ln_bias: &'a [f32],
    blocks: [Option<PvTopoBlockView<'a>>; PVTOPO_MAX_BLOCKS],
    num_blocks: usize,
    pub gru: Option<PvTopoBiGruView<'a>>,
    pub out_ln_weight: &'a [f32],
    pub out_ln_bias: &'a [f32],
    /// Row-major `[23, D]` emission head weights.
    pub head_weight: &'a [f32],
    pub head_bias: &'a [f32],
    pub crf_start_scores: &'a [f32],
    pub crf_end_scores: &'a [f32],
    /// Row-major `[23, 23]` CRF transition matrix.
    pub crf_transitions: &'a [f32],
    /// Row-major `[6, 23]` $O(1)$ `LineageTax6 -> CRF` start potential bias.
    pub crf_tax_bias: &'a [f32],
    pub loc_head: PvTopoLocHeadView<'a>,
}

impl<'a> PvTopoMemberView<'a> {
    /// Returns the `idx`-th residual block view (`idx < num_blocks`).
    #[inline]
    #[must_use]
    pub const fn block(&self, idx: usize) -> Option<&PvTopoBlockView<'a>> {
        if idx < self.num_blocks {
            self.blocks[idx].as_ref()
        } else {
            None
        }
    }
}

/// Zero-copy, zero-heap view over a validated 64-byte-aligned `PVTOPO05` binary weight image.
#[derive(Copy, Clone, Debug)]
pub struct PvTopoWeightsView<'a> {
    config: PvTopoConfig,
    grammar: PvTopoGrammar,
    temperatures: PvTopoTemperatureTables,
    members: [Option<PvTopoMemberView<'a>>; PVTOPO_MAX_MEMBERS],
}

impl<'a> PvTopoWeightsView<'a> {
    /// Runs full fail-closed validation and borrows a zero-copy view.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PvTopoError> {
        let proof = validate_pvtopo_bytes(bytes)?;
        Self::from_validated_bytes(bytes, proof)
    }

    /// Strict $O(1)$ zero-copy, zero-heap view constructor using a previously validated
    /// [`PvTopoWeightsProof`] without re-hashing the multi-megabyte payload.
    pub fn from_validated_bytes(
        bytes: &'a [u8],
        proof: PvTopoWeightsProof,
    ) -> Result<Self, PvTopoError> {
        check_64b_ptr_alignment(bytes)?;
        if bytes.len() != proof.expected_len || bytes.len() < PVTOPO_HEADER_BYTES {
            return Err(PvTopoError::ProofMismatch(
                "buffer length differs from proof",
            ));
        }
        let raw_hdr = cast_header_ref(bytes)?;
        if raw_hdr.magic != PVTOPO_MAGIC
            || raw_hdr.header_crc32c != proof.header_crc32c
            || raw_hdr.payload_crc32c != proof.payload_crc32c
            || raw_hdr.payload_sha256 != proof.payload_sha256
        {
            return Err(PvTopoError::ProofMismatch(
                "header magic/checksums differ from validated proof",
            ));
        }

        let cfg = proof.config;
        let mut members: [Option<PvTopoMemberView<'a>>; PVTOPO_MAX_MEMBERS] =
            [None; PVTOPO_MAX_MEMBERS];
        for (m_idx, slot) in members.iter_mut().enumerate().take(cfg.num_members) {
            let member_base = PVTOPO_HEADER_BYTES
                .checked_add(
                    m_idx
                        .checked_mul(cfg.member_stride_bytes)
                        .ok_or(PvTopoError::InvalidDimensions("member offset overflow"))?,
                )
                .ok_or(PvTopoError::InvalidDimensions("member offset overflow"))?;
            let member_bytes = &bytes[member_base..member_base + cfg.member_stride_bytes];
            *slot = Some(slice_member_view_o1(member_bytes, cfg)?);
        }

        Ok(Self {
            config: cfg,
            grammar: proof.grammar,
            temperatures: proof.temperatures,
            members,
        })
    }

    /// Validated model hyperparameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> PvTopoConfig {
        self.config
    }

    /// Validated 23-state latent CRF transition grammar.
    #[inline]
    #[must_use]
    pub const fn grammar(&self) -> PvTopoGrammar {
        self.grammar
    }

    /// Validated per-regime CRF Gibbs temperatures `[1D, 1D+MSA, 1D+3D, 1D+MSA+3D]`.
    #[inline]
    #[must_use]
    pub const fn crf_temperatures_f32(&self) -> [f32; 4] {
        self.temperatures.crf
    }

    /// Validated per-regime `LOC10` sigmoid temperatures `[[f32; 10]; 4]`.
    #[inline]
    #[must_use]
    pub const fn loc10_temperatures_f32(&self) -> [[f32; LOC10_N]; 4] {
        self.temperatures.loc10
    }

    /// Validated per-regime `MemAssoc4` sigmoid temperatures `[[f32; 4]; 4]`.
    #[inline]
    #[must_use]
    pub const fn memassoc4_temperatures_f32(&self) -> [[f32; MEM4_N]; 4] {
        self.temperatures.memassoc4
    }

    /// Number of ensemble members (`1..=5`).
    #[inline]
    #[must_use]
    pub const fn num_members(&self) -> usize {
        self.config.num_members
    }

    /// Borrows ensemble member `idx` (`0..num_members`).
    #[inline]
    #[must_use]
    pub const fn member(&self, idx: usize) -> Option<&PvTopoMemberView<'a>> {
        if idx < self.config.num_members {
            self.members[idx].as_ref()
        } else {
            None
        }
    }
}

#[inline]
const fn align64_u64(n: u64) -> Option<u64> {
    let rem = n % (PVTOPO_ALIGN as u64);
    if rem == 0 {
        Some(n)
    } else {
        n.checked_add((PVTOPO_ALIGN as u64) - rem)
    }
}

#[inline]
const fn align64_usize(n: usize) -> Option<usize> {
    let rem = n % PVTOPO_ALIGN;
    if rem == 0 {
        Some(n)
    } else {
        n.checked_add(PVTOPO_ALIGN - rem)
    }
}

#[inline]
fn check_64b_ptr_alignment(bytes: &[u8]) -> Result<(), PvTopoError> {
    let addr = bytes.as_ptr() as usize;
    if !addr.is_multiple_of(PVTOPO_ALIGN) {
        return Err(PvTopoError::UnalignedBuffer {
            addr,
            required_align: PVTOPO_ALIGN,
        });
    }
    Ok(())
}

#[inline]
fn cast_header_ref(bytes: &[u8]) -> Result<&RawPvTopo5Header, PvTopoError> {
    bytemuck::try_from_bytes::<RawPvTopo5Header>(&bytes[..PVTOPO_HEADER_BYTES]).map_err(|_| {
        PvTopoError::UnalignedBuffer {
            addr: bytes.as_ptr() as usize,
            required_align: PVTOPO_ALIGN,
        }
    })
}

/// Architectural dimensions required to compute the exact 64B-aligned byte stride for one
/// `PVTOPO05` ensemble member.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PvTopo5StrideDims {
    pub input_dim: u16,
    pub channels: u16,
    pub bigru_hidden: u16,
    pub stem_k1: u8,
    pub stem_k2: u8,
    pub kernel_size: u8,
    pub num_blocks: u8,
    pub expand_ratio: u8,
    pub num_states: u8,
    pub num_loc_classes: u8,
    pub num_mem_assoc: u8,
    pub global_ctx_block_mask: u8,
    pub global_ctx_bottleneck: u8,
    pub loc_head_bottleneck: u8,
    pub use_loc_global_ctx: bool,
}

#[inline]
fn add_aligned_f32_tensor(acc: u64, numel: u64) -> Result<u64, PvTopoError> {
    let raw = numel
        .checked_mul(4)
        .ok_or(PvTopoError::InvalidDimensions("tensor bytes overflow"))?;
    let aligned = align64_u64(raw).ok_or(PvTopoError::InvalidDimensions("align64 overflow"))?;
    acc.checked_add(aligned)
        .ok_or(PvTopoError::InvalidDimensions("member stride overflow"))
}

fn add_block_tensors_stride(total: u64, dims: PvTopo5StrideDims) -> Result<u64, PvTopoError> {
    let c = u64::from(dims.channels);
    let exp_c = c
        .checked_mul(u64::from(dims.expand_ratio))
        .ok_or(PvTopoError::InvalidDimensions("expand_channels overflow"))?;
    let dw_w = u64::from(dims.kernel_size)
        .checked_mul(c)
        .ok_or(PvTopoError::InvalidDimensions("dwconv weight overflow"))?;
    let pw_w = exp_c
        .checked_mul(c)
        .ok_or(PvTopoError::InvalidDimensions("pw weight overflow"))?;
    let bn = u64::from(dims.global_ctx_bottleneck);
    let two_c = c
        .checked_mul(2)
        .ok_or(PvTopoError::InvalidDimensions("2*channels overflow"))?;
    let gc_fc = bn
        .checked_mul(two_c)
        .ok_or(PvTopoError::InvalidDimensions("global_ctx fc overflow"))?;

    let mut acc = total;
    for b in 0..usize::from(dims.num_blocks) {
        acc = add_aligned_f32_tensor(acc, dw_w)?;
        acc = add_aligned_f32_tensor(acc, c)?;
        acc = add_aligned_f32_tensor(acc, c)?;
        acc = add_aligned_f32_tensor(acc, c)?;
        acc = add_aligned_f32_tensor(acc, pw_w)?;
        acc = add_aligned_f32_tensor(acc, exp_c)?;
        acc = add_aligned_f32_tensor(acc, pw_w)?;
        acc = add_aligned_f32_tensor(acc, c)?;
        if b < PVTOPO_MAX_BLOCKS && ((dims.global_ctx_block_mask >> b) & 1) != 0 {
            acc = add_aligned_f32_tensor(acc, gc_fc)?;
            acc = add_aligned_f32_tensor(acc, bn)?;
            acc = add_aligned_f32_tensor(acc, bn)?;
            acc = add_aligned_f32_tensor(acc, bn)?;
            acc = add_aligned_f32_tensor(acc, gc_fc)?;
            acc = add_aligned_f32_tensor(acc, two_c)?;
        }
    }
    Ok(acc)
}

fn add_heads_tensors_stride(total: u64, dims: PvTopo5StrideDims) -> Result<u64, PvTopoError> {
    let c = u64::from(dims.channels);
    let h = u64::from(dims.bigru_hidden);
    let d = if h > 0 { h * 2 } else { c };
    let s = u64::from(dims.num_states);
    let n_loc = u64::from(dims.num_loc_classes);
    let n_mem = u64::from(dims.num_mem_assoc);
    let lbn = u64::from(dims.loc_head_bottleneck);
    let tax6 = TAX6_N as u64;
    let loc_in = (if dims.use_loc_global_ctx { 3 * d } else { d }) + tax6;
    let mem_in = 2 * d + tax6;

    let mut acc = total;
    if h > 0 {
        let three_h = 3 * h;
        for _dir in 0..2 {
            acc = add_aligned_f32_tensor(acc, three_h * c)?;
            acc = add_aligned_f32_tensor(acc, three_h * h)?;
            acc = add_aligned_f32_tensor(acc, three_h)?;
            acc = add_aligned_f32_tensor(acc, three_h)?;
        }
    }
    // out_ln, head, CRF + 6x23 tax_crf_bias
    acc = add_aligned_f32_tensor(acc, d)?;
    acc = add_aligned_f32_tensor(acc, d)?;
    acc = add_aligned_f32_tensor(acc, s * d)?;
    acc = add_aligned_f32_tensor(acc, s)?;
    acc = add_aligned_f32_tensor(acc, s)?;
    acc = add_aligned_f32_tensor(acc, s)?;
    acc = add_aligned_f32_tensor(acc, s * s)?;
    acc = add_aligned_f32_tensor(acc, tax6 * s)?;
    // Loc10MemAssocHead (14 tensors)
    acc = add_aligned_f32_tensor(acc, n_loc * d)?;
    acc = add_aligned_f32_tensor(acc, n_loc)?;
    acc = add_aligned_f32_tensor(acc, lbn * loc_in)?;
    acc = add_aligned_f32_tensor(acc, lbn)?;
    acc = add_aligned_f32_tensor(acc, lbn)?;
    acc = add_aligned_f32_tensor(acc, lbn)?;
    acc = add_aligned_f32_tensor(acc, n_loc * lbn)?;
    acc = add_aligned_f32_tensor(acc, n_loc)?;
    acc = add_aligned_f32_tensor(acc, lbn * mem_in)?;
    acc = add_aligned_f32_tensor(acc, lbn)?;
    acc = add_aligned_f32_tensor(acc, lbn)?;
    acc = add_aligned_f32_tensor(acc, lbn)?;
    acc = add_aligned_f32_tensor(acc, n_mem * lbn)?;
    acc = add_aligned_f32_tensor(acc, n_mem)?;
    Ok(acc)
}

/// Computes the exact 64B-aligned byte stride for one `PVTOPO05` member from validated dimensions
/// using checked `u64` arithmetic (safe on 32-bit `wasm32`), matching `export_pvtopo.py`.
pub fn compute_pvtopo5_member_stride_u64(dims: PvTopo5StrideDims) -> Result<u64, PvTopoError> {
    let in_d = u64::from(dims.input_dim);
    let c = u64::from(dims.channels);
    let half = c / 2;
    let k1 = u64::from(dims.stem_k1);
    let k2 = u64::from(dims.stem_k2);

    let mut total = 0u64;
    let stem1_w = k1
        .checked_mul(half)
        .and_then(|v| v.checked_mul(in_d))
        .ok_or(PvTopoError::InvalidDimensions("stem_k1 weight overflow"))?;
    let stem2_w = k2
        .checked_mul(half)
        .and_then(|v| v.checked_mul(in_d))
        .ok_or(PvTopoError::InvalidDimensions("stem_k2 weight overflow"))?;
    total = add_aligned_f32_tensor(total, stem1_w)?;
    total = add_aligned_f32_tensor(total, half)?;
    total = add_aligned_f32_tensor(total, stem2_w)?;
    total = add_aligned_f32_tensor(total, half)?;
    total = add_aligned_f32_tensor(total, c)?;
    total = add_aligned_f32_tensor(total, c)?;
    total = add_block_tensors_stride(total, dims)?;
    add_heads_tensors_stride(total, dims)
}

fn validate_odd_kernel(k: u8, err_msg: &'static str) -> Result<(), PvTopoError> {
    if k == 0 || k > PVTOPO_MAX_KERNEL_SIZE || k.is_multiple_of(2) {
        return Err(PvTopoError::InvalidDimensions(err_msg));
    }
    Ok(())
}

fn validate_arch_and_flags(hdr: &RawPvTopo5Header) -> Result<PvTopoArchId, PvTopoError> {
    if hdr.magic != PVTOPO_MAGIC {
        return Err(PvTopoError::InvalidMagic(hdr.magic));
    }
    if hdr.version != PVTOPO_VERSION_V5 {
        return Err(PvTopoError::UnsupportedVersion {
            found: hdr.version,
            expected: PVTOPO_VERSION_V5,
        });
    }
    let arch_id =
        PvTopoArchId::from_u32(hdr.arch_id).ok_or(PvTopoError::UnsupportedArchId(hdr.arch_id))?;
    match arch_id {
        PvTopoArchId::A1V2Loc10 if hdr.bigru_hidden != 0 => {
            return Err(PvTopoError::InvalidDimensions(
                "A1V2Loc10 requires bigru_hidden == 0",
            ));
        }
        PvTopoArchId::A1V2BiGruLoc10
            if hdr.bigru_hidden == 0 || hdr.bigru_hidden > PVTOPO_MAX_BIGRU_HIDDEN =>
        {
            return Err(PvTopoError::InvalidDimensions(
                "A1V2BiGruLoc10 requires 1 <= bigru_hidden <= 256",
            ));
        }
        PvTopoArchId::A1V2Loc10 | PvTopoArchId::A1V2BiGruLoc10 => {}
    }
    if (hdr.flags & PVTOPO_V5_CANONICAL_FLAGS) != PVTOPO_V5_CANONICAL_FLAGS
        || (hdr.flags & !PVTOPO_V5_VALID_FLAGS_MASK) != 0
    {
        return Err(PvTopoError::UnsupportedFlags(hdr.flags));
    }
    if hdr.weight_dtype != PVTOPO_WEIGHT_DTYPE_F32 {
        return Err(PvTopoError::UnsupportedWeightDtype(hdr.weight_dtype));
    }
    if hdr.reserved.iter().any(|&b| b != 0) {
        return Err(PvTopoError::NonZeroReservedBytes);
    }
    Ok(arch_id)
}

fn validate_header_dims(hdr: &RawPvTopo5Header) -> Result<[usize; PVTOPO_MAX_BLOCKS], PvTopoError> {
    if hdr.min_tm_duration_aa == 0 || hdr.min_tm_duration_aa > PVTOPO_MAX_MIN_TM_DURATION_AA {
        return Err(PvTopoError::InvalidMinTmDuration {
            version: hdr.version,
            value: hdr.min_tm_duration_aa,
        });
    }
    if usize::from(hdr.input_dim) != PVTOPO_FEATURE_DIM {
        return Err(PvTopoError::InvalidDimensions("input_dim != 87"));
    }
    if usize::from(hdr.num_states) != S_LATENT {
        return Err(PvTopoError::InvalidDimensions("num_states != 23"));
    }
    if usize::from(hdr.num_loc_classes) != LOC10_N {
        return Err(PvTopoError::InvalidDimensions("num_loc_classes != 10"));
    }
    if usize::from(hdr.num_mem_assoc) != MEM4_N {
        return Err(PvTopoError::InvalidDimensions("num_mem_assoc != 4"));
    }
    if hdr.channels < 32 || hdr.channels > PVTOPO_MAX_CHANNELS || !hdr.channels.is_multiple_of(32) {
        return Err(PvTopoError::InvalidDimensions(
            "channels must be multiple of 32 in 32..=512",
        ));
    }
    validate_odd_kernel(hdr.stem_k1, "stem_k1 must be odd in 1..=31")?;
    validate_odd_kernel(hdr.stem_k2, "stem_k2 must be odd in 1..=31")?;
    validate_odd_kernel(hdr.kernel_size, "kernel_size must be odd in 1..=31")?;
    let num_blocks = usize::from(hdr.num_blocks);
    if num_blocks == 0 || num_blocks > PVTOPO_MAX_BLOCKS {
        return Err(PvTopoError::InvalidDimensions("num_blocks out of 1..=8"));
    }
    if num_blocks < PVTOPO_MAX_BLOCKS && (hdr.global_ctx_block_mask >> num_blocks) != 0 {
        return Err(PvTopoError::InvalidDimensions(
            "global_ctx_block_mask sets bit >= num_blocks",
        ));
    }
    if hdr.global_ctx_block_mask != 0 && hdr.global_ctx_bottleneck == 0 {
        return Err(PvTopoError::InvalidDimensions(
            "global_ctx_bottleneck must be >= 1 when global_ctx_block_mask != 0",
        ));
    }
    if hdr.loc_head_bottleneck == 0 {
        return Err(PvTopoError::InvalidDimensions(
            "loc_head_bottleneck must be in 1..=255",
        ));
    }
    if hdr.expand_ratio == 0 || hdr.expand_ratio > PVTOPO_MAX_EXPAND_RATIO {
        return Err(PvTopoError::InvalidDimensions("expand_ratio out of 1..=8"));
    }
    let num_members = usize::from(hdr.num_members);
    if num_members == 0 || num_members > PVTOPO_MAX_MEMBERS {
        return Err(PvTopoError::InvalidDimensions("num_members out of 1..=5"));
    }
    if !hdr.layer_norm_eps.is_finite() || hdr.layer_norm_eps <= 0.0 {
        return Err(PvTopoError::InvalidDimensions(
            "layer_norm_eps must be finite > 0",
        ));
    }
    let mut dilations = [0usize; PVTOPO_MAX_BLOCKS];
    for (idx, &d) in hdr.dilations.iter().enumerate() {
        if idx < num_blocks {
            if d == 0 {
                return Err(PvTopoError::InvalidDimensions(
                    "active dilation must be >= 1",
                ));
            }
            dilations[idx] = usize::from(d);
        } else if d != 0 {
            return Err(PvTopoError::InvalidDimensions(
                "inactive dilation must be 0",
            ));
        }
    }
    Ok(dilations)
}

fn validate_all_temperatures(
    hdr: &RawPvTopo5Header,
) -> Result<PvTopoTemperatureTables, PvTopoError> {
    let check = |table: TemperatureTableKind, r: usize, c: usize, v: f32| {
        if !v.is_finite() || !(PVTOPO_TEMP_MIN..=PVTOPO_TEMP_MAX).contains(&v) {
            return Err(PvTopoError::InvalidTemperature {
                table,
                regime_idx: r,
                class_idx: c,
                value: v,
            });
        }
        Ok(())
    };
    for (r, &t) in hdr.crf_temperatures_f32.iter().enumerate() {
        check(TemperatureTableKind::Crf, r, 0, t)?;
    }
    for (r, row) in hdr.loc10_temperatures_f32.iter().enumerate() {
        for (c, &t) in row.iter().enumerate() {
            check(TemperatureTableKind::Loc10, r, c, t)?;
        }
    }
    for (r, row) in hdr.memassoc4_temperatures_f32.iter().enumerate() {
        for (m, &t) in row.iter().enumerate() {
            check(TemperatureTableKind::MemAssoc4, r, m, t)?;
        }
    }
    Ok(PvTopoTemperatureTables {
        crf: hdr.crf_temperatures_f32,
        loc10: hdr.loc10_temperatures_f32,
        memassoc4: hdr.memassoc4_temperatures_f32,
    })
}

fn validate_grammar_masks(hdr: &RawPvTopo5Header) -> Result<PvTopoGrammar, PvTopoError> {
    if hdr.legal_start_mask == 0 || (hdr.legal_start_mask & !PVTOPO_ALL_VALID_LATENT_CRF_MASK) != 0
    {
        return Err(PvTopoError::InvalidGrammarMask("legal_start_mask"));
    }
    if hdr.legal_end_mask == 0 || (hdr.legal_end_mask & !PVTOPO_ALL_VALID_LATENT_CRF_MASK) != 0 {
        return Err(PvTopoError::InvalidGrammarMask("legal_end_mask"));
    }
    for &m in &hdr.next_state_masks {
        if m == 0 || (m & !PVTOPO_ALL_VALID_LATENT_CRF_MASK) != 0 {
            return Err(PvTopoError::InvalidGrammarMask("next_state_masks entry"));
        }
    }
    Ok(PvTopoGrammar {
        legal_start_mask: hdr.legal_start_mask,
        legal_end_mask: hdr.legal_end_mask,
        next_state_masks: hdr.next_state_masks,
    })
}

fn validate_header_fields(
    hdr: &RawPvTopo5Header,
) -> Result<(PvTopoConfig, PvTopoGrammar, PvTopoTemperatureTables), PvTopoError> {
    let arch_id = validate_arch_and_flags(hdr)?;
    let dilations = validate_header_dims(hdr)?;
    let temperatures = validate_all_temperatures(hdr)?;
    let grammar = validate_grammar_masks(hdr)?;

    if hdr.payload_offset != PVTOPO_HEADER_BYTES as u64 {
        return Err(PvTopoError::InvalidDimensions("payload_offset != 512"));
    }
    let use_loc_global_ctx = (hdr.flags & PVTOPO_FLAG_LOC10_GLOBAL_CTX) != 0;
    let expected_stride_u64 = compute_pvtopo5_member_stride_u64(PvTopo5StrideDims {
        input_dim: hdr.input_dim,
        channels: hdr.channels,
        bigru_hidden: hdr.bigru_hidden,
        stem_k1: hdr.stem_k1,
        stem_k2: hdr.stem_k2,
        kernel_size: hdr.kernel_size,
        num_blocks: hdr.num_blocks,
        expand_ratio: hdr.expand_ratio,
        num_states: hdr.num_states,
        num_loc_classes: hdr.num_loc_classes,
        num_mem_assoc: hdr.num_mem_assoc,
        global_ctx_block_mask: hdr.global_ctx_block_mask,
        global_ctx_bottleneck: hdr.global_ctx_bottleneck,
        loc_head_bottleneck: hdr.loc_head_bottleneck,
        use_loc_global_ctx,
    })?;
    if hdr.member_stride_bytes != expected_stride_u64
        || !hdr.member_stride_bytes.is_multiple_of(PVTOPO_ALIGN as u64)
    {
        return Err(PvTopoError::InvalidDimensions(
            "member_stride_bytes mismatch",
        ));
    }
    let expected_payload_u64 = u64::from(hdr.num_members)
        .checked_mul(expected_stride_u64)
        .ok_or(PvTopoError::InvalidDimensions("payload_bytes overflow"))?;
    if hdr.payload_bytes != expected_payload_u64
        || !hdr.payload_bytes.is_multiple_of(PVTOPO_ALIGN as u64)
    {
        return Err(PvTopoError::InvalidDimensions("payload_bytes mismatch"));
    }
    let member_stride_bytes = usize::try_from(expected_stride_u64).map_err(|_| {
        PvTopoError::InvalidDimensions("member_stride_bytes exceeds platform usize")
    })?;

    Ok((
        PvTopoConfig {
            format_version: hdr.version,
            arch_id,
            num_members: usize::from(hdr.num_members),
            input_dim: usize::from(hdr.input_dim),
            channels: usize::from(hdr.channels),
            bigru_hidden: usize::from(hdr.bigru_hidden),
            stem_k1: usize::from(hdr.stem_k1),
            stem_k2: usize::from(hdr.stem_k2),
            kernel_size: usize::from(hdr.kernel_size),
            num_blocks: usize::from(hdr.num_blocks),
            expand_ratio: usize::from(hdr.expand_ratio),
            dilations,
            layer_norm_eps: hdr.layer_norm_eps,
            member_stride_bytes,
            min_tm_duration_aa: usize::from(hdr.min_tm_duration_aa),
            global_ctx_block_mask: hdr.global_ctx_block_mask,
            global_ctx_bottleneck: usize::from(hdr.global_ctx_bottleneck),
            loc_head_bottleneck: usize::from(hdr.loc_head_bottleneck),
            flags: hdr.flags,
        },
        grammar,
        temperatures,
    ))
}

struct TensorValidator<'a> {
    bytes: &'a [u8],
    cursor: usize,
    tensor_idx: usize,
    member_idx: usize,
}

impl TensorValidator<'_> {
    fn check(&mut self, numel: usize) -> Result<(), PvTopoError> {
        let raw_bytes = numel
            .checked_mul(4)
            .ok_or(PvTopoError::InvalidDimensions("tensor bytes overflow"))?;
        let padded = align64_usize(raw_bytes)
            .ok_or(PvTopoError::InvalidDimensions("tensor align64 overflow"))?;
        let end_raw = self
            .cursor
            .checked_add(raw_bytes)
            .ok_or(PvTopoError::InvalidDimensions("tensor end overflow"))?;
        let end_pad = self
            .cursor
            .checked_add(padded)
            .ok_or(PvTopoError::InvalidDimensions("tensor padded end overflow"))?;
        let raw_slice = self
            .bytes
            .get(self.cursor..end_raw)
            .ok_or(PvTopoError::InvalidDimensions("tensor truncated"))?;
        let floats: &[f32] =
            bytemuck::try_cast_slice(raw_slice).map_err(|_| PvTopoError::UnalignedBuffer {
                addr: raw_slice.as_ptr() as usize,
                required_align: 4,
            })?;
        for (elem_idx, &v) in floats.iter().enumerate() {
            if !v.is_finite() {
                return Err(PvTopoError::NonFiniteWeight {
                    member_idx: self.member_idx,
                    tensor_idx: self.tensor_idx,
                    elem_idx,
                });
            }
        }
        let pad_slice = self
            .bytes
            .get(end_raw..end_pad)
            .ok_or(PvTopoError::InvalidDimensions("tensor pad truncated"))?;
        if pad_slice.iter().any(|&b| b != 0) {
            return Err(PvTopoError::NonZeroTailPadding {
                member_idx: self.member_idx,
                tensor_idx: self.tensor_idx,
            });
        }
        self.cursor = end_pad;
        self.tensor_idx += 1;
        Ok(())
    }
}

fn validate_member_tensors(
    member_bytes: &[u8],
    cfg: PvTopoConfig,
    member_idx: usize,
) -> Result<(), PvTopoError> {
    let c = cfg.channels;
    let half = c / 2;
    let exp_c = c * cfg.expand_ratio;
    let bn = cfg.global_ctx_bottleneck;
    let two_c = 2 * c;
    let d = cfg.trunk_dim();
    let lbn = cfg.loc_head_bottleneck;
    let mut tv = TensorValidator {
        bytes: member_bytes,
        cursor: 0,
        tensor_idx: 0,
        member_idx,
    };

    // Multi-scale stem
    tv.check(cfg.stem_k1 * half * cfg.input_dim)?;
    tv.check(half)?;
    tv.check(cfg.stem_k2 * half * cfg.input_dim)?;
    tv.check(half)?;
    tv.check(c)?;
    tv.check(c)?;

    // Dilated blocks + conditional Global FiLM
    for b in 0..cfg.num_blocks {
        tv.check(cfg.kernel_size * c)?;
        tv.check(c)?;
        tv.check(c)?;
        tv.check(c)?;
        tv.check(exp_c * c)?;
        tv.check(exp_c)?;
        tv.check(c * exp_c)?;
        tv.check(c)?;
        if cfg.block_has_global_ctx(b) {
            tv.check(bn * two_c)?;
            tv.check(bn)?;
            tv.check(bn)?;
            tv.check(bn)?;
            tv.check(two_c * bn)?;
            tv.check(two_c)?;
        }
    }

    // Optional BiGRU
    if cfg.bigru_hidden > 0 {
        let h = cfg.bigru_hidden;
        for _dir in 0..2 {
            tv.check(3 * h * c)?;
            tv.check(3 * h * h)?;
            tv.check(3 * h)?;
            tv.check(3 * h)?;
        }
    }

    // Out LN + Emission Head + 23-state CRF + 6x23 tax_crf_bias
    tv.check(d)?;
    tv.check(d)?;
    tv.check(S_LATENT * d)?;
    tv.check(S_LATENT)?;
    tv.check(S_LATENT)?;
    tv.check(S_LATENT)?;
    tv.check(S_LATENT * S_LATENT)?;
    tv.check(TAX6_N * S_LATENT)?;

    // Decoupled Loc10MemAssocHead (14 tensors)
    tv.check(LOC10_N * d)?;
    tv.check(LOC10_N)?;
    tv.check(lbn * cfg.loc_fc1_in_dim())?;
    tv.check(lbn)?;
    tv.check(lbn)?;
    tv.check(lbn)?;
    tv.check(LOC10_N * lbn)?;
    tv.check(LOC10_N)?;
    tv.check(lbn * (2 * d + TAX6_N))?;
    tv.check(lbn)?;
    tv.check(lbn)?;
    tv.check(lbn)?;
    tv.check(MEM4_N * lbn)?;
    tv.check(MEM4_N)?;

    if tv.cursor != member_bytes.len() {
        return Err(PvTopoError::InvalidDimensions("member cursor != stride"));
    }
    Ok(())
}

/// Performs one-time fail-closed validation of a 64-byte-aligned `PVTOPO05` byte slice and
/// returns a reusable [`PvTopoWeightsProof`] for $O(1)$ [`PvTopoWeightsView::from_validated_bytes`].
pub fn validate_pvtopo_bytes(bytes: &[u8]) -> Result<PvTopoWeightsProof, PvTopoError> {
    if bytes.len() < PVTOPO_HEADER_BYTES {
        return Err(PvTopoError::BufferTooShort {
            actual: bytes.len(),
            min_required: PVTOPO_HEADER_BYTES,
        });
    }
    check_64b_ptr_alignment(bytes)?;
    let hdr = cast_header_ref(bytes)?;
    if hdr.magic != PVTOPO_MAGIC {
        return Err(PvTopoError::InvalidMagic(hdr.magic));
    }
    let actual_hdr_crc = compute_header_crc32c(&bytes[..PVTOPO_HEADER_BYTES]);
    if actual_hdr_crc != hdr.header_crc32c {
        return Err(PvTopoError::HeaderCrcMismatch {
            stored: hdr.header_crc32c,
            actual: actual_hdr_crc,
        });
    }
    let (config, grammar, temperatures) = validate_header_fields(hdr)?;
    let expected_total_u64 = hdr
        .payload_offset
        .checked_add(hdr.payload_bytes)
        .ok_or(PvTopoError::InvalidDimensions("total file size overflow"))?;
    let expected_len = usize::try_from(expected_total_u64)
        .map_err(|_| PvTopoError::InvalidDimensions("total size exceeds platform usize"))?;
    if bytes.len() != expected_len {
        return Err(PvTopoError::LengthMismatch {
            actual: bytes.len(),
            expected: expected_total_u64,
        });
    }

    let payload = &bytes[PVTOPO_HEADER_BYTES..expected_len];
    let actual_payload_crc = crc32c::crc32c(payload);
    if actual_payload_crc != hdr.payload_crc32c {
        return Err(PvTopoError::PayloadCrcMismatch {
            stored: hdr.payload_crc32c,
            actual: actual_payload_crc,
        });
    }
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    if sha.finalize_raw() != hdr.payload_sha256 {
        return Err(PvTopoError::PayloadSha256Mismatch);
    }

    for m_idx in 0..config.num_members {
        let base = m_idx * config.member_stride_bytes;
        let member_slice = &payload[base..base + config.member_stride_bytes];
        validate_member_tensors(member_slice, config, m_idx)?;
    }

    Ok(PvTopoWeightsProof {
        config,
        grammar,
        temperatures,
        expected_len,
        header_crc32c: hdr.header_crc32c,
        payload_crc32c: hdr.payload_crc32c,
        payload_sha256: hdr.payload_sha256,
    })
}

fn next_f32_slice<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    numel: usize,
) -> Result<&'a [f32], PvTopoError> {
    let raw_bytes = numel * 4;
    let padded = align64_usize(raw_bytes)
        .ok_or(PvTopoError::InvalidDimensions("tensor align64 overflow"))?;
    let slice = &bytes[*cursor..*cursor + raw_bytes];
    *cursor += padded;
    bytemuck::try_cast_slice(slice).map_err(|_| PvTopoError::UnalignedBuffer {
        addr: slice.as_ptr() as usize,
        required_align: 4,
    })
}

fn next_panel16_slice<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    num_panels_rows: usize,
) -> Result<&'a [[f32; 16]], PvTopoError> {
    let raw_bytes = num_panels_rows * 16 * 4;
    let padded =
        align64_usize(raw_bytes).ok_or(PvTopoError::InvalidDimensions("panel align64 overflow"))?;
    let slice = &bytes[*cursor..*cursor + raw_bytes];
    *cursor += padded;
    bytemuck::try_cast_slice(slice).map_err(|_| PvTopoError::UnalignedBuffer {
        addr: slice.as_ptr() as usize,
        required_align: 4,
    })
}

fn slice_global_ctx_o1<'a>(
    member_bytes: &'a [u8],
    cursor: &mut usize,
    c: usize,
    bn: usize,
) -> Result<PvTopoGlobalCtxView<'a>, PvTopoError> {
    let two_c = 2 * c;
    Ok(PvTopoGlobalCtxView {
        fc1_weight: next_f32_slice(member_bytes, cursor, bn * two_c)?,
        fc1_bias: next_f32_slice(member_bytes, cursor, bn)?,
        ln_weight: next_f32_slice(member_bytes, cursor, bn)?,
        ln_bias: next_f32_slice(member_bytes, cursor, bn)?,
        fc2_weight: next_f32_slice(member_bytes, cursor, two_c * bn)?,
        fc2_bias: next_f32_slice(member_bytes, cursor, two_c)?,
    })
}

fn slice_bigru_o1<'a>(
    member_bytes: &'a [u8],
    cursor: &mut usize,
    c: usize,
    h: usize,
) -> Result<PvTopoBiGruView<'a>, PvTopoError> {
    let three_h = 3 * h;
    Ok(PvTopoBiGruView {
        weight_ih_l0: next_f32_slice(member_bytes, cursor, three_h * c)?,
        weight_hh_l0: next_f32_slice(member_bytes, cursor, three_h * h)?,
        bias_ih_l0: next_f32_slice(member_bytes, cursor, three_h)?,
        bias_hh_l0: next_f32_slice(member_bytes, cursor, three_h)?,
        weight_ih_l0_reverse: next_f32_slice(member_bytes, cursor, three_h * c)?,
        weight_hh_l0_reverse: next_f32_slice(member_bytes, cursor, three_h * h)?,
        bias_ih_l0_reverse: next_f32_slice(member_bytes, cursor, three_h)?,
        bias_hh_l0_reverse: next_f32_slice(member_bytes, cursor, three_h)?,
    })
}

fn slice_loc_head_o1<'a>(
    member_bytes: &'a [u8],
    cursor: &mut usize,
    cfg: PvTopoConfig,
) -> Result<PvTopoLocHeadView<'a>, PvTopoError> {
    let d = cfg.trunk_dim();
    let lbn = cfg.loc_head_bottleneck;
    Ok(PvTopoLocHeadView {
        attn_proj_weight: next_f32_slice(member_bytes, cursor, LOC10_N * d)?,
        attn_proj_bias: next_f32_slice(member_bytes, cursor, LOC10_N)?,
        loc_fc1_weight: next_f32_slice(member_bytes, cursor, lbn * cfg.loc_fc1_in_dim())?,
        loc_fc1_bias: next_f32_slice(member_bytes, cursor, lbn)?,
        loc_ln_weight: next_f32_slice(member_bytes, cursor, lbn)?,
        loc_ln_bias: next_f32_slice(member_bytes, cursor, lbn)?,
        loc_out_weight: next_f32_slice(member_bytes, cursor, LOC10_N * lbn)?,
        loc_out_bias: next_f32_slice(member_bytes, cursor, LOC10_N)?,
        mem_fc1_weight: next_f32_slice(member_bytes, cursor, lbn * (2 * d + TAX6_N))?,
        mem_fc1_bias: next_f32_slice(member_bytes, cursor, lbn)?,
        mem_ln_weight: next_f32_slice(member_bytes, cursor, lbn)?,
        mem_ln_bias: next_f32_slice(member_bytes, cursor, lbn)?,
        mem_fc2_weight: next_f32_slice(member_bytes, cursor, MEM4_N * lbn)?,
        mem_fc2_bias: next_f32_slice(member_bytes, cursor, MEM4_N)?,
    })
}

fn slice_member_view_o1<'a>(
    member_bytes: &'a [u8],
    cfg: PvTopoConfig,
) -> Result<PvTopoMemberView<'a>, PvTopoError> {
    let c = cfg.channels;
    let half = c / 2;
    let half_blocks = half / 16;
    let c_blocks = c / 16;
    let exp_c = c * cfg.expand_ratio;
    let exp_blocks = exp_c / 16;
    let d = cfg.trunk_dim();
    let mut cursor = 0usize;

    let stem_k1_panels = next_panel16_slice(
        member_bytes,
        &mut cursor,
        cfg.stem_k1 * half_blocks * cfg.input_dim,
    )?;
    let stem_k1_bias = next_f32_slice(member_bytes, &mut cursor, half)?;
    let stem_k2_panels = next_panel16_slice(
        member_bytes,
        &mut cursor,
        cfg.stem_k2 * half_blocks * cfg.input_dim,
    )?;
    let stem_k2_bias = next_f32_slice(member_bytes, &mut cursor, half)?;
    let stem_ln_weight = next_f32_slice(member_bytes, &mut cursor, c)?;
    let stem_ln_bias = next_f32_slice(member_bytes, &mut cursor, c)?;

    let mut blocks: [Option<PvTopoBlockView<'a>>; PVTOPO_MAX_BLOCKS] = [None; PVTOPO_MAX_BLOCKS];
    for (b_idx, slot) in blocks.iter_mut().enumerate().take(cfg.num_blocks) {
        let dwconv_weight = next_f32_slice(member_bytes, &mut cursor, cfg.kernel_size * c)?;
        let dwconv_bias = next_f32_slice(member_bytes, &mut cursor, c)?;
        let ln_weight = next_f32_slice(member_bytes, &mut cursor, c)?;
        let ln_bias = next_f32_slice(member_bytes, &mut cursor, c)?;
        let pw1_panels = next_panel16_slice(member_bytes, &mut cursor, exp_blocks * c)?;
        let pw1_bias = next_f32_slice(member_bytes, &mut cursor, exp_c)?;
        let pw2_panels = next_panel16_slice(member_bytes, &mut cursor, c_blocks * exp_c)?;
        let pw2_bias = next_f32_slice(member_bytes, &mut cursor, c)?;
        let global_ctx = if cfg.block_has_global_ctx(b_idx) {
            Some(slice_global_ctx_o1(
                member_bytes,
                &mut cursor,
                c,
                cfg.global_ctx_bottleneck,
            )?)
        } else {
            None
        };
        *slot = Some(PvTopoBlockView {
            dwconv_weight,
            dwconv_bias,
            ln_weight,
            ln_bias,
            pw1_panels,
            pw1_bias,
            pw2_panels,
            pw2_bias,
            global_ctx,
        });
    }

    let gru = if cfg.bigru_hidden > 0 {
        Some(slice_bigru_o1(
            member_bytes,
            &mut cursor,
            c,
            cfg.bigru_hidden,
        )?)
    } else {
        None
    };

    let out_ln_weight = next_f32_slice(member_bytes, &mut cursor, d)?;
    let out_ln_bias = next_f32_slice(member_bytes, &mut cursor, d)?;
    let head_weight = next_f32_slice(member_bytes, &mut cursor, S_LATENT * d)?;
    let head_bias = next_f32_slice(member_bytes, &mut cursor, S_LATENT)?;
    let crf_start_scores = next_f32_slice(member_bytes, &mut cursor, S_LATENT)?;
    let crf_end_scores = next_f32_slice(member_bytes, &mut cursor, S_LATENT)?;
    let crf_transitions = next_f32_slice(member_bytes, &mut cursor, S_LATENT * S_LATENT)?;
    let crf_tax_bias = next_f32_slice(member_bytes, &mut cursor, TAX6_N * S_LATENT)?;
    let loc_head = slice_loc_head_o1(member_bytes, &mut cursor, cfg)?;

    Ok(PvTopoMemberView {
        stem_k1_panels,
        stem_k1_bias,
        stem_k2_panels,
        stem_k2_bias,
        stem_ln_weight,
        stem_ln_bias,
        blocks,
        num_blocks: cfg.num_blocks,
        gru,
        out_ln_weight,
        out_ln_bias,
        head_weight,
        head_bias,
        crf_start_scores,
        crf_end_scores,
        crf_transitions,
        crf_tax_bias,
        loc_head,
    })
}

/// Cohesive specification for building a deterministic synthetic `PVTOPO05` binary image for
/// unit tests and Criterion microbenchmarks.
#[derive(Copy, Clone, Debug)]
pub struct SyntheticPvTopo05Spec<'a> {
    pub num_members: u8,
    pub channels: u16,
    pub bigru_hidden: u16,
    pub num_blocks: u8,
    pub dilations: &'a [u16],
    pub crf_temperatures_f32: [f32; 4],
    pub loc10_temperatures_f32: [[f32; LOC10_N]; 4],
    pub memassoc4_temperatures_f32: [[f32; MEM4_N]; 4],
    pub min_tm_duration_aa: u8,
    pub global_ctx_block_mask: u8,
    pub global_ctx_bottleneck: u8,
    pub loc_head_bottleneck: u8,
    pub use_loc_global_ctx: bool,
}

impl<'a> SyntheticPvTopo05Spec<'a> {
    /// Creates a standard `PVTOPO05` `A1V2Loc10` synthetic spec (`D_min = 15`, `global_ctx` on odd
    /// blocks within `0..num_blocks`, bottleneck `16`, `loc_head_bottleneck = 24`).
    #[must_use]
    pub fn canonical(
        num_members: u8,
        channels: u16,
        num_blocks: u8,
        dilations: &'a [u16],
        crf_temperatures_f32: [f32; 4],
    ) -> Self {
        let active_mask = if num_blocks >= 8 {
            u8::MAX
        } else {
            (1u8 << num_blocks).wrapping_sub(1)
        };
        let gc_mask = PVTOPO_DEFAULT_GLOBAL_CTX_BLOCK_MASK & active_mask;
        Self {
            num_members,
            channels,
            bigru_hidden: 0,
            num_blocks,
            dilations,
            crf_temperatures_f32,
            loc10_temperatures_f32: [[1.0; LOC10_N]; 4],
            memassoc4_temperatures_f32: [[1.0; MEM4_N]; 4],
            min_tm_duration_aa: PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
            global_ctx_block_mask: gc_mask,
            global_ctx_bottleneck: if gc_mask != 0 {
                PVTOPO_DEFAULT_GLOBAL_CTX_BOTTLENECK
            } else {
                0
            },
            loc_head_bottleneck: PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK,
            use_loc_global_ctx: false,
        }
    }
}

struct SynthHeaderParams<'a> {
    spec: &'a SyntheticPvTopo05Spec<'a>,
    grammar: &'a PvTopoGrammar,
    stride_u64: u64,
    payload_len: usize,
    payload_crc32c: u32,
    payload_sha256: [u8; 32],
    input_dim: u16,
    num_states: u8,
    num_loc_classes: u8,
    num_mem_assoc: u8,
}

fn assemble_synthetic_header(p: &SynthHeaderParams<'_>) -> RawPvTopo5Header {
    let mut dil_arr = [0u16; PVTOPO_MAX_BLOCKS];
    for (dst, &src) in dil_arr
        .iter_mut()
        .zip(p.spec.dilations.iter().take(usize::from(p.spec.num_blocks)))
    {
        *dst = src;
    }
    let arch_id = if p.spec.bigru_hidden > 0 {
        PvTopoArchId::A1V2BiGruLoc10
    } else {
        PvTopoArchId::A1V2Loc10
    };
    let flags = if p.spec.use_loc_global_ctx {
        PVTOPO_V5_CANONICAL_FLAGS | PVTOPO_FLAG_LOC10_GLOBAL_CTX
    } else {
        PVTOPO_V5_CANONICAL_FLAGS
    };
    let mut hdr = RawPvTopo5Header {
        magic: PVTOPO_MAGIC,
        version: PVTOPO_VERSION_V5,
        arch_id: u32::from(arch_id as u8),
        payload_offset: PVTOPO_HEADER_BYTES as u64,
        payload_bytes: p.payload_len as u64,
        member_stride_bytes: p.stride_u64,
        payload_crc32c: p.payload_crc32c,
        header_crc32c: 0,
        payload_sha256: p.payload_sha256,
        crf_temperatures_f32: p.spec.crf_temperatures_f32,
        loc10_temperatures_f32: p.spec.loc10_temperatures_f32,
        memassoc4_temperatures_f32: p.spec.memassoc4_temperatures_f32,
        legal_start_mask: p.grammar.legal_start_mask,
        legal_end_mask: p.grammar.legal_end_mask,
        next_state_masks: p.grammar.next_state_masks,
        layer_norm_eps: 1.0e-5,
        flags,
        dilations: dil_arr,
        input_dim: p.input_dim,
        channels: p.spec.channels,
        bigru_hidden: p.spec.bigru_hidden,
        num_members: p.spec.num_members,
        num_states: p.num_states,
        num_loc_classes: p.num_loc_classes,
        num_mem_assoc: p.num_mem_assoc,
        stem_k1: 3,
        stem_k2: 9,
        kernel_size: 7,
        num_blocks: p.spec.num_blocks,
        expand_ratio: 2,
        min_tm_duration_aa: p.spec.min_tm_duration_aa,
        global_ctx_block_mask: p.spec.global_ctx_block_mask,
        global_ctx_bottleneck: p.spec.global_ctx_bottleneck,
        loc_head_bottleneck: p.spec.loc_head_bottleneck,
        weight_dtype: PVTOPO_WEIGHT_DTYPE_F32,
        reserved: [0u8; 48],
    };
    hdr.header_crc32c = compute_header_crc32c(bytemuck::bytes_of(&hdr));
    hdr
}

/// Deterministic synthetic `PVTOPO05` binary image builder (`channels` must be a multiple of `32`
/// in `32..=512`).
pub fn build_synthetic_pvtopo05_from_spec(
    spec: &SyntheticPvTopo05Spec<'_>,
) -> Result<AlignedPvTopoBuf, PvTopoError> {
    let input_dim = u16::try_from(PVTOPO_FEATURE_DIM)
        .map_err(|_| PvTopoError::InvalidDimensions("input_dim"))?;
    let num_states =
        u8::try_from(S_LATENT).map_err(|_| PvTopoError::InvalidDimensions("num_states"))?;
    let num_loc_classes =
        u8::try_from(LOC10_N).map_err(|_| PvTopoError::InvalidDimensions("num_loc_classes"))?;
    let num_mem_assoc =
        u8::try_from(MEM4_N).map_err(|_| PvTopoError::InvalidDimensions("num_mem_assoc"))?;

    let stride_u64 = compute_pvtopo5_member_stride_u64(PvTopo5StrideDims {
        input_dim,
        channels: spec.channels,
        bigru_hidden: spec.bigru_hidden,
        stem_k1: 3,
        stem_k2: 9,
        kernel_size: 7,
        num_blocks: spec.num_blocks,
        expand_ratio: 2,
        num_states,
        num_loc_classes,
        num_mem_assoc,
        global_ctx_block_mask: spec.global_ctx_block_mask,
        global_ctx_bottleneck: spec.global_ctx_bottleneck,
        loc_head_bottleneck: spec.loc_head_bottleneck,
        use_loc_global_ctx: spec.use_loc_global_ctx,
    })?;
    let stride = usize::try_from(stride_u64)
        .map_err(|_| PvTopoError::InvalidDimensions("stride exceeds usize"))?;
    let payload_len = usize::from(spec.num_members)
        .checked_mul(stride)
        .ok_or(PvTopoError::InvalidDimensions("payload overflow"))?;
    let total_len = PVTOPO_HEADER_BYTES
        .checked_add(payload_len)
        .ok_or(PvTopoError::InvalidDimensions("total len overflow"))?;

    let mut raw = vec![0u8; total_len];
    let grammar = PvTopoGrammar::CANONICAL;
    let dims = SynthDims {
        channels: usize::from(spec.channels),
        bigru_hidden: usize::from(spec.bigru_hidden),
        expand_ratio: 2,
        stem_k1: 3,
        stem_k2: 9,
        blk_k: 7,
        num_blocks: usize::from(spec.num_blocks),
        global_ctx_block_mask: spec.global_ctx_block_mask,
        global_ctx_bottleneck: usize::from(spec.global_ctx_bottleneck),
        loc_head_bottleneck: usize::from(spec.loc_head_bottleneck),
        use_loc_global_ctx: spec.use_loc_global_ctx,
    };
    for m_idx in 0..usize::from(spec.num_members) {
        let mut cursor = PVTOPO_HEADER_BYTES + m_idx * stride;
        fill_synthetic_member_payload(&mut raw, &mut cursor, m_idx, &dims, &grammar);
    }

    let payload = &raw[PVTOPO_HEADER_BYTES..];
    let payload_crc32c = crc32c::crc32c(payload);
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    let hdr = assemble_synthetic_header(&SynthHeaderParams {
        spec,
        grammar: &grammar,
        stride_u64,
        payload_len,
        payload_crc32c,
        payload_sha256: sha.finalize_raw(),
        input_dim,
        num_states,
        num_loc_classes,
        num_mem_assoc,
    });
    raw[..PVTOPO_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));

    let buf = AlignedPvTopoBuf::from_slice(&raw);
    let _ = buf.validate()?;
    Ok(buf)
}

/// Convenience wrapper constructing a canonical synthetic `PVTOPO05` `A1V2Loc10` buffer (`D_min = 15`,
/// `channels` must be a multiple of `32` in `32..=512`).
pub fn build_synthetic_pvtopo05_buf(
    num_members: u8,
    channels: u16,
    num_blocks: u8,
    dilations: &[u16],
    crf_temperatures_f32: [f32; 4],
) -> Result<AlignedPvTopoBuf, PvTopoError> {
    build_synthetic_pvtopo05_from_spec(&SyntheticPvTopo05Spec::canonical(
        num_members,
        channels,
        num_blocks,
        dilations,
        crf_temperatures_f32,
    ))
}

struct SynthDims {
    channels: usize,
    bigru_hidden: usize,
    expand_ratio: usize,
    stem_k1: usize,
    stem_k2: usize,
    blk_k: usize,
    num_blocks: usize,
    global_ctx_block_mask: u8,
    global_ctx_bottleneck: usize,
    loc_head_bottleneck: usize,
    use_loc_global_ctx: bool,
}

fn fill_synthetic_crf_and_loc_head(
    raw: &mut [u8],
    cursor: &mut usize,
    m_idx: usize,
    dims: &SynthDims,
    grammar: &PvTopoGrammar,
) {
    let d = if dims.bigru_hidden > 0 {
        2 * dims.bigru_hidden
    } else {
        dims.channels
    };
    let lbn = dims.loc_head_bottleneck;

    write_synth_const(raw, cursor, d, 1.0);
    write_synth_const(raw, cursor, d, 0.0);
    write_synth_tensor(raw, cursor, S_LATENT * d, 400 + m_idx, 0.015);
    write_synth_tensor(raw, cursor, S_LATENT, 500 + m_idx, 0.05);

    let mut start_s = [0.0_f32; S_LATENT];
    let mut end_s = [0.0_f32; S_LATENT];
    let mut trans_s = [0.0_f32; S_LATENT * S_LATENT];
    let mut tax_bias = [0.0_f32; TAX6_N * S_LATENT];
    for i in 0..S_LATENT {
        if grammar.start_allowed(i) {
            #[expect(
                clippy::cast_precision_loss,
                reason = "small state/member indices (<= 23) fit losslessly in f32"
            )]
            {
                start_s[i] = ((i as f32) - 11.0) * 0.02 + (m_idx as f32) * 0.005;
                for tax in 0..TAX6_N {
                    tax_bias[tax * S_LATENT + i] =
                        (((tax * 5 + i + m_idx) % 7) as f32 - 3.0) * 0.01;
                }
            }
        }
        if grammar.end_allowed(i) {
            #[expect(
                clippy::cast_precision_loss,
                reason = "small state index (<= 23) fits losslessly in f32"
            )]
            {
                end_s[i] = (11.0 - i as f32) * 0.02;
            }
        }
        for j in 0..S_LATENT {
            if grammar.trans_allowed(i, j) {
                trans_s[i * S_LATENT + j] = if i == j { 0.4 } else { -0.1 };
            }
        }
    }
    for slice in [
        start_s.as_slice(),
        end_s.as_slice(),
        trans_s.as_slice(),
        tax_bias.as_slice(),
    ] {
        let b: &[u8] = bytemuck::cast_slice(slice);
        raw[*cursor..*cursor + b.len()].copy_from_slice(b);
        *cursor += align64_usize(b.len()).unwrap_or(b.len());
    }

    let loc_in = (if dims.use_loc_global_ctx { 3 * d } else { d }) + TAX6_N;
    let mem_in = 2 * d + TAX6_N;
    write_synth_tensor(raw, cursor, LOC10_N * d, 800 + m_idx, 0.02);
    write_synth_tensor(raw, cursor, LOC10_N, 810 + m_idx, 0.03);
    write_synth_tensor(raw, cursor, lbn * loc_in, 820 + m_idx, 0.015);
    write_synth_const(raw, cursor, lbn, 0.0);
    write_synth_const(raw, cursor, lbn, 1.0);
    write_synth_const(raw, cursor, lbn, 0.0);
    write_synth_tensor(raw, cursor, LOC10_N * lbn, 830 + m_idx, 0.025);
    write_synth_tensor(raw, cursor, LOC10_N, 840 + m_idx, 0.05);
    write_synth_tensor(raw, cursor, lbn * mem_in, 850 + m_idx, 0.015);
    write_synth_const(raw, cursor, lbn, 0.0);
    write_synth_const(raw, cursor, lbn, 1.0);
    write_synth_const(raw, cursor, lbn, 0.0);
    write_synth_tensor(raw, cursor, MEM4_N * lbn, 860 + m_idx, 0.025);
    write_synth_tensor(raw, cursor, MEM4_N, 870 + m_idx, 0.04);
}

fn fill_synthetic_member_payload(
    raw: &mut [u8],
    cursor: &mut usize,
    m_idx: usize,
    dims: &SynthDims,
    grammar: &PvTopoGrammar,
) {
    let c = dims.channels;
    let half = c / 2;
    let exp_c = c * dims.expand_ratio;
    let two_c = 2 * c;
    let bn = dims.global_ctx_bottleneck;

    write_synth_tensor(
        raw,
        cursor,
        dims.stem_k1 * half * PVTOPO_FEATURE_DIM,
        1 + m_idx,
        0.01,
    );
    write_synth_const(raw, cursor, half, 0.0);
    write_synth_tensor(
        raw,
        cursor,
        dims.stem_k2 * half * PVTOPO_FEATURE_DIM,
        29 + m_idx,
        0.01,
    );
    write_synth_const(raw, cursor, half, 0.0);
    write_synth_const(raw, cursor, c, 1.0);
    write_synth_const(raw, cursor, c, 0.0);

    for b in 0..dims.num_blocks {
        write_synth_tensor(raw, cursor, dims.blk_k * c, 100 + b * 7 + m_idx, 0.02);
        write_synth_const(raw, cursor, c, 0.0);
        write_synth_const(raw, cursor, c, 1.0);
        write_synth_const(raw, cursor, c, 0.0);
        write_synth_tensor(raw, cursor, exp_c * c, 200 + b * 11 + m_idx, 0.008);
        write_synth_const(raw, cursor, exp_c, 0.0);
        write_synth_tensor(raw, cursor, c * exp_c, 300 + b * 13 + m_idx, 0.008);
        write_synth_const(raw, cursor, c, 0.0);
        if b < PVTOPO_MAX_BLOCKS && ((dims.global_ctx_block_mask >> b) & 1) != 0 {
            write_synth_tensor(raw, cursor, bn * two_c, 600 + b * 17 + m_idx, 0.01);
            write_synth_const(raw, cursor, bn, 0.0);
            write_synth_const(raw, cursor, bn, 1.0);
            write_synth_const(raw, cursor, bn, 0.0);
            write_synth_tensor(raw, cursor, two_c * bn, 700 + b * 19 + m_idx, 0.01);
            write_synth_const(raw, cursor, two_c, 0.0);
        }
    }

    if dims.bigru_hidden > 0 {
        let h = dims.bigru_hidden;
        let three_h = 3 * h;
        for dir in 0..2 {
            write_synth_tensor(raw, cursor, three_h * c, 750 + dir * 23 + m_idx, 0.01);
            write_synth_tensor(raw, cursor, three_h * h, 760 + dir * 23 + m_idx, 0.01);
            write_synth_const(raw, cursor, three_h, 0.0);
            write_synth_const(raw, cursor, three_h, 0.0);
        }
    }

    fill_synthetic_crf_and_loc_head(raw, cursor, m_idx, dims, grammar);
}

fn write_synth_tensor(raw: &mut [u8], cursor: &mut usize, numel: usize, seed: usize, scale: f32) {
    let mut vals = Vec::with_capacity(numel);
    for i in 0..numel {
        #[expect(
            clippy::cast_precision_loss,
            reason = "modulo 29 value in 0..29 fits losslessly in f32"
        )]
        let centered = (((i.wrapping_mul(17) ^ seed.wrapping_mul(31)) % 29) as f32) - 14.0;
        vals.push(centered * scale);
    }
    let bytes: &[u8] = bytemuck::cast_slice(&vals);
    raw[*cursor..*cursor + bytes.len()].copy_from_slice(bytes);
    *cursor += align64_usize(bytes.len()).unwrap_or(bytes.len());
}

fn write_synth_const(raw: &mut [u8], cursor: &mut usize, numel: usize, val: f32) {
    let vals = vec![val; numel];
    let bytes: &[u8] = bytemuck::cast_slice(&vals);
    raw[*cursor..*cursor + bytes.len()].copy_from_slice(bytes);
    *cursor += align64_usize(bytes.len()).unwrap_or(bytes.len());
}
