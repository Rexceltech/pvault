//! Zero-Copy 64-Byte-Aligned `PVTOPO01` Binary Format, Two-Stage Proof-Token Validator &
//! Safe `AlignedPvTopoBuf` (`pvault_core::biophysics::pvtopo::format`, `INV-TOPO-RUST-INFERENCE-1`).

use super::types::{
    PVTOPO_ALIGN, PVTOPO_ALL_VALID_CRF_MASK, PVTOPO_FEATURE_DIM, PVTOPO_HEADER_BYTES, PVTOPO_MAGIC,
    PVTOPO_MAX_BLOCKS, PVTOPO_MAX_CHANNELS, PVTOPO_MAX_EXPAND_RATIO, PVTOPO_MAX_KERNEL_SIZE,
    PVTOPO_MAX_MEMBERS, PVTOPO_MAX_MIN_TM_DURATION_AA, PVTOPO_NUM_CRF_STATES, PVTOPO_TEMP_MAX,
    PVTOPO_TEMP_MIN, PVTOPO_VERSION_V1, PVTOPO_VERSION_V2, PvTopoArchId, PvTopoError,
};
use crate::sha256::Sha256Hasher;

/// 256-byte naturally aligned `#[repr(C, align(64))]` wire header matching
/// `pvault/scripts/topo_train/export_pvtopo.py` (`_PVTOPO_HEADER_STRUCT`) byte-for-byte.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvTopoHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub arch_id: u32,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub member_stride_bytes: u64,
    pub temperatures_f32: [f32; 4],
    pub payload_crc32c: u32,
    pub header_crc32c: u32,
    pub payload_sha256: [u8; 32],
    pub dilations: [u16; PVTOPO_MAX_BLOCKS],
    pub input_dim: u16,
    pub channels: u16,
    pub legal_start_mask: u16,
    pub legal_end_mask: u16,
    pub next_state_masks: [u16; PVTOPO_NUM_CRF_STATES],
    pub num_members: u8,
    pub num_states: u8,
    pub stem_kernel_size: u8,
    pub kernel_size: u8,
    pub num_blocks: u8,
    pub expand_ratio: u8,
    pub layer_norm_eps: f32,
    pub flags: u32,
    /// Minimum α-TM helix residency duration in residues (`version == 1` requires `0` -> runtime `1`;
    /// `version == 2` requires `1..=32`, canonical v3 = `10`).
    pub min_tm_duration_aa: u8,
    pub reserved: [u8; 95],
}

const _: () = assert!(core::mem::size_of::<RawPvTopoHeader>() == PVTOPO_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawPvTopoHeader>() == PVTOPO_ALIGN);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, payload_offset) == 16);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, temperatures_f32) == 40);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, payload_crc32c) == 56);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, header_crc32c) == 60);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, payload_sha256) == 64);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, dilations) == 96);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, next_state_masks) == 120);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, num_members) == 146);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, layer_norm_eps) == 152);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, flags) == 156);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, min_tm_duration_aa) == 160);
const _: () = assert!(core::mem::offset_of!(RawPvTopoHeader, reserved) == 161);

/// Computes the exact 252-byte `header_crc32c` over `header[0..60] || header[64..256]` matching
/// `export_pvtopo.py` (`crc32c(buf[64:256], init=crc32c(buf[0:60]))`).
#[inline]
#[must_use]
pub fn compute_header_crc32c(header_bytes: &[u8]) -> u32 {
    let prefix = crc32c::crc32c(&header_bytes[0..60]);
    crc32c::crc32c_append(prefix, &header_bytes[64..PVTOPO_HEADER_BYTES])
}

/// Validated architectural hyperparameters extracted from [`RawPvTopoHeader`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PvTopoConfig {
    pub format_version: u32,
    pub arch_id: PvTopoArchId,
    pub num_members: usize,
    pub input_dim: usize,
    pub channels: usize,
    pub stem_kernel_size: usize,
    pub kernel_size: usize,
    pub num_blocks: usize,
    pub expand_ratio: usize,
    pub dilations: [usize; PVTOPO_MAX_BLOCKS],
    pub layer_norm_eps: f32,
    pub member_stride_bytes: usize,
    pub min_tm_duration_aa: usize,
}

impl PvTopoConfig {
    /// Active dilation factors (`len == num_blocks`).
    #[inline]
    #[must_use]
    pub fn active_dilations(&self) -> &[usize] {
        &self.dilations[..self.num_blocks]
    }
}

/// Validated 13-state graph-disjoint CRF transition grammar.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PvTopoGrammar {
    pub legal_start_mask: u16,
    pub legal_end_mask: u16,
    pub next_state_masks: [u16; PVTOPO_NUM_CRF_STATES],
}

impl PvTopoGrammar {
    /// Canonical `RM-176` 13-state graph-disjoint CRF grammar (`INV-TOPO-PVTOPO01-FORMAT-1`).
    pub const CANONICAL: Self = Self {
        legal_start_mask: 8_191, // 0x1FFF
        legal_end_mask: 7_695,   // 0x1E0F
        next_state_masks: [
            513, 1_026, 2_052, 4_104, 3_094, 34, 66, 1_667, 1_795, 514, 1_025, 2_056, 4_100,
        ],
    };

    #[inline]
    #[must_use]
    pub const fn start_allowed(&self, s: usize) -> bool {
        ((self.legal_start_mask >> s) & 1) != 0
    }

    #[inline]
    #[must_use]
    pub const fn end_allowed(&self, s: usize) -> bool {
        ((self.legal_end_mask >> s) & 1) != 0
    }

    #[inline]
    #[must_use]
    pub const fn trans_allowed(&self, u: usize, v: usize) -> bool {
        ((self.next_state_masks[u] >> v) & 1) != 0
    }

    /// Returns `true` iff `self` is a valid graph-disjoint subgraph of [`Self::CANONICAL`]:
    /// zero transitions outside `CANONICAL.next_state_masks` and zero end-state bits on sorting
    /// states `4..=8`. Guarantees exact 8-class partition identity `LSE(log Z_c) == log Z_all`.
    #[inline]
    #[must_use]
    pub const fn is_canonical_subgraph(&self) -> bool {
        if (self.legal_end_mask & !Self::CANONICAL.legal_end_mask) != 0 {
            return false;
        }
        let mut u = 0usize;
        while u < PVTOPO_NUM_CRF_STATES {
            if (self.next_state_masks[u] & !Self::CANONICAL.next_state_masks[u]) != 0 {
                return false;
            }
            u += 1;
        }
        true
    }
}

/// Opaque proof token certifying that a `PVTOPO01` byte image passed full fail-closed validation
/// (header CRC32C, payload CRC32C, payload SHA-256, 64B tensor offsets, zero tail padding, and
/// finite `f32` weights). Enables $O(1)$ zero-copy [`PvTopoWeightsView::from_validated_bytes`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PvTopoWeightsProof {
    config: PvTopoConfig,
    grammar: PvTopoGrammar,
    temperatures_f32: [f32; 4],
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

    /// Validated per-regime Gibbs temperatures `[1D, 1D+MSA, 1D+3D, 1D+MSA+3D]`.
    #[inline]
    #[must_use]
    pub const fn temperatures_f32(&self) -> [f32; 4] {
        self.temperatures_f32
    }
}

/// Single 64-byte cache-line-aligned block backing [`AlignedPvTopoBuf`].
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedBlock64([u8; PVTOPO_ALIGN]);

const _: () = assert!(core::mem::size_of::<AlignedBlock64>() == PVTOPO_ALIGN);
const _: () = assert!(core::mem::align_of::<AlignedBlock64>() == PVTOPO_ALIGN);

/// Safe 64-byte-aligned owned byte buffer for loading `PVTOPO01` weights from arbitrary byte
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

/// Zero-copy read-only view of one dilated depthwise-separable residual block.
#[derive(Copy, Clone, Debug)]
pub struct PvTopoBlockView<'a> {
    /// Tap-first `[K, C]` depthwise weights.
    pub dwconv_weight: &'a [f32],
    pub dwconv_bias: &'a [f32],
    pub ln_weight: &'a [f32],
    pub ln_bias: &'a [f32],
    /// Pre-packed BLIS `[C*expand/16, C, 16]` panels.
    pub pw1_panels: &'a [[f32; 16]],
    pub pw1_bias: &'a [f32],
    /// Pre-packed BLIS `[C/16, C*expand, 16]` panels.
    pub pw2_panels: &'a [[f32; 16]],
    pub pw2_bias: &'a [f32],
}

/// Zero-copy read-only view of one complete `A1` ensemble member inside a `PVTOPO01` buffer.
#[derive(Copy, Clone, Debug)]
pub struct PvTopoMemberView<'a> {
    /// Pre-packed BLIS `[K_stem, C/16, 59, 16]` panels flattened as `&[[f32; 16]]`.
    pub stem_conv_panels: &'a [[f32; 16]],
    pub stem_conv_bias: &'a [f32],
    pub stem_ln_weight: &'a [f32],
    pub stem_ln_bias: &'a [f32],
    blocks: [Option<PvTopoBlockView<'a>>; PVTOPO_MAX_BLOCKS],
    num_blocks: usize,
    pub out_ln_weight: &'a [f32],
    pub out_ln_bias: &'a [f32],
    /// Row-major `[13, C]` emission head weights.
    pub head_weight: &'a [f32],
    pub head_bias: &'a [f32],
    pub crf_start_scores: &'a [f32],
    pub crf_end_scores: &'a [f32],
    /// Row-major `[13, 13]` CRF transition matrix.
    pub crf_transitions: &'a [f32],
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

/// Zero-copy, zero-heap view over a validated 64-byte-aligned `PVTOPO01` binary weight image.
#[derive(Copy, Clone, Debug)]
pub struct PvTopoWeightsView<'a> {
    config: PvTopoConfig,
    grammar: PvTopoGrammar,
    temperatures_f32: [f32; 4],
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
            temperatures_f32: proof.temperatures_f32,
            members,
        })
    }

    /// Validated model hyperparameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> PvTopoConfig {
        self.config
    }

    /// Validated 13-state CRF transition grammar.
    #[inline]
    #[must_use]
    pub const fn grammar(&self) -> PvTopoGrammar {
        self.grammar
    }

    /// Validated per-regime Gibbs temperatures `[1D, 1D+MSA, 1D+3D, 1D+MSA+3D]`.
    #[inline]
    #[must_use]
    pub const fn temperatures_f32(&self) -> [f32; 4] {
        self.temperatures_f32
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
fn cast_header_ref(bytes: &[u8]) -> Result<&RawPvTopoHeader, PvTopoError> {
    bytemuck::try_from_bytes::<RawPvTopoHeader>(&bytes[..PVTOPO_HEADER_BYTES]).map_err(|_| {
        PvTopoError::UnalignedBuffer {
            addr: bytes.as_ptr() as usize,
            required_align: PVTOPO_ALIGN,
        }
    })
}

/// Computes the exact 64B-aligned byte stride for one `A1` member from validated dimensions
/// using checked `u64` arithmetic (safe on 32-bit `wasm32`).
pub fn compute_a1_member_stride_u64(
    input_dim: u16,
    channels: u16,
    stem_kernel_size: u8,
    kernel_size: u8,
    num_blocks: u8,
    expand_ratio: u8,
    num_states: u8,
) -> Result<u64, PvTopoError> {
    let in_d = u64::from(input_dim);
    let c = u64::from(channels);
    let k_stem = u64::from(stem_kernel_size);
    let k_blk = u64::from(kernel_size);
    let n_blk = u64::from(num_blocks);
    let exp_c = c
        .checked_mul(u64::from(expand_ratio))
        .ok_or(PvTopoError::InvalidDimensions("expand_channels overflow"))?;
    let s = u64::from(num_states);

    let add_tensor = |acc: u64, numel: u64| -> Result<u64, PvTopoError> {
        let raw = numel
            .checked_mul(4)
            .ok_or(PvTopoError::InvalidDimensions("tensor bytes overflow"))?;
        let aligned = align64_u64(raw).ok_or(PvTopoError::InvalidDimensions("align64 overflow"))?;
        acc.checked_add(aligned)
            .ok_or(PvTopoError::InvalidDimensions("member stride overflow"))
    };

    let mut total = 0u64;
    // Stem: weight [k_stem, c/16, in_d, 16] == k_stem * c * in_d, bias [c], ln_w [c], ln_b [c]
    let stem_w = k_stem
        .checked_mul(c)
        .and_then(|v| v.checked_mul(in_d))
        .ok_or(PvTopoError::InvalidDimensions("stem weight overflow"))?;
    total = add_tensor(total, stem_w)?;
    total = add_tensor(total, c)?;
    total = add_tensor(total, c)?;
    total = add_tensor(total, c)?;

    // Blocks 0..num_blocks
    let dw_w = k_blk
        .checked_mul(c)
        .ok_or(PvTopoError::InvalidDimensions("dwconv weight overflow"))?;
    let pw_w = exp_c
        .checked_mul(c)
        .ok_or(PvTopoError::InvalidDimensions("pw weight overflow"))?;
    for _ in 0..n_blk {
        total = add_tensor(total, dw_w)?;
        total = add_tensor(total, c)?;
        total = add_tensor(total, c)?;
        total = add_tensor(total, c)?;
        total = add_tensor(total, pw_w)?;
        total = add_tensor(total, exp_c)?;
        total = add_tensor(total, pw_w)?;
        total = add_tensor(total, c)?;
    }

    // Out LN + Head + CRF
    total = add_tensor(total, c)?;
    total = add_tensor(total, c)?;
    total = add_tensor(
        total,
        s.checked_mul(c)
            .ok_or(PvTopoError::InvalidDimensions("head weight overflow"))?,
    )?;
    total = add_tensor(total, s)?;
    total = add_tensor(total, s)?;
    total = add_tensor(total, s)?;
    total = add_tensor(
        total,
        s.checked_mul(s)
            .ok_or(PvTopoError::InvalidDimensions("crf trans overflow"))?,
    )?;
    Ok(total)
}

fn resolve_header_version_and_duration(hdr: &RawPvTopoHeader) -> Result<(u32, usize), PvTopoError> {
    match hdr.version {
        PVTOPO_VERSION_V1 => {
            if hdr.min_tm_duration_aa != 0 {
                return Err(PvTopoError::InvalidMinTmDuration {
                    version: PVTOPO_VERSION_V1,
                    value: hdr.min_tm_duration_aa,
                });
            }
            Ok((PVTOPO_VERSION_V1, 1))
        }
        PVTOPO_VERSION_V2 => {
            if hdr.min_tm_duration_aa == 0 || hdr.min_tm_duration_aa > PVTOPO_MAX_MIN_TM_DURATION_AA
            {
                return Err(PvTopoError::InvalidMinTmDuration {
                    version: PVTOPO_VERSION_V2,
                    value: hdr.min_tm_duration_aa,
                });
            }
            Ok((PVTOPO_VERSION_V2, usize::from(hdr.min_tm_duration_aa)))
        }
        found => Err(PvTopoError::UnsupportedVersion {
            found,
            expected: PVTOPO_VERSION_V2,
        }),
    }
}

struct ValidatedHeaderArch {
    format_version: u32,
    min_tm_duration_aa: usize,
    arch_id: PvTopoArchId,
    dilations: [usize; PVTOPO_MAX_BLOCKS],
}

fn validate_header_arch_and_dims(
    hdr: &RawPvTopoHeader,
) -> Result<ValidatedHeaderArch, PvTopoError> {
    if hdr.magic != PVTOPO_MAGIC {
        return Err(PvTopoError::InvalidMagic(hdr.magic));
    }
    let (format_version, min_tm_duration_aa) = resolve_header_version_and_duration(hdr)?;
    let arch_id =
        PvTopoArchId::from_u32(hdr.arch_id).ok_or(PvTopoError::UnsupportedArchId(hdr.arch_id))?;
    if hdr.flags != 0 {
        return Err(PvTopoError::UnsupportedFlags(hdr.flags));
    }
    if hdr.reserved.iter().any(|&b| b != 0) {
        return Err(PvTopoError::NonZeroReservedBytes);
    }
    if usize::from(hdr.input_dim) != PVTOPO_FEATURE_DIM {
        return Err(PvTopoError::InvalidDimensions("input_dim != 59"));
    }
    if usize::from(hdr.num_states) != PVTOPO_NUM_CRF_STATES {
        return Err(PvTopoError::InvalidDimensions("num_states != 13"));
    }
    if hdr.channels < 16 || hdr.channels > PVTOPO_MAX_CHANNELS || !hdr.channels.is_multiple_of(16) {
        return Err(PvTopoError::InvalidDimensions(
            "channels must be multiple of 16 in 16..=1024",
        ));
    }
    if hdr.stem_kernel_size == 0
        || hdr.stem_kernel_size > PVTOPO_MAX_KERNEL_SIZE
        || hdr.stem_kernel_size.is_multiple_of(2)
    {
        return Err(PvTopoError::InvalidDimensions(
            "stem_kernel_size must be odd in 1..=31",
        ));
    }
    if hdr.kernel_size == 0
        || hdr.kernel_size > PVTOPO_MAX_KERNEL_SIZE
        || hdr.kernel_size.is_multiple_of(2)
    {
        return Err(PvTopoError::InvalidDimensions(
            "kernel_size must be odd in 1..=31",
        ));
    }
    let num_blocks = usize::from(hdr.num_blocks);
    if num_blocks == 0 || num_blocks > PVTOPO_MAX_BLOCKS {
        return Err(PvTopoError::InvalidDimensions("num_blocks out of 1..=8"));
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
    Ok(ValidatedHeaderArch {
        format_version,
        min_tm_duration_aa,
        arch_id,
        dilations,
    })
}

fn validate_header_fields(
    hdr: &RawPvTopoHeader,
) -> Result<(PvTopoConfig, PvTopoGrammar), PvTopoError> {
    let ValidatedHeaderArch {
        format_version,
        min_tm_duration_aa,
        arch_id,
        dilations,
    } = validate_header_arch_and_dims(hdr)?;
    for (idx, &t) in hdr.temperatures_f32.iter().enumerate() {
        if !t.is_finite() || !(PVTOPO_TEMP_MIN..=PVTOPO_TEMP_MAX).contains(&t) {
            return Err(PvTopoError::InvalidTemperature {
                regime_idx: idx,
                value: t,
            });
        }
    }

    let grammar = validate_grammar_masks(hdr)?;

    if hdr.payload_offset != PVTOPO_HEADER_BYTES as u64 {
        return Err(PvTopoError::InvalidDimensions("payload_offset != 256"));
    }
    let expected_stride_u64 = compute_a1_member_stride_u64(
        hdr.input_dim,
        hdr.channels,
        hdr.stem_kernel_size,
        hdr.kernel_size,
        hdr.num_blocks,
        hdr.expand_ratio,
        hdr.num_states,
    )?;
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
            format_version,
            arch_id,
            num_members: usize::from(hdr.num_members),
            input_dim: usize::from(hdr.input_dim),
            channels: usize::from(hdr.channels),
            stem_kernel_size: usize::from(hdr.stem_kernel_size),
            kernel_size: usize::from(hdr.kernel_size),
            num_blocks: usize::from(hdr.num_blocks),
            expand_ratio: usize::from(hdr.expand_ratio),
            dilations,
            layer_norm_eps: hdr.layer_norm_eps,
            member_stride_bytes,
            min_tm_duration_aa,
        },
        grammar,
    ))
}

fn validate_grammar_masks(hdr: &RawPvTopoHeader) -> Result<PvTopoGrammar, PvTopoError> {
    if hdr.legal_start_mask == 0 || (hdr.legal_start_mask & !PVTOPO_ALL_VALID_CRF_MASK) != 0 {
        return Err(PvTopoError::InvalidGrammarMask("legal_start_mask"));
    }
    if hdr.legal_end_mask == 0 || (hdr.legal_end_mask & !PVTOPO_ALL_VALID_CRF_MASK) != 0 {
        return Err(PvTopoError::InvalidGrammarMask("legal_end_mask"));
    }
    for &m in &hdr.next_state_masks {
        if m == 0 || (m & !PVTOPO_ALL_VALID_CRF_MASK) != 0 {
            return Err(PvTopoError::InvalidGrammarMask("next_state_masks entry"));
        }
    }
    Ok(PvTopoGrammar {
        legal_start_mask: hdr.legal_start_mask,
        legal_end_mask: hdr.legal_end_mask,
        next_state_masks: hdr.next_state_masks,
    })
}

fn validate_member_tensors(
    member_bytes: &[u8],
    cfg: PvTopoConfig,
    member_idx: usize,
) -> Result<(), PvTopoError> {
    let c = cfg.channels;
    let exp_c = c * cfg.expand_ratio;
    let s = PVTOPO_NUM_CRF_STATES;
    let mut cursor = 0usize;
    let mut tensor_idx = 0usize;

    let mut check_tensor = |numel: usize| -> Result<(), PvTopoError> {
        let raw_bytes = numel
            .checked_mul(4)
            .ok_or(PvTopoError::InvalidDimensions("tensor bytes overflow"))?;
        let padded = align64_usize(raw_bytes)
            .ok_or(PvTopoError::InvalidDimensions("tensor align64 overflow"))?;
        let end_raw = cursor
            .checked_add(raw_bytes)
            .ok_or(PvTopoError::InvalidDimensions("tensor end overflow"))?;
        let end_pad = cursor
            .checked_add(padded)
            .ok_or(PvTopoError::InvalidDimensions("tensor padded end overflow"))?;
        let raw_slice = member_bytes
            .get(cursor..end_raw)
            .ok_or(PvTopoError::InvalidDimensions("tensor truncated"))?;
        let floats: &[f32] =
            bytemuck::try_cast_slice(raw_slice).map_err(|_| PvTopoError::UnalignedBuffer {
                addr: raw_slice.as_ptr() as usize,
                required_align: 4,
            })?;
        for (elem_idx, &v) in floats.iter().enumerate() {
            if !v.is_finite() {
                return Err(PvTopoError::NonFiniteWeight {
                    member_idx,
                    tensor_idx,
                    elem_idx,
                });
            }
        }
        let pad_slice = member_bytes
            .get(end_raw..end_pad)
            .ok_or(PvTopoError::InvalidDimensions("tensor pad truncated"))?;
        if pad_slice.iter().any(|&b| b != 0) {
            return Err(PvTopoError::NonZeroTailPadding {
                member_idx,
                tensor_idx,
            });
        }
        cursor = end_pad;
        tensor_idx += 1;
        Ok(())
    };

    check_tensor(cfg.stem_kernel_size * c * cfg.input_dim)?;
    check_tensor(c)?;
    check_tensor(c)?;
    check_tensor(c)?;
    for _ in 0..cfg.num_blocks {
        check_tensor(cfg.kernel_size * c)?;
        check_tensor(c)?;
        check_tensor(c)?;
        check_tensor(c)?;
        check_tensor(exp_c * c)?;
        check_tensor(exp_c)?;
        check_tensor(c * exp_c)?;
        check_tensor(c)?;
    }
    check_tensor(c)?;
    check_tensor(c)?;
    check_tensor(s * c)?;
    check_tensor(s)?;
    check_tensor(s)?;
    check_tensor(s)?;
    check_tensor(s * s)?;

    if cursor != member_bytes.len() {
        return Err(PvTopoError::InvalidDimensions("member cursor != stride"));
    }
    Ok(())
}

/// Performs one-time fail-closed validation of a 64-byte-aligned `PVTOPO01` byte slice and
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
    let (config, grammar) = validate_header_fields(hdr)?;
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
        temperatures_f32: hdr.temperatures_f32,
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

fn slice_member_view_o1<'a>(
    member_bytes: &'a [u8],
    cfg: PvTopoConfig,
) -> Result<PvTopoMemberView<'a>, PvTopoError> {
    let c = cfg.channels;
    let c_blocks = c / 16;
    let exp_c = c * cfg.expand_ratio;
    let exp_blocks = exp_c / 16;
    let s = PVTOPO_NUM_CRF_STATES;
    let mut cursor = 0usize;

    let stem_conv_panels = next_panel16_slice(
        member_bytes,
        &mut cursor,
        cfg.stem_kernel_size * c_blocks * cfg.input_dim,
    )?;
    let stem_conv_bias = next_f32_slice(member_bytes, &mut cursor, c)?;
    let stem_ln_weight = next_f32_slice(member_bytes, &mut cursor, c)?;
    let stem_ln_bias = next_f32_slice(member_bytes, &mut cursor, c)?;

    let mut blocks: [Option<PvTopoBlockView<'a>>; PVTOPO_MAX_BLOCKS] = [None; PVTOPO_MAX_BLOCKS];
    for slot in blocks.iter_mut().take(cfg.num_blocks) {
        let dwconv_weight = next_f32_slice(member_bytes, &mut cursor, cfg.kernel_size * c)?;
        let dwconv_bias = next_f32_slice(member_bytes, &mut cursor, c)?;
        let ln_weight = next_f32_slice(member_bytes, &mut cursor, c)?;
        let ln_bias = next_f32_slice(member_bytes, &mut cursor, c)?;
        let pw1_panels = next_panel16_slice(member_bytes, &mut cursor, exp_blocks * c)?;
        let pw1_bias = next_f32_slice(member_bytes, &mut cursor, exp_c)?;
        let pw2_panels = next_panel16_slice(member_bytes, &mut cursor, c_blocks * exp_c)?;
        let pw2_bias = next_f32_slice(member_bytes, &mut cursor, c)?;
        *slot = Some(PvTopoBlockView {
            dwconv_weight,
            dwconv_bias,
            ln_weight,
            ln_bias,
            pw1_panels,
            pw1_bias,
            pw2_panels,
            pw2_bias,
        });
    }

    let out_ln_weight = next_f32_slice(member_bytes, &mut cursor, c)?;
    let out_ln_bias = next_f32_slice(member_bytes, &mut cursor, c)?;
    let head_weight = next_f32_slice(member_bytes, &mut cursor, s * c)?;
    let head_bias = next_f32_slice(member_bytes, &mut cursor, s)?;
    let crf_start_scores = next_f32_slice(member_bytes, &mut cursor, s)?;
    let crf_end_scores = next_f32_slice(member_bytes, &mut cursor, s)?;
    let crf_transitions = next_f32_slice(member_bytes, &mut cursor, s * s)?;

    Ok(PvTopoMemberView {
        stem_conv_panels,
        stem_conv_bias,
        stem_ln_weight,
        stem_ln_bias,
        blocks,
        num_blocks: cfg.num_blocks,
        out_ln_weight,
        out_ln_bias,
        head_weight,
        head_bias,
        crf_start_scores,
        crf_end_scores,
        crf_transitions,
    })
}

struct SyntheticA1Spec<'a> {
    num_members: u8,
    channels: u16,
    num_blocks: u8,
    dilations: &'a [u16],
    temperatures_f32: [f32; 4],
    version: u32,
    min_tm_duration_aa: u8,
}

/// Deterministic synthetic `PVTOPO01` `A1` binary image builder (`version = 1`, `D = 1`) for unit
/// tests and Criterion microbenchmarks (`C = channels`, `num_blocks = 6`, `expand_ratio = 2`,
/// `num_members = 1..=5`).
pub fn build_synthetic_a1_pvtopo_buf(
    num_members: u8,
    channels: u16,
    num_blocks: u8,
    dilations: &[u16],
    temperatures_f32: [f32; 4],
) -> Result<AlignedPvTopoBuf, PvTopoError> {
    build_synthetic_a1_pvtopo_buf_inner(&SyntheticA1Spec {
        num_members,
        channels,
        num_blocks,
        dilations,
        temperatures_f32,
        version: PVTOPO_VERSION_V1,
        min_tm_duration_aa: 0,
    })
}

/// Deterministic synthetic `PVTOPO01` `A1` `version = 2` (semi-Markov duration-tied CRF) binary
/// image builder with explicit `min_tm_duration_aa` (`1..=32`, canonical v3 = `10`).
pub fn build_synthetic_a1_pvtopo_buf_v2(
    num_members: u8,
    channels: u16,
    num_blocks: u8,
    dilations: &[u16],
    temperatures_f32: [f32; 4],
    min_tm_duration_aa: u8,
) -> Result<AlignedPvTopoBuf, PvTopoError> {
    build_synthetic_a1_pvtopo_buf_inner(&SyntheticA1Spec {
        num_members,
        channels,
        num_blocks,
        dilations,
        temperatures_f32,
        version: PVTOPO_VERSION_V2,
        min_tm_duration_aa,
    })
}

fn build_synthetic_a1_pvtopo_buf_inner(
    spec: &SyntheticA1Spec<'_>,
) -> Result<AlignedPvTopoBuf, PvTopoError> {
    let SyntheticA1Spec {
        num_members,
        channels,
        num_blocks,
        dilations,
        temperatures_f32,
        version,
        min_tm_duration_aa,
    } = *spec;
    let input_dim = u16::try_from(PVTOPO_FEATURE_DIM)
        .map_err(|_| PvTopoError::InvalidDimensions("input_dim"))?;
    let stem_k = 5u8;
    let blk_k = 7u8;
    let expand_ratio = 2u8;
    let num_states = u8::try_from(PVTOPO_NUM_CRF_STATES)
        .map_err(|_| PvTopoError::InvalidDimensions("num_states"))?;
    let stride_u64 = compute_a1_member_stride_u64(
        input_dim,
        channels,
        stem_k,
        blk_k,
        num_blocks,
        expand_ratio,
        num_states,
    )?;
    let stride = usize::try_from(stride_u64)
        .map_err(|_| PvTopoError::InvalidDimensions("stride exceeds usize"))?;
    let payload_len = usize::from(num_members)
        .checked_mul(stride)
        .ok_or(PvTopoError::InvalidDimensions("payload overflow"))?;
    let total_len = PVTOPO_HEADER_BYTES
        .checked_add(payload_len)
        .ok_or(PvTopoError::InvalidDimensions("total len overflow"))?;

    let mut raw = vec![0u8; total_len];
    let grammar = PvTopoGrammar::CANONICAL;
    let dims = SynthDims {
        channels: usize::from(channels),
        expand_ratio: usize::from(expand_ratio),
        stem_k: usize::from(stem_k),
        blk_k: usize::from(blk_k),
        num_blocks: usize::from(num_blocks),
    };
    for m_idx in 0..usize::from(num_members) {
        let mut cursor = PVTOPO_HEADER_BYTES + m_idx * stride;
        fill_synthetic_member_payload(&mut raw, &mut cursor, m_idx, &dims, &grammar);
    }

    let payload = &raw[PVTOPO_HEADER_BYTES..];
    let payload_crc32c = crc32c::crc32c(payload);
    let mut sha = Sha256Hasher::new();
    sha.update(payload);
    let payload_sha256 = sha.finalize_raw();

    let mut dil_arr = [0u16; PVTOPO_MAX_BLOCKS];
    for (dst, &src) in dil_arr
        .iter_mut()
        .zip(dilations.iter().take(usize::from(num_blocks)))
    {
        *dst = src;
    }

    let mut hdr = RawPvTopoHeader {
        magic: PVTOPO_MAGIC,
        version,
        arch_id: u32::from(PvTopoArchId::A1 as u8),
        payload_offset: PVTOPO_HEADER_BYTES as u64,
        payload_bytes: payload_len as u64,
        member_stride_bytes: stride_u64,
        temperatures_f32,
        payload_crc32c,
        header_crc32c: 0,
        payload_sha256,
        dilations: dil_arr,
        input_dim,
        channels,
        legal_start_mask: grammar.legal_start_mask,
        legal_end_mask: grammar.legal_end_mask,
        next_state_masks: grammar.next_state_masks,
        num_members,
        num_states,
        stem_kernel_size: stem_k,
        kernel_size: blk_k,
        num_blocks,
        expand_ratio,
        layer_norm_eps: 1.0e-5,
        flags: 0,
        min_tm_duration_aa,
        reserved: [0u8; 95],
    };
    let hdr_bytes_zero = bytemuck::bytes_of(&hdr);
    hdr.header_crc32c = compute_header_crc32c(hdr_bytes_zero);
    raw[..PVTOPO_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));

    let buf = AlignedPvTopoBuf::from_slice(&raw);
    let _ = buf.validate()?;
    Ok(buf)
}

struct SynthDims {
    channels: usize,
    expand_ratio: usize,
    stem_k: usize,
    blk_k: usize,
    num_blocks: usize,
}

fn fill_synthetic_member_payload(
    raw: &mut [u8],
    cursor: &mut usize,
    m_idx: usize,
    dims: &SynthDims,
    grammar: &PvTopoGrammar,
) {
    let c = dims.channels;
    let exp_c = c * dims.expand_ratio;
    let s = PVTOPO_NUM_CRF_STATES;
    write_synth_tensor(
        raw,
        cursor,
        dims.stem_k * c * PVTOPO_FEATURE_DIM,
        1 + m_idx,
        0.01,
    );
    write_synth_const(raw, cursor, c, 0.0);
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
    }
    write_synth_const(raw, cursor, c, 1.0);
    write_synth_const(raw, cursor, c, 0.0);
    write_synth_tensor(raw, cursor, s * c, 400 + m_idx, 0.015);
    write_synth_tensor(raw, cursor, s, 500 + m_idx, 0.05);

    let mut start_s = [0.0_f32; PVTOPO_NUM_CRF_STATES];
    let mut end_s = [0.0_f32; PVTOPO_NUM_CRF_STATES];
    let mut trans_s = [0.0_f32; PVTOPO_NUM_CRF_STATES * PVTOPO_NUM_CRF_STATES];
    for i in 0..s {
        if grammar.start_allowed(i) {
            start_s[i] = ((i as f32) - 6.0) * 0.02 + (m_idx as f32) * 0.005;
        }
        if grammar.end_allowed(i) {
            end_s[i] = (6.0 - i as f32) * 0.02;
        }
        for j in 0..s {
            if grammar.trans_allowed(i, j) {
                trans_s[i * s + j] = if i == j { 0.4 } else { -0.1 };
            }
        }
    }
    for slice in [start_s.as_slice(), end_s.as_slice(), trans_s.as_slice()] {
        let b: &[u8] = bytemuck::cast_slice(slice);
        raw[*cursor..*cursor + b.len()].copy_from_slice(b);
        *cursor += align64_usize(b.len()).unwrap_or(b.len());
    }
}

fn write_synth_tensor(raw: &mut [u8], cursor: &mut usize, numel: usize, seed: usize, scale: f32) {
    let mut vals = Vec::with_capacity(numel);
    for i in 0..numel {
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
