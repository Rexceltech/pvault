//! Zero-Copy 64-Byte-Aligned `PVVEP01` Binary Format, Two-Stage Proof-Token Validator &
//! Safe `AlignedPvvepBuf` (`pvault_core::biophysics::pvvep::format`, `INV-VEP-RUST-WIRE-1`).

use super::types::{
    NUM_AA_CHANNELS, PVVEP_ALIGN, PVVEP_ENSEMBLE_MEAN_POTTS, PVVEP_HEADER_BYTES, PVVEP_MAGIC,
    PVVEP_MAX_DIM, PVVEP_MAX_K_NEIGHBORS, PVVEP_MAX_LAYERS, PVVEP_MAX_MAX_REL_POS,
    PVVEP_MAX_MEMBERS, PVVEP_MAX_NUM_RBF, PVVEP_VERSION, PvvepEnsembleMode, PvvepError,
    VEP_NODE_IN_DIM, VEP_NUM_INDEL_CHANNELS, compute_vep_edge_in_dim,
};
use crate::sha256::Sha256Hasher;
use crate::simd::blis_gemm::PackedWeights;

/// 256-byte naturally aligned `#[repr(C, align(64))]` wire header matching
/// `pvault/scripts/vep_train/export_pvvep.py` (`_PVVEP_HEADER_STRUCT`) byte-for-byte.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvvepHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub member_stride_bytes: u64,
    pub payload_crc32c: u32,
    pub header_crc32c: u32,
    pub payload_sha256: [u8; 32],
    pub num_members: u32,
    pub hidden_dim: u32,
    pub msg_dim: u32,
    pub ffn_dim: u32,
    pub j_head_hidden: u32,
    pub global_ctx_bottleneck: u32,
    pub num_layers: u32,
    pub k_neighbors: u32,
    pub node_in_dim: u32,
    pub edge_in_dim: u32,
    pub num_rbf: u32,
    pub max_rel_pos: u32,
    pub ln_eps: f32,
    pub rbf_d_min: f32,
    pub rbf_d_max: f32,
    pub aux_heads_exported: u32,
    pub ensemble_combine_mode: u32,
    pub reserved: [u8; 108],
}

const _: () = assert!(core::mem::size_of::<RawPvvepHeader>() == PVVEP_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawPvvepHeader>() == PVVEP_ALIGN);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, version) == 8);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, flags) == 12);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, payload_offset) == 16);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, payload_bytes) == 24);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, member_stride_bytes) == 32);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, payload_crc32c) == 40);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, header_crc32c) == 44);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, payload_sha256) == 48);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, num_members) == 80);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, ln_eps) == 128);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, aux_heads_exported) == 140);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, ensemble_combine_mode) == 144);
const _: () = assert!(core::mem::offset_of!(RawPvvepHeader, reserved) == 148);

/// Computes the exact 252-byte `header_crc32c` over `header[0..44] || header[48..256]` matching
/// `export_pvvep.py` (`crc32c(buf[48:256], init=crc32c(buf[0:44]))`).
#[inline]
#[must_use]
pub fn compute_header_crc32c(header_bytes: &[u8]) -> u32 {
    let prefix = crc32c::crc32c(&header_bytes[0..44]);
    crc32c::crc32c_append(prefix, &header_bytes[48..PVVEP_HEADER_BYTES])
}

/// Validated architectural hyperparameters extracted from [`RawPvvepHeader`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PvvepConfig {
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
    pub num_rbf: usize,
    pub max_rel_pos: usize,
    pub ln_eps: f32,
    pub rbf_d_min: f32,
    pub rbf_d_max: f32,
    pub ensemble_mode: PvvepEnsembleMode,
    pub member_stride_bytes: usize,
}

/// Unforgeable proof token certifying that a `PVVEP01` byte image passed full fail-closed
/// validation (header CRC-32C, payload CRC-32C, payload SHA-256, 64B tensor offsets, zero tail
/// padding, zero aux heads, and finite `f32` weights). Enables `< 1 µs` zero-copy
/// [`PvvepWeightsView::from_validated_bytes`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PvvepWeightsProof {
    config: PvvepConfig,
    expected_len: usize,
    header_crc32c: u32,
    payload_crc32c: u32,
    payload_sha256: [u8; 32],
}

impl PvvepWeightsProof {
    /// Validated architectural hyperparameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> PvvepConfig {
        self.config
    }

    /// Validated payload SHA-256 digest.
    #[inline]
    #[must_use]
    pub const fn payload_sha256(&self) -> [u8; 32] {
        self.payload_sha256
    }

    /// Expected total byte length of the `PVVEP01` file.
    #[inline]
    #[must_use]
    pub const fn expected_len(&self) -> usize {
        self.expected_len
    }
}

/// Single 64-byte cache-line-aligned block backing [`AlignedPvvepBuf`].
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedBlock64([u8; PVVEP_ALIGN]);

const _: () = assert!(core::mem::size_of::<AlignedBlock64>() == PVVEP_ALIGN);
const _: () = assert!(core::mem::align_of::<AlignedBlock64>() == PVVEP_ALIGN);

/// Safe 64-byte-aligned owned byte buffer for loading `PVVEP01` weights from arbitrary byte
/// streams or `wasm32` `Uint8Array`s without `unsafe`.
#[derive(Clone, Debug)]
pub struct AlignedPvvepBuf {
    blocks: Vec<AlignedBlock64>,
    len: usize,
}

impl AlignedPvvepBuf {
    /// Copies `bytes` into a guaranteed 64-byte-aligned allocation.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        let num_blocks = bytes.len().div_ceil(PVVEP_ALIGN);
        let mut blocks = vec![AlignedBlock64([0u8; PVVEP_ALIGN]); num_blocks];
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

    /// Runs full fail-closed validation and returns a reusable [`PvvepWeightsProof`].
    pub fn validate(&self) -> Result<PvvepWeightsProof, PvvepError> {
        validate_pvvep_bytes(self.as_bytes())
    }

    /// Validates and borrows a zero-copy [`PvvepWeightsView`] over this buffer.
    pub fn as_view(&self) -> Result<PvvepWeightsView<'_>, PvvepError> {
        PvvepWeightsView::from_bytes(self.as_bytes())
    }
}

/// Zero-copy pre-packed BLIS `[out_dim / 16][in_dim][16]` + trailing row-major
/// `[out_dim % 16][in_dim]` linear projection weights with optional bias.
#[derive(Copy, Clone, Debug)]
pub struct PvvepLinearView<'a> {
    pub panels: &'a [[f32; 16]],
    pub tail: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl<'a> PvvepLinearView<'a> {
    /// Zero-copy full-matrix [`PackedWeights`] view.
    #[inline]
    #[must_use]
    pub const fn as_packed(&self) -> PackedWeights<'a> {
        PackedWeights {
            panels: self.panels,
            tail: self.tail,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            full_in_dim: self.in_dim,
            col_offset: 0,
        }
    }

    /// Zero-copy column-slice [`PackedWeights`] view over `[col_offset..col_offset + in_dim)`.
    #[inline]
    #[must_use]
    pub const fn as_packed_col_block(&self, col_offset: usize, in_dim: usize) -> PackedWeights<'a> {
        PackedWeights {
            panels: self.panels,
            tail: self.tail,
            out_dim: self.out_dim,
            in_dim,
            full_in_dim: self.in_dim,
            col_offset,
        }
    }
}

/// Zero-copy `LayerNorm` affine scale and shift parameters.
#[derive(Copy, Clone, Debug)]
pub struct PvvepLayerNormView<'a> {
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}

/// Zero-copy weights for one `EdgeGatedMpnnLayer` + `MaskedGlobalContextGate` + FFN + edge update.
#[derive(Copy, Clone, Debug)]
pub struct PvvepLayerView<'a> {
    pub norm_node: PvvepLayerNormView<'a>,
    pub norm_edge: PvvepLayerNormView<'a>,
    pub w1_self: PvvepLinearView<'a>,
    pub w1_nbr: PvvepLinearView<'a>,
    pub w1_edge: PvvepLinearView<'a>,
    pub w2: PvvepLinearView<'a>,
    pub w3: PvvepLinearView<'a>,
    pub w_gate: PvvepLinearView<'a>,
    pub global_ctx_fc1: PvvepLinearView<'a>,
    pub global_ctx_ln: PvvepLayerNormView<'a>,
    pub global_ctx_fc2: PvvepLinearView<'a>,
    pub norm_ffn: PvvepLayerNormView<'a>,
    pub ffn1: PvvepLinearView<'a>,
    pub ffn2: PvvepLinearView<'a>,
    pub norm_edge_node: PvvepLayerNormView<'a>,
    pub e1_self: PvvepLinearView<'a>,
    pub e1_nbr: PvvepLinearView<'a>,
    pub e1_edge: PvvepLinearView<'a>,
    pub e2: PvvepLinearView<'a>,
}

/// Zero-copy read-only view of one complete inference-only `PVVEP01` ensemble member.
#[derive(Clone, Debug)]
pub struct PvvepMemberView<'a> {
    pub node_proj: PvvepLinearView<'a>,
    /// Row-major `[3, hidden_dim]` modality regime embedding table.
    pub modality_emb: &'a [f32],
    pub node_ln: PvvepLayerNormView<'a>,
    pub edge_proj: PvvepLinearView<'a>,
    pub edge_ln: PvvepLayerNormView<'a>,
    pub layers: Vec<PvvepLayerView<'a>>,
    pub out_node_ln: PvvepLayerNormView<'a>,
    pub out_edge_ln: PvvepLayerNormView<'a>,
    pub head_h: PvvepLinearView<'a>,
    pub head_j1: PvvepLinearView<'a>,
    pub head_j2: PvvepLinearView<'a>,
    pub head_indel: PvvepLinearView<'a>,
}

/// Zero-copy view over a validated 64-byte-aligned `PVVEP01` multi-member weight image.
#[derive(Clone, Debug)]
pub struct PvvepWeightsView<'a> {
    config: PvvepConfig,
    members: [Option<PvvepMemberView<'a>>; PVVEP_MAX_MEMBERS],
}

impl<'a> PvvepWeightsView<'a> {
    /// Runs full fail-closed validation and borrows a zero-copy view.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, PvvepError> {
        let proof = validate_pvvep_bytes(bytes)?;
        Self::from_validated_bytes(bytes, proof)
    }

    /// Strict `< 1 µs` zero-copy view constructor using a previously validated
    /// [`PvvepWeightsProof`] without re-hashing the multi-megabyte payload.
    pub fn from_validated_bytes(
        bytes: &'a [u8],
        proof: PvvepWeightsProof,
    ) -> Result<Self, PvvepError> {
        check_64b_ptr_alignment(bytes)?;
        if bytes.len() != proof.expected_len || bytes.len() < PVVEP_HEADER_BYTES {
            return Err(PvvepError::ProofMismatch(
                "buffer length differs from proof",
            ));
        }
        let raw_hdr = cast_header_ref(bytes)?;
        if raw_hdr.magic != PVVEP_MAGIC
            || raw_hdr.header_crc32c != proof.header_crc32c
            || raw_hdr.payload_crc32c != proof.payload_crc32c
            || raw_hdr.payload_sha256 != proof.payload_sha256
        {
            return Err(PvvepError::ProofMismatch(
                "header magic/checksums differ from validated proof",
            ));
        }

        let cfg = proof.config;
        let mut members: [Option<PvvepMemberView<'a>>; PVVEP_MAX_MEMBERS] =
            core::array::from_fn(|_| None);
        for (m_idx, slot) in members.iter_mut().enumerate().take(cfg.num_members) {
            let member_base = PVVEP_HEADER_BYTES
                .checked_add(
                    m_idx
                        .checked_mul(cfg.member_stride_bytes)
                        .ok_or(PvvepError::InvalidDimensions("member offset overflow"))?,
                )
                .ok_or(PvvepError::InvalidDimensions("member offset overflow"))?;
            let member_bytes = &bytes[member_base..member_base + cfg.member_stride_bytes];
            *slot = Some(slice_member_view_o1(member_bytes, cfg)?);
        }

        Ok(Self {
            config: cfg,
            members,
        })
    }

    /// Validated model hyperparameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> PvvepConfig {
        self.config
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
    pub fn member(&self, idx: usize) -> Option<&PvvepMemberView<'a>> {
        if idx < self.config.num_members {
            self.members[idx].as_ref()
        } else {
            None
        }
    }
}

#[inline]
pub(super) const fn align64_u64(n: u64) -> Option<u64> {
    let rem = n % (PVVEP_ALIGN as u64);
    if rem == 0 {
        Some(n)
    } else {
        n.checked_add((PVVEP_ALIGN as u64) - rem)
    }
}

#[inline]
pub(super) const fn align64_usize(n: usize) -> Option<usize> {
    let rem = n % PVVEP_ALIGN;
    if rem == 0 {
        Some(n)
    } else {
        n.checked_add(PVVEP_ALIGN - rem)
    }
}

#[inline]
pub(super) fn check_64b_ptr_alignment(bytes: &[u8]) -> Result<(), PvvepError> {
    let addr = bytes.as_ptr() as usize;
    if !addr.is_multiple_of(PVVEP_ALIGN) {
        return Err(PvvepError::UnalignedBuffer {
            addr,
            required_align: PVVEP_ALIGN,
        });
    }
    Ok(())
}

#[inline]
fn cast_header_ref(bytes: &[u8]) -> Result<&RawPvvepHeader, PvvepError> {
    bytemuck::try_from_bytes::<RawPvvepHeader>(&bytes[..PVVEP_HEADER_BYTES]).map_err(|_| {
        PvvepError::UnalignedBuffer {
            addr: bytes.as_ptr() as usize,
            required_align: PVVEP_ALIGN,
        }
    })
}

/// Computes exact 64B-aligned byte stride for one inference-only `PVVEP01` member using checked
/// `u64` arithmetic (matches `export_pvvep.py::compute_member_stride_bytes` byte-for-byte).
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit raw u32 wire hyperparameters before PvvepConfig construction"
)]
pub fn compute_member_stride_u64(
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
    let ind = VEP_NUM_INDEL_CHANNELS as u64;

    let add_t = |acc: u64, numel: u64| -> Result<u64, PvvepError> {
        let raw = numel
            .checked_mul(4)
            .ok_or(PvvepError::InvalidDimensions("tensor bytes overflow"))?;
        let aligned = align64_u64(raw).ok_or(PvvepError::InvalidDimensions("align64 overflow"))?;
        acc.checked_add(aligned)
            .ok_or(PvvepError::InvalidDimensions("member stride overflow"))
    };
    let add_lin = |acc: u64, out_d: u64, in_d: u64, has_bias: bool| -> Result<u64, PvvepError> {
        let w = out_d
            .checked_mul(in_d)
            .ok_or(PvvepError::InvalidDimensions("linear weight overflow"))?;
        let acc = add_t(acc, w)?;
        if has_bias { add_t(acc, out_d) } else { Ok(acc) }
    };
    let add_ln = |acc: u64, width: u64| -> Result<u64, PvvepError> {
        let acc = add_t(acc, width)?;
        add_t(acc, width)
    };

    let mut total = 0u64;
    total = add_lin(total, d, n_in, true)?;
    total = add_t(
        total,
        3u64.checked_mul(d)
            .ok_or(PvvepError::InvalidDimensions("modality_emb overflow"))?,
    )?;
    total = add_ln(total, d)?;
    total = add_lin(total, d, e_in, true)?;
    total = add_ln(total, d)?;

    let two_d = d
        .checked_mul(2)
        .ok_or(PvvepError::InvalidDimensions("2*d overflow"))?;
    for _ in 0..num_layers {
        total = add_ln(total, d)?;
        total = add_ln(total, d)?;
        total = add_lin(total, m, d, true)?;
        total = add_lin(total, m, d, false)?;
        total = add_lin(total, m, d, false)?;
        total = add_lin(total, m, m, true)?;
        total = add_lin(total, d, m, true)?;
        total = add_lin(total, d, m, true)?;
        total = add_lin(total, gb, two_d, true)?;
        total = add_ln(total, gb)?;
        total = add_lin(total, two_d, gb, true)?;
        total = add_ln(total, d)?;
        total = add_lin(total, ffn, d, true)?;
        total = add_lin(total, d, ffn, true)?;
        total = add_ln(total, d)?;
        total = add_lin(total, m, d, true)?;
        total = add_lin(total, m, d, false)?;
        total = add_lin(total, m, d, false)?;
        total = add_lin(total, d, m, true)?;
    }

    total = add_ln(total, d)?;
    total = add_ln(total, d)?;
    total = add_lin(total, aa, d, true)?;
    total = add_lin(total, jh, d, true)?;
    total = add_lin(total, aa * aa, jh, true)?;
    total = add_lin(total, ind, d, true)?;
    Ok(total)
}

pub(super) fn check_blis_dim(val: u32, label: &'static str) -> Result<usize, PvvepError> {
    let v = usize::try_from(val).map_err(|_| PvvepError::InvalidDimensions(label))?;
    if !(16..=PVVEP_MAX_DIM).contains(&v) || !v.is_multiple_of(16) {
        return Err(PvvepError::InvalidDimensions(label));
    }
    Ok(v)
}

fn validate_header_arch(hdr: &RawPvvepHeader) -> Result<PvvepConfig, PvvepError> {
    if hdr.magic != PVVEP_MAGIC {
        return Err(PvvepError::InvalidMagic(hdr.magic));
    }
    if hdr.version != PVVEP_VERSION {
        return Err(PvvepError::UnsupportedVersion {
            found: hdr.version,
            expected: PVVEP_VERSION,
        });
    }
    if hdr.flags != 0 {
        return Err(PvvepError::UnsupportedFlags(hdr.flags));
    }
    if hdr.reserved.iter().any(|&b| b != 0) {
        return Err(PvvepError::NonZeroReservedBytes);
    }
    if hdr.aux_heads_exported != 0 {
        return Err(PvvepError::AuxHeadsExportedNotZero(hdr.aux_heads_exported));
    }
    let ensemble_mode = PvvepEnsembleMode::from_u32(hdr.ensemble_combine_mode).ok_or(
        PvvepError::UnsupportedEnsembleMode(hdr.ensemble_combine_mode),
    )?;

    let num_members = usize::try_from(hdr.num_members)
        .map_err(|_| PvvepError::InvalidDimensions("num_members overflow"))?;
    if !(1..=PVVEP_MAX_MEMBERS).contains(&num_members) {
        return Err(PvvepError::InvalidDimensions("num_members out of 1..=5"));
    }

    let hidden_dim = check_blis_dim(hdr.hidden_dim, "hidden_dim must be % 16 in 16..=4096")?;
    let msg_dim = check_blis_dim(hdr.msg_dim, "msg_dim must be % 16 in 16..=4096")?;
    let ffn_dim = check_blis_dim(hdr.ffn_dim, "ffn_dim must be % 16 in 16..=4096")?;
    let j_head_hidden =
        check_blis_dim(hdr.j_head_hidden, "j_head_hidden must be % 16 in 16..=4096")?;
    let global_ctx_bottleneck = check_blis_dim(
        hdr.global_ctx_bottleneck,
        "global_ctx_bottleneck must be % 16 in 16..=4096",
    )?;

    let num_layers = usize::try_from(hdr.num_layers)
        .map_err(|_| PvvepError::InvalidDimensions("num_layers overflow"))?;
    if !(1..=PVVEP_MAX_LAYERS).contains(&num_layers) {
        return Err(PvvepError::InvalidDimensions("num_layers out of 1..=64"));
    }

    let k_neighbors = usize::try_from(hdr.k_neighbors)
        .map_err(|_| PvvepError::InvalidDimensions("k_neighbors overflow"))?;
    if !(4..=PVVEP_MAX_K_NEIGHBORS).contains(&k_neighbors) {
        return Err(PvvepError::InvalidDimensions("k_neighbors out of 4..=128"));
    }

    let node_in_dim = usize::try_from(hdr.node_in_dim)
        .map_err(|_| PvvepError::InvalidDimensions("node_in_dim overflow"))?;
    if node_in_dim != VEP_NODE_IN_DIM {
        return Err(PvvepError::InvalidDimensions("node_in_dim != 126"));
    }

    let num_rbf = usize::try_from(hdr.num_rbf)
        .map_err(|_| PvvepError::InvalidDimensions("num_rbf overflow"))?;
    if !(4..=PVVEP_MAX_NUM_RBF).contains(&num_rbf) {
        return Err(PvvepError::InvalidDimensions("num_rbf out of 4..=128"));
    }

    let max_rel_pos = usize::try_from(hdr.max_rel_pos)
        .map_err(|_| PvvepError::InvalidDimensions("max_rel_pos overflow"))?;
    if !(4..=PVVEP_MAX_MAX_REL_POS).contains(&max_rel_pos) {
        return Err(PvvepError::InvalidDimensions("max_rel_pos out of 4..=256"));
    }

    let edge_in_dim = usize::try_from(hdr.edge_in_dim)
        .map_err(|_| PvvepError::InvalidDimensions("edge_in_dim overflow"))?;
    if edge_in_dim != compute_vep_edge_in_dim(num_rbf, max_rel_pos) {
        return Err(PvvepError::InvalidDimensions("edge_in_dim mismatch"));
    }

    Ok(PvvepConfig {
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
        num_rbf,
        max_rel_pos,
        ln_eps: hdr.ln_eps,
        rbf_d_min: hdr.rbf_d_min,
        rbf_d_max: hdr.rbf_d_max,
        ensemble_mode,
        member_stride_bytes: 0,
    })
}

fn validate_header_fields(hdr: &RawPvvepHeader) -> Result<PvvepConfig, PvvepError> {
    let mut cfg = validate_header_arch(hdr)?;
    if !hdr.ln_eps.is_finite() || hdr.ln_eps <= 0.0 {
        return Err(PvvepError::InvalidDimensions("ln_eps must be finite > 0"));
    }
    if !(hdr.rbf_d_min.is_finite() && hdr.rbf_d_max.is_finite() && hdr.rbf_d_max > hdr.rbf_d_min) {
        return Err(PvvepError::InvalidDimensions("invalid RBF bounds"));
    }
    if hdr.payload_offset != PVVEP_HEADER_BYTES as u64 {
        return Err(PvvepError::InvalidDimensions("payload_offset != 256"));
    }

    let expected_stride_u64 = compute_member_stride_u64(
        hdr.hidden_dim,
        hdr.msg_dim,
        hdr.ffn_dim,
        hdr.j_head_hidden,
        hdr.global_ctx_bottleneck,
        hdr.num_layers,
        hdr.node_in_dim,
        hdr.edge_in_dim,
    )?;
    if hdr.member_stride_bytes != expected_stride_u64
        || !hdr.member_stride_bytes.is_multiple_of(PVVEP_ALIGN as u64)
    {
        return Err(PvvepError::InvalidDimensions(
            "member_stride_bytes mismatch",
        ));
    }
    let expected_payload_u64 = u64::from(hdr.num_members)
        .checked_mul(expected_stride_u64)
        .ok_or(PvvepError::InvalidDimensions("payload_bytes overflow"))?;
    if hdr.payload_bytes != expected_payload_u64
        || !hdr.payload_bytes.is_multiple_of(PVVEP_ALIGN as u64)
    {
        return Err(PvvepError::InvalidDimensions("payload_bytes mismatch"));
    }
    cfg.member_stride_bytes = usize::try_from(expected_stride_u64)
        .map_err(|_| PvvepError::InvalidDimensions("member_stride_bytes exceeds platform usize"))?;
    Ok(cfg)
}

/// Cursor walking 64-byte-aligned `f32` tensor slabs inside one `PVVEP01`/`PVVEP02` member.
pub(super) struct MemberTensorCursor<'a> {
    bytes: &'a [u8],
    cursor: usize,
    member_idx: usize,
    tensor_idx: usize,
    verify: bool,
}

impl<'a> MemberTensorCursor<'a> {
    pub(super) const fn new(bytes: &'a [u8], member_idx: usize, verify: bool) -> Self {
        Self {
            bytes,
            cursor: 0,
            member_idx,
            tensor_idx: 0,
            verify,
        }
    }

    pub(super) const fn cursor(&self) -> usize {
        self.cursor
    }

    pub(super) const fn bytes_len(&self) -> usize {
        self.bytes.len()
    }

    pub(super) fn next_f32(&mut self, numel: usize) -> Result<&'a [f32], PvvepError> {
        let raw_bytes = numel
            .checked_mul(4)
            .ok_or(PvvepError::InvalidDimensions("tensor bytes overflow"))?;
        let padded = align64_usize(raw_bytes)
            .ok_or(PvvepError::InvalidDimensions("tensor align64 overflow"))?;
        let end_raw = self
            .cursor
            .checked_add(raw_bytes)
            .ok_or(PvvepError::InvalidDimensions("tensor end overflow"))?;
        let end_pad = self
            .cursor
            .checked_add(padded)
            .ok_or(PvvepError::InvalidDimensions("tensor pad end overflow"))?;
        let raw_slice = self
            .bytes
            .get(self.cursor..end_raw)
            .ok_or(PvvepError::InvalidDimensions("tensor truncated"))?;
        let floats: &'a [f32] =
            bytemuck::try_cast_slice(raw_slice).map_err(|_| PvvepError::UnalignedBuffer {
                addr: raw_slice.as_ptr() as usize,
                required_align: 4,
            })?;
        if self.verify {
            for (elem_idx, &v) in floats.iter().enumerate() {
                if !v.is_finite() {
                    return Err(PvvepError::NonFiniteWeight {
                        member_idx: self.member_idx,
                        tensor_idx: self.tensor_idx,
                        elem_idx,
                    });
                }
            }
            let pad_slice = self
                .bytes
                .get(end_raw..end_pad)
                .ok_or(PvvepError::InvalidDimensions("tensor pad truncated"))?;
            if pad_slice.iter().any(|&b| b != 0) {
                return Err(PvvepError::NonZeroTailPadding {
                    member_idx: self.member_idx,
                    tensor_idx: self.tensor_idx,
                });
            }
        }
        self.cursor = end_pad;
        self.tensor_idx += 1;
        Ok(floats)
    }

    pub(super) fn next_linear(
        &mut self,
        out_dim: usize,
        in_dim: usize,
        has_bias: bool,
    ) -> Result<PvvepLinearView<'a>, PvvepError> {
        let count = out_dim
            .checked_mul(in_dim)
            .ok_or(PvvepError::InvalidDimensions("linear numel overflow"))?;
        let raw_w = self.next_f32(count)?;
        let n_full = (out_dim / 16) * 16;
        let panel_floats = n_full * in_dim;
        let (panel_raw, tail) = raw_w.split_at(panel_floats);
        let panels: &'a [[f32; 16]] = bytemuck::cast_slice(panel_raw);
        let bias = if has_bias {
            Some(self.next_f32(out_dim)?)
        } else {
            None
        };
        Ok(PvvepLinearView {
            panels,
            tail,
            bias,
            out_dim,
            in_dim,
        })
    }

    pub(super) fn next_ln(&mut self, width: usize) -> Result<PvvepLayerNormView<'a>, PvvepError> {
        let weight = self.next_f32(width)?;
        let bias = self.next_f32(width)?;
        Ok(PvvepLayerNormView { weight, bias })
    }

    pub(super) fn next_mpnn_layer(
        &mut self,
        d: usize,
        m: usize,
        ffn: usize,
        gb: usize,
    ) -> Result<PvvepLayerView<'a>, PvvepError> {
        Ok(PvvepLayerView {
            norm_node: self.next_ln(d)?,
            norm_edge: self.next_ln(d)?,
            w1_self: self.next_linear(m, d, true)?,
            w1_nbr: self.next_linear(m, d, false)?,
            w1_edge: self.next_linear(m, d, false)?,
            w2: self.next_linear(m, m, true)?,
            w3: self.next_linear(d, m, true)?,
            w_gate: self.next_linear(d, m, true)?,
            global_ctx_fc1: self.next_linear(gb, d * 2, true)?,
            global_ctx_ln: self.next_ln(gb)?,
            global_ctx_fc2: self.next_linear(d * 2, gb, true)?,
            norm_ffn: self.next_ln(d)?,
            ffn1: self.next_linear(ffn, d, true)?,
            ffn2: self.next_linear(d, ffn, true)?,
            norm_edge_node: self.next_ln(d)?,
            e1_self: self.next_linear(m, d, true)?,
            e1_nbr: self.next_linear(m, d, false)?,
            e1_edge: self.next_linear(m, d, false)?,
            e2: self.next_linear(d, m, true)?,
        })
    }

    fn parse_member(mut self, cfg: PvvepConfig) -> Result<PvvepMemberView<'a>, PvvepError> {
        let d = cfg.hidden_dim;
        let m = cfg.msg_dim;
        let ffn = cfg.ffn_dim;
        let jh = cfg.j_head_hidden;
        let gb = cfg.global_ctx_bottleneck;

        let node_proj = self.next_linear(d, cfg.node_in_dim, true)?;
        let modality_emb = self.next_f32(3 * d)?;
        let node_ln = self.next_ln(d)?;
        let edge_proj = self.next_linear(d, cfg.edge_in_dim, true)?;
        let edge_ln = self.next_ln(d)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            layers.push(self.next_mpnn_layer(d, m, ffn, gb)?);
        }

        let out_node_ln = self.next_ln(d)?;
        let out_edge_ln = self.next_ln(d)?;
        let head_h = self.next_linear(NUM_AA_CHANNELS, d, true)?;
        let head_j1 = self.next_linear(jh, d, true)?;
        let head_j2 = self.next_linear(NUM_AA_CHANNELS * NUM_AA_CHANNELS, jh, true)?;
        let head_indel = self.next_linear(VEP_NUM_INDEL_CHANNELS, d, true)?;

        if self.cursor != self.bytes.len() {
            return Err(PvvepError::InvalidDimensions("member cursor != stride"));
        }

        Ok(PvvepMemberView {
            node_proj,
            modality_emb,
            node_ln,
            edge_proj,
            edge_ln,
            layers,
            out_node_ln,
            out_edge_ln,
            head_h,
            head_j1,
            head_j2,
            head_indel,
        })
    }
}

fn slice_member_view_o1(
    member_bytes: &[u8],
    cfg: PvvepConfig,
) -> Result<PvvepMemberView<'_>, PvvepError> {
    MemberTensorCursor::new(member_bytes, 0, false).parse_member(cfg)
}

/// Performs one-time fail-closed validation of a 64-byte-aligned `PVVEP01` byte slice and
/// returns a reusable [`PvvepWeightsProof`] for `< 1 µs` [`PvvepWeightsView::from_validated_bytes`].
pub fn validate_pvvep_bytes(bytes: &[u8]) -> Result<PvvepWeightsProof, PvvepError> {
    if bytes.len() < PVVEP_HEADER_BYTES {
        return Err(PvvepError::BufferTooShort {
            actual: bytes.len(),
            min_required: PVVEP_HEADER_BYTES,
        });
    }
    check_64b_ptr_alignment(bytes)?;
    let hdr = cast_header_ref(bytes)?;
    if hdr.magic != PVVEP_MAGIC {
        return Err(PvvepError::InvalidMagic(hdr.magic));
    }
    let actual_hdr_crc = compute_header_crc32c(&bytes[..PVVEP_HEADER_BYTES]);
    if actual_hdr_crc != hdr.header_crc32c {
        return Err(PvvepError::HeaderCrcMismatch {
            stored: hdr.header_crc32c,
            actual: actual_hdr_crc,
        });
    }
    let config = validate_header_fields(hdr)?;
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

    let payload = &bytes[PVVEP_HEADER_BYTES..expected_len];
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

    for m_idx in 0..config.num_members {
        let base = m_idx * config.member_stride_bytes;
        let member_slice = &payload[base..base + config.member_stride_bytes];
        let _ = MemberTensorCursor::new(member_slice, m_idx, true).parse_member(config)?;
    }

    Ok(PvvepWeightsProof {
        config,
        expected_len,
        header_crc32c: hdr.header_crc32c,
        payload_crc32c: hdr.payload_crc32c,
        payload_sha256: hdr.payload_sha256,
    })
}

pub(super) struct SyntheticRng(pub(super) u64);

impl SyntheticRng {
    pub(super) fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = ((z >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    pub(super) fn push_f32_slab(buf: &mut Vec<u8>, vals: &[f32]) {
        buf.extend_from_slice(bytemuck::cast_slice(vals));
        let rem = buf.len() % PVVEP_ALIGN;
        if rem != 0 {
            buf.resize(buf.len() + (PVVEP_ALIGN - rem), 0u8);
        }
    }

    pub(super) fn push_lin(
        &mut self,
        buf: &mut Vec<u8>,
        out_d: usize,
        in_d: usize,
        has_bias: bool,
    ) {
        let scale = 0.05 / (in_d as f32).sqrt();
        let w: Vec<f32> = (0..out_d * in_d).map(|_| self.next_f32(scale)).collect();
        Self::push_f32_slab(buf, &w);
        if has_bias {
            let b: Vec<f32> = (0..out_d).map(|_| self.next_f32(0.02)).collect();
            Self::push_f32_slab(buf, &b);
        }
    }

    pub(super) fn push_ln(&mut self, buf: &mut Vec<u8>, width: usize) {
        let w = vec![1.0_f32; width];
        let b: Vec<f32> = (0..width).map(|_| self.next_f32(0.01)).collect();
        Self::push_f32_slab(buf, &w);
        Self::push_f32_slab(buf, &b);
    }

    pub(super) fn push_mpnn_layer(
        &mut self,
        payload: &mut Vec<u8>,
        hidden_dim: usize,
        msg_dim: usize,
        ffn_dim: usize,
        gb: usize,
    ) {
        self.push_ln(payload, hidden_dim);
        self.push_ln(payload, hidden_dim);
        self.push_lin(payload, msg_dim, hidden_dim, true);
        self.push_lin(payload, msg_dim, hidden_dim, false);
        self.push_lin(payload, msg_dim, hidden_dim, false);
        self.push_lin(payload, msg_dim, msg_dim, true);
        self.push_lin(payload, hidden_dim, msg_dim, true);
        self.push_lin(payload, hidden_dim, msg_dim, true);
        self.push_lin(payload, gb, hidden_dim * 2, true);
        self.push_ln(payload, gb);
        self.push_lin(payload, hidden_dim * 2, gb, true);
        self.push_ln(payload, hidden_dim);
        self.push_lin(payload, ffn_dim, hidden_dim, true);
        self.push_lin(payload, hidden_dim, ffn_dim, true);
        self.push_ln(payload, hidden_dim);
        self.push_lin(payload, msg_dim, hidden_dim, true);
        self.push_lin(payload, msg_dim, hidden_dim, false);
        self.push_lin(payload, msg_dim, hidden_dim, false);
        self.push_lin(payload, hidden_dim, msg_dim, true);
    }

    fn push_member(
        &mut self,
        payload: &mut Vec<u8>,
        hidden_dim: usize,
        num_layers: usize,
        edge_in_dim: usize,
    ) {
        let msg_dim = hidden_dim * 2;
        let ffn_dim = hidden_dim * 4;
        let j_head_hidden = hidden_dim * 2;
        let gb = 16usize;

        self.push_lin(payload, hidden_dim, VEP_NODE_IN_DIM, true);
        let mod_emb: Vec<f32> = (0..3 * hidden_dim).map(|_| self.next_f32(0.05)).collect();
        Self::push_f32_slab(payload, &mod_emb);
        self.push_ln(payload, hidden_dim);
        self.push_lin(payload, hidden_dim, edge_in_dim, true);
        self.push_ln(payload, hidden_dim);

        for _ in 0..num_layers {
            self.push_mpnn_layer(payload, hidden_dim, msg_dim, ffn_dim, gb);
        }

        self.push_ln(payload, hidden_dim);
        self.push_ln(payload, hidden_dim);
        self.push_lin(payload, NUM_AA_CHANNELS, hidden_dim, true);
        self.push_lin(payload, j_head_hidden, hidden_dim, true);
        self.push_lin(
            payload,
            NUM_AA_CHANNELS * NUM_AA_CHANNELS,
            j_head_hidden,
            true,
        );
        self.push_lin(payload, VEP_NUM_INDEL_CHANNELS, hidden_dim, true);
    }
}

/// Builds a deterministic, valid 64B-aligned `PVVEP01` synthetic buffer for arbitrary valid
/// `(num_members, hidden_dim, num_layers, k_neighbors, seed)` — used by unit tests covering
/// `d = 128`, `d = 160`, `K = 1..=5`, and fail-closed corruption checks.
#[must_use]
pub fn build_synthetic_pvvep_buf(
    num_members: usize,
    hidden_dim: usize,
    num_layers: usize,
    k_neighbors: usize,
    seed: u64,
) -> AlignedPvvepBuf {
    let msg_dim = hidden_dim * 2;
    let ffn_dim = hidden_dim * 4;
    let j_head_hidden = hidden_dim * 2;
    let gb = 16usize;
    let num_rbf = super::types::VEP_DEFAULT_NUM_RBF;
    let max_rel_pos = super::types::VEP_DEFAULT_MAX_REL_POS;
    let edge_in_dim = compute_vep_edge_in_dim(num_rbf, max_rel_pos);

    let mut rng = SyntheticRng(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut payload: Vec<u8> = Vec::new();
    let mut member_stride = 0usize;
    for m_idx in 0..num_members {
        let m_start = payload.len();
        rng.push_member(&mut payload, hidden_dim, num_layers, edge_in_dim);
        if m_idx == 0 {
            member_stride = payload.len() - m_start;
        }
    }

    let payload_crc = crc32c::crc32c(&payload);
    let mut sha = Sha256Hasher::new();
    sha.update(&payload);
    let payload_sha256 = sha.finalize_raw();

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Synthetic test builder dimensions are small (< 4096)"
    )]
    let mut hdr = RawPvvepHeader {
        magic: PVVEP_MAGIC,
        version: PVVEP_VERSION,
        flags: 0,
        payload_offset: PVVEP_HEADER_BYTES as u64,
        payload_bytes: payload.len() as u64,
        member_stride_bytes: member_stride as u64,
        payload_crc32c: payload_crc,
        header_crc32c: 0,
        payload_sha256,
        num_members: num_members as u32,
        hidden_dim: hidden_dim as u32,
        msg_dim: msg_dim as u32,
        ffn_dim: ffn_dim as u32,
        j_head_hidden: j_head_hidden as u32,
        global_ctx_bottleneck: gb as u32,
        num_layers: num_layers as u32,
        k_neighbors: k_neighbors as u32,
        node_in_dim: VEP_NODE_IN_DIM as u32,
        edge_in_dim: edge_in_dim as u32,
        num_rbf: num_rbf as u32,
        max_rel_pos: max_rel_pos as u32,
        ln_eps: super::types::PVVEP_DEFAULT_LN_EPS,
        rbf_d_min: super::types::VEP_RBF_D_MIN,
        rbf_d_max: super::types::VEP_RBF_D_MAX,
        aux_heads_exported: 0,
        ensemble_combine_mode: PVVEP_ENSEMBLE_MEAN_POTTS,
        reserved: [0u8; 108],
    };
    hdr.header_crc32c = compute_header_crc32c(bytemuck::bytes_of(&hdr));

    let mut full = Vec::with_capacity(PVVEP_HEADER_BYTES + payload.len());
    full.extend_from_slice(bytemuck::bytes_of(&hdr));
    full.extend_from_slice(&payload);
    AlignedPvvepBuf::from_slice(&full)
}
