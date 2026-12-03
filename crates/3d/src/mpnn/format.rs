//! `PVMPNN01` 64-Byte-Aligned Zero-Copy `F32` Weight Sidecar Format (`pvault_3d::mpnn::format`).
//!
//! Zero `std::fs` or `memmap2` coupling: [`MpnnWeightsView`] borrows any 64-byte-aligned `&[u8]`
//! slice (such as an `Arc<Mmap>` view on native hosts or an [`AlignedWeightsBuf`] populated from
//! a `Uint8Array` on `wasm32`), validates magic, version, dimensions, slab contiguity, dual
//! Castagnoli CRC-32C checksums (`header_crc32c` + payload `crc32c`), UTF-8 MIT attribution, and
//! weight finiteness in a single fail-closed pass.

use crate::mpnn::{MEMBRANE_NUM_CLASSES, MPNN_VOCAB_SIZE, MpnnInputError};
use core::fmt;

/// 8-byte `PVMPNN01` sidecar magic.
pub const PVMPNN_MAGIC: [u8; 8] = *b"PVMPNN01";
/// Current `PVMPNN01` wire format version (`2` = pre-packed `[N/16][K][16]` + `[N%16][K]` BLIS panels).
pub const PVMPNN_VERSION: u32 = 2;
/// Exact `RawMpnnHeader` byte length (`64 B`).
pub const PVMPNN_HEADER_BYTES: usize = 64;
/// Required cache-line alignment for the header, every tensor slab, attribution slab, and EOF (`64 B`).
pub const PVMPNN_ALIGN: usize = 64;

/// Strict upper bounds preventing malformed headers from triggering memory-amplification bombs.
pub const MAX_MPNN_HIDDEN_DIM: u16 = 2048;
pub const MAX_MPNN_POS_EMB_DIM: u16 = 2048;
pub const MAX_MPNN_K_NEIGHBORS: u16 = 1024;
pub const MAX_MPNN_NUM_RBF: u16 = 256;
pub const MAX_MPNN_MAX_REL_POS: u16 = 1024;
pub const MAX_MPNN_LAYERS: u8 = 64;

/// Pure safe Rust Castagnoli CRC-32C (`0x82F6_3B78` reflected polynomial, RFC 3720).
const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Loop index i is strictly bounded to 0..256"
        )]
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Computes the IEEE/iSCSI Castagnoli CRC-32C checksum over `bytes` in pure safe Rust.
#[must_use]
pub fn crc32c_castagnoli(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Discriminant identifying the neural architecture stored in a `PVMPNN01` sidecar.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MpnnModelKind {
    /// Vanilla Dauparas et al. (2022) `ProteinMPNN` (`v_48_020` / `v_48_002`).
    ProteinMpnn = 1,
    /// Goverde et al. (2024) / Dauparas `SolubleMPNN` (`soluble_v_48_020`).
    SolubleMpnn = 2,
    /// Reserved discriminant for Wave 3 thermodynamic $\Delta\Delta G$ readout head.
    ThermoDdgHead = 3,
    /// Dauparas et al. (2025) *Nature Methods* `per_residue_label_membrane_mpnn` (`v_48_020`,
    /// `INV-MPNN-MEMBRANE-1`).
    MembraneMpnn = 4,
}

const _: () = assert!(core::mem::size_of::<MpnnModelKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MpnnModelKind>>() == 1);

impl MpnnModelKind {
    /// Decodes a raw `u8` tag into [`MpnnModelKind`].
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::ProteinMpnn),
            2 => Some(Self::SolubleMpnn),
            3 => Some(Self::ThermoDdgHead),
            4 => Some(Self::MembraneMpnn),
            _ => None,
        }
    }

    /// Returns the canonical `snake_case` wire label for this model kind.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProteinMpnn => "protein_mpnn",
            Self::SolubleMpnn => "soluble_mpnn",
            Self::ThermoDdgHead => "thermo_ddg_head",
            Self::MembraneMpnn => "membrane_mpnn",
        }
    }
}

/// Element storage dtype tag in `PVMPNN01`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MpnnDtype {
    /// IEEE-754 little-endian `f32`.
    F32 = 1,
}

impl MpnnDtype {
    /// Decodes a raw `u8` dtype tag.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::F32),
            _ => None,
        }
    }
}

/// 64-byte cache-line-aligned `PVMPNN01` binary file header (`bytemuck::Pod`, zero implicit padding).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawMpnnHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub model_kind: u8,
    pub dtype: u8,
    pub num_enc_layers: u8,
    pub num_dec_layers: u8,
    pub hidden_dim: u16,
    pub k_neighbors: u16,
    pub num_rbf: u16,
    pub max_rel_pos: u16,
    pub vocab_size: u16,
    pub tensor_count: u16,
    pub pos_emb_dim: u16,
    pub reserved0: u16,
    pub payload_bytes: u64,
    pub crc32c: u32,
    pub attribution_offset: u32,
    pub attribution_len: u32,
    pub header_crc32c: u32,
    pub reserved1: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<RawMpnnHeader>() == PVMPNN_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawMpnnHeader>() == PVMPNN_ALIGN);

impl RawMpnnHeader {
    /// Computes the Castagnoli CRC-32C of `self` with `header_crc32c` zeroed.
    #[must_use]
    pub fn compute_header_crc32c(&self) -> u32 {
        let mut copy = *self;
        copy.header_crc32c = 0;
        crc32c_castagnoli(bytemuck::bytes_of(&copy))
    }
}

/// Validated architectural hyperparameters extracted from [`RawMpnnHeader`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MpnnConfig {
    pub hidden_dim: usize,
    pub pos_emb_dim: usize,
    pub num_enc_layers: usize,
    pub num_dec_layers: usize,
    pub k_neighbors: usize,
    pub num_rbf: usize,
    pub max_rel_pos: usize,
    pub vocab_size: usize,
}

impl MpnnConfig {
    /// Expected total tensor count for a canonical `ProteinMPNN` / `SolubleMPNN` backbone model.
    #[inline]
    #[must_use]
    pub const fn expected_tensor_count(&self) -> usize {
        10 + 22 * self.num_enc_layers + 14 * self.num_dec_layers
    }

    /// Expected total tensor count for a backbone model of `kind` (`118` for `ProteinMPNN` /
    /// `SolubleMPNN`, `123` for `MembraneMPNN`, `None` for non-backbone `ThermoDdgHead`).
    #[inline]
    #[must_use]
    pub const fn expected_tensor_count_for_kind(&self, kind: MpnnModelKind) -> Option<usize> {
        match kind {
            MpnnModelKind::ProteinMpnn | MpnnModelKind::SolubleMpnn => {
                Some(self.expected_tensor_count())
            }
            MpnnModelKind::MembraneMpnn => Some(self.expected_tensor_count() + 5),
            MpnnModelKind::ThermoDdgHead => None,
        }
    }

    /// Number of positional buckets (`2 * max_rel_pos + 2`, last bucket = inter-chain).
    #[inline]
    #[must_use]
    pub const fn pos_bucket_count(&self) -> usize {
        2 * self.max_rel_pos + 2
    }

    /// Input feature width of `features.edge_embedding` (`pos_emb_dim + 25 * num_rbf`).
    #[inline]
    #[must_use]
    pub const fn edge_in_dim(&self) -> usize {
        self.pos_emb_dim + 25 * self.num_rbf
    }

    fn validate(self) -> Result<(), MpnnFormatError> {
        let ok = (1..=usize::from(MAX_MPNN_LAYERS)).contains(&self.num_enc_layers)
            && (1..=usize::from(MAX_MPNN_LAYERS)).contains(&self.num_dec_layers)
            && (1..=usize::from(MAX_MPNN_HIDDEN_DIM)).contains(&self.hidden_dim)
            && (1..=usize::from(MAX_MPNN_POS_EMB_DIM)).contains(&self.pos_emb_dim)
            && (1..=usize::from(MAX_MPNN_K_NEIGHBORS)).contains(&self.k_neighbors)
            && (2..=usize::from(MAX_MPNN_NUM_RBF)).contains(&self.num_rbf)
            && (1..=usize::from(MAX_MPNN_MAX_REL_POS)).contains(&self.max_rel_pos)
            && self.vocab_size == MPNN_VOCAB_SIZE;
        if ok {
            Ok(())
        } else {
            Err(MpnnFormatError::InvalidDimensions)
        }
    }
}

/// Fail-closed validation errors for `PVMPNN01` binary weight buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MpnnFormatError {
    TooShort { actual: usize },
    UnalignedInput { addr: usize },
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u32),
    UnknownModelKind(u8),
    UnsupportedModelKindForBackbone(MpnnModelKind),
    UnsupportedDtype(u8),
    InvalidDimensions,
    NonZeroReservedBytes,
    TensorCountMismatch { expected: u16, actual: u16 },
    PayloadLengthMismatch { expected: u64, actual: u64 },
    Crc32cMismatch { expected: u32, actual: u32 },
    InvalidAttribution,
    NonFiniteWeight { tensor_idx: usize, elem_idx: usize },
}

impl fmt::Display for MpnnFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooShort { actual } => {
                write!(f, "PVMPNN01 buffer too short: {actual} bytes (< 64)")
            }
            Self::UnalignedInput { addr } => {
                write!(
                    f,
                    "PVMPNN01 buffer pointer {addr:#x} is not 64-byte aligned"
                )
            }
            Self::InvalidMagic(m) => write!(f, "PVMPNN01 invalid magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "PVMPNN01 unsupported version: {v}"),
            Self::UnknownModelKind(k) => write!(f, "PVMPNN01 unknown model_kind: {k}"),
            Self::UnsupportedModelKindForBackbone(k) => {
                write!(
                    f,
                    "PVMPNN01 model_kind {k:?} is not a backbone inverse-folding model"
                )
            }
            Self::UnsupportedDtype(d) => {
                write!(f, "PVMPNN01 unsupported dtype: {d} (expected F32=1)")
            }
            Self::InvalidDimensions => write!(f, "PVMPNN01 header dimensions out of valid bounds"),
            Self::NonZeroReservedBytes => {
                write!(f, "PVMPNN01 reserved header/tail bytes must be zero")
            }
            Self::TensorCountMismatch { expected, actual } => {
                write!(
                    f,
                    "PVMPNN01 tensor_count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::PayloadLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "PVMPNN01 payload length mismatch: expected {expected} B, got {actual} B"
                )
            }
            Self::Crc32cMismatch { expected, actual } => {
                write!(
                    f,
                    "PVMPNN01 CRC-32C mismatch: expected {expected:#010x}, got {actual:#010x}"
                )
            }
            Self::InvalidAttribution => {
                write!(
                    f,
                    "PVMPNN01 attribution slab is empty, misaligned, out of bounds, or invalid UTF-8"
                )
            }
            Self::NonFiniteWeight {
                tensor_idx,
                elem_idx,
            } => write!(
                f,
                "PVMPNN01 weight tensor {tensor_idx} contains non-finite f32 at element {elem_idx}"
            ),
        }
    }
}

impl std::error::Error for MpnnFormatError {}

/// Single 64-byte cache-line-aligned block backing [`AlignedWeightsBuf`].
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignedBlock64([u8; PVMPNN_ALIGN]);

const _: () = assert!(core::mem::size_of::<AlignedBlock64>() == PVMPNN_ALIGN);
const _: () = assert!(core::mem::align_of::<AlignedBlock64>() == PVMPNN_ALIGN);

/// Safe 64-byte-aligned owned byte buffer for loading `PVMPNN01` weights from arbitrary byte
/// streams or `wasm32` `Uint8Array`s without `unsafe`.
#[derive(Clone, Debug)]
pub struct AlignedWeightsBuf {
    blocks: Vec<AlignedBlock64>,
    len: usize,
}

impl AlignedWeightsBuf {
    /// Copies `bytes` into a guaranteed 64-byte-aligned allocation.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        let num_blocks = bytes.len().div_ceil(PVMPNN_ALIGN);
        let mut blocks = vec![AlignedBlock64([0u8; PVMPNN_ALIGN]); num_blocks];
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut blocks);
        dst[..bytes.len()].copy_from_slice(bytes);
        Self {
            blocks,
            len: bytes.len(),
        }
    }

    /// Borrows the exact byte slice (pointer guaranteed 64-byte aligned when non-empty).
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

    /// Validates and borrows a zero-copy [`MpnnWeightsView`] over this buffer.
    pub fn as_view(&self) -> Result<MpnnWeightsView<'_>, MpnnFormatError> {
        MpnnWeightsView::from_bytes(self.as_bytes())
    }
}

/// Zero-copy pre-packed `[out_dim / 16][in_dim][16]` BLIS panel + trailing row-major
/// `[out_dim % 16][in_dim]` linear projection weights with optional bias.
#[derive(Copy, Clone, Debug)]
pub struct LinearWeights<'a> {
    /// Pre-packed full 16-row panels (`(out_dim / 16) * in_dim` vectors of `[f32; 16]`).
    /// Each vector is 64 bytes (`16 * 4 B`) and 64-byte aligned inside `PVMPNN01` v2 slabs.
    pub panels: &'a [[f32; 16]],
    /// Trailing row-major `[out_dim % 16][in_dim]` rows (empty whenever `out_dim % 16 == 0`).
    pub tail: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl<'a> LinearWeights<'a> {
    /// Zero-copy full-matrix [`pvault_core::simd::PackedWeights`] view.
    #[inline]
    #[must_use]
    pub(crate) const fn as_packed(&self) -> pvault_core::simd::PackedWeights<'a> {
        pvault_core::simd::PackedWeights {
            panels: self.panels,
            tail: self.tail,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            full_in_dim: self.in_dim,
            col_offset: 0,
        }
    }

    /// Zero-copy column-slice [`pvault_core::simd::PackedWeights`] view over `[col_offset..col_offset + in_dim)`.
    #[inline]
    #[must_use]
    pub(crate) const fn as_packed_col_block(
        &self,
        col_offset: usize,
        in_dim: usize,
    ) -> pvault_core::simd::PackedWeights<'a> {
        pvault_core::simd::PackedWeights {
            panels: self.panels,
            tail: self.tail,
            out_dim: self.out_dim,
            in_dim,
            full_in_dim: self.in_dim,
            col_offset,
        }
    }

    /// Reads logical matrix element `(row, col)` from the pre-packed panel or row-major tail.
    #[inline]
    #[must_use]
    pub fn weight_at(&self, row: usize, col: usize) -> f32 {
        let n_full = (self.out_dim / 16) * 16;
        if row < n_full {
            self.panels[(row / 16) * self.in_dim + col][row % 16]
        } else {
            self.tail[(row - n_full) * self.in_dim + col]
        }
    }
}

/// Zero-copy `LayerNorm(D, eps=1e-5)` affine scale and shift parameters.
#[derive(Copy, Clone, Debug)]
pub struct LayerNormWeights<'a> {
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}

/// Zero-copy weights for one Dauparas `EncLayer`.
#[derive(Copy, Clone, Debug)]
pub struct EncLayerWeights<'a> {
    pub norm1: LayerNormWeights<'a>,
    pub norm2: LayerNormWeights<'a>,
    pub norm3: LayerNormWeights<'a>,
    pub w1: LinearWeights<'a>,
    pub w2: LinearWeights<'a>,
    pub w3: LinearWeights<'a>,
    pub w11: LinearWeights<'a>,
    pub w12: LinearWeights<'a>,
    pub w13: LinearWeights<'a>,
    pub dense_in: LinearWeights<'a>,
    pub dense_out: LinearWeights<'a>,
}

/// Zero-copy weights for one Dauparas `DecLayer`.
#[derive(Copy, Clone, Debug)]
pub struct DecLayerWeights<'a> {
    pub norm1: LayerNormWeights<'a>,
    pub norm2: LayerNormWeights<'a>,
    pub w1: LinearWeights<'a>,
    pub w2: LinearWeights<'a>,
    pub w3: LinearWeights<'a>,
    pub dense_in: LinearWeights<'a>,
    pub dense_out: LinearWeights<'a>,
}

/// Zero-copy per-residue membrane node-conditioning weights for Dauparas et al. (2025)
/// `per_residue_label_membrane_mpnn` (`features.node_embedding`, `features.norm_nodes`, `W_v`;
/// `INV-MPNN-MEMBRANE-1`).
#[derive(Copy, Clone, Debug)]
pub struct MembraneNodeWeights<'a> {
    pub node_embedding: LinearWeights<'a>,
    pub norm_nodes: LayerNormWeights<'a>,
    pub w_v: LinearWeights<'a>,
}

/// Validated zero-copy view over a 64-byte-aligned `PVMPNN01` weight sidecar.
#[derive(Clone, Debug)]
pub struct MpnnWeightsView<'a> {
    header: &'a RawMpnnHeader,
    model_kind: MpnnModelKind,
    config: MpnnConfig,
    attribution: &'a str,
    pub(crate) pos_linear: LinearWeights<'a>,
    pub(crate) edge_embedding: LinearWeights<'a>,
    pub(crate) norm_edges: LayerNormWeights<'a>,
    pub(crate) w_e: LinearWeights<'a>,
    /// Token embedding table `[vocab_size, hidden_dim]` row-major.
    pub(crate) w_s: &'a [f32],
    pub(crate) enc_layers: Vec<EncLayerWeights<'a>>,
    pub(crate) dec_layers: Vec<DecLayerWeights<'a>>,
    pub(crate) w_out: LinearWeights<'a>,
    /// Present iff `model_kind == MpnnModelKind::MembraneMpnn` (`None` on `ProteinMpnn`/`SolubleMpnn`).
    pub(crate) membrane_nodes: Option<MembraneNodeWeights<'a>>,
    companion: Option<Box<Self>>,
}

#[inline]
const fn align_up_64_u64(v: u64) -> Option<u64> {
    let rem = v & 63;
    if rem == 0 {
        Some(v)
    } else {
        v.checked_add(64 - rem)
    }
}

/// Unforgeable validation proof token returned exclusively by [`validate_mpnn_bytes`]
/// (`INV-MPNN-WAVE2-MMAP-1`).
///
/// Allows subsequent zero-copy [`MpnnWeightsView::from_validated_bytes`] borrows over the same
/// immutable `Arc<Mmap>` weight buffer in `< 1 µs` (re-verifying the 64-byte header CRC-32C and
/// metadata invariants without re-scanning the `6.64 MiB` weight payload CRC or finiteness).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MpnnWeightsProof {
    byte_len: usize,
    header_crc32c: u32,
    payload_crc32c: u32,
}

/// Performs full fail-closed `PVMPNN01` validation (magic, version, 64B alignment, header +
/// payload CRC-32C, non-zero reserved bytes, weight finiteness, and UTF-8 attribution) once at
/// load time, returning an unforgeable [`MpnnWeightsProof`] for subsequent `< 1 µs` zero-copy
/// borrows via [`MpnnWeightsView::from_validated_bytes`].
pub fn validate_mpnn_bytes(bytes: &[u8]) -> Result<MpnnWeightsProof, MpnnFormatError> {
    let view = MpnnWeightsView::from_bytes(bytes)?;
    Ok(MpnnWeightsProof {
        byte_len: bytes.len(),
        header_crc32c: view.header.header_crc32c,
        payload_crc32c: view.header.crc32c,
    })
}

/// Cursor walking 64-byte-aligned `f32` tensors sequentially inside a validated `PVMPNN01` buffer.
struct TensorCursor<'a> {
    bytes: &'a [u8],
    offset: u64,
    tensor_idx: usize,
    verify_weights: bool,
}

impl<'a> TensorCursor<'a> {
    fn new(bytes: &'a [u8], verify_weights: bool) -> Self {
        Self {
            bytes,
            offset: PVMPNN_HEADER_BYTES as u64,
            tensor_idx: 0,
            verify_weights,
        }
    }

    fn next_f32_slice(&mut self, elem_count: usize) -> Result<&'a [f32], MpnnFormatError> {
        let byte_len_u64 = (elem_count as u64)
            .checked_mul(4)
            .ok_or(MpnnFormatError::InvalidDimensions)?;
        let padded_len_u64 =
            align_up_64_u64(byte_len_u64).ok_or(MpnnFormatError::InvalidDimensions)?;
        let end_u64 = self.offset.checked_add(byte_len_u64).ok_or(
            MpnnFormatError::PayloadLengthMismatch {
                expected: u64::MAX,
                actual: self.bytes.len() as u64,
            },
        )?;
        let next_off_u64 = self.offset.checked_add(padded_len_u64).ok_or(
            MpnnFormatError::PayloadLengthMismatch {
                expected: u64::MAX,
                actual: self.bytes.len() as u64,
            },
        )?;
        let total_u64 = self.bytes.len() as u64;
        if next_off_u64 > total_u64 {
            return Err(MpnnFormatError::PayloadLengthMismatch {
                expected: next_off_u64.saturating_sub(PVMPNN_HEADER_BYTES as u64),
                actual: total_u64.saturating_sub(PVMPNN_HEADER_BYTES as u64),
            });
        }
        let start = usize::try_from(self.offset).map_err(|_| MpnnFormatError::InvalidDimensions)?;
        let end = usize::try_from(end_u64).map_err(|_| MpnnFormatError::InvalidDimensions)?;
        let next_off =
            usize::try_from(next_off_u64).map_err(|_| MpnnFormatError::InvalidDimensions)?;
        if self.verify_weights && self.bytes[end..next_off].iter().any(|&b| b != 0) {
            return Err(MpnnFormatError::NonZeroReservedBytes);
        }
        let floats: &'a [f32] = bytemuck::cast_slice(&self.bytes[start..end]);
        if self.verify_weights {
            let tidx = self.tensor_idx;
            for (eidx, &val) in floats.iter().enumerate() {
                if !val.is_finite() {
                    return Err(MpnnFormatError::NonFiniteWeight {
                        tensor_idx: tidx,
                        elem_idx: eidx,
                    });
                }
            }
        }
        self.offset = next_off_u64;
        self.tensor_idx += 1;
        Ok(floats)
    }

    fn next_linear(
        &mut self,
        out_dim: usize,
        in_dim: usize,
        has_bias: bool,
    ) -> Result<LinearWeights<'a>, MpnnFormatError> {
        let count = out_dim
            .checked_mul(in_dim)
            .ok_or(MpnnFormatError::InvalidDimensions)?;
        let raw_weight = self.next_f32_slice(count)?;
        let n_full = (out_dim / 16) * 16;
        let panel_floats = n_full * in_dim;
        let (panel_raw, tail) = raw_weight.split_at(panel_floats);
        let panels: &'a [[f32; 16]] = bytemuck::cast_slice(panel_raw);
        let bias = if has_bias {
            Some(self.next_f32_slice(out_dim)?)
        } else {
            None
        };
        Ok(LinearWeights {
            panels,
            tail,
            bias,
            out_dim,
            in_dim,
        })
    }

    fn next_layer_norm(&mut self, dim: usize) -> Result<LayerNormWeights<'a>, MpnnFormatError> {
        let weight = self.next_f32_slice(dim)?;
        let bias = self.next_f32_slice(dim)?;
        Ok(LayerNormWeights { weight, bias })
    }

    fn next_enc_layer(&mut self, d: usize) -> Result<EncLayerWeights<'a>, MpnnFormatError> {
        let norm1 = self.next_layer_norm(d)?;
        let norm2 = self.next_layer_norm(d)?;
        let norm3 = self.next_layer_norm(d)?;
        let w1 = self.next_linear(d, 3 * d, true)?;
        let w2 = self.next_linear(d, d, true)?;
        let w3 = self.next_linear(d, d, true)?;
        let w11 = self.next_linear(d, 3 * d, true)?;
        let w12 = self.next_linear(d, d, true)?;
        let w13 = self.next_linear(d, d, true)?;
        let dense_in = self.next_linear(4 * d, d, true)?;
        let dense_out = self.next_linear(d, 4 * d, true)?;
        Ok(EncLayerWeights {
            norm1,
            norm2,
            norm3,
            w1,
            w2,
            w3,
            w11,
            w12,
            w13,
            dense_in,
            dense_out,
        })
    }

    fn next_dec_layer(&mut self, d: usize) -> Result<DecLayerWeights<'a>, MpnnFormatError> {
        let norm1 = self.next_layer_norm(d)?;
        let norm2 = self.next_layer_norm(d)?;
        let w1 = self.next_linear(d, 4 * d, true)?;
        let w2 = self.next_linear(d, d, true)?;
        let w3 = self.next_linear(d, d, true)?;
        let dense_in = self.next_linear(4 * d, d, true)?;
        let dense_out = self.next_linear(d, 4 * d, true)?;
        Ok(DecLayerWeights {
            norm1,
            norm2,
            w1,
            w2,
            w3,
            dense_in,
            dense_out,
        })
    }
}

fn validate_header_metadata(
    bytes: &[u8],
) -> Result<(&RawMpnnHeader, MpnnModelKind, MpnnConfig), MpnnFormatError> {
    if bytes.len() < PVMPNN_HEADER_BYTES {
        return Err(MpnnFormatError::TooShort {
            actual: bytes.len(),
        });
    }
    let addr = bytes.as_ptr() as usize;
    if !addr.is_multiple_of(PVMPNN_ALIGN) {
        return Err(MpnnFormatError::UnalignedInput { addr });
    }
    let header: &RawMpnnHeader = bytemuck::from_bytes(&bytes[..PVMPNN_HEADER_BYTES]);
    if header.magic != PVMPNN_MAGIC {
        return Err(MpnnFormatError::InvalidMagic(header.magic));
    }
    if header.version != PVMPNN_VERSION {
        return Err(MpnnFormatError::UnsupportedVersion(header.version));
    }
    if header.reserved0 != 0 || header.reserved1 != [0u8; 8] {
        return Err(MpnnFormatError::NonZeroReservedBytes);
    }
    let expected_hdr_crc = header.compute_header_crc32c();
    if header.header_crc32c != expected_hdr_crc {
        return Err(MpnnFormatError::Crc32cMismatch {
            expected: expected_hdr_crc,
            actual: header.header_crc32c,
        });
    }
    let model_kind = MpnnModelKind::from_u8(header.model_kind)
        .ok_or(MpnnFormatError::UnknownModelKind(header.model_kind))?;
    if model_kind == MpnnModelKind::ThermoDdgHead {
        return Err(MpnnFormatError::UnsupportedModelKindForBackbone(model_kind));
    }
    let _dtype =
        MpnnDtype::from_u8(header.dtype).ok_or(MpnnFormatError::UnsupportedDtype(header.dtype))?;
    let config = MpnnConfig {
        hidden_dim: usize::from(header.hidden_dim),
        pos_emb_dim: usize::from(header.pos_emb_dim),
        num_enc_layers: usize::from(header.num_enc_layers),
        num_dec_layers: usize::from(header.num_dec_layers),
        k_neighbors: usize::from(header.k_neighbors),
        num_rbf: usize::from(header.num_rbf),
        max_rel_pos: usize::from(header.max_rel_pos),
        vocab_size: usize::from(header.vocab_size),
    };
    config.validate()?;
    let expected_count = config
        .expected_tensor_count_for_kind(model_kind)
        .ok_or(MpnnFormatError::UnsupportedModelKindForBackbone(model_kind))?;
    let expected_tensors =
        u16::try_from(expected_count).map_err(|_| MpnnFormatError::InvalidDimensions)?;
    if header.tensor_count != expected_tensors {
        return Err(MpnnFormatError::TensorCountMismatch {
            expected: expected_tensors,
            actual: header.tensor_count,
        });
    }
    let total_u64 = bytes.len() as u64;
    if !header.payload_bytes.is_multiple_of(PVMPNN_ALIGN as u64) {
        return Err(MpnnFormatError::PayloadLengthMismatch {
            expected: align_up_64_u64(header.payload_bytes).unwrap_or(u64::MAX),
            actual: header.payload_bytes,
        });
    }
    let expected_total = (PVMPNN_HEADER_BYTES as u64)
        .checked_add(header.payload_bytes)
        .ok_or(MpnnFormatError::PayloadLengthMismatch {
            expected: u64::MAX,
            actual: total_u64,
        })?;
    if expected_total != total_u64 {
        return Err(MpnnFormatError::PayloadLengthMismatch {
            expected: header.payload_bytes,
            actual: total_u64 - PVMPNN_HEADER_BYTES as u64,
        });
    }
    Ok((header, model_kind, config))
}

fn validate_header(
    bytes: &[u8],
) -> Result<(&RawMpnnHeader, MpnnModelKind, MpnnConfig), MpnnFormatError> {
    let (header, model_kind, config) = validate_header_metadata(bytes)?;
    let actual_payload_crc = crc32c_castagnoli(&bytes[PVMPNN_HEADER_BYTES..]);
    if actual_payload_crc != header.crc32c {
        return Err(MpnnFormatError::Crc32cMismatch {
            expected: header.crc32c,
            actual: actual_payload_crc,
        });
    }
    Ok((header, model_kind, config))
}

fn validate_attribution<'a>(
    bytes: &'a [u8],
    header: &RawMpnnHeader,
    expected_tensor_slab_end: u64,
) -> Result<&'a str, MpnnFormatError> {
    let attr_off_u64 = u64::from(header.attribution_offset);
    let attr_len_u64 = u64::from(header.attribution_len);
    if attr_off_u64 != expected_tensor_slab_end
        || !attr_off_u64.is_multiple_of(PVMPNN_ALIGN as u64)
        || attr_len_u64 == 0
    {
        return Err(MpnnFormatError::InvalidAttribution);
    }
    let attr_end_u64 = attr_off_u64
        .checked_add(attr_len_u64)
        .ok_or(MpnnFormatError::InvalidAttribution)?;
    let expected_eof = align_up_64_u64(attr_end_u64).ok_or(MpnnFormatError::InvalidAttribution)?;
    if expected_eof != bytes.len() as u64 {
        return Err(MpnnFormatError::PayloadLengthMismatch {
            expected: expected_eof.saturating_sub(PVMPNN_HEADER_BYTES as u64),
            actual: header.payload_bytes,
        });
    }
    let attr_start =
        usize::try_from(attr_off_u64).map_err(|_| MpnnFormatError::InvalidAttribution)?;
    let attr_end =
        usize::try_from(attr_end_u64).map_err(|_| MpnnFormatError::InvalidAttribution)?;
    if bytes[attr_end..].iter().any(|&b| b != 0) {
        return Err(MpnnFormatError::NonZeroReservedBytes);
    }
    let attribution = core::str::from_utf8(&bytes[attr_start..attr_end])
        .map_err(|_| MpnnFormatError::InvalidAttribution)?;
    if attribution.trim().is_empty() {
        return Err(MpnnFormatError::InvalidAttribution);
    }
    Ok(attribution)
}

impl<'a> MpnnWeightsView<'a> {
    fn slice_tensors(
        bytes: &'a [u8],
        header: &'a RawMpnnHeader,
        model_kind: MpnnModelKind,
        config: MpnnConfig,
        verify_weights: bool,
    ) -> Result<Self, MpnnFormatError> {
        let d = config.hidden_dim;
        let mut cursor = TensorCursor::new(bytes, verify_weights);

        let pos_linear = cursor.next_linear(config.pos_emb_dim, config.pos_bucket_count(), true)?;
        let edge_embedding = cursor.next_linear(d, config.edge_in_dim(), false)?;
        let norm_edges = cursor.next_layer_norm(d)?;
        let w_e = cursor.next_linear(d, d, true)?;
        let w_s = cursor.next_f32_slice(config.vocab_size * d)?;

        let mut enc_layers = Vec::with_capacity(config.num_enc_layers);
        for _ in 0..config.num_enc_layers {
            enc_layers.push(cursor.next_enc_layer(d)?);
        }
        let mut dec_layers = Vec::with_capacity(config.num_dec_layers);
        for _ in 0..config.num_dec_layers {
            dec_layers.push(cursor.next_dec_layer(d)?);
        }
        let w_out = cursor.next_linear(config.vocab_size, d, true)?;
        let membrane_nodes = if model_kind == MpnnModelKind::MembraneMpnn {
            let node_embedding = cursor.next_linear(d, MEMBRANE_NUM_CLASSES, false)?;
            let norm_nodes = cursor.next_layer_norm(d)?;
            let w_v = cursor.next_linear(d, d, true)?;
            Some(MembraneNodeWeights {
                node_embedding,
                norm_nodes,
                w_v,
            })
        } else {
            None
        };
        let attribution = validate_attribution(bytes, header, cursor.offset)?;

        Ok(Self {
            header,
            model_kind,
            config,
            attribution,
            pos_linear,
            edge_embedding,
            norm_edges,
            w_e,
            w_s,
            enc_layers,
            dec_layers,
            w_out,
            membrane_nodes,
            companion: None,
        })
    }

    /// Validates and constructs a zero-copy view over a 64-byte-aligned `PVMPNN01` buffer.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, MpnnFormatError> {
        let (header, model_kind, config) = validate_header(bytes)?;
        Self::slice_tensors(bytes, header, model_kind, config, true)
    }

    /// Constructs a zero-copy view over a previously validated immutable `PVMPNN01` buffer in
    /// `< 1 µs` (`INV-MPNN-WAVE2-MMAP-1`).
    ///
    /// Recomputes `header.compute_header_crc32c()` over the 64-byte header (`< 50 ns`), checks
    /// exact `byte_len`, `header_crc32c`, `payload_crc32c`, `model_kind`/`dtype`/`config`
    /// consistency, and UTF-8 attribution bounds before zero-copy tensor slicing, skipping only
    /// the full `6.64 MiB` payload CRC and weight-finiteness scan already proved by `proof`.
    pub fn from_validated_bytes(
        bytes: &'a [u8],
        proof: MpnnWeightsProof,
    ) -> Result<Self, MpnnFormatError> {
        if bytes.len() != proof.byte_len {
            return Err(MpnnFormatError::PayloadLengthMismatch {
                expected: (proof.byte_len as u64).saturating_sub(PVMPNN_HEADER_BYTES as u64),
                actual: (bytes.len() as u64).saturating_sub(PVMPNN_HEADER_BYTES as u64),
            });
        }
        let (header, model_kind, config) = validate_header_metadata(bytes)?;
        if header.header_crc32c != proof.header_crc32c {
            return Err(MpnnFormatError::Crc32cMismatch {
                expected: proof.header_crc32c,
                actual: header.header_crc32c,
            });
        }
        if header.crc32c != proof.payload_crc32c {
            return Err(MpnnFormatError::Crc32cMismatch {
                expected: proof.payload_crc32c,
                actual: header.crc32c,
            });
        }
        Self::slice_tensors(bytes, header, model_kind, config, false)
    }

    /// Attaches an optional single-level multi-noise companion checkpoint (e.g., `v_48_002`
    /// paired alongside `v_48_020`) after verifying non-recursive attachment, matching non-membrane
    /// `model_kind` (forbidding cross-kind or `MembraneMpnn` companion blending), and identical
    /// shared backbone geometry `(k_neighbors, max_rel_pos)` (`INV-MPNN-SITE-GATE-MULTINOISE-1`,
    /// `INV-MPNN-MEMBRANE-1`).
    pub fn with_companion(mut self, companion: Self) -> Result<Self, MpnnInputError> {
        if self.model_kind == MpnnModelKind::MembraneMpnn
            || companion.model_kind != self.model_kind
            || self.companion.is_some()
            || companion.companion.is_some()
            || self.config.k_neighbors != companion.config.k_neighbors
            || self.config.max_rel_pos != companion.config.max_rel_pos
        {
            return Err(MpnnInputError::IncompatibleCompanion);
        }
        self.companion = Some(Box::new(companion));
        Ok(self)
    }

    /// Borrows the attached companion checkpoint view, if any.
    #[inline]
    #[must_use]
    pub fn companion(&self) -> Option<&Self> {
        self.companion.as_deref()
    }

    /// Returns a lightweight clone of `self` with `companion` cleared (zero weight copying).
    #[must_use]
    pub fn without_companion(&self) -> Self {
        Self {
            header: self.header,
            model_kind: self.model_kind,
            config: self.config,
            attribution: self.attribution,
            pos_linear: self.pos_linear,
            edge_embedding: self.edge_embedding,
            norm_edges: self.norm_edges,
            w_e: self.w_e,
            w_s: self.w_s,
            enc_layers: self.enc_layers.clone(),
            dec_layers: self.dec_layers.clone(),
            w_out: self.w_out,
            membrane_nodes: self.membrane_nodes,
            companion: None,
        }
    }

    /// Returns the raw 64-byte header.
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a RawMpnnHeader {
        self.header
    }

    /// Returns the validated model kind (`ProteinMpnn` or `SolubleMpnn`).
    #[inline]
    #[must_use]
    pub const fn model_kind(&self) -> MpnnModelKind {
        self.model_kind
    }

    /// Returns the validated architectural hyperparameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> MpnnConfig {
        self.config
    }

    /// Returns the embedded MIT license and provenance attribution string.
    #[inline]
    #[must_use]
    pub const fn attribution(&self) -> &'a str {
        self.attribution
    }

    /// Returns the validated `PositionalEncodings.linear` zero-copy weights.
    #[inline]
    #[must_use]
    pub const fn pos_linear(&self) -> LinearWeights<'a> {
        self.pos_linear
    }

    /// Returns the validated `features.edge_embedding` zero-copy weights.
    #[inline]
    #[must_use]
    pub const fn edge_embedding(&self) -> LinearWeights<'a> {
        self.edge_embedding
    }

    /// Returns the validated `features.norm_edges` zero-copy weights.
    #[inline]
    #[must_use]
    pub const fn norm_edges(&self) -> LayerNormWeights<'a> {
        self.norm_edges
    }

    /// Returns the validated `W_e` zero-copy weights.
    #[inline]
    #[must_use]
    pub const fn w_e(&self) -> LinearWeights<'a> {
        self.w_e
    }

    /// Returns the validated `W_s` token embedding table (`[vocab_size, hidden_dim]`).
    #[inline]
    #[must_use]
    pub const fn w_s(&self) -> &'a [f32] {
        self.w_s
    }

    /// Returns the validated encoder layer zero-copy views.
    #[inline]
    #[must_use]
    pub fn enc_layers(&self) -> &[EncLayerWeights<'a>] {
        &self.enc_layers
    }

    /// Returns the validated decoder layer zero-copy views.
    #[inline]
    #[must_use]
    pub fn dec_layers(&self) -> &[DecLayerWeights<'a>] {
        &self.dec_layers
    }

    /// Returns the validated `W_out` output projection zero-copy weights.
    #[inline]
    #[must_use]
    pub const fn w_out(&self) -> LinearWeights<'a> {
        self.w_out
    }

    /// Returns the validated `MembraneMPNN` node-conditioning zero-copy weights (`Some(_)` iff
    /// `self.model_kind() == MpnnModelKind::MembraneMpnn`).
    #[inline]
    #[must_use]
    pub const fn membrane_nodes(&self) -> Option<MembraneNodeWeights<'a>> {
        self.membrane_nodes
    }
}

/// Returns the canonical ordered element counts for every tensor in a `PVMPNN01` `ProteinMPNN` /
/// `SolubleMPNN` backbone model.
#[must_use]
pub fn canonical_tensor_lengths(config: MpnnConfig) -> Vec<usize> {
    canonical_tensor_lengths_for_kind(config, MpnnModelKind::ProteinMpnn)
}

/// Returns the canonical ordered element counts for every tensor in a `PVMPNN01` backbone model
/// of `model_kind` (`118` tensors for `ProteinMpnn`/`SolubleMpnn`, `123` for `MembraneMpnn`).
#[must_use]
pub fn canonical_tensor_lengths_for_kind(
    config: MpnnConfig,
    model_kind: MpnnModelKind,
) -> Vec<usize> {
    let d = config.hidden_dim;
    let cap = config
        .expected_tensor_count_for_kind(model_kind)
        .unwrap_or_else(|| config.expected_tensor_count());
    let mut lens = Vec::with_capacity(cap);
    lens.push(config.pos_emb_dim * config.pos_bucket_count());
    lens.push(config.pos_emb_dim);
    lens.push(d * config.edge_in_dim());
    lens.push(d);
    lens.push(d);
    lens.push(d * d);
    lens.push(d);
    lens.push(config.vocab_size * d);
    for _ in 0..config.num_enc_layers {
        lens.extend_from_slice(&[
            d,
            d,
            d,
            d,
            d,
            d,
            d * 3 * d,
            d,
            d * d,
            d,
            d * d,
            d,
            d * 3 * d,
            d,
            d * d,
            d,
            d * d,
            d,
            4 * d * d,
            4 * d,
            d * 4 * d,
            d,
        ]);
    }
    for _ in 0..config.num_dec_layers {
        lens.extend_from_slice(&[
            d,
            d,
            d,
            d,
            d * 4 * d,
            d,
            d * d,
            d,
            d * d,
            d,
            4 * d * d,
            4 * d,
            d * 4 * d,
            d,
        ]);
    }
    lens.push(config.vocab_size * d);
    lens.push(config.vocab_size);
    if model_kind == MpnnModelKind::MembraneMpnn {
        lens.extend_from_slice(&[d * MEMBRANE_NUM_CLASSES, d, d, d * d, d]);
    }
    lens
}

/// Canonical tensor packing metadata: `Some((out_dim, in_dim))` for linear weight matrices packed
/// into `[out_dim/16][in_dim][16]` + `[out_dim%16][in_dim]`, or `None` for 1D vectors and `W_s`.
fn canonical_linear_shapes_for_kind(
    config: MpnnConfig,
    model_kind: MpnnModelKind,
) -> Vec<Option<(usize, usize)>> {
    let d = config.hidden_dim;
    let cap = config
        .expected_tensor_count_for_kind(model_kind)
        .unwrap_or_else(|| config.expected_tensor_count());
    let mut shapes = Vec::with_capacity(cap);
    shapes.push(Some((config.pos_emb_dim, config.pos_bucket_count())));
    shapes.push(None);
    shapes.push(Some((d, config.edge_in_dim())));
    shapes.push(None);
    shapes.push(None);
    shapes.push(Some((d, d)));
    shapes.push(None);
    shapes.push(None); // W_s token lookup table remains row-major [vocab_size, d].
    for _ in 0..config.num_enc_layers {
        shapes.extend_from_slice(&[
            None,
            None,
            None,
            None,
            None,
            None,
            Some((d, 3 * d)),
            None,
            Some((d, d)),
            None,
            Some((d, d)),
            None,
            Some((d, 3 * d)),
            None,
            Some((d, d)),
            None,
            Some((d, d)),
            None,
            Some((4 * d, d)),
            None,
            Some((d, 4 * d)),
            None,
        ]);
    }
    for _ in 0..config.num_dec_layers {
        shapes.extend_from_slice(&[
            None,
            None,
            None,
            None,
            Some((d, 4 * d)),
            None,
            Some((d, d)),
            None,
            Some((d, d)),
            None,
            Some((4 * d, d)),
            None,
            Some((d, 4 * d)),
            None,
        ]);
    }
    shapes.push(Some((config.vocab_size, d)));
    shapes.push(None);
    if model_kind == MpnnModelKind::MembraneMpnn {
        shapes.extend_from_slice(&[
            Some((d, MEMBRANE_NUM_CLASSES)),
            None,
            None,
            Some((d, d)),
            None,
        ]);
    }
    shapes
}

/// Packs a row-major `[out_dim, in_dim]` matrix into `[out_dim/16][in_dim][16]` panels followed
/// immediately by the `[out_dim%16][in_dim]` row-major tail.
pub(crate) fn pack_linear_row_major(
    src: &[f32],
    out_dim: usize,
    in_dim: usize,
    dst: &mut Vec<f32>,
) {
    dst.clear();
    dst.reserve(out_dim * in_dim);
    let n_panels = out_dim / 16;
    let n_full = n_panels * 16;
    for p in 0..n_panels {
        let row_base = p * 16;
        for k in 0..in_dim {
            for lane in 0..16 {
                dst.push(src[(row_base + lane) * in_dim + k]);
            }
        }
    }
    dst.extend_from_slice(&src[n_full * in_dim..]);
}

/// Serializes an ordered slice of row-major `f32` weight tensors into a validated 64-byte-aligned
/// `PVMPNN01` v2 buffer (packing every 2D linear weight matrix into `[N/16][K][16]` + `[N%16][K]`
/// BLIS panels; used by synthetic tests, benchmarks, and round-trip verification).
pub fn serialize_mpnn_weights(
    config: MpnnConfig,
    model_kind: MpnnModelKind,
    tensors: &[&[f32]],
    attribution: &str,
) -> Result<AlignedWeightsBuf, MpnnFormatError> {
    config.validate()?;
    if model_kind == MpnnModelKind::ThermoDdgHead {
        return Err(MpnnFormatError::UnsupportedModelKindForBackbone(model_kind));
    }
    if attribution.trim().is_empty() {
        return Err(MpnnFormatError::InvalidAttribution);
    }
    let expected_lens = canonical_tensor_lengths_for_kind(config, model_kind);
    let linear_shapes = canonical_linear_shapes_for_kind(config, model_kind);
    if tensors.len() != expected_lens.len() {
        let expected =
            u16::try_from(expected_lens.len()).map_err(|_| MpnnFormatError::InvalidDimensions)?;
        let actual = u16::try_from(tensors.len()).unwrap_or(u16::MAX);
        return Err(MpnnFormatError::TensorCountMismatch { expected, actual });
    }
    let mut payload_len: usize = 0;
    for (tidx, (&t, &exp_len)) in tensors.iter().zip(&expected_lens).enumerate() {
        if t.len() != exp_len {
            return Err(MpnnFormatError::InvalidDimensions);
        }
        for (eidx, &val) in t.iter().enumerate() {
            if !val.is_finite() {
                return Err(MpnnFormatError::NonFiniteWeight {
                    tensor_idx: tidx,
                    elem_idx: eidx,
                });
            }
        }
        let padded = (t.len() * 4).div_ceil(PVMPNN_ALIGN) * PVMPNN_ALIGN;
        payload_len = payload_len
            .checked_add(padded)
            .ok_or(MpnnFormatError::InvalidDimensions)?;
    }
    let attr_offset = PVMPNN_HEADER_BYTES
        .checked_add(payload_len)
        .ok_or(MpnnFormatError::InvalidDimensions)?;
    let attr_bytes = attribution.as_bytes();
    let attr_padded = attr_bytes.len().div_ceil(PVMPNN_ALIGN) * PVMPNN_ALIGN;
    let total_payload = payload_len
        .checked_add(attr_padded)
        .ok_or(MpnnFormatError::InvalidDimensions)?;
    let total_bytes = PVMPNN_HEADER_BYTES
        .checked_add(total_payload)
        .ok_or(MpnnFormatError::InvalidDimensions)?;

    let mut raw = vec![0u8; total_bytes];
    let mut cursor = PVMPNN_HEADER_BYTES;
    let mut packed_scratch = Vec::new();
    for (&t, &shape_opt) in tensors.iter().zip(&linear_shapes) {
        let tb: &[u8] = if let Some((out_dim, in_dim)) = shape_opt {
            pack_linear_row_major(t, out_dim, in_dim, &mut packed_scratch);
            bytemuck::cast_slice(&packed_scratch)
        } else {
            bytemuck::cast_slice(t)
        };
        raw[cursor..cursor + tb.len()].copy_from_slice(tb);
        cursor += tb.len().div_ceil(PVMPNN_ALIGN) * PVMPNN_ALIGN;
    }
    raw[attr_offset..attr_offset + attr_bytes.len()].copy_from_slice(attr_bytes);
    let payload_crc = crc32c_castagnoli(&raw[PVMPNN_HEADER_BYTES..]);

    let mut header = RawMpnnHeader {
        magic: PVMPNN_MAGIC,
        version: PVMPNN_VERSION,
        model_kind: model_kind as u8,
        dtype: MpnnDtype::F32 as u8,
        num_enc_layers: u8::try_from(config.num_enc_layers)
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        num_dec_layers: u8::try_from(config.num_dec_layers)
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        hidden_dim: u16::try_from(config.hidden_dim)
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        k_neighbors: u16::try_from(config.k_neighbors)
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        num_rbf: u16::try_from(config.num_rbf).map_err(|_| MpnnFormatError::InvalidDimensions)?,
        max_rel_pos: u16::try_from(config.max_rel_pos)
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        vocab_size: u16::try_from(config.vocab_size)
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        tensor_count: u16::try_from(expected_lens.len())
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        pos_emb_dim: u16::try_from(config.pos_emb_dim)
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        reserved0: 0,
        payload_bytes: total_payload as u64,
        crc32c: payload_crc,
        attribution_offset: u32::try_from(attr_offset)
            .map_err(|_| MpnnFormatError::InvalidDimensions)?,
        attribution_len: u32::try_from(attr_bytes.len())
            .map_err(|_| MpnnFormatError::InvalidAttribution)?,
        header_crc32c: 0,
        reserved1: [0u8; 8],
    };
    header.header_crc32c = header.compute_header_crc32c();
    raw[..PVMPNN_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&header));
    Ok(AlignedWeightsBuf::from_slice(&raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> MpnnConfig {
        MpnnConfig {
            hidden_dim: 8,
            pos_emb_dim: 4,
            num_enc_layers: 1,
            num_dec_layers: 1,
            k_neighbors: 4,
            num_rbf: 4,
            max_rel_pos: 4,
            vocab_size: MPNN_VOCAB_SIZE,
        }
    }

    fn build_tiny_buf() -> AlignedWeightsBuf {
        let cfg = tiny_config();
        let lens = canonical_tensor_lengths(cfg);
        let owned: Vec<Vec<f32>> = lens
            .iter()
            .enumerate()
            .map(|(t, &n)| vec![0.01 * (t as f32 + 1.0); n])
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        serialize_mpnn_weights(
            cfg,
            MpnnModelKind::ProteinMpnn,
            &refs,
            "MIT License (synthetic test fixture)",
        )
        .expect("serialize")
    }

    #[test]
    fn crc32c_matches_rfc3720_vector() {
        assert_eq!(crc32c_castagnoli(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_castagnoli(b""), 0x0000_0000);
    }

    #[test]
    fn round_trip_and_negative_validation() {
        let buf = build_tiny_buf();
        let view = buf.as_view().expect("valid view");
        assert_eq!(view.model_kind(), MpnnModelKind::ProteinMpnn);
        assert_eq!(view.config(), tiny_config());
        assert_eq!(view.attribution(), "MIT License (synthetic test fixture)");
        assert_eq!(view.enc_layers().len(), 1);
        assert_eq!(view.dec_layers().len(), 1);

        // Single-bit flip in k_neighbors (byte 18) must fail header_crc32c!
        let mut flip_k = buf.clone();
        flip_k.as_bytes_mut()[18] ^= 0x01;
        assert!(matches!(
            flip_k.as_view(),
            Err(MpnnFormatError::Crc32cMismatch { .. })
        ));

        // Single-bit flip in model_kind (byte 12: 1 -> 2) must fail header_crc32c!
        let mut flip_kind = buf.clone();
        flip_kind.as_bytes_mut()[12] = MpnnModelKind::SolubleMpnn as u8;
        assert!(matches!(
            flip_kind.as_view(),
            Err(MpnnFormatError::Crc32cMismatch { .. })
        ));

        // Corrupted payload byte must fail payload crc32c!
        let mut corrupt_payload = buf.clone();
        corrupt_payload.as_bytes_mut()[64] ^= 0x80;
        assert!(matches!(
            corrupt_payload.as_view(),
            Err(MpnnFormatError::Crc32cMismatch { .. })
        ));

        // Non-zero reserved byte must fail!
        let mut bad_res = buf.clone();
        bad_res.as_bytes_mut()[30] = 1;
        assert_eq!(
            bad_res.as_view().unwrap_err(),
            MpnnFormatError::NonZeroReservedBytes
        );

        // Unaligned slice must fail!
        let raw = buf.as_bytes();
        let mut shifted = vec![0u8; raw.len() + 1];
        shifted[1..].copy_from_slice(raw);
        let unaligned_ptr = &shifted[1..];
        if !(unaligned_ptr.as_ptr() as usize).is_multiple_of(PVMPNN_ALIGN) {
            assert!(matches!(
                MpnnWeightsView::from_bytes(unaligned_ptr),
                Err(MpnnFormatError::UnalignedInput { .. })
            ));
        }

        // Truncated buffer must fail!
        assert!(matches!(
            MpnnWeightsView::from_bytes(&raw[..32]),
            Err(MpnnFormatError::TooShort { actual: 32 })
        ));

        // Bad magic must fail!
        let mut bad_magic = buf.clone();
        bad_magic.as_bytes_mut()[0] = b'X';
        assert!(matches!(
            bad_magic.as_view(),
            Err(MpnnFormatError::InvalidMagic(_))
        ));

        // NaN weight with recomputed CRC must fail NonFiniteWeight!
        let mut nan_buf = buf.clone();
        nan_buf.as_bytes_mut()[64..68].copy_from_slice(&f32::NAN.to_le_bytes());
        let new_payload_crc = crc32c_castagnoli(&nan_buf.as_bytes()[64..]);
        let mut hdr: RawMpnnHeader = *bytemuck::from_bytes(&nan_buf.as_bytes()[..64]);
        hdr.crc32c = new_payload_crc;
        hdr.header_crc32c = hdr.compute_header_crc32c();
        nan_buf.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        assert!(matches!(
            nan_buf.as_view(),
            Err(MpnnFormatError::NonFiniteWeight {
                tensor_idx: 0,
                elem_idx: 0
            })
        ));

        // Legacy v1 version header must fail closed with UnsupportedVersion(1).
        let mut legacy_v1 = buf;
        let mut hdr_v1: RawMpnnHeader = *bytemuck::from_bytes(&legacy_v1.as_bytes()[..64]);
        hdr_v1.version = 1;
        hdr_v1.header_crc32c = hdr_v1.compute_header_crc32c();
        legacy_v1.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr_v1));
        assert_eq!(
            legacy_v1.as_view().unwrap_err(),
            MpnnFormatError::UnsupportedVersion(1)
        );
    }

    #[test]
    fn packed_panel_bijection_and_non_finite_tail_check() {
        // Test full panels (N=16, 32, 64) and mixed panel+tail (W_out N=21 = 16 + 5).
        let cfg = MpnnConfig {
            hidden_dim: 32,
            pos_emb_dim: 16,
            num_enc_layers: 1,
            num_dec_layers: 1,
            k_neighbors: 4,
            num_rbf: 2,
            max_rel_pos: 4,
            vocab_size: MPNN_VOCAB_SIZE,
        };
        let lens = canonical_tensor_lengths(cfg);
        let owned: Vec<Vec<f32>> = lens
            .iter()
            .enumerate()
            .map(|(t, &n)| {
                (0..n)
                    .map(|k| ((t * 97 + k * 13) % 1021) as f32 * 0.001 - 0.5)
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        let buf = serialize_mpnn_weights(
            cfg,
            MpnnModelKind::ProteinMpnn,
            &refs,
            "MIT License (packed bijection test)",
        )
        .expect("serialize");
        let view = buf.as_view().expect("view");

        // Verify 64-byte alignment of panels and exact element bijection for W_e (32x32) & W_out (21x32).
        let w_e = view.w_e();
        assert_eq!(w_e.panels.len(), 2 * 32);
        assert!(w_e.tail.is_empty());
        assert_eq!((w_e.panels.as_ptr() as usize) % PVMPNN_ALIGN, 0);
        for row in 0..32 {
            for col in 0..32 {
                assert_eq!(w_e.weight_at(row, col), owned[5][row * 32 + col]);
            }
        }

        let w_out = view.w_out();
        assert_eq!(w_out.panels.len(), 32);
        assert_eq!(w_out.tail.len(), 5 * 32);
        assert_eq!((w_out.panels.as_ptr() as usize) % PVMPNN_ALIGN, 0);
        assert_eq!((w_out.tail.as_ptr() as usize) % PVMPNN_ALIGN, 0);
        let w_out_src = &owned[owned.len() - 2];
        for row in 0..MPNN_VOCAB_SIZE {
            for col in 0..32 {
                assert_eq!(w_out.weight_at(row, col), w_out_src[row * 32 + col]);
            }
        }

        // Inject NaN into W_out's tail region (row 16, col 0 => elem_idx = 16 * 32 = 512) and re-sign CRC.
        let tail_offset = (w_out.tail.as_ptr() as usize) - (buf.as_bytes().as_ptr() as usize);
        let mut bad_tail = buf.clone();
        bad_tail.as_bytes_mut()[tail_offset..tail_offset + 4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        let new_crc = crc32c_castagnoli(&bad_tail.as_bytes()[64..]);
        let mut hdr: RawMpnnHeader = *bytemuck::from_bytes(&bad_tail.as_bytes()[..64]);
        hdr.crc32c = new_crc;
        hdr.header_crc32c = hdr.compute_header_crc32c();
        bad_tail.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        assert_eq!(
            bad_tail.as_view().unwrap_err(),
            MpnnFormatError::NonFiniteWeight {
                tensor_idx: owned.len() - 2,
                elem_idx: 16 * 32,
            }
        );
    }

    #[test]
    fn validated_proof_roundtrip_and_mutated_header_rejection() {
        let buf = build_tiny_buf();
        let proof = validate_mpnn_bytes(buf.as_bytes()).expect("validate proof");
        let full = MpnnWeightsView::from_bytes(buf.as_bytes()).expect("full view");
        let fast = MpnnWeightsView::from_validated_bytes(buf.as_bytes(), proof).expect("fast view");
        assert_eq!(fast.model_kind(), full.model_kind());
        assert_eq!(fast.config(), full.config());
        assert_eq!(fast.attribution(), full.attribution());
        assert_eq!(fast.w_s(), full.w_s());
        assert_eq!(fast.w_out().panels, full.w_out().panels);
        assert_eq!(fast.w_out().tail, full.w_out().tail);

        // Mutated 64B header keeping copied CRC fields MUST be rejected because
        // `from_validated_bytes` recomputes `header.compute_header_crc32c()`.
        let mut mutated_hdr = buf.clone();
        let mut hdr: RawMpnnHeader = *bytemuck::from_bytes(&mutated_hdr.as_bytes()[..64]);
        hdr.hidden_dim = 0; // copied header_crc32c & payload crc32c left untouched
        mutated_hdr.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        assert!(matches!(
            MpnnWeightsView::from_validated_bytes(mutated_hdr.as_bytes(), proof),
            Err(MpnnFormatError::Crc32cMismatch { .. })
        ));

        // Re-signed different buffer (SolubleMpnn instead of ProteinMpnn) MUST be rejected by proof mismatch.
        let mut resigned = buf.clone();
        let mut hdr2: RawMpnnHeader = *bytemuck::from_bytes(&resigned.as_bytes()[..64]);
        hdr2.model_kind = MpnnModelKind::SolubleMpnn as u8;
        hdr2.header_crc32c = hdr2.compute_header_crc32c();
        resigned.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr2));
        assert!(matches!(
            MpnnWeightsView::from_validated_bytes(resigned.as_bytes(), proof),
            Err(MpnnFormatError::Crc32cMismatch { .. })
        ));

        // Truncated buffer MUST be rejected by proof byte_len check.
        assert!(matches!(
            MpnnWeightsView::from_validated_bytes(&buf.as_bytes()[..64], proof),
            Err(MpnnFormatError::PayloadLengthMismatch { .. })
        ));
    }

    #[test]
    fn membrane_mpnn_roundtrip_fail_closed_and_companion_kind_guards() {
        let cfg = tiny_config();
        let mem_lens = canonical_tensor_lengths_for_kind(cfg, MpnnModelKind::MembraneMpnn);
        assert_eq!(mem_lens.len(), cfg.expected_tensor_count() + 5);
        let owned: Vec<Vec<f32>> = mem_lens
            .iter()
            .enumerate()
            .map(|(t, &n)| (0..n).map(|i| ((t + i) % 13) as f32 * 0.05 - 0.3).collect())
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        let mem_buf = serialize_mpnn_weights(
            cfg,
            MpnnModelKind::MembraneMpnn,
            &refs,
            "MIT License (membrane test)",
        )
        .expect("serialize membrane");
        let proof = validate_mpnn_bytes(mem_buf.as_bytes()).expect("validate membrane proof");
        let mem_view = MpnnWeightsView::from_validated_bytes(mem_buf.as_bytes(), proof)
            .expect("fast membrane view");
        assert_eq!(mem_view.model_kind(), MpnnModelKind::MembraneMpnn);
        let mn = mem_view.membrane_nodes().expect("membrane nodes present");
        assert_eq!(mn.node_embedding.out_dim, cfg.hidden_dim);
        assert_eq!(mn.node_embedding.in_dim, MEMBRANE_NUM_CLASSES);
        assert_eq!(mn.w_v.out_dim, cfg.hidden_dim);
        assert_eq!(mn.w_v.in_dim, cfg.hidden_dim);

        // Wrong tensor count (118 tensors passed for MembraneMpnn) fails closed.
        let prot_lens = canonical_tensor_lengths(cfg);
        let prot_owned: Vec<Vec<f32>> = prot_lens.iter().map(|&n| vec![0.01_f32; n]).collect();
        let prot_refs: Vec<&[f32]> = prot_owned.iter().map(Vec::as_slice).collect();
        assert!(matches!(
            serialize_mpnn_weights(cfg, MpnnModelKind::MembraneMpnn, &prot_refs, "MIT"),
            Err(MpnnFormatError::TensorCountMismatch { .. })
        ));

        // Flipping header model_kind of a ProteinMpnn sidecar to MembraneMpnn fails closed with TensorCountMismatch.
        let mut flipped = build_tiny_buf();
        let mut hdr: RawMpnnHeader = *bytemuck::from_bytes(&flipped.as_bytes()[..64]);
        hdr.model_kind = MpnnModelKind::MembraneMpnn as u8;
        hdr.header_crc32c = hdr.compute_header_crc32c();
        flipped.as_bytes_mut()[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        assert!(matches!(
            flipped.as_view(),
            Err(MpnnFormatError::TensorCountMismatch { .. })
        ));

        // Cross-kind and MembraneMpnn companion attachments fail closed.
        let prot_buf = build_tiny_buf();
        let prot_view = prot_buf.as_view().expect("prot view");
        assert_eq!(
            prot_view
                .clone()
                .with_companion(mem_view.clone())
                .unwrap_err(),
            MpnnInputError::IncompatibleCompanion
        );
        assert_eq!(
            mem_view.clone().with_companion(mem_view).unwrap_err(),
            MpnnInputError::IncompatibleCompanion
        );
    }
}
