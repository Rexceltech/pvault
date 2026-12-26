//! Canonical 64-Byte-Aligned `PVVL01` Binary VEP Landscape Wire Format
//! (`pvault_core::biophysics::pvvep::landscape_wire`, `RM-181`, `INV-PVVL-WIRE-64B-1`,
//! `INV-PVVL-EXACT-PARITY-2`).
//!
//! Designed `#![forbid(unsafe_code)]` and `wasm32`-clean so servers, Python SDK
//! (`pvault.tensors.VepLandscapeView`), CLI, and browser `wasm32` clients
//! share one canonical 64-byte-aligned, CRC32C-checksummed wire frame with exact `UnifiedMdi`
//! and `sqrt(w_i w_j)` Potts epistasis scoring parity.

#![forbid(unsafe_code)]

use super::format_v2::AlignedPvvepBuf;
use super::indel_scoring::{
    IndelSpan, IndelTransitionSimplex, RegisterShiftWindow, UnifiedMdiEvalBackend,
    UnifiedMdiPhys3dCtx, ascii_to_aa_u8, durbin_del_emit_log_odds_from_diffs_nats,
    log_softmax_20_f64, score_unified_mdi_dispatch,
};
use super::kernel_v2::Pvvep07TowerOutput;
use super::multiedit_gotoh::{
    SequenceEditDecomposition, decompose_sequence_edits, score_decomposed_sequence_edit_dispatch,
};
use super::pvvep08_fusion::{Pvvep08FusedOutput, sanitize_potts_temp};
use super::types::{
    IndelRegisterPolicy, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, PVVEP_ALIGN, PVVEP_MAX_K_NEIGHBORS,
    PVVEP07_MAX_HOPFIELD_RANK, PVVEP07_MAX_INDEL_REG_HALF_WIN, PVVEP07_MAX_MEMBERS,
    PVVEP07_NUM_INDEL_HMM_CHANNELS, UNKNOWN_OR_GAP_AA_U8,
};
use crate::epistasis::{Indel3dBundle, Pvvep08IndelPhysMode};
use crate::types::Residue;
use core::cmp::Ordering;
use core::fmt;
use std::collections::BTreeMap;

/// Exact 8-byte `PVVL01` wire format magic (`b"PVVL01\0\0"`).
pub const PVVL01_MAGIC: [u8; 8] = *b"PVVL01\0\0";
/// Current `PVVL` binary wire format version (`1`).
pub const PVVL01_VERSION: u32 = 1;
/// Exact `RawPvvlHeader` byte size (`256 B = 4 × 64 B` cache lines).
pub const PVVL01_HEADER_BYTES: usize = 256;
/// Exact number of reserved zero tail bytes in [`RawPvvlHeader`].
pub const PVVL01_HEADER_RESERVED_BYTES: usize = 39;
/// Maximum allowed concatenated Hopfield rank (`5 * 64 = 320`).
pub const PVVL01_MAX_HOPFIELD_RANK: usize = PVVEP07_MAX_MEMBERS * PVVEP07_MAX_HOPFIELD_RANK;
/// Number of `f32` channels per residue in the GNM dynamics slab (`[msf, fast_stiffness, mean_reff]`).
pub const PVVL01_GNM_CHANNELS: usize = 3;
/// Number of `f32` channels per residue in each tower indel slab (`4` HMM logits + `20` ins AA logits).
pub const PVVL01_INDEL_SLAB_FLOATS_PER_SITE: usize =
    PVVEP07_NUM_INDEL_HMM_CHANNELS + NUM_AA_CHANNELS;

/// Header flag bit 0: `Struct3dTowerV4` active (`struct3d_de_offset` present).
pub const PVVL_FLAG_HAS_STRUCT3D: u32 = 1 << 0;
/// Header flag bit 1: `EvoTowerV6` active (`evo_de_offset` present).
pub const PVVL_FLAG_HAS_EVO: u32 = 1 << 1;
/// Header flag bit 2: bounded GNM dynamics slab (`gnm_dynamics_offset`) present.
pub const PVVL_FLAG_HAS_GNM: u32 = 1 << 2;
/// Header flag bit 3: sparse fused `J_ij` coupling slabs (`coupling_{edges,matrices}_offset`) present.
pub const PVVL_FLAG_HAS_COUPLINGS: u32 = 1 << 3;
/// Header flag bit 4: pre-scaled global Hopfield slabs (`hopfield_{gamma,w}_offset`) present.
pub const PVVL_FLAG_HAS_HOPFIELD: u32 = 1 << 4;
/// Header flag bit 5: per-tower `UnifiedMdi` indel slabs (`indel_{s3d,evo}_offset`) present.
pub const PVVL_FLAG_HAS_INDEL_PARAMS: u32 = 1 << 5;
/// Header flag bit 6: sparse `J_ij` couplings were pruned (`num_couplings < total_active_couplings`).
pub const PVVL_FLAG_COUPLINGS_TRUNCATED: u32 = 1 << 6;
/// Header flag bit 7: source `EvoTowerV6` carried Hopfield modes that were omitted on wire
/// (strictly mutually exclusive with [`PVVL_FLAG_HAS_HOPFIELD`]).
pub const PVVL_FLAG_HOPFIELD_OMITTED: u32 = 1 << 7;
/// Bitmask of all 8 defined `PVVL01` header flags (`0xFF`; bits `8..31` must be `0`).
pub const PVVL_KNOWN_FLAGS_MASK: u32 = 0xFF;

/// Per-residue functional lock bitmask matching `PVVL01` `functional_lock_mask[i]` 1:1
/// (`INV-PVVEP05-LANDSCAPE-API-1`, consumed directly by Wave 3 `RM-179`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FunctionalLockBits(u8);

impl FunctionalLockBits {
    pub const EMPTY: Self = Self(0);
    pub const CATALYTIC_ACTIVE_SITE: Self = Self(1 << 0);
    pub const COFACTOR_METAL_CONTACT: Self = Self(1 << 1);
    pub const INTRACHAIN_DISULFIDE: Self = Self(1 << 2);
    pub const OLIGOMER_INTERFACE: Self = Self(1 << 3);
    pub const KNOWN_MASK: u8 = 0x0F;

    #[inline]
    pub const fn from_raw_checked(raw: u8) -> Result<Self, PvvlError> {
        if (raw & !Self::KNOWN_MASK) != 0 {
            Err(PvvlError::InvalidLockMask { raw })
        } else {
            Ok(Self(raw))
        }
    }

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_locked(self) -> bool {
        self.0 != 0
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

/// Closed 1-byte `PVVL01` active tower regime tag (`size_of::<Option<PvvlRegime>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PvvlRegime {
    Dual3dEvo = 1,
    EvoOnly = 2,
    Struct3dOnly = 3,
}

const _: () = assert!(core::mem::size_of::<PvvlRegime>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvvlRegime>>() == 1);

impl PvvlRegime {
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::Dual3dEvo),
            2 => Some(Self::EvoOnly),
            3 => Some(Self::Struct3dOnly),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Typed 8-bit `PVVL01` header flags (`INV-PVVL-WIRE-64B-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PvvlHeaderFlags(u32);

impl PvvlHeaderFlags {
    #[inline]
    pub const fn from_raw_checked(raw: u32) -> Result<Self, PvvlError> {
        if (raw & !PVVL_KNOWN_FLAGS_MASK) != 0 {
            return Err(PvvlError::UnsupportedFlags(raw));
        }
        let has_hop = (raw & PVVL_FLAG_HAS_HOPFIELD) != 0;
        let omit_hop = (raw & PVVL_FLAG_HOPFIELD_OMITTED) != 0;
        if has_hop && omit_hop {
            return Err(PvvlError::ConflictingHopfieldFlags(raw));
        }
        Ok(Self(raw))
    }

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn has_struct3d(self) -> bool {
        (self.0 & PVVL_FLAG_HAS_STRUCT3D) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_evo(self) -> bool {
        (self.0 & PVVL_FLAG_HAS_EVO) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_gnm(self) -> bool {
        (self.0 & PVVL_FLAG_HAS_GNM) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_couplings(self) -> bool {
        (self.0 & PVVL_FLAG_HAS_COUPLINGS) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_hopfield(self) -> bool {
        (self.0 & PVVL_FLAG_HAS_HOPFIELD) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_indel_params(self) -> bool {
        (self.0 & PVVL_FLAG_HAS_INDEL_PARAMS) != 0
    }

    #[inline]
    #[must_use]
    pub const fn couplings_truncated(self) -> bool {
        (self.0 & PVVL_FLAG_COUPLINGS_TRUNCATED) != 0
    }

    #[inline]
    #[must_use]
    pub const fn hopfield_omitted(self) -> bool {
        (self.0 & PVVL_FLAG_HOPFIELD_OMITTED) != 0
    }
}

/// Fail-closed error taxonomy for `PVVL01` encoding, validation, and indel scoring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PvvlError {
    BufferTooShort {
        actual: usize,
        min_required: usize,
    },
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u32),
    UnsupportedFlags(u32),
    ConflictingHopfieldFlags(u32),
    NonZeroReserved,
    HeaderCrcMismatch {
        expected: u32,
        actual: u32,
    },
    PayloadCrcMismatch {
        expected: u32,
        actual: u32,
    },
    InvalidDimensions(&'static str),
    InvalidScalar(&'static str),
    InvalidSectionLayout(&'static str),
    InvalidWtResidue {
        pos: usize,
        raw: u8,
    },
    InvalidLockMask {
        raw: u8,
    },
    NonFiniteFloat {
        section: &'static str,
        index: usize,
    },
    NonZeroWtDeltaE {
        pos: usize,
    },
    InvalidCouplingEdge {
        edge_idx: usize,
        reason: &'static str,
    },
    FrameExceedsMaxBytes {
        actual: usize,
        max_bytes: usize,
    },
    MissingIndelParams,
}

impl fmt::Display for PvvlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooShort {
                actual,
                min_required,
            } => write!(
                f,
                "PVVL01 buffer too short ({actual} B < {min_required} B required)"
            ),
            Self::InvalidMagic(m) => write!(f, "invalid PVVL01 magic {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported PVVL version {v} (expected 1)"),
            Self::UnsupportedFlags(fl) => write!(f, "unsupported PVVL01 header flags 0x{fl:08x}"),
            Self::ConflictingHopfieldFlags(fl) => write!(
                f,
                "PVVL01 flags 0x{fl:08x} set both HAS_HOPFIELD and HOPFIELD_OMITTED"
            ),
            Self::NonZeroReserved => write!(f, "PVVL01 reserved header tail bytes must be zero"),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "PVVL01 header CRC32C mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
            ),
            Self::PayloadCrcMismatch { expected, actual } => write!(
                f,
                "PVVL01 payload CRC32C mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
            ),
            Self::InvalidDimensions(msg) => write!(f, "invalid PVVL01 dimensions: {msg}"),
            Self::InvalidScalar(msg) => write!(f, "invalid PVVL01 scalar field: {msg}"),
            Self::InvalidSectionLayout(msg) => write!(f, "invalid PVVL01 section layout: {msg}"),
            Self::InvalidWtResidue { pos, raw } => {
                write!(f, "invalid PVVL01 wt_aa[{pos}] = {raw} (must be 0..=20)")
            }
            Self::InvalidLockMask { raw } => {
                write!(
                    f,
                    "invalid PVVL01 functional_lock_mask 0x{raw:02x} (bits 4..7 must be 0)"
                )
            }
            Self::NonFiniteFloat { section, index } => {
                write!(f, "non-finite float in PVVL01 section '{section}'[{index}]")
            }
            Self::NonZeroWtDeltaE { pos } => {
                write!(
                    f,
                    "PVVL01 fused_delta_e[{pos}][wt] must be 0.0 (tolerance 1e-6)"
                )
            }
            Self::InvalidCouplingEdge { edge_idx, reason } => {
                write!(f, "invalid PVVL01 coupling edge #{edge_idx}: {reason}")
            }
            Self::FrameExceedsMaxBytes { actual, max_bytes } => write!(
                f,
                "PVVL01 frame size ({actual} B) exceeds configured ceiling ({max_bytes} B)"
            ),
            Self::MissingIndelParams => write!(
                f,
                "PVVL01 frame omits UnifiedMdi indel parameter slabs (HAS_INDEL_PARAMS == 0)"
            ),
        }
    }
}

impl std::error::Error for PvvlError {}

/// Exact 256-byte (`4 × 64 B`) 64-byte-aligned `PVVL01` wire header (`INV-PVVL-WIRE-64B-1`).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvvlHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub seq_len: u32,
    pub window_start_1: u32,
    pub full_seq_len: u32,
    pub num_couplings: u32,
    pub hopfield_rank: u32,
    pub indel_reg_half_win: u32,
    pub sigma_fused_nats: f32,
    pub s3d_potts_temp: f32,
    pub evo_potts_temp: f32,
    pub regime_tag: u32,
    pub payload_crc32c: u32,
    pub header_crc32c: u32,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub fused_de_offset: u64,
    pub struct3d_de_offset: u64,
    pub evo_de_offset: u64,
    pub alpha_3d_offset: u64,
    pub beta_evo_offset: u64,
    pub c_3d_offset: u64,
    pub m_evo_offset: u64,
    pub wt_aa_offset: u64,
    pub lock_mask_offset: u64,
    pub gnm_dynamics_offset: u64,
    pub coupling_edges_offset: u64,
    pub coupling_matrices_offset: u64,
    pub hopfield_gamma_offset: u64,
    pub hopfield_w_offset: u64,
    pub indel_s3d_offset: u64,
    pub indel_evo_offset: u64,
    pub total_active_couplings: u32,
    pub fusion_indel_phys3d_alpha: f32,
    pub indel_phys_mode: u8,
    pub reserved: [u8; PVVL01_HEADER_RESERVED_BYTES],
}

const _: () = assert!(core::mem::size_of::<RawPvvlHeader>() == PVVL01_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawPvvlHeader>() == PVVEP_ALIGN);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, version) == 8);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, flags) == 12);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, seq_len) == 16);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, window_start_1) == 20);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, full_seq_len) == 24);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, num_couplings) == 28);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, hopfield_rank) == 32);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, indel_reg_half_win) == 36);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, sigma_fused_nats) == 40);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, s3d_potts_temp) == 44);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, evo_potts_temp) == 48);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, regime_tag) == 52);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, payload_crc32c) == 56);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, header_crc32c) == 60);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, payload_offset) == 64);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, payload_bytes) == 72);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, fused_de_offset) == 80);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, indel_evo_offset) == 200);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, total_active_couplings) == 208);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, fusion_indel_phys3d_alpha) == 212);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, indel_phys_mode) == 216);
const _: () = assert!(core::mem::offset_of!(RawPvvlHeader, reserved) == 217);

/// Compact 8-byte undirected fused coupling edge header stored sorted ascending by `(pos_i, pos_j)`
/// with `pos_i < pos_j < seq_len`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvvlCouplingEdge {
    pub pos_i: u16,
    pub pos_j: u16,
    pub frob_norm: f32,
}

const _: () = assert!(core::mem::size_of::<RawPvvlCouplingEdge>() == 8);
const _: () = assert!(core::mem::align_of::<RawPvvlCouplingEdge>() == 4);

/// Computes exact 252-byte `header_crc32c` over `header[0..60] || header[64..256]`.
#[inline]
#[must_use]
pub fn compute_pvvl01_header_crc32c(header_bytes: &[u8]) -> u32 {
    let prefix = crc32c::crc32c(&header_bytes[0..60]);
    crc32c::crc32c_append(prefix, &header_bytes[64..PVVL01_HEADER_BYTES])
}

/// Cohesive encoding options for [`encode_pvvl01`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PvvlEncodeOptions {
    /// Optional cap on retained undirected fused `J_ij` edges (`None` = lossless full graph).
    pub max_couplings: Option<usize>,
    /// Whether to embed pre-scaled global Hopfield factors when `evo.hopfield.is_some()`.
    pub include_hopfield: bool,
    /// Whether to embed per-tower `UnifiedMdi` indel HMM + insertion AA logits.
    pub include_indel_params: bool,
    /// Optional fail-closed ceiling on total encoded frame bytes (`None` = unbounded).
    pub max_frame_bytes: Option<usize>,
}

impl Default for PvvlEncodeOptions {
    fn default() -> Self {
        Self {
            max_couplings: None,
            include_hopfield: true,
            include_indel_params: true,
            max_frame_bytes: None,
        }
    }
}

/// Borrowed input bundle for [`encode_pvvl01`].
#[derive(Copy, Clone, Debug)]
pub struct PvvlEncodeSpec<'a> {
    pub fused: &'a Pvvep08FusedOutput,
    pub window_start_1: u32,
    pub full_seq_len: u32,
    /// Optional `[L]` `FunctionalLockBits` mask (`None` = all zeroes).
    pub functional_lock_mask: Option<&'a [u8]>,
    /// Optional `[L * 3]` interleaved `[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`.
    pub gnm_dynamics: Option<&'a [f32]>,
}

#[inline]
const fn align_up_64(n: usize) -> usize {
    (n + (PVVEP_ALIGN - 1)) & !(PVVEP_ALIGN - 1)
}

#[inline]
fn clean_f32(v: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "calibrated VEP log-odds energies in nats fit in f32 without overflow"
    )]
    let out = v as f32;
    if out.is_finite() {
        if out == 0.0 { 0.0 } else { out }
    } else {
        0.0
    }
}

#[inline]
fn accumulate_tower_j_eff(
    tower: &Pvvep07TowerOutput,
    site_weights: &[f32],
    potts_temp: f32,
    edges: &mut BTreeMap<(u16, u16), [f32; 400]>,
) {
    let l = tower.seq_len;
    let k = tower.k_neighbors;
    let inv_t = 1.0_f64 / sanitize_potts_temp(potts_temp);
    for i in 0..l {
        let wi_raw = site_weights.get(i).copied().unwrap_or(0.0);
        if !wi_raw.is_finite() || wi_raw <= 0.0 {
            continue;
        }
        let swi = f64::from(wi_raw).sqrt();
        let row_e = i * k;
        for s in 0..k {
            let g_e = row_e + s;
            if !tower.graph.edge_mask[g_e] {
                continue;
            }
            let j = tower.graph.nbr_idx[g_e] as usize;
            if j <= i || j >= l {
                continue;
            }
            let wj_raw = site_weights.get(j).copied().unwrap_or(0.0);
            if !wj_raw.is_finite() || wj_raw <= 0.0 {
                continue;
            }
            let scale = swi * f64::from(wj_raw).sqrt() * inv_t;
            let base = g_e * 400;
            let Some(src) = tower.j_ij.get(base..base + 400) else {
                continue;
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "i < j < MAX_VEP_SEQ_LEN (2048) fit losslessly in u16"
            )]
            let key = (i as u16, j as u16);
            let dst = edges.entry(key).or_insert([0.0_f32; 400]);
            for (d, &jv) in dst.iter_mut().zip(src) {
                if jv.is_finite() {
                    let updated = f64::from(*d) + scale * f64::from(jv);
                    *d = clean_f32(updated);
                }
            }
        }
    }
}

fn collect_fused_coupling_edges(
    fused: &Pvvep08FusedOutput,
    max_couplings: Option<usize>,
) -> (Vec<(RawPvvlCouplingEdge, [f32; 400])>, usize, bool) {
    let mut map: BTreeMap<(u16, u16), [f32; 400]> = BTreeMap::new();
    if let Some(s3d) = &fused.struct3d {
        accumulate_tower_j_eff(s3d, &fused.alpha_3d, fused.s3d_potts_temp, &mut map);
    }
    if let Some(evo) = &fused.evo {
        accumulate_tower_j_eff(evo, &fused.beta_evo, fused.evo_potts_temp, &mut map);
    }

    let mut all: Vec<(RawPvvlCouplingEdge, [f32; 400])> = Vec::with_capacity(map.len());
    for ((pos_i, pos_j), mat) in map {
        let mut sq = 0.0_f64;
        for &v in &mat {
            let vf = f64::from(v);
            sq = vf.mul_add(vf, sq);
        }
        let frob = clean_f32(sq.sqrt());
        if frob > 0.0 {
            all.push((
                RawPvvlCouplingEdge {
                    pos_i,
                    pos_j,
                    frob_norm: frob,
                },
                mat,
            ));
        }
    }
    let total_active = all.len();
    let Some(cap) = max_couplings else {
        return (all, total_active, false);
    };
    if cap >= total_active {
        return (all, total_active, false);
    }
    if cap == 0 {
        return (Vec::new(), total_active, total_active > 0);
    }
    all.sort_by(|(a, _), (b, _)| {
        b.frob_norm
            .total_cmp(&a.frob_norm)
            .then_with(|| a.pos_i.cmp(&b.pos_i))
            .then_with(|| a.pos_j.cmp(&b.pos_j))
    });
    all.truncate(cap);
    all.sort_by(|(a, _), (b, _)| a.pos_i.cmp(&b.pos_i).then_with(|| a.pos_j.cmp(&b.pos_j)));
    (all, total_active, true)
}

fn build_pass1_tower_delta_e(
    cond_raw: &[[f32; NUM_AA_CHANNELS]],
    wt_aa: &[u8],
    coverage: &[f32],
    potts_temp: f32,
) -> Vec<f32> {
    let l = cond_raw.len();
    let inv_t = 1.0_f64 / sanitize_potts_temp(potts_temp);
    let mut out = vec![0.0_f32; l * NUM_AA_CHANNELS];
    for i in 0..l {
        let cov = coverage.get(i).copied().unwrap_or(0.0);
        if !cov.is_finite() || cov <= 0.0 {
            continue;
        }
        let wt = usize::from(wt_aa.get(i).copied().unwrap_or(UNKNOWN_OR_GAP_AA_U8));
        if wt >= NUM_AA_CHANNELS {
            continue;
        }
        let wt_v = f64::from(cond_raw[i][wt]);
        if !wt_v.is_finite() {
            continue;
        }
        let row = &mut out[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
        for (a, dst) in row.iter_mut().enumerate() {
            if a == wt {
                *dst = 0.0;
            } else {
                *dst = clean_f32((f64::from(cond_raw[i][a]) - wt_v) * inv_t);
            }
        }
    }
    out
}

fn pack_tower_indel_slab(tower: &Pvvep07TowerOutput) -> Vec<f32> {
    let l = tower.seq_len;
    let mut out = Vec::with_capacity(l * PVVL01_INDEL_SLAB_FLOATS_PER_SITE);
    for row in &tower.indel_hmm_logits {
        for &v in row {
            out.push(if v.is_finite() { v } else { 0.0 });
        }
    }
    for row in &tower.ins_aa_logits {
        for &v in row {
            out.push(if v.is_finite() { v } else { 0.0 });
        }
    }
    out
}

fn write_f32_slab(dst: &mut [u8], offset: usize, vals: &[f32]) {
    let bytes: &[u8] = bytemuck::cast_slice(vals);
    dst[offset..offset + bytes.len()].copy_from_slice(bytes);
}

struct PlannedSectionOffsets {
    fused_de: u64,
    struct3d_de: u64,
    evo_de: u64,
    alpha_3d: u64,
    beta_evo: u64,
    c_3d: u64,
    m_evo: u64,
    wt_aa: u64,
    lock_mask: u64,
    gnm_dynamics: u64,
    coupling_edges: u64,
    coupling_matrices: u64,
    hopfield_gamma: u64,
    hopfield_w: u64,
    indel_s3d: u64,
    indel_evo: u64,
    total_bytes: usize,
}

fn plan_section_offsets(
    l: usize,
    flags: PvvlHeaderFlags,
    num_couplings: usize,
    hopfield_rank: usize,
) -> PlannedSectionOffsets {
    let mut cur = PVVL01_HEADER_BYTES;
    let mut alloc = |byte_len: usize| -> u64 {
        let off = cur as u64;
        cur = align_up_64(cur + byte_len);
        off
    };

    let fused_de = alloc(l * NUM_AA_CHANNELS * 4);
    let struct3d_de = if flags.has_struct3d() {
        alloc(l * NUM_AA_CHANNELS * 4)
    } else {
        0
    };
    let evo_de = if flags.has_evo() {
        alloc(l * NUM_AA_CHANNELS * 4)
    } else {
        0
    };
    let alpha_3d = alloc(l * 4);
    let beta_evo = alloc(l * 4);
    let c_3d = alloc(l * 4);
    let m_evo = alloc(l * 4);
    let wt_aa = alloc(l);
    let lock_mask = alloc(l);
    let gnm_dynamics = if flags.has_gnm() {
        alloc(l * PVVL01_GNM_CHANNELS * 4)
    } else {
        0
    };
    let (coupling_edges, coupling_matrices) = if flags.has_couplings() {
        (
            alloc(num_couplings * core::mem::size_of::<RawPvvlCouplingEdge>()),
            alloc(num_couplings * 400 * 4),
        )
    } else {
        (0, 0)
    };
    let (hopfield_gamma, hopfield_w) = if flags.has_hopfield() {
        (
            alloc(hopfield_rank * 4),
            alloc(l * NUM_AA_CHANNELS * hopfield_rank * 4),
        )
    } else {
        (0, 0)
    };
    let indel_s3d = if flags.has_indel_params() && flags.has_struct3d() {
        alloc(l * PVVL01_INDEL_SLAB_FLOATS_PER_SITE * 4)
    } else {
        0
    };
    let indel_evo = if flags.has_indel_params() && flags.has_evo() {
        alloc(l * PVVL01_INDEL_SLAB_FLOATS_PER_SITE * 4)
    } else {
        0
    };

    PlannedSectionOffsets {
        fused_de,
        struct3d_de,
        evo_de,
        alpha_3d,
        beta_evo,
        c_3d,
        m_evo,
        wt_aa,
        lock_mask,
        gnm_dynamics,
        coupling_edges,
        coupling_matrices,
        hopfield_gamma,
        hopfield_w,
        indel_s3d,
        indel_evo,
        total_bytes: cur,
    }
}

fn validate_encode_spec(spec: &PvvlEncodeSpec<'_>) -> Result<(usize, PvvlRegime), PvvlError> {
    let l = spec.fused.seq_len;
    if l == 0 || l > MAX_VEP_SEQ_LEN {
        return Err(PvvlError::InvalidDimensions(
            "seq_len must be in 1..=MAX_VEP_SEQ_LEN (2048)",
        ));
    }
    if spec.window_start_1 == 0 {
        return Err(PvvlError::InvalidDimensions("window_start_1 must be >= 1"));
    }
    let win_end = u64::from(spec.window_start_1) - 1 + (l as u64);
    if win_end > u64::from(spec.full_seq_len) {
        return Err(PvvlError::InvalidDimensions(
            "window_start_1 - 1 + seq_len exceeds full_seq_len",
        ));
    }
    if spec.fused.cached_wt_aa.len() != l
        || spec.fused.fused_single_de_nats.len() != l
        || spec.fused.alpha_3d.len() != l
        || spec.fused.beta_evo.len() != l
        || spec.fused.c_3d.len() != l
        || spec.fused.m_evo.len() != l
    {
        return Err(PvvlError::InvalidDimensions(
            "fused output per-residue arrays do not match seq_len",
        ));
    }
    if let Some(mask) = spec.functional_lock_mask {
        if mask.len() != l {
            return Err(PvvlError::InvalidDimensions(
                "functional_lock_mask length must equal seq_len",
            ));
        }
        for &b in mask {
            let _ = FunctionalLockBits::from_raw_checked(b)?;
        }
    }
    if let Some(gnm) = spec.gnm_dynamics {
        if gnm.len() != l * PVVL01_GNM_CHANNELS {
            return Err(PvvlError::InvalidDimensions(
                "gnm_dynamics length must equal seq_len * 3",
            ));
        }
        for (idx, &v) in gnm.iter().enumerate() {
            if !v.is_finite() {
                return Err(PvvlError::NonFiniteFloat {
                    section: "gnm_dynamics",
                    index: idx,
                });
            }
        }
    }
    let regime = match (spec.fused.struct3d.is_some(), spec.fused.evo.is_some()) {
        (true, true) => PvvlRegime::Dual3dEvo,
        (false, true) => PvvlRegime::EvoOnly,
        (true, false) => PvvlRegime::Struct3dOnly,
        (false, false) => {
            return Err(PvvlError::InvalidDimensions(
                "at least one of struct3d or evo tower must be present",
            ));
        }
    };
    Ok((l, regime))
}

fn write_pvvl_payload_sections(
    raw: &mut [u8],
    spec: &PvvlEncodeSpec<'_>,
    flags: PvvlHeaderFlags,
    layout: &PlannedSectionOffsets,
    edges: &[(RawPvvlCouplingEdge, [f32; 400])],
    hopfield_rank: usize,
) {
    let fused = spec.fused;
    let l = fused.seq_len;
    let mut fused_de = vec![0.0_f32; l * NUM_AA_CHANNELS];
    for i in 0..l {
        let wt = usize::from(fused.cached_wt_aa[i]);
        let dst = &mut fused_de[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
        for (a, slot) in dst.iter_mut().enumerate() {
            *slot = if a == wt {
                0.0
            } else {
                clean_f32(fused.fused_single_de_nats[i][a])
            };
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "section offsets fit in usize because total_bytes was allocated in usize"
    )]
    {
        write_f32_slab(raw, layout.fused_de as usize, &fused_de);
        if flags.has_struct3d()
            && let Some(cond_raw) = fused.struct3d_cond_raw.as_deref()
        {
            let s3d_de = build_pass1_tower_delta_e(
                cond_raw,
                &fused.cached_wt_aa,
                &fused.c_3d,
                fused.s3d_potts_temp,
            );
            write_f32_slab(raw, layout.struct3d_de as usize, &s3d_de);
        }
        if flags.has_evo()
            && let Some(cond_raw) = fused.evo_cond_raw.as_deref()
        {
            let evo_de = build_pass1_tower_delta_e(
                cond_raw,
                &fused.cached_wt_aa,
                &fused.m_evo,
                fused.evo_potts_temp,
            );
            write_f32_slab(raw, layout.evo_de as usize, &evo_de);
        }
        write_f32_slab(raw, layout.alpha_3d as usize, &fused.alpha_3d);
        write_f32_slab(raw, layout.beta_evo as usize, &fused.beta_evo);
        write_f32_slab(raw, layout.c_3d as usize, &fused.c_3d);
        write_f32_slab(raw, layout.m_evo as usize, &fused.m_evo);
        let wt_off = layout.wt_aa as usize;
        raw[wt_off..wt_off + l].copy_from_slice(&fused.cached_wt_aa);
        if let Some(mask) = spec.functional_lock_mask {
            let lock_off = layout.lock_mask as usize;
            raw[lock_off..lock_off + l].copy_from_slice(mask);
        }
        if let Some(gnm) = spec.gnm_dynamics {
            write_f32_slab(raw, layout.gnm_dynamics as usize, gnm);
        }
        if flags.has_couplings() {
            let e_off = layout.coupling_edges as usize;
            let m_off = layout.coupling_matrices as usize;
            let edge_stride = core::mem::size_of::<RawPvvlCouplingEdge>();
            let mat_stride = 400 * core::mem::size_of::<f32>();
            for (idx, (hdr, mat)) in edges.iter().enumerate() {
                let eo = e_off + idx * edge_stride;
                raw[eo..eo + edge_stride].copy_from_slice(bytemuck::bytes_of(hdr));
                let mo = m_off + idx * mat_stride;
                raw[mo..mo + mat_stride].copy_from_slice(bytemuck::cast_slice(mat));
            }
        }
        if flags.has_hopfield()
            && let Some(hop) = fused.evo.as_ref().and_then(|e| e.hopfield.as_ref())
        {
            write_pvvl_hopfield_slabs(raw, fused, hop, layout, hopfield_rank);
        }
        if flags.has_indel_params() {
            if let Some(s3d) = &fused.struct3d {
                let slab = pack_tower_indel_slab(s3d);
                write_f32_slab(raw, layout.indel_s3d as usize, &slab);
            }
            if let Some(evo) = &fused.evo {
                let slab = pack_tower_indel_slab(evo);
                write_f32_slab(raw, layout.indel_evo as usize, &slab);
            }
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "section offsets fit in usize because total_bytes was allocated in usize"
)]
fn write_pvvl_hopfield_slabs(
    raw: &mut [u8],
    fused: &Pvvep08FusedOutput,
    hop: &super::kernel_v2::HopfieldGlobalMode,
    layout: &PlannedSectionOffsets,
    hopfield_rank: usize,
) {
    let l = fused.seq_len;
    let inv_te = 1.0_f64 / sanitize_potts_temp(fused.evo_potts_temp);
    let gamma_scaled: Vec<f32> = hop
        .gamma_eff
        .iter()
        .map(|&g| clean_f32(f64::from(g) * inv_te))
        .collect();
    let mut w_scaled = vec![0.0_f32; l * NUM_AA_CHANNELS * hopfield_rank];
    let row_len = NUM_AA_CHANNELS * hopfield_rank;
    for (i, &bi) in fused.beta_evo.iter().enumerate().take(l) {
        let sw_i = if bi.is_finite() && bi > 0.0 {
            f64::from(bi).sqrt()
        } else {
            0.0
        };
        if sw_i == 0.0 {
            continue;
        }
        let row_base = i * row_len;
        for idx in 0..row_len {
            w_scaled[row_base + idx] = clean_f32(sw_i * f64::from(hop.w[row_base + idx]));
        }
    }
    write_f32_slab(raw, layout.hopfield_gamma as usize, &gamma_scaled);
    write_f32_slab(raw, layout.hopfield_w as usize, &w_scaled);
}

fn build_pvvl_header_flags(
    spec: &PvvlEncodeSpec<'_>,
    opts: PvvlEncodeOptions,
    edges_len: usize,
    couplings_truncated: bool,
    hopfield_rank: usize,
    hopfield_omitted: bool,
) -> Result<PvvlHeaderFlags, PvvlError> {
    let mut raw_flags = 0u32;
    if spec.fused.struct3d.is_some() {
        raw_flags |= PVVL_FLAG_HAS_STRUCT3D;
    }
    if spec.fused.evo.is_some() {
        raw_flags |= PVVL_FLAG_HAS_EVO;
    }
    if spec.gnm_dynamics.is_some() {
        raw_flags |= PVVL_FLAG_HAS_GNM;
    }
    if edges_len > 0 {
        raw_flags |= PVVL_FLAG_HAS_COUPLINGS;
    }
    if hopfield_rank > 0 {
        raw_flags |= PVVL_FLAG_HAS_HOPFIELD;
    }
    if opts.include_indel_params {
        raw_flags |= PVVL_FLAG_HAS_INDEL_PARAMS;
    }
    if couplings_truncated {
        raw_flags |= PVVL_FLAG_COUPLINGS_TRUNCATED;
    }
    if hopfield_omitted {
        raw_flags |= PVVL_FLAG_HOPFIELD_OMITTED;
    }
    PvvlHeaderFlags::from_raw_checked(raw_flags)
}

#[derive(Copy, Clone)]
struct PvvlHeaderMeta {
    regime: PvvlRegime,
    flags: PvvlHeaderFlags,
    num_couplings: usize,
    total_active_couplings: usize,
    hopfield_rank: usize,
    payload_crc32c: u32,
}

fn build_signed_pvvl_header(
    spec: &PvvlEncodeSpec<'_>,
    layout: &PlannedSectionOffsets,
    meta: PvvlHeaderMeta,
) -> Result<RawPvvlHeader, PvvlError> {
    let fused = spec.fused;
    let IndelRegisterPolicy::BoltzmannMarginalized { half_window, .. } = fused.indel_reg_policy;
    let sigma_f32 = clean_f32(fused.sigma_fused_nats());
    if !(sigma_f32.is_finite() && sigma_f32 > 0.0) {
        return Err(PvvlError::InvalidScalar("sigma_fused_nats must be > 0"));
    }
    let s3d_temp = if fused.struct3d.is_some() {
        clean_f32(sanitize_potts_temp(fused.s3d_potts_temp))
    } else {
        1.0
    };
    let evo_temp = if fused.evo.is_some() {
        clean_f32(sanitize_potts_temp(fused.evo_potts_temp))
    } else {
        1.0
    };
    let phys3d_alpha =
        if fused.fusion_indel_phys3d_alpha.is_finite() && fused.fusion_indel_phys3d_alpha >= 0.0 {
            fused.fusion_indel_phys3d_alpha
        } else {
            0.0
        };
    let indel_phys_mode = match fused.indel_phys_mode {
        Pvvep08IndelPhysMode::C1V721 => 0u8,
        Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos => 1u8,
    };

    #[expect(
        clippy::cast_possible_truncation,
        reason = "seq_len <= 2048, couplings <= 262144, hopfield_rank <= 320 all fit in u32"
    )]
    let mut header = RawPvvlHeader {
        magic: PVVL01_MAGIC,
        version: PVVL01_VERSION,
        flags: meta.flags.bits(),
        seq_len: fused.seq_len as u32,
        window_start_1: spec.window_start_1,
        full_seq_len: spec.full_seq_len,
        num_couplings: meta.num_couplings as u32,
        hopfield_rank: meta.hopfield_rank as u32,
        indel_reg_half_win: u32::from(half_window).min(PVVEP07_MAX_INDEL_REG_HALF_WIN as u32),
        sigma_fused_nats: sigma_f32,
        s3d_potts_temp: s3d_temp,
        evo_potts_temp: evo_temp,
        regime_tag: meta.regime.as_u32(),
        payload_crc32c: meta.payload_crc32c,
        header_crc32c: 0,
        payload_offset: PVVL01_HEADER_BYTES as u64,
        payload_bytes: (layout.total_bytes - PVVL01_HEADER_BYTES) as u64,
        fused_de_offset: layout.fused_de,
        struct3d_de_offset: layout.struct3d_de,
        evo_de_offset: layout.evo_de,
        alpha_3d_offset: layout.alpha_3d,
        beta_evo_offset: layout.beta_evo,
        c_3d_offset: layout.c_3d,
        m_evo_offset: layout.m_evo,
        wt_aa_offset: layout.wt_aa,
        lock_mask_offset: layout.lock_mask,
        gnm_dynamics_offset: layout.gnm_dynamics,
        coupling_edges_offset: layout.coupling_edges,
        coupling_matrices_offset: layout.coupling_matrices,
        hopfield_gamma_offset: layout.hopfield_gamma,
        hopfield_w_offset: layout.hopfield_w,
        indel_s3d_offset: layout.indel_s3d,
        indel_evo_offset: layout.indel_evo,
        total_active_couplings: meta.total_active_couplings as u32,
        fusion_indel_phys3d_alpha: phys3d_alpha,
        indel_phys_mode,
        reserved: [0u8; PVVL01_HEADER_RESERVED_BYTES],
    };
    header.header_crc32c = compute_pvvl01_header_crc32c(bytemuck::bytes_of(&header));
    Ok(header)
}

/// Encodes a [`Pvvep08FusedOutput`] + optional GNM dynamics and functional site lock mask into a
/// single contiguous 64-byte-aligned, CRC32C-checksummed `PVVL01` binary buffer (`INV-PVVL-WIRE-64B-1`).
pub fn encode_pvvl01(
    spec: &PvvlEncodeSpec<'_>,
    opts: PvvlEncodeOptions,
) -> Result<AlignedPvvepBuf, PvvlError> {
    let (l, regime) = validate_encode_spec(spec)?;
    let (edges, total_active_couplings, couplings_truncated) =
        collect_fused_coupling_edges(spec.fused, opts.max_couplings);
    if edges.len() > l * PVVEP_MAX_K_NEIGHBORS {
        return Err(PvvlError::InvalidDimensions(
            "num_couplings exceeds seq_len * PVVEP_MAX_K_NEIGHBORS",
        ));
    }

    let source_hopfield = spec.fused.evo.as_ref().and_then(|e| e.hopfield.as_ref());
    let (hopfield_rank, hopfield_omitted) = match source_hopfield {
        Some(hop) if hop.rank > 0 && opts.include_hopfield => {
            if hop.rank > PVVL01_MAX_HOPFIELD_RANK {
                return Err(PvvlError::InvalidDimensions(
                    "hopfield_rank exceeds PVVL01_MAX_HOPFIELD_RANK",
                ));
            }
            (hop.rank, false)
        }
        Some(hop) if hop.rank > 0 => (0, true),
        _ => (0, false),
    };

    let flags = build_pvvl_header_flags(
        spec,
        opts,
        edges.len(),
        couplings_truncated,
        hopfield_rank,
        hopfield_omitted,
    )?;
    let layout = plan_section_offsets(l, flags, edges.len(), hopfield_rank);
    if let Some(max_b) = opts.max_frame_bytes
        && layout.total_bytes > max_b
    {
        return Err(PvvlError::FrameExceedsMaxBytes {
            actual: layout.total_bytes,
            max_bytes: max_b,
        });
    }

    let mut buf = AlignedPvvepBuf::zeroed(layout.total_bytes);
    let raw = buf.as_bytes_mut();
    write_pvvl_payload_sections(raw, spec, flags, &layout, &edges, hopfield_rank);
    let payload_crc32c = crc32c::crc32c(&raw[PVVL01_HEADER_BYTES..]);
    let header = build_signed_pvvl_header(
        spec,
        &layout,
        PvvlHeaderMeta {
            regime,
            flags,
            num_couplings: edges.len(),
            total_active_couplings,
            hopfield_rank,
            payload_crc32c,
        },
    )?;
    raw[..PVVL01_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&header));
    Ok(buf)
}

/// Decomposed single- or multi-mutant score computed directly from a decoded `PVVL01` wire frame
/// (`INV-PVVL-EXACT-PARITY-2`).
///
/// Fused fields (`additive_nats`, `epistatic_nats`, `total_nats`) are exact calibrated `T = 1.0`
/// physical nats whenever `!couplings_truncated && !hopfield_omitted`. Single-tower fields
/// (`struct3d_additive_nats`, `evo_additive_nats`) are explicitly Pass-1 unattenuated additive
/// sums (exact for single mutants; omitting unweighted multi-mutant per-tower epistasis which is
/// fused into `J_eff_ij` on the wire).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PvvlDecomposedScore {
    pub additive_nats: f64,
    pub epistatic_nats: f64,
    pub total_nats: f64,
    pub struct3d_additive_nats: Option<f64>,
    pub evo_additive_nats: Option<f64>,
    pub couplings_truncated: bool,
    pub hopfield_omitted: bool,
}

#[inline]
fn read_f32_le(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_edge_le(bytes: &[u8], idx: usize) -> RawPvvlCouplingEdge {
    let off = idx * 8;
    let pos_i = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    let pos_j = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
    let frob_norm = f32::from_le_bytes([
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ]);
    RawPvvlCouplingEdge {
        pos_i,
        pos_j,
        frob_norm,
    }
}

fn validate_section_span(
    buf_len: usize,
    offset: u64,
    byte_len: usize,
    expected_present: bool,
    min_cursor: &mut usize,
    name: &'static str,
) -> Result<Option<(usize, usize)>, PvvlError> {
    if !expected_present {
        if offset != 0 {
            return Err(PvvlError::InvalidSectionLayout(name));
        }
        return Ok(None);
    }
    let off = usize::try_from(offset).map_err(|_| PvvlError::InvalidSectionLayout(name))?;
    if off < *min_cursor || !off.is_multiple_of(PVVEP_ALIGN) {
        return Err(PvvlError::InvalidSectionLayout(name));
    }
    let end = off
        .checked_add(byte_len)
        .ok_or(PvvlError::InvalidSectionLayout(name))?;
    if end > buf_len {
        return Err(PvvlError::InvalidSectionLayout(name));
    }
    *min_cursor = align_up_64(end);
    Ok(Some((off, end)))
}

fn validate_finite_f32_slab(
    bytes: &[u8],
    count: usize,
    section: &'static str,
) -> Result<(), PvvlError> {
    for idx in 0..count {
        if !read_f32_le(bytes, idx).is_finite() {
            return Err(PvvlError::NonFiniteFloat {
                section,
                index: idx,
            });
        }
    }
    Ok(())
}

/// Fail-closed zero-copy view over a validated `PVVL01` binary frame (`#![forbid(unsafe_code)]`,
/// `wasm32`-clean, `INV-PVVL-WIRE-64B-1`, `INV-PVVL-EXACT-PARITY-2`).
#[derive(Copy, Clone, Debug)]
pub struct PvvlLandscapeView<'a> {
    bytes: &'a [u8],
    header: RawPvvlHeader,
    flags: PvvlHeaderFlags,
    regime: PvvlRegime,
    indel_phys_mode: Pvvep08IndelPhysMode,
    fused_de: &'a [u8],
    struct3d_de: Option<&'a [u8]>,
    evo_de: Option<&'a [u8]>,
    alpha_3d: &'a [u8],
    beta_evo: &'a [u8],
    c_3d: &'a [u8],
    m_evo: &'a [u8],
    wt_aa: &'a [u8],
    lock_mask: &'a [u8],
    gnm_dynamics: Option<&'a [u8]>,
    coupling_edges: Option<&'a [u8]>,
    coupling_matrices: Option<&'a [u8]>,
    hopfield_gamma: Option<&'a [u8]>,
    hopfield_w: Option<&'a [u8]>,
    indel_s3d: Option<&'a [u8]>,
    indel_evo: Option<&'a [u8]>,
}

fn validate_pvvl_header_scalars(
    header: &RawPvvlHeader,
    flags: PvvlHeaderFlags,
) -> Result<(PvvlRegime, Pvvep08IndelPhysMode), PvvlError> {
    let regime = PvvlRegime::from_u32(header.regime_tag)
        .ok_or(PvvlError::InvalidScalar("regime_tag out of range"))?;
    let regime_matches = match regime {
        PvvlRegime::Dual3dEvo => flags.has_struct3d() && flags.has_evo(),
        PvvlRegime::EvoOnly => !flags.has_struct3d() && flags.has_evo(),
        PvvlRegime::Struct3dOnly => flags.has_struct3d() && !flags.has_evo(),
    };
    if !regime_matches {
        return Err(PvvlError::InvalidScalar(
            "regime_tag inconsistent with HAS_STRUCT3D / HAS_EVO flags",
        ));
    }
    let l = header.seq_len as usize;
    if l == 0 || l > MAX_VEP_SEQ_LEN {
        return Err(PvvlError::InvalidDimensions("seq_len out of 1..=2048"));
    }
    if header.window_start_1 == 0
        || u64::from(header.window_start_1) - 1 + (l as u64) > u64::from(header.full_seq_len)
    {
        return Err(PvvlError::InvalidDimensions(
            "window_start_1 / full_seq_len inconsistent with seq_len",
        ));
    }
    let e = header.num_couplings as usize;
    if (e > 0) != flags.has_couplings() || e > l * PVVEP_MAX_K_NEIGHBORS {
        return Err(PvvlError::InvalidDimensions(
            "num_couplings inconsistent with HAS_COUPLINGS or max graph degree",
        ));
    }
    if header.total_active_couplings < header.num_couplings {
        return Err(PvvlError::InvalidDimensions(
            "total_active_couplings < num_couplings",
        ));
    }
    if flags.couplings_truncated() != (header.num_couplings < header.total_active_couplings) {
        return Err(PvvlError::InvalidDimensions(
            "COUPLINGS_TRUNCATED flag inconsistent with num_couplings vs total_active_couplings",
        ));
    }
    let r = header.hopfield_rank as usize;
    if (r > 0) != flags.has_hopfield() || r > PVVL01_MAX_HOPFIELD_RANK {
        return Err(PvvlError::InvalidDimensions(
            "hopfield_rank inconsistent with HAS_HOPFIELD or rank cap",
        ));
    }
    if (header.indel_reg_half_win as usize) > PVVEP07_MAX_INDEL_REG_HALF_WIN {
        return Err(PvvlError::InvalidScalar(
            "indel_reg_half_win exceeds PVVEP07_MAX_INDEL_REG_HALF_WIN",
        ));
    }
    let valid_scalars = header.sigma_fused_nats.is_finite()
        && header.sigma_fused_nats > 0.0
        && header.s3d_potts_temp.is_finite()
        && header.s3d_potts_temp > 0.0
        && header.evo_potts_temp.is_finite()
        && header.evo_potts_temp > 0.0
        && header.fusion_indel_phys3d_alpha.is_finite()
        && header.fusion_indel_phys3d_alpha >= 0.0;
    if !valid_scalars {
        return Err(PvvlError::InvalidScalar(
            "sigma_fused_nats, potts temps, or fusion_indel_phys3d_alpha invalid",
        ));
    }
    let indel_phys_mode = match header.indel_phys_mode {
        0 => Pvvep08IndelPhysMode::C1V721,
        1 => Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
        _ => return Err(PvvlError::InvalidScalar("invalid indel_phys_mode tag")),
    };
    Ok((regime, indel_phys_mode))
}

fn validate_pvvl_header_fields(
    bytes: &[u8],
) -> Result<
    (
        RawPvvlHeader,
        PvvlHeaderFlags,
        PvvlRegime,
        Pvvep08IndelPhysMode,
    ),
    PvvlError,
> {
    if bytes.len() < PVVL01_HEADER_BYTES {
        return Err(PvvlError::BufferTooShort {
            actual: bytes.len(),
            min_required: PVVL01_HEADER_BYTES,
        });
    }
    let header: RawPvvlHeader = bytemuck::pod_read_unaligned(&bytes[..PVVL01_HEADER_BYTES]);
    if header.magic != PVVL01_MAGIC {
        return Err(PvvlError::InvalidMagic(header.magic));
    }
    if header.version != PVVL01_VERSION {
        return Err(PvvlError::UnsupportedVersion(header.version));
    }
    if header.reserved.iter().any(|&b| b != 0) {
        return Err(PvvlError::NonZeroReserved);
    }
    let expected_hcrc = compute_pvvl01_header_crc32c(&bytes[..PVVL01_HEADER_BYTES]);
    if header.header_crc32c != expected_hcrc {
        return Err(PvvlError::HeaderCrcMismatch {
            expected: expected_hcrc,
            actual: header.header_crc32c,
        });
    }
    let flags = PvvlHeaderFlags::from_raw_checked(header.flags)?;
    let (regime, indel_phys_mode) = validate_pvvl_header_scalars(&header, flags)?;
    if header.payload_offset != (PVVL01_HEADER_BYTES as u64)
        || !header.payload_bytes.is_multiple_of(PVVEP_ALIGN as u64)
    {
        return Err(PvvlError::InvalidSectionLayout(
            "payload_offset/payload_bytes alignment mismatch",
        ));
    }
    let expected_total = header
        .payload_offset
        .checked_add(header.payload_bytes)
        .ok_or(PvvlError::InvalidSectionLayout("payload size overflow"))?;
    if expected_total != (bytes.len() as u64) {
        return Err(PvvlError::BufferTooShort {
            actual: bytes.len(),
            min_required: usize::try_from(expected_total).unwrap_or(usize::MAX),
        });
    }
    let actual_pcrc = crc32c::crc32c(&bytes[PVVL01_HEADER_BYTES..]);
    if actual_pcrc != header.payload_crc32c {
        return Err(PvvlError::PayloadCrcMismatch {
            expected: header.payload_crc32c,
            actual: actual_pcrc,
        });
    }
    Ok((header, flags, regime, indel_phys_mode))
}

fn validate_couplings_and_wt(
    l: usize,
    e: usize,
    fused_de: &[u8],
    wt_aa: &[u8],
    lock_mask: &[u8],
    coupling_edges: Option<&[u8]>,
    coupling_matrices: Option<&[u8]>,
) -> Result<(), PvvlError> {
    validate_finite_f32_slab(fused_de, l * NUM_AA_CHANNELS, "fused_delta_e")?;
    for (pos, &aa) in wt_aa.iter().enumerate() {
        if aa > UNKNOWN_OR_GAP_AA_U8 {
            return Err(PvvlError::InvalidWtResidue { pos, raw: aa });
        }
        if usize::from(aa) < NUM_AA_CHANNELS {
            let wt_de = read_f32_le(fused_de, pos * NUM_AA_CHANNELS + usize::from(aa));
            if wt_de.abs() > 1.0e-6 {
                return Err(PvvlError::NonZeroWtDeltaE { pos });
            }
        }
    }
    for &b in lock_mask {
        let _ = FunctionalLockBits::from_raw_checked(b)?;
    }
    if let Some(edge_bytes) = coupling_edges {
        let mut prev: Option<(u16, u16)> = None;
        for idx in 0..e {
            let edge = read_edge_le(edge_bytes, idx);
            if edge.pos_i >= edge.pos_j || usize::from(edge.pos_j) >= l {
                return Err(PvvlError::InvalidCouplingEdge {
                    edge_idx: idx,
                    reason: "requires pos_i < pos_j < seq_len",
                });
            }
            if !edge.frob_norm.is_finite() || edge.frob_norm < 0.0 {
                return Err(PvvlError::InvalidCouplingEdge {
                    edge_idx: idx,
                    reason: "frob_norm must be finite and >= 0",
                });
            }
            let key = (edge.pos_i, edge.pos_j);
            if let Some(p) = prev
                && key <= p
            {
                return Err(PvvlError::InvalidCouplingEdge {
                    edge_idx: idx,
                    reason: "edges must be strictly ascending and unique by (pos_i, pos_j)",
                });
            }
            prev = Some(key);
        }
    }
    if let Some(mat_bytes) = coupling_matrices {
        validate_finite_f32_slab(mat_bytes, e * 400, "coupling_matrices")?;
    }
    Ok(())
}

struct ParsedPvvlSections<'a> {
    fused_de: &'a [u8],
    struct3d_de: Option<&'a [u8]>,
    evo_de: Option<&'a [u8]>,
    alpha_3d: &'a [u8],
    beta_evo: &'a [u8],
    c_3d: &'a [u8],
    m_evo: &'a [u8],
    wt_aa: &'a [u8],
    lock_mask: &'a [u8],
    gnm_dynamics: Option<&'a [u8]>,
    coupling_edges: Option<&'a [u8]>,
    coupling_matrices: Option<&'a [u8]>,
    hopfield_gamma: Option<&'a [u8]>,
    hopfield_w: Option<&'a [u8]>,
    indel_s3d: Option<&'a [u8]>,
    indel_evo: Option<&'a [u8]>,
}

struct PvvlSectionCursor<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> PvvlSectionCursor<'a> {
    fn req(&mut self, offset: u64, len: usize, name: &'static str) -> Result<&'a [u8], PvvlError> {
        let (s, e) =
            validate_section_span(self.bytes.len(), offset, len, true, &mut self.cursor, name)?
                .ok_or(PvvlError::InvalidSectionLayout(name))?;
        Ok(&self.bytes[s..e])
    }

    fn opt(
        &mut self,
        offset: u64,
        len: usize,
        present: bool,
        name: &'static str,
    ) -> Result<Option<&'a [u8]>, PvvlError> {
        Ok(validate_section_span(
            self.bytes.len(),
            offset,
            len,
            present,
            &mut self.cursor,
            name,
        )?
        .map(|(s, e)| &self.bytes[s..e]))
    }
}

fn slice_and_validate_pvvl_sections<'a>(
    bytes: &'a [u8],
    header: &RawPvvlHeader,
    flags: PvvlHeaderFlags,
) -> Result<ParsedPvvlSections<'a>, PvvlError> {
    let l = header.seq_len as usize;
    let e = header.num_couplings as usize;
    let r = header.hopfield_rank as usize;
    let indel_bytes = l * PVVL01_INDEL_SLAB_FLOATS_PER_SITE * 4;
    let mut cur = PvvlSectionCursor {
        bytes,
        cursor: PVVL01_HEADER_BYTES,
    };
    let sections = ParsedPvvlSections {
        fused_de: cur.req(header.fused_de_offset, l * 80, "fused_delta_e")?,
        struct3d_de: cur.opt(
            header.struct3d_de_offset,
            l * 80,
            flags.has_struct3d(),
            "struct3d_delta_e",
        )?,
        evo_de: cur.opt(header.evo_de_offset, l * 80, flags.has_evo(), "evo_delta_e")?,
        alpha_3d: cur.req(header.alpha_3d_offset, l * 4, "alpha_3d")?,
        beta_evo: cur.req(header.beta_evo_offset, l * 4, "beta_evo")?,
        c_3d: cur.req(header.c_3d_offset, l * 4, "c_3d")?,
        m_evo: cur.req(header.m_evo_offset, l * 4, "m_evo")?,
        wt_aa: cur.req(header.wt_aa_offset, l, "wt_aa")?,
        lock_mask: cur.req(header.lock_mask_offset, l, "functional_lock_mask")?,
        gnm_dynamics: cur.opt(
            header.gnm_dynamics_offset,
            l * PVVL01_GNM_CHANNELS * 4,
            flags.has_gnm(),
            "gnm_dynamics",
        )?,
        coupling_edges: cur.opt(
            header.coupling_edges_offset,
            e * 8,
            flags.has_couplings(),
            "coupling_edges",
        )?,
        coupling_matrices: cur.opt(
            header.coupling_matrices_offset,
            e * 1600,
            flags.has_couplings(),
            "coupling_matrices",
        )?,
        hopfield_gamma: cur.opt(
            header.hopfield_gamma_offset,
            r * 4,
            flags.has_hopfield(),
            "hopfield_gamma",
        )?,
        hopfield_w: cur.opt(
            header.hopfield_w_offset,
            l * 80 * r,
            flags.has_hopfield(),
            "hopfield_w",
        )?,
        indel_s3d: cur.opt(
            header.indel_s3d_offset,
            indel_bytes,
            flags.has_indel_params() && flags.has_struct3d(),
            "indel_s3d",
        )?,
        indel_evo: cur.opt(
            header.indel_evo_offset,
            indel_bytes,
            flags.has_indel_params() && flags.has_evo(),
            "indel_evo",
        )?,
    };
    if cur.cursor != bytes.len() {
        return Err(PvvlError::InvalidSectionLayout(
            "trailing bytes beyond final 64B-aligned section",
        ));
    }
    validate_pvvl_section_contents(l, e, r, &sections)?;
    Ok(sections)
}

fn validate_pvvl_section_contents(
    l: usize,
    e: usize,
    r: usize,
    s: &ParsedPvvlSections<'_>,
) -> Result<(), PvvlError> {
    validate_couplings_and_wt(
        l,
        e,
        s.fused_de,
        s.wt_aa,
        s.lock_mask,
        s.coupling_edges,
        s.coupling_matrices,
    )?;
    if let Some(sl) = s.struct3d_de {
        validate_finite_f32_slab(sl, l * NUM_AA_CHANNELS, "struct3d_delta_e")?;
    }
    if let Some(sl) = s.evo_de {
        validate_finite_f32_slab(sl, l * NUM_AA_CHANNELS, "evo_delta_e")?;
    }
    validate_finite_f32_slab(s.alpha_3d, l, "alpha_3d")?;
    validate_finite_f32_slab(s.beta_evo, l, "beta_evo")?;
    validate_finite_f32_slab(s.c_3d, l, "c_3d")?;
    validate_finite_f32_slab(s.m_evo, l, "m_evo")?;
    if let Some(sl) = s.gnm_dynamics {
        validate_finite_f32_slab(sl, l * PVVL01_GNM_CHANNELS, "gnm_dynamics")?;
    }
    if let Some(sl) = s.hopfield_gamma {
        validate_finite_f32_slab(sl, r, "hopfield_gamma")?;
    }
    if let Some(sl) = s.hopfield_w {
        validate_finite_f32_slab(sl, l * NUM_AA_CHANNELS * r, "hopfield_w")?;
    }
    if let Some(sl) = s.indel_s3d {
        validate_finite_f32_slab(sl, l * PVVL01_INDEL_SLAB_FLOATS_PER_SITE, "indel_s3d")?;
    }
    if let Some(sl) = s.indel_evo {
        validate_finite_f32_slab(sl, l * PVVL01_INDEL_SLAB_FLOATS_PER_SITE, "indel_evo")?;
    }
    Ok(())
}

impl<'a> PvvlLandscapeView<'a> {
    /// Fail-closed validation and zero-copy view construction over `bytes` (`INV-PVVL-WIRE-64B-1`).
    pub fn validate_and_view(bytes: &'a [u8]) -> Result<Self, PvvlError> {
        let (header, flags, regime, indel_phys_mode) = validate_pvvl_header_fields(bytes)?;
        let s = slice_and_validate_pvvl_sections(bytes, &header, flags)?;
        Ok(Self {
            bytes,
            header,
            flags,
            regime,
            indel_phys_mode,
            fused_de: s.fused_de,
            struct3d_de: s.struct3d_de,
            evo_de: s.evo_de,
            alpha_3d: s.alpha_3d,
            beta_evo: s.beta_evo,
            c_3d: s.c_3d,
            m_evo: s.m_evo,
            wt_aa: s.wt_aa,
            lock_mask: s.lock_mask,
            gnm_dynamics: s.gnm_dynamics,
            coupling_edges: s.coupling_edges,
            coupling_matrices: s.coupling_matrices,
            hopfield_gamma: s.hopfield_gamma,
            hopfield_w: s.hopfield_w,
            indel_s3d: s.indel_s3d,
            indel_evo: s.indel_evo,
        })
    }

    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &RawPvvlHeader {
        &self.header
    }

    #[inline]
    #[must_use]
    pub const fn flags(&self) -> PvvlHeaderFlags {
        self.flags
    }

    #[inline]
    #[must_use]
    pub const fn regime(&self) -> PvvlRegime {
        self.regime
    }

    #[inline]
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.header.seq_len as usize
    }

    #[inline]
    #[must_use]
    pub const fn num_couplings(&self) -> usize {
        self.header.num_couplings as usize
    }

    #[inline]
    #[must_use]
    pub const fn hopfield_rank(&self) -> usize {
        self.header.hopfield_rank as usize
    }

    #[inline]
    #[must_use]
    pub const fn wt_aa(&self) -> &'a [u8] {
        self.wt_aa
    }

    #[inline]
    #[must_use]
    pub const fn functional_lock_mask(&self) -> &'a [u8] {
        self.lock_mask
    }

    /// Zero-copy `&[f32]` view over `fused_delta_e` (`[L * 20]`) when the underlying buffer is
    /// 4-byte aligned (always `Some` for [`AlignedPvvepBuf`] and standard allocations).
    #[inline]
    #[must_use]
    pub fn fused_delta_e_aligned(&self) -> Option<&'a [f32]> {
        bytemuck::try_cast_slice(self.fused_de).ok()
    }

    /// Zero-copy `&[f32]` view over `struct3d_delta_e` (`[L * 20]`) when present and 4-byte aligned.
    #[inline]
    #[must_use]
    pub fn struct3d_delta_e_aligned(&self) -> Option<&'a [f32]> {
        self.struct3d_de
            .and_then(|s| bytemuck::try_cast_slice(s).ok())
    }

    /// Zero-copy `&[f32]` view over `evo_delta_e` (`[L * 20]`) when present and 4-byte aligned.
    #[inline]
    #[must_use]
    pub fn evo_delta_e_aligned(&self) -> Option<&'a [f32]> {
        self.evo_de.and_then(|s| bytemuck::try_cast_slice(s).ok())
    }

    /// Zero-copy `&[f32]` view over `gnm_dynamics` (`[L * 3]`) when present and 4-byte aligned.
    #[inline]
    #[must_use]
    pub fn gnm_dynamics_aligned(&self) -> Option<&'a [f32]> {
        self.gnm_dynamics
            .and_then(|s| bytemuck::try_cast_slice(s).ok())
    }

    #[inline]
    #[must_use]
    pub fn alpha_3d_at(&self, pos0: usize) -> f32 {
        read_f32_le(self.alpha_3d, pos0)
    }

    #[inline]
    #[must_use]
    pub fn beta_evo_at(&self, pos0: usize) -> f32 {
        read_f32_le(self.beta_evo, pos0)
    }

    #[inline]
    #[must_use]
    pub fn c_3d_at(&self, pos0: usize) -> f32 {
        read_f32_le(self.c_3d, pos0)
    }

    #[inline]
    #[must_use]
    pub fn m_evo_at(&self, pos0: usize) -> f32 {
        read_f32_le(self.m_evo, pos0)
    }

    #[inline]
    #[must_use]
    pub fn coupling_edge_at(&self, edge_idx: usize) -> Option<RawPvvlCouplingEdge> {
        let edges = self.coupling_edges?;
        (edge_idx < self.num_couplings()).then(|| read_edge_le(edges, edge_idx))
    }

    /// Binary-searches the sorted undirected coupling slab for `(pos_i, pos_j)` (`pos_i < pos_j`)
    /// in $O(\log E)$ time, returning the edge index into `coupling_matrices`.
    #[must_use]
    pub fn find_coupling_edge(&self, pos_i: u16, pos_j: u16) -> Option<usize> {
        let edges = self.coupling_edges?;
        let n = self.num_couplings();
        if n == 0 || pos_i >= pos_j {
            return None;
        }
        let target = (pos_i, pos_j);
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            let e = read_edge_le(edges, mid);
            match (e.pos_i, e.pos_j).cmp(&target) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// Returns the smallest edge index whose `pos_i >= target_i` in $O(\log E)$ time over the
    /// sorted `coupling_edges` slab (`INV-V83-EXACT-POTTS-MULTIEDIT-3`).
    #[must_use]
    fn lower_bound_coupling_row(&self, target_i: u16) -> usize {
        let Some(edges) = self.coupling_edges else {
            return 0;
        };
        let n = self.num_couplings();
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            let e = read_edge_le(edges, mid);
            if e.pos_i < target_i {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    #[inline]
    fn j_eff_entry(&self, edge_idx: usize, aa_i: usize, aa_j: usize) -> f64 {
        let Some(mats) = self.coupling_matrices else {
            return 0.0;
        };
        f64::from(read_f32_le(mats, edge_idx * 400 + aa_i * 20 + aa_j))
    }

    #[inline]
    fn j_eff_for_pair(&self, p: usize, a_p: usize, q: usize, a_q: usize) -> f64 {
        if p == q {
            return 0.0;
        }
        let (lo, a_lo, hi, a_hi) = if p < q {
            (p, a_p, q, a_q)
        } else {
            (q, a_q, p, a_p)
        };
        let (Ok(lo16), Ok(hi16)) = (u16::try_from(lo), u16::try_from(hi)) else {
            return 0.0;
        };
        self.find_coupling_edge(lo16, hi16)
            .map_or(0.0, |edge_idx| self.j_eff_entry(edge_idx, a_lo, a_hi))
    }

    /// Evaluates a single substitution `(pos0, alt_aa)` in calibrated `T = 1.0` physical nats.
    #[inline]
    #[must_use]
    pub fn score_single_nats(&self, pos0: usize, alt_aa: u8) -> Option<f64> {
        if pos0 >= self.seq_len() || usize::from(alt_aa) >= NUM_AA_CHANNELS {
            return None;
        }
        Some(f64::from(read_f32_le(
            self.fused_de,
            pos0 * NUM_AA_CHANNELS + usize::from(alt_aa),
        )))
    }

    fn dedup_valid_subs(&self, mutations: &[(usize, u8)]) -> Vec<(usize, u8)> {
        let l = self.seq_len();
        let mut dedup: Vec<(usize, u8)> = Vec::with_capacity(mutations.len());
        for &(pos, aa) in mutations {
            if pos >= l
                || usize::from(aa) >= NUM_AA_CHANNELS
                || usize::from(self.wt_aa[pos]) >= NUM_AA_CHANNELS
                || self.wt_aa[pos] == aa
            {
                continue;
            }
            if let Some(existing) = dedup.iter_mut().find(|(p, _)| *p == pos) {
                existing.1 = aa;
            } else {
                dedup.push((pos, aa));
            }
        }
        dedup
    }

    fn eval_mm_epistasis_nats(&self, dedup: &[(usize, u8)]) -> f64 {
        if dedup.len() < 2 {
            return 0.0;
        }
        let mut epi = 0.0_f64;
        for i in 0..dedup.len() {
            let (p, a_p_u8) = dedup[i];
            let a_p = usize::from(a_p_u8);
            let wt_p = usize::from(self.wt_aa[p]);
            for &(q, a_q_u8) in &dedup[i + 1..] {
                let a_q = usize::from(a_q_u8);
                let wt_q = usize::from(self.wt_aa[q]);
                let (lo, a_lo, w_lo, hi, a_hi, w_hi) = if p < q {
                    (p, a_p, wt_p, q, a_q, wt_q)
                } else {
                    (q, a_q, wt_q, p, a_p, wt_p)
                };
                if let (Ok(lo16), Ok(hi16)) = (u16::try_from(lo), u16::try_from(hi))
                    && let Some(edge_idx) = self.find_coupling_edge(lo16, hi16)
                {
                    epi += self.j_eff_entry(edge_idx, a_lo, a_hi)
                        - self.j_eff_entry(edge_idx, a_lo, w_hi)
                        - self.j_eff_entry(edge_idx, w_lo, a_hi)
                        + self.j_eff_entry(edge_idx, w_lo, w_hi);
                }
            }
        }
        if let (Some(g_bytes), Some(w_bytes)) = (self.hopfield_gamma, self.hopfield_w) {
            let r = self.hopfield_rank();
            let mut hop_epi = 0.0_f64;
            for m in 0..r {
                let mut sum_dw = 0.0_f64;
                let mut sum_dw_sq = 0.0_f64;
                for &(pos, alt_u8) in dedup {
                    let wt = usize::from(self.wt_aa[pos]);
                    let alt = usize::from(alt_u8);
                    let w_alt =
                        f64::from(read_f32_le(w_bytes, (pos * NUM_AA_CHANNELS + alt) * r + m));
                    let w_wt =
                        f64::from(read_f32_le(w_bytes, (pos * NUM_AA_CHANNELS + wt) * r + m));
                    let dw = w_alt - w_wt;
                    sum_dw += dw;
                    sum_dw_sq = dw.mul_add(dw, sum_dw_sq);
                }
                let gamma = f64::from(read_f32_le(g_bytes, m));
                hop_epi += gamma * (sum_dw * sum_dw - sum_dw_sq);
            }
            epi += 0.5_f64 * hop_epi;
        }
        epi
    }

    /// Evaluates single- or multi-mutant substitutions directly from this decoded `PVVL01` frame
    /// in calibrated `T = 1.0` physical nats (`INV-PVVL-EXACT-PARITY-2`).
    #[must_use]
    pub fn score_multi_mutant_decomposed_nats(
        &self,
        mutations: &[(usize, u8)],
    ) -> PvvlDecomposedScore {
        let dedup = self.dedup_valid_subs(mutations);
        let couplings_truncated = self.flags.couplings_truncated();
        let hopfield_omitted = self.flags.hopfield_omitted();
        if dedup.is_empty() {
            return PvvlDecomposedScore {
                additive_nats: 0.0,
                epistatic_nats: 0.0,
                total_nats: 0.0,
                struct3d_additive_nats: self.struct3d_de.map(|_| 0.0),
                evo_additive_nats: self.evo_de.map(|_| 0.0),
                couplings_truncated,
                hopfield_omitted,
            };
        }
        let mut additive_nats = 0.0_f64;
        for &(pos, aa) in &dedup {
            additive_nats += f64::from(read_f32_le(
                self.fused_de,
                pos * NUM_AA_CHANNELS + usize::from(aa),
            ));
        }
        let epistatic_nats = self.eval_mm_epistasis_nats(&dedup);

        let struct3d_additive_nats = self.struct3d_de.and_then(|s3d| {
            let mut sum = 0.0_f64;
            let mut any = false;
            for &(pos, aa) in &dedup {
                if self.c_3d_at(pos) > 0.0 {
                    sum += f64::from(read_f32_le(s3d, pos * NUM_AA_CHANNELS + usize::from(aa)));
                    any = true;
                }
            }
            any.then_some(sum)
        });
        let evo_additive_nats = self.evo_de.and_then(|evo| {
            let mut sum = 0.0_f64;
            let mut any = false;
            for &(pos, aa) in &dedup {
                if self.m_evo_at(pos) > 0.0 {
                    sum += f64::from(read_f32_le(evo, pos * NUM_AA_CHANNELS + usize::from(aa)));
                    any = true;
                }
            }
            any.then_some(sum)
        });

        PvvlDecomposedScore {
            additive_nats,
            epistatic_nats,
            total_nats: additive_nats + epistatic_nats,
            struct3d_additive_nats,
            evo_additive_nats,
            couplings_truncated,
            hopfield_omitted,
        }
    }

    /// Evaluates an indel, truncation, or replacement edit using the exact shared `UnifiedMdi`
    /// Durbin Forward `log_sum_exp` engine (neural-only, `phys3d = None`). Fails closed with
    /// [`PvvlError::MissingIndelParams`] whenever `del_len != ins_len` and `HAS_INDEL_PARAMS == 0`.
    pub fn score_indel_edit_span_nats(
        &self,
        del_span: (usize, usize),
        ins_ascii: &[u8],
    ) -> Result<f64, PvvlError> {
        self.score_indel_edit_span_nats_with_3d(del_span, ins_ascii, None)
    }

    /// Evaluates an indel, truncation, or replacement edit with optional 3D structural indel
    /// physics (`Indel3dBundle`), matching `score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d`
    /// within `f32` wire precision (`INV-PVVL-EXACT-PARITY-2`).
    pub fn score_indel_edit_span_nats_with_3d<'b>(
        &self,
        del_span: (usize, usize),
        ins_ascii: &[u8],
        phys3d: Option<(&'b [Residue], &'b Indel3dBundle<'b>)>,
    ) -> Result<f64, PvvlError> {
        let l = self.seq_len();
        let span = IndelSpan::new_clamped(del_span.0, del_span.1, l);
        let ins_len = ins_ascii.len();
        if span.is_empty() && (ins_len == 0 || span.start() == 0 || span.start() >= l) {
            return Ok(0.0);
        }
        if span.is_equal_length_replacement(ins_len) {
            let mut subs = Vec::with_capacity(ins_len);
            for (offset, &ch) in ins_ascii.iter().enumerate() {
                let pos = span.start() + offset;
                let alt = ascii_to_aa_u8(ch);
                if pos < l && usize::from(alt) < NUM_AA_CHANNELS && self.wt_aa[pos] != alt {
                    subs.push((pos, alt));
                }
            }
            return Ok(self.score_multi_mutant_decomposed_nats(&subs).total_nats);
        }
        if !self.flags.has_indel_params() {
            return Err(PvvlError::MissingIndelParams);
        }

        let c_3d_vec: Vec<f32> = if phys3d.is_some() {
            (0..l).map(|i| self.c_3d_at(i)).collect()
        } else {
            Vec::new()
        };
        let phys3d_ctx = phys3d.and_then(|(wt_residues, bundle)| {
            let alpha = f64::from(self.header.fusion_indel_phys3d_alpha);
            (alpha > 0.0 && alpha.is_finite() && wt_residues.len() == l).then_some(
                UnifiedMdiPhys3dCtx {
                    wt_residues,
                    bundle,
                    alpha_3d: &c_3d_vec,
                    alpha_phys3d: alpha,
                    mode: self.indel_phys_mode,
                },
            )
        });
        let backend = PvvlUnifiedMdiBackend {
            view: self,
            phys3d: phys3d_ctx,
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "validated indel_reg_half_win <= PVVEP07_MAX_INDEL_REG_HALF_WIN (16) fits in u8"
        )]
        let policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: self.header.indel_reg_half_win as u8,
            beta: 1.0,
        };
        let window = RegisterShiftWindow::from_policy_physical_nats(policy);
        Ok(score_unified_mdi_dispatch(
            &backend, self.wt_aa, span, ins_ascii, window,
        ))
    }

    /// Evaluates an arbitrary WT-to-mutant sequence edit (single or multi-edit substitutions,
    /// deletions, and insertions) from this decoded `PVVL01` frame in calibrated `T = 1.0`
    /// physical nats (neural-only, `phys3d = None`). Fails closed with
    /// [`PvvlError::MissingIndelParams`] whenever the decomposition contains `>= 1` indel and
    /// `HAS_INDEL_PARAMS == 0`.
    pub fn score_sequence_edit_nats(&self, mut_ascii: &[u8]) -> Result<f64, PvvlError> {
        self.score_sequence_edit_nats_with_3d(mut_ascii, None)
    }

    /// Evaluates an arbitrary WT-to-mutant sequence edit with optional 3D structural indel
    /// physics (`Indel3dBundle`), matching `score_pvvep08_sequence_edit_unified_mdi_nats_with_3d`
    /// within `f32` wire precision (`INV-PVVL-EXACT-PARITY-2`, `INV-V83-MULTIEDIT-GOTOH-1`).
    pub fn score_sequence_edit_nats_with_3d<'b>(
        &self,
        mut_ascii: &[u8],
        phys3d: Option<(&'b [Residue], &'b Indel3dBundle<'b>)>,
    ) -> Result<f64, PvvlError> {
        let l = self.seq_len();
        if l == 0 {
            return Ok(0.0);
        }
        let decomp = decompose_sequence_edits(self.wt_aa, mut_ascii);
        match &decomp {
            SequenceEditDecomposition::Identity => return Ok(0.0),
            SequenceEditDecomposition::SubstitutionsOnly { subs } => {
                return Ok(self.score_multi_mutant_decomposed_nats(subs).total_nats);
            }
            SequenceEditDecomposition::PureSingleIndel { span, ins_range } => {
                return self.score_indel_edit_span_nats_with_3d(
                    (span.start(), span.end()),
                    &mut_ascii[ins_range.0..ins_range.1],
                    phys3d,
                );
            }
            SequenceEditDecomposition::SingleIndelWithSubs { .. }
            | SequenceEditDecomposition::MultiEdit { .. }
            | SequenceEditDecomposition::BudgetFallback { .. } => {}
        }
        if !self.flags.has_indel_params() {
            return Err(PvvlError::MissingIndelParams);
        }

        let c_3d_vec: Vec<f32> = if phys3d.is_some() {
            (0..l).map(|i| self.c_3d_at(i)).collect()
        } else {
            Vec::new()
        };
        let phys3d_ctx = phys3d.and_then(|(wt_residues, bundle)| {
            let alpha = f64::from(self.header.fusion_indel_phys3d_alpha);
            (alpha > 0.0 && alpha.is_finite() && wt_residues.len() == l).then_some(
                UnifiedMdiPhys3dCtx {
                    wt_residues,
                    bundle,
                    alpha_3d: &c_3d_vec,
                    alpha_phys3d: alpha,
                    mode: self.indel_phys_mode,
                },
            )
        });
        let backend = PvvlUnifiedMdiBackend {
            view: self,
            phys3d: phys3d_ctx,
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "validated indel_reg_half_win <= PVVEP07_MAX_INDEL_REG_HALF_WIN (16) fits in u8"
        )]
        let policy = IndelRegisterPolicy::BoltzmannMarginalized {
            half_window: self.header.indel_reg_half_win as u8,
            beta: 1.0,
        };
        let window = RegisterShiftWindow::from_policy_physical_nats(policy);
        Ok(score_decomposed_sequence_edit_dispatch(
            &backend, self.wt_aa, mut_ascii, &decomp, window,
        ))
    }

    #[inline]
    fn tower_hmm_logits(slab: &[u8], pos0: usize) -> [f32; PVVEP07_NUM_INDEL_HMM_CHANNELS] {
        let base = pos0 * PVVEP07_NUM_INDEL_HMM_CHANNELS;
        core::array::from_fn(|k| read_f32_le(slab, base + k))
    }

    #[inline]
    fn tower_ins_logits(slab: &[u8], seq_len: usize, pos0: usize) -> [f32; NUM_AA_CHANNELS] {
        let base = seq_len * PVVEP07_NUM_INDEL_HMM_CHANNELS + pos0 * NUM_AA_CHANNELS;
        core::array::from_fn(|a| read_f32_le(slab, base + a))
    }
}

struct PvvlUnifiedMdiBackend<'a, 'b> {
    view: &'a PvvlLandscapeView<'a>,
    phys3d: Option<UnifiedMdiPhys3dCtx<'b>>,
}

impl PvvlUnifiedMdiBackend<'_, '_> {
    #[inline]
    fn has_neural_evidence(&self, lo: usize, hi: usize) -> bool {
        if lo >= hi {
            return false;
        }
        for i in lo..hi {
            if (self.view.flags.has_struct3d() && self.view.alpha_3d_at(i) != 0.0)
                || (self.view.flags.has_evo() && self.view.beta_evo_at(i) != 0.0)
            {
                return true;
            }
        }
        false
    }

    fn eval_tower_del_trans_nats(
        &self,
        slab: &[u8],
        weight_at: impl Fn(usize) -> f32,
        span: IndelSpan,
    ) -> f64 {
        let l = self.view.seq_len();
        let ds = span.start();
        let de = span.end().min(l);
        let mut trans = 0.0_f64;
        for i in ds..de {
            let w_i = f64::from(weight_at(i));
            if !w_i.is_finite() || w_i <= 0.0 {
                continue;
            }
            let simplex = IndelTransitionSimplex::from_raw_logits(
                PvvlLandscapeView::tower_hmm_logits(slab, i),
            );
            trans += w_i
                * if i == ds {
                    simplex.del_open_log_odds()
                } else {
                    simplex.del_extend_log_odds()
                };
        }
        if de < l {
            let w_e = f64::from(weight_at(de));
            if w_e.is_finite() && w_e > 0.0 {
                let simplex = IndelTransitionSimplex::from_raw_logits(
                    PvvlLandscapeView::tower_hmm_logits(slab, de),
                );
                trans += w_e * simplex.del_close_log_odds();
            }
        }
        trans
    }

    fn eval_tower_ins_nats<F>(
        &self,
        slab: &[u8],
        weight_at: impl Fn(usize) -> f32,
        span: IndelSpan,
        ins_len: usize,
        ins_aa_at: &F,
    ) -> f64
    where
        F: Fn(usize) -> u8,
    {
        let l = self.view.seq_len();
        if l == 0 || ins_len == 0 || span.start() == 0 || span.end() >= l {
            return 0.0;
        }
        let left = span.start() - 1;
        let right = span.end();
        let w_junc = f64::midpoint(f64::from(weight_at(left)), f64::from(weight_at(right)));
        if w_junc == 0.0 {
            return 0.0;
        }
        let simplex = IndelTransitionSimplex::from_raw_logits(PvvlLandscapeView::tower_hmm_logits(
            slab, left,
        ));
        let trans_ll = simplex.ins_span_log_odds(ins_len);
        let ins_logits = PvvlLandscapeView::tower_ins_logits(slab, l, left);
        let log_probs = log_softmax_20_f64(&ins_logits);
        let log_num_aa = (NUM_AA_CHANNELS as f64).ln();
        let mut emit_ll = 0.0_f64;
        for offset in 0..ins_len {
            let a = usize::from(ins_aa_at(offset));
            if a < NUM_AA_CHANNELS {
                emit_ll += log_probs[a] + log_num_aa;
            }
        }
        w_junc * (trans_ll + emit_ll)
    }

    fn eval_fused_del_span_nats(&self, span: IndelSpan) -> f64 {
        let l = self.view.seq_len();
        if l == 0 || span.is_empty() || span.start() >= l {
            return 0.0;
        }
        let ds = span.start();
        let de = span.end().min(l);
        let mut delta_trans = 0.0_f64;
        if let Some(s3d_slab) = self.view.indel_s3d {
            delta_trans +=
                self.eval_tower_del_trans_nats(s3d_slab, |i| self.view.alpha_3d_at(i), span);
        }
        if let Some(evo_slab) = self.view.indel_evo {
            delta_trans +=
                self.eval_tower_del_trans_nats(evo_slab, |i| self.view.beta_evo_at(i), span);
        }

        // Exact Durbin (1998) uniform-background deletion log-odds on fused PoE posterior
        // (`INV-V83-DURBIN-DEL-EMIT-1`): fused_de[i, a] = cond_fused[i, a] - cond_fused[i, wt_i].
        let mut emit_del_sum = 0.0_f64;
        for i in ds..de {
            let wt_i = usize::from(self.view.wt_aa[i]);
            if wt_i >= NUM_AA_CHANNELS {
                continue;
            }
            let active = (self.view.flags.has_struct3d() && self.view.alpha_3d_at(i) > 0.0)
                || (self.view.flags.has_evo() && self.view.beta_evo_at(i) > 0.0);
            if !active {
                continue;
            }
            let base = i * NUM_AA_CHANNELS;
            let diffs = core::array::from_fn(|a| {
                let v = f64::from(read_f32_le(self.view.fused_de, base + a));
                if a == wt_i && v.is_finite() {
                    0.0_f64
                } else {
                    v
                }
            });
            emit_del_sum += durbin_del_emit_log_odds_from_diffs_nats(&diffs);
        }

        // Internal undirected J_eff over i < j inside [ds..de): note undirected sum == 0.5 * directed sum!
        let mut internal_j_undir = 0.0_f64;
        for i in ds..de {
            let wt_i = usize::from(self.view.wt_aa[i]);
            if wt_i >= NUM_AA_CHANNELS {
                continue;
            }
            for j in (i + 1)..de {
                let wt_j = usize::from(self.view.wt_aa[j]);
                if wt_j >= NUM_AA_CHANNELS {
                    continue;
                }
                internal_j_undir += self.view.j_eff_for_pair(i, wt_i, j, wt_j);
            }
        }

        let mut hop_internal = 0.0_f64;
        if let (Some(g_bytes), Some(w_bytes)) = (self.view.hopfield_gamma, self.view.hopfield_w)
            && (de - ds) >= 2
        {
            let r = self.view.hopfield_rank();
            for m in 0..r {
                let mut sum_w = 0.0_f64;
                let mut sum_w_sq = 0.0_f64;
                for (i, &wt_u8) in self.view.wt_aa.iter().enumerate().take(de).skip(ds) {
                    let wt_i = usize::from(wt_u8);
                    if wt_i >= NUM_AA_CHANNELS {
                        continue;
                    }
                    let wv = f64::from(read_f32_le(w_bytes, (i * NUM_AA_CHANNELS + wt_i) * r + m));
                    sum_w += wv;
                    sum_w_sq = wv.mul_add(wv, sum_w_sq);
                }
                let gamma = f64::from(read_f32_le(g_bytes, m));
                hop_internal += 0.5_f64 * gamma * (sum_w * sum_w - sum_w_sq);
            }
        }

        delta_trans + emit_del_sum + internal_j_undir + hop_internal
    }

    fn eval_md_coupling_nats(&self, span: IndelSpan, subs: &[(usize, u8)]) -> f64 {
        let l = self.view.seq_len();
        let ds = span.start();
        let de = span.end().min(l);
        if ds >= de || subs.is_empty() {
            return 0.0;
        }
        let mut md_j = 0.0_f64;
        for &(pos_q, alt_q_u8) in subs {
            let wt_q = usize::from(self.view.wt_aa[pos_q]);
            let alt_q = usize::from(alt_q_u8);
            if wt_q >= NUM_AA_CHANNELS || alt_q >= NUM_AA_CHANNELS {
                continue;
            }
            for j in ds..de {
                let wt_j = usize::from(self.view.wt_aa[j]);
                if wt_j >= NUM_AA_CHANNELS {
                    continue;
                }
                md_j += self.view.j_eff_for_pair(pos_q, alt_q, j, wt_j)
                    - self.view.j_eff_for_pair(pos_q, wt_q, j, wt_j);
            }
        }
        let mut md_hop = 0.0_f64;
        if let (Some(g_bytes), Some(w_bytes)) = (self.view.hopfield_gamma, self.view.hopfield_w) {
            let r = self.view.hopfield_rank();
            for m in 0..r {
                let mut sum_dm = 0.0_f64;
                for &(pos_q, alt_q_u8) in subs {
                    let wt_q = usize::from(self.view.wt_aa[pos_q]);
                    let alt_q = usize::from(alt_q_u8);
                    if wt_q >= NUM_AA_CHANNELS || alt_q >= NUM_AA_CHANNELS {
                        continue;
                    }
                    let dw = f64::from(read_f32_le(
                        w_bytes,
                        (pos_q * NUM_AA_CHANNELS + alt_q) * r + m,
                    )) - f64::from(read_f32_le(
                        w_bytes,
                        (pos_q * NUM_AA_CHANNELS + wt_q) * r + m,
                    ));
                    sum_dm += dw;
                }
                if sum_dm == 0.0 {
                    continue;
                }
                let mut sum_d = 0.0_f64;
                for (j, &wt_u8) in self.view.wt_aa.iter().enumerate().take(de).skip(ds) {
                    let wt_j = usize::from(wt_u8);
                    if wt_j < NUM_AA_CHANNELS {
                        sum_d +=
                            f64::from(read_f32_le(w_bytes, (j * NUM_AA_CHANNELS + wt_j) * r + m));
                    }
                }
                let gamma = f64::from(read_f32_le(g_bytes, m));
                md_hop += gamma * sum_dm * sum_d;
            }
        }
        md_j + md_hop
    }

    /// Exact cross-deletion `D_a × D_b` (`a < b`) coupling restoration in $O(|D_{\text{eff}}|(\log E + K))$
    /// sparse time + $O(|D_{\text{eff}}| \cdot R)$ Hopfield time (`INV-V83-EXACT-POTTS-MULTIEDIT-3`).
    fn eval_cross_dd_nats(&self, del_spans: &[IndelSpan]) -> f64 {
        if del_spans.len() < 2 {
            return 0.0;
        }
        let l = self.view.seq_len();
        let mut cross_j = 0.0_f64;
        if let Some(edges) = self.view.coupling_edges {
            let n_edges = self.view.num_couplings();
            for (a, &span_a) in del_spans.iter().enumerate().take(del_spans.len() - 1) {
                let ds_a = span_a.start().min(l);
                let de_a = span_a.end().min(l);
                for i in ds_a..de_a {
                    let wt_i = usize::from(self.view.wt_aa[i]);
                    if wt_i >= NUM_AA_CHANNELS {
                        continue;
                    }
                    let Ok(i16) = u16::try_from(i) else {
                        continue;
                    };
                    let mut edge_idx = self.view.lower_bound_coupling_row(i16);
                    let mut b = a + 1;
                    while edge_idx < n_edges {
                        let e = read_edge_le(edges, edge_idx);
                        if e.pos_i != i16 {
                            break;
                        }
                        let j = usize::from(e.pos_j);
                        while b < del_spans.len() && del_spans[b].end() <= j {
                            b += 1;
                        }
                        if b >= del_spans.len() {
                            break;
                        }
                        if j >= del_spans[b].start() && j < l {
                            let wt_j = usize::from(self.view.wt_aa[j]);
                            if wt_j < NUM_AA_CHANNELS {
                                cross_j += self.view.j_eff_entry(edge_idx, wt_i, wt_j);
                            }
                        }
                        edge_idx += 1;
                    }
                }
            }
        }

        let mut cross_hop = 0.0_f64;
        if let (Some(g_bytes), Some(w_bytes)) = (self.view.hopfield_gamma, self.view.hopfield_w) {
            let r = self.view.hopfield_rank();
            for m in 0..r {
                let mut total_s = 0.0_f64;
                let mut sum_sq_s = 0.0_f64;
                for &span in del_spans {
                    let ds = span.start().min(l);
                    let de = span.end().min(l);
                    let mut span_s = 0.0_f64;
                    for (i, &wt_u8) in self.view.wt_aa.iter().enumerate().take(de).skip(ds) {
                        let wt_i = usize::from(wt_u8);
                        if wt_i < NUM_AA_CHANNELS {
                            span_s += f64::from(read_f32_le(
                                w_bytes,
                                (i * NUM_AA_CHANNELS + wt_i) * r + m,
                            ));
                        }
                    }
                    total_s += span_s;
                    sum_sq_s = span_s.mul_add(span_s, sum_sq_s);
                }
                let gamma = f64::from(read_f32_le(g_bytes, m));
                cross_hop += 0.5_f64 * gamma * (total_s * total_s - sum_sq_s);
            }
        }

        cross_j + cross_hop
    }
}

impl UnifiedMdiEvalBackend for PvvlUnifiedMdiBackend<'_, '_> {
    #[inline]
    fn has_span_evidence(&self, lo: usize, hi: usize) -> bool {
        if lo >= hi {
            return false;
        }
        if self.has_neural_evidence(lo, hi) {
            return true;
        }
        self.phys3d
            .is_some_and(|p3d| p3d.alpha_3d[lo..hi].iter().any(|&w| w != 0.0))
    }

    #[inline]
    fn has_any_sub_neural_evidence(&self, subs: &[(usize, u8)]) -> bool {
        subs.iter()
            .any(|&(pos, _)| self.has_neural_evidence(pos, pos + 1))
    }

    #[inline]
    fn eval_subs_nats(&self, subs: &[(usize, u8)]) -> f64 {
        if subs.is_empty() {
            return 0.0;
        }
        self.view
            .score_multi_mutant_decomposed_nats(subs)
            .total_nats
    }

    #[inline]
    fn eval_md_coupling_nats(&self, span: IndelSpan, subs: &[(usize, u8)]) -> f64 {
        Self::eval_md_coupling_nats(self, span, subs)
    }

    #[inline]
    fn eval_cross_dd_nats(&self, del_spans: &[IndelSpan]) -> f64 {
        Self::eval_cross_dd_nats(self, del_spans)
    }

    fn eval_del_and_subs_nats(&self, span: IndelSpan, subs: &[(usize, u8)]) -> f64 {
        let mut sc = self.eval_fused_del_span_nats(span);
        if !subs.is_empty() {
            let subs_total = self
                .view
                .score_multi_mutant_decomposed_nats(subs)
                .total_nats;
            let md = self.eval_md_coupling_nats(span, subs);
            sc += subs_total - md;
        }
        if let Some(p3d) = self.phys3d {
            sc += p3d.eval_span_nats(span, 0, |_| UNKNOWN_OR_GAP_AA_U8);
        }
        sc
    }

    fn eval_ins_and_subs_nats<F>(
        &self,
        prefix: usize,
        ins_len: usize,
        ins_aa_at: F,
        subs: &[(usize, u8)],
    ) -> f64
    where
        F: Fn(usize) -> u8,
    {
        let ins_span = IndelSpan::new_clamped(prefix, prefix, self.view.seq_len());
        let mut sc = 0.0_f64;
        if let Some(s3d_slab) = self.view.indel_s3d {
            sc += self.eval_tower_ins_nats(
                s3d_slab,
                |i| self.view.alpha_3d_at(i),
                ins_span,
                ins_len,
                &ins_aa_at,
            );
        }
        if let Some(evo_slab) = self.view.indel_evo {
            sc += self.eval_tower_ins_nats(
                evo_slab,
                |i| self.view.beta_evo_at(i),
                ins_span,
                ins_len,
                &ins_aa_at,
            );
        }
        if let Some(p3d) = self.phys3d {
            sc += p3d.eval_span_nats(ins_span, ins_len, ins_aa_at);
        }
        if !subs.is_empty() {
            sc += self
                .view
                .score_multi_mutant_decomposed_nats(subs)
                .total_nats;
        }
        sc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biophysics::pvvep::{
        NUM_PHYLO_SHELLS_V4, NUM_TIER_SCALAR_CHANNELS, Pvvep07EvoMsaInput, Pvvep07ProteinInput,
        Pvvep07Scratch, PvvepStruct3dInput, PvvepStructureModality, SyntheticPvvep08Spec,
        build_synthetic_pvvep08_buf, infer_pvvep08, score_pvvep08_indel_edit_span_unified_mdi_nats,
        score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d,
    };
    use crate::epistasis::{
        Indel3dAtomSite, Indel3dBundle, IndelSsClass, OptionalUnitQ8, SiteFusionReliability,
    };

    fn make_synthetic_dual_fused(seq_len: usize) -> (Pvvep08FusedOutput, Vec<Residue>) {
        let spec = SyntheticPvvep08Spec {
            evo_hopfield_rank: 4,
            fusion_indel_phys3d_alpha: 0.25,
            ..SyntheticPvvep08Spec::default()
        };
        let model_buf = build_synthetic_pvvep08_buf(spec);
        let view = model_buf.as_view().expect("valid synthetic PVVEP08");

        let wt_aa: Vec<u8> = (0..seq_len)
            .map(|i| u8::try_from((i * 7 + 3) % 20).expect("aa < 20"))
            .collect();
        let wt_res: Vec<Residue> = wt_aa
            .iter()
            .map(|&a| Residue::from_u8(a).expect("canonical residue"))
            .collect();

        // Synthetic smooth helical-ish backbone so Struct3dTowerV4 has valid 3D geometry.
        let mut coords = vec![0.0_f32; seq_len * 12];
        for i in 0..seq_len {
            let step = i as f32;
            let cx = step * 3.8;
            let cy = (step * 0.7).sin() * 2.5;
            let cz = (step * 0.7).cos() * 2.5;
            let base = i * 12;
            coords[base..base + 3].copy_from_slice(&[cx - 0.5, cy, cz]);
            coords[base + 3..base + 6].copy_from_slice(&[cx, cy, cz]);
            coords[base + 6..base + 9].copy_from_slice(&[cx + 0.5, cy + 0.3, cz]);
            coords[base + 9..base + 12].copy_from_slice(&[cx + 0.8, cy + 0.6, cz]);
        }
        let coord_mask = vec![true; seq_len];
        let dssp_3di = vec![0u8; seq_len];
        let hse = vec![0.5_f32; seq_len * 2];
        let plddt = vec![90.0_f32; seq_len];

        let mut shell0 = vec![10u8; seq_len * NUM_AA_CHANNELS];
        for i in 0..seq_len {
            shell0[i * NUM_AA_CHANNELS + usize::from(wt_aa[i])] = 65;
        }
        let has_msa_col = vec![true; seq_len];
        let tier_scalars = vec![0.25_f32; seq_len * NUM_TIER_SCALAR_CHANNELS];
        let input = Pvvep07ProteinInput {
            seq_len,
            crop_start: 0,
            orig_len: seq_len,
            struct_3d: Some(PvvepStruct3dInput {
                coord_n_ca_c_o: &coords,
                coord_mask: &coord_mask,
                dssp_3di_u8: Some(&dssp_3di),
                hse_up_down: Some(&hse),
                modality: PvvepStructureModality::AlphaFold,
                plddt: Some(&plddt),
                resolution_hundredths: 0,
            }),
            struct_3d_extra: None,
            evo_msa: Some(Pvvep07EvoMsaInput {
                shell_profiles_u8: [Some(&shell0), None, None, None, None],
                shell_log1p_neff: [4.5; NUM_PHYLO_SHELLS_V4],
                tier_neff: 80.0,
                has_msa_col: &has_msa_col,
                tier_scalars: Some(&tier_scalars),
                tkf91_indel_f16: None,
                evo_clade_jump_u8: None,
                evo_clade_depth_u8: None,
                boltz_loo_b4_f16: None,
                boltz_loo_b16_f16: None,
                e_ind_wtfree_f16: None,
                apc_mi: None,
                gauss_dca: None,
                gauss_dca_j_pairs: None,
                has_gauss_dca: false,
                prod_gemme_delta_e: None,
            }),
            regime_override: None,
        };
        let mut scratch = Pvvep07Scratch::default();
        let fused = infer_pvvep08(&view, &input, &wt_aa, &mut scratch).expect("infer PVVEP08");
        (fused, wt_res)
    }

    #[test]
    fn pvvl01_roundtrip_and_sub_multi_mutant_parity() {
        let (fused, _wt_res) = make_synthetic_dual_fused(28);
        let l = fused.seq_len;
        let mut lock_mask = vec![0u8; l];
        lock_mask[3] = FunctionalLockBits::CATALYTIC_ACTIVE_SITE.bits();
        lock_mask[10] = FunctionalLockBits::INTRACHAIN_DISULFIDE
            .union(FunctionalLockBits::OLIGOMER_INTERFACE)
            .bits();
        let gnm: Vec<f32> = (0..l * 3).map(|i| (i as f32) * 0.05).collect();

        let encoded = encode_pvvl01(
            &PvvlEncodeSpec {
                fused: &fused,
                window_start_1: 1,
                full_seq_len: u32::try_from(l).expect("u32"),
                functional_lock_mask: Some(&lock_mask),
                gnm_dynamics: Some(&gnm),
            },
            PvvlEncodeOptions::default(),
        )
        .expect("encode PVVL01");

        assert_eq!(encoded.as_bytes().len() % PVVEP_ALIGN, 0);
        let view = PvvlLandscapeView::validate_and_view(encoded.as_bytes()).expect("decode PVVL01");
        assert_eq!(view.regime(), PvvlRegime::Dual3dEvo);
        assert!(view.flags().has_struct3d());
        assert!(view.flags().has_evo());
        assert!(view.flags().has_gnm());
        assert!(view.flags().has_hopfield());
        assert!(!view.flags().hopfield_omitted());
        assert!(!view.flags().couplings_truncated());
        assert!(view.fused_delta_e_aligned().is_some());
        assert_eq!(view.functional_lock_mask(), lock_mask.as_slice());

        for pos in 0..l {
            for aa in 0..20u8 {
                let live = fused.fused_single_de_nats()[pos][usize::from(aa)];
                let wire = view.score_single_nats(pos, aa).expect("single score");
                assert!(
                    (live - wire).abs() <= 1e-4,
                    "single parity mismatch at ({pos}, {aa}): live={live}, wire={wire}"
                );
            }
        }

        for muts in [
            vec![
                (2usize, (fused.cached_wt_aa[2] + 1) % 20),
                (5, (fused.cached_wt_aa[5] + 3) % 20),
            ],
            vec![
                (1, (fused.cached_wt_aa[1] + 2) % 20),
                (7, (fused.cached_wt_aa[7] + 5) % 20),
                (14, (fused.cached_wt_aa[14] + 7) % 20),
                (22, (fused.cached_wt_aa[22] + 9) % 20),
            ],
        ] {
            let live_tot = fused.score_multi_mutant_nats(&fused.cached_wt_aa, &muts);
            let live_dec = fused.score_substitutions_decomposed(&fused.cached_wt_aa, &muts);
            let wire_dec = view.score_multi_mutant_decomposed_nats(&muts);
            assert!(!wire_dec.couplings_truncated);
            assert!(!wire_dec.hopfield_omitted);
            assert!(
                (live_tot - wire_dec.total_nats).abs() <= 1e-3,
                "multi-mutant total mismatch: live={live_tot}, wire={}",
                wire_dec.total_nats
            );
            assert!((live_dec.delta_e_indep_nats - wire_dec.additive_nats).abs() <= 1e-3);
            assert!((live_dec.delta_e_epistatic_nats - wire_dec.epistatic_nats).abs() <= 1e-3);
        }
    }

    #[test]
    fn pvvl01_unified_mdi_indel_and_3d_parity() {
        let (fused, wt_res) = make_synthetic_dual_fused(28);
        let l = fused.seq_len;
        let encoded = encode_pvvl01(
            &PvvlEncodeSpec {
                fused: &fused,
                window_start_1: 1,
                full_seq_len: u32::try_from(l).expect("u32"),
                functional_lock_mask: None,
                gnm_dynamics: None,
            },
            PvvlEncodeOptions::default(),
        )
        .expect("encode PVVL01");
        let view = PvvlLandscapeView::validate_and_view(encoded.as_bytes()).expect("decode PVVL01");

        for (span, ins) in [
            ((6, 9), &b""[..]),
            ((12, 12), &b"GSG"[..]),
            ((2, 2), &b"AA"[..]),
            ((20, l), &b""[..]),
            ((8, 12), &b"VK"[..]),
            ((10, 12), &b"GSVK"[..]),
            ((5, 7), &b"AW"[..]),
        ] {
            let live = score_pvvep08_indel_edit_span_unified_mdi_nats(
                &fused,
                &fused.cached_wt_aa,
                span,
                ins,
            );
            let wire = view
                .score_indel_edit_span_nats(span, ins)
                .expect("indel parity");
            assert!(
                (live - wire).abs() <= 1e-3,
                "UnifiedMdi parity mismatch for {span:?}/{ins:?}: live={live}, wire={wire}"
            );
        }

        let atom_sites: Vec<Indel3dAtomSite> = (0..l)
            .map(|i| Indel3dAtomSite {
                ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
                chain_seg_id: 0,
                reliability: SiteFusionReliability::NEUTRAL,
                ss_class: IndelSsClass::HelixInterior,
                struct3d_info_unit: OptionalUnitQ8::NONE,
            })
            .collect();
        let wt_to_atom: Vec<Option<usize>> = (0..l).map(Some).collect();
        let bundle = Indel3dBundle {
            sites: &atom_sites,
            wt_to_atom: &wt_to_atom,
        };
        let live_3d = score_pvvep08_indel_edit_span_unified_mdi_nats_with_3d(
            &fused,
            &fused.cached_wt_aa,
            (8, 11),
            b"",
            Some((&wt_res, &bundle)),
        );
        let wire_3d = view
            .score_indel_edit_span_nats_with_3d((8, 11), b"", Some((&wt_res, &bundle)))
            .expect("3d indel parity");
        assert!(
            (live_3d - wire_3d).abs() <= 1e-3,
            "3D-backed UnifiedMdi parity mismatch: live={live_3d}, wire={wire_3d}"
        );
    }

    #[test]
    fn pvvl01_provenance_flags_and_fail_closed_corruption_rejection() {
        let (fused, _) = make_synthetic_dual_fused(20);
        let l = fused.seq_len;

        // Truncated couplings + omitted Hopfield + omitted indel slabs.
        let pruned = encode_pvvl01(
            &PvvlEncodeSpec {
                fused: &fused,
                window_start_1: 1,
                full_seq_len: u32::try_from(l).expect("u32"),
                functional_lock_mask: None,
                gnm_dynamics: None,
            },
            PvvlEncodeOptions {
                max_couplings: Some(2),
                include_hopfield: false,
                include_indel_params: false,
                max_frame_bytes: None,
            },
        )
        .expect("encode pruned PVVL01");
        let view = PvvlLandscapeView::validate_and_view(pruned.as_bytes()).expect("decode pruned");
        assert!(view.flags().couplings_truncated());
        assert!(view.flags().hopfield_omitted());
        assert!(!view.flags().has_hopfield());
        assert!(!view.flags().has_indel_params());
        assert_eq!(view.num_couplings(), 2);
        assert!(view.header().total_active_couplings > 2);
        assert!(matches!(
            view.score_indel_edit_span_nats((4, 6), b""),
            Err(PvvlError::MissingIndelParams)
        ));
        // Equal-length replacements still work without indel slabs.
        assert!(view.score_indel_edit_span_nats((4, 5), b"A").is_ok());

        // Adversarial corruptions:
        // 1. Bad magic
        let mut bad = pruned.as_bytes().to_vec();
        bad[0] = b'X';
        assert!(matches!(
            PvvlLandscapeView::validate_and_view(&bad),
            Err(PvvlError::InvalidMagic(_))
        ));

        // 2. Payload bit flip trips payload CRC32C
        let mut bad_payload = pruned.as_bytes().to_vec();
        bad_payload[PVVL01_HEADER_BYTES] ^= 0x01;
        assert!(matches!(
            PvvlLandscapeView::validate_and_view(&bad_payload),
            Err(PvvlError::PayloadCrcMismatch { .. })
        ));

        // 3. Header bit flip trips header CRC32C
        let mut bad_hdr = pruned.as_bytes().to_vec();
        bad_hdr[12] ^= 0x01;
        assert!(matches!(
            PvvlLandscapeView::validate_and_view(&bad_hdr),
            Err(PvvlError::HeaderCrcMismatch { .. })
        ));

        // 4. Conflicting HAS_HOPFIELD | HOPFIELD_OMITTED with recomputed header CRC
        let mut bad_flags = pruned.as_bytes().to_vec();
        let mut hdr: RawPvvlHeader =
            bytemuck::pod_read_unaligned(&bad_flags[..PVVL01_HEADER_BYTES]);
        hdr.flags |= PVVL_FLAG_HAS_HOPFIELD | PVVL_FLAG_HOPFIELD_OMITTED;
        hdr.header_crc32c = compute_pvvl01_header_crc32c(bytemuck::bytes_of(&hdr));
        bad_flags[..PVVL01_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&hdr));
        assert!(matches!(
            PvvlLandscapeView::validate_and_view(&bad_flags),
            Err(PvvlError::ConflictingHopfieldFlags(_))
        ));

        // 5. Non-zero reserved byte
        let mut bad_res = pruned.as_bytes().to_vec();
        bad_res[PVVL01_HEADER_BYTES - 1] = 1;
        assert!(matches!(
            PvvlLandscapeView::validate_and_view(&bad_res),
            Err(PvvlError::NonZeroReserved)
        ));

        // 6. Truncated buffer
        assert!(matches!(
            PvvlLandscapeView::validate_and_view(&pruned.as_bytes()[..64]),
            Err(PvvlError::BufferTooShort { .. })
        ));
    }

    #[test]
    fn pvvl01_multiedit_gotoh_parity_with_and_without_3d() {
        use super::super::score_pvvep08_sequence_edit_unified_mdi_nats_with_3d;

        let l = 48usize;
        let (fused, wt_res) = make_synthetic_dual_fused(l);
        let wt_aa = fused.cached_wt_aa.clone();
        let wt_ascii: Vec<u8> = wt_aa
            .iter()
            .map(|&a| b"ACDEFGHIKLMNPQRSTVWY"[usize::from(a)])
            .collect();
        let frame = encode_pvvl01(
            &PvvlEncodeSpec {
                fused: &fused,
                window_start_1: 1,
                full_seq_len: u32::try_from(l).expect("u32"),
                functional_lock_mask: None,
                gnm_dynamics: None,
            },
            PvvlEncodeOptions::default(),
        )
        .expect("encode pvvl01");
        let pvvl = PvvlLandscapeView::validate_and_view(frame.as_bytes()).expect("decode pvvl01");

        let sites: Vec<Indel3dAtomSite> = (0..l)
            .map(|i| Indel3dAtomSite {
                ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
                chain_seg_id: 0,
                reliability: SiteFusionReliability::NEUTRAL,
                ss_class: IndelSsClass::HelixInterior,
                struct3d_info_unit: OptionalUnitQ8::NONE,
            })
            .collect();
        let wt_to_atom: Vec<Option<usize>> = (0..l).map(Some).collect();
        let bundle = Indel3dBundle {
            sites: &sites,
            wt_to_atom: &wt_to_atom,
        };

        let alt = |ch: u8| if ch == b'W' { b'A' } else { b'W' };
        let mut tsubo = wt_ascii[1..22].to_vec();
        tsubo.push(b'G');
        tsubo.extend_from_slice(&wt_ascii[22..]);

        let mut two_del_sub = wt_ascii[..4].to_vec();
        two_del_sub.push(alt(wt_ascii[4]));
        two_del_sub.extend_from_slice(&wt_ascii[5..10]);
        two_del_sub.extend_from_slice(&wt_ascii[12..28]);
        two_del_sub.extend_from_slice(&wt_ascii[31..]);

        let mut capsd = wt_ascii[..6].to_vec();
        capsd.push(alt(wt_ascii[6]));
        capsd.extend_from_slice(&wt_ascii[7..12]);
        capsd.push(alt(wt_ascii[12]));
        capsd.extend_from_slice(&wt_ascii[13..18]);
        capsd.extend_from_slice(&wt_ascii[20..30]);
        capsd.extend_from_slice(b"KW");
        capsd.extend_from_slice(&wt_ascii[30..]);

        for mseq in [&tsubo, &two_del_sub, &capsd] {
            let live_0 =
                score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(&fused, &wt_aa, mseq, None);
            let wire_0 = pvvl.score_sequence_edit_nats(mseq).expect("wire 0");
            assert!(
                (live_0 - wire_0).abs() < 1e-4,
                "live={live_0} wire={wire_0}"
            );
            let live_3d = score_pvvep08_sequence_edit_unified_mdi_nats_with_3d(
                &fused,
                &wt_aa,
                mseq,
                Some((&wt_res, &bundle)),
            );
            let wire_3d = pvvl
                .score_sequence_edit_nats_with_3d(mseq, Some((&wt_res, &bundle)))
                .expect("wire 3d");
            assert!(
                (live_3d - wire_3d).abs() < 1e-4,
                "live_3d={live_3d} wire_3d={wire_3d}"
            );
        }
    }

    #[test]
    fn pvvl01_multiedit_gotoh_fail_closed_when_missing_indel_params() {
        let l = 48usize;
        let (fused, _) = make_synthetic_dual_fused(l);
        let wt_ascii: Vec<u8> = fused
            .cached_wt_aa
            .iter()
            .map(|&a| b"ACDEFGHIKLMNPQRSTVWY"[usize::from(a)])
            .collect();
        let no_indel = encode_pvvl01(
            &PvvlEncodeSpec {
                fused: &fused,
                window_start_1: 1,
                full_seq_len: u32::try_from(l).expect("u32"),
                functional_lock_mask: None,
                gnm_dynamics: None,
            },
            PvvlEncodeOptions {
                include_indel_params: false,
                ..PvvlEncodeOptions::default()
            },
        )
        .expect("encode no indel");
        let pvvl = PvvlLandscapeView::validate_and_view(no_indel.as_bytes()).expect("view");
        assert_eq!(pvvl.score_sequence_edit_nats(&wt_ascii).expect("id"), 0.0);
        let mut one_sub = wt_ascii.clone();
        one_sub[10] = if wt_ascii[10] == b'W' { b'A' } else { b'W' };
        assert!(pvvl.score_sequence_edit_nats(&one_sub).is_ok());
        let mut tsubo = wt_ascii[1..22].to_vec();
        tsubo.push(b'G');
        tsubo.extend_from_slice(&wt_ascii[22..]);
        assert!(matches!(
            pvvl.score_sequence_edit_nats(&tsubo),
            Err(PvvlError::MissingIndelParams)
        ));
    }
}
