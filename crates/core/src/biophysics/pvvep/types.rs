//! Domain ADTs, Wire Constants, Error Taxonomy, and Canonical IEEE-754 `f16` / Simplex Helpers
//! (`pvault_core::biophysics::pvvep::types`, `INV-VEP-RUST-WIRE-1`).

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

/// Computes exact edge input width for `(num_rbf, max_rel_pos)` matching `constants.py::compute_vep_edge_in_dim`.
#[inline]
#[must_use]
pub const fn compute_vep_edge_in_dim(num_rbf: usize, max_rel_pos: usize) -> usize {
    VEP_NUM_PAIR_ATOMS * num_rbf + VEP_SE3_EDGE_DIM + (2 * max_rel_pos + 1) + VEP_EDGE_SCALAR_DIM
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
                write!(f, "PVVEP01 unsupported ensemble_combine_mode {m}")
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
