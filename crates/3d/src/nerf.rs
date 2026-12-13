//! Anchored Natural Extension Reference Frame (`NeRF`) Forward/Inverse Kinematics &
//! Rotamer-Masked Torsion Packing (`pvault_3d::nerf`).
//!
//! Architecture & Invariants://! - Residue index `r in [0..L_i)` maps 1-to-1 to index `r` of `AnchoredTorsionFrame`.
//! - State 0 (Reference Conformation) uses anchored internal coordinates with periodic
//!   3D rigid-frame anchors every `ANCHOR_STRIDE = 25` residues (`<= 32`) to prevent lever-arm drift,
//!   alongside rotamer-topology masked dense sidechain `chi_1..chi_4` storage (`ChiMask`).
//! - Round-trip reconstruction via `NeRF` forward kinematics satisfies
//!   `RMSD_backbone(X_orig, X_reconstructed) < 0.10 Angstroms` and allows local reconstruction of
//!   a single anchored segment `[r_1..r_2)` without decoding the entire protein.

use crate::math::{
    apply_se3_point, mul_mat3_transpose_b, orthogonal_unit_axis, triad_orthonormal_basis,
};
pub use crate::math::{cross, dist, dist_sq, dot, normalize, sub};
use bytemuck::Zeroable;
pub use pvault_core::types::{PolymerGapRun, canonicalize_polymer_gap_runs};
use pvault_core::types::{
    RamachandranClass, Residue, SecondaryStructure, has_gap_run_at_slice,
    polymer_offset_0based_slice, polymer_sep_slice, polymer_span_len_slice,
};
use std::f32::consts::PI;

pub const ANCHOR_STRIDE: usize = 25;

// Standard Engh & Huber ideal protein backbone bond lengths (Angstroms) and bond angles (radians)
pub const BOND_LEN_N_CA: f32 = 1.458;
pub const BOND_LEN_CA_C: f32 = 1.525;
pub const BOND_LEN_C_N: f32 = 1.329;
pub const BOND_LEN_C_O: f32 = 1.231;
pub const BOND_LEN_CA_CB: f32 = 1.521;
pub const BOND_LEN_CA_CB_PRO: f32 = 1.530;

pub const BOND_ANGLE_N_CA_C: f32 = 111.2 * PI / 180.0;
pub const BOND_ANGLE_CA_C_N: f32 = 116.2 * PI / 180.0;
pub const BOND_ANGLE_C_N_CA: f32 = 121.7 * PI / 180.0;
pub const BOND_ANGLE_CA_C_O: f32 = 120.8 * PI / 180.0;
pub const BOND_ANGLE_N_C_CA_CB: f32 = 110.5 * PI / 180.0;
/// True `(2S)` L-amino acid improper dihedral `dihedral(N, C, CA, CB) = +122.5 deg`
/// (equivalent to `dihedral(N, CA, C, CB) = -122.5 deg` and agreeing within `0.012 A` with
/// Foldseek's `calc_virtual_cb`).
pub const DIHEDRAL_N_C_CA_CB: f32 = 122.5 * PI / 180.0;
/// Endocyclic `(2S)` L-Proline improper dihedral `dihedral(N, C, CA, CB) = +114.0 deg`,
/// yielding Engh & Huber's pyrrolidine interior angle `angle(N-CA-CB) ~= 103.0 deg`.
pub const DIHEDRAL_N_C_CA_CB_PRO: f32 = 114.0 * PI / 180.0;

/// Quantization step (`0.0020 rad ≈ 0.1146 deg`) for 8-bit signed bond-angle residuals (`±14.55 deg` range).
pub const BOND_ANGLE_RESIDUAL_STEP_RAD: f32 = 0.0020;

/// Maximum peptide `C_{i-1} - N_i` distance (in Angstroms) considered a continuous covalent peptide bond.
pub const MAX_PEPTIDE_BOND_GAP_ANGSTROMS: f32 = 2.5;
pub const MAX_PEPTIDE_BOND_GAP_SQ: f32 =
    MAX_PEPTIDE_BOND_GAP_ANGSTROMS * MAX_PEPTIDE_BOND_GAP_ANGSTROMS;
/// Alias for squared peptide `C_{i-1} - N_i` contiguity threshold (`6.25 Å²`).
pub const PEPTIDE_BREAK_C_N_DIST_SQ_MAX: f32 = MAX_PEPTIDE_BOND_GAP_SQ;

/// Returns `true` iff adjacent backbone residues `(prev, next)` carry finite peptide-bond anchor
/// atoms (`prev.c`, `next.n`) within the covalent peptide-bond contiguity threshold
/// (`d(C_{i-1}, N_i)^2 <= 6.25 Å²`).
#[inline]
#[must_use]
pub fn has_peptide_bond_continuity(
    prev: &BackboneResidueAtoms,
    next: &BackboneResidueAtoms,
) -> bool {
    crate::math::dist_sq_finite(prev.c, next.n)
        .is_some_and(|sq| sq <= PEPTIDE_BREAK_C_N_DIST_SQ_MAX)
}

/// Returns `true` iff `right_idx` is a valid interior index (`0 < right_idx < atoms.len()`), is
/// not preceded by an explicit [`PolymerGapRun`], and satisfies [`has_peptide_bond_continuity`]
/// with `atoms[right_idx - 1]`.
#[inline]
#[must_use]
pub fn has_backbone_peptide_continuity(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    right_idx: usize,
) -> bool {
    if right_idx == 0
        || right_idx >= atoms.len()
        || pvault_core::types::has_gap_run_at_slice(canon_gaps, right_idx)
    {
        return false;
    }
    has_peptide_bond_continuity(&atoms[right_idx - 1], &atoms[right_idx])
}

/// Exact Dauparas et al. (2022) virtual $C_\beta$ coordinate from heavy backbone `(N, Cα, C)`.
#[inline]
#[must_use]
pub fn dauparas_virtual_cb(atom: &BackboneResidueAtoms) -> [f32; 3] {
    let b = sub(atom.ca, atom.n);
    let c = sub(atom.c, atom.ca);
    let a = cross(b, c);
    [
        (-0.582_734_3_f32).mul_add(
            a[0],
            0.568_028_3_f32.mul_add(b[0], (-0.540_674_7_f32).mul_add(c[0], atom.ca[0])),
        ),
        (-0.582_734_3_f32).mul_add(
            a[1],
            0.568_028_3_f32.mul_add(b[1], (-0.540_674_7_f32).mul_add(c[1], atom.ca[1])),
        ),
        (-0.582_734_3_f32).mul_add(
            a[2],
            0.568_028_3_f32.mul_add(b[2], (-0.540_674_7_f32).mul_add(c[2], atom.ca[2])),
        ),
    ]
}

/// Interface-cropped (`<= 15.0 Å` $C_\alpha$) partner backbone context for multi-chain complex
/// structural conditioning (`PVVEP05` partner backbone crop & interface auditing).
///
/// All coordinates live in the target chain's coordinate frame (`self_atoms` unchanged), each
/// partner symmetry copy/chain carries a distinct contiguous `chain_id >= 1`, and non-contiguous
/// cropped partner segments carry explicit `partner_gap_runs`.
#[derive(Clone, Debug)]
pub struct PartnerBackboneContext {
    /// Cropped partner heavy backbone atoms (`len == partner_len >= 1`).
    pub atoms: Vec<BackboneResidueAtoms>,
    /// Wild-type partner residue identities (`len == partner_len`).
    pub residues: Vec<Residue>,
    /// Contiguous per-partner-atom chain IDs (`>= 1`, distinct per Biological Assembly 1 partner op).
    pub chain_ids: Vec<u16>,
    /// Original polymer residue index (`0..=u16::MAX`, clamped from canonical polymer coordinates),
    /// co-indexed with `atoms` and `chain_ids`.
    pub partner_orig_res_idx: Vec<u16>,
    /// Partner-local missing-density and interface-crop gap runs (`1 <= atom_idx < partner_len`,
    /// strictly interior to a partner chain so `chain_ids[atom_idx] == chain_ids[atom_idx - 1]`).
    pub partner_gap_runs: Vec<PolymerGapRun>,
    /// Optional per-partner-atom transmembrane environment labels
    /// (`len == partner_len` when present; `None` when zero partner chains carry TM helices).
    pub membrane_labels: Option<Vec<crate::membrane_slab::MembraneResidueLabel>>,
}

impl PartnerBackboneContext {
    /// Number of partner context residues.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Returns `true` iff this context carries zero partner residues.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }
}

/// Serialized v3 `AnchoredTorsionFrame` 16-byte header size (`num_res: u32, num_anchors: u16, num_gap_runs: u16, num_chis: u32, flags: u16, reserved: u16`).
pub const TORSION_FRAME_V3_HEADER_BYTES: usize = 16;
/// v3 `flags` bit 0: explicit 3-byte [`QuantizedBondAngleResiduals`] array is present.
pub const FRAME_V3_FLAG_BOND_RESIDUALS: u16 = 0x0001;
/// v3 `flags` bit 1: explicit 1-byte `quality_q` array is present.
pub const FRAME_V3_FLAG_QUALITY_Q: u16 = 0x0002;
/// v3 `flags` bit 2: `chi_slab` encodes unmodeled sidechain dihedrals out-of-band as
/// [`QuantizedAngle::UNMODELED`] (`i16::MIN`), distinguishing them from canonical `+60.000 deg`
/// (`QuantizedAngle(10_922)`) `gauche+` rotamers (`INV-LANE1-CHI-MASK-1`).
pub const FRAME_V3_FLAG_OUT_OF_BAND_UNMODELED_CHI: u16 = 0x0004;
const FRAME_V3_KNOWN_FLAGS: u16 = FRAME_V3_FLAG_BOND_RESIDUALS
    | FRAME_V3_FLAG_QUALITY_Q
    | FRAME_V3_FLAG_OUT_OF_BAND_UNMODELED_CHI;

/// Per-residue 8-bit signed covalent bond-angle residuals (`3 bytes`, `1 lsb = 0.0020 rad ≈ 0.1146 deg`)
/// relative to Engh & Huber equilibrium angles (`BOND_ANGLE_C_N_CA`, `BOND_ANGLE_N_CA_C`, `BOND_ANGLE_CA_C_N`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QuantizedBondAngleResiduals {
    /// Residual `d_theta_n = angle(C[r-1], N[r], CA[r]) - BOND_ANGLE_C_N_CA`.
    pub d_theta_n: i8,
    /// Residual `d_theta_ca = angle(N[r], CA[r], C[r]) - BOND_ANGLE_N_CA_C`.
    pub d_theta_ca: i8,
    /// Residual `d_theta_c = angle(CA[r], C[r], N[r+1]) - BOND_ANGLE_CA_C_N`.
    pub d_theta_c: i8,
}

const _: () = assert!(core::mem::size_of::<QuantizedBondAngleResiduals>() == 3);

impl QuantizedBondAngleResiduals {
    pub const ZERO: Self = Self {
        d_theta_n: 0,
        d_theta_ca: 0,
        d_theta_c: 0,
    };

    #[inline]
    #[must_use]
    pub fn from_radians(delta_n: f32, delta_ca: f32, delta_c: f32) -> Self {
        Self {
            d_theta_n: quantize_bond_angle_residual(delta_n),
            d_theta_ca: quantize_bond_angle_residual(delta_ca),
            d_theta_c: quantize_bond_angle_residual(delta_c),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.d_theta_n == 0 && self.d_theta_ca == 0 && self.d_theta_c == 0
    }

    #[inline]
    #[must_use]
    pub fn angle_c_n_ca(self) -> f32 {
        (f32::from(self.d_theta_n) * BOND_ANGLE_RESIDUAL_STEP_RAD) + BOND_ANGLE_C_N_CA
    }

    #[inline]
    #[must_use]
    pub fn angle_n_ca_c(self) -> f32 {
        (f32::from(self.d_theta_ca) * BOND_ANGLE_RESIDUAL_STEP_RAD) + BOND_ANGLE_N_CA_C
    }

    #[inline]
    #[must_use]
    pub fn angle_ca_c_n(self) -> f32 {
        (f32::from(self.d_theta_c) * BOND_ANGLE_RESIDUAL_STEP_RAD) + BOND_ANGLE_CA_C_N
    }
}

#[inline]
#[must_use]
pub fn quantize_bond_angle_residual(delta_rad: f32) -> i8 {
    if !delta_rad.is_finite() || delta_rad.abs() < 1e-4 {
        return 0;
    }
    let scaled = (delta_rad / BOND_ANGLE_RESIDUAL_STEP_RAD).round();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "bond-angle residual explicitly clamped to [-127.0, 127.0] before i8 cast"
    )]
    let q = scaled.clamp(-127.0, 127.0) as i8;
    q
}

/// Computes the interior bond angle $\angle ABC \in [0, \pi]$ (in radians) between vectors $BA = A - B$ and $BC = C - B$.
#[inline]
#[must_use]
pub fn interior_bond_angle(atom_a: [f32; 3], atom_b: [f32; 3], atom_c: [f32; 3]) -> f32 {
    let ba = normalize(sub(atom_a, atom_b));
    let bc = normalize(sub(atom_c, atom_b));
    dot(ba, bc).clamp(-1.0, 1.0).acos()
}

/// Precomputed planar bond projection (`d_x = bond_len * cos(PI - bond_angle)`,
/// `r_perp = bond_len * sin(PI - bond_angle)`) for `NeRF` forward kinematics,
/// eliminating redundant transcendental trigonometry on constant bond angles.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NerfBondGeometry {
    pub d_x: f32,
    pub r_perp: f32,
}

impl NerfBondGeometry {
    /// Computes the planar projection `(d_x, r_perp)` for a bond of length `bond_len`
    /// and interior angle `bond_angle` (in radians).
    #[inline]
    #[must_use]
    pub fn from_bond(bond_len: f32, bond_angle: f32) -> Self {
        let supplement = PI - bond_angle;
        let (sin_supp, cos_supp) = supplement.sin_cos();
        Self {
            d_x: bond_len * cos_supp,
            r_perp: bond_len * sin_supp,
        }
    }
}

/// Cartesian coordinates (`[x, y, z]` in Angstroms) of a single residue's heavy backbone + $C_\beta$ atoms.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BackboneResidueAtoms {
    pub n: [f32; 3],
    pub ca: [f32; 3],
    pub c: [f32; 3],
    pub o: [f32; 3],
    pub cb: [f32; 3],
}

/// Exact Cartesian anchor triad (`N, Ca, C` of residue `k * ANCHOR_STRIDE`) resetting `NeRF` lever-arm error.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RigidAnchor {
    pub n: [f32; 3],
    pub ca: [f32; 3],
    pub c: [f32; 3],
}

/// 4-bit rotamer mask (`0..16`) indicating which of `chi_1..chi_4` exist for a residue.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ChiMask(pub u8);

impl ChiMask {
    /// Canonical number of $\chi$ dihedral angles (`0..=4`) for each `Residue` type.
    #[inline]
    #[must_use]
    pub const fn for_residue(res: Residue) -> Self {
        let count = match res {
            Residue::A | Residue::G => 0,
            Residue::C | Residue::S | Residue::T | Residue::U | Residue::V => 1,
            Residue::D
            | Residue::F
            | Residue::H
            | Residue::I
            | Residue::L
            | Residue::N
            | Residue::P
            | Residue::W
            | Residue::Y
            | Residue::B
            | Residue::J
            | Residue::X => 2,
            Residue::E | Residue::M | Residue::Q | Residue::Z => 3,
            Residue::K | Residue::R | Residue::O => 4,
        };
        Self((1u8 << count) - 1)
    }

    #[inline]
    #[must_use]
    pub const fn count(self) -> usize {
        (self.0 & 0x0F).count_ones() as usize
    }

    /// Computes the bitmask of authentically modeled `chi_1..chi_4` dihedrals within a residue's
    /// dense `chi_slab` slice (`bit k = 1` iff `chis[k]` is modeled and not [`QuantizedAngle::UNMODELED`]).
    #[inline]
    #[must_use]
    pub fn modeled_mask_for_slice(chis: &[QuantizedAngle]) -> Self {
        let mut bits = 0u8;
        for (idx, &q) in chis.iter().take(4).enumerate() {
            if q.is_modeled() {
                bits |= 1u8 << idx;
            }
        }
        Self(bits)
    }
}

/// Closed 2-variant domain ADT distinguishing an authentically modeled quantized sidechain dihedral
/// (over the full circle $[-\pi, +\pi)$, including exact $+60.000^\circ$ / `QuantizedAngle(10_922)`)
/// from an unmodeled sidechain dihedral (`INV-LANE1-CHI-MASK-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ChiModelState {
    /// Authentically modeled sidechain dihedral in radians (`[-pi, +pi)`).
    Modeled(f32),
    /// Sidechain dihedral was absent / unmodeled in the source structure.
    Unmodeled,
}

impl ChiModelState {
    #[inline]
    #[must_use]
    pub const fn radians(self) -> Option<f32> {
        match self {
            Self::Modeled(rad) => Some(rad),
            Self::Unmodeled => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_modeled(self) -> bool {
        matches!(self, Self::Modeled(_))
    }
}

/// 16-bit circular angle in $[-\pi, \pi)$ (`1 unit = pi / 32767 rad = 0.00549 deg`).
///
/// Finite quantized angles occupy `[-32_767, +32_767]`, leaving `i16::MIN` (`-32_768`) as an
/// exact out-of-band niche [`QuantizedAngle::UNMODELED`] disjoint from all physical rotamers.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QuantizedAngle(pub i16);

impl QuantizedAngle {
    /// Exact out-of-band niche (`i16::MIN == -32_768`) marking an unmodeled sidechain dihedral
    /// without colliding with any finite angle on $[-\pi, +\pi)$ (`INV-LANE1-CHI-MASK-1`).
    pub const UNMODELED: Self = Self(i16::MIN);

    #[inline]
    #[must_use]
    pub fn from_radians(rad: f32) -> Self {
        Self(quantize_angle(rad))
    }

    /// Encodes a potentially unmodeled (`NaN` / non-finite) sidechain dihedral using the exact
    /// out-of-band [`Self::UNMODELED`] niche for non-finite values and `[-32_767, +32_767]` for
    /// all finite angles (`INV-LANE1-CHI-MASK-1`).
    #[inline]
    #[must_use]
    pub fn from_optional_chi_radians(rad: f32) -> Self {
        if rad.is_finite() {
            Self::from_radians(rad)
        } else {
            Self::UNMODELED
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_unmodeled(self) -> bool {
        self.0 == Self::UNMODELED.0
    }

    #[inline]
    #[must_use]
    pub const fn is_modeled(self) -> bool {
        self.0 != Self::UNMODELED.0
    }

    /// Classifies this quantized angle into [`ChiModelState`], returning `Modeled(rad)` for every
    /// quantized value in `[-32_767, +32_767]` (including exact `+60.000 deg` / `10_922`) and
    /// `Unmodeled` strictly for [`Self::UNMODELED`] (`i16::MIN`).
    #[inline]
    #[must_use]
    pub fn to_chi_model_state(self) -> ChiModelState {
        if self.is_unmodeled() {
            ChiModelState::Unmodeled
        } else {
            ChiModelState::Modeled(self.to_radians())
        }
    }

    #[inline]
    #[must_use]
    pub fn to_radians(self) -> f32 {
        dequantize_angle(self.0)
    }

    #[inline]
    #[must_use]
    pub const fn wrapping_delta_to(self, target: Self) -> i16 {
        target.0.wrapping_sub(self.0)
    }

    #[must_use]
    #[inline]
    pub const fn apply_signed_delta(self, delta: i16) -> Self {
        Self(self.0.wrapping_add(delta))
    }
}

/// Bit-packed 8-bit torsion metadata (`SecondaryStructure` + `RamachandranClass` + `ChiMask`).
/// - bits `0..2`: `SecondaryStructure` (`0..4`)
/// - bits `2..4`: `RamachandranClass` (`0..4`)
/// - bits `4..8`: `ChiMask` (`0..16`)
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PackedTorsionMeta(pub u8);

impl PackedTorsionMeta {
    #[must_use]
    #[inline]
    pub const fn new(
        ss: SecondaryStructure,
        rama_class: RamachandranClass,
        chi_mask: ChiMask,
    ) -> Self {
        Self((ss.as_u8() & 0x03) | ((rama_class.as_u8() & 0x03) << 2) | ((chi_mask.0 & 0x0F) << 4))
    }

    #[must_use]
    #[inline]
    pub const fn secondary_structure(self) -> SecondaryStructure {
        SecondaryStructure::from_u2(self.0 & 0x03)
    }

    #[must_use]
    #[inline]
    pub const fn ramachandran_class(self) -> RamachandranClass {
        RamachandranClass::from_u2((self.0 >> 2) & 0x03)
    }

    #[must_use]
    #[inline]
    pub const fn chi_mask(self) -> ChiMask {
        ChiMask((self.0 >> 4) & 0x0F)
    }

    #[must_use]
    #[inline]
    pub const fn with_secondary_structure(self, ss: SecondaryStructure) -> Self {
        Self((self.0 & !0x03) | (ss.as_u8() & 0x03))
    }

    #[must_use]
    #[inline]
    pub const fn with_chi_mask(self, chi_mask: ChiMask) -> Self {
        Self((self.0 & 0x0F) | ((chi_mask.0 & 0x0F) << 4))
    }
}

/// Per-residue quantized internal coordinates (`6 bytes` fixed backbone + dense `chi_slab` index).
/// Angles are quantized to `QuantizedAngle` (`i16`) across $[-\pi, \pi)$.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QuantizedResidueTorsion {
    pub phi: QuantizedAngle,
    pub psi: QuantizedAngle,
    pub omega: QuantizedAngle,
    pub packed_meta: PackedTorsionMeta,
    /// Quantized local Ramachandran basin index (`0..=255`, 16x16 grid over $(\phi, \psi)$).
    pub rama_basin: u8,
}

const _: () = assert!(core::mem::size_of::<QuantizedResidueTorsion>() == 8);

impl QuantizedResidueTorsion {
    #[inline]
    #[must_use]
    pub const fn secondary_structure(&self) -> SecondaryStructure {
        self.packed_meta.secondary_structure()
    }

    #[inline]
    #[must_use]
    pub const fn ramachandran_class(&self) -> RamachandranClass {
        self.packed_meta.ramachandran_class()
    }

    #[inline]
    #[must_use]
    pub const fn chi_mask(&self) -> ChiMask {
        self.packed_meta.chi_mask()
    }
}

/// Precomputed default Engh & Huber covalent bond geometries for closed-loop `NeRF` kinematics.
#[derive(Clone, Copy, Debug)]
struct DefaultNerfGeometries {
    c_n: NerfBondGeometry,
    n_ca: NerfBondGeometry,
    ca_c: NerfBondGeometry,
}

impl DefaultNerfGeometries {
    #[inline]
    fn new() -> Self {
        Self {
            c_n: NerfBondGeometry::from_bond(BOND_LEN_C_N, BOND_ANGLE_CA_C_N),
            n_ca: NerfBondGeometry::from_bond(BOND_LEN_N_CA, BOND_ANGLE_C_N_CA),
            ca_c: NerfBondGeometry::from_bond(BOND_LEN_CA_C, BOND_ANGLE_N_CA_C),
        }
    }
}

/// Decoder-synchronized backbone state within a 25-residue anchor block.
#[derive(Clone, Copy, Debug)]
struct ClosedLoopAnchorState {
    n: [f32; 3],
    ca: [f32; 3],
    c: [f32; 3],
    phi_rad: f32,
}

impl ClosedLoopAnchorState {
    #[inline]
    fn from_anchor(
        anchor: &RigidAnchor,
        atoms: &[BackboneResidueAtoms],
        block_start: usize,
        prev_contiguous: bool,
    ) -> Self {
        let phi_rad = if block_start > 0 && prev_contiguous {
            dihedral_angle(
                atoms[block_start - 1].c,
                atoms[block_start].n,
                atoms[block_start].ca,
                atoms[block_start].c,
            )
        } else {
            -PI / 3.0
        };
        Self {
            n: anchor.n,
            ca: anchor.ca,
            c: anchor.c,
            phi_rad,
        }
    }

    #[inline]
    fn step_intra_block_residue(
        &mut self,
        next_atom: &BackboneResidueAtoms,
        default_geoms: &DefaultNerfGeometries,
        residual_pair: &mut [QuantizedBondAngleResiduals],
    ) -> (f32, f32) {
        let psi_rad = dihedral_angle(self.n, self.ca, self.c, next_atom.n);
        let delta_c = interior_bond_angle(self.ca, self.c, next_atom.n) - BOND_ANGLE_CA_C_N;
        let d_theta_c = quantize_bond_angle_residual(delta_c);
        residual_pair[0].d_theta_c = d_theta_c;

        let psi_q_rad = QuantizedAngle::from_radians(psi_rad).to_radians();
        let geom_c_n = if d_theta_c == 0 {
            default_geoms.c_n
        } else {
            NerfBondGeometry::from_bond(BOND_LEN_C_N, residual_pair[0].angle_ca_c_n())
        };
        let next_n = nerf_place_atom_precomputed(self.n, self.ca, self.c, geom_c_n, psi_q_rad);

        let omega_rad = dihedral_angle(self.ca, self.c, next_n, next_atom.ca);
        let delta_n_next = interior_bond_angle(self.c, next_n, next_atom.ca) - BOND_ANGLE_C_N_CA;
        let d_theta_n_next = quantize_bond_angle_residual(delta_n_next);
        residual_pair[1].d_theta_n = d_theta_n_next;

        let omega_q_rad = QuantizedAngle::from_radians(omega_rad).to_radians();
        let geom_n_ca = if d_theta_n_next == 0 {
            default_geoms.n_ca
        } else {
            NerfBondGeometry::from_bond(BOND_LEN_N_CA, residual_pair[1].angle_c_n_ca())
        };
        let next_ca = nerf_place_atom_precomputed(self.ca, self.c, next_n, geom_n_ca, omega_q_rad);

        let next_phi_rad = dihedral_angle(self.c, next_n, next_ca, next_atom.c);
        let delta_ca_next = interior_bond_angle(next_n, next_ca, next_atom.c) - BOND_ANGLE_N_CA_C;
        let d_theta_ca_next = quantize_bond_angle_residual(delta_ca_next);
        residual_pair[1].d_theta_ca = d_theta_ca_next;

        let next_phi_q_rad = QuantizedAngle::from_radians(next_phi_rad).to_radians();
        let geom_ca_c = if d_theta_ca_next == 0 {
            default_geoms.ca_c
        } else {
            NerfBondGeometry::from_bond(BOND_LEN_CA_C, residual_pair[1].angle_n_ca_c())
        };
        let next_c =
            nerf_place_atom_precomputed(self.c, next_n, next_ca, geom_ca_c, next_phi_q_rad);

        self.n = next_n;
        self.ca = next_ca;
        self.c = next_c;
        self.phi_rad = next_phi_rad;
        (psi_rad, omega_rad)
    }
}

/// Validates that `(anchor_residues, gap_runs)` form a legal multi-anchor schedule for `num_res`
/// (`INV-NERF-MULTI-ANCHOR-GAPS-1`).
pub(crate) fn validate_anchor_and_gap_schedule(
    num_res: usize,
    anchor_residues: &[u16],
    gap_runs: &[PolymerGapRun],
) -> anyhow::Result<()> {
    if num_res == 0 {
        if !anchor_residues.is_empty() || !gap_runs.is_empty() {
            anyhow::bail!("Empty AnchoredTorsionFrame must have 0 anchors and 0 gap_runs");
        }
        return Ok(());
    }
    if num_res > usize::from(u16::MAX) {
        anyhow::bail!("AnchoredTorsionFrame num_res {num_res} exceeds u16::MAX");
    }
    let Some(&first_a) = anchor_residues.first() else {
        anyhow::bail!("Non-empty AnchoredTorsionFrame missing anchor_residues[0]");
    };
    if first_a != 0 {
        anyhow::bail!("AnchoredTorsionFrame anchor_residues[0] must be 0, got {first_a}");
    }
    for win in anchor_residues.windows(2) {
        if win[0] >= win[1] {
            anyhow::bail!("AnchoredTorsionFrame anchor_residues not strictly ascending");
        }
        if usize::from(win[1] - win[0]) > ANCHOR_STRIDE {
            anyhow::bail!(
                "AnchoredTorsionFrame anchor stride {} exceeds ANCHOR_STRIDE={ANCHOR_STRIDE}",
                win[1] - win[0]
            );
        }
    }
    let last_a = usize::from(*anchor_residues.last().unwrap_or(&0));
    if last_a >= num_res || (num_res - last_a) > ANCHOR_STRIDE {
        anyhow::bail!(
            "AnchoredTorsionFrame trailing anchor {last_a} invalid for num_res={num_res}"
        );
    }
    for (idx, g) in gap_runs.iter().enumerate() {
        let a_idx = usize::from(g.atom_idx);
        if a_idx == 0 || a_idx >= num_res {
            anyhow::bail!("PolymerGapRun atom_idx {a_idx} out of bounds 1..{num_res}");
        }
        if idx > 0 && gap_runs[idx - 1].atom_idx >= g.atom_idx {
            anyhow::bail!("PolymerGapRun list not strictly ascending by atom_idx");
        }
        if anchor_residues.binary_search(&g.atom_idx).is_err() {
            anyhow::bail!(
                "PolymerGapRun atom_idx {} missing required break RigidAnchor",
                g.atom_idx
            );
        }
    }
    Ok(())
}

struct BuiltAnchorSchedule {
    anchors: Vec<RigidAnchor>,
    anchor_residues: Vec<u16>,
    gap_runs: Vec<PolymerGapRun>,
}

fn canonicalize_extra_anchor_residues(extra: &[u16], n: usize) -> std::borrow::Cow<'_, [u16]> {
    if extra.is_empty() || n <= 1 {
        return std::borrow::Cow::Borrowed(&[]);
    }
    let mut prev = 0u16;
    let mut is_canonical = true;
    for &a in extra {
        if a == 0 || usize::from(a) >= n || a <= prev {
            is_canonical = false;
            break;
        }
        prev = a;
    }
    if is_canonical {
        return std::borrow::Cow::Borrowed(extra);
    }
    let mut valid: Vec<u16> = extra
        .iter()
        .copied()
        .filter(|&a| a >= 1 && usize::from(a) < n)
        .collect();
    valid.sort_unstable();
    valid.dedup();
    std::borrow::Cow::Owned(valid)
}

#[cold]
#[inline(never)]
fn build_hinted_anchor_schedule(
    atoms: &[BackboneResidueAtoms],
    input_gap_runs: &[PolymerGapRun],
    extra_anchor_residues: &[u16],
) -> BuiltAnchorSchedule {
    let n = atoms.len();
    let canon_gaps = canonicalize_polymer_gap_runs(input_gap_runs, n);
    let canon_extras = canonicalize_extra_anchor_residues(extra_anchor_residues, n);
    let gap_slice = canon_gaps.as_ref();
    let extra_slice = canon_extras.as_ref();
    let cap = n.div_ceil(ANCHOR_STRIDE) + gap_slice.len() + extra_slice.len();
    let mut anchors = Vec::with_capacity(cap);
    let mut anchor_residues = Vec::with_capacity(cap);
    let mut gap_runs = Vec::new();

    anchors.push(RigidAnchor {
        n: atoms[0].n,
        ca: atoms[0].ca,
        c: atoms[0].c,
    });
    anchor_residues.push(0);
    let mut prev_anchor = 0usize;
    let mut gap_cur = 0usize;
    let mut extra_cur = 0usize;

    for r in 1..n {
        while gap_cur < gap_slice.len() && usize::from(gap_slice[gap_cur].atom_idx) < r {
            gap_cur += 1;
        }
        let explicit_missing = (gap_cur < gap_slice.len()
            && usize::from(gap_slice[gap_cur].atom_idx) == r)
            .then(|| {
                let m = gap_slice[gap_cur].missing_residues;
                gap_cur += 1;
                m
            });
        let physical_break = dist_sq(atoms[r - 1].c, atoms[r].n) > MAX_PEPTIDE_BOND_GAP_SQ;
        let is_break = explicit_missing.is_some() || physical_break;
        if is_break {
            #[expect(clippy::cast_possible_truncation, reason = "r < n <= u16::MAX")]
            gap_runs.push(PolymerGapRun::new(r as u16, explicit_missing.unwrap_or(0)));
        }
        while extra_cur < extra_slice.len() && usize::from(extra_slice[extra_cur]) < r {
            extra_cur += 1;
        }
        let is_extra = extra_cur < extra_slice.len() && usize::from(extra_slice[extra_cur]) == r;
        if is_extra {
            extra_cur += 1;
        }
        if is_break || is_extra || (r - prev_anchor) >= ANCHOR_STRIDE {
            #[expect(clippy::cast_possible_truncation, reason = "r < n <= u16::MAX")]
            anchor_residues.push(r as u16);
            anchors.push(RigidAnchor {
                n: atoms[r].n,
                ca: atoms[r].ca,
                c: atoms[r].c,
            });
            prev_anchor = r;
        }
    }

    BuiltAnchorSchedule {
        anchors,
        anchor_residues,
        gap_runs,
    }
}

#[inline]
fn build_anchor_schedule(
    atoms: &[BackboneResidueAtoms],
    input_gap_runs: &[PolymerGapRun],
    extra_anchor_residues: &[u16],
) -> anyhow::Result<BuiltAnchorSchedule> {
    let n = atoms.len();
    if n == 0 {
        return Ok(BuiltAnchorSchedule {
            anchors: Vec::new(),
            anchor_residues: Vec::new(),
            gap_runs: Vec::new(),
        });
    }
    if n > usize::from(u16::MAX) {
        anyhow::bail!("Chain residue count {n} exceeds u16::MAX");
    }
    if !input_gap_runs.is_empty() || !extra_anchor_residues.is_empty() {
        return Ok(build_hinted_anchor_schedule(
            atoms,
            input_gap_runs,
            extra_anchor_residues,
        ));
    }

    let cap = n.div_ceil(ANCHOR_STRIDE);
    let mut anchors = Vec::with_capacity(cap);
    let mut anchor_residues = Vec::with_capacity(cap);
    let mut gap_runs = Vec::new();
    anchors.push(RigidAnchor {
        n: atoms[0].n,
        ca: atoms[0].ca,
        c: atoms[0].c,
    });
    anchor_residues.push(0);
    let mut prev_anchor = 0usize;
    for r in 1..n {
        let physical_break = dist_sq(atoms[r - 1].c, atoms[r].n) > MAX_PEPTIDE_BOND_GAP_SQ;
        if physical_break {
            #[expect(clippy::cast_possible_truncation, reason = "r < n <= u16::MAX")]
            gap_runs.push(PolymerGapRun::new(r as u16, 0));
        }
        if physical_break || (r - prev_anchor) >= ANCHOR_STRIDE {
            #[expect(clippy::cast_possible_truncation, reason = "r < n <= u16::MAX")]
            anchor_residues.push(r as u16);
            anchors.push(RigidAnchor {
                n: atoms[r].n,
                ca: atoms[r].ca,
                c: atoms[r].c,
            });
            prev_anchor = r;
        }
    }
    Ok(BuiltAnchorSchedule {
        anchors,
        anchor_residues,
        gap_runs,
    })
}

/// State 0 (Reference Conformation) multi-anchor internal coordinate frame (`INV-NERF-MULTI-ANCHOR-GAPS-1`).
/// - `torsions.len() == seq_len` (1-to-1 lockstep with modeled residue index `r in 0..seq_len`).
/// - `anchor_residues` (`anchors.len() == anchor_residues.len()`) stores strictly ascending 0-based
///   anchor indices (`0 == a_0 < ... < a_{K-1} < seq_len`) with max consecutive step `<= ANCHOR_STRIDE = 25`,
///   emitting a `RigidAnchor` at `r == 0`, every `25` contiguous residues, and immediately at `r`
///   following any polymer gap or physical peptide break (`dist(C_{r-1}, N_r) > 2.5 Å`).
/// - `gap_runs` stores sparse `PolymerGapRun` descriptors (`0 B` on heap and disk for contiguous chains).
/// - `chi_slab` stores only the active sidechain $\chi$ angles indicated by each residue's `ChiMask`.
/// - `bond_residuals` (`len() == seq_len`) stores 3-byte per-residue covalent bond-angle deviations
///   (`d_theta_n, d_theta_ca, d_theta_c`) for `< 0.10 Å` real-structure backbone RMSD.
/// - `quality_q` (`quality_q.is_empty() || quality_q.len() == seq_len`) stores authentic per-residue
///   3D coordinate quality (`0..=100` `pLDDT` on predicted chains, or `0` unannotated / `1..=255`
///   `0.5 Å²` half-step $B$-factors on experimental chains) and is elided (`0 B`) on Solution NMR
///   or coordinate-only chains (`INV-P3D-PER-RESIDUE-CONFIDENCE`, `INV-P3D-PACK-NMR-ELISION`).
#[derive(Clone, Debug, PartialEq)]
pub struct AnchoredTorsionFrame {
    pub anchors: Vec<RigidAnchor>,
    pub anchor_residues: Vec<u16>,
    pub gap_runs: Vec<PolymerGapRun>,
    pub torsions: Vec<QuantizedResidueTorsion>,
    pub chi_offsets: Vec<u32>,
    pub chi_slab: Vec<QuantizedAngle>,
    pub bond_residuals: Vec<QuantizedBondAngleResiduals>,
    pub quality_q: Vec<u8>,
}

impl AnchoredTorsionFrame {
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.torsions.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.torsions.is_empty()
    }

    /// Validates all `AnchoredTorsionFrame` v3 structural invariants (`INV-NERF-MULTI-ANCHOR-GAPS-1`).
    pub fn validate_invariants(&self) -> anyhow::Result<()> {
        let num_res = self.torsions.len();
        if self.anchors.len() != self.anchor_residues.len() {
            anyhow::bail!(
                "AnchoredTorsionFrame anchors len ({}) != anchor_residues len ({})",
                self.anchors.len(),
                self.anchor_residues.len()
            );
        }
        validate_anchor_and_gap_schedule(num_res, &self.anchor_residues, &self.gap_runs)?;
        if self.chi_offsets.len() != num_res {
            anyhow::bail!(
                "AnchoredTorsionFrame chi_offsets len ({}) != torsions len ({num_res})",
                self.chi_offsets.len()
            );
        }
        if !self.bond_residuals.is_empty() && self.bond_residuals.len() != num_res {
            anyhow::bail!(
                "AnchoredTorsionFrame bond_residuals len ({}) != 0 and != torsions len ({num_res})",
                self.bond_residuals.len()
            );
        }
        if !self.quality_q.is_empty() && self.quality_q.len() != num_res {
            anyhow::bail!(
                "AnchoredTorsionFrame quality_q len ({}) != 0 and != torsions len ({num_res})",
                self.quality_q.len()
            );
        }
        Ok(())
    }

    /// $O(1)$ exact check whether `anchor_residues == [0, 25, 50, ...]` with zero chain breaks.
    ///
    /// Because `0 == a_0 < a_1 < ... < a_{K-1}` with `a_{i+1} - a_i <= 25`, telescoping sums satisfy
    /// `a_{K-1} == (K - 1) * 25` iff `a_i == i * 25` for every `i in 0..K`.
    #[inline]
    #[must_use]
    pub fn has_uniform_anchor_stride(&self) -> bool {
        self.gap_runs.is_empty()
            && self.anchors.len() == self.anchor_residues.len()
            && self.anchor_residues.last().is_none_or(|&last| {
                usize::from(last) == (self.anchor_residues.len() - 1) * ANCHOR_STRIDE
            })
    }

    /// Returns the 0-based anchor block index `b` satisfying `anchor_residues[b] <= r < anchor_residues[b + 1]`.
    #[inline]
    #[must_use]
    pub fn anchor_block_index(&self, r: usize) -> usize {
        if self.has_uniform_anchor_stride() {
            return r / ANCHOR_STRIDE;
        }
        let Ok(r_u16) = u16::try_from(r) else {
            return self.anchor_residues.len().saturating_sub(1);
        };
        self.anchor_residues
            .partition_point(|&a| a <= r_u16)
            .saturating_sub(1)
    }

    /// Computes the 0-based polymer sequence offset `r + sum_{g.atom_idx <= r} g.missing_residues`
    /// (`O(1)` identity `r` when `gap_runs` is empty).
    #[inline]
    #[must_use]
    pub fn polymer_offset_0based(&self, r: usize) -> usize {
        polymer_offset_0based_slice(&self.gap_runs, r)
    }

    /// Total polymer span length from `r == 0` through `r == self.len() - 1` inclusive of internal gaps.
    #[inline]
    #[must_use]
    pub fn polymer_span_len(&self) -> usize {
        polymer_span_len_slice(&self.gap_runs, self.len())
    }

    /// Exact unsigned polymer sequence separation between modeled residue indices `i` and `j`.
    #[inline]
    #[must_use]
    pub fn polymer_sep(&self, i: usize, j: usize) -> usize {
        polymer_sep_slice(&self.gap_runs, i, j)
    }

    /// Returns `true` iff `r + 1 < self.len()` and `(r, r + 1)` has no polymer or physical break.
    #[inline]
    #[must_use]
    pub fn is_peptide_contiguous(&self, r: usize) -> bool {
        r + 1 < self.len() && !has_gap_run_at_slice(&self.gap_runs, r + 1)
    }

    /// Returns `true` iff `(r, r + 1)` is peptide-contiguous in both `gap_runs` and optional `atoms`.
    #[inline]
    #[must_use]
    pub fn is_peptide_contiguous_with_atoms(
        &self,
        r: usize,
        atoms_opt: Option<&[BackboneResidueAtoms]>,
    ) -> bool {
        self.is_peptide_contiguous(r)
            && atoms_opt.is_none_or(|atoms| {
                r + 1 < atoms.len()
                    && dist_sq(atoms[r].c, atoms[r + 1].n) <= MAX_PEPTIDE_BOND_GAP_SQ
            })
    }

    /// Attaches a per-residue quantized quality vector (`Vec::new()` when elided, or `len == self.len()`).
    pub fn with_quality_q(mut self, quality_q: Vec<u8>) -> anyhow::Result<Self> {
        if !quality_q.is_empty() && quality_q.len() != self.torsions.len() {
            anyhow::bail!(
                "AnchoredTorsionFrame quality_q len {} != torsions len {}",
                quality_q.len(),
                self.torsions.len()
            );
        }
        self.quality_q = quality_q;
        Ok(self)
    }

    /// Returns the slice of quantized sidechain $\chi$ angles for residue `r`.
    #[inline]
    #[must_use]
    pub fn chi_angles(&self, r: usize) -> &[QuantizedAngle] {
        let start = self.chi_offsets[r] as usize;
        let count = self.torsions[r].chi_mask().count();
        &self.chi_slab[start..start + count]
    }

    /// Returns the closed [`ChiModelState`] for sidechain dihedral `chi_idx` (`0..4` for
    /// `chi_1..chi_4`) at residue `r`, failing closed to [`ChiModelState::Unmodeled`] on
    /// out-of-bounds residue/chi indices or corrupt `chi_offsets`.
    #[inline]
    #[must_use]
    pub fn chi_model_state(&self, r: usize, chi_idx: usize) -> ChiModelState {
        let (Some(&start_u32), Some(t)) = (self.chi_offsets.get(r), self.torsions.get(r)) else {
            return ChiModelState::Unmodeled;
        };
        let count = t.chi_mask().count();
        if chi_idx >= count {
            return ChiModelState::Unmodeled;
        }
        let Ok(start) = usize::try_from(start_u32) else {
            return ChiModelState::Unmodeled;
        };
        let Some(slot) = start.checked_add(chi_idx) else {
            return ChiModelState::Unmodeled;
        };
        self.chi_slab
            .get(slot)
            .copied()
            .map_or(ChiModelState::Unmodeled, QuantizedAngle::to_chi_model_state)
    }

    /// Serializes this `AnchoredTorsionFrame` into compact v3 bytes (`16 B` header + multi-anchor schedule)
    /// for `.p3d` Section 5 / `.p3d.pack` storage (`INV-NERF-MULTI-ANCHOR-GAPS-1`).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        debug_assert!(u16::try_from(self.torsions.len()).is_ok());
        debug_assert_eq!(self.anchors.len(), self.anchor_residues.len());
        debug_assert!(u16::try_from(self.anchors.len()).is_ok());
        debug_assert!(u16::try_from(self.gap_runs.len()).is_ok());
        debug_assert!(u32::try_from(self.chi_slab.len()).is_ok());
        debug_assert!(self.quality_q.is_empty() || self.quality_q.len() == self.torsions.len());

        #[expect(
            clippy::cast_possible_truncation,
            reason = "num_res, num_anchors, and num_gap_runs fit in u16; num_chis fits in u32"
        )]
        let (num_res, num_anchors, num_gap_runs, num_chis) = (
            self.torsions.len() as u32,
            self.anchors.len() as u16,
            self.gap_runs.len() as u16,
            self.chi_slab.len() as u32,
        );

        let emit_residuals =
            !self.torsions.is_empty() && self.bond_residuals.len() == self.torsions.len();
        let emit_quality = !self.torsions.is_empty() && self.quality_q.len() == self.torsions.len();
        let mut flags = 0u16;
        if !self.torsions.is_empty() {
            flags |= FRAME_V3_FLAG_OUT_OF_BAND_UNMODELED_CHI;
        }
        if emit_residuals {
            flags |= FRAME_V3_FLAG_BOND_RESIDUALS;
        }
        if emit_quality {
            flags |= FRAME_V3_FLAG_QUALITY_Q;
        }

        let anchor_bytes: &[u8] = bytemuck::cast_slice(&self.anchors);
        let anchor_res_bytes: &[u8] = bytemuck::cast_slice(&self.anchor_residues);
        let gap_bytes: &[u8] = bytemuck::cast_slice(&self.gap_runs);
        let torsion_bytes: &[u8] = bytemuck::cast_slice(&self.torsions);
        let chi_bytes: &[u8] = bytemuck::cast_slice(&self.chi_slab);
        let residual_bytes: &[u8] = if emit_residuals {
            bytemuck::cast_slice(&self.bond_residuals)
        } else {
            &[]
        };
        let quality_bytes: &[u8] = if emit_quality { &self.quality_q } else { &[] };

        let mut out = Vec::with_capacity(
            TORSION_FRAME_V3_HEADER_BYTES
                + anchor_bytes.len()
                + anchor_res_bytes.len()
                + gap_bytes.len()
                + torsion_bytes.len()
                + chi_bytes.len()
                + residual_bytes.len()
                + quality_bytes.len(),
        );
        out.extend_from_slice(&num_res.to_le_bytes());
        out.extend_from_slice(&num_anchors.to_le_bytes());
        out.extend_from_slice(&num_gap_runs.to_le_bytes());
        out.extend_from_slice(&num_chis.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(anchor_bytes);
        out.extend_from_slice(anchor_res_bytes);
        out.extend_from_slice(gap_bytes);
        out.extend_from_slice(torsion_bytes);
        out.extend_from_slice(chi_bytes);
        out.extend_from_slice(residual_bytes);
        out.extend_from_slice(quality_bytes);
        out
    }

    /// Deserializes an `AnchoredTorsionFrame` from v3 bytes, validating multi-anchor and gap invariants.
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        if bytes.len() < TORSION_FRAME_V3_HEADER_BYTES {
            anyhow::bail!(
                "AnchoredTorsionFrame buffer too short (< {TORSION_FRAME_V3_HEADER_BYTES}B)"
            );
        }
        let num_res = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let num_anchors = u16::from_le_bytes([bytes[4], bytes[5]]) as usize;
        let num_gap_runs = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
        let num_chis = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let flags = u16::from_le_bytes([bytes[12], bytes[13]]);
        let reserved = u16::from_le_bytes([bytes[14], bytes[15]]);

        if (flags & !FRAME_V3_KNOWN_FLAGS) != 0 || reserved != 0 {
            anyhow::bail!(
                "AnchoredTorsionFrame invalid v3 header flags=0x{flags:04x}, reserved=0x{reserved:04x}"
            );
        }
        if num_res == 0 {
            if num_anchors != 0
                || num_gap_runs != 0
                || num_chis != 0
                || flags != 0
                || bytes.len() != TORSION_FRAME_V3_HEADER_BYTES
            {
                anyhow::bail!("Empty AnchoredTorsionFrame has non-zero payload");
            }
            return Ok(Self {
                anchors: Vec::new(),
                anchor_residues: Vec::new(),
                gap_runs: Vec::new(),
                torsions: Vec::new(),
                chi_offsets: Vec::new(),
                chi_slab: Vec::new(),
                bond_residuals: Vec::new(),
                quality_q: Vec::new(),
            });
        }
        if num_res > usize::from(u16::MAX) {
            anyhow::bail!("AnchoredTorsionFrame num_res {num_res} exceeds u16::MAX");
        }

        Self::decode_non_empty_v3(bytes, num_res, num_anchors, num_gap_runs, num_chis, flags)
    }

    fn decode_non_empty_v3(
        bytes: &[u8],
        num_res: usize,
        num_anchors: usize,
        num_gap_runs: usize,
        num_chis: usize,
        flags: u16,
    ) -> anyhow::Result<Self> {
        let has_residuals = (flags & FRAME_V3_FLAG_BOND_RESIDUALS) != 0;
        let has_quality = (flags & FRAME_V3_FLAG_QUALITY_Q) != 0;

        let anchor_byte_len = num_anchors * core::mem::size_of::<RigidAnchor>();
        let anchor_res_byte_len = num_anchors * core::mem::size_of::<u16>();
        let gap_byte_len = num_gap_runs * core::mem::size_of::<PolymerGapRun>();
        let torsion_byte_len = num_res * core::mem::size_of::<QuantizedResidueTorsion>();
        let chi_byte_len = num_chis
            .checked_mul(core::mem::size_of::<i16>())
            .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame chi byte length overflow"))?;
        let residual_byte_len = if has_residuals {
            num_res * core::mem::size_of::<QuantizedBondAngleResiduals>()
        } else {
            0
        };
        let quality_byte_len = if has_quality { num_res } else { 0 };

        let expected_len = TORSION_FRAME_V3_HEADER_BYTES
            .checked_add(anchor_byte_len)
            .and_then(|v| v.checked_add(anchor_res_byte_len))
            .and_then(|v| v.checked_add(gap_byte_len))
            .and_then(|v| v.checked_add(torsion_byte_len))
            .and_then(|v| v.checked_add(chi_byte_len))
            .and_then(|v| v.checked_add(residual_byte_len))
            .and_then(|v| v.checked_add(quality_byte_len))
            .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame total byte length overflow"))?;
        if bytes.len() != expected_len {
            anyhow::bail!(
                "AnchoredTorsionFrame v3 byte length mismatch: expected {expected_len}, got {}",
                bytes.len()
            );
        }

        let mut cursor = TORSION_FRAME_V3_HEADER_BYTES;
        let mut anchors = vec![RigidAnchor::zeroed(); num_anchors];
        bytemuck::cast_slice_mut(&mut anchors)
            .copy_from_slice(&bytes[cursor..cursor + anchor_byte_len]);
        cursor += anchor_byte_len;

        let mut anchor_residues = vec![0u16; num_anchors];
        bytemuck::cast_slice_mut(&mut anchor_residues)
            .copy_from_slice(&bytes[cursor..cursor + anchor_res_byte_len]);
        cursor += anchor_res_byte_len;

        let mut gap_runs = vec![PolymerGapRun::zeroed(); num_gap_runs];
        if gap_byte_len > 0 {
            bytemuck::cast_slice_mut(&mut gap_runs)
                .copy_from_slice(&bytes[cursor..cursor + gap_byte_len]);
        }
        cursor += gap_byte_len;

        validate_anchor_and_gap_schedule(num_res, &anchor_residues, &gap_runs)?;

        let mut torsions = vec![QuantizedResidueTorsion::zeroed(); num_res];
        bytemuck::cast_slice_mut(&mut torsions)
            .copy_from_slice(&bytes[cursor..cursor + torsion_byte_len]);
        cursor += torsion_byte_len;

        let mut chi_slab = vec![QuantizedAngle::default(); num_chis];
        bytemuck::cast_slice_mut(&mut chi_slab)
            .copy_from_slice(&bytes[cursor..cursor + chi_byte_len]);
        cursor += chi_byte_len;
        // Legacy `.p3d` v3 frames written prior to `INV-LANE1-CHI-MASK-1` lack flag bit 0x0004
        // and encoded unmodeled sidechain dihedrals as `DEFAULT_UNMODELED_CHI_Q` (`10_922`).
        // Translate those legacy sentinels on decode to the out-of-band `UNMODELED` niche so
        // downstream `sidechain.rs` and all callers observe one canonical
        // representation while newly encoded frames (`flags & 0x0004 != 0`) preserve authentic
        // `+60.000 deg` (`10_922`) rotamers losslessly.
        if (flags & FRAME_V3_FLAG_OUT_OF_BAND_UNMODELED_CHI) == 0 {
            let legacy_sentinel = crate::sidechain::DEFAULT_UNMODELED_CHI_Q;
            for q in &mut chi_slab {
                if *q == legacy_sentinel {
                    *q = QuantizedAngle::UNMODELED;
                }
            }
        }

        let mut bond_residuals = vec![QuantizedBondAngleResiduals::ZERO; num_res];
        if has_residuals {
            bytemuck::cast_slice_mut(&mut bond_residuals)
                .copy_from_slice(&bytes[cursor..cursor + residual_byte_len]);
            cursor += residual_byte_len;
        }
        let quality_q = if has_quality {
            bytes[cursor..cursor + quality_byte_len].to_vec()
        } else {
            Vec::new()
        };

        let mut chi_offsets = Vec::with_capacity(num_res);
        let mut cur_off = 0u32;
        for t in &torsions {
            chi_offsets.push(cur_off);
            cur_off = cur_off
                .checked_add(u32::try_from(t.chi_mask().count())?)
                .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame chi_offsets overflow"))?;
        }
        if usize::try_from(cur_off)? != num_chis {
            anyhow::bail!(
                "AnchoredTorsionFrame chi_slab count mismatch: masks sum to {cur_off}, header num_chis={num_chis}"
            );
        }

        Ok(Self {
            anchors,
            anchor_residues,
            gap_runs,
            torsions,
            chi_offsets,
            chi_slab,
            bond_residuals,
            quality_q,
        })
    }

    /// Computes approximate `(helix_pct, sheet_pct, coil_pct)` in `[0.0, 100.0]` from this torsion
    /// frame's per-residue Ramachandran-box tags ([`classify_secondary_structure`], Lovell et al.
    /// 2003; `Loop` and `Turn` are grouped into `coil_pct`).
    ///
    /// Note: This is a fast single-residue dihedral approximation; downstream structural audits
    /// requiring hydrogen-bond secondary structure should use Kabsch–Sander DSSP
    /// (`crate::dssp::compute_dssp_secondary_structure_with_gaps`).
    #[must_use]
    pub fn secondary_structure_pcts(&self) -> (f32, f32, f32) {
        if self.torsions.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut helix = 0u32;
        let mut sheet = 0u32;
        let mut coil = 0u32;
        for t in &self.torsions {
            match t.secondary_structure() {
                SecondaryStructure::Helix => helix += 1,
                SecondaryStructure::Sheet => sheet += 1,
                SecondaryStructure::Loop | SecondaryStructure::Turn => coil += 1,
            }
        }
        let n = self.torsions.len() as f32;
        (
            (helix as f32 * 100.0) / n,
            (sheet as f32 * 100.0) / n,
            (coil as f32 * 100.0) / n,
        )
    }

    /// Inverse Kinematics: extracts an `AnchoredTorsionFrame` from a sequence and its Cartesian
    /// `BackboneResidueAtoms` array (`residues.len() == atoms.len()`), automatically emitting
    /// break `RigidAnchor`s across any physical peptide breaks (`dist(C_r, N_{r+1}) > 2.5 Å`).
    #[inline]
    pub fn from_cartesian(
        seq: &[Residue],
        atoms: &[BackboneResidueAtoms],
        chi_radians_per_res: Option<&[[f32; 4]]>,
    ) -> anyhow::Result<Self> {
        Self::from_cartesian_with_gaps_and_anchors(seq, atoms, chi_radians_per_res, &[], &[])
    }

    /// Inverse Kinematics with explicit `PolymerGapRun` descriptors (`INV-NERF-MULTI-ANCHOR-GAPS-1`).
    #[inline]
    pub fn from_cartesian_with_gaps(
        seq: &[Residue],
        atoms: &[BackboneResidueAtoms],
        chi_radians_per_res: Option<&[[f32; 4]]>,
        input_gap_runs: &[PolymerGapRun],
    ) -> anyhow::Result<Self> {
        Self::from_cartesian_with_gaps_and_anchors(
            seq,
            atoms,
            chi_radians_per_res,
            input_gap_runs,
            &[],
        )
    }

    /// Inverse Kinematics with explicit `PolymerGapRun`s and optional extra anchor residue indices
    /// (used to align NMR / conformational ensemble anchor schedules to `State 0`).
    pub fn from_cartesian_with_gaps_and_anchors(
        seq: &[Residue],
        atoms: &[BackboneResidueAtoms],
        chi_radians_per_res: Option<&[[f32; 4]]>,
        input_gap_runs: &[PolymerGapRun],
        extra_anchor_residues: &[u16],
    ) -> anyhow::Result<Self> {
        let n = seq.len();
        if atoms.len() != n {
            anyhow::bail!("Sequence length {n} != atom array length {}", atoms.len());
        }

        let BuiltAnchorSchedule {
            anchors,
            anchor_residues,
            gap_runs,
        } = build_anchor_schedule(atoms, input_gap_runs, extra_anchor_residues)?;

        let mut torsions = Vec::with_capacity(n);
        let mut chi_offsets = Vec::with_capacity(n);
        let mut chi_slab = Vec::with_capacity(n.saturating_mul(2));
        let mut bond_residuals = vec![QuantizedBondAngleResiduals::ZERO; n];
        let default_geoms = DefaultNerfGeometries::new();
        let has_gaps = !gap_runs.is_empty();

        for (a_idx, anchor) in anchors.iter().enumerate() {
            let block_start = usize::from(anchor_residues[a_idx]);
            let block_end = anchor_residues
                .get(a_idx + 1)
                .map_or(n, |&next_r| usize::from(next_r));
            let prev_contiguous =
                block_start > 0 && (!has_gaps || !has_gap_run_at_slice(&gap_runs, block_start));
            if prev_contiguous {
                let delta_n = interior_bond_angle(
                    atoms[block_start - 1].c,
                    atoms[block_start].n,
                    atoms[block_start].ca,
                ) - BOND_ANGLE_C_N_CA;
                let delta_ca = interior_bond_angle(
                    atoms[block_start].n,
                    atoms[block_start].ca,
                    atoms[block_start].c,
                ) - BOND_ANGLE_N_CA_C;
                bond_residuals[block_start].d_theta_n = quantize_bond_angle_residual(delta_n);
                bond_residuals[block_start].d_theta_ca = quantize_bond_angle_residual(delta_ca);
            }
            let mut state =
                ClosedLoopAnchorState::from_anchor(anchor, atoms, block_start, prev_contiguous);

            for r in block_start..block_end {
                let phi_rad = state.phi_rad;
                let (psi_rad, omega_rad) = if r + 1 < block_end {
                    state.step_intra_block_residue(
                        &atoms[r + 1],
                        &default_geoms,
                        &mut bond_residuals[r..=r + 1],
                    )
                } else if let Some(next_anchor) = anchors.get(a_idx + 1)
                    && (!has_gaps || !has_gap_run_at_slice(&gap_runs, block_end))
                {
                    let delta_c =
                        interior_bond_angle(state.ca, state.c, next_anchor.n) - BOND_ANGLE_CA_C_N;
                    bond_residuals[r].d_theta_c = quantize_bond_angle_residual(delta_c);
                    (
                        dihedral_angle(state.n, state.ca, state.c, next_anchor.n),
                        dihedral_angle(state.ca, state.c, next_anchor.n, next_anchor.ca),
                    )
                } else {
                    (
                        wrap_angle_pi(dihedral_angle(state.n, state.ca, state.c, atoms[r].o) - PI),
                        PI,
                    )
                };

                let ss = classify_secondary_structure(phi_rad, psi_rad);
                let rama_class = if has_gaps && has_gap_run_at_slice(&gap_runs, r + 1) {
                    RamachandranClass::classify(seq[r], None)
                } else {
                    RamachandranClass::classify(seq[r], seq.get(r + 1).copied())
                };
                let chi_mask = ChiMask::for_residue(seq[r]);

                chi_offsets.push(u32::try_from(chi_slab.len())?);
                let chi_count = chi_mask.count();
                if let Some(chis) = chi_radians_per_res.and_then(|v| v.get(r)) {
                    for &rad in chis.iter().take(chi_count) {
                        chi_slab.push(QuantizedAngle::from_optional_chi_radians(rad));
                    }
                } else {
                    chi_slab.extend(core::iter::repeat_n(QuantizedAngle::UNMODELED, chi_count));
                }

                torsions.push(QuantizedResidueTorsion {
                    phi: QuantizedAngle::from_radians(phi_rad),
                    psi: QuantizedAngle::from_radians(psi_rad),
                    omega: QuantizedAngle::from_radians(omega_rad),
                    packed_meta: PackedTorsionMeta::new(ss, rama_class, chi_mask),
                    rama_basin: quantize_rama_basin(phi_rad, psi_rad),
                });
            }
        }

        Ok(Self {
            anchors,
            anchor_residues,
            gap_runs,
            torsions,
            chi_offsets,
            chi_slab,
            bond_residuals,
            quality_q: Vec::new(),
        })
    }

    /// Synthesizes a smooth conformational hinge variant (`State 1`) directly in `self`'s (`State 0`)
    /// original crystal coordinate frame while preserving pre-hinge coordinates, `bond_residuals`,
    /// sidechain `chi_slab`, and rigid inter-segment translations across missing loops (`INV-MORPH-SE3-BREAK-DISJOINT-2`).
    #[expect(
        clippy::cast_precision_loss,
        reason = "Residue index i <= 65535 is exact in f32 for smooth trigonometric hinge synthesis"
    )]
    pub fn synthesize_hinged_variant(&self, seq: &[Residue]) -> anyhow::Result<Self> {
        let n = seq.len();
        if self.len() != n {
            anyhow::bail!(
                "Sequence length {n} != frame_0 length {} in synthesize_hinged_variant",
                self.len()
            );
        }
        let mut frame_1 = self.clone();
        if n == 0 || frame_1.anchors.is_empty() {
            return Ok(frame_1);
        }
        let atoms_0 = self.reconstruct_full(seq)?;
        let hinge_start = n / 3;
        let hinge_end = (n * 2) / 3;
        let span = (hinge_end.saturating_sub(hinge_start)).max(1) as f32;
        for (rel, t) in frame_1.torsions[hinge_start..hinge_end]
            .iter_mut()
            .enumerate()
        {
            let phase = (rel as f32) / span;
            let delta_rad = (phase * PI).sin() * (8.5 * PI / 180.0);
            let phi_1 = t.phi.to_radians() + delta_rad;
            let psi_1 = t.psi.to_radians() - delta_rad * 0.75;
            t.phi = QuantizedAngle::from_radians(phi_1);
            t.psi = QuantizedAngle::from_radians(psi_1);
            let phi_q = t.phi.to_radians();
            let psi_q = t.psi.to_radians();
            let ss = classify_secondary_structure(phi_q, psi_q);
            t.packed_meta = t.packed_meta.with_secondary_structure(ss);
            t.rama_basin = quantize_rama_basin(phi_q, psi_q);
        }

        frame_1.propagate_hinged_anchors(&atoms_0, hinge_start);
        Ok(frame_1)
    }

    fn propagate_hinged_anchors(&mut self, atoms_0: &[BackboneResidueAtoms], hinge_start: usize) {
        let n = self.len();
        let start_b = self.anchor_block_index(hinge_start);
        let mut cum_rot = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut pivot_0 = [0.0f32; 3];
        let mut pivot_1 = [0.0f32; 3];
        let mut prev_triad = [
            self.anchors[start_b].n,
            self.anchors[start_b].ca,
            self.anchors[start_b].c,
        ];

        for b in start_b..self.anchors.len() {
            let bs = usize::from(self.anchor_residues[b]);
            let be = self
                .anchor_residues
                .get(b + 1)
                .map_or(n, |&nr| usize::from(nr));
            let [mut curr_n, mut curr_ca, mut curr_c] = if b == start_b {
                prev_triad
            } else if self.is_peptide_contiguous(bs - 1) {
                let t = &self.torsions[bs - 1];
                let (sin_psi, cos_psi) = t.psi.to_radians().sin_cos();
                let stepped = self.propagate_next_backbone_step(
                    bs - 1,
                    prev_triad,
                    sin_psi,
                    cos_psi,
                    t.omega.to_radians(),
                );
                self.anchors[b] = RigidAnchor {
                    n: stepped.0,
                    ca: stepped.1,
                    c: stepped.2,
                };
                [stepped.0, stepped.1, stepped.2]
            } else {
                let orig = self.anchors[b];
                let moved = RigidAnchor {
                    n: apply_se3_point(cum_rot, pivot_0, pivot_1, orig.n),
                    ca: apply_se3_point(cum_rot, pivot_0, pivot_1, orig.ca),
                    c: apply_se3_point(cum_rot, pivot_0, pivot_1, orig.c),
                };
                self.anchors[b] = moved;
                [moved.n, moved.ca, moved.c]
            };

            for res_idx in bs..be.saturating_sub(1) {
                let t = &self.torsions[res_idx];
                let (sin_psi, cos_psi) = t.psi.to_radians().sin_cos();
                (curr_n, curr_ca, curr_c) = self.propagate_next_backbone_step(
                    res_idx,
                    [curr_n, curr_ca, curr_c],
                    sin_psi,
                    cos_psi,
                    t.omega.to_radians(),
                );
            }
            prev_triad = [curr_n, curr_ca, curr_c];
            let last_r = be - 1;
            let r0 =
                triad_orthonormal_basis(atoms_0[last_r].n, atoms_0[last_r].ca, atoms_0[last_r].c);
            let r1 = triad_orthonormal_basis(curr_n, curr_ca, curr_c);
            cum_rot = mul_mat3_transpose_b(r1, r0);
            pivot_0 = atoms_0[last_r].ca;
            pivot_1 = curr_ca;
        }
    }

    /// Re-anchors a domain sub-segment `range: Range<usize>` (`0 <= start < end <= len`) in
    /// $O(\text{domain\_len})$ time without double-quantizing internal torsions: rebases
    /// `anchor_residues` inside `(start..end)`, materializes exact reconstructed `(N, CA, C)` at
    /// `start` as `anchor[0]` if `start` was mid-block, and rebases `gap_runs` strictly inside
    /// `(start + 1)..end` (`INV-MORPH-SE3-BREAK-DISJOINT-2`).
    pub fn slice_domain(
        &self,
        full_seq: &[Residue],
        range: core::ops::Range<usize>,
    ) -> anyhow::Result<(Vec<Residue>, Self)> {
        if full_seq.len() != self.len() {
            anyhow::bail!(
                "Sequence len {} != frame len {} in slice_domain",
                full_seq.len(),
                self.len()
            );
        }
        if range.is_empty() || range.end > self.len() {
            anyhow::bail!(
                "Invalid domain slice range {range:?} for len {}",
                self.len()
            );
        }
        if range == (0..self.len()) {
            return Ok((full_seq.to_vec(), self.clone()));
        }

        let start = range.start;
        let end = range.end;
        let slice_len = range.len();
        let domain_seq = full_seq[range.clone()].to_vec();

        let first_anchor = if let Some(existing_idx) = u16::try_from(start)
            .ok()
            .and_then(|s_u16| self.anchor_residues.binary_search(&s_u16).ok())
        {
            self.anchors[existing_idx]
        } else {
            let first_atom = &self.reconstruct_segment(full_seq, start..start + 1)?[0];
            RigidAnchor {
                n: first_atom.n,
                ca: first_atom.ca,
                c: first_atom.c,
            }
        };

        let mut anchors = vec![first_anchor];
        let mut anchor_residues = vec![0u16];
        for (idx, &a_res) in self.anchor_residues.iter().enumerate() {
            let a_usize = usize::from(a_res);
            if a_usize > start && a_usize < end {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "a_usize - start < end <= u16::MAX"
                )]
                anchor_residues.push((a_usize - start) as u16);
                anchors.push(self.anchors[idx]);
            }
        }

        let gap_runs: Vec<PolymerGapRun> = self
            .gap_runs
            .iter()
            .filter_map(|g| {
                let idx = usize::from(g.atom_idx);
                if idx > start && idx < end {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "idx - start < end <= u16::MAX"
                    )]
                    Some(PolymerGapRun::new((idx - start) as u16, g.missing_residues))
                } else {
                    None
                }
            })
            .collect();

        let mut torsions = self.torsions[range.clone()].to_vec();
        let last_atom = &self.reconstruct_segment(full_seq, (end - 1)..end)?[0];
        finalize_sliced_terminal_torsion(&mut torsions[slice_len - 1], last_atom);

        let mut bond_residuals = if self.bond_residuals.len() == self.len() {
            self.bond_residuals[range.clone()].to_vec()
        } else {
            vec![QuantizedBondAngleResiduals::ZERO; slice_len]
        };
        bond_residuals[0].d_theta_n = 0;
        bond_residuals[slice_len - 1].d_theta_c = 0;

        let mut chi_offsets = Vec::with_capacity(slice_len);
        let mut chi_slab = Vec::new();
        for src_r in range.clone() {
            chi_offsets.push(u32::try_from(chi_slab.len())?);
            chi_slab.extend_from_slice(self.chi_angles(src_r));
        }

        let quality_q = if self.quality_q.len() == self.len() {
            self.quality_q[range].to_vec()
        } else {
            Vec::new()
        };

        Ok((
            domain_seq,
            Self {
                anchors,
                anchor_residues,
                gap_runs,
                torsions,
                chi_offsets,
                chi_slab,
                bond_residuals,
                quality_q,
            },
        ))
    }

    /// Forward Kinematics (`NeRF`): Reconstructs the entire protein backbone `[0..len)`
    /// by resetting to the exact `RigidAnchor` every `ANCHOR_STRIDE = 25` residues.
    pub fn reconstruct_full(&self, seq: &[Residue]) -> anyhow::Result<Vec<BackboneResidueAtoms>> {
        self.reconstruct_segment(seq, 0..self.len())
    }

    #[inline]
    fn anchor_block_bounds(
        &self,
        anchor_idx: usize,
        uniform: bool,
        total_len: usize,
    ) -> (usize, usize) {
        if uniform {
            (
                anchor_idx * ANCHOR_STRIDE,
                ((anchor_idx + 1) * ANCHOR_STRIDE).min(total_len),
            )
        } else {
            let bs = usize::from(self.anchor_residues[anchor_idx]);
            let fbe = self
                .anchor_residues
                .get(anchor_idx + 1)
                .map_or(total_len, |&nr| usize::from(nr));
            (bs, fbe)
        }
    }

    /// Local Segment Forward Kinematics:
    /// Reconstructs only the requested residue range `range: Range<usize>` (`[r_1..r_2)`) by
    /// starting at anchor `r_1 / 25` and propagating `NeRF` only through `r_2`,
    /// without decoding the rest of the protein!
    pub fn reconstruct_segment(
        &self,
        seq: &[Residue],
        range: core::ops::Range<usize>,
    ) -> anyhow::Result<Vec<BackboneResidueAtoms>> {
        let total_len = self.torsions.len();
        if seq.len() != total_len {
            anyhow::bail!("Sequence len {} != frame len {total_len}", seq.len());
        }
        if range.is_empty() {
            return Ok(Vec::new());
        }
        if range.end > total_len {
            anyhow::bail!("Segment {range:?} exceeds frame len {total_len}");
        }

        let uniform = self.has_uniform_anchor_stride();
        let (start_anchor_idx, end_anchor_idx) = if uniform {
            (range.start / ANCHOR_STRIDE, (range.end - 1) / ANCHOR_STRIDE)
        } else {
            (
                self.anchor_block_index(range.start),
                self.anchor_block_index(range.end - 1),
            )
        };

        let geom_c_o = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
        let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
        let geom_ca_cb_pro = NerfBondGeometry::from_bond(BOND_LEN_CA_CB_PRO, BOND_ANGLE_N_C_CA_CB);
        let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();
        let (cb_pro_sin, cb_pro_cos) = DIHEDRAL_N_C_CA_CB_PRO.sin_cos();

        let mut out = Vec::with_capacity(range.len());

        for anchor_idx in start_anchor_idx..=end_anchor_idx {
            let (block_start, full_block_end) =
                self.anchor_block_bounds(anchor_idx, uniform, total_len);
            let block_end = full_block_end.min(range.end);

            let anchor = &self.anchors[anchor_idx];
            let (mut curr_n, mut curr_ca, mut curr_c) = (anchor.n, anchor.ca, anchor.c);

            for (offset, (&res_aa, t)) in seq[block_start..block_end]
                .iter()
                .zip(&self.torsions[block_start..block_end])
                .enumerate()
            {
                let res_idx = block_start + offset;
                let (sin_psi, cos_psi) = t.psi.to_radians().sin_cos();

                if res_idx >= range.start {
                    let o_pos = nerf_place_atom_with_sincos(
                        curr_n, curr_ca, curr_c, geom_c_o, -sin_psi, -cos_psi,
                    );
                    let cb_pos = match res_aa {
                        Residue::G => curr_ca,
                        Residue::P => nerf_place_atom_with_sincos(
                            curr_n,
                            curr_c,
                            curr_ca,
                            geom_ca_cb_pro,
                            cb_pro_sin,
                            cb_pro_cos,
                        ),
                        _ => nerf_place_atom_with_sincos(
                            curr_n, curr_c, curr_ca, geom_ca_cb, cb_sin, cb_cos,
                        ),
                    };
                    out.push(BackboneResidueAtoms {
                        n: curr_n,
                        ca: curr_ca,
                        c: curr_c,
                        o: o_pos,
                        cb: cb_pos,
                    });
                }

                if res_idx + 1 < block_end {
                    (curr_n, curr_ca, curr_c) = self.propagate_next_backbone_step(
                        res_idx,
                        [curr_n, curr_ca, curr_c],
                        sin_psi,
                        cos_psi,
                        t.omega.to_radians(),
                    );
                }
            }

            if block_end == full_block_end
                && block_end > range.start
                && (uniform || self.is_peptide_contiguous(full_block_end - 1))
                && let Some(next_anchor) = self.anchors.get(anchor_idx + 1)
                && let Some(boundary_atom) = out.last_mut()
            {
                let (sin_psi, cos_psi) =
                    self.torsions[full_block_end - 1].psi.to_radians().sin_cos();
                boundary_atom.o = place_carbonyl_o_from_next_n(
                    boundary_atom.n,
                    boundary_atom.ca,
                    boundary_atom.c,
                    next_anchor.n,
                    geom_c_o,
                    sin_psi,
                    cos_psi,
                );
            }
        }

        Ok(out)
    }

    /// Reconstructs `[ca, cb]` coordinates strictly for the candidate residue positions in
    /// `cand_flat` (0-based offsets relative to `sub_seq`, which starts at `frame_offset` in `self`),
    /// skipping all inactive 25-residue `ANCHOR_STRIDE` blocks and halting each active block at its
    /// highest candidate residue offset (`INV-3D-CONSTELLATION-ACTIVE-ANCHOR-BLOCKS-2`).
    pub(crate) fn reconstruct_sparse_ca_cb_into(
        &self,
        sub_seq: &[Residue],
        frame_offset: usize,
        cand_flat: &[u16],
        out_ca_cb: &mut [[[f32; 3]; 2]],
    ) -> anyhow::Result<()> {
        let total_len = self.torsions.len();
        let sub_end = frame_offset.saturating_add(sub_seq.len());
        if sub_end > total_len {
            anyhow::bail!(
                "Sub-sequence slice {frame_offset}..{sub_end} exceeds frame len {total_len}"
            );
        }
        if cand_flat.len() != out_ca_cb.len() {
            anyhow::bail!(
                "Candidate buffer len {} != output buffer len {}",
                cand_flat.len(),
                out_ca_cb.len()
            );
        }
        if cand_flat.is_empty() {
            return Ok(());
        }

        let num_anchors = self.anchors.len();
        let mut stack_masks = [0u32; 64];
        let mut heap_masks = Vec::new();
        let block_masks: &mut [u32] = if num_anchors <= stack_masks.len() {
            &mut stack_masks[..num_anchors]
        } else {
            heap_masks.resize(num_anchors, 0u32);
            &mut heap_masks
        };

        let uniform = self.has_uniform_anchor_stride();
        let (mut min_b, mut max_b) = (num_anchors, 0usize);
        for &rel_pos_u16 in cand_flat {
            let rel_pos = usize::from(rel_pos_u16);
            if rel_pos >= sub_seq.len() {
                anyhow::bail!(
                    "Candidate offset {rel_pos} exceeds sub_seq len {}",
                    sub_seq.len()
                );
            }
            let frame_idx = frame_offset + rel_pos;
            let (b, intra) = if uniform {
                (frame_idx / ANCHOR_STRIDE, frame_idx % ANCHOR_STRIDE)
            } else {
                let bi = self.anchor_block_index(frame_idx);
                (bi, frame_idx - usize::from(self.anchor_residues[bi]))
            };
            block_masks[b] |= 1u32 << intra;
            min_b = min_b.min(b);
            max_b = max_b.max(b);
        }

        let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
        let geom_ca_cb_pro = NerfBondGeometry::from_bond(BOND_LEN_CA_CB_PRO, BOND_ANGLE_N_C_CA_CB);
        let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();
        let (cb_pro_sin, cb_pro_cos) = DIHEDRAL_N_C_CA_CB_PRO.sin_cos();

        for (b_offset, &mask) in block_masks[min_b..=max_b].iter().enumerate() {
            if mask == 0 {
                continue;
            }
            let b = min_b + b_offset;
            let (block_start, full_block_end) = self.anchor_block_bounds(b, uniform, total_len);
            let max_intra = 31 - (mask.leading_zeros() as usize);
            let block_end = (block_start + max_intra + 1).min(full_block_end);
            let anchor = &self.anchors[b];
            let (mut curr_n, mut curr_ca, mut curr_c) = (anchor.n, anchor.ca, anchor.c);

            for res_idx in block_start..block_end {
                if (mask & (1u32 << (res_idx - block_start))) != 0 {
                    let rel_idx = res_idx - frame_offset;
                    let cb_pos = match sub_seq[rel_idx] {
                        Residue::G => curr_ca,
                        Residue::P => nerf_place_atom_with_sincos(
                            curr_n,
                            curr_c,
                            curr_ca,
                            geom_ca_cb_pro,
                            cb_pro_sin,
                            cb_pro_cos,
                        ),
                        _ => nerf_place_atom_with_sincos(
                            curr_n, curr_c, curr_ca, geom_ca_cb, cb_sin, cb_cos,
                        ),
                    };
                    for (cand_slot, &cand_pos) in out_ca_cb.iter_mut().zip(cand_flat) {
                        if usize::from(cand_pos) == rel_idx {
                            *cand_slot = [curr_ca, cb_pos];
                        }
                    }
                }

                if res_idx + 1 < block_end {
                    let t = &self.torsions[res_idx];
                    let (sin_psi, cos_psi) = t.psi.to_radians().sin_cos();
                    (curr_n, curr_ca, curr_c) = self.propagate_next_backbone_step(
                        res_idx,
                        [curr_n, curr_ca, curr_c],
                        sin_psi,
                        cos_psi,
                        t.omega.to_radians(),
                    );
                }
            }
        }

        Ok(())
    }

    /// Zero-allocation backbone `(N, CA, C)` triad reconstruction at 0-based `target_r`,
    /// propagating only from `target_r`'s owning anchor block without computing `O`/`CB`
    /// or allocating a residue vector.
    #[inline]
    #[must_use]
    pub(crate) fn reconstruct_triad_at(&self, target_r: usize) -> Option<RigidAnchor> {
        let total_len = self.torsions.len();
        if target_r >= total_len || self.anchors.is_empty() {
            return None;
        }
        let uniform = self.has_uniform_anchor_stride();
        let b = if uniform {
            target_r / ANCHOR_STRIDE
        } else {
            self.anchor_block_index(target_r)
        };
        let (block_start, _) = self.anchor_block_bounds(b, uniform, total_len);
        let anchor = self.anchors.get(b)?;
        let (mut curr_n, mut curr_ca, mut curr_c) = (anchor.n, anchor.ca, anchor.c);
        for res_idx in block_start..target_r {
            let t = &self.torsions[res_idx];
            let (sin_psi, cos_psi) = t.psi.to_radians().sin_cos();
            (curr_n, curr_ca, curr_c) = self.propagate_next_backbone_step(
                res_idx,
                [curr_n, curr_ca, curr_c],
                sin_psi,
                cos_psi,
                t.omega.to_radians(),
            );
        }
        Some(RigidAnchor {
            n: curr_n,
            ca: curr_ca,
            c: curr_c,
        })
    }

    #[inline]
    pub(crate) fn propagate_next_backbone_step(
        &self,
        res_idx: usize,
        [curr_n, curr_ca, curr_c]: [[f32; 3]; 3],
        sin_psi: f32,
        cos_psi: f32,
        omega: f32,
    ) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let next_phi = self.torsions[res_idx + 1].phi.to_radians();
        let cur_res_b = self
            .bond_residuals
            .get(res_idx)
            .copied()
            .unwrap_or(QuantizedBondAngleResiduals::ZERO);
        let next_res_b = self
            .bond_residuals
            .get(res_idx + 1)
            .copied()
            .unwrap_or(QuantizedBondAngleResiduals::ZERO);

        let geom_c_n = if cur_res_b.d_theta_c == 0 {
            NerfBondGeometry::from_bond(BOND_LEN_C_N, BOND_ANGLE_CA_C_N)
        } else {
            NerfBondGeometry::from_bond(BOND_LEN_C_N, cur_res_b.angle_ca_c_n())
        };
        let geom_n_ca = if next_res_b.d_theta_n == 0 {
            NerfBondGeometry::from_bond(BOND_LEN_N_CA, BOND_ANGLE_C_N_CA)
        } else {
            NerfBondGeometry::from_bond(BOND_LEN_N_CA, next_res_b.angle_c_n_ca())
        };
        let geom_ca_c = if next_res_b.d_theta_ca == 0 {
            NerfBondGeometry::from_bond(BOND_LEN_CA_C, BOND_ANGLE_N_CA_C)
        } else {
            NerfBondGeometry::from_bond(BOND_LEN_CA_C, next_res_b.angle_n_ca_c())
        };

        let next_n =
            nerf_place_atom_with_sincos(curr_n, curr_ca, curr_c, geom_c_n, sin_psi, cos_psi);
        let next_ca = nerf_place_atom_precomputed(curr_ca, curr_c, next_n, geom_n_ca, omega);
        let next_c = nerf_place_atom_precomputed(curr_c, next_n, next_ca, geom_ca_c, next_phi);
        (next_n, next_ca, next_c)
    }
}

/// Places the carbonyl oxygen `O_r` in the trans-peptide plane opposite `N_{r+1}` across the
/// `C_{alpha,r} - C_r` bond axis (`dihedral(N_{r+1}, C_{alpha,r}, C_r, O_r) = PI`), falling back
/// to `psi_r + PI` around `(curr_n, curr_ca, curr_c)` if a chain break or collinearity is detected.
#[inline]
#[must_use]
pub fn place_carbonyl_o_from_next_n(
    curr_n: [f32; 3],
    curr_ca: [f32; 3],
    curr_c: [f32; 3],
    next_n: [f32; 3],
    geom_c_o: NerfBondGeometry,
    sin_psi: f32,
    cos_psi: f32,
) -> [f32; 3] {
    if dist_sq(curr_c, next_n) <= MAX_PEPTIDE_BOND_GAP_SQ {
        let bc = sub(curr_c, curr_ca);
        let ab = sub(curr_ca, next_n);
        let plane_n = cross(ab, bc);
        if dot(plane_n, plane_n) > 1e-12 {
            return nerf_place_atom_with_sincos(next_n, curr_ca, curr_c, geom_c_o, 0.0, -1.0);
        }
    }
    nerf_place_atom_with_sincos(curr_n, curr_ca, curr_c, geom_c_o, -sin_psi, -cos_psi)
}

/// Natural Extension Reference Frame (`NeRF`) atom placement using precomputed `NerfBondGeometry`
/// and precomputed `(sin_dihedral, cos_dihedral)` with hardware fused multiply-add (`f32::mul_add`).
#[inline]
#[must_use]
pub fn nerf_place_atom_with_sincos(
    atom_a: [f32; 3],
    atom_b: [f32; 3],
    atom_c: [f32; 3],
    geom: NerfBondGeometry,
    sin_dihedral: f32,
    cos_dihedral: f32,
) -> [f32; 3] {
    if !(atom_c[0].is_finite() && atom_c[1].is_finite() && atom_c[2].is_finite()) {
        return [0.0, 0.0, 0.0];
    }
    if !(geom.d_x.is_finite()
        && geom.r_perp.is_finite()
        && sin_dihedral.is_finite()
        && cos_dihedral.is_finite())
    {
        return atom_c;
    }

    let bc_raw = sub(atom_c, atom_b);
    let bc_len_sq = dot(bc_raw, bc_raw);
    let bc = if bc_len_sq.is_finite() && bc_len_sq > 1e-12 {
        let inv = bc_len_sq.sqrt().recip();
        [bc_raw[0] * inv, bc_raw[1] * inv, bc_raw[2] * inv]
    } else {
        [1.0, 0.0, 0.0]
    };
    let ab = sub(atom_b, atom_a);
    let raw_n = cross(ab, bc);
    let n_len_sq = dot(raw_n, raw_n);
    let normal = if n_len_sq.is_finite() && n_len_sq > 1e-12 {
        let inv = n_len_sq.sqrt().recip();
        [raw_n[0] * inv, raw_n[1] * inv, raw_n[2] * inv]
    } else {
        orthogonal_unit_axis(bc)
    };
    let binormal = cross(normal, bc);

    let d_x = geom.d_x;
    let d_y = geom.r_perp * cos_dihedral;
    let d_z = geom.r_perp * sin_dihedral;

    [
        d_z.mul_add(
            normal[0],
            d_y.mul_add(binormal[0], d_x.mul_add(bc[0], atom_c[0])),
        ),
        d_z.mul_add(
            normal[1],
            d_y.mul_add(binormal[1], d_x.mul_add(bc[1], atom_c[1])),
        ),
        d_z.mul_add(
            normal[2],
            d_y.mul_add(binormal[2], d_x.mul_add(bc[2], atom_c[2])),
        ),
    ]
}

/// Natural Extension Reference Frame (`NeRF`) atom placement using precomputed `NerfBondGeometry`.
#[inline]
#[must_use]
pub fn nerf_place_atom_precomputed(
    atom_a: [f32; 3],
    atom_b: [f32; 3],
    atom_c: [f32; 3],
    geom: NerfBondGeometry,
    dihedral: f32,
) -> [f32; 3] {
    let (sin_d, cos_d) = dihedral.sin_cos();
    nerf_place_atom_with_sincos(atom_a, atom_b, atom_c, geom, sin_d, cos_d)
}

/// Natural Extension Reference Frame (`NeRF`) atom placement:
/// Given three previous atoms `atom_a, atom_b, atom_c`, bond length `bond_len = |d - c|`, bond angle `bond_angle`
/// (interior angle $\angle B C D$ in radians), and dihedral angle `dihedral` (in radians),
/// computes the Cartesian coordinates of atom `d`.
#[inline]
#[must_use]
pub fn nerf_place_atom(
    atom_a: [f32; 3],
    atom_b: [f32; 3],
    atom_c: [f32; 3],
    bond_len: f32,
    bond_angle: f32,
    dihedral: f32,
) -> [f32; 3] {
    nerf_place_atom_precomputed(
        atom_a,
        atom_b,
        atom_c,
        NerfBondGeometry::from_bond(bond_len, bond_angle),
        dihedral,
    )
}

/// Computes the signed IUPAC dihedral angle $\in [-\pi, \pi]$ for four Cartesian points `atom_a, atom_b, atom_c, atom_d`
/// using the scalar triple product identity, avoiding `normalize(b2)` and the third cross product `cross(n1, b2)`.
#[inline]
#[must_use]
pub fn dihedral_angle(
    atom_a: [f32; 3],
    atom_b: [f32; 3],
    atom_c: [f32; 3],
    atom_d: [f32; 3],
) -> f32 {
    let b1 = sub(atom_b, atom_a);
    let b2 = sub(atom_c, atom_b);
    let b3 = sub(atom_d, atom_c);

    let n1 = cross(b1, b2);
    let n2 = cross(b2, b3);
    let b2_len = dot(b2, b2).sqrt().max(1e-12);

    let x_comp = dot(n1, n2);
    let y_comp = b2_len * dot(b1, n2);
    y_comp.atan2(x_comp)
}

/// Computes the backbone (`N, Ca, C`) Root-Mean-Square Deviation (RMSD in Angstroms) between two atom arrays.
#[must_use]
pub fn compute_backbone_rmsd(a: &[BackboneResidueAtoms], b: &[BackboneResidueAtoms]) -> f32 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for (ra, rb) in a.iter().zip(b.iter()) {
        sum_sq += f64::from(dist_sq(ra.n, rb.n));
        sum_sq += f64::from(dist_sq(ra.ca, rb.ca));
        sum_sq += f64::from(dist_sq(ra.c, rb.c));
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "atom count (a.len() * 3) fits well within 53-bit f64 mantissa"
    )]
    let count = (a.len() * 3) as f64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "RMSD in Angstroms is bounded and represented in f32"
    )]
    let rmsd = (sum_sq / count).sqrt() as f32;
    rmsd
}

/// Generates an ideal Cartesian protein chain from arbitrary `(phi_r, psi_r, omega_r)` angles
/// (used in tests and structure generation).
#[must_use]
pub fn synthesize_ideal_backbone(
    seq: &[Residue],
    angles_rad: &[(f32, f32, f32)],
) -> Vec<BackboneResidueAtoms> {
    assert_eq!(seq.len(), angles_rad.len());
    let n = seq.len();
    if n == 0 {
        return Vec::new();
    }

    let geom_c_o = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
    let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
    let geom_ca_cb_pro = NerfBondGeometry::from_bond(BOND_LEN_CA_CB_PRO, BOND_ANGLE_N_C_CA_CB);
    let geom_c_n = NerfBondGeometry::from_bond(BOND_LEN_C_N, BOND_ANGLE_CA_C_N);
    let geom_n_ca = NerfBondGeometry::from_bond(BOND_LEN_N_CA, BOND_ANGLE_C_N_CA);
    let geom_ca_c = NerfBondGeometry::from_bond(BOND_LEN_CA_C, BOND_ANGLE_N_CA_C);
    let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();
    let (cb_pro_sin, cb_pro_cos) = DIHEDRAL_N_C_CA_CB_PRO.sin_cos();

    let mut out = Vec::with_capacity(n);
    let mut curr_n = [0.0f32, 0.0, 0.0];
    let mut curr_ca = [BOND_LEN_N_CA, 0.0, 0.0];
    let mut curr_c = [BOND_LEN_N_CA + geom_ca_c.d_x, geom_ca_c.r_perp, 0.0];

    for r in 0..n {
        let (_phi, psi, omega) = angles_rad[r];
        let (sin_psi, cos_psi) = psi.sin_cos();
        let o_pos =
            nerf_place_atom_with_sincos(curr_n, curr_ca, curr_c, geom_c_o, -sin_psi, -cos_psi);
        let cb_pos = match seq[r] {
            Residue::G => curr_ca,
            Residue::P => nerf_place_atom_with_sincos(
                curr_n,
                curr_c,
                curr_ca,
                geom_ca_cb_pro,
                cb_pro_sin,
                cb_pro_cos,
            ),
            _ => nerf_place_atom_with_sincos(curr_n, curr_c, curr_ca, geom_ca_cb, cb_sin, cb_cos),
        };
        out.push(BackboneResidueAtoms {
            n: curr_n,
            ca: curr_ca,
            c: curr_c,
            o: o_pos,
            cb: cb_pos,
        });

        if r + 1 < n {
            let next_phi = angles_rad[r + 1].0;
            let next_n =
                nerf_place_atom_with_sincos(curr_n, curr_ca, curr_c, geom_c_n, sin_psi, cos_psi);
            let next_ca = nerf_place_atom_precomputed(curr_ca, curr_c, next_n, geom_n_ca, omega);
            let next_c = nerf_place_atom_precomputed(curr_c, next_n, next_ca, geom_ca_c, next_phi);
            curr_n = next_n;
            curr_ca = next_ca;
            curr_c = next_c;
        }
    }

    out
}

#[inline]
fn finalize_sliced_terminal_torsion(
    torsion: &mut QuantizedResidueTorsion,
    last_atom: &BackboneResidueAtoms,
) {
    let end_psi_rad =
        wrap_angle_pi(dihedral_angle(last_atom.n, last_atom.ca, last_atom.c, last_atom.o) - PI);
    let last_phi_rad = torsion.phi.to_radians();
    let end_ss = classify_secondary_structure(last_phi_rad, end_psi_rad);
    torsion.psi = QuantizedAngle::from_radians(end_psi_rad);
    torsion.omega = QuantizedAngle::from_radians(PI);
    torsion.packed_meta = torsion.packed_meta.with_secondary_structure(end_ss);
    torsion.rama_basin = quantize_rama_basin(last_phi_rad, end_psi_rad);
}

/// Wraps an arbitrary finite angle (in radians) into the canonical half-open interval $[-\pi, \pi)$.
#[inline]
#[must_use]
pub fn wrap_angle_pi(rad: f32) -> f32 {
    if !rad.is_finite() {
        return 0.0;
    }
    let mut wrapped = (rad + PI).rem_euclid(2.0 * PI) - PI;
    if wrapped >= PI {
        wrapped -= 2.0 * PI;
    }
    wrapped
}

#[inline]
#[must_use]
pub fn quantize_angle(rad: f32) -> i16 {
    // Wrap into [-PI, PI) and scale to [-32768, 32767]
    let wrapped = wrap_angle_pi(rad);
    let scaled = (wrapped / PI) * 32767.0;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled angle is explicitly clamped to [-32767.0, 32767.0] before i16 cast"
    )]
    let quantized = scaled.round().clamp(-32767.0, 32767.0) as i16;
    quantized
}

#[inline]
#[must_use]
pub fn dequantize_angle(q: i16) -> f32 {
    (f32::from(q) / 32767.0) * PI
}

/// Coarse single-residue Ramachandran-box secondary-structure classifier (Lovell et al. 2003)
/// over backbone dihedrals `phi, psi` in radians (`[-PI, +PI]`).
///
/// Covers wrapped extended $\beta$-sheet conformations across $\psi \in [+80^\circ, +180^\circ]
/// \cup [-180^\circ, -160^\circ]$ with $\phi \in [-180^\circ, -40^\circ]$ (strictly disjoint from
/// `Helix` and `Turn`). Non-finite inputs fail closed to [`SecondaryStructure::Loop`].
///
/// Note: For hydrogen-bond-verified secondary structure, use Kabsch–Sander DSSP
/// (`crate::dssp::compute_dssp_secondary_structure_with_gaps`).
#[inline]
#[must_use]
pub fn classify_secondary_structure(phi: f32, psi: f32) -> SecondaryStructure {
    if !phi.is_finite() || !psi.is_finite() {
        return SecondaryStructure::Loop;
    }
    let phi_deg = phi * 180.0 / PI;
    let psi_deg = psi * 180.0 / PI;
    if (-100.0..=-30.0).contains(&phi_deg) && (-70.0..=-10.0).contains(&psi_deg) {
        SecondaryStructure::Helix
    } else if (-180.0..=-40.0).contains(&phi_deg)
        && ((80.0..=180.0).contains(&psi_deg) || (-180.0..=-160.0).contains(&psi_deg))
    {
        SecondaryStructure::Sheet
    } else if (-90.0..=30.0).contains(&phi_deg) && (-30.0..=60.0).contains(&psi_deg) {
        SecondaryStructure::Turn
    } else {
        SecondaryStructure::Loop
    }
}

#[inline]
#[must_use]
pub fn quantize_rama_basin(phi: f32, psi: f32) -> u8 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Ramachandran grid indices are explicitly clamped to [0.0, 15.0] before u8 cast"
    )]
    let (bx, by) = (
        (((phi + PI) / (2.0 * PI)) * 16.0).floor().clamp(0.0, 15.0) as u8,
        (((psi + PI) / (2.0 * PI)) * 16.0).floor().clamp(0.0, 15.0) as u8,
    );
    (bx << 4) | by
}

#[cfg(test)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Test harness synthetic residue indices and angles"
)]
mod tests {
    use super::*;

    #[test]
    fn test_anchor_boundary_carbonyl_oxygen_continuity_60aa() {
        let len = 60usize;
        let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
        let angles: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                let phi = (-62.0 + (i as f32 % 9.0) * 1.7) * PI / 180.0;
                let psi = (-41.0 + (i as f32 % 7.0) * 2.1) * PI / 180.0;
                (phi, psi, PI)
            })
            .collect();

        let mut orig_atoms = synthesize_ideal_backbone(&seq, &angles);
        // Perturb internal bond angles slightly across block 0 so closed-loop decoder state at r = 24
        // differs slightly from unquantized ideal propagation, testing boundary O_24 synchronization with N_25.
        for (r, atom) in orig_atoms.iter_mut().enumerate().take(25).skip(1) {
            let offset = (r as f32) * 0.0015;
            atom.ca[1] += offset;
            atom.c[2] -= offset;
        }

        let frame = AnchoredTorsionFrame::from_cartesian(&seq, &orig_atoms, None)
            .expect("valid 60-residue AnchoredTorsionFrame");
        assert_eq!(frame.anchors.len(), 3);
        let recon = frame
            .reconstruct_full(&seq)
            .expect("valid 60-residue reconstruction");

        // Verify block-0/block-1 boundary (r = 24, next = 25) and block-1/block-2 boundary (r = 49, next = 50):
        // O_r must lie in the exact trans-peptide plane defined by (Ca_r, C_r, N_{r+1}), i.e.
        // unit plane normals normalize((Ca_r - N_{r+1}) x (C_r - Ca_r)) and normalize((Ca_r - O_r) x (C_r - Ca_r))
        // are antiparallel (dot == -1.0) and |dihedral(N_{r+1}, Ca_r, C_r, O_r)| == PI.
        for boundary_r in [24usize, 49usize] {
            let r_curr = &recon[boundary_r];
            let r_next = &recon[boundary_r + 1];
            assert_eq!(r_next.n, frame.anchors[(boundary_r + 1) / ANCHOR_STRIDE].n);

            let trans_dihedral = dihedral_angle(r_next.n, r_curr.ca, r_curr.c, r_curr.o).abs();
            assert!(
                (trans_dihedral - PI).abs() < 1e-4,
                "Expected exact trans-peptide dihedral PI at boundary residue {boundary_r}, got {trans_dihedral}"
            );

            let axis_ca_c = normalize(sub(r_curr.c, r_curr.ca));
            let n_peptide = normalize(cross(sub(r_curr.ca, r_next.n), axis_ca_c));
            let n_carbonyl = normalize(cross(sub(r_curr.ca, r_curr.o), axis_ca_c));
            let plane_dot = dot(n_peptide, n_carbonyl);
            assert!(
                (plane_dot + 1.0).abs() < 1e-5,
                "Expected O_{boundary_r} to share exact trans-peptide plane normal with N_{}, got dot={plane_dot}",
                boundary_r + 1
            );
        }
    }

    #[test]
    fn test_two_helices_missing_18a_loop_counterexample_and_slice_domain() {
        let seq: Vec<Residue> = (0..30).map(|i| Residue::ALL[i % 20]).collect();
        let angles: Vec<(f32, f32, f32)> = vec![(-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI); 30];
        let helix_a = synthesize_ideal_backbone(&seq[0..6], &angles[0..6]);
        let mut helix_b = synthesize_ideal_backbone(&seq[6..30], &angles[6..30]);
        let c5 = helix_a[5].c;
        let shift = [
            c5[0] + 18.0 - helix_b[0].n[0],
            c5[1] - helix_b[0].n[1],
            c5[2] - helix_b[0].n[2],
        ];
        for atom in &mut helix_b {
            for coord in [
                &mut atom.n,
                &mut atom.ca,
                &mut atom.c,
                &mut atom.o,
                &mut atom.cb,
            ] {
                coord[0] += shift[0];
                coord[1] += shift[1];
                coord[2] += shift[2];
            }
        }
        let mut orig_atoms = helix_a;
        orig_atoms.extend_from_slice(&helix_b);
        assert!((dist(orig_atoms[5].c, orig_atoms[6].n) - 18.0).abs() < 1e-4);

        let gap_runs = [PolymerGapRun::new(6, 12)];
        let frame =
            AnchoredTorsionFrame::from_cartesian_with_gaps(&seq, &orig_atoms, None, &gap_runs)
                .expect("from_cartesian_with_gaps");
        assert_eq!(frame.anchor_residues, vec![0, 6]);
        assert_eq!(frame.gap_runs, gap_runs);
        assert!(!frame.is_peptide_contiguous(5));
        assert!(frame.is_peptide_contiguous(24));
        assert_eq!(frame.polymer_offset_0based(5), 5);
        assert_eq!(frame.polymer_offset_0based(6), 18);
        assert_eq!(frame.polymer_sep(5, 6), 13);
        assert_eq!(frame.polymer_span_len(), 42);

        let encoded = frame.to_bytes();
        let decoded = AnchoredTorsionFrame::from_bytes(&encoded).expect("v3 from_bytes");
        assert_eq!(decoded, frame);

        let recon = decoded.reconstruct_full(&seq).expect("reconstruct_full");
        let rmsd_backbone = compute_backbone_rmsd(&orig_atoms, &recon);
        assert!(
            rmsd_backbone < 0.05,
            "Expected < 0.05 Å backbone RMSD across 30-residue gapped chain, got {rmsd_backbone}"
        );
        for r in 0..30 {
            let o_err = dist(orig_atoms[r].o, recon[r].o);
            assert!(
                o_err < 0.05,
                "Expected < 0.05 Å carbonyl O error at residue {r}, got {o_err}"
            );
        }
        let gap_dist = dist(recon[5].c, recon[6].n);
        assert!(
            (gap_dist - 18.0).abs() < 0.02,
            "Expected ~18.0 Å chain break across r=5->6, got {gap_dist}"
        );
        let step_24_25 = dist(recon[24].c, recon[25].n);
        assert!(
            (step_24_25 - BOND_LEN_C_N).abs() < 0.02,
            "Expected continuous 1.329 Å peptide bond at r=24->25, got {step_24_25}"
        );

        let (sub_seq, sub_frame) = decoded.slice_domain(&seq, 4..28).expect("slice_domain");
        assert_eq!(sub_frame.anchor_residues, vec![0, 2]);
        assert_eq!(sub_frame.gap_runs, vec![PolymerGapRun::new(2, 12)]);
        let sub_recon = sub_frame
            .reconstruct_full(&sub_seq)
            .expect("sub reconstruct");
        assert!(compute_backbone_rmsd(&orig_atoms[4..28], &sub_recon) < 0.05);
        assert!((dist(sub_recon[1].c, sub_recon[2].n) - 18.0).abs() < 0.02);

        let hinged = decoded
            .synthesize_hinged_variant(&seq)
            .expect("hinged variant");
        let hinged_atoms = hinged.reconstruct_full(&seq).expect("hinged reconstruct");
        assert!(
            (dist(hinged_atoms[5].c, hinged_atoms[6].n) - 18.0).abs() < 0.05,
            "Hinged variant must preserve 18.0 Å missing-loop jump"
        );
    }

    #[test]
    fn test_physical_break_at_anchor_multiple_25_is_recorded() {
        let seq: Vec<Residue> = (0..35).map(|i| Residue::ALL[i % 20]).collect();
        let angles: Vec<(f32, f32, f32)> = vec![(-60.0 * PI / 180.0, -45.0 * PI / 180.0, PI); 35];
        let mut atoms = synthesize_ideal_backbone(&seq, &angles);
        for atom in &mut atoms[25..] {
            for coord in [
                &mut atom.n,
                &mut atom.ca,
                &mut atom.c,
                &mut atom.o,
                &mut atom.cb,
            ] {
                coord[0] += 15.0;
            }
        }
        let frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("frame");
        assert_eq!(frame.anchor_residues, vec![0, 25]);
        assert_eq!(frame.gap_runs, vec![PolymerGapRun::new(25, 0)]);
        assert!(!frame.is_peptide_contiguous(24));
        let recon = frame.reconstruct_full(&seq).expect("recon");
        assert!(compute_backbone_rmsd(&atoms, &recon) < 0.05);
    }

    #[test]
    fn test_nerf_place_atom_collinear_and_non_finite_guards() {
        let geom = NerfBondGeometry::from_bond(BOND_LEN_CA_C, BOND_ANGLE_N_CA_C);
        let (sin_d, cos_d) = (0.7_f32).sin_cos();

        // 1. Collinear (atom_a, atom_b, atom_c) along X and along Y (testing axis selection branch)
        for (a, b, c) in [
            ([0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]),
            ([0.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 3.0, 0.0]),
            ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), // degenerate b == c
        ] {
            let d = nerf_place_atom_with_sincos(a, b, c, geom, sin_d, cos_d);
            assert!(
                d.iter().all(|v| v.is_finite()),
                "expected finite d, got {d:?}"
            );
            let placed_len = dist(c, d);
            assert!(
                (placed_len - BOND_LEN_CA_C).abs() < 1e-4,
                "expected bond length {BOND_LEN_CA_C}, got {placed_len}"
            );
        }

        // 2. Non-finite atom_a / atom_b with finite atom_c -> finite coordinate preserving bond_len
        let d_nan_ab = nerf_place_atom_with_sincos(
            [f32::NAN, 0.0, 0.0],
            [1.0, f32::INFINITY, 0.0],
            [2.0, 3.0, 4.0],
            geom,
            sin_d,
            cos_d,
        );
        assert!(d_nan_ab.iter().all(|v| v.is_finite()));
        assert!((dist([2.0, 3.0, 4.0], d_nan_ab) - BOND_LEN_CA_C).abs() < 1e-4);

        // 3. Non-finite atom_c -> deterministic finite fallback [0, 0, 0]
        let d_nan_c = nerf_place_atom_with_sincos(
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [f32::NAN, 0.0, 0.0],
            geom,
            sin_d,
            cos_d,
        );
        assert_eq!(d_nan_c, [0.0, 0.0, 0.0]);

        // 4. Non-finite trig/geometry with finite atom_c -> finite atom_c
        let d_nan_trig = nerf_place_atom_with_sincos(
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [3.0, 1.0, 2.0],
            geom,
            f32::NAN,
            cos_d,
        );
        assert_eq!(d_nan_trig, [3.0, 1.0, 2.0]);
    }

    #[test]
    fn test_terminal_psi_wrapping_preserves_sheet_ss_and_rama_basin() {
        // Beta-sheet geometry (phi = -120 deg, psi = +130 deg) has dihedral(N, CA, C, O) = -50 deg;
        // subtracting PI yields -230 deg < -PI, which must wrap to +130 deg before SS & Rama-basin encoding.
        let phi_sheet = -120.0 * PI / 180.0;
        let psi_sheet = 130.0 * PI / 180.0;
        let seq = vec![Residue::V; 6];
        let angles = vec![(phi_sheet, psi_sheet, PI); seq.len()];
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("frame");
        let last = frame.torsions.last().expect("last torsion");
        assert_eq!(last.secondary_structure(), SecondaryStructure::Sheet);
        assert_eq!(
            last.rama_basin,
            quantize_rama_basin(phi_sheet, psi_sheet),
            "C-terminal Ramachandran basin must match wrapped +130 deg psi"
        );
        let (_, sliced) = frame.slice_domain(&seq, 0..4).expect("slice");
        let sliced_last = sliced.torsions.last().expect("sliced last");
        assert_eq!(sliced_last.secondary_structure(), SecondaryStructure::Sheet);
        assert_eq!(
            sliced_last.rama_basin,
            quantize_rama_basin(phi_sheet, psi_sheet)
        );
    }

    #[test]
    fn test_classify_secondary_structure_wrapped_extended_beta_sheet_corners() {
        let deg = |d: f32| d * PI / 180.0;
        // Canonical antiparallel & parallel beta-sheets plus wrapped extended corners
        // (phi in [-180, -40], psi in [80, 180] U [-180, -160])
        for (phi_d, psi_d) in [
            (-139.0, 135.0),
            (-119.0, 113.0),
            (-175.0, 178.0),
            (-180.0, 180.0),
            (-180.0, -180.0),
            (-165.0, -175.0),
            (-140.0, -165.0),
            (-40.0, -160.0),
            (-55.0, 145.0),
        ] {
            assert_eq!(
                classify_secondary_structure(deg(phi_d), deg(psi_d)),
                SecondaryStructure::Sheet,
                "Expected Sheet at phi={phi_d} deg, psi={psi_d} deg"
            );
        }
        // Adjacent non-sheet boundaries, canonical Helix, Turn, Loop, and non-finite fail-closed
        assert_eq!(
            classify_secondary_structure(deg(-57.0), deg(-47.0)),
            SecondaryStructure::Helix
        );
        assert_eq!(
            classify_secondary_structure(deg(-60.0), deg(30.0)),
            SecondaryStructure::Turn
        );
        assert_eq!(
            classify_secondary_structure(deg(-140.0), deg(-159.0)),
            SecondaryStructure::Loop
        );
        assert_eq!(
            classify_secondary_structure(deg(-39.0), deg(135.0)),
            SecondaryStructure::Loop
        );
        assert_eq!(
            classify_secondary_structure(f32::NAN, deg(135.0)),
            SecondaryStructure::Loop
        );
        assert_eq!(
            classify_secondary_structure(deg(-120.0), f32::INFINITY),
            SecondaryStructure::Loop
        );
    }
}
