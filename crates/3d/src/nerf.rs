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

use bytemuck::Zeroable;
use pvault_core::types::{RamachandranClass, Residue, SecondaryStructure};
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
const MAX_PEPTIDE_BOND_GAP_SQ: f32 =
    MAX_PEPTIDE_BOND_GAP_ANGSTROMS * MAX_PEPTIDE_BOND_GAP_ANGSTROMS;

/// Bit 31 flag in the serialized `AnchoredTorsionFrame` header `num_res` word indicating
/// explicit 3-byte [`QuantizedBondAngleResiduals`].
pub const TORSION_FRAME_V2_RESIDUALS_FLAG: u32 = 0x8000_0000;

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
            Residue::C | Residue::S | Residue::T | Residue::V => 1,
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
            | Residue::U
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
}

/// 16-bit circular angle in $[-\pi, \pi)$ (`1 unit = pi / 32767 rad = 0.00549 deg`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QuantizedAngle(pub i16);

impl QuantizedAngle {
    #[inline]
    #[must_use]
    pub fn from_radians(rad: f32) -> Self {
        Self(quantize_angle(rad))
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
    ) -> Self {
        let phi_rad = if block_start > 0
            && dist_sq(atoms[block_start - 1].c, atoms[block_start].n) <= MAX_PEPTIDE_BOND_GAP_SQ
        {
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
        curr_atom: &BackboneResidueAtoms,
        next_atom: &BackboneResidueAtoms,
        default_geoms: &DefaultNerfGeometries,
        residual_pair: &mut [QuantizedBondAngleResiduals],
    ) -> (f32, f32) {
        let next_contiguous = dist_sq(curr_atom.c, next_atom.n) <= MAX_PEPTIDE_BOND_GAP_SQ;

        let psi_rad = dihedral_angle(self.n, self.ca, self.c, next_atom.n);
        let delta_c = if next_contiguous {
            interior_bond_angle(self.ca, self.c, next_atom.n) - BOND_ANGLE_CA_C_N
        } else {
            0.0
        };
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
        let delta_n_next = if next_contiguous {
            interior_bond_angle(self.c, next_n, next_atom.ca) - BOND_ANGLE_C_N_CA
        } else {
            0.0
        };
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

/// State 0 (Reference Conformation) anchored internal coordinate frame.
/// - `torsions.len() == seq_len` (1-to-1 lockstep with sequence residue index `r in 0..seq_len`).
/// - `anchors.len() == seq_len.div_ceil(ANCHOR_STRIDE)` (`K = 25 <= 32`).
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

    /// Serializes this `AnchoredTorsionFrame` into compact bytes (`~11-17 bytes/residue`) for Section 5 storage.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        debug_assert!(u32::try_from(self.torsions.len()).is_ok());
        debug_assert!(u32::try_from(self.anchors.len()).is_ok());
        debug_assert!(u32::try_from(self.chi_slab.len()).is_ok());
        debug_assert!(self.quality_q.is_empty() || self.quality_q.len() == self.torsions.len());
        #[expect(
            clippy::cast_possible_truncation,
            reason = "sequence, anchor, and chi_slab lengths fit in u32"
        )]
        let (num_res, num_anchors, num_chis) = (
            self.torsions.len() as u32,
            self.anchors.len() as u32,
            self.chi_slab.len() as u32,
        );

        let header_word0 = num_res | TORSION_FRAME_V2_RESIDUALS_FLAG;

        let anchor_bytes: &[u8] = bytemuck::cast_slice(&self.anchors);
        let torsion_bytes: &[u8] = bytemuck::cast_slice(&self.torsions);
        let chi_bytes: &[u8] = bytemuck::cast_slice(&self.chi_slab);
        let residual_bytes: &[u8] = bytemuck::cast_slice(&self.bond_residuals);
        let emit_quality = !self.torsions.is_empty() && self.quality_q.len() == self.torsions.len();
        let quality_len = if emit_quality {
            self.quality_q.len()
        } else {
            0
        };

        let mut out = Vec::with_capacity(
            12 + anchor_bytes.len()
                + torsion_bytes.len()
                + chi_bytes.len()
                + residual_bytes.len()
                + quality_len,
        );
        out.extend_from_slice(&header_word0.to_le_bytes());
        out.extend_from_slice(&num_anchors.to_le_bytes());
        out.extend_from_slice(&num_chis.to_le_bytes());
        out.extend_from_slice(anchor_bytes);
        out.extend_from_slice(torsion_bytes);
        out.extend_from_slice(chi_bytes);
        out.extend_from_slice(residual_bytes);
        if emit_quality {
            out.extend_from_slice(&self.quality_q);
        }
        out
    }

    /// Deserializes an `AnchoredTorsionFrame` from raw bytes.
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        if bytes.len() < 12 {
            anyhow::bail!("AnchoredTorsionFrame buffer too short (< 12B)");
        }
        let raw_word0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let num_res = (raw_word0 & !TORSION_FRAME_V2_RESIDUALS_FLAG) as usize;
        let num_anchors = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let num_chis = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;

        let anchor_byte_len = num_anchors
            .checked_mul(core::mem::size_of::<RigidAnchor>())
            .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame anchor byte length overflow"))?;
        let torsion_byte_len = num_res
            .checked_mul(core::mem::size_of::<QuantizedResidueTorsion>())
            .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame torsion byte length overflow"))?;
        let chi_byte_len = num_chis
            .checked_mul(core::mem::size_of::<i16>())
            .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame chi byte length overflow"))?;
        let residual_byte_len = num_res
            .checked_mul(core::mem::size_of::<QuantizedBondAngleResiduals>())
            .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame residual byte length overflow"))?;

        let base_len = 12usize
            .checked_add(anchor_byte_len)
            .and_then(|v| v.checked_add(torsion_byte_len))
            .and_then(|v| v.checked_add(chi_byte_len))
            .and_then(|v| v.checked_add(residual_byte_len))
            .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame base byte length overflow"))?;
        let with_quality_len = base_len
            .checked_add(num_res)
            .ok_or_else(|| anyhow::anyhow!("AnchoredTorsionFrame quality byte length overflow"))?;

        let has_quality = if bytes.len() == base_len {
            false
        } else if num_res > 0 && bytes.len() == with_quality_len {
            true
        } else {
            anyhow::bail!(
                "AnchoredTorsionFrame byte length mismatch: expected {base_len} or {with_quality_len}, got {}",
                bytes.len()
            );
        };

        let mut anchors = vec![RigidAnchor::zeroed(); num_anchors];
        bytemuck::cast_slice_mut(&mut anchors).copy_from_slice(&bytes[12..12 + anchor_byte_len]);

        let mut torsions = vec![QuantizedResidueTorsion::zeroed(); num_res];
        let t_start = 12 + anchor_byte_len;
        bytemuck::cast_slice_mut(&mut torsions)
            .copy_from_slice(&bytes[t_start..t_start + torsion_byte_len]);

        let mut chi_slab = vec![QuantizedAngle::default(); num_chis];
        let c_start = t_start + torsion_byte_len;
        bytemuck::cast_slice_mut(&mut chi_slab)
            .copy_from_slice(&bytes[c_start..c_start + chi_byte_len]);

        let mut bond_residuals = vec![QuantizedBondAngleResiduals::ZERO; num_res];
        let r_start = c_start + chi_byte_len;
        bytemuck::cast_slice_mut(&mut bond_residuals)
            .copy_from_slice(&bytes[r_start..r_start + residual_byte_len]);

        let quality_q = if has_quality {
            bytes[base_len..with_quality_len].to_vec()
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
            torsions,
            chi_offsets,
            chi_slab,
            bond_residuals,
            quality_q,
        })
    }

    /// Computes `(helix_pct, sheet_pct, coil_pct)` in `[0.0, 100.0]` from this torsion frame.
    /// `Loop` and `Turn` are grouped into `coil_pct`.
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
    /// `BackboneResidueAtoms` array (`residues.len() == atoms.len()`).
    pub fn from_cartesian(
        seq: &[Residue],
        atoms: &[BackboneResidueAtoms],
        chi_radians_per_res: Option<&[[f32; 4]]>,
    ) -> anyhow::Result<Self> {
        let n = seq.len();
        if atoms.len() != n {
            anyhow::bail!("Sequence length {n} != atom array length {}", atoms.len());
        }

        let num_anchors = n.div_ceil(ANCHOR_STRIDE);
        let anchors: Vec<RigidAnchor> = (0..num_anchors)
            .map(|a_idx| {
                let r = a_idx * ANCHOR_STRIDE;
                RigidAnchor {
                    n: atoms[r].n,
                    ca: atoms[r].ca,
                    c: atoms[r].c,
                }
            })
            .collect();

        let mut torsions = Vec::with_capacity(n);
        let mut chi_offsets = Vec::with_capacity(n);
        let mut chi_slab = Vec::with_capacity(n.saturating_mul(2));
        let mut bond_residuals = vec![QuantizedBondAngleResiduals::ZERO; n];
        let default_geoms = DefaultNerfGeometries::new();

        // Single-pass closed-loop (decoder-synchronized) NeRF extraction and torsion quantization:
        // Within each 25-residue anchor block, track the exact decoder backbone state `(curr_n, curr_ca, curr_c)`
        // and carry `curr_phi_rad` in a scalar register so `(phi, psi, omega)` are quantized on the fly
        // without allocating temporary `Vec<f32>` angle buffers.
        for (a_idx, anchor) in anchors.iter().enumerate() {
            let block_start = a_idx * ANCHOR_STRIDE;
            let block_end = ((a_idx + 1) * ANCHOR_STRIDE).min(n);
            let mut state = ClosedLoopAnchorState::from_anchor(anchor, atoms, block_start);

            for r in block_start..block_end {
                let phi_rad = state.phi_rad;
                let (psi_rad, omega_rad) = if r + 1 < block_end {
                    state.step_intra_block_residue(
                        &atoms[r],
                        &atoms[r + 1],
                        &default_geoms,
                        &mut bond_residuals[r..=r + 1],
                    )
                } else if let Some(next_anchor) = anchors.get(a_idx + 1) {
                    if dist_sq(atoms[r].c, next_anchor.n) <= MAX_PEPTIDE_BOND_GAP_SQ {
                        let delta_c = interior_bond_angle(state.ca, state.c, next_anchor.n)
                            - BOND_ANGLE_CA_C_N;
                        bond_residuals[r].d_theta_c = quantize_bond_angle_residual(delta_c);
                    }
                    (
                        dihedral_angle(state.n, state.ca, state.c, next_anchor.n),
                        dihedral_angle(state.ca, state.c, next_anchor.n, next_anchor.ca),
                    )
                } else {
                    (
                        dihedral_angle(state.n, state.ca, state.c, atoms[r].o) - PI,
                        PI,
                    )
                };

                let ss = classify_secondary_structure(phi_rad, psi_rad);
                let rama_class = RamachandranClass::classify(seq[r], seq.get(r + 1).copied());
                let chi_mask = ChiMask::for_residue(seq[r]);

                chi_offsets.push(u32::try_from(chi_slab.len())?);
                for c_idx in 0..chi_mask.count() {
                    let rad = chi_radians_per_res
                        .and_then(|v| v.get(r))
                        .map_or(PI / 3.0, |chis| chis[c_idx]);
                    chi_slab.push(QuantizedAngle::from_radians(rad));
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
            torsions,
            chi_offsets,
            chi_slab,
            bond_residuals,
            quality_q: Vec::new(),
        })
    }

    /// Synthesizes a smooth conformational hinge variant (`State 1`) directly in `self`'s (`State 0`)
    /// original crystal coordinate frame while preserving pre-hinge coordinates, `bond_residuals`,
    /// and sidechain `chi_slab` (`3D-04`).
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
        if n == 0 {
            return Ok(frame_1);
        }
        let hinge_start = n / 3;
        let hinge_end = (n * 2) / 3;
        let span = (hinge_end.saturating_sub(hinge_start)).max(1) as f32;
        for i in hinge_start..hinge_end {
            let phase = ((i - hinge_start) as f32) / span;
            let delta_rad = (phase * PI).sin() * (8.5 * PI / 180.0);
            let t = &mut frame_1.torsions[i];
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

        let start_anchor = hinge_start / ANCHOR_STRIDE;
        if start_anchor + 1 < frame_1.anchors.len() {
            let start_res = start_anchor * ANCHOR_STRIDE;
            let anchor0 = frame_1.anchors[start_anchor];
            let (mut curr_n, mut curr_ca, mut curr_c) = (anchor0.n, anchor0.ca, anchor0.c);
            for res_idx in start_res..(n - 1) {
                let t = &frame_1.torsions[res_idx];
                let (sin_psi, cos_psi) = t.psi.to_radians().sin_cos();
                let omega = t.omega.to_radians();
                (curr_n, curr_ca, curr_c) = frame_1.propagate_next_backbone_step(
                    res_idx,
                    [curr_n, curr_ca, curr_c],
                    sin_psi,
                    cos_psi,
                    omega,
                );
                if (res_idx + 1).is_multiple_of(ANCHOR_STRIDE) {
                    let next_a_idx = (res_idx + 1) / ANCHOR_STRIDE;
                    frame_1.anchors[next_a_idx] = RigidAnchor {
                        n: curr_n,
                        ca: curr_ca,
                        c: curr_c,
                    };
                }
            }
        }
        Ok(frame_1)
    }

    /// Re-anchors a domain sub-segment `range: Range<usize>` (`0 <= start < end <= len`) in
    /// $O(\text{domain\_len})$ time by reconstructing `[start..end)` from the nearest preceding
    /// 25-residue anchor checkpoint.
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
        let domain_atoms = self.reconstruct_segment(full_seq, range.clone())?;
        let domain_seq = full_seq[range.clone()].to_vec();
        let mut domain_frame = Self::from_cartesian(&domain_seq, &domain_atoms, None)?;
        if self.quality_q.len() == self.len() {
            domain_frame.quality_q = self.quality_q[range.clone()].to_vec();
        }
        for (dom_r, src_r) in range.enumerate() {
            let dst_start = domain_frame.chi_offsets[dom_r] as usize;
            let src_chis = self.chi_angles(src_r);
            domain_frame.chi_slab[dst_start..dst_start + src_chis.len()].copy_from_slice(src_chis);
        }
        Ok((domain_seq, domain_frame))
    }

    /// Forward Kinematics (`NeRF`): Reconstructs the entire protein backbone `[0..len)`
    /// by resetting to the exact `RigidAnchor` every `ANCHOR_STRIDE = 25` residues.
    pub fn reconstruct_full(&self, seq: &[Residue]) -> anyhow::Result<Vec<BackboneResidueAtoms>> {
        self.reconstruct_segment(seq, 0..self.len())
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

        let start_anchor_idx = range.start / ANCHOR_STRIDE;
        let end_anchor_idx = (range.end - 1) / ANCHOR_STRIDE;

        let geom_c_o = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
        let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
        let geom_ca_cb_pro = NerfBondGeometry::from_bond(BOND_LEN_CA_CB_PRO, BOND_ANGLE_N_C_CA_CB);
        let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();
        let (cb_pro_sin, cb_pro_cos) = DIHEDRAL_N_C_CA_CB_PRO.sin_cos();

        let mut out = Vec::with_capacity(range.len());

        for anchor_idx in start_anchor_idx..=end_anchor_idx {
            let block_start = anchor_idx * ANCHOR_STRIDE;
            let full_block_end = ((anchor_idx + 1) * ANCHOR_STRIDE).min(total_len);
            let block_end = full_block_end.min(range.end);

            let anchor = &self.anchors[anchor_idx];
            let mut curr_n = anchor.n;
            let mut curr_ca = anchor.ca;
            let mut curr_c = anchor.c;

            for (offset, (&res_aa, t)) in seq[block_start..block_end]
                .iter()
                .zip(&self.torsions[block_start..block_end])
                .enumerate()
            {
                let res_idx = block_start + offset;
                let psi = t.psi.to_radians();
                let omega = t.omega.to_radians();
                let (sin_psi, cos_psi) = psi.sin_cos();

                if res_idx >= range.start {
                    // Place carbonyl oxygen O_r using dihedral(N_r, Ca_r, C_r, O_r) = psi_r + PI:
                    // sin(psi + PI) = -sin(psi), cos(psi + PI) = -cos(psi)
                    let o_pos = nerf_place_atom_with_sincos(
                        curr_n, curr_ca, curr_c, geom_c_o, -sin_psi, -cos_psi,
                    );

                    // Place (2S) L-amino acid C_beta around (N_r, C_r, Ca_r), with Proline endocyclic geometry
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

                // Propagate to residue res_idx + 1 if within the same anchor block
                if res_idx + 1 < block_end {
                    let (next_n, next_ca, next_c) = self.propagate_next_backbone_step(
                        res_idx,
                        [curr_n, curr_ca, curr_c],
                        sin_psi,
                        cos_psi,
                        omega,
                    );
                    curr_n = next_n;
                    curr_ca = next_ca;
                    curr_c = next_c;
                }
            }

            // At internal anchor block boundaries (block_end == full_block_end and anchor_idx + 1 < anchors.len()),
            // synchronize the block-terminal carbonyl oxygen O_r directly with the next block's anchor nitrogen N_{r+1},
            // falling back to psi_r + PI only at the true chain C-terminus.
            if block_end == full_block_end
                && block_end > range.start
                && let Some(next_anchor) = self.anchors.get(anchor_idx + 1)
                && let Some(boundary_atom) = out.last_mut()
            {
                let boundary_psi = self.torsions[full_block_end - 1].psi.to_radians();
                let (sin_psi, cos_psi) = boundary_psi.sin_cos();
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

        let mut min_b = num_anchors;
        let mut max_b = 0usize;
        for &rel_pos_u16 in cand_flat {
            let rel_pos = usize::from(rel_pos_u16);
            if rel_pos >= sub_seq.len() {
                anyhow::bail!(
                    "Candidate offset {rel_pos} exceeds sub_seq len {}",
                    sub_seq.len()
                );
            }
            let frame_idx = frame_offset + rel_pos;
            let b = frame_idx / ANCHOR_STRIDE;
            let intra = frame_idx % ANCHOR_STRIDE;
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
            let block_start = b * ANCHOR_STRIDE;
            let max_intra = 31 - (mask.leading_zeros() as usize);
            let block_end = (block_start + max_intra + 1).min(total_len);
            let anchor = &self.anchors[b];
            let (mut curr_n, mut curr_ca, mut curr_c) = (anchor.n, anchor.ca, anchor.c);

            for res_idx in block_start..block_end {
                let intra = res_idx - block_start;
                if (mask & (1u32 << intra)) != 0 {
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
                    let omega = t.omega.to_radians();
                    (curr_n, curr_ca, curr_c) = self.propagate_next_backbone_step(
                        res_idx,
                        [curr_n, curr_ca, curr_c],
                        sin_psi,
                        cos_psi,
                        omega,
                    );
                }
            }
        }

        Ok(())
    }

    #[inline]
    fn propagate_next_backbone_step(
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
    let bc = normalize(sub(atom_c, atom_b));
    let ab = sub(atom_b, atom_a);
    let normal = normalize(cross(ab, bc));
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
#[must_use]
pub fn quantize_angle(rad: f32) -> i16 {
    // Wrap into [-PI, PI) and scale to [-32768, 32767]
    let mut wrapped = (rad + PI).rem_euclid(2.0 * PI) - PI;
    if wrapped >= PI {
        wrapped -= 2.0 * PI;
    }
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

#[inline]
#[must_use]
pub fn classify_secondary_structure(phi: f32, psi: f32) -> SecondaryStructure {
    let phi_deg = phi * 180.0 / PI;
    let psi_deg = psi * 180.0 / PI;
    if (-100.0..=-30.0).contains(&phi_deg) && (-70.0..=-10.0).contains(&psi_deg) {
        SecondaryStructure::Helix
    } else if (-170.0..=-70.0).contains(&phi_deg) && (80.0..=175.0).contains(&psi_deg) {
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

#[inline]
#[must_use]
pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
#[must_use]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

#[inline]
#[must_use]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

#[inline]
#[must_use]
pub fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub(a, b);
    dot(d, d)
}

#[inline]
#[must_use]
pub fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    dist_sq(a, b).sqrt()
}

#[inline]
#[must_use]
pub fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = dot(v, v).sqrt().max(1e-12);
    [v[0] / len, v[1] / len, v[2] / len]
}

pub use crate::metrics::*;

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
}
