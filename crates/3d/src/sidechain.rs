//! Canonical IUPAC All-Atom Heavy Sidechain Forward Kinematics, Proline Ring Closure,
//! and $O(M)$ Spatial-Hash Burial Ambient Occlusion (`pvault_3d::sidechain`).
//!
//! Reconstructs all non-hydrogen heavy atoms (`N`, `CA`, `C`, `O`, `CB` + sidechain trees,
//! tetrahedral/planar forks, and closed `Phe`/`Tyr`/`Trp`/`His`/`Pro` rings) from
//! [`BackboneResidueAtoms`] and [`AnchoredTorsionFrame::chi_slab`] using Engh & Huber (1991)
//! equilibrium geometry and Dunbrack (2011) backbone-independent modal rotamer fallbacks.

use crate::nerf::{
    AnchoredTorsionFrame, BOND_ANGLE_N_C_CA_CB, BOND_LEN_CA_CB_PRO, BackboneResidueAtoms, ChiMask,
    ChiModelState, DIHEDRAL_N_C_CA_CB_PRO, NerfBondGeometry, QuantizedAngle, cross, dist, dist_sq,
    dot, nerf_place_atom_precomputed, nerf_place_atom_with_sincos, sub,
};
use core::f32::consts::PI;
use pvault_core::types::Residue;

/// Maximum heavy atoms per canonical residue (`Trp` = 5 backbone + 9 indole = 14).
pub const MAX_RESIDUE_HEAVY_ATOMS: usize = 14;
/// Maximum intra-residue covalent bonds (`Trp` = 4 backbone + 11 sidechain/ring = 15).
pub const MAX_RESIDUE_BONDS: usize = 15;

/// Legacy quantized unmodeled-sidechain sentinel (`+pi/3 = +60.0 deg`, `QuantizedAngle(10_922)`)
/// written by pre-`INV-LANE1-CHI-MASK-1` `.p3d` v3 frames lacking flag `0x0004`.
///
/// Retained strictly for load-time legacy translation in `AnchoredTorsionFrame::from_bytes` and
/// `ConformationDelta::decode_rans_with_lut`; new frames encode unmodeled sidechain dihedrals
/// out-of-band via [`QuantizedAngle::UNMODELED`] (`i16::MIN`).
pub const DEFAULT_UNMODELED_CHI_Q: QuantizedAngle = QuantizedAngle(10_922);

const DEG_TO_RAD: f32 = PI / 180.0;
/// Exact IUPAC tetrahedral fork offset ($\pm 122.6^\circ$) around $sp^3$ branch centers.
const TETRA_BRANCH_RAD: f32 = 122.6 * DEG_TO_RAD;
const PRO_CG_ENDO_CHI1_RAD: f32 = 29.6 * DEG_TO_RAD;
const PRO_CG_ENDO_CHI2_RAD: f32 = -34.8 * DEG_TO_RAD;

const CYS_CB_SG_LEN_A: f32 = 1.808;
const CYS_CA_CB_SG_ANGLE_DEG: f32 = 114.1;
const HIS_CB_CG_LEN_A: f32 = 1.497;
const HIS_CA_CB_CG_ANGLE_DEG: f32 = 113.8;
const HIS_CG_ND1_LEN_A: f32 = 1.378;
const HIS_CB_CG_ND1_ANGLE_DEG: f32 = 122.7;
const HIS_CG_CD2_LEN_A: f32 = 1.354;
const HIS_CB_CG_CD2_ANGLE_DEG: f32 = 131.2;
const HIS_ND1_CE1_LEN_A: f32 = 1.321;
const HIS_CG_ND1_CE1_ANGLE_DEG: f32 = 109.3;
const HIS_CD2_NE2_LEN_A: f32 = 1.374;
const HIS_CG_CD2_NE2_ANGLE_DEG: f32 = 107.2;

/// Reconstructed Histidine imidazole metal-donor nitrogens (`ND1`, `NE2`) paired with their unit
/// outward in-plane $sp^2$ lone-pair bisector vectors for both `chi2` and its 180-degree
/// crystallographic ring-flip isomer `chi2 + pi` (Engh & Huber 1991; Word et al. 1999; Harding 2004/2006).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HisDonorAtoms {
    pub nd1: [f32; 3],
    pub ne2: [f32; 3],
    pub nd1_lone_pair: [f32; 3],
    pub ne2_lone_pair: [f32; 3],
    pub nd1_flip: [f32; 3],
    pub ne2_flip: [f32; 3],
    pub nd1_flip_lone_pair: [f32; 3],
    pub ne2_flip_lone_pair: [f32; 3],
}

#[derive(Copy, Clone)]
struct HisRingAtoms {
    cg: [f32; 3],
    nd1: [f32; 3],
    cd2: [f32; 3],
    ce1: [f32; 3],
    ne2: [f32; 3],
}

#[inline]
const fn is_finite_vec3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn validate_non_gly_sidechain_triad(bb: &BackboneResidueAtoms) -> Option<[f32; 3]> {
    if !is_finite_vec3(bb.n) || !is_finite_vec3(bb.ca) || dist_sq(bb.n, bb.ca) <= 1e-6 {
        return None;
    }
    let cb = if is_finite_vec3(bb.cb) && dist_sq(bb.cb, bb.ca) >= 0.25 {
        bb.cb
    } else if is_finite_vec3(bb.c) && dist_sq(bb.c, bb.ca) > 1e-6 {
        let triad_nc = cross(sub(bb.n, bb.ca), sub(bb.c, bb.ca));
        if dot(triad_nc, triad_nc) <= 1e-6 {
            return None;
        }
        let ideal = place(bb.n, bb.c, bb.ca, 1.521, 110.5, 122.5 * DEG_TO_RAD);
        if !is_finite_vec3(ideal) || dist_sq(ideal, bb.ca) < 0.25 {
            return None;
        }
        ideal
    } else {
        return None;
    };
    let triad_ncb = cross(sub(bb.ca, bb.n), sub(cb, bb.ca));
    (dot(triad_ncb, triad_ncb) > 1e-6).then_some(cb)
}

#[inline]
fn place_his_ring_atoms(
    n: [f32; 3],
    ca: [f32; 3],
    cb: [f32; 3],
    chi1_rad: f32,
    chi2_rad: f32,
) -> HisRingAtoms {
    let cg = place(n, ca, cb, HIS_CB_CG_LEN_A, HIS_CA_CB_CG_ANGLE_DEG, chi1_rad);
    let nd1 = place(
        ca,
        cb,
        cg,
        HIS_CG_ND1_LEN_A,
        HIS_CB_CG_ND1_ANGLE_DEG,
        chi2_rad,
    );
    let cd2 = place(
        ca,
        cb,
        cg,
        HIS_CG_CD2_LEN_A,
        HIS_CB_CG_CD2_ANGLE_DEG,
        chi2_rad + PI,
    );
    let ce1 = place(cb, cg, nd1, HIS_ND1_CE1_LEN_A, HIS_CG_ND1_CE1_ANGLE_DEG, PI);
    let ne2 = place(cb, cg, cd2, HIS_CD2_NE2_LEN_A, HIS_CG_CD2_NE2_ANGLE_DEG, PI);
    HisRingAtoms {
        cg,
        nd1,
        cd2,
        ce1,
        ne2,
    }
}

#[inline]
fn normalize_nonzero_vec3(v: [f32; 3]) -> Option<[f32; 3]> {
    let sq = dot(v, v);
    if !sq.is_finite() || sq <= 1e-6 {
        return None;
    }
    let inv = 1.0 / sq.sqrt();
    let out = [v[0] * inv, v[1] * inv, v[2] * inv];
    is_finite_vec3(out).then_some(out)
}

/// Zero-heap Engh & Huber (1991) reconstruction of a Cysteine `SG` atom from backbone triad
/// and `chi_1` (in radians), returning `None` on non-finite, `Cα`-only, or collinear triads.
#[inline]
#[must_use]
pub fn reconstruct_cys_sg(bb: &BackboneResidueAtoms, chi1_rad: f32) -> Option<[f32; 3]> {
    if !chi1_rad.is_finite() {
        return None;
    }
    let cb = validate_non_gly_sidechain_triad(bb)?;
    let sg = place(
        bb.n,
        bb.ca,
        cb,
        CYS_CB_SG_LEN_A,
        CYS_CA_CB_SG_ANGLE_DEG,
        chi1_rad,
    );
    is_finite_vec3(sg).then_some(sg)
}

#[derive(Copy, Clone)]
struct HisRingDonorPair {
    nd1: [f32; 3],
    ne2: [f32; 3],
    nd1_lone_pair: [f32; 3],
    ne2_lone_pair: [f32; 3],
}

#[inline]
fn extract_his_ring_donors(ring: HisRingAtoms) -> Option<HisRingDonorPair> {
    if !is_finite_vec3(ring.cg)
        || !is_finite_vec3(ring.nd1)
        || !is_finite_vec3(ring.cd2)
        || !is_finite_vec3(ring.ce1)
        || !is_finite_vec3(ring.ne2)
    {
        return None;
    }
    let nd1_a = sub(ring.nd1, ring.cg);
    let nd1_b = sub(ring.nd1, ring.ce1);
    let nd1_lone_pair = normalize_nonzero_vec3([
        nd1_a[0] + nd1_b[0],
        nd1_a[1] + nd1_b[1],
        nd1_a[2] + nd1_b[2],
    ])?;
    let ne2_a = sub(ring.ne2, ring.cd2);
    let ne2_b = sub(ring.ne2, ring.ce1);
    let ne2_lone_pair = normalize_nonzero_vec3([
        ne2_a[0] + ne2_b[0],
        ne2_a[1] + ne2_b[1],
        ne2_a[2] + ne2_b[2],
    ])?;
    Some(HisRingDonorPair {
        nd1: ring.nd1,
        ne2: ring.ne2,
        nd1_lone_pair,
        ne2_lone_pair,
    })
}

/// Zero-heap Engh & Huber (1991) reconstruction of Histidine imidazole `ND1`/`NE2` nitrogens and
/// outward in-plane $sp^2$ lone-pair bisectors for both `chi2` and its 180-degree flipped
/// isomer `chi2 + pi` (Word et al. 1999 *JMB*), returning `None` on degenerate/non-finite triads.
#[inline]
#[must_use]
pub fn reconstruct_his_nd1_ne2(
    bb: &BackboneResidueAtoms,
    chi1_rad: f32,
    chi2_rad: f32,
) -> Option<HisDonorAtoms> {
    if !chi1_rad.is_finite() || !chi2_rad.is_finite() {
        return None;
    }
    let cb = validate_non_gly_sidechain_triad(bb)?;
    let base = extract_his_ring_donors(place_his_ring_atoms(bb.n, bb.ca, cb, chi1_rad, chi2_rad))?;
    let flip = extract_his_ring_donors(place_his_ring_atoms(
        bb.n,
        bb.ca,
        cb,
        chi1_rad,
        chi2_rad + PI,
    ))?;
    Some(HisDonorAtoms {
        nd1: base.nd1,
        ne2: base.ne2,
        nd1_lone_pair: base.nd1_lone_pair,
        ne2_lone_pair: base.ne2_lone_pair,
        nd1_flip: flip.nd1,
        ne2_flip: flip.ne2,
        nd1_flip_lone_pair: flip.nd1_lone_pair,
        ne2_flip_lone_pair: flip.ne2_lone_pair,
    })
}

/// Returns `true` when `frame` matches `expected_len` and contains at least one authentically
/// modeled sidechain dihedral angle in `chi_slab` (`q != QuantizedAngle::UNMODELED`, distinguishing
/// all-atom models from backbone-only traces without colliding with `+60.000 deg` rotamers).
#[inline]
#[must_use]
pub fn frame_has_authentic_sidechain_chis(
    frame: &AnchoredTorsionFrame,
    expected_len: usize,
) -> bool {
    frame.torsions.len() == expected_len
        && frame.chi_offsets.len() == expected_len
        && !frame.chi_slab.is_empty()
        && frame.chi_slab.iter().any(|q| q.is_modeled())
}

#[inline]
fn safe_frame_chi_slice(
    frame: &AnchoredTorsionFrame,
    expected_len: usize,
    idx: usize,
) -> Option<&[QuantizedAngle]> {
    if frame.torsions.len() != expected_len
        || frame.chi_offsets.len() != expected_len
        || idx >= expected_len
    {
        return None;
    }
    let start = usize::try_from(frame.chi_offsets[idx]).ok()?;
    let count = frame.torsions[idx].chi_mask().count();
    let end = start.checked_add(count)?;
    (end <= frame.chi_slab.len()).then(|| &frame.chi_slab[start..end])
}

/// Extracts per-residue sidechain $\chi$ angles in radians from `frame.chi_angles(idx)` via
/// [`ChiModelState`], mapping [`ChiModelState::Unmodeled`] (`QuantizedAngle::UNMODELED`) to
/// `f32::NAN` so [`reconstruct_residue_heavy_atoms`] falls back per-angle to Dunbrack (2011)
/// modal rotamers (`INV-S1B-2`, `INV-LANE1-CHI-MASK-1`). Returns `None` when no modeled dihedral
/// exists at `idx`.
#[inline]
pub(crate) fn extract_modeled_chi_radians_into<'a>(
    frame: &AnchoredTorsionFrame,
    idx: usize,
    buf: &'a mut [f32; 4],
) -> Option<&'a [f32]> {
    let q_slice = frame.chi_angles(idx);
    if q_slice.is_empty() {
        return None;
    }
    let cnt = q_slice.len().min(4);
    let mut any_modeled = false;
    for (dst, &q) in buf.iter_mut().zip(q_slice.iter().take(cnt)) {
        match q.to_chi_model_state() {
            ChiModelState::Modeled(rad) => {
                *dst = rad;
                any_modeled = true;
            }
            ChiModelState::Unmodeled => {
                *dst = f32::NAN;
            }
        }
    }
    any_modeled.then_some(&buf[..cnt])
}

/// Safely reconstructs Cysteine $S_\gamma$ from `AnchoredTorsionFrame::chi_slab` at `idx`,
/// returning `None` on length mismatch, out-of-bounds/overflowing offsets, or unmodeled `chi_1`.
#[inline]
#[must_use]
pub fn try_reconstruct_cys_sg_from_frame(
    bb: &BackboneResidueAtoms,
    frame: &AnchoredTorsionFrame,
    expected_len: usize,
    idx: usize,
) -> Option<[f32; 3]> {
    let chis = safe_frame_chi_slice(frame, expected_len, idx)?;
    let ChiModelState::Modeled(chi1_rad) = chis.first()?.to_chi_model_state() else {
        return None;
    };
    reconstruct_cys_sg(bb, chi1_rad)
}

/// Safely reconstructs Histidine `ND1`/`NE2` + lone-pair vectors from `AnchoredTorsionFrame::chi_slab`
/// at `idx`, returning `None` on length mismatch, out-of-bounds offsets, or if *either* `chi_1` or
/// `chi_2` is [`ChiModelState::Unmodeled`] (catching `CG`-only truncated His sidechains while
/// faithfully reconstructing real `+60.000 deg` `gauche+` rotamers).
#[inline]
#[must_use]
pub fn try_reconstruct_his_nd1_ne2_from_frame(
    bb: &BackboneResidueAtoms,
    frame: &AnchoredTorsionFrame,
    expected_len: usize,
    idx: usize,
) -> Option<HisDonorAtoms> {
    let chis = safe_frame_chi_slice(frame, expected_len, idx)?;
    if chis.len() < 2 {
        return None;
    }
    let (ChiModelState::Modeled(chi1_rad), ChiModelState::Modeled(chi2_rad)) =
        (chis[0].to_chi_model_state(), chis[1].to_chi_model_state())
    else {
        return None;
    };
    reconstruct_his_nd1_ne2(bb, chi1_rad, chi2_rad)
}

/// Closed chemical element discriminator for protein heavy atoms (`size_of == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AtomElement {
    Carbon = 0,
    Nitrogen = 1,
    Oxygen = 2,
    Sulfur = 3,
    Selenium = 4,
}

impl AtomElement {
    /// Canonical Bondi (1964) van der Waals atomic radius in Angstroms.
    #[inline]
    #[must_use]
    pub const fn vdw_radius(self) -> f32 {
        match self {
            Self::Carbon => 1.70,
            Self::Nitrogen => 1.55,
            Self::Oxygen => 1.52,
            Self::Sulfur => 1.80,
            Self::Selenium => 1.90,
        }
    }

    /// Standard uppercase wwPDB / `mmCIF` `_atom_site.type_symbol` element code.
    #[inline]
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Carbon => "C",
            Self::Nitrogen => "N",
            Self::Oxygen => "O",
            Self::Sulfur => "S",
            Self::Selenium => "SE",
        }
    }
}

/// Role-aware heteroatom tag encoded in the upper nibble (`0xF0`, bits `4..7`) of
/// `RibbonVertex::flags` (`INV-HETEROATOM-PROPERTY-PRESERVE`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum VertexHeteroatomTag {
    #[default]
    NoneOrCarbon = 0,
    MainChainN = 1,
    MainChainO = 2,
    SidechainN = 3,
    SidechainO = 4,
    SidechainS = 5,
    SidechainSe = 6,
}

impl VertexHeteroatomTag {
    #[inline]
    #[must_use]
    pub const fn from_flags_byte(flags: u8) -> Self {
        match (flags >> 4) & 0x0F {
            1 => Self::MainChainN,
            2 => Self::MainChainO,
            3 => Self::SidechainN,
            4 => Self::SidechainO,
            5 => Self::SidechainS,
            6 => Self::SidechainSe,
            _ => Self::NoneOrCarbon,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_flags_nibble(self) -> u8 {
        (self as u8) << 4
    }

    #[inline]
    #[must_use]
    pub const fn is_main_chain_heteroatom(self) -> bool {
        matches!(self, Self::MainChainN | Self::MainChainO)
    }

    /// Canonical CPK accent RGB (`0.0..=1.0`) for heteroatom rendering.
    #[inline]
    #[must_use]
    pub const fn cpk_rgb(self) -> Option<[f32; 3]> {
        match self {
            Self::NoneOrCarbon => None,
            Self::MainChainN | Self::SidechainN => Some([0.231, 0.510, 0.965]),
            Self::MainChainO | Self::SidechainO => Some([0.937, 0.267, 0.267]),
            Self::SidechainS => Some([0.918, 0.702, 0.031]),
            Self::SidechainSe => Some([0.950, 0.550, 0.140]),
        }
    }
}

/// Single reconstructed heavy atom inside a residue or chain CSR arena.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PlacedHeavyAtom {
    pub pos: [f32; 3],
    /// 4-character PDB atom alignment label (e.g. `" N  "`, `" CA "`, `" CG1"`).
    pub pdb_label: &'static str,
    /// Trimmed IUPAC atom name for `mmCIF` `_atom_site.label_atom_id` (e.g. `"N"`, `"CA"`, `"CG1"`).
    pub cif_name: &'static str,
    pub element: AtomElement,
    pub hetero_tag: VertexHeteroatomTag,
    pub vdw_radius: f32,
    pub col_idx: u16,
    pub is_main_chain: bool,
    pub ao_byte: u8,
}

impl PlacedHeavyAtom {
    #[inline]
    const fn empty() -> Self {
        Self {
            pos: [0.0; 3],
            pdb_label: " C  ",
            cif_name: "C",
            element: AtomElement::Carbon,
            hetero_tag: VertexHeteroatomTag::NoneOrCarbon,
            vdw_radius: 1.70,
            col_idx: 0,
            is_main_chain: false,
            ao_byte: 255,
        }
    }
}

/// Covalent bond connecting two atoms in [`ReconstructedChainAtoms::atoms`] (or local residue slots).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CovalentBond {
    pub atom_a: u32,
    pub atom_b: u32,
    /// `true` for backbone/peptide bonds (`r = 0.25 A`), `false` for sidechain/CA-bridge bonds.
    pub is_main_chain: bool,
    /// `true` when bridging adjacent $C_\alpha$ atoms across a chain break (`3.6 A..6.0 A`, `r = 0.18 A`).
    pub is_ca_trace_bridge: bool,
}

/// Stack-allocated all-atom heavy representation of a single residue (zero heap allocation).
#[derive(Copy, Clone, Debug)]
pub struct ResidueAllAtoms {
    pub atoms: [PlacedHeavyAtom; MAX_RESIDUE_HEAVY_ATOMS],
    pub atom_count: u8,
    pub bonds: [(u8, u8, bool); MAX_RESIDUE_BONDS],
    pub bond_count: u8,
}

impl ResidueAllAtoms {
    #[inline]
    fn new() -> Self {
        Self {
            atoms: [PlacedHeavyAtom::empty(); MAX_RESIDUE_HEAVY_ATOMS],
            atom_count: 0,
            bonds: [(0, 0, false); MAX_RESIDUE_BONDS],
            bond_count: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn atom_slice(&self) -> &[PlacedHeavyAtom] {
        &self.atoms[..usize::from(self.atom_count)]
    }

    #[inline]
    #[must_use]
    pub fn bond_slice(&self) -> &[(u8, u8, bool)] {
        &self.bonds[..usize::from(self.bond_count)]
    }

    #[inline]
    fn push_atom(&mut self, atom: PlacedHeavyAtom) -> u8 {
        let idx = usize::from(self.atom_count);
        if idx < MAX_RESIDUE_HEAVY_ATOMS {
            self.atoms[idx] = atom;
            self.atom_count += 1;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "idx < MAX_RESIDUE_HEAVY_ATOMS (14), fits in u8"
        )]
        let out = idx as u8;
        out
    }

    #[inline]
    fn push_bond(&mut self, a: u8, b: u8, is_main_chain: bool) {
        let idx = usize::from(self.bond_count);
        if idx < MAX_RESIDUE_BONDS {
            self.bonds[idx] = (a, b, is_main_chain);
            self.bond_count += 1;
        }
    }
}

/// Flat CSR-style all-atom heavy chain container (zero `Vec<Vec<T>>`).
#[derive(Clone, Debug, Default)]
pub struct ReconstructedChainAtoms {
    pub atoms: Vec<PlacedHeavyAtom>,
    /// Length `n_res + 1` CSR offsets into `atoms` for each residue `0..n_res`.
    pub res_atom_offsets: Vec<u32>,
    /// Per-residue $C_\alpha$ local burial AO byte (`1..=255`).
    pub residue_ca_ao_bytes: Vec<u8>,
    pub bonds: Vec<CovalentBond>,
}

/// Encodes an Ambient Occlusion factor `ao` in `[0.35, 1.0]` into `ao_byte` (`1..=255`).
#[inline]
#[must_use]
pub fn encode_ao_byte(ao: f32) -> u8 {
    let clamped = if ao.is_finite() {
        ao.clamp(0.35, 1.0)
    } else {
        1.0
    };
    let scaled = (((clamped - 0.35) / 0.65) * 254.0).round() + 1.0;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scaled AO value is explicitly clamped to [1.0, 255.0] before u8 cast"
    )]
    let out = scaled.clamp(1.0, 255.0) as u8;
    out
}

/// Decodes `ao_byte` (`0` = default `1.0`; `1..=255` = `[0.35, 1.0]`).
#[inline]
#[must_use]
pub fn decode_ao_byte(ao_byte: u8) -> f32 {
    if ao_byte == 0 {
        1.0
    } else {
        0.35 + ((f32::from(ao_byte - 1) / 254.0) * 0.65)
    }
}

/// Dunbrack (2011) modal rotamer angles `(chi_1, chi_2, chi_3, chi_4)` in radians for unmodeled
/// traces and threaded construct mutations (`gauche-` `-65 deg` dominant `chi_1` rotamer).
#[inline]
#[must_use]
pub const fn dunbrack_modal_chis(res: Residue) -> [f32; 4] {
    match res {
        Residue::P => [PRO_CG_ENDO_CHI1_RAD, PRO_CG_ENDO_CHI2_RAD, 0.0, 0.0],
        Residue::V => [175.0 * DEG_TO_RAD, 0.0, 0.0, 0.0],
        Residue::S => [65.0 * DEG_TO_RAD, 0.0, 0.0, 0.0],
        Residue::T => [-60.0 * DEG_TO_RAD, 0.0, 0.0, 0.0],
        Residue::F | Residue::Y | Residue::W => [-65.0 * DEG_TO_RAD, 90.0 * DEG_TO_RAD, 0.0, 0.0],
        Residue::H => [-65.0 * DEG_TO_RAD, -75.0 * DEG_TO_RAD, 0.0, 0.0],
        Residue::D => [-70.0 * DEG_TO_RAD, -15.0 * DEG_TO_RAD, 0.0, 0.0],
        Residue::N => [-70.0 * DEG_TO_RAD, -35.0 * DEG_TO_RAD, 0.0, 0.0],
        Residue::E | Residue::Q | Residue::Z => [
            -65.0 * DEG_TO_RAD,
            180.0 * DEG_TO_RAD,
            -60.0 * DEG_TO_RAD,
            0.0,
        ],
        Residue::M => [
            -65.0 * DEG_TO_RAD,
            180.0 * DEG_TO_RAD,
            -65.0 * DEG_TO_RAD,
            0.0,
        ],
        Residue::K | Residue::O | Residue::R => [
            -65.0 * DEG_TO_RAD,
            180.0 * DEG_TO_RAD,
            180.0 * DEG_TO_RAD,
            180.0 * DEG_TO_RAD,
        ],
        _ => [-65.0 * DEG_TO_RAD, 175.0 * DEG_TO_RAD, 0.0, 0.0],
    }
}

#[inline]
fn place(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    len: f32,
    angle_deg: f32,
    dih_rad: f32,
) -> [f32; 3] {
    nerf_place_atom_precomputed(
        a,
        b,
        c,
        NerfBondGeometry::from_bond(len, angle_deg * DEG_TO_RAD),
        dih_rad,
    )
}

#[inline]
fn side_atom(
    pos: [f32; 3],
    pdb_label: &'static str,
    cif_name: &'static str,
    element: AtomElement,
    col_idx: u16,
) -> PlacedHeavyAtom {
    let hetero_tag = match element {
        AtomElement::Carbon => VertexHeteroatomTag::NoneOrCarbon,
        AtomElement::Nitrogen => VertexHeteroatomTag::SidechainN,
        AtomElement::Oxygen => VertexHeteroatomTag::SidechainO,
        AtomElement::Sulfur => VertexHeteroatomTag::SidechainS,
        AtomElement::Selenium => VertexHeteroatomTag::SidechainSe,
    };
    PlacedHeavyAtom {
        pos,
        pdb_label,
        cif_name,
        element,
        hetero_tag,
        vdw_radius: element.vdw_radius(),
        col_idx,
        is_main_chain: false,
        ao_byte: 255,
    }
}

#[inline]
#[must_use]
pub(crate) const fn ca_placed_heavy_atom(col_idx: u16, pos: [f32; 3]) -> PlacedHeavyAtom {
    PlacedHeavyAtom {
        pos,
        pdb_label: " CA ",
        cif_name: "CA",
        element: AtomElement::Carbon,
        hetero_tag: VertexHeteroatomTag::NoneOrCarbon,
        vdw_radius: AtomElement::Carbon.vdw_radius(),
        col_idx,
        is_main_chain: true,
        ao_byte: 255,
    }
}

#[inline]
fn push_backbone_heavy_atoms(
    out: &mut ResidueAllAtoms,
    col_idx: u16,
    bb: &BackboneResidueAtoms,
) -> (u8, u8) {
    let n_idx = out.push_atom(PlacedHeavyAtom {
        pos: bb.n,
        pdb_label: " N  ",
        cif_name: "N",
        element: AtomElement::Nitrogen,
        hetero_tag: VertexHeteroatomTag::MainChainN,
        vdw_radius: AtomElement::Nitrogen.vdw_radius(),
        col_idx,
        is_main_chain: true,
        ao_byte: 255,
    });
    let ca_idx = out.push_atom(ca_placed_heavy_atom(col_idx, bb.ca));
    let c_idx = out.push_atom(PlacedHeavyAtom {
        pos: bb.c,
        pdb_label: " C  ",
        cif_name: "C",
        element: AtomElement::Carbon,
        hetero_tag: VertexHeteroatomTag::NoneOrCarbon,
        vdw_radius: AtomElement::Carbon.vdw_radius(),
        col_idx,
        is_main_chain: true,
        ao_byte: 255,
    });
    let o_idx = out.push_atom(PlacedHeavyAtom {
        pos: bb.o,
        pdb_label: " O  ",
        cif_name: "O",
        element: AtomElement::Oxygen,
        hetero_tag: VertexHeteroatomTag::MainChainO,
        vdw_radius: AtomElement::Oxygen.vdw_radius(),
        col_idx,
        is_main_chain: true,
        ao_byte: 255,
    });
    out.push_bond(n_idx, ca_idx, true);
    out.push_bond(ca_idx, c_idx, true);
    out.push_bond(c_idx, o_idx, true);
    (n_idx, ca_idx)
}

#[inline]
fn push_non_gly_cb(
    out: &mut ResidueAllAtoms,
    res: Residue,
    col_idx: u16,
    ca_idx: u8,
    bb: &BackboneResidueAtoms,
) -> Option<(u8, [f32; 3])> {
    if res == Residue::G {
        return None;
    }
    let cb_pos = resolve_non_gly_cb(res, bb);
    let cb_idx = out.push_atom(side_atom(
        cb_pos,
        " CB ",
        "CB",
        AtomElement::Carbon,
        col_idx,
    ));
    out.push_bond(ca_idx, cb_idx, false);
    Some((cb_idx, cb_pos))
}

/// Reconstructs heavy mainchain (`N, CA, C, O`) plus $C_\beta$ (`CB` for non-Glycine) without
/// reading sidechain $\chi$ rotamers or evaluating sidechain trigonometry.
#[must_use]
pub(crate) fn reconstruct_residue_heavy_backbone(
    res_raw: Residue,
    col_idx: u16,
    bb: &BackboneResidueAtoms,
) -> ResidueAllAtoms {
    let res = canonicalize_sidechain_residue(res_raw);
    let mut out = ResidueAllAtoms::new();
    let (_n_idx, ca_idx) = push_backbone_heavy_atoms(&mut out, col_idx, bb);
    let _ = push_non_gly_cb(&mut out, res, col_idx, ca_idx, bb);
    out
}

/// Closed 2-variant build policy governing whether [`append_sidechain_beyond_cb`] fills unmodeled
/// dihedrals via Dunbrack (2011) modal fallbacks or emits strictly the contiguous modeled prefix.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SidechainBuildMode {
    /// Emit all canonical heavy atoms, snapping non-closing Proline rings to Dunbrack `Cγ-endo`.
    FullWithDunbrackFallback,
    /// Emit strictly heavy atoms uniquely determined by contiguous modeled `chi_1..chi_k` (`0..=4`),
    /// never synthesizing Dunbrack fallbacks and verifying finite coordinates before pushing.
    StrictModeledPrefix { modeled_chis: u8 },
}

impl SidechainBuildMode {
    #[inline]
    const fn modeled_prefix_len(self) -> u8 {
        match self {
            Self::FullWithDunbrackFallback => 4,
            Self::StrictModeledPrefix { modeled_chis } => modeled_chis,
        }
    }

    #[inline]
    const fn is_strict(self) -> bool {
        matches!(self, Self::StrictModeledPrefix { .. })
    }
}

#[derive(Copy, Clone, Debug)]
struct ModeledChiPrefix {
    chis: [f32; 4],
    len: u8,
}

#[inline]
fn is_valid_sidechain_triad(n: [f32; 3], ca: [f32; 3], cb: [f32; 3]) -> bool {
    if !is_finite_vec3(n)
        || !is_finite_vec3(ca)
        || !is_finite_vec3(cb)
        || dist_sq(n, ca) <= 1e-6
        || dist_sq(cb, ca) < 0.25
    {
        return false;
    }
    let triad = cross(sub(ca, n), sub(cb, ca));
    let sq = dot(triad, triad);
    sq.is_finite() && sq > 1e-6
}

#[inline]
fn accept_sidechain_group(mode: SidechainBuildMode, pts: &[[f32; 3]]) -> bool {
    !mode.is_strict() || pts.iter().all(|&p| is_finite_vec3(p))
}

#[inline]
fn extract_contiguous_modeled_chi_prefix(
    res: Residue,
    frame: &AnchoredTorsionFrame,
    expected_chain_len: usize,
    idx0: usize,
) -> ModeledChiPrefix {
    let mut out = ModeledChiPrefix {
        chis: [0.0_f32; 4],
        len: 0,
    };
    let max_for_res = ChiMask::for_residue(res).count();
    if max_for_res == 0 {
        return out;
    }
    let Some(q_slice) = safe_frame_chi_slice(frame, expected_chain_len, idx0) else {
        return out;
    };
    let limit = q_slice.len().min(max_for_res).min(4);
    for &q in q_slice.iter().take(limit) {
        match q.to_chi_model_state() {
            ChiModelState::Modeled(rad) if rad.is_finite() => {
                let slot = usize::from(out.len);
                out.chis[slot] = rad;
                out.len += 1;
            }
            ChiModelState::Modeled(_) | ChiModelState::Unmodeled => break,
        }
    }
    out
}

/// Reconstructs heavy backbone (`N, CA, C, O`), $C_\beta$ (`CB` for non-Glycine), and strictly the
/// sidechain heavy atoms uniquely determined by the maximal contiguous modeled prefix `chi_1..chi_k`
/// stored in `frame` at `idx0` (`INV-CF-TEMPLATE-MODELED-SIDECHAINS-1`).
///
/// Unlike [`reconstruct_residue_heavy_atoms`], this zero-allocation builder **never** synthesizes
/// Dunbrack (2011) modal rotamer fallbacks for unmodeled dihedrals or non-closing Proline rings,
/// restricts ambiguous/non-canonical codes (`B, Z, J, O, X`) strictly to backbone + `CB`, and
/// validates finite coordinates before emitting any sidechain atom group.
#[must_use]
pub fn reconstruct_modeled_residue_heavy_atoms(
    res: Residue,
    col_idx: u16,
    bb: &BackboneResidueAtoms,
    frame: &AnchoredTorsionFrame,
    expected_chain_len: usize,
    idx0: usize,
) -> ResidueAllAtoms {
    let mut out = ResidueAllAtoms::new();
    let (n_idx, ca_idx) = push_backbone_heavy_atoms(&mut out, col_idx, bb);
    let Some((cb_idx, cb_pos)) = push_non_gly_cb(&mut out, res, col_idx, ca_idx, bb) else {
        return out;
    };
    if matches!(
        res,
        Residue::A | Residue::B | Residue::Z | Residue::J | Residue::O | Residue::X
    ) {
        return out;
    }

    let prefix = extract_contiguous_modeled_chi_prefix(res, frame, expected_chain_len, idx0);
    if prefix.len == 0 || !is_valid_sidechain_triad(bb.n, bb.ca, cb_pos) {
        return out;
    }

    let parent = SidechainBranchParent {
        res,
        col: col_idx,
        n_idx,
        cb_idx,
        n: bb.n,
        ca: bb.ca,
        cb: cb_pos,
        chis: prefix.chis,
        mode: SidechainBuildMode::StrictModeledPrefix {
            modeled_chis: prefix.len,
        },
    };
    append_sidechain_beyond_cb(&mut out, &parent);
    out
}

/// Reconstructs all canonical heavy atoms and intra-residue covalent bonds for a single residue.
///
/// If `res != Residue::G` and `bb.cb` is collapsed onto `bb.ca` (e.g., when threading a non-Gly
/// construct mutation onto a native Glycine backbone slot), `CB` is automatically placed at its
/// canonical `(2S)` L-amino acid position (`+122.5 deg`, or `+114.0 deg` for Proline).
#[must_use]
pub fn reconstruct_residue_heavy_atoms(
    res_raw: Residue,
    col_idx: u16,
    bb: &BackboneResidueAtoms,
    chis_opt: Option<&[f32]>,
) -> ResidueAllAtoms {
    let res = canonicalize_sidechain_residue(res_raw);
    let mut out = ResidueAllAtoms::new();
    let (n_idx, ca_idx) = push_backbone_heavy_atoms(&mut out, col_idx, bb);
    let Some((cb_idx, cb_pos)) = push_non_gly_cb(&mut out, res, col_idx, ca_idx, bb) else {
        return out;
    };
    if res == Residue::A {
        return out;
    }

    let modal = dunbrack_modal_chis(res);
    let mut chis = modal;
    if let Some(src) = chis_opt {
        let need = ChiMask::for_residue(res).count();
        if src.len() >= need {
            for (dst, &val) in chis.iter_mut().zip(src.iter().take(need)) {
                if val.is_finite() {
                    *dst = val;
                }
            }
        }
    }

    let parent = SidechainBranchParent {
        res,
        col: col_idx,
        n_idx,
        cb_idx,
        n: bb.n,
        ca: bb.ca,
        cb: cb_pos,
        chis,
        mode: SidechainBuildMode::FullWithDunbrackFallback,
    };
    append_sidechain_beyond_cb(&mut out, &parent);
    out
}

#[inline]
const fn canonicalize_sidechain_residue(res: Residue) -> Residue {
    match res {
        Residue::B => Residue::N,
        Residue::Z => Residue::Q,
        Residue::J => Residue::L,
        Residue::O => Residue::K,
        Residue::X => Residue::A,
        other => other,
    }
}

#[inline]
fn has_non_degenerate_ncac_triad(bb: &BackboneResidueAtoms) -> bool {
    if !is_finite_vec3(bb.n)
        || !is_finite_vec3(bb.ca)
        || !is_finite_vec3(bb.c)
        || dist_sq(bb.n, bb.ca) <= 1e-6
        || dist_sq(bb.c, bb.ca) <= 1e-6
    {
        return false;
    }
    let triad_nc = cross(sub(bb.n, bb.ca), sub(bb.c, bb.ca));
    let sq = dot(triad_nc, triad_nc);
    sq.is_finite() && sq > 1e-6
}

#[inline]
fn resolve_non_gly_cb(res: Residue, bb: &BackboneResidueAtoms) -> [f32; 3] {
    if res == Residue::P {
        let valid_existing_cb = is_finite_vec3(bb.cb) && dist_sq(bb.cb, bb.ca) >= 0.25;
        if valid_existing_cb
            && is_finite_vec3(bb.n)
            && is_finite_vec3(bb.ca)
            && dist_sq(bb.n, bb.ca) > 1e-6
        {
            // Preserve authentic experimental/NeRF Proline CB unless it was placed with wide acyclic angle
            let cos_ncacb = dot(
                crate::nerf::normalize(sub(bb.n, bb.ca)),
                crate::nerf::normalize(sub(bb.cb, bb.ca)),
            )
            .clamp(-1.0, 1.0);
            if cos_ncacb.acos() <= (107.5 * DEG_TO_RAD) {
                return bb.cb;
            }
        }
        if has_non_degenerate_ncac_triad(bb) {
            let geom = NerfBondGeometry::from_bond(BOND_LEN_CA_CB_PRO, BOND_ANGLE_N_C_CA_CB);
            let (sin_d, cos_d) = DIHEDRAL_N_C_CA_CB_PRO.sin_cos();
            return nerf_place_atom_with_sincos(bb.n, bb.c, bb.ca, geom, sin_d, cos_d);
        }
        return bb.cb;
    }
    if is_finite_vec3(bb.cb) && dist_sq(bb.cb, bb.ca) >= 0.25 {
        bb.cb
    } else if has_non_degenerate_ncac_triad(bb) {
        place(bb.n, bb.c, bb.ca, 1.521, 110.5, 122.5 * DEG_TO_RAD)
    } else {
        bb.cb
    }
}

fn append_sidechain_beyond_cb(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    if parent.mode.modeled_prefix_len() == 0 {
        return;
    }
    match parent.res {
        Residue::S | Residue::C | Residue::U | Residue::V | Residue::T => {
            append_single_chi_sidechain(out, parent);
        }
        Residue::I | Residue::L => {
            append_branched_aliphatic_sidechain(out, parent);
        }
        Residue::P => append_proline_ring(out, parent),
        Residue::D | Residue::N | Residue::E | Residue::Q => {
            append_carboxyl_or_amide_sidechain(out, parent);
        }
        Residue::M | Residue::K | Residue::R => {
            append_linear_basic_or_thioether_sidechain(out, parent);
        }
        Residue::F | Residue::Y | Residue::H | Residue::W => {
            append_aromatic_ring_sidechain(out, parent);
        }
        _ => {}
    }
}

#[derive(Copy, Clone)]
struct SidechainBranchParent {
    res: Residue,
    col: u16,
    n_idx: u8,
    cb_idx: u8,
    n: [f32; 3],
    ca: [f32; 3],
    cb: [f32; 3],
    chis: [f32; 4],
    mode: SidechainBuildMode,
}

fn append_single_chi_sidechain(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        res,
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    match res {
        Residue::S => {
            let og = place(n, ca, cb, 1.417, 110.8, chis[0]);
            if accept_sidechain_group(mode, &[og]) {
                let og_i = out.push_atom(side_atom(og, " OG ", "OG", AtomElement::Oxygen, col));
                out.push_bond(cb_idx, og_i, false);
            }
        }
        Residue::C => {
            let sg = place(n, ca, cb, CYS_CB_SG_LEN_A, CYS_CA_CB_SG_ANGLE_DEG, chis[0]);
            if accept_sidechain_group(mode, &[sg]) {
                let sg_i = out.push_atom(side_atom(sg, " SG ", "SG", AtomElement::Sulfur, col));
                out.push_bond(cb_idx, sg_i, false);
            }
        }
        Residue::U => {
            let se = place(n, ca, cb, 1.950, 114.0, chis[0]);
            if accept_sidechain_group(mode, &[se]) {
                let se_i = out.push_atom(side_atom(se, " SE ", "SE", AtomElement::Selenium, col));
                out.push_bond(cb_idx, se_i, false);
            }
        }
        Residue::V => {
            // IUPAC (2S)-Valine: CG1 (pro-R) at chi_1; CG2 (pro-S) at chi_1 + 122.6 deg
            let cg1 = place(n, ca, cb, 1.521, 110.5, chis[0]);
            let cg2 = place(n, ca, cb, 1.521, 110.5, chis[0] + TETRA_BRANCH_RAD);
            if accept_sidechain_group(mode, &[cg1, cg2]) {
                let cg1_i = out.push_atom(side_atom(cg1, " CG1", "CG1", AtomElement::Carbon, col));
                let cg2_i = out.push_atom(side_atom(cg2, " CG2", "CG2", AtomElement::Carbon, col));
                out.push_bond(cb_idx, cg1_i, false);
                out.push_bond(cb_idx, cg2_i, false);
            }
        }
        Residue::T => {
            // IUPAC (2S,3R)-Threonine: OG1 at chi_1; CG2 at chi_1 - 122.6 deg
            let og1 = place(n, ca, cb, 1.433, 109.6, chis[0]);
            let cg2 = place(n, ca, cb, 1.521, 110.5, chis[0] - TETRA_BRANCH_RAD);
            if accept_sidechain_group(mode, &[og1, cg2]) {
                let og1_i = out.push_atom(side_atom(og1, " OG1", "OG1", AtomElement::Oxygen, col));
                let cg2_i = out.push_atom(side_atom(cg2, " CG2", "CG2", AtomElement::Carbon, col));
                out.push_bond(cb_idx, og1_i, false);
                out.push_bond(cb_idx, cg2_i, false);
            }
        }
        _ => {}
    }
}

fn append_branched_aliphatic_sidechain(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        res,
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    let k = mode.modeled_prefix_len();
    match res {
        Residue::I => {
            // IUPAC (2S,3S)-Isoleucine: CG1 at chi_1; CG2 at chi_1 - 122.6 deg; CD1 at chi_2
            let cg1 = place(n, ca, cb, 1.530, 110.4, chis[0]);
            let cg2 = place(n, ca, cb, 1.521, 110.5, chis[0] - TETRA_BRANCH_RAD);
            if !accept_sidechain_group(mode, &[cg1, cg2]) {
                return;
            }
            let cg1_i = out.push_atom(side_atom(cg1, " CG1", "CG1", AtomElement::Carbon, col));
            let cg2_i = out.push_atom(side_atom(cg2, " CG2", "CG2", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg1_i, false);
            out.push_bond(cb_idx, cg2_i, false);
            if k >= 2 {
                let cd1 = place(ca, cb, cg1, 1.516, 113.9, chis[1]);
                if accept_sidechain_group(mode, &[cd1]) {
                    let cd1_i =
                        out.push_atom(side_atom(cd1, " CD1", "CD1", AtomElement::Carbon, col));
                    out.push_bond(cg1_i, cd1_i, false);
                }
            }
        }
        Residue::L => {
            // IUPAC (2S)-Leucine: CD1 (pro-R) at chi_2; CD2 (pro-S) at chi_2 + 122.6 deg
            let cg = place(n, ca, cb, 1.530, 114.1, chis[0]);
            if !accept_sidechain_group(mode, &[cg]) {
                return;
            }
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
            if k >= 2 {
                let cd1 = place(ca, cb, cg, 1.521, 110.7, chis[1]);
                let cd2 = place(ca, cb, cg, 1.521, 110.7, chis[1] + TETRA_BRANCH_RAD);
                if accept_sidechain_group(mode, &[cd1, cd2]) {
                    let cd1_i =
                        out.push_atom(side_atom(cd1, " CD1", "CD1", AtomElement::Carbon, col));
                    let cd2_i =
                        out.push_atom(side_atom(cd2, " CD2", "CD2", AtomElement::Carbon, col));
                    out.push_bond(cg_i, cd1_i, false);
                    out.push_bond(cg_i, cd2_i, false);
                }
            }
        }
        _ => {}
    }
}

fn append_proline_ring(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        col,
        n_idx,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    let mut cg = place(n, ca, cb, 1.492, 104.5, chis[0]);
    if mode.is_strict() {
        if !is_finite_vec3(cg) {
            return;
        }
        let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
        out.push_bond(cb_idx, cg_i, false);
        if mode.modeled_prefix_len() >= 2 {
            let cd = place(ca, cb, cg, 1.503, 106.1, chis[1]);
            if is_finite_vec3(cd) && (1.35..=1.62).contains(&dist(cd, n)) {
                let cd_i = out.push_atom(side_atom(cd, " CD ", "CD", AtomElement::Carbon, col));
                out.push_bond(cg_i, cd_i, false);
                out.push_bond(cd_i, n_idx, false);
            }
        }
        return;
    }

    let mut cd = place(ca, cb, cg, 1.503, 106.1, chis[1]);
    let cd_n_dist = dist(cd, n);
    if !(1.35..=1.62).contains(&cd_n_dist) {
        // Snap unmodeled (+60, +60) sentinel or non-closing angles to closed Dunbrack Cg-endo
        cg = place(n, ca, cb, 1.492, 104.5, PRO_CG_ENDO_CHI1_RAD);
        cd = place(ca, cb, cg, 1.503, 106.1, PRO_CG_ENDO_CHI2_RAD);
    }
    let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
    let cd_i = out.push_atom(side_atom(cd, " CD ", "CD", AtomElement::Carbon, col));
    out.push_bond(cb_idx, cg_i, false);
    out.push_bond(cg_i, cd_i, false);
    out.push_bond(cd_i, n_idx, false);
}

fn append_carboxyl_or_amide_sidechain(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        res,
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    let k = mode.modeled_prefix_len();
    match res {
        Residue::D | Residue::N => {
            let cg = place(n, ca, cb, 1.516, 112.6, chis[0]);
            if !accept_sidechain_group(mode, &[cg]) {
                return;
            }
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
            if k < 2 {
                return;
            }
            if res == Residue::D {
                let od1 = place(ca, cb, cg, 1.250, 118.5, chis[1]);
                let od2 = place(ca, cb, cg, 1.250, 118.5, chis[1] + PI);
                if accept_sidechain_group(mode, &[od1, od2]) {
                    let od1_i =
                        out.push_atom(side_atom(od1, " OD1", "OD1", AtomElement::Oxygen, col));
                    let od2_i =
                        out.push_atom(side_atom(od2, " OD2", "OD2", AtomElement::Oxygen, col));
                    out.push_bond(cg_i, od1_i, false);
                    out.push_bond(cg_i, od2_i, false);
                }
            } else {
                let od1 = place(ca, cb, cg, 1.231, 120.8, chis[1]);
                let nd2 = place(ca, cb, cg, 1.328, 116.5, chis[1] + PI);
                if accept_sidechain_group(mode, &[od1, nd2]) {
                    let od1_i =
                        out.push_atom(side_atom(od1, " OD1", "OD1", AtomElement::Oxygen, col));
                    let nd2_i =
                        out.push_atom(side_atom(nd2, " ND2", "ND2", AtomElement::Nitrogen, col));
                    out.push_bond(cg_i, od1_i, false);
                    out.push_bond(cg_i, nd2_i, false);
                }
            }
        }
        Residue::E | Residue::Q => {
            let cg = place(n, ca, cb, 1.520, 114.1, chis[0]);
            if !accept_sidechain_group(mode, &[cg]) {
                return;
            }
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
            if k < 2 {
                return;
            }
            let cd = place(ca, cb, cg, 1.516, 112.6, chis[1]);
            if !accept_sidechain_group(mode, &[cd]) {
                return;
            }
            let cd_i = out.push_atom(side_atom(cd, " CD ", "CD", AtomElement::Carbon, col));
            out.push_bond(cg_i, cd_i, false);
            if k < 3 {
                return;
            }
            if res == Residue::E {
                let oe1 = place(cb, cg, cd, 1.250, 118.5, chis[2]);
                let oe2 = place(cb, cg, cd, 1.250, 118.5, chis[2] + PI);
                if accept_sidechain_group(mode, &[oe1, oe2]) {
                    let oe1_i =
                        out.push_atom(side_atom(oe1, " OE1", "OE1", AtomElement::Oxygen, col));
                    let oe2_i =
                        out.push_atom(side_atom(oe2, " OE2", "OE2", AtomElement::Oxygen, col));
                    out.push_bond(cd_i, oe1_i, false);
                    out.push_bond(cd_i, oe2_i, false);
                }
            } else {
                let oe1 = place(cb, cg, cd, 1.231, 120.8, chis[2]);
                let ne2 = place(cb, cg, cd, 1.328, 116.5, chis[2] + PI);
                if accept_sidechain_group(mode, &[oe1, ne2]) {
                    let oe1_i =
                        out.push_atom(side_atom(oe1, " OE1", "OE1", AtomElement::Oxygen, col));
                    let ne2_i =
                        out.push_atom(side_atom(ne2, " NE2", "NE2", AtomElement::Nitrogen, col));
                    out.push_bond(cd_i, oe1_i, false);
                    out.push_bond(cd_i, ne2_i, false);
                }
            }
        }
        _ => {}
    }
}

fn append_linear_basic_or_thioether_sidechain(
    out: &mut ResidueAllAtoms,
    parent: &SidechainBranchParent,
) {
    match parent.res {
        Residue::M => append_methionine_sidechain(out, parent),
        Residue::K => append_lysine_sidechain(out, parent),
        Residue::R => append_arginine_sidechain(out, parent),
        _ => {}
    }
}

fn append_methionine_sidechain(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    let k = mode.modeled_prefix_len();
    let cg = place(n, ca, cb, 1.520, 114.1, chis[0]);
    if !accept_sidechain_group(mode, &[cg]) {
        return;
    }
    let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
    out.push_bond(cb_idx, cg_i, false);
    if k < 2 {
        return;
    }
    let sd = place(ca, cb, cg, 1.807, 112.7, chis[1]);
    if !accept_sidechain_group(mode, &[sd]) {
        return;
    }
    let sd_i = out.push_atom(side_atom(sd, " SD ", "SD", AtomElement::Sulfur, col));
    out.push_bond(cg_i, sd_i, false);
    if k < 3 {
        return;
    }
    let ce = place(cb, cg, sd, 1.791, 100.9, chis[2]);
    if accept_sidechain_group(mode, &[ce]) {
        let ce_i = out.push_atom(side_atom(ce, " CE ", "CE", AtomElement::Carbon, col));
        out.push_bond(sd_i, ce_i, false);
    }
}

fn append_lysine_sidechain(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    let k = mode.modeled_prefix_len();
    let cg = place(n, ca, cb, 1.520, 114.1, chis[0]);
    if !accept_sidechain_group(mode, &[cg]) {
        return;
    }
    let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
    out.push_bond(cb_idx, cg_i, false);
    if k < 2 {
        return;
    }
    let cd = place(ca, cb, cg, 1.520, 111.6, chis[1]);
    if !accept_sidechain_group(mode, &[cd]) {
        return;
    }
    let cd_i = out.push_atom(side_atom(cd, " CD ", "CD", AtomElement::Carbon, col));
    out.push_bond(cg_i, cd_i, false);
    if k < 3 {
        return;
    }
    let ce = place(cb, cg, cd, 1.520, 111.6, chis[2]);
    if !accept_sidechain_group(mode, &[ce]) {
        return;
    }
    let ce_i = out.push_atom(side_atom(ce, " CE ", "CE", AtomElement::Carbon, col));
    out.push_bond(cd_i, ce_i, false);
    if k < 4 {
        return;
    }
    let nz = place(cg, cd, ce, 1.489, 111.9, chis[3]);
    if accept_sidechain_group(mode, &[nz]) {
        let nz_i = out.push_atom(side_atom(nz, " NZ ", "NZ", AtomElement::Nitrogen, col));
        out.push_bond(ce_i, nz_i, false);
    }
}

fn append_arginine_sidechain(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    let k = mode.modeled_prefix_len();
    let cg = place(n, ca, cb, 1.520, 114.1, chis[0]);
    if !accept_sidechain_group(mode, &[cg]) {
        return;
    }
    let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
    out.push_bond(cb_idx, cg_i, false);
    if k < 2 {
        return;
    }
    let cd = place(ca, cb, cg, 1.520, 111.6, chis[1]);
    if !accept_sidechain_group(mode, &[cd]) {
        return;
    }
    let cd_i = out.push_atom(side_atom(cd, " CD ", "CD", AtomElement::Carbon, col));
    out.push_bond(cg_i, cd_i, false);
    if k < 3 {
        return;
    }
    let ne = place(cb, cg, cd, 1.461, 112.0, chis[2]);
    if !accept_sidechain_group(mode, &[ne]) {
        return;
    }
    let ne_i = out.push_atom(side_atom(ne, " NE ", "NE", AtomElement::Nitrogen, col));
    out.push_bond(cd_i, ne_i, false);
    if k < 4 {
        return;
    }
    let cz = place(cg, cd, ne, 1.329, 124.2, chis[3]);
    let nh1 = place(cd, ne, cz, 1.326, 120.0, 0.0);
    let nh2 = place(cd, ne, cz, 1.326, 120.0, PI);
    if accept_sidechain_group(mode, &[cz, nh1, nh2]) {
        let cz_i = out.push_atom(side_atom(cz, " CZ ", "CZ", AtomElement::Carbon, col));
        let nh1_i = out.push_atom(side_atom(nh1, " NH1", "NH1", AtomElement::Nitrogen, col));
        let nh2_i = out.push_atom(side_atom(nh2, " NH2", "NH2", AtomElement::Nitrogen, col));
        out.push_bond(ne_i, cz_i, false);
        out.push_bond(cz_i, nh1_i, false);
        out.push_bond(cz_i, nh2_i, false);
    }
}

fn append_aromatic_ring_sidechain(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    match parent.res {
        Residue::F | Residue::Y => append_phe_or_tyr_ring(out, parent),
        Residue::H => append_his_ring(out, parent),
        Residue::W => append_trp_indole_ring(out, parent),
        _ => {}
    }
}

fn append_phe_or_tyr_ring(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        res,
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    let k = mode.modeled_prefix_len();
    let cg = place(n, ca, cb, 1.507, 113.8, chis[0]);
    if !accept_sidechain_group(mode, &[cg]) {
        return;
    }
    let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
    out.push_bond(cb_idx, cg_i, false);
    if k < 2 {
        return;
    }
    let cd1 = place(ca, cb, cg, 1.390, 120.0, chis[1]);
    let cd2 = place(ca, cb, cg, 1.390, 120.0, chis[1] + PI);
    let ce1 = place(cb, cg, cd1, 1.390, 120.0, PI);
    let ce2 = place(cb, cg, cd2, 1.390, 120.0, PI);
    let cz = place(cg, cd1, ce1, 1.390, 120.0, 0.0);
    let oh_opt = (res == Residue::Y).then(|| place(cd1, ce1, cz, 1.376, 120.0, PI));
    if !accept_sidechain_group(mode, &[cd1, cd2, ce1, ce2, cz])
        || oh_opt.is_some_and(|oh| !accept_sidechain_group(mode, &[oh]))
    {
        return;
    }
    let cd1_i = out.push_atom(side_atom(cd1, " CD1", "CD1", AtomElement::Carbon, col));
    let cd2_i = out.push_atom(side_atom(cd2, " CD2", "CD2", AtomElement::Carbon, col));
    let ce1_i = out.push_atom(side_atom(ce1, " CE1", "CE1", AtomElement::Carbon, col));
    let ce2_i = out.push_atom(side_atom(ce2, " CE2", "CE2", AtomElement::Carbon, col));
    let cz_i = out.push_atom(side_atom(cz, " CZ ", "CZ", AtomElement::Carbon, col));
    out.push_bond(cg_i, cd1_i, false);
    out.push_bond(cg_i, cd2_i, false);
    out.push_bond(cd1_i, ce1_i, false);
    out.push_bond(cd2_i, ce2_i, false);
    out.push_bond(ce1_i, cz_i, false);
    out.push_bond(ce2_i, cz_i, false);
    if let Some(oh) = oh_opt {
        let oh_i = out.push_atom(side_atom(oh, " OH ", "OH", AtomElement::Oxygen, col));
        out.push_bond(cz_i, oh_i, false);
    }
}

fn append_his_ring(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    if mode.modeled_prefix_len() < 2 {
        let cg = place(n, ca, cb, HIS_CB_CG_LEN_A, HIS_CA_CB_CG_ANGLE_DEG, chis[0]);
        if accept_sidechain_group(mode, &[cg]) {
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
        }
        return;
    }
    let HisRingAtoms {
        cg,
        nd1,
        cd2,
        ce1,
        ne2,
    } = place_his_ring_atoms(n, ca, cb, chis[0], chis[1]);
    if !accept_sidechain_group(mode, &[cg]) {
        return;
    }
    let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
    out.push_bond(cb_idx, cg_i, false);
    if !accept_sidechain_group(mode, &[nd1, cd2, ce1, ne2]) {
        return;
    }
    let nd1_i = out.push_atom(side_atom(nd1, " ND1", "ND1", AtomElement::Nitrogen, col));
    let cd2_i = out.push_atom(side_atom(cd2, " CD2", "CD2", AtomElement::Carbon, col));
    let ce1_i = out.push_atom(side_atom(ce1, " CE1", "CE1", AtomElement::Carbon, col));
    let ne2_i = out.push_atom(side_atom(ne2, " NE2", "NE2", AtomElement::Nitrogen, col));
    out.push_bond(cg_i, nd1_i, false);
    out.push_bond(cg_i, cd2_i, false);
    out.push_bond(nd1_i, ce1_i, false);
    out.push_bond(cd2_i, ne2_i, false);
    out.push_bond(ce1_i, ne2_i, false);
}

fn append_trp_indole_ring(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
        mode,
        ..
    } = parent;
    // Engh & Huber (1991) Acta Cryst. A47:392-400 Table 2 & 3 Trp indole geometry:
    // closes NE1-CE2 to 1.372 A (canonical 1.370 A) and CZ3-CH2 to 1.403 A (canonical 1.400 A).
    let cg = place(n, ca, cb, 1.498, 113.8, chis[0]);
    if !accept_sidechain_group(mode, &[cg]) {
        return;
    }
    let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
    out.push_bond(cb_idx, cg_i, false);
    if mode.modeled_prefix_len() < 2 {
        return;
    }
    let cd1 = place(ca, cb, cg, 1.365, 126.9, chis[1]);
    let cd2 = place(ca, cb, cg, 1.433, 126.8, chis[1] + PI);
    let ne1 = place(cb, cg, cd1, 1.374, 110.2, PI);
    let ce2 = place(cb, cg, cd2, 1.409, 107.2, PI);
    let ce3 = place(cb, cg, cd2, 1.398, 134.0, 0.0);
    let cz2 = place(cg, cd2, ce2, 1.394, 122.4, PI);
    let cz3 = place(cg, cd2, ce3, 1.382, 118.8, PI);
    let ch2 = place(cd2, ce2, cz2, 1.368, 117.5, 0.0);
    if !accept_sidechain_group(mode, &[cd1, cd2, ne1, ce2, ce3, cz2, cz3, ch2]) {
        return;
    }
    let cd1_i = out.push_atom(side_atom(cd1, " CD1", "CD1", AtomElement::Carbon, col));
    let cd2_i = out.push_atom(side_atom(cd2, " CD2", "CD2", AtomElement::Carbon, col));
    let ne1_i = out.push_atom(side_atom(ne1, " NE1", "NE1", AtomElement::Nitrogen, col));
    let ce2_i = out.push_atom(side_atom(ce2, " CE2", "CE2", AtomElement::Carbon, col));
    let ce3_i = out.push_atom(side_atom(ce3, " CE3", "CE3", AtomElement::Carbon, col));
    let cz2_i = out.push_atom(side_atom(cz2, " CZ2", "CZ2", AtomElement::Carbon, col));
    let cz3_i = out.push_atom(side_atom(cz3, " CZ3", "CZ3", AtomElement::Carbon, col));
    let ch2_i = out.push_atom(side_atom(ch2, " CH2", "CH2", AtomElement::Carbon, col));
    out.push_bond(cg_i, cd1_i, false);
    out.push_bond(cg_i, cd2_i, false);
    out.push_bond(cd1_i, ne1_i, false);
    out.push_bond(ne1_i, ce2_i, false);
    out.push_bond(cd2_i, ce2_i, false);
    out.push_bond(cd2_i, ce3_i, false);
    out.push_bond(ce2_i, cz2_i, false);
    out.push_bond(ce3_i, cz3_i, false);
    out.push_bond(cz2_i, ch2_i, false);
    out.push_bond(cz3_i, ch2_i, false);
}

/// Reconstructs all heavy atoms, covalent bonds, and $O(M)$ spatial-hash burial Ambient Occlusion
/// (`ao_byte` in `1..=255`) for an entire chain.
#[must_use]
pub fn reconstruct_chain_heavy_atoms(
    seq: &[Residue],
    backbone: &[BackboneResidueAtoms],
    chi_frame: Option<&AnchoredTorsionFrame>,
) -> ReconstructedChainAtoms {
    reconstruct_chain_heavy_atoms_with_native(seq, None, backbone, chi_frame)
}

/// Reconstructs all heavy atoms, covalent bonds, and $O(M)$ spatial-hash burial Ambient Occlusion
/// (`ao_byte` in `1..=255`) for `active_seq`, using `chi_frame` torsions on native positions and
/// Dunbrack modal rotamer fallbacks wherever `native_seq` differs from `active_seq`.
#[must_use]
pub fn reconstruct_chain_heavy_atoms_with_native(
    active_seq: &[Residue],
    native_seq: Option<&[Residue]>,
    backbone: &[BackboneResidueAtoms],
    chi_frame: Option<&AnchoredTorsionFrame>,
) -> ReconstructedChainAtoms {
    let n_res = active_seq.len().min(backbone.len());
    if n_res == 0 {
        return ReconstructedChainAtoms::default();
    }

    let valid_chi_frame =
        chi_frame.filter(|f| frame_has_authentic_sidechain_chis(f, backbone.len()));
    let mut atoms = Vec::with_capacity(n_res * 8);
    let mut res_atom_offsets = Vec::with_capacity(n_res + 1);
    let mut bonds = Vec::with_capacity(n_res * 9);
    let mut chi_buf = [0.0_f32; 4];

    for idx in 0..n_res {
        let base_u32 = u32::try_from(atoms.len()).unwrap_or(u32::MAX);
        res_atom_offsets.push(base_u32);
        let col_u16 = u16::try_from(idx).unwrap_or(u16::MAX);
        let is_native_residue =
            native_seq.is_none_or(|ns| ns.get(idx).copied() == Some(active_seq[idx]));

        let chis_slice = if is_native_residue {
            valid_chi_frame
                .and_then(|frame| extract_modeled_chi_radians_into(frame, idx, &mut chi_buf))
        } else {
            None
        };

        let res_atoms =
            reconstruct_residue_heavy_atoms(active_seq[idx], col_u16, &backbone[idx], chis_slice);
        atoms.extend_from_slice(res_atoms.atom_slice());
        for &(la, lb, is_main) in res_atoms.bond_slice() {
            bonds.push(CovalentBond {
                atom_a: base_u32 + u32::from(la),
                atom_b: base_u32 + u32::from(lb),
                is_main_chain: is_main,
                is_ca_trace_bridge: false,
            });
        }

        if idx > 0 {
            let prev_base = res_atom_offsets[idx - 1];
            // Slot 0 = N, Slot 1 = CA, Slot 2 = C
            let prev_c = prev_base + 2;
            let curr_n = base_u32;
            let peptide_d2 = dist_sq(atoms[prev_c as usize].pos, atoms[curr_n as usize].pos);
            if peptide_d2 < (3.6 * 3.6) {
                bonds.push(CovalentBond {
                    atom_a: prev_c,
                    atom_b: curr_n,
                    is_main_chain: true,
                    is_ca_trace_bridge: false,
                });
            } else {
                let prev_ca = prev_base + 1;
                let curr_ca = base_u32 + 1;
                let ca_d2 = dist_sq(atoms[prev_ca as usize].pos, atoms[curr_ca as usize].pos);
                if ca_d2 < (6.0 * 6.0) {
                    bonds.push(CovalentBond {
                        atom_a: prev_ca,
                        atom_b: curr_ca,
                        is_main_chain: false,
                        is_ca_trace_bridge: true,
                    });
                }
            }
        }
    }
    res_atom_offsets.push(u32::try_from(atoms.len()).unwrap_or(u32::MAX));

    compute_spatial_hash_burial_ao(&mut atoms);
    let mut residue_ca_ao_bytes = Vec::with_capacity(n_res);
    for &base_off in res_atom_offsets.iter().take(n_res) {
        let ca_slot = (base_off as usize) + 1;
        residue_ca_ao_bytes.push(atoms.get(ca_slot).map_or(255, |a| a.ao_byte));
    }

    ReconstructedChainAtoms {
        atoms,
        res_atom_offsets,
        residue_ca_ao_bytes,
        bonds,
    }
}

#[inline]
fn grid_axis_dim(min_v: f32, max_v: f32, inv_cell: f32) -> usize {
    let raw = ((max_v - min_v) * inv_cell).floor();
    let clamped = if raw.is_finite() {
        raw.clamp(0.0, 62.0)
    } else {
        0.0
    };
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped finite span in [0.0, 62.0] casts losslessly to usize"
    )]
    let cells = (clamped as usize) + 2;
    cells.clamp(1, 64)
}

/// Computes local heavy-atom burial Ambient Occlusion (`ao_byte` in `1..=255`) in $O(M)$ time
/// using a flat CSR 3D uniform spatial grid (`cell_size = 8.0 A`, `27`-cell neighborhood).
pub fn compute_spatial_hash_burial_ao(atoms: &mut [PlacedHeavyAtom]) {
    let m = atoms.len();
    if m == 0 {
        return;
    }

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for atom in atoms.iter() {
        for axis in 0..3 {
            let v = atom.pos[axis];
            if v.is_finite() {
                min_p[axis] = min_p[axis].min(v);
                max_p[axis] = max_p[axis].max(v);
            }
        }
    }
    if !min_p[0].is_finite() {
        return;
    }

    let cutoff = 8.0_f32;
    let cutoff_sq = cutoff * cutoff;
    let inv_cell = 1.0_f32 / cutoff;
    let cell_coord = |val: f32, lo: f32, cap: usize| -> usize {
        let raw = ((val - lo) * inv_cell).floor();
        if !raw.is_finite() || raw <= 0.0 {
            0
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "non-negative finite cell coordinate clamped to cap - 1"
            )]
            let idx = (raw as usize).min(cap - 1);
            idx
        }
    };

    // Cap grid dimensions to <= 64^3 (262,144 cells) so CSR offsets stay compact even on huge scenes
    let gx = grid_axis_dim(min_p[0], max_p[0], inv_cell);
    let gy = grid_axis_dim(min_p[1], max_p[1], inv_cell);
    let gz = grid_axis_dim(min_p[2], max_p[2], inv_cell);
    let num_cells = gx * gy * gz;

    let mut atom_cells = vec![0usize; m];
    let mut cell_offsets = vec![0u32; num_cells + 1];
    for (idx, atom) in atoms.iter().enumerate() {
        let cx = cell_coord(atom.pos[0], min_p[0], gx);
        let cy = cell_coord(atom.pos[1], min_p[1], gy);
        let cz = cell_coord(atom.pos[2], min_p[2], gz);
        let cell = (cz * gy + cy) * gx + cx;
        atom_cells[idx] = cell;
        cell_offsets[cell + 1] += 1;
    }
    for cell in 0..num_cells {
        cell_offsets[cell + 1] += cell_offsets[cell];
    }

    let mut cursor = cell_offsets[..num_cells].to_vec();
    let mut cell_atoms = vec![0u32; m];
    for (idx, &cell) in atom_cells.iter().enumerate() {
        let dst = cursor[cell] as usize;
        cell_atoms[dst] = u32::try_from(idx).unwrap_or(0);
        cursor[cell] += 1;
    }

    let mut ao_out = vec![255u8; m];
    for (idx, ai) in atoms.iter().enumerate() {
        let cx = cell_coord(ai.pos[0], min_p[0], gx);
        let cy = cell_coord(ai.pos[1], min_p[1], gy);
        let cz = cell_coord(ai.pos[2], min_p[2], gz);
        let mut burial_accum = 0.0_f32;

        for nz in cz.saturating_sub(1)..=(cz + 1).min(gz - 1) {
            for ny in cy.saturating_sub(1)..=(cy + 1).min(gy - 1) {
                for nx in cx.saturating_sub(1)..=(cx + 1).min(gx - 1) {
                    let ncell = (nz * gy + ny) * gx + nx;
                    let start = cell_offsets[ncell] as usize;
                    let end = cell_offsets[ncell + 1] as usize;
                    for &j_u32 in &cell_atoms[start..end] {
                        let j = j_u32 as usize;
                        let aj = &atoms[j];
                        if aj.col_idx == ai.col_idx {
                            continue;
                        }
                        let d2 = dist_sq(ai.pos, aj.pos);
                        if d2 >= cutoff_sq || d2 < 1e-6 {
                            continue;
                        }
                        let falloff = 1.0 - (d2.sqrt() / cutoff);
                        let rw = aj.vdw_radius / 1.70;
                        burial_accum += (rw * rw) * (falloff * falloff);
                    }
                }
            }
        }
        let ao = (-0.075 * burial_accum).exp().clamp(0.35, 1.0);
        ao_out[idx] = encode_ao_byte(ao);
    }

    for (atom, &ao_b) in atoms.iter_mut().zip(&ao_out) {
        atom.ao_byte = ao_b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::{cross, normalize, synthesize_ideal_backbone};

    /// Evaluates true 3D Cahn-Ingold-Prelog `(R / S)` handedness looking down `center -> p4_lowest`.
    fn cip_r_or_s(
        center: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        p3: [f32; 3],
        p4_lowest: [f32; 3],
    ) -> char {
        let v_into = normalize(sub(p4_lowest, center));
        let proj = |pt: [f32; 3]| -> [f32; 3] {
            let u = sub(pt, center);
            let d = dot(u, v_into);
            normalize([
                u[0] - d * v_into[0],
                u[1] - d * v_into[1],
                u[2] - d * v_into[2],
            ])
        };
        let (q1, q2, q3) = (proj(p1), proj(p2), proj(p3));
        let signed = dot(cross(sub(q2, q1), sub(q3, q1)), v_into);
        if signed > 0.0 { 'R' } else { 'S' }
    }

    fn ideal_tetrahedral_h(center: [f32; 3], a1: [f32; 3], a2: [f32; 3], a3: [f32; 3]) -> [f32; 3] {
        let u1 = normalize(sub(a1, center));
        let u2 = normalize(sub(a2, center));
        let u3 = normalize(sub(a3, center));
        let dir = normalize([
            -(u1[0] + u2[0] + u3[0]),
            -(u1[1] + u2[1] + u3[1]),
            -(u1[2] + u2[2] + u3[2]),
        ]);
        [center[0] + dir[0], center[1] + dir[1], center[2] + dir[2]]
    }

    fn find_atom_pos(res: &ResidueAllAtoms, cif_name: &str) -> [f32; 3] {
        res.atom_slice()
            .iter()
            .find(|a| a.cif_name == cif_name)
            .expect("expected atom name")
            .pos
    }

    #[test]
    fn test_all_20_canonical_residues_atom_counts_and_cip_stereochemistry() {
        let canonical_20 = [
            (Residue::G, 4usize),
            (Residue::A, 5),
            (Residue::S, 6),
            (Residue::C, 6),
            (Residue::P, 7),
            (Residue::V, 7),
            (Residue::T, 7),
            (Residue::I, 8),
            (Residue::L, 8),
            (Residue::D, 8),
            (Residue::N, 8),
            (Residue::M, 8),
            (Residue::E, 9),
            (Residue::Q, 9),
            (Residue::K, 9),
            (Residue::H, 10),
            (Residue::F, 11),
            (Residue::R, 11),
            (Residue::Y, 12),
            (Residue::W, 14),
        ];
        let seq: Vec<Residue> = canonical_20.iter().map(|&(r, _)| r).collect();
        let angles = vec![(-60.0 * DEG_TO_RAD, -45.0 * DEG_TO_RAD, PI); seq.len()];
        let bb_list = synthesize_ideal_backbone(&seq, &angles);

        for (idx, &(res, expected_count)) in canonical_20.iter().enumerate() {
            let built = reconstruct_residue_heavy_atoms(
                res,
                u16::try_from(idx).unwrap_or(0),
                &bb_list[idx],
                None,
            );
            assert_eq!(
                built.atom_slice().len(),
                expected_count,
                "Unexpected heavy atom count for {res:?}"
            );
            if res != Residue::G {
                let n = find_atom_pos(&built, "N");
                let ca = find_atom_pos(&built, "CA");
                let c = find_atom_pos(&built, "C");
                let cb = find_atom_pos(&built, "CB");
                let ha = ideal_tetrahedral_h(ca, n, c, cb);
                // Priority at CA: N (7) > C (=O,O/N) > CB > HA -> must be (2S) on all 19 non-Gly L-residues
                // (Note for Cys: CB is bonded to SG (Z=16), which outranks C(=O,N) -> Cys is (2R)!)
                let expected_ca_cip = if res == Residue::C { 'R' } else { 'S' };
                let actual_ca_cip = if res == Residue::C {
                    cip_r_or_s(ca, n, cb, c, ha)
                } else {
                    cip_r_or_s(ca, n, c, cb, ha)
                };
                assert_eq!(
                    actual_ca_cip, expected_ca_cip,
                    "Inverted CA chirality on {res:?}"
                );
            }
        }
    }

    #[test]
    fn test_branched_sidechain_cip_stereochemistry_val_leu_ile_thr() {
        let seq = [Residue::V, Residue::L, Residue::I, Residue::T];
        let angles = vec![(-60.0 * DEG_TO_RAD, -45.0 * DEG_TO_RAD, PI); seq.len()];
        let bb_list = synthesize_ideal_backbone(&seq, &angles);

        let val = reconstruct_residue_heavy_atoms(Residue::V, 0, &bb_list[0], None);
        let (v_ca, v_cb, v_cg1, v_cg2) = (
            find_atom_pos(&val, "CA"),
            find_atom_pos(&val, "CB"),
            find_atom_pos(&val, "CG1"),
            find_atom_pos(&val, "CG2"),
        );
        let v_hb = ideal_tetrahedral_h(v_cb, v_ca, v_cg1, v_cg2);
        assert_eq!(
            cip_r_or_s(v_cb, v_ca, v_cg1, v_cg2, v_hb),
            'R',
            "VAL CG1 must be pro-R"
        );

        let leu = reconstruct_residue_heavy_atoms(Residue::L, 0, &bb_list[1], None);
        let (l_cb, l_cg, l_cd1, l_cd2) = (
            find_atom_pos(&leu, "CB"),
            find_atom_pos(&leu, "CG"),
            find_atom_pos(&leu, "CD1"),
            find_atom_pos(&leu, "CD2"),
        );
        let l_hg = ideal_tetrahedral_h(l_cg, l_cb, l_cd1, l_cd2);
        assert_eq!(
            cip_r_or_s(l_cg, l_cb, l_cd1, l_cd2, l_hg),
            'R',
            "LEU CD1 must be pro-R"
        );

        let ile = reconstruct_residue_heavy_atoms(Residue::I, 0, &bb_list[2], None);
        let (i_ca, i_cb, i_cg1, i_cg2) = (
            find_atom_pos(&ile, "CA"),
            find_atom_pos(&ile, "CB"),
            find_atom_pos(&ile, "CG1"),
            find_atom_pos(&ile, "CG2"),
        );
        let i_hb = ideal_tetrahedral_h(i_cb, i_ca, i_cg1, i_cg2);
        assert_eq!(
            cip_r_or_s(i_cb, i_ca, i_cg1, i_cg2, i_hb),
            'S',
            "ILE CB must be (3S)"
        );

        let thr = reconstruct_residue_heavy_atoms(Residue::T, 0, &bb_list[3], None);
        let (t_ca, t_cb, t_og1, t_cg2) = (
            find_atom_pos(&thr, "CA"),
            find_atom_pos(&thr, "CB"),
            find_atom_pos(&thr, "OG1"),
            find_atom_pos(&thr, "CG2"),
        );
        let t_hb = ideal_tetrahedral_h(t_cb, t_og1, t_ca, t_cg2);
        assert_eq!(
            cip_r_or_s(t_cb, t_og1, t_ca, t_cg2, t_hb),
            'R',
            "THR CB must be (3R)"
        );
    }

    #[test]
    fn test_proline_ring_closure_on_modeled_and_sentinel_chis() {
        let seq = [Residue::P];
        let bb = synthesize_ideal_backbone(&seq, &[(-62.0 * DEG_TO_RAD, 145.0 * DEG_TO_RAD, PI)]);

        // 1. Modeled Cg-exo (-25.4, +34.4)
        let exo = reconstruct_residue_heavy_atoms(
            Residue::P,
            0,
            &bb[0],
            Some(&[-25.4 * DEG_TO_RAD, 34.4 * DEG_TO_RAD]),
        );
        let d_exo = dist(find_atom_pos(&exo, "CD"), find_atom_pos(&exo, "N"));
        assert!(
            (1.35..=1.62).contains(&d_exo),
            "Cg-exo CD-N closure={d_exo}"
        );

        // 2. Unmodeled .p3d DEFAULT_CHI_RAD = (+60 deg, +60 deg) sentinel must snap to closed Cg-endo!
        let sentinel = reconstruct_residue_heavy_atoms(
            Residue::P,
            0,
            &bb[0],
            Some(&[60.0 * DEG_TO_RAD, 60.0 * DEG_TO_RAD]),
        );
        let d_sentinel = dist(
            find_atom_pos(&sentinel, "CD"),
            find_atom_pos(&sentinel, "N"),
        );
        assert!(
            (1.35..=1.62).contains(&d_sentinel),
            "Sentinel (+60,+60) Proline failed to snap to closed ring: CD-N={d_sentinel}"
        );
    }

    #[test]
    fn test_burial_ao_monotonicity_buried_vs_isolated() {
        let seq = vec![Residue::L; 12];
        let angles = vec![(-60.0 * DEG_TO_RAD, -45.0 * DEG_TO_RAD, PI); 12];
        let bb = synthesize_ideal_backbone(&seq, &angles);
        let chain = reconstruct_chain_heavy_atoms(&seq, &bb, None);
        assert_eq!(chain.residue_ca_ao_bytes.len(), 12);

        let end_ao = decode_ao_byte(chain.residue_ca_ao_bytes[0]);
        let core_ao = decode_ao_byte(chain.residue_ca_ao_bytes[6]);
        assert!(
            core_ao < end_ao,
            "Helix interior residue (ao={core_ao}) must have lower AO than N-terminus (ao={end_ao})"
        );
    }

    #[test]
    fn test_cys_sg_and_his_donor_reconstruction_parity_and_preconditions() {
        assert_eq!(
            DEFAULT_UNMODELED_CHI_Q,
            QuantizedAngle::from_radians(core::f32::consts::FRAC_PI_3)
        );
        let seq = [Residue::C, Residue::H];
        let angles = [(-60.0 * DEG_TO_RAD, -45.0 * DEG_TO_RAD, PI); 2];
        let bb = synthesize_ideal_backbone(&seq, &angles);
        let chi1_cys = -65.0 * DEG_TO_RAD;
        let chi1_his = -62.0 * DEG_TO_RAD;
        let chi2_his = -78.0 * DEG_TO_RAD;

        let sg = reconstruct_cys_sg(&bb[0], chi1_cys).expect("valid Cys SG");
        let full_cys = reconstruct_residue_heavy_atoms(Residue::C, 0, &bb[0], Some(&[chi1_cys]));
        assert!(dist(sg, find_atom_pos(&full_cys, "SG")) < 1e-5);

        let his = reconstruct_his_nd1_ne2(&bb[1], chi1_his, chi2_his).expect("valid His donors");
        let full_his =
            reconstruct_residue_heavy_atoms(Residue::H, 1, &bb[1], Some(&[chi1_his, chi2_his]));
        assert!(dist(his.nd1, find_atom_pos(&full_his, "ND1")) < 1e-5);
        assert!(dist(his.ne2, find_atom_pos(&full_his, "NE2")) < 1e-5);
        assert!((dot(his.nd1_lone_pair, his.nd1_lone_pair) - 1.0).abs() < 1e-5);
        assert!((dot(his.ne2_lone_pair, his.ne2_lone_pair) - 1.0).abs() < 1e-5);
        // Outward lone pair must point away from CG -> ND1 / CD2 -> NE2 ring interior
        let cg = find_atom_pos(&full_his, "CG");
        assert!(dot(his.nd1_lone_pair, sub(his.nd1, cg)) > 0.5);
        assert!(dot(his.ne2_lone_pair, sub(his.ne2, cg)) > 0.5);

        // Pre-NeRF degenerate triad guards: NaN N, Cα-only collapsed, and collinear (N, CA, CB)
        let mut nan_bb = bb[0];
        nan_bb.n[0] = f32::NAN;
        assert!(reconstruct_cys_sg(&nan_bb, chi1_cys).is_none());
        assert!(reconstruct_his_nd1_ne2(&nan_bb, chi1_his, chi2_his).is_none());

        let ca_only = BackboneResidueAtoms {
            n: [1.0, 2.0, 3.0],
            ca: [1.0, 2.0, 3.0],
            c: [1.0, 2.0, 3.0],
            o: [1.0, 2.0, 3.0],
            cb: [1.0, 2.0, 3.0],
        };
        assert!(reconstruct_cys_sg(&ca_only, chi1_cys).is_none());
        assert!(reconstruct_his_nd1_ne2(&ca_only, chi1_his, chi2_his).is_none());

        let collinear = BackboneResidueAtoms {
            n: [0.0, 0.0, 0.0],
            ca: [1.458, 0.0, 0.0],
            c: [2.0, 1.4, 0.0],
            o: [2.0, 2.6, 0.0],
            cb: [2.979, 0.0, 0.0],
        };
        assert!(reconstruct_cys_sg(&collinear, chi1_cys).is_none());
        assert!(reconstruct_his_nd1_ne2(&collinear, chi1_his, chi2_his).is_none());

        // Frame unmodeled checks: CG-only truncated His (`chi2 == NaN -> UNMODELED`) must return None,
        // while authentic `+60.000 deg` (`FRAC_PI_3`) Cys/His rotamers must reconstruct faithfully.
        let mut frame = AnchoredTorsionFrame::from_cartesian(
            &seq,
            &bb,
            Some(&[
                [core::f32::consts::FRAC_PI_3, f32::NAN, f32::NAN, f32::NAN],
                [chi1_his, f32::NAN, f32::NAN, f32::NAN],
            ]),
        )
        .expect("frame");
        assert!(frame_has_authentic_sidechain_chis(&frame, 2));
        let sg_60 = try_reconstruct_cys_sg_from_frame(&bb[0], &frame, 2, 0)
            .expect("authentic +60.000 deg Cys chi1 must not collide with UNMODELED");
        assert!(
            dist(
                sg_60,
                reconstruct_cys_sg(&bb[0], core::f32::consts::FRAC_PI_3).expect("ref sg +60")
            ) < 1e-3
        );
        assert!(
            try_reconstruct_his_nd1_ne2_from_frame(&bb[1], &frame, 2, 1).is_none(),
            "CG-only truncated His (chi2 == UNMODELED) must fall back to None"
        );
        // Overflowing chi_offset must safely return None
        frame.chi_offsets[0] = u32::MAX;
        assert!(try_reconstruct_cys_sg_from_frame(&bb[0], &frame, 2, 0).is_none());
    }

    #[test]
    fn test_unmodeled_chi_sentinel_fallback_and_single_chi_sec() {
        let seq = [Residue::K, Residue::U];
        let angles = [(-1.05, -0.78, core::f32::consts::PI); 2];
        let bb = synthesize_ideal_backbone(&seq, &angles);

        // 1. Frame with all-UNMODELED chi_slab must fall back to Dunbrack modal rotamers.
        let unmodeled_frame = AnchoredTorsionFrame::from_cartesian(&seq, &bb, None).expect("frame");
        assert!(unmodeled_frame.chi_slab.iter().all(|q| q.is_unmodeled()));
        let chain_from_unmodeled = reconstruct_chain_heavy_atoms(&seq, &bb, Some(&unmodeled_frame));
        let chain_no_frame = reconstruct_chain_heavy_atoms(&seq, &bb, None);
        assert_eq!(chain_from_unmodeled.atoms.len(), chain_no_frame.atoms.len());
        for (a, b) in chain_from_unmodeled
            .atoms
            .iter()
            .zip(chain_no_frame.atoms.iter())
        {
            assert!(
                dist(a.pos, b.pos) < 1e-5,
                "All-UNMODELED frame must match Dunbrack modal fallback for {} ({:?} vs {:?})",
                a.pdb_label,
                a.pos,
                b.pos
            );
        }

        // 2. Partial modeling: Lys with authentic chi1 (-65 deg) and unmodeled (NaN) chi2..chi4
        //    preserves chi1 while falling back to Dunbrack modal chi2..chi4 (180 deg).
        let chi1_k = -65.0 * DEG_TO_RAD;
        let partial_frame = AnchoredTorsionFrame::from_cartesian(
            &seq,
            &bb,
            Some(&[
                [chi1_k, f32::NAN, f32::NAN, f32::NAN],
                [-1.15, f32::NAN, f32::NAN, f32::NAN],
            ]),
        )
        .expect("partial frame");
        let mut buf = [0.0_f32; 4];
        let extracted_k = extract_modeled_chi_radians_into(&partial_frame, 0, &mut buf)
            .expect("modeled chi1 on Lys");
        assert!(extracted_k[0].is_finite());
        assert!(extracted_k[1].is_nan());
        assert!(extracted_k[2].is_nan());
        assert!(extracted_k[3].is_nan());

        // 3. Single-element chis_opt for SEC (`Residue::U`) must apply authentic chi1 directly.
        let sec_chi1 = -1.25_f32;
        let sec_1chi = reconstruct_residue_heavy_atoms(Residue::U, 1, &bb[1], Some(&[sec_chi1]));
        let sec_modal = reconstruct_residue_heavy_atoms(Residue::U, 1, &bb[1], None);
        let se_1chi = find_atom_pos(&sec_1chi, "SE");
        let se_modal = find_atom_pos(&sec_modal, "SE");
        let measured_chi1 = crate::nerf::dihedral_angle(bb[1].n, bb[1].ca, bb[1].cb, se_1chi);
        assert!(
            (measured_chi1 - sec_chi1).abs() < 1e-3,
            "1-chi SEC must honor supplied chi1: expected {sec_chi1}, got {measured_chi1}"
        );
        assert!(
            dist(se_1chi, se_modal) > 0.2,
            "1-chi SEC should differ from modal -60 deg when chi1=-1.25 rad"
        );
    }

    #[test]
    fn test_f3_trp_and_his_engh_huber_1991_ring_closure_geometry() {
        fn bond_angle_deg(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
            let v1 = sub(a, b);
            let v2 = sub(c, b);
            let cos_t = (dot(v1, v2) / (dot(v1, v1).sqrt() * dot(v2, v2).sqrt())).clamp(-1.0, 1.0);
            cos_t.acos().to_degrees()
        }

        let seq = [Residue::W, Residue::H];
        let angles = [(-1.05, -0.78, core::f32::consts::PI); 2];
        let bb = synthesize_ideal_backbone(&seq, &angles);

        // 1. Tryptophan indole 5-ring & 6-ring closure (Engh & Huber 1991 Table 2 & 3).
        let trp = reconstruct_residue_heavy_atoms(Residue::W, 0, &bb[0], None);
        let cg = find_atom_pos(&trp, "CG");
        let cd1 = find_atom_pos(&trp, "CD1");
        let cd2 = find_atom_pos(&trp, "CD2");
        let ne1 = find_atom_pos(&trp, "NE1");
        let ce2 = find_atom_pos(&trp, "CE2");
        let ce3 = find_atom_pos(&trp, "CE3");
        let cz2 = find_atom_pos(&trp, "CZ2");
        let cz3 = find_atom_pos(&trp, "CZ3");
        let ch2 = find_atom_pos(&trp, "CH2");

        let ne1_ce2 = dist(ne1, ce2);
        let cz3_ch2 = dist(cz3, ch2);
        assert!(
            (ne1_ce2 - 1.370).abs() < 0.01,
            "Trp NE1-CE2 ring-closure bond must match canonical 1.370 A within < 0.01 A, got {ne1_ce2:.4} A"
        );
        assert!(
            (cz3_ch2 - 1.400).abs() < 0.01,
            "Trp CZ3-CH2 ring-closure bond must match canonical 1.400 A within < 0.01 A, got {cz3_ch2:.4} A"
        );

        let trp_angles = [
            ("CD1-CG-CD2", bond_angle_deg(cd1, cg, cd2), 106.3),
            ("CG-CD1-NE1", bond_angle_deg(cg, cd1, ne1), 110.2),
            ("CD1-NE1-CE2", bond_angle_deg(cd1, ne1, ce2), 108.9),
            ("NE1-CE2-CD2", bond_angle_deg(ne1, ce2, cd2), 107.4),
            ("CG-CD2-CE2", bond_angle_deg(cg, cd2, ce2), 107.2),
            ("CE3-CD2-CE2", bond_angle_deg(ce3, cd2, ce2), 118.8),
            ("CD2-CE2-CZ2", bond_angle_deg(cd2, ce2, cz2), 122.4),
            ("CE2-CZ2-CH2", bond_angle_deg(ce2, cz2, ch2), 117.5),
            ("CZ2-CH2-CZ3", bond_angle_deg(cz2, ch2, cz3), 121.3),
            ("CH2-CZ3-CE3", bond_angle_deg(ch2, cz3, ce3), 121.2),
            ("CD2-CE3-CZ3", bond_angle_deg(cd2, ce3, cz3), 118.8),
        ];
        for (name, actual, expected) in trp_angles {
            assert!(
                (actual - expected).abs() < 0.5,
                "Trp {name} angle must match Engh & Huber (1991) {expected:.1} deg within < 0.5 deg, got {actual:.2} deg"
            );
        }

        // 2. Histidine imidazole ring closure (Engh & Huber 1991 CG-ND1-CE1 = 109.3 deg).
        let his = reconstruct_residue_heavy_atoms(Residue::H, 1, &bb[1], None);
        let h_cg = find_atom_pos(&his, "CG");
        let h_nd1 = find_atom_pos(&his, "ND1");
        let h_ce1 = find_atom_pos(&his, "CE1");
        let h_ne2 = find_atom_pos(&his, "NE2");
        let ce1_ne2 = dist(h_ce1, h_ne2);
        assert!(
            (ce1_ne2 - 1.320).abs() < 0.01,
            "His CE1-NE2 ring-closure bond must match canonical 1.320 A within < 0.01 A, got {ce1_ne2:.4} A"
        );
        let cg_nd1_ce1 = bond_angle_deg(h_cg, h_nd1, h_ce1);
        assert!(
            (cg_nd1_ce1 - 109.3).abs() < 0.1,
            "His CG-ND1-CE1 angle must be 109.3 deg, got {cg_nd1_ce1:.2} deg"
        );
    }

    fn atom_cif_names(res: &ResidueAllAtoms) -> Vec<&'static str> {
        res.atom_slice().iter().map(|a| a.cif_name).collect()
    }

    fn single_res_frame_with_chis(
        res: Residue,
        bb: &BackboneResidueAtoms,
        chis_rad: [f32; 4],
    ) -> AnchoredTorsionFrame {
        AnchoredTorsionFrame::from_cartesian(&[res], &[*bb], Some(&[chis_rad]))
            .expect("single-residue torsion frame")
    }

    fn assert_strict_prefix_case(res: Residue, bb: &BackboneResidueAtoms, expected: &[&[&str]]) {
        // Non-modal test angles (authentic +60 deg on chi1, -90, +120, -140; valid Pro Cg-exo).
        let sample_chis = if res == Residue::P {
            [-25.4 * DEG_TO_RAD, 34.4 * DEG_TO_RAD, 0.0, 0.0]
        } else {
            [
                60.0 * DEG_TO_RAD,
                -90.0 * DEG_TO_RAD,
                120.0 * DEG_TO_RAD,
                -140.0 * DEG_TO_RAD,
            ]
        };
        for (k, &exp_names) in expected.iter().enumerate() {
            let mut chis = [f32::NAN; 4];
            chis[..k].copy_from_slice(&sample_chis[..k]);
            let frame = single_res_frame_with_chis(res, bb, chis);
            let built = reconstruct_modeled_residue_heavy_atoms(res, 0, bb, &frame, 1, 0);
            assert_eq!(
                atom_cif_names(&built),
                exp_names,
                "strict prefix mismatch for {res:?} at k={k}"
            );
            for atom in built.atom_slice() {
                assert!(
                    is_finite_vec3(atom.pos),
                    "non-finite atom {} on {res:?} k={k}",
                    atom.cif_name
                );
            }
        }
    }

    const STRICT_PREFIX_MATRIX: &[(Residue, &[&[&str]])] = &[
        (Residue::G, &[&["N", "CA", "C", "O"]]),
        (Residue::A, &[&["N", "CA", "C", "O", "CB"]]),
        (
            Residue::S,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "OG"],
            ],
        ),
        (
            Residue::C,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "SG"],
            ],
        ),
        (
            Residue::U,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "SE"],
            ],
        ),
        (
            Residue::V,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG1", "CG2"],
            ],
        ),
        (
            Residue::T,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "OG1", "CG2"],
            ],
        ),
        (
            Residue::I,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG1", "CG2"],
                &["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
            ],
        ),
        (
            Residue::L,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
            ],
        ),
        (
            Residue::P,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "CD"],
            ],
        ),
        (
            Residue::D,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
            ],
        ),
        (
            Residue::N,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
            ],
        ),
        (
            Residue::F,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &[
                    "N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ",
                ],
            ],
        ),
        (
            Residue::Y,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &[
                    "N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH",
                ],
            ],
        ),
        (
            Residue::H,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
            ],
        ),
        (
            Residue::W,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &[
                    "N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2",
                    "CZ3", "CH2",
                ],
            ],
        ),
        (
            Residue::E,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "CD"],
                &["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
            ],
        ),
        (
            Residue::Q,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "CD"],
                &["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
            ],
        ),
        (
            Residue::M,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "SD"],
                &["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
            ],
        ),
        (
            Residue::K,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "CD"],
                &["N", "CA", "C", "O", "CB", "CG", "CD", "CE"],
                &["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
            ],
        ),
        (
            Residue::R,
            &[
                &["N", "CA", "C", "O", "CB"],
                &["N", "CA", "C", "O", "CB", "CG"],
                &["N", "CA", "C", "O", "CB", "CG", "CD"],
                &["N", "CA", "C", "O", "CB", "CG", "CD", "NE"],
                &[
                    "N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2",
                ],
            ],
        ),
    ];

    #[test]
    fn test_reconstruct_modeled_prefix_all_canonical_and_sec_residue_classes() {
        let seq: Vec<Residue> = STRICT_PREFIX_MATRIX.iter().map(|&(r, _)| r).collect();
        let angles = vec![(-62.0 * DEG_TO_RAD, 145.0 * DEG_TO_RAD, PI); seq.len()];
        let bb_list = synthesize_ideal_backbone(&seq, &angles);

        for (idx, &(res, expected)) in STRICT_PREFIX_MATRIX.iter().enumerate() {
            assert_strict_prefix_case(res, &bb_list[idx], expected);
        }

        // Verify SEC SE carries AtomElement::Selenium ("SE").
        let sec_idx = seq.iter().position(|&r| r == Residue::U).expect("SEC idx");
        let sec_frame = single_res_frame_with_chis(
            Residue::U,
            &bb_list[sec_idx],
            [60.0 * DEG_TO_RAD, 0.0, 0.0, 0.0],
        );
        let sec_built = reconstruct_modeled_residue_heavy_atoms(
            Residue::U,
            0,
            &bb_list[sec_idx],
            &sec_frame,
            1,
            0,
        );
        let se_atom = sec_built
            .atom_slice()
            .iter()
            .find(|a| a.cif_name == "SE")
            .expect("SEC SE atom");
        assert_eq!(se_atom.element, AtomElement::Selenium);
        assert_eq!(se_atom.element.symbol(), "SE");
    }

    #[test]
    fn test_reconstruct_modeled_prefix_proline_guard_and_chi_holes() {
        let pro_bb = synthesize_ideal_backbone(
            &[Residue::P],
            &[(-62.0 * DEG_TO_RAD, 145.0 * DEG_TO_RAD, PI)],
        );
        for (chi1_deg, chi2_deg) in [(60.0_f32, 60.0_f32), (180.0_f32, 180.0_f32)] {
            let bad_pro_frame = single_res_frame_with_chis(
                Residue::P,
                &pro_bb[0],
                [chi1_deg * DEG_TO_RAD, chi2_deg * DEG_TO_RAD, 0.0, 0.0],
            );
            let strict_pro = reconstruct_modeled_residue_heavy_atoms(
                Residue::P,
                0,
                &pro_bb[0],
                &bad_pro_frame,
                1,
                0,
            );
            assert_eq!(
                atom_cif_names(&strict_pro),
                ["N", "CA", "C", "O", "CB", "CG"],
                "non-closing Pro ({chi1_deg}, {chi2_deg}) must omit CD and avoid Dunbrack snap"
            );
            let measured_chi1 = crate::nerf::dihedral_angle(
                pro_bb[0].n,
                pro_bb[0].ca,
                find_atom_pos(&strict_pro, "CB"),
                find_atom_pos(&strict_pro, "CG"),
            )
            .to_degrees();
            let mut delta = (measured_chi1 - chi1_deg).abs();
            if delta > 180.0 {
                delta = (delta - 360.0).abs();
            }
            assert!(
                delta < 0.2,
                "strict Pro CG must preserve authentic chi1={chi1_deg} deg (got {measured_chi1:.2} deg)"
            );
        }

        let kr_bb = synthesize_ideal_backbone(
            &[Residue::K, Residue::R],
            &[(-60.0 * DEG_TO_RAD, -45.0 * DEG_TO_RAD, PI); 2],
        );
        let hole_frame = AnchoredTorsionFrame::from_cartesian(
            &[Residue::K, Residue::R],
            &kr_bb,
            Some(&[
                [
                    60.0 * DEG_TO_RAD,
                    f32::NAN,
                    120.0 * DEG_TO_RAD,
                    -140.0 * DEG_TO_RAD,
                ],
                [
                    60.0 * DEG_TO_RAD,
                    -90.0 * DEG_TO_RAD,
                    f32::NAN,
                    -140.0 * DEG_TO_RAD,
                ],
            ]),
        )
        .expect("hole frame");
        let k_hole =
            reconstruct_modeled_residue_heavy_atoms(Residue::K, 0, &kr_bb[0], &hole_frame, 2, 0);
        assert_eq!(atom_cif_names(&k_hole), ["N", "CA", "C", "O", "CB", "CG"]);
        let r_hole =
            reconstruct_modeled_residue_heavy_atoms(Residue::R, 1, &kr_bb[1], &hole_frame, 2, 1);
        assert_eq!(
            atom_cif_names(&r_hole),
            ["N", "CA", "C", "O", "CB", "CG", "CD"]
        );
    }

    #[test]
    fn test_reconstruct_modeled_prefix_ambiguous_codes_emit_backbone_and_cb_only() {
        let ambig = [Residue::B, Residue::Z, Residue::J, Residue::O, Residue::X];
        let ambig_bb =
            synthesize_ideal_backbone(&ambig, &[(-60.0 * DEG_TO_RAD, -45.0 * DEG_TO_RAD, PI); 5]);
        let ambig_chis = [[
            60.0 * DEG_TO_RAD,
            -90.0 * DEG_TO_RAD,
            120.0 * DEG_TO_RAD,
            -140.0 * DEG_TO_RAD,
        ]; 5];
        let ambig_frame =
            AnchoredTorsionFrame::from_cartesian(&ambig, &ambig_bb, Some(&ambig_chis))
                .expect("ambig frame");
        for (idx, &res) in ambig.iter().enumerate() {
            let built = reconstruct_modeled_residue_heavy_atoms(
                res,
                u16::try_from(idx).unwrap_or(0),
                &ambig_bb[idx],
                &ambig_frame,
                ambig.len(),
                idx,
            );
            assert_eq!(
                atom_cif_names(&built),
                ["N", "CA", "C", "O", "CB"],
                "ambiguous {res:?} must emit strictly backbone+CB"
            );
        }
    }

    #[test]
    fn test_reconstruct_modeled_prefix_corrupt_and_degenerate_frames_fail_closed() {
        let kr_bb = synthesize_ideal_backbone(
            &[Residue::K, Residue::U],
            &[(-60.0 * DEG_TO_RAD, -45.0 * DEG_TO_RAD, PI); 2],
        );
        let full_frame = AnchoredTorsionFrame::from_cartesian(
            &[Residue::K, Residue::U],
            &kr_bb,
            Some(&[
                [
                    60.0 * DEG_TO_RAD,
                    -90.0 * DEG_TO_RAD,
                    120.0 * DEG_TO_RAD,
                    -140.0 * DEG_TO_RAD,
                ],
                [60.0 * DEG_TO_RAD, f32::NAN, f32::NAN, f32::NAN],
            ]),
        )
        .expect("full frame");
        let bb_cb = ["N", "CA", "C", "O", "CB"];

        assert_eq!(
            atom_cif_names(&reconstruct_modeled_residue_heavy_atoms(
                Residue::K,
                0,
                &kr_bb[0],
                &full_frame,
                99,
                0,
            )),
            bb_cb
        );
        assert_eq!(
            atom_cif_names(&reconstruct_modeled_residue_heavy_atoms(
                Residue::K,
                0,
                &kr_bb[0],
                &full_frame,
                2,
                5,
            )),
            bb_cb
        );

        let mut empty_slab_frame = full_frame.clone();
        empty_slab_frame.chi_slab.clear();
        assert_eq!(
            atom_cif_names(&reconstruct_modeled_residue_heavy_atoms(
                Residue::K,
                0,
                &kr_bb[0],
                &empty_slab_frame,
                2,
                0,
            )),
            bb_cb
        );

        let mut overflow_frame = full_frame.clone();
        overflow_frame.chi_offsets[0] = u32::MAX;
        assert_eq!(
            atom_cif_names(&reconstruct_modeled_residue_heavy_atoms(
                Residue::K,
                0,
                &kr_bb[0],
                &overflow_frame,
                2,
                0,
            )),
            bb_cb
        );

        // Legacy .p3d v4 SEC with chi_mask == 0 must fail closed to backbone+CB without OOB.
        let mut legacy_sec_frame = full_frame.clone();
        legacy_sec_frame.torsions[1].packed_meta = legacy_sec_frame.torsions[1]
            .packed_meta
            .with_chi_mask(ChiMask(0));
        assert_eq!(
            atom_cif_names(&reconstruct_modeled_residue_heavy_atoms(
                Residue::U,
                1,
                &kr_bb[1],
                &legacy_sec_frame,
                2,
                1,
            )),
            bb_cb
        );

        let collinear = BackboneResidueAtoms {
            n: [0.0, 0.0, 0.0],
            ca: [1.458, 0.0, 0.0],
            c: [2.0, 1.4, 0.0],
            o: [2.0, 2.6, 0.0],
            cb: [2.979, 0.0, 0.0],
        };
        assert_eq!(
            atom_cif_names(&reconstruct_modeled_residue_heavy_atoms(
                Residue::K,
                0,
                &collinear,
                &full_frame,
                2,
                0,
            )),
            bb_cb
        );
    }

    #[test]
    fn test_reconstruct_modeled_prefix_unrecoverable_cb_triads_fail_closed() {
        let seq = [Residue::K, Residue::P];
        let ideal_bb =
            synthesize_ideal_backbone(&seq, &[(-62.0 * DEG_TO_RAD, 145.0 * DEG_TO_RAD, PI); 2]);
        let frame = AnchoredTorsionFrame::from_cartesian(
            &seq,
            &ideal_bb,
            Some(&[
                [
                    60.0 * DEG_TO_RAD,
                    -90.0 * DEG_TO_RAD,
                    120.0 * DEG_TO_RAD,
                    -140.0 * DEG_TO_RAD,
                ],
                [-25.4 * DEG_TO_RAD, 34.4 * DEG_TO_RAD, f32::NAN, f32::NAN],
            ]),
        )
        .expect("modeled K/P frame");
        let bb_cb = ["N", "CA", "C", "O", "CB"];

        // (a) Collapsed CB + collapsed C (bb.cb == bb.ca && bb.c == bb.ca)
        let collapsed_c = BackboneResidueAtoms {
            n: [0.0, 0.0, 0.0],
            ca: [1.458, 0.0, 0.0],
            c: [1.458, 0.0, 0.0],
            o: [1.458, 1.231, 0.0],
            cb: [1.458, 0.0, 0.0],
        };
        // (b) Collapsed CB + NaN C
        let nan_c = BackboneResidueAtoms {
            c: [f32::NAN; 3],
            ..collapsed_c
        };
        // (c) Collapsed CB + collinear (N, CA, C)
        let collinear_ncac = BackboneResidueAtoms {
            n: [0.0, 0.0, 0.0],
            ca: [1.458, 0.0, 0.0],
            c: [2.983, 0.0, 0.0],
            o: [2.983, 1.231, 0.0],
            cb: [1.458, 0.0, 0.0],
        };
        // (d) Non-finite CB + degenerate C
        let nan_cb_and_c = BackboneResidueAtoms {
            cb: [f32::NAN; 3],
            ..collapsed_c
        };

        for (label, bad_bb) in [
            ("collapsed_c", collapsed_c),
            ("nan_c", nan_c),
            ("collinear_ncac", collinear_ncac),
            ("nan_cb_and_c", nan_cb_and_c),
        ] {
            let k_res =
                reconstruct_modeled_residue_heavy_atoms(Residue::K, 0, &bad_bb, &frame, 2, 0);
            assert_eq!(
                atom_cif_names(&k_res),
                bb_cb,
                "Lys under {label} must fail closed without fabricating sidechain atoms"
            );
            let p_res =
                reconstruct_modeled_residue_heavy_atoms(Residue::P, 1, &bad_bb, &frame, 2, 1);
            assert_eq!(
                atom_cif_names(&p_res),
                bb_cb,
                "Pro under {label} must fail closed without fabricating sidechain atoms"
            );
        }
    }
}
