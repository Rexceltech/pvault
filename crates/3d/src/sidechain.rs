//! Canonical IUPAC All-Atom Heavy Sidechain Forward Kinematics, Proline Ring Closure,
//! and $O(M)$ Spatial-Hash Burial Ambient Occlusion (`pvault_3d::sidechain`).
//!
//! Reconstructs all non-hydrogen heavy atoms (`N`, `CA`, `C`, `O`, `CB` + sidechain trees,
//! tetrahedral/planar forks, and closed `Phe`/`Tyr`/`Trp`/`His`/`Pro` rings) from
//! [`BackboneResidueAtoms`] and [`AnchoredTorsionFrame::chi_slab`] using Engh & Huber (1991)
//! equilibrium geometry and Dunbrack (2011) backbone-independent modal rotamer fallbacks.

use crate::nerf::{
    AnchoredTorsionFrame, BOND_ANGLE_N_C_CA_CB, BOND_LEN_CA_CB_PRO, BackboneResidueAtoms, ChiMask,
    DIHEDRAL_N_C_CA_CB_PRO, NerfBondGeometry, dist, dist_sq, dot, nerf_place_atom_precomputed,
    nerf_place_atom_with_sincos, sub,
};
use core::f32::consts::PI;
use pvault_core::types::Residue;

/// Maximum heavy atoms per canonical residue (`Trp` = 5 backbone + 9 indole = 14).
pub const MAX_RESIDUE_HEAVY_ATOMS: usize = 14;
/// Maximum intra-residue covalent bonds (`Trp` = 4 backbone + 11 sidechain/ring = 15).
pub const MAX_RESIDUE_BONDS: usize = 15;

const DEG_TO_RAD: f32 = PI / 180.0;
/// Exact IUPAC tetrahedral fork offset ($\pm 122.6^\circ$) around $sp^3$ branch centers.
const TETRA_BRANCH_RAD: f32 = 122.6 * DEG_TO_RAD;
const PRO_CG_ENDO_CHI1_RAD: f32 = 29.6 * DEG_TO_RAD;
const PRO_CG_ENDO_CHI2_RAD: f32 = -34.8 * DEG_TO_RAD;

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

    append_sidechain_beyond_cb(
        &mut out,
        res,
        col_idx,
        [n_idx, ca_idx, cb_idx],
        cb_pos,
        bb,
        chis,
    );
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
fn resolve_non_gly_cb(res: Residue, bb: &BackboneResidueAtoms) -> [f32; 3] {
    if res == Residue::P {
        let geom = NerfBondGeometry::from_bond(BOND_LEN_CA_CB_PRO, BOND_ANGLE_N_C_CA_CB);
        let (sin_d, cos_d) = DIHEDRAL_N_C_CA_CB_PRO.sin_cos();
        let ideal_pro_cb = nerf_place_atom_with_sincos(bb.n, bb.c, bb.ca, geom, sin_d, cos_d);
        if dist_sq(bb.cb, bb.ca) < 0.25 {
            return ideal_pro_cb;
        }
        // Preserve authentic experimental/NeRF Proline CB unless it was placed with wide acyclic angle
        let cos_ncacb = dot(
            crate::nerf::normalize(sub(bb.n, bb.ca)),
            crate::nerf::normalize(sub(bb.cb, bb.ca)),
        )
        .clamp(-1.0, 1.0);
        if cos_ncacb.acos() > (107.5 * DEG_TO_RAD) {
            return ideal_pro_cb;
        }
        return bb.cb;
    }
    if dist_sq(bb.cb, bb.ca) >= 0.25 {
        bb.cb
    } else {
        place(bb.n, bb.c, bb.ca, 1.521, 110.5, 122.5 * DEG_TO_RAD)
    }
}

fn append_sidechain_beyond_cb(
    out: &mut ResidueAllAtoms,
    res: Residue,
    col: u16,
    backbone_slots: [u8; 3],
    cb: [f32; 3],
    bb: &BackboneResidueAtoms,
    chis: [f32; 4],
) {
    let [n_idx, _ca_idx, cb_idx] = backbone_slots;
    let (n, ca) = (bb.n, bb.ca);
    let parent = SidechainBranchParent {
        res,
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
    };
    match res {
        Residue::S => {
            let og = place(n, ca, cb, 1.417, 110.8, chis[0]);
            let og_i = out.push_atom(side_atom(og, " OG ", "OG", AtomElement::Oxygen, col));
            out.push_bond(cb_idx, og_i, false);
        }
        Residue::C => {
            let sg = place(n, ca, cb, 1.808, 114.1, chis[0]);
            let sg_i = out.push_atom(side_atom(sg, " SG ", "SG", AtomElement::Sulfur, col));
            out.push_bond(cb_idx, sg_i, false);
        }
        Residue::U => {
            let se = place(n, ca, cb, 1.950, 114.0, chis[0]);
            let se_i = out.push_atom(side_atom(se, " SE ", "SE", AtomElement::Selenium, col));
            out.push_bond(cb_idx, se_i, false);
        }
        Residue::V => {
            // IUPAC (2S)-Valine: CG1 (pro-R) at chi_1; CG2 (pro-S) at chi_1 + 122.6 deg
            let cg1 = place(n, ca, cb, 1.521, 110.5, chis[0]);
            let cg2 = place(n, ca, cb, 1.521, 110.5, chis[0] + TETRA_BRANCH_RAD);
            let cg1_i = out.push_atom(side_atom(cg1, " CG1", "CG1", AtomElement::Carbon, col));
            let cg2_i = out.push_atom(side_atom(cg2, " CG2", "CG2", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg1_i, false);
            out.push_bond(cb_idx, cg2_i, false);
        }
        Residue::T => {
            // IUPAC (2S,3R)-Threonine: OG1 at chi_1; CG2 at chi_1 - 122.6 deg
            let og1 = place(n, ca, cb, 1.433, 109.6, chis[0]);
            let cg2 = place(n, ca, cb, 1.521, 110.5, chis[0] - TETRA_BRANCH_RAD);
            let og1_i = out.push_atom(side_atom(og1, " OG1", "OG1", AtomElement::Oxygen, col));
            let cg2_i = out.push_atom(side_atom(cg2, " CG2", "CG2", AtomElement::Carbon, col));
            out.push_bond(cb_idx, og1_i, false);
            out.push_bond(cb_idx, cg2_i, false);
        }
        Residue::I => {
            // IUPAC (2S,3S)-Isoleucine: CG1 at chi_1; CG2 at chi_1 - 122.6 deg; CD1 at chi_2
            let cg1 = place(n, ca, cb, 1.530, 110.4, chis[0]);
            let cg2 = place(n, ca, cb, 1.521, 110.5, chis[0] - TETRA_BRANCH_RAD);
            let cd1 = place(ca, cb, cg1, 1.516, 113.9, chis[1]);
            let cg1_i = out.push_atom(side_atom(cg1, " CG1", "CG1", AtomElement::Carbon, col));
            let cg2_i = out.push_atom(side_atom(cg2, " CG2", "CG2", AtomElement::Carbon, col));
            let cd1_i = out.push_atom(side_atom(cd1, " CD1", "CD1", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg1_i, false);
            out.push_bond(cb_idx, cg2_i, false);
            out.push_bond(cg1_i, cd1_i, false);
        }
        Residue::L => {
            // IUPAC (2S)-Leucine: CD1 (pro-R) at chi_2; CD2 (pro-S) at chi_2 + 122.6 deg
            let cg = place(n, ca, cb, 1.530, 114.1, chis[0]);
            let cd1 = place(ca, cb, cg, 1.521, 110.7, chis[1]);
            let cd2 = place(ca, cb, cg, 1.521, 110.7, chis[1] + TETRA_BRANCH_RAD);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            let cd1_i = out.push_atom(side_atom(cd1, " CD1", "CD1", AtomElement::Carbon, col));
            let cd2_i = out.push_atom(side_atom(cd2, " CD2", "CD2", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
            out.push_bond(cg_i, cd1_i, false);
            out.push_bond(cg_i, cd2_i, false);
        }
        Residue::P => append_proline_ring(out, col, [n_idx, cb_idx], n, ca, cb, chis),
        Residue::D | Residue::N | Residue::E | Residue::Q => {
            append_carboxyl_or_amide_sidechain(out, &parent);
        }
        Residue::M | Residue::K | Residue::R => {
            append_linear_basic_or_thioether_sidechain(out, &parent);
        }
        Residue::F | Residue::Y | Residue::H | Residue::W => {
            append_aromatic_ring_sidechain(out, &parent);
        }
        _ => {}
    }
}

#[derive(Copy, Clone)]
struct SidechainBranchParent {
    res: Residue,
    col: u16,
    cb_idx: u8,
    n: [f32; 3],
    ca: [f32; 3],
    cb: [f32; 3],
    chis: [f32; 4],
}

fn append_proline_ring(
    out: &mut ResidueAllAtoms,
    col: u16,
    slots: [u8; 2],
    n: [f32; 3],
    ca: [f32; 3],
    cb: [f32; 3],
    chis: [f32; 4],
) {
    let [n_idx, cb_idx] = slots;
    let mut cg = place(n, ca, cb, 1.492, 104.5, chis[0]);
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
    } = parent;
    match res {
        Residue::D | Residue::N => {
            let cg = place(n, ca, cb, 1.516, 112.6, chis[0]);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
            if res == Residue::D {
                let od1 = place(ca, cb, cg, 1.250, 118.5, chis[1]);
                let od2 = place(ca, cb, cg, 1.250, 118.5, chis[1] + PI);
                let od1_i = out.push_atom(side_atom(od1, " OD1", "OD1", AtomElement::Oxygen, col));
                let od2_i = out.push_atom(side_atom(od2, " OD2", "OD2", AtomElement::Oxygen, col));
                out.push_bond(cg_i, od1_i, false);
                out.push_bond(cg_i, od2_i, false);
            } else {
                let od1 = place(ca, cb, cg, 1.231, 120.8, chis[1]);
                let nd2 = place(ca, cb, cg, 1.328, 116.5, chis[1] + PI);
                let od1_i = out.push_atom(side_atom(od1, " OD1", "OD1", AtomElement::Oxygen, col));
                let nd2_i =
                    out.push_atom(side_atom(nd2, " ND2", "ND2", AtomElement::Nitrogen, col));
                out.push_bond(cg_i, od1_i, false);
                out.push_bond(cg_i, nd2_i, false);
            }
        }
        Residue::E | Residue::Q => {
            let cg = place(n, ca, cb, 1.520, 114.1, chis[0]);
            let cd = place(ca, cb, cg, 1.516, 112.6, chis[1]);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            let cd_i = out.push_atom(side_atom(cd, " CD ", "CD", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
            out.push_bond(cg_i, cd_i, false);
            if res == Residue::E {
                let oe1 = place(cb, cg, cd, 1.250, 118.5, chis[2]);
                let oe2 = place(cb, cg, cd, 1.250, 118.5, chis[2] + PI);
                let oe1_i = out.push_atom(side_atom(oe1, " OE1", "OE1", AtomElement::Oxygen, col));
                let oe2_i = out.push_atom(side_atom(oe2, " OE2", "OE2", AtomElement::Oxygen, col));
                out.push_bond(cd_i, oe1_i, false);
                out.push_bond(cd_i, oe2_i, false);
            } else {
                let oe1 = place(cb, cg, cd, 1.231, 120.8, chis[2]);
                let ne2 = place(cb, cg, cd, 1.328, 116.5, chis[2] + PI);
                let oe1_i = out.push_atom(side_atom(oe1, " OE1", "OE1", AtomElement::Oxygen, col));
                let ne2_i =
                    out.push_atom(side_atom(ne2, " NE2", "NE2", AtomElement::Nitrogen, col));
                out.push_bond(cd_i, oe1_i, false);
                out.push_bond(cd_i, ne2_i, false);
            }
        }
        _ => {}
    }
}

fn append_linear_basic_or_thioether_sidechain(
    out: &mut ResidueAllAtoms,
    parent: &SidechainBranchParent,
) {
    let &SidechainBranchParent {
        res,
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
    } = parent;
    match res {
        Residue::M => {
            let cg = place(n, ca, cb, 1.520, 114.1, chis[0]);
            let sd = place(ca, cb, cg, 1.807, 112.7, chis[1]);
            let ce = place(cb, cg, sd, 1.791, 100.9, chis[2]);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            let sd_i = out.push_atom(side_atom(sd, " SD ", "SD", AtomElement::Sulfur, col));
            let ce_i = out.push_atom(side_atom(ce, " CE ", "CE", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
            out.push_bond(cg_i, sd_i, false);
            out.push_bond(sd_i, ce_i, false);
        }
        Residue::K => {
            let cg = place(n, ca, cb, 1.520, 114.1, chis[0]);
            let cd = place(ca, cb, cg, 1.520, 111.6, chis[1]);
            let ce = place(cb, cg, cd, 1.520, 111.6, chis[2]);
            let nz = place(cg, cd, ce, 1.489, 111.9, chis[3]);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            let cd_i = out.push_atom(side_atom(cd, " CD ", "CD", AtomElement::Carbon, col));
            let ce_i = out.push_atom(side_atom(ce, " CE ", "CE", AtomElement::Carbon, col));
            let nz_i = out.push_atom(side_atom(nz, " NZ ", "NZ", AtomElement::Nitrogen, col));
            out.push_bond(cb_idx, cg_i, false);
            out.push_bond(cg_i, cd_i, false);
            out.push_bond(cd_i, ce_i, false);
            out.push_bond(ce_i, nz_i, false);
        }
        Residue::R => {
            let cg = place(n, ca, cb, 1.520, 114.1, chis[0]);
            let cd = place(ca, cb, cg, 1.520, 111.6, chis[1]);
            let ne = place(cb, cg, cd, 1.461, 112.0, chis[2]);
            let cz = place(cg, cd, ne, 1.329, 124.2, chis[3]);
            let nh1 = place(cd, ne, cz, 1.326, 120.0, 0.0);
            let nh2 = place(cd, ne, cz, 1.326, 120.0, PI);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            let cd_i = out.push_atom(side_atom(cd, " CD ", "CD", AtomElement::Carbon, col));
            let ne_i = out.push_atom(side_atom(ne, " NE ", "NE", AtomElement::Nitrogen, col));
            let cz_i = out.push_atom(side_atom(cz, " CZ ", "CZ", AtomElement::Carbon, col));
            let nh1_i = out.push_atom(side_atom(nh1, " NH1", "NH1", AtomElement::Nitrogen, col));
            let nh2_i = out.push_atom(side_atom(nh2, " NH2", "NH2", AtomElement::Nitrogen, col));
            out.push_bond(cb_idx, cg_i, false);
            out.push_bond(cg_i, cd_i, false);
            out.push_bond(cd_i, ne_i, false);
            out.push_bond(ne_i, cz_i, false);
            out.push_bond(cz_i, nh1_i, false);
            out.push_bond(cz_i, nh2_i, false);
        }
        _ => {}
    }
}

fn append_aromatic_ring_sidechain(out: &mut ResidueAllAtoms, parent: &SidechainBranchParent) {
    let &SidechainBranchParent {
        res,
        col,
        cb_idx,
        n,
        ca,
        cb,
        chis,
    } = parent;
    match res {
        Residue::F | Residue::Y => {
            let cg = place(n, ca, cb, 1.507, 113.8, chis[0]);
            let cd1 = place(ca, cb, cg, 1.390, 120.0, chis[1]);
            let cd2 = place(ca, cb, cg, 1.390, 120.0, chis[1] + PI);
            let ce1 = place(cb, cg, cd1, 1.390, 120.0, PI);
            let ce2 = place(cb, cg, cd2, 1.390, 120.0, PI);
            let cz = place(cg, cd1, ce1, 1.390, 120.0, 0.0);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            let cd1_i = out.push_atom(side_atom(cd1, " CD1", "CD1", AtomElement::Carbon, col));
            let cd2_i = out.push_atom(side_atom(cd2, " CD2", "CD2", AtomElement::Carbon, col));
            let ce1_i = out.push_atom(side_atom(ce1, " CE1", "CE1", AtomElement::Carbon, col));
            let ce2_i = out.push_atom(side_atom(ce2, " CE2", "CE2", AtomElement::Carbon, col));
            let cz_i = out.push_atom(side_atom(cz, " CZ ", "CZ", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
            out.push_bond(cg_i, cd1_i, false);
            out.push_bond(cg_i, cd2_i, false);
            out.push_bond(cd1_i, ce1_i, false);
            out.push_bond(cd2_i, ce2_i, false);
            out.push_bond(ce1_i, cz_i, false);
            out.push_bond(ce2_i, cz_i, false);
            if res == Residue::Y {
                let oh = place(cd1, ce1, cz, 1.376, 120.0, PI);
                let oh_i = out.push_atom(side_atom(oh, " OH ", "OH", AtomElement::Oxygen, col));
                out.push_bond(cz_i, oh_i, false);
            }
        }
        Residue::H => {
            let cg = place(n, ca, cb, 1.497, 113.8, chis[0]);
            let nd1 = place(ca, cb, cg, 1.378, 122.7, chis[1]);
            let cd2 = place(ca, cb, cg, 1.354, 131.2, chis[1] + PI);
            let ce1 = place(cb, cg, nd1, 1.321, 109.0, PI);
            let ne2 = place(cb, cg, cd2, 1.374, 107.2, PI);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            let nd1_i = out.push_atom(side_atom(nd1, " ND1", "ND1", AtomElement::Nitrogen, col));
            let cd2_i = out.push_atom(side_atom(cd2, " CD2", "CD2", AtomElement::Carbon, col));
            let ce1_i = out.push_atom(side_atom(ce1, " CE1", "CE1", AtomElement::Carbon, col));
            let ne2_i = out.push_atom(side_atom(ne2, " NE2", "NE2", AtomElement::Nitrogen, col));
            out.push_bond(cb_idx, cg_i, false);
            out.push_bond(cg_i, nd1_i, false);
            out.push_bond(cg_i, cd2_i, false);
            out.push_bond(nd1_i, ce1_i, false);
            out.push_bond(cd2_i, ne2_i, false);
            out.push_bond(ce1_i, ne2_i, false);
        }
        Residue::W => {
            let cg = place(n, ca, cb, 1.498, 113.8, chis[0]);
            let cd1 = place(ca, cb, cg, 1.365, 126.4, chis[1]);
            let cd2 = place(ca, cb, cg, 1.433, 126.4, chis[1] + PI);
            let ne1 = place(cb, cg, cd1, 1.374, 110.2, PI);
            let ce2 = place(cb, cg, cd2, 1.409, 107.2, PI);
            let ce3 = place(cb, cg, cd2, 1.400, 132.8, 0.0);
            let cz2 = place(cg, cd2, ce2, 1.394, 120.0, PI);
            let cz3 = place(cg, cd2, ce3, 1.394, 120.0, PI);
            let ch2 = place(cd2, ce2, cz2, 1.394, 120.0, 0.0);
            let cg_i = out.push_atom(side_atom(cg, " CG ", "CG", AtomElement::Carbon, col));
            let cd1_i = out.push_atom(side_atom(cd1, " CD1", "CD1", AtomElement::Carbon, col));
            let cd2_i = out.push_atom(side_atom(cd2, " CD2", "CD2", AtomElement::Carbon, col));
            let ne1_i = out.push_atom(side_atom(ne1, " NE1", "NE1", AtomElement::Nitrogen, col));
            let ce2_i = out.push_atom(side_atom(ce2, " CE2", "CE2", AtomElement::Carbon, col));
            let ce3_i = out.push_atom(side_atom(ce3, " CE3", "CE3", AtomElement::Carbon, col));
            let cz2_i = out.push_atom(side_atom(cz2, " CZ2", "CZ2", AtomElement::Carbon, col));
            let cz3_i = out.push_atom(side_atom(cz3, " CZ3", "CZ3", AtomElement::Carbon, col));
            let ch2_i = out.push_atom(side_atom(ch2, " CH2", "CH2", AtomElement::Carbon, col));
            out.push_bond(cb_idx, cg_i, false);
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
        _ => {}
    }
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

    let valid_chi_frame = chi_frame.filter(|f| f.torsions.len() == backbone.len());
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
            valid_chi_frame.and_then(|frame| {
                let q_slice = frame.chi_angles(idx);
                if q_slice.is_empty() {
                    None
                } else {
                    let cnt = q_slice.len().min(4);
                    for (dst, q) in chi_buf.iter_mut().zip(q_slice.iter().take(cnt)) {
                        *dst = q.to_radians();
                    }
                    Some(&chi_buf[..cnt])
                }
            })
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
}
