//! Streaming `PDB` & `mmCIF` (`.cif`) Coordinate Parser (`pvault_3d::pdb_ingest`).
//!
//! Architecture & Invariants:
//! - Zero-AST streaming coordinate extraction via stack-allocated [`ResidueAtomAccumulator`] and
//!   closed [`BackboneAtomSlot`] ADTs.
//! - Niche-optimized [`AlphaFoldFragmentId`] (`NonZeroU16`) ensuring only `F1` claims the bare
//!   canonical `UniProt` accession (`P0A6F5`) and secondary `UniProt` entry code (`CH60_ECOLI`),
//!   while `F2+` fragments use fragment-qualified identifiers (`P0A6F5-F2`).
//! - Multi-model (`MODEL 1..M`) grouping for NMR ensembles and provenance-attributed `.pdb` export.

pub mod mmcif;
pub mod pdb;

pub use crate::export::{
    ExportTempFactorTrack, MmcifTemplateExportSpec, PdbExportSpec, format_mmcif_template,
    format_pdb_with_provenance, residue_to_three_letter,
};
pub use mmcif::*;
pub use pdb::*;

use crate::nerf::{
    AnchoredTorsionFrame, BOND_ANGLE_CA_C_O, BOND_ANGLE_N_C_CA_CB, BOND_LEN_C_O, BOND_LEN_CA_CB,
    BOND_LEN_CA_CB_PRO, BackboneResidueAtoms, DIHEDRAL_N_C_CA_CB, DIHEDRAL_N_C_CA_CB_PRO,
    NerfBondGeometry, PEPTIDE_BREAK_C_N_DIST_SQ_MAX, PolymerGapRun, dihedral_angle,
    nerf_place_atom_with_sincos,
};
use crate::state3di::extract_3di_sequence_with_gaps;
use core::num::NonZeroU16;
use pvault_core::types::{
    COFACTOR_CONTACT_DIST_SQ_ANGSTROM, CofactorCode, ExperimentalResolution,
    MAX_COFACTORS_PER_CHAIN, Residue, State3Di, StructureSource, TaxId, UNANNOTATED_PLDDT_SENTINEL,
    decode_modality_scalar_quality, dequantize_experimental_bfactor_half,
    quantize_experimental_bfactor_half,
};
use std::collections::HashMap;
use std::fmt::Write as _;

/// Hard upper bound (`4 MiB`) on raw inline `.pdb` / `.cif` coordinate text accepted by
/// on-the-fly `State3Di-v2` query encoding (`RM-45`, `INV-INLINE-3DI-QUERY-ENCODE`).
pub const MAX_INLINE_STRUCTURE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum polypeptide chain length (`4,096` residues) accepted for on-the-fly `State3Di-v2`
/// query encoding (`RM-45`, `INV-INLINE-3DI-QUERY-ENCODE`).
pub const MAX_3DI_QUERY_RESIDUES: usize = 4_096;

/// Closed domain discriminator for 3D structure coordinate file syntax.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StructureInputFormat {
    /// Macromolecular Crystallographic Information File (`mmCIF` / `ModelCIF`, `.cif`).
    Mmcif = 0,
    /// Legacy 80-column Protein Data Bank coordinate format (`.pdb` / `.ent`).
    LegacyPdb = 1,
}

impl StructureInputFormat {
    /// Detects [`StructureInputFormat`] from an optional file name and raw uncompressed header bytes.
    #[must_use]
    pub fn detect(file_name_hint: Option<&str>, raw_bytes: &[u8]) -> Self {
        if let Some(name) = file_name_hint {
            let lower = name.to_ascii_lowercase();
            let stripped = lower
                .strip_suffix(".gz")
                .or_else(|| lower.strip_suffix(".zst"))
                .unwrap_or(&lower);
            let ext = std::path::Path::new(stripped)
                .extension()
                .and_then(|e| e.to_str());
            if ext.is_some_and(|e| e.eq_ignore_ascii_case("cif") || e.eq_ignore_ascii_case("mmcif"))
            {
                return Self::Mmcif;
            }
            if ext.is_some_and(|e| e.eq_ignore_ascii_case("pdb") || e.eq_ignore_ascii_case("ent")) {
                return Self::LegacyPdb;
            }
        }
        let prefix_len = raw_bytes.len().min(2048);
        let prefix = std::str::from_utf8(&raw_bytes[..prefix_len]).unwrap_or("");
        for line in prefix.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("data_")
                || trimmed.starts_with("loop_")
                || trimmed.starts_with("_entry.")
                || trimmed.starts_with("_atom_site.")
            {
                return Self::Mmcif;
            }
            if trimmed.starts_with("HEADER")
                || trimmed.starts_with("ATOM  ")
                || trimmed.starts_with("MODEL ")
                || trimmed.starts_with("TITLE ")
            {
                return Self::LegacyPdb;
            }
        }
        Self::LegacyPdb
    }
}

/// Closed domain discriminator for outer stream compression wrapping.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompressionWrapping {
    Uncompressed = 0,
    Gzip = 1,
}

impl CompressionWrapping {
    /// Detects gzip magic bytes (`[0x1f, 0x8b]`) or `.gz` extension.
    #[inline]
    #[must_use]
    pub fn detect(file_name_hint: Option<&str>, bytes: &[u8]) -> Self {
        if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
            return Self::Gzip;
        }
        if file_name_hint.is_some_and(|n| {
            std::path::Path::new(n)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
        }) {
            return Self::Gzip;
        }
        Self::Uncompressed
    }
}

/// Niche-optimized 1-based `AlphaFold` fragment identifier (`AF-<ACC>-F<N>-model_v4`).
/// `Option<AlphaFoldFragmentId>` occupies 2 bytes (`0` niche).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AlphaFoldFragmentId(pub NonZeroU16);

impl AlphaFoldFragmentId {
    /// Primary N-terminal fragment (`F1`), which claims the bare canonical `UniProt` accession and `db_code`.
    pub const CANONICAL_F1: Self = match NonZeroU16::new(1) {
        Some(nz) => Self(nz),
        None => unreachable!(),
    };

    #[inline]
    #[must_use]
    pub const fn new(fragment_num: u16) -> Option<Self> {
        match NonZeroU16::new(fragment_num) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    #[inline]
    #[must_use]
    pub const fn is_canonical_f1(self) -> bool {
        self.0.get() == 1
    }
}

/// Closed 5-slot backbone + $C_\beta$ atom role discriminator.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BackboneAtomSlot {
    N = 0,
    Ca = 1,
    C = 2,
    O = 3,
    Cb = 4,
}

impl BackboneAtomSlot {
    pub const MANDATORY_TRIAD_MASK: u8 =
        (1u8 << (Self::N as u8)) | (1u8 << (Self::Ca as u8)) | (1u8 << (Self::C as u8));

    #[inline]
    #[must_use]
    pub const fn from_atom_name_bytes(bytes: &[u8]) -> Option<Self> {
        match trim_ascii_fast(bytes) {
            b"N" => Some(Self::N),
            b"CA" => Some(Self::Ca),
            b"C" => Some(Self::C),
            b"O" | b"OXT" => Some(Self::O),
            b"CB" => Some(Self::Cb),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Closed 4-slot sidechain heavy-atom role discriminator for canonical IUPAC `chi_1..chi_4`
/// dihedral extraction (`3D-01`, Lovell et al., *Proteins* 2000).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ChiAtomSlot {
    /// $\gamma$ heavy atom defining `chi_1 = dihedral(N, CA, CB, X_gamma)`.
    Gamma = 0,
    /// $\delta$ heavy atom defining `chi_2 = dihedral(CA, CB, X_gamma, X_delta)`.
    Delta = 1,
    /// $\epsilon$ heavy atom defining `chi_3 = dihedral(CB, X_gamma, X_delta, X_epsilon)`.
    Epsilon = 2,
    /// $\zeta$ heavy atom defining `chi_4 = dihedral(X_gamma, X_delta, X_epsilon, X_zeta)`.
    Zeta = 3,
}

impl ChiAtomSlot {
    #[inline]
    #[must_use]
    pub const fn from_atom_name_bytes(bytes: &[u8]) -> Option<Self> {
        match trim_ascii_fast(bytes) {
            b"CG" | b"CG1" | b"OG" | b"OG1" | b"SG" | b"SEG" => Some(Self::Gamma),
            b"CD" | b"CD1" | b"OD1" | b"ND1" | b"SD" | b"SE" => Some(Self::Delta),
            b"CE" | b"NE" | b"OE1" => Some(Self::Epsilon),
            b"CZ" | b"NZ" => Some(Self::Zeta),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Returns `true` if `bytes` is a coordinating or polar sidechain heavy atom name (`SG`, `ND1`,
/// `NE2`, `OD1`, `OD2`, `OE1`, `OE2`, `OG`, `OG1`, `OH`, `NZ`, `SD`, `NE`, `NH1`, `NH2`, `ND2`, `NE1`).
#[inline]
#[must_use]
pub const fn is_coordinating_sidechain_atom_bytes(bytes: &[u8]) -> bool {
    matches!(
        trim_ascii_fast(bytes),
        b"SG"
            | b"ND1"
            | b"NE2"
            | b"OD1"
            | b"OD2"
            | b"OE1"
            | b"OE2"
            | b"OG"
            | b"OG1"
            | b"OH"
            | b"NZ"
            | b"SD"
            | b"NE"
            | b"NH1"
            | b"NH2"
            | b"ND2"
            | b"NE1"
    )
}

/// Returns `true` if `atom_name_bytes` or `element_bytes` represents a hydrogen/deuterium atom.
#[inline]
#[must_use]
pub const fn is_hydrogen_atom_bytes(atom_name_bytes: &[u8], element_bytes: &[u8]) -> bool {
    let elem = trim_ascii_fast(element_bytes);
    if matches!(elem, b"H" | b"D" | b"h" | b"d") {
        return true;
    }
    if elem.is_empty() {
        let name = trim_ascii_fast(atom_name_bytes);
        if let [b'H' | b'D' | b'h' | b'd', ..] = *name {
            return true;
        }
    }
    false
}

/// Closed discriminator for polymer sequence-number coordinate origin (`INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SeqIdOrigin {
    /// 1-based entity polymer coordinate (`_atom_site.label_seq_id` / SIFTS `RES_BEG`).
    #[default]
    LabelPolySeq = 0,
    /// Author-assigned residue sequence number (`PDB` `resSeq` / `_atom_site.auth_seq_id` / SIFTS `PDB_BEG`).
    AuthorResSeq = 1,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct ResidueAccumulatorKey {
    pub(super) seq_origin: SeqIdOrigin,
    pub(super) res_seq: i32,
    pub(super) ins_code: u8,
}

/// Normalizes an alternate-location indicator byte slice (`' '`, `'.'`, `'?'`, `'A'`, `'B'`, `'1'`, ...)
/// to `b' '` (blank/shared conformer) or an uppercase ASCII conformer byte (`b'A'`, `b'B'`, ...).
#[inline]
#[must_use]
pub(super) const fn normalize_alt_loc_byte(altloc: &[u8]) -> u8 {
    let bytes = trim_ascii_fast(altloc);
    if bytes.is_empty() || matches!(bytes[0], b'.' | b'?') {
        b' '
    } else {
        bytes[0].to_ascii_uppercase()
    }
}

#[inline]
const fn is_preferred_primary_alt_loc(alt: u8) -> bool {
    matches!(alt, b'A' | b'1')
}

/// Single `MODEL 1` heavy `HETATM` atom belonging to a non-solvent biological cofactor or ligand.
#[derive(Copy, Clone, Debug)]
pub struct HetatmHeavyAtom {
    pub code: CofactorCode,
    pub xyz: [f32; 3],
}

/// Stack-allocated per-residue heavy-atom accumulator (`zero heap allocations` per atom row).
#[derive(Copy, Clone, Debug)]
pub struct ResidueAtomAccumulator {
    pub coords: [[f32; 3]; 5],
    pub chi_coords: [[f32; 3]; 4],
    pub chi_present_mask: u8,
    pub sidechain_coords: [[f32; 3]; 6],
    pub sidechain_count: u8,
    pub present_mask: u8,
    pub locked_alt_loc: u8,
    pub backbone_nonblank_mask: u8,
    pub chi_nonblank_mask: u8,
    pub sidechain_nonblank_mask: u8,
    pub ca_b_factor: f32,
    pub seq_origin: SeqIdOrigin,
    pub res_seq: i32,
    pub ins_code: u8,
    pub residue: Residue,
}

impl ResidueAtomAccumulator {
    #[inline]
    #[must_use]
    pub const fn new(res_seq: i32, ins_code: u8, residue: Residue) -> Self {
        Self::new_with_origin(SeqIdOrigin::LabelPolySeq, res_seq, ins_code, residue)
    }

    #[inline]
    #[must_use]
    pub const fn new_with_origin(
        seq_origin: SeqIdOrigin,
        res_seq: i32,
        ins_code: u8,
        residue: Residue,
    ) -> Self {
        Self {
            coords: [[0.0; 3]; 5],
            chi_coords: [[0.0; 3]; 4],
            chi_present_mask: 0,
            sidechain_coords: [[0.0; 3]; 6],
            sidechain_count: 0,
            present_mask: 0,
            locked_alt_loc: b' ',
            backbone_nonblank_mask: 0,
            chi_nonblank_mask: 0,
            sidechain_nonblank_mask: 0,
            ca_b_factor: 0.0,
            seq_origin,
            res_seq,
            ins_code,
            residue,
        }
    }

    #[inline]
    pub(super) const fn key(&self) -> ResidueAccumulatorKey {
        ResidueAccumulatorKey {
            seq_origin: self.seq_origin,
            res_seq: self.res_seq,
            ins_code: self.ins_code,
        }
    }

    /// Evaluates per-residue `altLoc` conformer compatibility and upgrades a secondary-locked
    /// residue (e.g. `'B'` seen before `'A'`) to preferred primary (`'A'` or `'1'`) while retaining
    /// any shared blank `' '` atoms (`INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
    #[inline]
    fn accept_or_upgrade_alt_loc(&mut self, alt_loc: u8) -> bool {
        if alt_loc == b' ' {
            return true;
        }
        if self.locked_alt_loc == b' ' {
            self.locked_alt_loc = alt_loc;
            return true;
        }
        if self.locked_alt_loc == alt_loc {
            return true;
        }
        if is_preferred_primary_alt_loc(alt_loc)
            && !is_preferred_primary_alt_loc(self.locked_alt_loc)
        {
            self.present_mask &= !self.backbone_nonblank_mask;
            if (self.backbone_nonblank_mask & BackboneAtomSlot::Ca.bit()) != 0 {
                self.ca_b_factor = 0.0;
            }
            self.backbone_nonblank_mask = 0;
            self.chi_present_mask &= !self.chi_nonblank_mask;
            self.chi_nonblank_mask = 0;
            if self.sidechain_nonblank_mask != 0 {
                let mut dst = 0usize;
                for src in 0..usize::from(self.sidechain_count) {
                    if (self.sidechain_nonblank_mask & (1u8 << src)) == 0 {
                        self.sidechain_coords[dst] = self.sidechain_coords[src];
                        dst += 1;
                    }
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "dst <= sidechain_count <= 6 fits in u8"
                )]
                {
                    self.sidechain_count = dst as u8;
                }
                self.sidechain_nonblank_mask = 0;
            }
            self.locked_alt_loc = alt_loc;
            return true;
        }
        false
    }

    #[inline]
    #[must_use]
    pub(super) const fn will_accept_backbone_slot(
        &self,
        alt_loc: u8,
        slot: BackboneAtomSlot,
    ) -> bool {
        let bit = slot.bit();
        if alt_loc == b' ' || self.locked_alt_loc == b' ' || self.locked_alt_loc == alt_loc {
            return (self.present_mask & bit) == 0;
        }
        if is_preferred_primary_alt_loc(alt_loc)
            && !is_preferred_primary_alt_loc(self.locked_alt_loc)
        {
            return ((self.present_mask & !self.backbone_nonblank_mask) & bit) == 0;
        }
        false
    }

    #[inline]
    pub fn record_atom(&mut self, slot: BackboneAtomSlot, xyz: [f32; 3], b_factor: f32) {
        self.record_atom_with_alt(b' ', slot, xyz, b_factor);
    }

    #[inline]
    pub fn record_atom_with_alt(
        &mut self,
        alt_loc: u8,
        slot: BackboneAtomSlot,
        xyz: [f32; 3],
        b_factor: f32,
    ) {
        if !self.accept_or_upgrade_alt_loc(alt_loc) {
            return;
        }
        let bit = slot.bit();
        // Keep the first compatible occurrence (e.g. "O" over "OXT"), ensuring CA B-factor / pLDDT
        // extraction is invariant to atom row order while upgrading 'B' -> 'A' deterministically.
        if (self.present_mask & bit) == 0 {
            self.coords[slot as usize] = xyz;
            self.present_mask |= bit;
            if alt_loc != b' ' {
                self.backbone_nonblank_mask |= bit;
            }
            if slot == BackboneAtomSlot::Ca {
                self.ca_b_factor = if b_factor.is_finite() && b_factor > 0.0 {
                    b_factor
                } else {
                    0.0
                };
            }
        }
    }

    #[inline]
    pub fn record_chi_atom(&mut self, slot: ChiAtomSlot, xyz: [f32; 3]) {
        self.record_chi_atom_with_alt(b' ', slot, xyz);
    }

    #[inline]
    pub fn record_chi_atom_with_alt(&mut self, alt_loc: u8, slot: ChiAtomSlot, xyz: [f32; 3]) {
        if !self.accept_or_upgrade_alt_loc(alt_loc) {
            return;
        }
        // In wwPDB CCD, `SE` is the delta selenium in Selenomethionine (`MSE` -> `Residue::M`)
        // and the gamma selenium in Selenocysteine (`SEC` -> `Residue::U`).
        let effective_slot = if self.residue == Residue::U && slot == ChiAtomSlot::Delta {
            ChiAtomSlot::Gamma
        } else {
            slot
        };
        let bit = effective_slot.bit();
        if (self.chi_present_mask & bit) == 0 {
            self.chi_coords[effective_slot as usize] = xyz;
            self.chi_present_mask |= bit;
            if alt_loc != b' ' {
                self.chi_nonblank_mask |= bit;
            }
        }
    }

    #[inline]
    pub fn record_sidechain_atom(&mut self, xyz: [f32; 3]) {
        self.record_sidechain_atom_with_alt(b' ', xyz);
    }

    #[inline]
    pub fn record_sidechain_atom_with_alt(&mut self, alt_loc: u8, xyz: [f32; 3]) {
        if !self.accept_or_upgrade_alt_loc(alt_loc) {
            return;
        }
        let idx = self.sidechain_count as usize;
        if idx < self.sidechain_coords.len() {
            self.sidechain_coords[idx] = xyz;
            if alt_loc != b' ' {
                self.sidechain_nonblank_mask |= 1u8 << idx;
            }
            self.sidechain_count += 1;
        }
    }

    /// Computes canonical IUPAC sidechain `chi_1..chi_4` dihedral angles (in radians) from the
    /// accumulated heavy atoms `(N, CA, CB, X_gamma, X_delta, X_epsilon, X_zeta)`, falling back to
    /// $\pi / 3$ (`60 deg`, staggered $g^+$ rotamer) when experimental sidechain heavy atoms are absent.
    #[inline]
    #[must_use]
    pub fn finalize_chi_radians(&self, bb: &BackboneResidueAtoms) -> [f32; 4] {
        const DEFAULT_CHI_RAD: f32 = std::f32::consts::FRAC_PI_3;
        let mut chis = [DEFAULT_CHI_RAD; 4];
        if (self.present_mask & BackboneAtomSlot::Cb.bit()) == 0 {
            return chis;
        }
        if (self.chi_present_mask & ChiAtomSlot::Gamma.bit()) == 0 {
            return chis;
        }
        let g = self.chi_coords[ChiAtomSlot::Gamma as usize];
        chis[0] = dihedral_angle(bb.n, bb.ca, bb.cb, g);

        if (self.chi_present_mask & ChiAtomSlot::Delta.bit()) == 0 {
            return chis;
        }
        let d = self.chi_coords[ChiAtomSlot::Delta as usize];
        chis[1] = dihedral_angle(bb.ca, bb.cb, g, d);

        if (self.chi_present_mask & ChiAtomSlot::Epsilon.bit()) == 0 {
            return chis;
        }
        let e = self.chi_coords[ChiAtomSlot::Epsilon as usize];
        chis[2] = dihedral_angle(bb.cb, g, d, e);

        if (self.chi_present_mask & ChiAtomSlot::Zeta.bit()) != 0 {
            let z = self.chi_coords[ChiAtomSlot::Zeta as usize];
            chis[3] = dihedral_angle(g, d, e, z);
        }
        chis
    }

    #[inline]
    #[must_use]
    pub const fn has_mandatory_triad(&self) -> bool {
        (self.present_mask & BackboneAtomSlot::MANDATORY_TRIAD_MASK)
            == BackboneAtomSlot::MANDATORY_TRIAD_MASK
    }

    #[inline]
    #[must_use]
    pub const fn ca_b_factor(&self) -> f32 {
        self.ca_b_factor
    }

    /// Finalizes `(BackboneResidueAtoms, ca_b_factor)`, analytically reconstructing missing `O`
    /// or `CB` coordinates if only `(N, CA, C)` were modeled in the experimental structure.
    #[must_use]
    pub fn finalize(&self, next_n: Option<[f32; 3]>) -> Option<(BackboneResidueAtoms, f32)> {
        if !self.has_mandatory_triad() {
            return None;
        }
        let n = self.coords[BackboneAtomSlot::N as usize];
        let ca = self.coords[BackboneAtomSlot::Ca as usize];
        let c = self.coords[BackboneAtomSlot::C as usize];

        let o = if (self.present_mask & BackboneAtomSlot::O.bit()) != 0 {
            self.coords[BackboneAtomSlot::O as usize]
        } else {
            let geom_c_o = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
            let psi = next_n.map_or(-std::f32::consts::FRAC_PI_4, |nn| {
                dihedral_angle(n, ca, c, nn)
            });
            let (sin_psi, cos_psi) = psi.sin_cos();
            nerf_place_atom_with_sincos(n, ca, c, geom_c_o, -sin_psi, -cos_psi)
        };

        let cb = if self.residue == Residue::G {
            ca
        } else if (self.present_mask & BackboneAtomSlot::Cb.bit()) != 0 {
            self.coords[BackboneAtomSlot::Cb as usize]
        } else if self.residue == Residue::P {
            let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB_PRO, BOND_ANGLE_N_C_CA_CB);
            let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB_PRO.sin_cos();
            nerf_place_atom_with_sincos(n, c, ca, geom_ca_cb, cb_sin, cb_cos)
        } else {
            let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
            let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();
            nerf_place_atom_with_sincos(n, c, ca, geom_ca_cb, cb_sin, cb_cos)
        };

        Some((BackboneResidueAtoms { n, ca, c, o, cb }, self.ca_b_factor))
    }
}

/// Modality-pure quantized per-residue and chain-scalar quality output (`RM-120`,
/// `INV-P3D-PER-RESIDUE-CONFIDENCE`, `INV-P3D-PACK-NMR-ELISION`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedChainQuality {
    /// Per-residue quantized quality (`Vec::new()` when elided on NMR or coordinate-only chains;
    /// otherwise `len == residues.len()`, storing `0..=100` `pLDDT` on predicted chains or
    /// `0` unannotated / `1..=255` `0.5 Å²` half-steps on experimental chains).
    pub quality_q: Vec<u8>,
    /// Section 4 Column `0` / Section 2 `RawConformationEntry::mean_quality_q` union byte.
    pub col0_mean_q: u8,
    /// Section 4 Column `1` worst-case quality union byte (`min_plddt_q` or `max_bfactor_h`).
    pub col1_worst_q: u8,
}

/// Quantizes per-residue $C_\alpha$ `B_iso_or_equiv` / `tempFactor` values according to modality:
/// - **Experimental (`is_experimental == true`)**:
///   - All `b_i <= 0.0` (e.g. Solution NMR): elides `quality_q` (`0 B`), `col0 = 0`, `col1 = 0`.
///   - Any `b_i > 0.0`: `quality_q[i] = 0` where `b_i <= 0.0` and `1..=255` (`0.5 Å²` steps) where
///     `b_i > 0.0`; `col0_mean_q` averages strictly over `{b_i | b_i > 0.0}`; `col1_worst_q = max_i`.
/// - **Predicted (`is_experimental == false`)**:
///   - All `b_i <= 0.0` and `global_plddt_override.is_none()` (coordinate-only upload): elides
///     `quality_q` (`0 B`), `col0 = UNANNOTATED_PLDDT_SENTINEL` (`255`), `col1 = 255`.
///   - Otherwise: `quality_q[i] = round(clamp(eff_b_i, 0.0, 100.0))`, `col0_mean_q = round(mean)`,
///     `col1_worst_q = min_i`.
#[must_use]
pub fn quantize_chain_quality(
    raw_b_factors: &[f32],
    global_plddt_override: Option<f32>,
    is_experimental: bool,
) -> QuantizedChainQuality {
    if is_experimental {
        let mut pos_sum = 0.0_f64;
        let mut pos_count = 0usize;
        for &b in raw_b_factors {
            if b.is_finite() && b > 0.0 {
                pos_sum += f64::from(b);
                pos_count += 1;
            }
        }
        if pos_count == 0 {
            return QuantizedChainQuality {
                quality_q: Vec::new(),
                col0_mean_q: 0,
                col1_worst_q: 0,
            };
        }
        let mut quality_q = Vec::with_capacity(raw_b_factors.len());
        let mut max_q = 0u8;
        for &b in raw_b_factors {
            let q = if b.is_finite() && b > 0.0 {
                quantize_experimental_bfactor_half(b)
            } else {
                0
            };
            max_q = max_q.max(q);
            quality_q.push(q);
        }
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "Positive residue count is bounded and positive mean B-factor is quantized into 1..=255"
        )]
        let mean_pos_b = (pos_sum / (pos_count as f64)) as f32;
        return QuantizedChainQuality {
            quality_q,
            col0_mean_q: quantize_experimental_bfactor_half(mean_pos_b),
            col1_worst_q: max_q,
        };
    }

    let any_pos = raw_b_factors.iter().any(|&b| b.is_finite() && b > 0.0);
    let valid_global = global_plddt_override.filter(|g| g.is_finite() && *g >= 0.0);
    if raw_b_factors.is_empty() || (!any_pos && valid_global.is_none()) {
        return QuantizedChainQuality {
            quality_q: Vec::new(),
            col0_mean_q: UNANNOTATED_PLDDT_SENTINEL,
            col1_worst_q: UNANNOTATED_PLDDT_SENTINEL,
        };
    }

    let mut quality_q = Vec::with_capacity(raw_b_factors.len());
    let mut sum_eff = 0.0_f64;
    let mut min_q = 100u8;
    for &b in raw_b_factors {
        let eff = if any_pos {
            if b.is_finite() {
                b.clamp(0.0, 100.0)
            } else {
                0.0
            }
        } else {
            valid_global.unwrap_or(0.0).clamp(0.0, 100.0)
        };
        sum_eff += f64::from(eff);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "eff is clamped to [0.0, 100.0] before u8 cast"
        )]
        let q = eff.round().clamp(0.0, 100.0) as u8;
        min_q = min_q.min(q);
        quality_q.push(q);
    }
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Mean predicted pLDDT is clamped to [0.0, 100.0] before u8 cast"
    )]
    let col0_mean_q = ((sum_eff / (raw_b_factors.len() as f64)) as f32)
        .round()
        .clamp(0.0, 100.0) as u8;
    QuantizedChainQuality {
        quality_q,
        col0_mean_q,
        col1_worst_q: min_q,
    }
}

/// Recomputes modality-pure `(mean_plddt, mean_b_factor)` summary scalars from a sliced `quality_q`
/// sub-range (used by domain slicing so cropped disordered tails never contaminate sub-domain scalars).
#[must_use]
pub fn recompute_quality_scalars_from_slice(
    quality_q: &[u8],
    is_experimental: bool,
) -> (Option<u8>, Option<f32>) {
    if quality_q.is_empty() {
        return (None, None);
    }
    if is_experimental {
        let mut pos_sum = 0.0_f64;
        let mut pos_count = 0usize;
        for &q in quality_q {
            if let Some(b_ang) = dequantize_experimental_bfactor_half(q) {
                pos_sum += f64::from(b_ang);
                pos_count += 1;
            }
        }
        if pos_count == 0 {
            (None, None)
        } else {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                reason = "Domain slice length fits in f64/f32 and positive B-factor mean is rounded to 0.01 A^2"
            )]
            let mean_b = (((pos_sum / (pos_count as f64)) * 100.0).round() / 100.0) as f32;
            (None, Some(mean_b))
        }
    } else {
        let mut sum_p = 0u64;
        let mut count_p = 0u64;
        for &q in quality_q {
            if q <= 100 {
                sum_p += u64::from(q);
                count_p += 1;
            }
        }
        if count_p == 0 {
            (None, None)
        } else {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Mean over 0..=100 pLDDT values is clamped to [0.0, 100.0]"
            )]
            let mean_p = ((sum_p as f64) / (count_p as f64))
                .round()
                .clamp(0.0, 100.0) as u8;
            (Some(mean_p), None)
        }
    }
}

/// Single conformational model (`MODEL 1..M`) extracted for a polypeptide chain.
#[derive(Clone, Debug)]
pub struct ParsedConformationModel {
    pub model_num: u16,
    pub residues: Vec<Residue>,
    pub atoms: Vec<BackboneResidueAtoms>,
    pub chi_radians_per_res: Vec<[f32; 4]>,
    pub raw_b_factors: Vec<f32>,
    pub global_plddt_override: Option<f32>,
    pub span_start_1based: u16,
    /// Sequence number of the first modeled residue in `seq_origin` coordinates.
    pub first_modeled_polymer_seq: Option<i32>,
    /// Coordinate origin (`LabelPolySeq` vs `AuthorResSeq`) of `first_modeled_polymer_seq`.
    pub seq_origin: SeqIdOrigin,
    /// `true` iff `span_start_1based` was resolved from an explicit in-file `DBREF` / `_struct_ref_seq`
    /// / `_ma_target_ref_db_details` alignment record rather than raw residue numbering.
    pub has_explicit_db_align: bool,
    /// Sparse polymer and physical chain-break table (`ModelAtomIdx0` jumps in `1..N`).
    pub gap_runs: Vec<PolymerGapRun>,
}

impl ParsedConformationModel {
    /// Quantizes per-residue and chain-scalar quality for the given `StructureSource`.
    #[must_use]
    pub fn quantize_quality(&self, source: StructureSource) -> QuantizedChainQuality {
        quantize_chain_quality(
            &self.raw_b_factors,
            self.global_plddt_override,
            source.is_experimental(),
        )
    }

    /// Extracts an [`AnchoredTorsionFrame`] from this conformational model's backbone atoms,
    /// parsed IUPAC sidechain `chi_1..chi_4` dihedral angles, and `gap_runs` (without source quality metadata).
    pub fn to_anchored_torsion_frame(&self) -> anyhow::Result<AnchoredTorsionFrame> {
        AnchoredTorsionFrame::from_cartesian_with_gaps(
            &self.residues,
            &self.atoms,
            Some(&self.chi_radians_per_res),
            &self.gap_runs,
        )
    }

    /// Extracts an [`AnchoredTorsionFrame`] whose anchor schedule unions `ref_anchor_residues`
    /// (`State 0`'s anchors) with this model's own chain breaks (`States 1..M`).
    pub fn to_anchored_torsion_frame_with_reference_anchors(
        &self,
        ref_anchor_residues: &[u16],
    ) -> anyhow::Result<AnchoredTorsionFrame> {
        AnchoredTorsionFrame::from_cartesian_with_gaps_and_anchors(
            &self.residues,
            &self.atoms,
            Some(&self.chi_radians_per_res),
            &self.gap_runs,
            ref_anchor_residues,
        )
    }

    /// Extracts an [`AnchoredTorsionFrame`] populated with modality-pure per-residue `quality_q`
    /// alongside its [`QuantizedChainQuality`] summary columns.
    pub fn to_anchored_torsion_frame_for_source(
        &self,
        source: StructureSource,
    ) -> anyhow::Result<(AnchoredTorsionFrame, QuantizedChainQuality)> {
        let q = self.quantize_quality(source);
        let frame = self
            .to_anchored_torsion_frame()?
            .with_quality_q(q.quality_q.clone())?;
        Ok((frame, q))
    }
}

/// Complete domain record for a polypeptide chain parsed from a `.cif` or `.pdb` structure.
#[derive(Clone, Debug)]
pub struct ParsedStructureChain {
    /// Primary lookup accession (e.g. `"P0A6F5"` for `AF-P0A6F5-F1`, `"P0A6F5-F2"` for `F2`, or `"1UBQ_A"`).
    pub primary_accession: String,
    /// Optional secondary `UniProt` accession or entry code (e.g. `"P00720"` for `2LZM_A` or `"CH60_ECOLI"` for `AF-P0A6F5-F1`).
    pub secondary_entry_code: Option<String>,
    /// Optional `AlphaFold` 1-based fragment number (`F1`, `F2`, ...).
    pub fragment_id: Option<AlphaFoldFragmentId>,
    /// Polymer chain identifier (`"A"`, `"B"`, ...).
    pub chain_label: String,
    /// Macromolecular title / description (`"Chaperonin GroEL [OS=Escherichia coli (strain K12)]"`).
    pub description: String,
    /// Optional NCBI Taxonomy ID (`83333` for *E. coli* K12, `9606` for *H. sapiens*).
    pub tax_id: Option<TaxId>,
    /// Structure determination/prediction source (`AlphaFoldOrBoltz`, `ExperimentalPdb`, `EsmFold`).
    pub source: StructureSource,
    /// Optional experimental resolution (hundredths of an Angstrom, `0.01..655.35 Å`).
    pub resolution: Option<ExperimentalResolution>,
    /// Conformational models (`models[0]` = `State 0` reference, `models[1..]` = `States 1..M` variants).
    pub models: Vec<ParsedConformationModel>,
    /// Sorted, deduplicated `CofactorCode`s with `>= 1` heavy atom within `<= 4.5 Å` of `MODEL 1`.
    pub bound_cofactors: Vec<CofactorCode>,
    /// Sorted, deduplicated 0-based `MODEL 1` residue indices within `<= 4.5 Å` of any bound cofactor.
    pub cofactor_contact_positions: Vec<u16>,
    /// Canonical full polymer residue count from `_entity_poly.pdbx_seq_one_letter_code_can` / `SEQRES` (`0` when absent).
    pub full_chain_len: u32,
}

/// Counts canonical polymer residues in an `mmCIF` `_entity_poly.pdbx_seq_one_letter_code[_can]` value,
/// ignoring whitespace and treating each parenthesized non-standard monomer `(MSE)` as 1 residue.
#[must_use]
pub(super) fn count_mmcif_entity_poly_residues(seq_str: &str) -> u32 {
    let trimmed = seq_str.trim();
    if trimmed.is_empty() || trimmed == "?" || trimmed == "." {
        return 0;
    }
    let mut count = 0u32;
    let mut in_paren = false;
    for b in trimmed.bytes() {
        if in_paren {
            if b == b')' {
                in_paren = false;
            }
        } else if b == b'(' {
            in_paren = true;
            count = count.saturating_add(1);
        } else if b.is_ascii_alphabetic() {
            count = count.saturating_add(1);
        }
    }
    count
}

/// Fast single-comparison (`b <= b' '`) ASCII leading/trailing whitespace trimmer (`INV-MMCIF-ASCII-WS-3`).
#[inline]
#[must_use]
pub(super) const fn trim_ascii_fast(mut bytes: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = bytes {
        if *first <= b' ' {
            bytes = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = bytes {
        if *last <= b' ' {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

/// Zero-allocation conversion of a 3-letter IUPAC amino acid byte slice (`b"ALA"`, `b"MSE"`, `b"SEC"`, ...)
/// to [`Residue`].
#[inline]
#[must_use]
pub const fn parse_three_letter_residue_bytes(comp_bytes: &[u8]) -> Option<Residue> {
    let [b0, b1, b2] = *trim_ascii_fast(comp_bytes) else {
        return None;
    };
    match &[
        b0.to_ascii_uppercase(),
        b1.to_ascii_uppercase(),
        b2.to_ascii_uppercase(),
    ] {
        b"ALA" => Some(Residue::A),
        b"CYS" | b"CSO" | b"CSD" | b"CME" | b"CSS" => Some(Residue::C),
        b"ASP" | b"IAS" => Some(Residue::D),
        b"GLU" | b"PCA" | b"CGU" => Some(Residue::E),
        b"PHE" => Some(Residue::F),
        b"GLY" => Some(Residue::G),
        b"HIS" | b"HID" | b"HIE" | b"HIP" | b"HSD" | b"HSE" | b"HSP" => Some(Residue::H),
        b"ILE" => Some(Residue::I),
        b"LYS" | b"MLY" | b"KCX" | b"LLP" => Some(Residue::K),
        b"LEU" => Some(Residue::L),
        b"MET" | b"MSE" | b"FME" => Some(Residue::M),
        b"ASN" => Some(Residue::N),
        b"PYL" => Some(Residue::O),
        b"PRO" | b"HYP" => Some(Residue::P),
        b"GLN" => Some(Residue::Q),
        b"ARG" => Some(Residue::R),
        b"SER" | b"SEP" => Some(Residue::S),
        b"THR" | b"TPO" => Some(Residue::T),
        b"SEC" => Some(Residue::U),
        b"VAL" => Some(Residue::V),
        b"TRP" => Some(Residue::W),
        b"TYR" | b"PTR" | b"TYS" => Some(Residue::Y),
        b"ASX" => Some(Residue::B),
        b"GLX" => Some(Residue::Z),
        b"XLE" => Some(Residue::J),
        b"UNK" | b"XAA" => Some(Residue::X),
        _ => None,
    }
}

/// Converts a 3-letter IUPAC amino acid code (`"ALA"`, `"MSE"`, `"SEC"`, ...) to [`Residue`].
#[inline]
#[must_use]
pub fn parse_three_letter_residue(comp_id: &str) -> Option<Residue> {
    parse_three_letter_residue_bytes(comp_id.as_bytes())
}

/// Parses an `AlphaFold` entry or filename stem (e.g. `"AF-P0A6F5-F1-model_v4.cif.gz"` or `"AF-P0A6F5-F2"`)
/// into `(uniprot_accession, Option<AlphaFoldFragmentId>)`.
#[must_use]
pub fn parse_alphafold_identifier(raw_stem_or_entry: &str) -> Option<(&str, AlphaFoldFragmentId)> {
    let base = raw_stem_or_entry
        .rsplit('/')
        .next()
        .unwrap_or(raw_stem_or_entry);
    let rest = base
        .strip_prefix("AF-")
        .or_else(|| base.strip_prefix("af-"))?;
    let mut parts = rest.split('-');
    let acc = parts.next()?.trim();
    if acc.is_empty() {
        return None;
    }
    let frag_part = parts.next()?;
    let frag_digits = frag_part
        .strip_prefix('F')
        .or_else(|| frag_part.strip_prefix('f'))?;
    let frag_num: u16 = frag_digits.parse().ok()?;
    let frag_id = AlphaFoldFragmentId::new(frag_num)?;
    Some((acc, frag_id))
}

const POW10_F32: [f32; 8] = [
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
];

/// Fast IEEE-754 bit-exact ASCII decimal float parser (`INV-FLOAT-EXACT-IEEE754-2`).
///
/// Includes branchless fixed-decimal fast paths for `.ddd` (`1..=2` integer digits + 3 fractional
/// digits, matching `> 99.8%` of PDB and `AlphaFold` mmCIF coordinates) and `.dd` (`1..=2` integer
/// digits + 2 fractional digits, matching `> 99.9%` of B-factors/pLDDT) without jump tables or loops.
/// For general decimals with `<= 7` significant digits and `<= 7` fractional digits, both
/// `mantissa <= 9_999_999 < 2^24` and `10^frac_digits <= 10^7 < 2^24` are exact in IEEE-754 `f32`,
/// so hardware `fdiv` (`(mantissa as f32) / POW10_F32[frac_digits]`) produces the exact
/// round-to-nearest-even `f32` bit pattern of `str::parse::<f32>()`.
/// Falls back to `str::parse::<f32>()` for `> 7` digits or scientific notation.
#[inline]
pub(super) fn parse_f32_fast_bytes(bytes: &[u8]) -> Option<f32> {
    let s = trim_ascii_fast(bytes);
    if s.is_empty() {
        return None;
    }
    let (neg, rem) = match s[0] {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let rlen = rem.len();

    // Branchless Fast Path 1: 1 or 2 integer digits + ".ddd" (length 5 or 6, e.g. "3.772", "22.686").
    // When rlen == 5, rem[0] and rem[rlen - 5] both alias the single integer digit and `(rlen == 6)` is 0.
    // When rlen == 6, rem[0] is tens and rem[rlen - 5] is ones, and `(rlen == 6)` is 1.
    if (rlen == 5 || rlen == 6) && rem[rlen - 4] == b'.' {
        let d_tens = rem[0].wrapping_sub(b'0');
        let d_ones = rem[rlen - 5].wrapping_sub(b'0');
        let f0 = rem[rlen - 3].wrapping_sub(b'0');
        let f1 = rem[rlen - 2].wrapping_sub(b'0');
        let f2 = rem[rlen - 1].wrapping_sub(b'0');
        if d_tens.max(d_ones).max(f0).max(f1).max(f2) <= 9 {
            let int_part = u32::from(d_tens) * (10 * u32::from(rlen == 6)) + u32::from(d_ones);
            let mantissa =
                int_part * 1_000 + u32::from(f0) * 100 + u32::from(f1) * 10 + u32::from(f2);
            #[expect(
                clippy::cast_precision_loss,
                reason = "int_part <= 99 guarantees mantissa <= 99_999 < 2^24, which is exact in IEEE-754 f32"
            )]
            let val = (mantissa as f32) / 1_000.0_f32;
            return Some(if neg { -val } else { val });
        }
    }

    // Branchless Fast Path 2: 1 or 2 integer digits + ".dd" (length 4 or 5, e.g. "9.12", "46.33").
    if (rlen == 4 || rlen == 5) && rem[rlen - 3] == b'.' {
        let d_tens = rem[0].wrapping_sub(b'0');
        let d_ones = rem[rlen - 4].wrapping_sub(b'0');
        let f0 = rem[rlen - 2].wrapping_sub(b'0');
        let f1 = rem[rlen - 1].wrapping_sub(b'0');
        if d_tens.max(d_ones).max(f0).max(f1) <= 9 {
            let int_part = u32::from(d_tens) * (10 * u32::from(rlen == 5)) + u32::from(d_ones);
            let mantissa = int_part * 100 + u32::from(f0) * 10 + u32::from(f1);
            #[expect(
                clippy::cast_precision_loss,
                reason = "int_part <= 99 guarantees mantissa <= 9_999 < 2^24, which is exact in IEEE-754 f32"
            )]
            let val = (mantissa as f32) / 100.0_f32;
            return Some(if neg { -val } else { val });
        }
    }

    let mut mantissa: u32 = 0;
    let mut total_digits: u32 = 0;
    let mut sig_digits: u32 = 0;
    let mut frac_digits: u32 = 0;
    let mut seen_dot = false;
    let mut fast_ok = true;

    for &b in rem {
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            total_digits += 1;
            if mantissa > 0 || d > 0 {
                sig_digits += 1;
                if sig_digits <= 7 {
                    mantissa = mantissa * 10 + u32::from(d);
                }
            }
            if seen_dot {
                frac_digits += 1;
            }
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            fast_ok = false;
            break;
        }
    }

    if fast_ok && total_digits > 0 && sig_digits <= 7 && frac_digits <= 7 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "sig_digits <= 7 guarantees mantissa <= 9_999_999 < 2^24, which is exact in IEEE-754 f32"
        )]
        let num = mantissa as f32;
        let val = num / POW10_F32[frac_digits as usize];
        return Some(if neg { -val } else { val });
    }

    std::str::from_utf8(s).ok()?.parse::<f32>().ok()
}

/// Fast ASCII signed 32-bit integer parser for PDB/mmCIF residue sequence numbers.
#[inline]
pub(super) fn parse_i32_fast_bytes(bytes: &[u8]) -> Option<i32> {
    let s = trim_ascii_fast(bytes);
    if s.is_empty() {
        return None;
    }
    let (neg, mut idx) = match s[0] {
        b'-' => (true, 1usize),
        b'+' => (false, 1usize),
        _ => (false, 0usize),
    };
    let rem = s.len() - idx;
    if rem == 0 || rem > 9 {
        return std::str::from_utf8(s).ok()?.parse::<i32>().ok();
    }
    let mut acc: i32 = 0;
    while idx < s.len() {
        let d = s[idx].wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc * 10 + i32::from(d);
        idx += 1;
    }
    Some(if neg { -acc } else { acc })
}

/// Fast ASCII unsigned 16-bit integer parser for PDB/mmCIF model numbers.
#[inline]
pub(super) fn parse_u16_fast_bytes(bytes: &[u8]) -> Option<u16> {
    let s = trim_ascii_fast(bytes);
    if let [b] = *s {
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            return Some(u16::from(d));
        }
        return None;
    }
    if s.is_empty() || s.len() > 5 {
        return std::str::from_utf8(s).ok()?.parse::<u16>().ok();
    }
    let mut acc: u32 = 0;
    for &b in s {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc * 10 + u32::from(d);
    }
    u16::try_from(acc).ok()
}

#[derive(Clone, Debug, Default)]
pub(super) struct PerEntityExtractedMeta {
    pub(super) entity_id: String,
    pub(super) description: String,
    pub(super) strand_ids: Vec<String>,
    pub(super) tax_id: Option<TaxId>,
    pub(super) organism_scientific: String,
    pub(super) gene_name: String,
    pub(super) full_chain_len: u32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct StructRefExtractedMeta {
    pub(super) ref_id: String,
    pub(super) entity_id: String,
    pub(super) is_uniprot: bool,
    pub(super) db_accession: String,
    pub(super) db_code: String,
}

/// Reference database sequence alignment anchor for a polymer chain (`INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ChainRefAlignment {
    /// 1-based `_struct_ref_seq.seq_align_beg` (`LabelPolySeq` origin).
    pub(super) label_poly_pos: Option<i32>,
    /// Author `DBREF` `seqBegin` / `_struct_ref_seq.pdbx_auth_seq_align_beg` (`AuthorResSeq` origin).
    pub(super) auth_res_seq: Option<i32>,
    /// 1-based target database alignment start (`dbseqBegin` / `seq_db_align_begin`).
    pub(super) uniprot_db_start: Option<u16>,
}

impl ChainRefAlignment {
    #[inline]
    pub(super) fn merge_earliest(&mut self, candidate: Self) {
        let Some(cand_db) = candidate.uniprot_db_start else {
            return;
        };
        if self.uniprot_db_start.is_none_or(|prev| cand_db < prev) {
            *self = candidate;
        } else if self.uniprot_db_start == Some(cand_db) {
            self.label_poly_pos = self.label_poly_pos.or(candidate.label_poly_pos);
            self.auth_res_seq = self.auth_res_seq.or(candidate.auth_res_seq);
        }
    }

    #[inline]
    #[must_use]
    pub(super) fn resolve_span_start_1based(
        self,
        first_modeled_seq: i32,
        seq_origin: SeqIdOrigin,
    ) -> (u16, bool) {
        let Some(db_beg) = self.uniprot_db_start else {
            let fallback = u16::try_from(first_modeled_seq.max(1)).unwrap_or(1);
            return (fallback, false);
        };
        let ref_seq_beg = match seq_origin {
            SeqIdOrigin::LabelPolySeq => self.label_poly_pos.unwrap_or(1),
            SeqIdOrigin::AuthorResSeq => self
                .auth_res_seq
                .or(self.label_poly_pos)
                .unwrap_or(first_modeled_seq),
        };
        let delta_lead = i64::from(first_modeled_seq) - i64::from(ref_seq_beg);
        let mapped = (i64::from(db_beg) + delta_lead).clamp(1, i64::from(u16::MAX));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "mapped is clamped to [1, u16::MAX] before u16 cast"
        )]
        (mapped as u16, true)
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct PerChainExtractedMeta {
    pub(super) chain_label: String,
    pub(super) entity_id: String,
    pub(super) ref_id: String,
    pub(super) db_accession: String,
    pub(super) db_code: String,
    pub(super) ref_align: ChainRefAlignment,
    pub(super) full_chain_len: u32,
}

#[derive(Default)]
pub(super) struct ExtractedStructureMeta {
    pub(super) entry_id: String,
    pub(super) db_name: String,
    pub(super) db_accession: String,
    pub(super) db_code: String,
    pub(super) gene_name: String,
    pub(super) organism_scientific: String,
    pub(super) title: String,
    pub(super) tax_id: Option<TaxId>,
    pub(super) source: Option<StructureSource>,
    pub(super) resolution: Option<ExperimentalResolution>,
    pub(super) global_plddt: Option<f32>,
    pub(super) ref_align: ChainRefAlignment,
    pub(super) full_chain_len: u32,
    pub(super) entities: Vec<PerEntityExtractedMeta>,
    pub(super) struct_refs: Vec<StructRefExtractedMeta>,
    pub(super) chains: Vec<PerChainExtractedMeta>,
}

#[inline]
#[must_use]
pub(super) fn is_uniprot_db_name(db_name: &str) -> bool {
    let trimmed = db_name.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("UNP")
        || trimmed.eq_ignore_ascii_case("UNIPROT")
        || trimmed.eq_ignore_ascii_case("SWS")
}

#[inline]
#[must_use]
fn is_canonical_pdb_4char_stem(s: &str) -> bool {
    let trimmed = s.trim();
    trimmed.len() == 4
        && trimmed.bytes().next().is_some_and(|b| b.is_ascii_digit())
        && trimmed.bytes().all(|b| b.is_ascii_alphanumeric())
}

#[inline]
#[must_use]
fn strip_structure_extensions(file_name: &str) -> &str {
    let file_base = file_name.rsplit('/').next().unwrap_or(file_name);
    let no_gz = file_base
        .strip_suffix(".gz")
        .or_else(|| file_base.strip_suffix(".zst"))
        .unwrap_or(file_base);
    no_gz
        .strip_suffix(".cif")
        .or_else(|| no_gz.strip_suffix(".mmcif"))
        .or_else(|| no_gz.strip_suffix(".pdb"))
        .or_else(|| no_gz.strip_suffix(".ent"))
        .unwrap_or(no_gz)
}

impl ExtractedStructureMeta {
    pub(super) fn upsert_entity_mut(&mut self, entity_id: &str) -> &mut PerEntityExtractedMeta {
        if let Some(pos) = self.entities.iter().position(|e| e.entity_id == entity_id) {
            return &mut self.entities[pos];
        }
        self.entities.push(PerEntityExtractedMeta {
            entity_id: entity_id.to_owned(),
            ..PerEntityExtractedMeta::default()
        });
        let last = self.entities.len() - 1;
        &mut self.entities[last]
    }

    pub(super) fn upsert_struct_ref_mut(&mut self, ref_id: &str) -> &mut StructRefExtractedMeta {
        if let Some(pos) = self.struct_refs.iter().position(|r| r.ref_id == ref_id) {
            return &mut self.struct_refs[pos];
        }
        self.struct_refs.push(StructRefExtractedMeta {
            ref_id: ref_id.to_owned(),
            is_uniprot: true,
            ..StructRefExtractedMeta::default()
        });
        let last = self.struct_refs.len() - 1;
        &mut self.struct_refs[last]
    }

    pub(super) fn upsert_chain_mut(&mut self, chain_label: &str) -> &mut PerChainExtractedMeta {
        if let Some(pos) = self
            .chains
            .iter()
            .position(|c| c.chain_label.eq_ignore_ascii_case(chain_label))
        {
            return &mut self.chains[pos];
        }
        self.chains.push(PerChainExtractedMeta {
            chain_label: chain_label.to_owned(),
            ..PerChainExtractedMeta::default()
        });
        let last = self.chains.len() - 1;
        &mut self.chains[last]
    }

    #[must_use]
    pub(super) fn resolve_chain_ref_align(&self, chain_label: &str) -> ChainRefAlignment {
        if self.chains.is_empty() {
            return self.ref_align;
        }
        let chain_entry = self
            .chains
            .iter()
            .find(|c| c.chain_label.eq_ignore_ascii_case(chain_label));
        if let Some(ce) = chain_entry {
            let ref_valid = ce.ref_id.is_empty()
                || self
                    .struct_refs
                    .iter()
                    .find(|r| r.ref_id == ce.ref_id)
                    .is_none_or(|r| r.is_uniprot);
            if ref_valid && ce.ref_align.uniprot_db_start.is_some() {
                return ce.ref_align;
            }
        }
        self.ref_align
    }

    fn resolve_entity_and_struct_ref<'a>(
        &'a self,
        chain_label: &str,
        chain_entry: Option<&'a PerChainExtractedMeta>,
    ) -> (
        bool,
        Option<&'a PerEntityExtractedMeta>,
        Option<&'a StructRefExtractedMeta>,
    ) {
        let struct_ref_by_ref_id = chain_entry.and_then(|ce| {
            (!ce.ref_id.is_empty())
                .then(|| self.struct_refs.iter().find(|r| r.ref_id == ce.ref_id))
                .flatten()
        });
        let chain_ref_is_unp = struct_ref_by_ref_id.is_none_or(|r| r.is_uniprot);

        let entity_id = chain_entry
            .map(|c| c.entity_id.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                struct_ref_by_ref_id
                    .map(|r| r.entity_id.as_str())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                self.entities
                    .iter()
                    .find(|e| {
                        e.strand_ids
                            .iter()
                            .any(|s| s.eq_ignore_ascii_case(chain_label))
                    })
                    .map(|e| e.entity_id.as_str())
            })
            .unwrap_or("");

        let entity_entry = if !entity_id.is_empty() {
            self.entities.iter().find(|e| e.entity_id == entity_id)
        } else if self.entities.len() == 1 {
            self.entities.first()
        } else {
            None
        };

        let struct_ref_by_entity = (!entity_id.is_empty())
            .then(|| {
                self.struct_refs
                    .iter()
                    .find(|r| r.is_uniprot && r.entity_id == entity_id)
            })
            .flatten()
            .or_else(|| {
                (self.struct_refs.len() == 1)
                    .then(|| self.struct_refs.first().filter(|r| r.is_uniprot))
                    .flatten()
            });

        let valid_unp_struct_ref = struct_ref_by_ref_id
            .filter(|r| r.is_uniprot)
            .or(struct_ref_by_entity);
        (chain_ref_is_unp, entity_entry, valid_unp_struct_ref)
    }

    #[must_use]
    pub(super) fn resolve_for_chain(
        &self,
        chain_label: &str,
        builder_sifts_acc: &str,
    ) -> Option<Self> {
        let scalar_is_unp = is_uniprot_db_name(&self.db_name);
        if self.entities.is_empty()
            && self.struct_refs.is_empty()
            && self.chains.is_empty()
            && builder_sifts_acc.is_empty()
            && scalar_is_unp
        {
            return None;
        }
        let chain_entry = self
            .chains
            .iter()
            .find(|c| c.chain_label.eq_ignore_ascii_case(chain_label));
        let (chain_ref_is_unp, entity_entry, valid_unp_struct_ref) =
            self.resolve_entity_and_struct_ref(chain_label, chain_entry);

        let db_accession = if !builder_sifts_acc.is_empty() {
            builder_sifts_acc.to_owned()
        } else if let Some(ce) = chain_entry
            && chain_ref_is_unp
            && !ce.db_accession.is_empty()
        {
            ce.db_accession.clone()
        } else if let Some(sr) = valid_unp_struct_ref
            && !sr.db_accession.is_empty()
        {
            sr.db_accession.clone()
        } else if scalar_is_unp {
            self.db_accession.clone()
        } else {
            String::new()
        };

        let db_code = if let Some(ce) = chain_entry
            && chain_ref_is_unp
            && !ce.db_code.is_empty()
        {
            ce.db_code.clone()
        } else if let Some(sr) = valid_unp_struct_ref
            && !sr.db_code.is_empty()
        {
            sr.db_code.clone()
        } else if scalar_is_unp {
            self.db_code.clone()
        } else {
            String::new()
        };

        let gene_name = entity_entry
            .map(|e| e.gene_name.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.gene_name)
            .to_owned();
        let organism_scientific = entity_entry
            .map(|e| e.organism_scientific.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.organism_scientific)
            .to_owned();
        let title = entity_entry
            .map(|e| e.description.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.title)
            .to_owned();
        let tax_id = entity_entry.and_then(|e| e.tax_id).or(self.tax_id);
        let ref_align = self.resolve_chain_ref_align(chain_label);
        let full_chain_len = chain_entry
            .map(|c| c.full_chain_len)
            .filter(|&n| n > 0)
            .or_else(|| entity_entry.map(|e| e.full_chain_len).filter(|&n| n > 0))
            .unwrap_or(self.full_chain_len);

        Some(Self {
            entry_id: self.entry_id.clone(),
            db_name: self.db_name.clone(),
            db_accession,
            db_code,
            gene_name,
            organism_scientific,
            title,
            tax_id,
            source: self.source,
            resolution: self.resolution,
            global_plddt: self.global_plddt,
            ref_align,
            full_chain_len,
            entities: Vec::new(),
            struct_refs: Vec::new(),
            chains: Vec::new(),
        })
    }

    pub(super) fn resolve_identifiers(
        &self,
        file_name_hint: Option<&str>,
        chain_label: &str,
        num_chains: usize,
        chain_db_accession: Option<&str>,
    ) -> (
        String,
        Option<String>,
        Option<AlphaFoldFragmentId>,
        StructureSource,
    ) {
        let af_from_entry = (!self.entry_id.is_empty())
            .then(|| parse_alphafold_identifier(&self.entry_id))
            .flatten()
            .or_else(|| file_name_hint.and_then(parse_alphafold_identifier));

        let source = self.source.unwrap_or(if af_from_entry.is_some() {
            StructureSource::AfdbSwissProt
        } else {
            StructureSource::WwPdb
        });

        let effective_db_acc = chain_db_accession
            .filter(|s| !s.is_empty())
            .unwrap_or(self.db_accession.as_str());

        if let Some((af_acc, frag_id)) = af_from_entry {
            let base_acc = if effective_db_acc.is_empty() {
                af_acc
            } else {
                effective_db_acc
            };
            let primary_accession = if frag_id.is_canonical_f1() {
                base_acc.to_owned()
            } else {
                format!("{base_acc}-F{}", frag_id.get())
            };
            let secondary = if frag_id.is_canonical_f1()
                && !self.db_code.is_empty()
                && !self.db_code.eq_ignore_ascii_case(&primary_accession)
            {
                Some(self.db_code.clone())
            } else {
                None
            };
            return (primary_accession, secondary, Some(frag_id), source);
        }

        let hint_stem = file_name_hint.map(strip_structure_extensions);
        let canonical_pdb_id = if is_canonical_pdb_4char_stem(&self.entry_id) {
            Some(self.entry_id.as_str())
        } else {
            hint_stem.filter(|s| is_canonical_pdb_4char_stem(s))
        };

        // Option 2C (`INV-P3D-WWPDB-CANONICAL-ID-2`): Any canonical 4-character wwPDB entry
        // always uses `<ENTRY_ID>_<CHAIN>` as `primary_accession` (regardless of `num_chains`),
        // and stores the bare SIFTS/DBREF UniProt accession in `secondary_accession`.
        if let Some(pdb_id) = canonical_pdb_id {
            let chain_suffix = if chain_label.is_empty() {
                "A"
            } else {
                chain_label
            };
            let primary = format!("{}_{chain_suffix}", pdb_id.to_ascii_uppercase());
            let secondary = if !effective_db_acc.is_empty()
                && !effective_db_acc.eq_ignore_ascii_case(&primary)
            {
                Some(effective_db_acc.to_owned())
            } else if !self.db_code.is_empty() && !self.db_code.eq_ignore_ascii_case(&primary) {
                Some(self.db_code.clone())
            } else {
                None
            };
            return (primary, secondary, None, source);
        }

        let base_stem = if !effective_db_acc.is_empty() && num_chains == 1 {
            effective_db_acc.to_owned()
        } else if !self.entry_id.is_empty() {
            if num_chains > 1 && !chain_label.is_empty() {
                format!("{}_{chain_label}", self.entry_id)
            } else {
                self.entry_id.clone()
            }
        } else if let Some(stem) = hint_stem {
            if num_chains > 1 && !chain_label.is_empty() {
                format!("{stem}_{chain_label}")
            } else {
                stem.to_owned()
            }
        } else if !chain_label.is_empty() {
            format!("CHAIN_{chain_label}")
        } else {
            "STRUCTURE_1".to_owned()
        };

        let secondary =
            if !effective_db_acc.is_empty() && !effective_db_acc.eq_ignore_ascii_case(&base_stem) {
                Some(effective_db_acc.to_owned())
            } else if !self.db_code.is_empty() && !self.db_code.eq_ignore_ascii_case(&base_stem) {
                Some(
                    if num_chains > 1 && !chain_label.is_empty() && !self.db_code.contains('.') {
                        format!("{}_{chain_label}", self.db_code)
                    } else {
                        self.db_code.clone()
                    },
                )
            } else {
                None
            };

        (base_stem, secondary, None, source)
    }

    pub(super) fn format_description(&self) -> String {
        let mut desc = if !self.title.is_empty() {
            self.title.clone()
        } else if !self.db_code.is_empty() {
            self.db_code.clone()
        } else {
            "3D Structure".to_owned()
        };
        if !self.gene_name.is_empty() && !desc.contains("GN=") {
            let _ = write!(desc, " GN={}", self.gene_name);
        }
        if !self.organism_scientific.is_empty() && !desc.contains("OS=") {
            let _ = write!(desc, " [OS={}]", self.organism_scientific);
        }
        desc
    }
}

#[derive(Default)]
pub(super) struct ChainModelBuilder {
    pub(super) chain_label: String,
    pub(super) model_num: u16,
    pub(super) sifts_accession: String,
    pub(super) accumulators: Vec<ResidueAtomAccumulator>,
    pub(super) index_by_key: HashMap<ResidueAccumulatorKey, usize>,
}

pub(super) struct FinalizedChainModel {
    pub(super) chain_label: String,
    pub(super) sifts_accession: String,
    pub(super) model: ParsedConformationModel,
    pub(super) bound_cofactors: Vec<CofactorCode>,
    pub(super) cofactor_contact_positions: Vec<u16>,
}

#[inline]
fn dist_sq_xyz(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn compute_chain_cofactor_contacts(
    accumulators: &[ResidueAtomAccumulator],
    valid_indices: &[usize],
    atoms: &[BackboneResidueAtoms],
    hetatm_atoms: &[HetatmHeavyAtom],
) -> (Vec<CofactorCode>, Vec<u16>) {
    if hetatm_atoms.is_empty() || valid_indices.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Compute chain 3D bounding box expanded by 4.5 Å + 3.0 Å sidechain reach (= 7.5 Å around CA).
    let mut min_xyz = [f32::INFINITY; 3];
    let mut max_xyz = [f32::NEG_INFINITY; 3];
    for bb in atoms {
        for k in 0..3 {
            if bb.ca[k] < min_xyz[k] {
                min_xyz[k] = bb.ca[k];
            }
            if bb.ca[k] > max_xyz[k] {
                max_xyz[k] = bb.ca[k];
            }
        }
    }
    let margin = 8.5_f32;
    let nearby_het: Vec<HetatmHeavyAtom> = hetatm_atoms
        .iter()
        .copied()
        .filter(|h| {
            h.xyz[0] >= min_xyz[0] - margin
                && h.xyz[0] <= max_xyz[0] + margin
                && h.xyz[1] >= min_xyz[1] - margin
                && h.xyz[1] <= max_xyz[1] + margin
                && h.xyz[2] >= min_xyz[2] - margin
                && h.xyz[2] <= max_xyz[2] + margin
        })
        .collect();
    if nearby_het.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut bound_cofactors: Vec<CofactorCode> = Vec::new();
    let mut contact_positions: Vec<u16> = Vec::new();

    for (pos, (&acc_idx, bb)) in valid_indices.iter().zip(atoms.iter()).enumerate() {
        let Ok(pos_u16) = u16::try_from(pos) else {
            break;
        };
        let acc = &accumulators[acc_idx];
        let sc_slice = &acc.sidechain_coords[..usize::from(acc.sidechain_count)];
        let bb_coords = [bb.n, bb.ca, bb.c, bb.o, bb.cb];

        let mut res_in_contact = false;
        for het in &nearby_het {
            // Fast 9.5 Å CA coarse rejection before testing up to 9 residue heavy atoms
            if dist_sq_xyz(bb.ca, het.xyz) > 90.25_f32 {
                continue;
            }
            let hit = bb_coords
                .iter()
                .chain(sc_slice.iter())
                .any(|&pt| dist_sq_xyz(pt, het.xyz) <= COFACTOR_CONTACT_DIST_SQ_ANGSTROM);
            if hit {
                res_in_contact = true;
                if !bound_cofactors.contains(&het.code)
                    && bound_cofactors.len() < MAX_COFACTORS_PER_CHAIN
                {
                    bound_cofactors.push(het.code);
                }
            }
        }
        if res_in_contact {
            contact_positions.push(pos_u16);
        }
    }

    bound_cofactors.sort_unstable();
    bound_cofactors.dedup();
    (bound_cofactors, contact_positions)
}

#[derive(Copy, Clone, Debug)]
pub(super) struct ResidueAtomHeader {
    pub(super) key: ResidueAccumulatorKey,
    pub(super) alt_loc: u8,
    pub(super) residue: Residue,
}

fn extract_polymer_gap_runs(
    accumulators: &[ResidueAtomAccumulator],
    valid_indices: &[usize],
    atoms: &[BackboneResidueAtoms],
) -> Vec<PolymerGapRun> {
    let mut gap_runs = Vec::new();
    for pos in 1..valid_indices.len() {
        let Ok(pos_u16) = u16::try_from(pos) else {
            break;
        };
        let prev = &accumulators[valid_indices[pos - 1]];
        let curr = &accumulators[valid_indices[pos]];
        let physical_break =
            dist_sq_xyz(atoms[pos - 1].c, atoms[pos].n) > PEPTIDE_BREAK_C_N_DIST_SQ_MAX;
        let missing_polymer: u16 = if prev.seq_origin == curr.seq_origin {
            let raw_delta = i64::from(curr.res_seq) - i64::from(prev.res_seq);
            let zero_skipping_author_tag = curr.seq_origin == SeqIdOrigin::AuthorResSeq
                && prev.res_seq == -1
                && curr.res_seq == 1
                && !physical_break;
            if raw_delta > 1 && !zero_skipping_author_tag {
                let missing = (raw_delta - 1).min(i64::from(u16::MAX));
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "missing is in 1..=u16::MAX"
                )]
                {
                    missing as u16
                }
            } else {
                0
            }
        } else {
            0
        };
        if missing_polymer > 0 {
            gap_runs.push(PolymerGapRun {
                atom_idx: pos_u16,
                missing_residues: missing_polymer,
            });
        } else if physical_break {
            gap_runs.push(PolymerGapRun {
                atom_idx: pos_u16,
                missing_residues: 0,
            });
        }
    }
    gap_runs
}

impl ChainModelBuilder {
    #[inline]
    fn resolve_or_insert_accumulator_mut(
        &mut self,
        key: ResidueAccumulatorKey,
        residue: Residue,
    ) -> &mut ResidueAtomAccumulator {
        if self
            .accumulators
            .last()
            .is_some_and(|last| last.key() == key)
        {
            let last_idx = self.accumulators.len() - 1;
            return &mut self.accumulators[last_idx];
        }
        if let Some(&existing_idx) = self.index_by_key.get(&key) {
            return &mut self.accumulators[existing_idx];
        }
        let new_idx = self.accumulators.len();
        self.accumulators
            .push(ResidueAtomAccumulator::new_with_origin(
                key.seq_origin,
                key.res_seq,
                key.ins_code,
                residue,
            ));
        self.index_by_key.insert(key, new_idx);
        &mut self.accumulators[new_idx]
    }

    /// Returns `true` iff `record_atom_with_alt` will actually consume `b_factor` for `(hdr, slot)`.
    #[inline]
    pub(super) fn needs_b_factor(&self, hdr: ResidueAtomHeader, slot: BackboneAtomSlot) -> bool {
        if slot != BackboneAtomSlot::Ca {
            return false;
        }
        if let Some(last) = self.accumulators.last()
            && last.key() == hdr.key
        {
            return last.will_accept_backbone_slot(hdr.alt_loc, slot);
        }
        if let Some(&idx) = self.index_by_key.get(&hdr.key) {
            return self.accumulators[idx].will_accept_backbone_slot(hdr.alt_loc, slot);
        }
        true
    }

    #[inline]
    pub(super) fn push_atom(
        &mut self,
        hdr: ResidueAtomHeader,
        slot: BackboneAtomSlot,
        xyz: [f32; 3],
        b_factor: f32,
    ) {
        self.resolve_or_insert_accumulator_mut(hdr.key, hdr.residue)
            .record_atom_with_alt(hdr.alt_loc, slot, xyz, b_factor);
    }

    #[inline]
    pub(super) fn push_chi_atom(
        &mut self,
        hdr: ResidueAtomHeader,
        slot: ChiAtomSlot,
        xyz: [f32; 3],
    ) {
        self.resolve_or_insert_accumulator_mut(hdr.key, hdr.residue)
            .record_chi_atom_with_alt(hdr.alt_loc, slot, xyz);
    }

    #[inline]
    pub(super) fn push_sidechain_atom(&mut self, hdr: ResidueAtomHeader, xyz: [f32; 3]) {
        self.resolve_or_insert_accumulator_mut(hdr.key, hdr.residue)
            .record_sidechain_atom_with_alt(hdr.alt_loc, xyz);
    }

    pub(super) fn finalize_model(
        self,
        global_plddt_override: Option<f32>,
        ref_align: ChainRefAlignment,
        hetatm_atoms: &[HetatmHeavyAtom],
    ) -> Option<FinalizedChainModel> {
        let valid_indices: Vec<usize> = self
            .accumulators
            .iter()
            .enumerate()
            .filter_map(|(idx, acc)| acc.has_mandatory_triad().then_some(idx))
            .collect();
        if valid_indices.len() < 2 {
            return None;
        }

        let mut residues = Vec::with_capacity(valid_indices.len());
        let mut atoms = Vec::with_capacity(valid_indices.len());
        let mut chi_radians_per_res = Vec::with_capacity(valid_indices.len());
        let mut raw_b_factors = Vec::with_capacity(valid_indices.len());

        for (pos, &idx) in valid_indices.iter().enumerate() {
            let acc = &self.accumulators[idx];
            let next_n = valid_indices.get(pos + 1).and_then(|&next_idx| {
                let cand_n = self.accumulators[next_idx].coords[BackboneAtomSlot::N as usize];
                let curr_c = acc.coords[BackboneAtomSlot::C as usize];
                (dist_sq_xyz(curr_c, cand_n) <= PEPTIDE_BREAK_C_N_DIST_SQ_MAX).then_some(cand_n)
            });
            let (bb_atoms, ca_b) = acc.finalize(next_n)?;
            let chi_rads = acc.finalize_chi_radians(&bb_atoms);
            residues.push(acc.residue);
            atoms.push(bb_atoms);
            chi_radians_per_res.push(chi_rads);
            raw_b_factors.push(ca_b);
        }

        let gap_runs = extract_polymer_gap_runs(&self.accumulators, &valid_indices, &atoms);

        let (bound_cofactors, cofactor_contact_positions) = if self.model_num == 1 {
            compute_chain_cofactor_contacts(
                &self.accumulators,
                &valid_indices,
                &atoms,
                hetatm_atoms,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let first_acc = &self.accumulators[valid_indices[0]];
        let first_res_seq = first_acc.res_seq;
        let seq_origin = first_acc.seq_origin;
        let (span_start_1based, has_explicit_db_align) =
            ref_align.resolve_span_start_1based(first_res_seq, seq_origin);

        Some(FinalizedChainModel {
            chain_label: self.chain_label,
            sifts_accession: self.sifts_accession,
            model: ParsedConformationModel {
                model_num: self.model_num,
                residues,
                atoms,
                chi_radians_per_res,
                raw_b_factors,
                global_plddt_override,
                span_start_1based,
                first_modeled_polymer_seq: Some(first_res_seq),
                seq_origin,
                has_explicit_db_align,
                gap_runs,
            },
            bound_cofactors,
            cofactor_contact_positions,
        })
    }
}

#[inline]
pub(super) fn resolve_or_create_builder_idx(
    builders: &mut Vec<ChainModelBuilder>,
    chain_bytes: &[u8],
    model_num: u16,
) -> usize {
    let len = builders.len();
    if len > 0 {
        let last_b = &builders[len - 1];
        if last_b.chain_label.as_bytes() == chain_bytes && last_b.model_num == model_num {
            return len - 1;
        }
        if let Some(pos) = builders
            .iter()
            .position(|b| b.chain_label.as_bytes() == chain_bytes && b.model_num == model_num)
        {
            return pos;
        }
    }
    let chain_label = std::str::from_utf8(chain_bytes).unwrap_or("A").to_owned();
    builders.push(ChainModelBuilder {
        chain_label,
        model_num,
        sifts_accession: String::new(),
        accumulators: Vec::with_capacity(256),
        index_by_key: HashMap::with_capacity(256),
    });
    builders.len() - 1
}

pub(super) fn group_builders_into_chains(
    builders: Vec<ChainModelBuilder>,
    meta: &ExtractedStructureMeta,
    file_name_hint: Option<&str>,
    hetatm_atoms: &[HetatmHeavyAtom],
) -> Vec<ParsedStructureChain> {
    struct ChainModelsAccum {
        chain_label: String,
        sifts_accession: String,
        models: Vec<ParsedConformationModel>,
        bound_cofactors: Vec<CofactorCode>,
        cofactor_contact_positions: Vec<u16>,
    }

    let mut models_by_chain: Vec<ChainModelsAccum> = Vec::new();
    for builder in builders {
        let chain_ref_align = meta.resolve_chain_ref_align(&builder.chain_label);
        let Some(fin) = builder.finalize_model(meta.global_plddt, chain_ref_align, hetatm_atoms)
        else {
            continue;
        };
        if let Some(entry) = models_by_chain
            .iter_mut()
            .find(|e| e.chain_label == fin.chain_label)
        {
            if entry.sifts_accession.is_empty() && !fin.sifts_accession.is_empty() {
                entry.sifts_accession = fin.sifts_accession;
            }
            // Only attach MODEL 2..M if residue count and sequence match MODEL 1
            if entry.models[0].residues == fin.model.residues {
                entry.models.push(fin.model);
            }
        } else {
            models_by_chain.push(ChainModelsAccum {
                chain_label: fin.chain_label,
                sifts_accession: fin.sifts_accession,
                models: vec![fin.model],
                bound_cofactors: fin.bound_cofactors,
                cofactor_contact_positions: fin.cofactor_contact_positions,
            });
        }
    }

    let num_chains = models_by_chain.len();
    let mut out = Vec::with_capacity(num_chains);
    for entry in models_by_chain {
        let chain_meta_owned = meta.resolve_for_chain(&entry.chain_label, &entry.sifts_accession);
        let chain_meta = chain_meta_owned.as_ref().unwrap_or(meta);
        let description = chain_meta.format_description();
        let (primary_accession, secondary_entry_code, fragment_id, source) = chain_meta
            .resolve_identifiers(
                file_name_hint,
                &entry.chain_label,
                num_chains,
                Some(&chain_meta.db_accession),
            );
        out.push(ParsedStructureChain {
            primary_accession,
            secondary_entry_code,
            fragment_id,
            chain_label: entry.chain_label,
            description,
            tax_id: chain_meta.tax_id,
            source,
            resolution: chain_meta.resolution,
            models: entry.models,
            bound_cofactors: entry.bound_cofactors,
            cofactor_contact_positions: entry.cofactor_contact_positions,
            full_chain_len: chain_meta.full_chain_len,
        });
    }
    out
}

/// Auto-detects [`StructureInputFormat`] (`mmCIF` vs `LegacyPdb`) and parses all polypeptide chains
/// and conformational models from raw uncompressed structure bytes.
pub fn parse_structure_bytes(
    raw_bytes: &[u8],
    file_name_hint: Option<&str>,
) -> anyhow::Result<Vec<ParsedStructureChain>> {
    match StructureInputFormat::detect(file_name_hint, raw_bytes) {
        StructureInputFormat::Mmcif => parse_mmcif_bytes(raw_bytes, file_name_hint),
        StructureInputFormat::LegacyPdb => parse_pdb_bytes(raw_bytes, file_name_hint),
    }
}

/// Returns `true` if `raw_query` appears to be an inline `.pdb` or `.cif`/`mmCIF` coordinate payload
/// rather than a `.p3d` chain selector, `.pvault` accession, or 1D/3Di sequence (`RM-45`).
#[must_use]
pub fn looks_like_inline_structure_text(raw_query: &str) -> bool {
    let trimmed = raw_query.trim_start();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with("ATOM  ")
        || trimmed.starts_with("HETATM")
        || trimmed.starts_with("_atom_site.")
        || trimmed.starts_with("_entry.")
    {
        return true;
    }
    if let Some(after_data) = trimmed.strip_prefix("data_")
        && (after_data.contains('\n') || after_data.contains('\r'))
    {
        return true;
    }
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        return false;
    }
    let prefix_len = trimmed.len().min(8192);
    let mut prefix_end = prefix_len;
    while prefix_end > 0 && !trimmed.is_char_boundary(prefix_end) {
        prefix_end -= 1;
    }
    for line in trimmed[..prefix_end].lines() {
        let l = line.trim_start();
        if l.starts_with("ATOM  ")
            || l.starts_with("ATOM\t")
            || l.starts_with("ATOM ")
            || l.starts_with("HETATM ")
            || l.starts_with("HEADER ")
            || l.starts_with("TITLE ")
            || l.starts_with("REMARK ")
            || l.starts_with("MODEL ")
            || l.starts_with("data_")
            || l.starts_with("loop_")
            || l.starts_with("_entry.")
            || l.starts_with("_atom_site.")
        {
            return true;
        }
    }
    false
}

/// In-memory encoded `State3Di-v2` + `AnchoredTorsionFrame` query produced from an inline `.pdb` or `.cif`
/// structure payload (`RM-45`, `INV-INLINE-3DI-QUERY-ENCODE`, `INV-P3D-PER-RESIDUE-CONFIDENCE`).
#[derive(Clone, Debug)]
pub struct InlineStructureQuery {
    pub accession: String,
    pub chain_label: String,
    pub source: StructureSource,
    pub residues: Vec<Residue>,
    pub atoms: Vec<BackboneResidueAtoms>,
    pub states_3di: Vec<State3Di>,
    pub frame: AnchoredTorsionFrame,
    pub mean_plddt: Option<u8>,
    pub mean_b_factor: Option<f32>,
}

/// Parses an in-memory `.pdb` or `.cif` coordinate string, enforces `MAX_INLINE_STRUCTURE_BYTES` (`4 MiB`)
/// and `MAX_3DI_QUERY_RESIDUES` (`4,096`), and encodes its Model 1 backbone into a 20-state
/// `State3Di-v2` structural sequence and `AnchoredTorsionFrame` (`~150 µs` for 300 aa, `INV-INLINE-3DI-QUERY-ENCODE`).
pub fn encode_inline_structure_query(raw_text: &str) -> anyhow::Result<InlineStructureQuery> {
    if raw_text.len() > MAX_INLINE_STRUCTURE_BYTES {
        anyhow::bail!(
            "Inline 3D structure query ({} bytes) exceeds MAX_INLINE_STRUCTURE_BYTES ({} bytes / 4 MiB)",
            raw_text.len(),
            MAX_INLINE_STRUCTURE_BYTES
        );
    }
    let chains = parse_structure_bytes(raw_text.as_bytes(), None)?;
    let Some(mut chain) = chains.into_iter().find(|c| !c.models.is_empty()) else {
        anyhow::bail!(
            "Inline 3D structure query contains no valid polypeptide chains with >= 2 complete (N, CA, C) backbone residues"
        );
    };
    let model = chain.models.swap_remove(0);
    if model.residues.len() > MAX_3DI_QUERY_RESIDUES {
        anyhow::bail!(
            "Inline 3D structure chain '{}' has {} residues, exceeding MAX_3DI_QUERY_RESIDUES ({})",
            chain.primary_accession,
            model.residues.len(),
            MAX_3DI_QUERY_RESIDUES
        );
    }
    let states_3di = extract_3di_sequence_with_gaps(&model.atoms, &model.gap_runs);
    let (frame, q) = model.to_anchored_torsion_frame_for_source(chain.source)?;
    let (mean_plddt, mean_b_factor) = decode_modality_scalar_quality(chain.source, q.col0_mean_q);
    Ok(InlineStructureQuery {
        accession: chain.primary_accession,
        chain_label: chain.chain_label,
        source: chain.source,
        residues: model.residues,
        atoms: model.atoms,
        states_3di,
        frame,
        mean_plddt,
        mean_b_factor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::{
        AnchoredTorsionFrame, BOND_ANGLE_C_N_CA, BOND_ANGLE_CA_C_N, BOND_ANGLE_N_CA_C,
        BOND_LEN_C_N, BOND_LEN_CA_C, BOND_LEN_N_CA, compute_backbone_rmsd, nerf_place_atom,
    };
    use std::f32::consts::PI;

    #[test]
    fn test_real_bond_angle_flexing_achieves_sub_0_10_angstrom_rmsd() {
        // Synthesize a realistic 90-residue chain where interior covalent bond angles
        // flex by ±3.5 degrees around Engh & Huber ideals (simulating real PDB/AlphaFold geometry)
        let seq: Vec<Residue> = (0..90)
            .map(|i| match i % 5 {
                0 => Residue::M,
                1 => Residue::A,
                2 => Residue::K,
                3 => Residue::G,
                _ => Residue::V,
            })
            .collect();

        let geom_c_o = NerfBondGeometry::from_bond(BOND_LEN_C_O, BOND_ANGLE_CA_C_O);
        let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
        let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();

        let mut orig_atoms = Vec::with_capacity(seq.len());
        let mut curr_n = [12.4f32, -5.2, 8.1];
        let mut curr_ca = [12.4 + BOND_LEN_N_CA, -5.2, 8.1];
        let angle0 = BOND_ANGLE_N_CA_C + (2.8 * PI / 180.0);
        let geom0 = NerfBondGeometry::from_bond(BOND_LEN_CA_C, angle0);
        let mut curr_c = [
            curr_ca[0] + geom0.d_x,
            curr_ca[1] + geom0.r_perp,
            curr_ca[2],
        ];

        for r in 0..seq.len() {
            let psi = -45.0 * PI / 180.0 + ((r as f32) * 0.17).sin() * 0.4;
            let omega = PI - ((r as f32) * 0.31).cos() * (2.0 * PI / 180.0);
            let next_phi = -62.0 * PI / 180.0 + ((r as f32) * 0.23).cos() * 0.35;

            let (sin_psi, cos_psi) = psi.sin_cos();
            let o_pos =
                nerf_place_atom_with_sincos(curr_n, curr_ca, curr_c, geom_c_o, -sin_psi, -cos_psi);
            let cb_pos = if seq[r] == Residue::G {
                curr_ca
            } else {
                nerf_place_atom_with_sincos(curr_n, curr_c, curr_ca, geom_ca_cb, cb_sin, cb_cos)
            };
            orig_atoms.push(BackboneResidueAtoms {
                n: curr_n,
                ca: curr_ca,
                c: curr_c,
                o: o_pos,
                cb: cb_pos,
            });

            if r + 1 < seq.len() {
                // Perturb interior bond angles by up to ±3.5 degrees
                let flex_c = ((r as f32) * 0.7).sin() * (3.2 * PI / 180.0);
                let flex_n = ((r as f32) * 1.1).cos() * (2.9 * PI / 180.0);
                let flex_ca = ((r as f32) * 0.5).sin() * (3.5 * PI / 180.0);

                let next_n = nerf_place_atom(
                    curr_n,
                    curr_ca,
                    curr_c,
                    BOND_LEN_C_N,
                    BOND_ANGLE_CA_C_N + flex_c,
                    psi,
                );
                let next_ca = nerf_place_atom(
                    curr_ca,
                    curr_c,
                    next_n,
                    BOND_LEN_N_CA,
                    BOND_ANGLE_C_N_CA + flex_n,
                    omega,
                );
                let next_c = nerf_place_atom(
                    curr_c,
                    next_n,
                    next_ca,
                    BOND_LEN_CA_C,
                    BOND_ANGLE_N_CA_C + flex_ca,
                    next_phi,
                );
                curr_n = next_n;
                curr_ca = next_ca;
                curr_c = next_c;
            }
        }

        let frame = AnchoredTorsionFrame::from_cartesian(&seq, &orig_atoms, None).unwrap();
        let bytes = frame.to_bytes();
        let decoded = AnchoredTorsionFrame::from_bytes(&bytes).unwrap();
        let recon = decoded.reconstruct_full(&seq).unwrap();
        let rmsd = compute_backbone_rmsd(&orig_atoms, &recon);
        assert!(
            rmsd < 0.10,
            "Expected backbone RMSD < 0.10 Å with bond-angle residuals, got {rmsd:.4} Å"
        );

        // Also verify domain slicing (`slice_domain`) preserves < 0.10 Å RMSD
        let (dom_seq, dom_frame) = decoded.slice_domain(&seq, 18..73).unwrap();
        let dom_recon = dom_frame.reconstruct_full(&dom_seq).unwrap();
        let dom_rmsd = compute_backbone_rmsd(&orig_atoms[18..73], &dom_recon);
        assert!(
            dom_rmsd < 0.10,
            "Expected domain slice RMSD < 0.10 Å, got {dom_rmsd:.4} Å"
        );
    }

    #[test]
    fn test_mmcif_and_pdb_roundtrip_with_provenance() {
        let sample_cif = br#"data_AF-P0A6F5-F1
_entry.id AF-P0A6F5-F1
_database_2.database_id AlphaFoldDB
_entity.pdbx_description "Chaperonin GroEL"
_ma_qa_metric_global.metric_value 93.4
_ma_target_ref_db_details.db_accession P0A6F5
_ma_target_ref_db_details.db_code CH60_ECOLI
_ma_target_ref_db_details.gene_name groL
_ma_target_ref_db_details.ncbi_taxonomy_id 83333
_ma_target_ref_db_details.organism_scientific "Escherichia coli (strain K12)"
_ma_target_ref_db_details.seq_db_align_begin 1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 22.686 15.247 -3.772 46.33 1
ATOM 2 C CA . MET A 1 ? 21.336 14.934 -4.298 46.33 1
ATOM 3 C C . MET A 1 ? 20.839 13.681 -3.599 46.33 1
ATOM 4 C CB . MET A 1 ? 21.366 14.696 -5.820 46.33 1
ATOM 5 O O . MET A 1 ? 21.558 12.694 -3.620 46.33 1
ATOM 6 N N . ALA A 2 ? 19.671 13.715 -2.955 56.21 1
ATOM 7 C CA . ALA A 2 ? 19.060 12.506 -2.402 56.21 1
ATOM 8 C C . ALA A 2 ? 18.405 11.716 -3.546 56.21 1
ATOM 9 C CB . ALA A 2 ? 18.058 12.905 -1.310 56.21 1
ATOM 10 O O . ALA A 2 ? 17.460 12.200 -4.171 56.21 1
ATOM 11 N N . SER A 3 ? 18.923 10.532 -3.860 66.77 1
ATOM 12 C CA . SER A 3 ? 18.248 9.584 -4.743 66.77 1
ATOM 13 C C . SER A 3 ? 17.212 8.818 -3.922 66.77 1
ATOM 14 C CB . SER A 3 ? 19.255 8.643 -5.420 66.77 1
ATOM 15 O O . SER A 3 ? 17.549 8.067 -3.012 66.77 1
"#;
        let chains = parse_structure_bytes(sample_cif, Some("AF-P0A6F5-F1-model_v4.cif")).unwrap();
        assert_eq!(chains.len(), 1);
        let c = &chains[0];
        assert_eq!(c.primary_accession, "P0A6F5");
        assert_eq!(c.secondary_entry_code.as_deref(), Some("CH60_ECOLI"));
        assert_eq!(c.fragment_id, Some(AlphaFoldFragmentId::CANONICAL_F1));
        assert_eq!(c.tax_id.map(TaxId::get), Some(83333));
        assert_eq!(c.source, StructureSource::AfdbSwissProt);
        assert_eq!(c.models.len(), 1);
        assert_eq!(
            c.models[0].residues,
            vec![Residue::M, Residue::A, Residue::S]
        );
        let (frame, q) = c.models[0]
            .to_anchored_torsion_frame_for_source(c.source)
            .unwrap();
        // Global override is 93.4 -> 93, while per-residue CA pLDDTs [46.33, 56.21, 66.77] are preserved!
        assert_eq!(q.quality_q, vec![46, 56, 67]);
        assert_eq!(q.col0_mean_q, 56);
        assert_eq!(q.col1_worst_q, 46);
        let pdb_text = format_pdb_with_provenance(&PdbExportSpec {
            accession: &c.primary_accession,
            description: &c.description,
            residues: &c.models[0].residues,
            frame: &frame,
            span_start_1based: 1,
            temp_factors: ExportTempFactorTrack::from_frame_and_scalars(
                &frame,
                false,
                Some(q.col0_mean_q),
                None,
            ),
            provenance: None,
        })
        .unwrap();
        assert!(pdb_text.contains("REMARK 800"));
        assert!(pdb_text.contains(" 46.00 "));
        assert!(pdb_text.contains(" 56.00 "));
        assert!(pdb_text.contains(" 67.00 "));

        let reparsed = parse_pdb_bytes(pdb_text.as_bytes(), Some("P0A6F5.pdb")).unwrap();
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].models[0].residues, c.models[0].residues);
        let rmsd = compute_backbone_rmsd(&c.models[0].atoms, &reparsed[0].models[0].atoms);
        assert!(
            rmsd < 0.08,
            "Expected PDB export roundtrip RMSD < 0.08 Å, got {rmsd:.4} Å"
        );
    }

    #[test]
    fn test_parse_f32_fast_bytes_bit_exact_with_std() {
        let samples = [
            "0",
            "0.0",
            "-0.0",
            "+0.0",
            "0.00",
            "-0.00",
            "0.000",
            "-0.000",
            "1.0",
            "-1.0",
            "22.686",
            "-3.772",
            "46.33",
            "-46.33",
            "100.00",
            "9999.99",
            "-9999.99",
            "0.001",
            "-0.009",
            "007.250",
            "-000.125",
            "999.999",
            "-999.999",
            "1234.567",
            "-1234.567",
            "9999.999",
            "-9999.999",
            "12.34567",
            "1234567",
            "12345678.9",
            "0.0000001",
            "1.23e-4",
            "-5.67E2",
            "  42.125  ",
        ];
        for s in samples {
            let expected: f32 = s.trim().parse().unwrap();
            let actual = parse_f32_fast_bytes(s.as_bytes()).unwrap();
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "bit mismatch for {s:?}: got {actual} ({:#010x}), expected {expected} ({:#010x})",
                actual.to_bits(),
                expected.to_bits()
            );
        }
        assert!(parse_f32_fast_bytes(b"").is_none());
        assert!(parse_f32_fast_bytes(b"   ").is_none());
        assert!(parse_f32_fast_bytes(b".").is_none());
        assert!(parse_f32_fast_bytes(b"-.").is_none());
        assert!(parse_f32_fast_bytes(b"abc").is_none());
        assert!(parse_f32_fast_bytes(b"12.3a5").is_none());
        assert!(parse_f32_fast_bytes(b"12.3a").is_none());
        assert!(parse_f32_fast_bytes(b"1a.234").is_none());
    }

    #[test]
    fn test_parse_mmcif_bytes_rejects_invalid_utf8_in_header_and_garbage() {
        assert!(parse_mmcif_bytes(&[0xff, 0xfe, 0xfd], None).is_err());
        assert!(parse_mmcif_bytes(b"data_\xff\n", None).is_err());
        assert!(parse_mmcif_bytes(b"_entry.id \xff\n", None).is_err());
    }

    #[test]
    fn test_zero_alloc_atom_and_residue_byte_helpers() {
        assert_eq!(
            BackboneAtomSlot::from_atom_name_bytes(b"N"),
            Some(BackboneAtomSlot::N)
        );
        assert_eq!(
            BackboneAtomSlot::from_atom_name_bytes(b"CA"),
            Some(BackboneAtomSlot::Ca)
        );
        assert_eq!(
            BackboneAtomSlot::from_atom_name_bytes(b" CA "),
            Some(BackboneAtomSlot::Ca)
        );
        assert_eq!(
            BackboneAtomSlot::from_atom_name_bytes(b"CB"),
            Some(BackboneAtomSlot::Cb)
        );
        assert_eq!(
            BackboneAtomSlot::from_atom_name_bytes(b"OXT"),
            Some(BackboneAtomSlot::O)
        );
        assert_eq!(BackboneAtomSlot::from_atom_name_bytes(b"CG1"), None);
        assert_eq!(BackboneAtomSlot::from_atom_name_bytes(b"HA"), None);

        assert_eq!(parse_three_letter_residue_bytes(b"ALA"), Some(Residue::A));
        assert_eq!(parse_three_letter_residue_bytes(b"mse"), Some(Residue::M));
        assert_eq!(parse_three_letter_residue_bytes(b"SEC"), Some(Residue::U));
        assert_eq!(parse_three_letter_residue_bytes(b"PYL"), Some(Residue::O));
        assert_eq!(parse_three_letter_residue_bytes(b"HOH"), None);
        assert_eq!(parse_three_letter_residue_bytes(b"DA"), None);
    }

    #[test]
    fn test_wwpdb_canonical_4char_primary_and_sifts_secondary_option_2c() {
        // Single-chain wwPDB entry with SIFTS db_accession (`P00720`) and db_code (`LYS_BPT4`):
        // Option 2C requires primary_accession = "2LZM_A" and secondary_entry_code = Some("P00720").
        let meta = ExtractedStructureMeta {
            entry_id: "2LZM".to_owned(),
            db_accession: "P00720".to_owned(),
            db_code: "LYS_BPT4".to_owned(),
            ..ExtractedStructureMeta::default()
        };
        let (prim_1, sec_1, frag_1, src_1) =
            meta.resolve_identifiers(Some("2lzm.cif.gz"), "A", 1, None);
        assert_eq!(prim_1, "2LZM_A");
        assert_eq!(sec_1.as_deref(), Some("P00720"));
        assert!(frag_1.is_none());
        assert_eq!(src_1, StructureSource::WwPdb);

        // Single-chain wwPDB entry with non-A chain label (`11SY` chain `H`)
        let meta_11sy = ExtractedStructureMeta {
            entry_id: "11SY".to_owned(),
            db_accession: "P00818".to_owned(),
            db_code: "ACYP2_HUMAN".to_owned(),
            ..ExtractedStructureMeta::default()
        };
        let (prim_h, sec_h, _, _) =
            meta_11sy.resolve_identifiers(Some("11sy.cif.gz"), "H", 1, None);
        assert_eq!(prim_h, "11SY_H");
        assert_eq!(sec_h.as_deref(), Some("P00818"));

        // Multi-chain wwPDB entry (`150L`, 4 chains) with per-chain SIFTS accession
        let meta_150l = ExtractedStructureMeta {
            entry_id: "150L".to_owned(),
            db_accession: "P00720".to_owned(),
            db_code: "LYS_BPT4".to_owned(),
            ..ExtractedStructureMeta::default()
        };
        let (prim_m, sec_m, _, _) =
            meta_150l.resolve_identifiers(Some("150l.cif.gz"), "B", 4, Some("P00720"));
        assert_eq!(prim_m, "150L_B");
        assert_eq!(sec_m.as_deref(), Some("P00720"));
    }

    #[test]
    fn test_hetatm_cofactor_contact_extraction_and_solvent_filtering() {
        // Residue 1 (CYS) has SG at (20.0, 14.0, -4.0); ZN is 2.3 Å away at (20.0, 14.0, -1.7).
        // Residue 3 (SER) has CA at (18.248, 9.584, -4.743); ATP O1G is 3.0 Å away at (18.248, 9.584, -1.743).
        // HOH and SO4 within 2.5 Å must be ignored as crystallographic solvent/buffer.
        let sample_cif = br"data_1ZNF
_entry.id 1ZNF
_struct_ref.pdbx_db_accession P00720
_struct_ref.db_code LYS_BPT4
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . CYS A 1 ? 22.686 15.247 -3.772 20.00 1
ATOM 2 C CA . CYS A 1 ? 21.336 14.934 -4.298 20.00 1
ATOM 3 C C . CYS A 1 ? 20.839 13.681 -3.599 20.00 1
ATOM 4 C CB . CYS A 1 ? 21.366 14.696 -5.820 20.00 1
ATOM 5 O O . CYS A 1 ? 21.558 12.694 -3.620 20.00 1
ATOM 6 S SG . CYS A 1 ? 20.000 14.000 -7.000 20.00 1
ATOM 7 N N . ALA A 2 ? 19.671 13.715 -2.955 20.00 1
ATOM 8 C CA . ALA A 2 ? 19.060 12.506 -2.402 20.00 1
ATOM 9 C C . ALA A 2 ? 18.405 11.716 -3.546 20.00 1
ATOM 10 C CB . ALA A 2 ? 18.058 12.905 -1.310 20.00 1
ATOM 11 O O . ALA A 2 ? 17.460 12.200 -4.171 20.00 1
ATOM 12 N N . SER A 3 ? 18.923 10.532 -3.860 20.00 1
ATOM 13 C CA . SER A 3 ? 18.248 9.584 -4.743 20.00 1
ATOM 14 C C . SER A 3 ? 17.212 8.818 -3.922 20.00 1
ATOM 15 C CB . SER A 3 ? 19.255 8.643 -5.420 20.00 1
ATOM 16 O O . SER A 3 ? 17.549 8.067 -3.012 20.00 1
HETATM 17 ZN ZN . ZN A 101 ? 20.000 14.000 -9.200 25.00 1
HETATM 18 O O1G . ATP A 102 ? 19.255 8.643 -8.000 25.00 1
HETATM 19 O O . HOH A 201 ? 21.336 14.934 -2.298 30.00 1
HETATM 20 S S . SO4 A 202 ? 19.060 12.506 -0.402 30.00 1
";
        let chains = parse_structure_bytes(sample_cif, Some("1znf.cif")).unwrap();
        assert_eq!(chains.len(), 1);
        let c = &chains[0];
        assert_eq!(c.primary_accession, "1ZNF_A");
        assert_eq!(c.secondary_entry_code.as_deref(), Some("P00720"));
        assert_eq!(
            c.bound_cofactors,
            vec![
                CofactorCode::from_ascii_trimmed("ATP").unwrap(),
                CofactorCode::from_ascii_trimmed("ZN").unwrap(),
            ]
        );
        // CYS (pos 0, via SG at -7.0 within 2.2 Å of ZN at -9.2) and SER (pos 2, within 3.0 Å of ATP)
        assert_eq!(c.cofactor_contact_positions, vec![0, 2]);
    }

    #[test]
    fn test_inline_structure_query_detection_and_encoding() {
        let sample_pdb = "HEADER    HYDROLASE                               01-JAN-26   1TST\n\
ATOM      1  N   MET A   1      10.000  10.000  10.000  1.00 88.00           N\n\
ATOM      2  CA  MET A   1      11.458  10.000  10.000  1.00 88.00           C\n\
ATOM      3  C   MET A   1      12.009  11.420  10.000  1.00 88.00           C\n\
ATOM      4  O   MET A   1      11.251  12.390  10.000  1.00 88.00           O\n\
ATOM      5  N   ALA A   2      13.330  11.540  10.000  1.00 90.00           N\n\
ATOM      6  CA  ALA A   2      13.980  12.840  10.000  1.00 90.00           C\n\
ATOM      7  C   ALA A   2      15.490  12.710  10.000  1.00 90.00           C\n\
ATOM      8  O   ALA A   2      16.050  11.620  10.000  1.00 90.00           O\n\
ATOM      9  N   SER A   3      16.140  13.870  10.000  1.00 92.00           N\n\
ATOM     10  CA  SER A   3      17.590  13.910  10.000  1.00 92.00           C\n\
ATOM     11  C   SER A   3      18.140  15.330  10.000  1.00 92.00           C\n\
ATOM     12  O   SER A   3      17.380  16.300  10.000  1.00 92.00           O\n\
END\n";
        assert!(looks_like_inline_structure_text(sample_pdb));
        assert!(!looks_like_inline_structure_text("MKTIIALSYIFCLVFA"));
        assert!(!looks_like_inline_structure_text("P0A6F5"));
        assert!(!looks_like_inline_structure_text("/tmp/query.pdb"));

        let encoded = encode_inline_structure_query(sample_pdb).unwrap();
        assert_eq!(encoded.residues.len(), 3);
        assert_eq!(encoded.states_3di.len(), 3);
        assert_eq!(encoded.frame.len(), 3);
    }

    const MULTI_ENTITY_1HHB_MMCIF: &[u8] = br"data_1HHB
_entry.id 1HHB
loop_
_entity.id
_entity.type
_entity.pdbx_description
1 polymer 'HEMOGLOBIN SUBUNIT ALPHA'
2 polymer 'HEMOGLOBIN SUBUNIT BETA'
3 non-polymer 'PROTOPORPHYRIN IX CONTAINING FE'
#
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_seq_one_letter_code
_entity_poly.pdbx_strand_id
1 'polypeptide(L)'
;MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG
KKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTP
;
A,C
2 'polypeptide(L)'
;VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKV
;
B,D
#
loop_
_entity_src_nat.entity_id
_entity_src_nat.pdbx_ncbi_taxonomy_id
_entity_src_nat.pdbx_organism_scientific
_entity_src_nat.gene_src_gene
1 9606 'Homo sapiens' HBA1
2 9598 'Pan troglodytes' HBB
#
loop_
_struct_ref.id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
_struct_ref.entity_id
1 UNP HBA_HUMAN P69905 1
2 UNP HBB_PANTR P68871 2
3 PDB 1HHB 1HHB 3
#
loop_
_struct_ref_seq.align_id
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_PDB_id_code
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.seq_db_align_begin
_struct_ref_seq.pdbx_db_accession
1 1 1HHB A 1 14 P69905
2 2 1HHB B 1 42 P68871
3 3 1HHB A 1 999 1HHB
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A 1 ? 10.000 10.000 10.000 20.00 1
ATOM 2 C CA . MET A 1 ? 11.458 10.000 10.000 20.00 1
ATOM 3 C C . MET A 1 ? 12.009 11.420 10.000 20.00 1
ATOM 4 O O . MET A 1 ? 11.251 12.390 10.000 20.00 1
ATOM 5 N N . VAL A 2 ? 13.330 11.540 10.000 20.00 1
ATOM 6 C CA . VAL A 2 ? 13.980 12.840 10.000 20.00 1
ATOM 7 C C . VAL A 2 ? 15.490 12.710 10.000 20.00 1
ATOM 8 O O . VAL A 2 ? 16.050 11.620 10.000 20.00 1
ATOM 9 N N . VAL B 1 ? 20.000 10.000 10.000 22.00 1
ATOM 10 C CA . VAL B 1 ? 21.458 10.000 10.000 22.00 1
ATOM 11 C C . VAL B 1 ? 22.009 11.420 10.000 22.00 1
ATOM 12 O O . VAL B 1 ? 21.251 12.390 10.000 22.00 1
ATOM 13 N N . HIS B 2 ? 23.330 11.540 10.000 22.00 1
ATOM 14 C CA . HIS B 2 ? 23.980 12.840 10.000 22.00 1
ATOM 15 C C . HIS B 2 ? 25.490 12.710 10.000 22.00 1
ATOM 16 O O . HIS B 2 ? 26.050 11.620 10.000 22.00 1
";

    #[test]
    fn test_mmcif_multi_entity_loop_metadata_extraction() {
        let chains = parse_structure_bytes(MULTI_ENTITY_1HHB_MMCIF, Some("1hhb.cif")).unwrap();
        assert_eq!(chains.len(), 2);

        let chain_a = &chains[0];
        assert_eq!(chain_a.primary_accession, "1HHB_A");
        assert_eq!(chain_a.secondary_entry_code.as_deref(), Some("P69905"));
        assert_eq!(chain_a.tax_id, TaxId::new(9606));
        assert_eq!(chain_a.models[0].span_start_1based, 14);
        assert!(chain_a.description.contains("HEMOGLOBIN SUBUNIT ALPHA"));
        assert!(chain_a.description.contains("GN=HBA1"));
        assert!(chain_a.description.contains("[OS=Homo sapiens]"));

        let chain_b = &chains[1];
        assert_eq!(chain_b.primary_accession, "1HHB_B");
        assert_eq!(chain_b.secondary_entry_code.as_deref(), Some("P68871"));
        assert_eq!(chain_b.tax_id, TaxId::new(9598));
        assert_eq!(chain_b.models[0].span_start_1based, 42);
        assert!(chain_b.description.contains("HEMOGLOBIN SUBUNIT BETA"));
        assert!(chain_b.description.contains("GN=HBB"));
        assert!(chain_b.description.contains("[OS=Pan troglodytes]"));
    }

    #[test]
    fn test_pdb_dbref_and_mmcif_omitted_n_tail_and_his6_tag_span_start() {
        // 1. PDB with 80-col DBREF (blank insertBegin/insertEnd!) and omitted N-tail 1..=24:
        //    modeled ATOMs start at resSeq = 25, jumps across missing loop 27..=39 to resSeq = 40.
        let pdb_omitted_tail = concat!(
            "HEADER    TEST                                    01-JAN-26   1GAP\n",
            "DBREF  1GAP A    1   120  UNP    P12345   TEST_HUMAN       1    120\n",
            "ATOM      1  N   ALA A  25      10.000  10.000  10.000  1.00 20.00           N\n",
            "ATOM      2  CA  ALA A  25      11.458  10.000  10.000  1.00 20.00           C\n",
            "ATOM      3  C   ALA A  25      12.009  11.420  10.000  1.00 20.00           C\n",
            "ATOM      4  O   ALA A  25      11.251  12.390  10.000  1.00 20.00           O\n",
            "ATOM      5  N   VAL A  26      13.330  11.540  10.000  1.00 20.00           N\n",
            "ATOM      6  CA  VAL A  26      13.980  12.840  10.000  1.00 20.00           C\n",
            "ATOM      7  C   VAL A  26      15.490  12.710  10.000  1.00 20.00           C\n",
            "ATOM      8  O   VAL A  26      16.050  11.620  10.000  1.00 20.00           O\n",
            "ATOM      9  N   GLY A  40      33.500  12.710  10.000  1.00 25.00           N\n",
            "ATOM     10  CA  GLY A  40      34.958  12.710  10.000  1.00 25.00           C\n",
            "ATOM     11  C   GLY A  40      35.509  14.130  10.000  1.00 25.00           C\n",
            "ATOM     12  O   GLY A  40      34.751  15.100  10.000  1.00 25.00           O\n",
            "END\n",
        );
        let parsed_pdb = parse_pdb_bytes(pdb_omitted_tail.as_bytes(), Some("1gap.pdb")).unwrap();
        assert_eq!(parsed_pdb.len(), 1);
        let m_pdb = &parsed_pdb[0].models[0];
        assert_eq!(
            parsed_pdb[0].secondary_entry_code.as_deref(),
            Some("P12345")
        );
        assert_eq!(m_pdb.span_start_1based, 25);
        assert!(m_pdb.has_explicit_db_align);
        assert_eq!(
            m_pdb.gap_runs,
            vec![PolymerGapRun {
                atom_idx: 2,
                missing_residues: 13
            }]
        );

        // 2. PDB with N-terminal His-tag (-1 -> 1 zero-skipping peptide bond) and DBREF starting at 1:
        //    span_start_1based clamps cleanly to 1, and -1 -> 1 produces zero false gap_runs.
        let pdb_tag = concat!(
            "HEADER    TAGGED                                  01-JAN-26   1TAG\n",
            "DBREF  1TAG A    1   100  UNP    P12345   TEST_HUMAN       1    100\n",
            "ATOM      1  N   HIS A  -1      10.000  10.000  10.000  1.00 20.00           N\n",
            "ATOM      2  CA  HIS A  -1      11.458  10.000  10.000  1.00 20.00           C\n",
            "ATOM      3  C   HIS A  -1      12.009  11.420  10.000  1.00 20.00           C\n",
            "ATOM      4  O   HIS A  -1      11.251  12.390  10.000  1.00 20.00           O\n",
            "ATOM      5  N   MET A   1      13.330  11.540  10.000  1.00 20.00           N\n",
            "ATOM      6  CA  MET A   1      13.980  12.840  10.000  1.00 20.00           C\n",
            "ATOM      7  C   MET A   1      15.490  12.710  10.000  1.00 20.00           C\n",
            "ATOM      8  O   MET A   1      16.050  11.620  10.000  1.00 20.00           O\n",
            "END\n",
        );
        let parsed_tag = parse_pdb_bytes(pdb_tag.as_bytes(), Some("1tag.pdb")).unwrap();
        assert_eq!(parsed_tag[0].models[0].span_start_1based, 1);
        assert!(parsed_tag[0].models[0].gap_runs.is_empty());

        // 3. mmCIF with _struct_ref_seq (seq_align_beg=1, seq_db_align_begin=1) and omitted N-tail 1..=24
        let cif_omitted_tail = br"data_1GAP
_entry.id 1GAP
loop_
_struct_ref.id
_struct_ref.db_name
_struct_ref.db_code
_struct_ref.pdbx_db_accession
_struct_ref.entity_id
1 UNP TEST_HUMAN P12345 1
#
loop_
_struct_ref_seq.align_id
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.pdbx_auth_seq_align_beg
_struct_ref_seq.seq_db_align_begin
_struct_ref_seq.pdbx_db_accession
1 1 A 1 1 1 P12345
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 25 25 ? 10.000 10.000 10.000 20.00 1
ATOM 2 C CA . ALA A 25 25 ? 11.458 10.000 10.000 20.00 1
ATOM 3 C C . ALA A 25 25 ? 12.009 11.420 10.000 20.00 1
ATOM 4 O O . ALA A 25 25 ? 11.251 12.390 10.000 20.00 1
ATOM 5 N N . VAL A 26 26 ? 13.330 11.540 10.000 20.00 1
ATOM 6 C CA . VAL A 26 26 ? 13.980 12.840 10.000 20.00 1
ATOM 7 C C . VAL A 26 26 ? 15.490 12.710 10.000 20.00 1
ATOM 8 O O . VAL A 26 26 ? 16.050 11.620 10.000 20.00 1
";
        let parsed_cif = parse_mmcif_bytes(cif_omitted_tail, Some("1gap.cif")).unwrap();
        assert_eq!(parsed_cif[0].models[0].span_start_1based, 25);
        assert!(parsed_cif[0].models[0].gap_runs.is_empty());
    }

    #[test]
    fn test_nonadjacent_coalescing_altloc_locking_and_mmcif_dot_label_seq_fallback() {
        // Tests:
        // - Residue 10: 'B' appears BEFORE 'A' on CA/C while N is shared blank ' ' -> upgrades to 'A'
        //   (CA B-factor = 15.0, not 77.0) while preserving shared N!
        // - Residue 11: 'B'-only + conflicting 'C' -> locks strictly to 'B' (CA B-factor = 28.0) and ignores 'C'!
        // - Residue 12: non-adjacent ATOM rows (N/CA before residue 11's O, C/O after) coalesce into residue 12!
        // - label_seq_id is '.' on all rows -> falls back cleanly to auth_seq_id (10, 11, 12) without colliding on 0!
        let cif_weird = br"data_1ALT
_entry.id 1ALT
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . MET A . 10 ? 10.000 10.000 10.000 12.00 1
ATOM 2 C CA B MET A . 10 ? 99.000 99.000 99.000 77.00 1
ATOM 3 C C B MET A . 10 ? 98.000 98.000 98.000 77.00 1
ATOM 4 C CA A MET A . 10 ? 11.458 10.000 10.000 15.00 1
ATOM 5 C C A MET A . 10 ? 12.009 11.420 10.000 15.00 1
ATOM 6 O O . MET A . 10 ? 11.251 12.390 10.000 15.00 1
ATOM 7 N N B ALA A . 11 ? 13.330 11.540 10.000 28.00 1
ATOM 8 C CA B ALA A . 11 ? 13.980 12.840 10.000 28.00 1
ATOM 9 C CA C ALA A . 11 ? 88.000 88.000 88.000 91.00 1
ATOM 10 C C B ALA A . 11 ? 15.490 12.710 10.000 28.00 1
ATOM 11 N N . SER A . 12 ? 16.140 13.870 10.000 33.00 1
ATOM 12 C CA . SER A . 12 ? 17.590 13.910 10.000 33.00 1
ATOM 13 O O B ALA A . 11 ? 16.050 11.620 10.000 28.00 1
ATOM 14 C C . SER A . 12 ? 18.140 15.330 10.000 33.00 1
ATOM 15 O O . SER A . 12 ? 17.380 16.300 10.000 33.00 1
";
        let chains = parse_mmcif_bytes(cif_weird, Some("1alt.cif")).unwrap();
        assert_eq!(chains.len(), 1);
        let m = &chains[0].models[0];
        assert_eq!(m.residues, vec![Residue::M, Residue::A, Residue::S]);
        assert_eq!(m.seq_origin, SeqIdOrigin::AuthorResSeq);
        assert_eq!(m.span_start_1based, 10);
        assert!(m.gap_runs.is_empty());
        assert!((m.atoms[0].ca[0] - 11.458).abs() < 1e-3);
        assert!((m.raw_b_factors[0] - 15.0).abs() < 1e-3);
        assert!((m.atoms[1].ca[0] - 13.980).abs() < 1e-3);
        assert!((m.raw_b_factors[1] - 28.0).abs() < 1e-3);
        assert!((m.atoms[2].ca[0] - 17.590).abs() < 1e-3);
        assert!((m.raw_b_factors[2] - 33.0).abs() < 1e-3);
    }

    #[test]
    fn test_full_chain_len_mmcif_multiline_semicolon_and_pdb_seqres() {
        let three_res_atoms = "ATOM 1 N N . MET A 1 1 ? 10.000 10.000 10.000 20.00 1\nATOM 2 C CA . MET A 1 1 ? 11.458 10.000 10.000 20.00 1\nATOM 3 C C . MET A 1 1 ? 12.009 11.420 10.000 20.00 1\nATOM 4 O O . MET A 1 1 ? 11.251 12.390 10.000 20.00 1\nATOM 5 N N . ALA A 2 2 ? 13.330 11.540 10.000 20.00 1\nATOM 6 C CA . ALA A 2 2 ? 13.980 12.840 10.000 20.00 1\nATOM 7 C C . ALA A 2 2 ? 15.490 12.710 10.000 20.00 1\nATOM 8 O O . ALA A 2 2 ? 16.050 11.620 10.000 20.00 1\nATOM 9 N N . SER A 3 3 ? 16.140 13.870 10.000 20.00 1\nATOM 10 C CA . SER A 3 3 ? 17.590 13.910 10.000 20.00 1\nATOM 11 C C . SER A 3 3 ? 18.140 15.330 10.000 20.00 1\nATOM 12 O O . SER A 3 3 ? 17.380 16.300 10.000 20.00 1\n";
        // 1. Single-entity mmCIF with > 320 aa multi-line `;...;` _entity_poly.pdbx_seq_one_letter_code_can
        let poly_seq_340 = format!(
            "{}\n{}\n{}",
            "A".repeat(120),
            "C".repeat(120),
            "D".repeat(100)
        );
        let cif_single = format!(
            "data_1BIG\n_entry.id 1BIG\n_entity_poly.pdbx_seq_one_letter_code_can\n;{poly_seq_340}\n;\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n{three_res_atoms}"
        );
        let parsed_single = parse_mmcif_bytes(cif_single.as_bytes(), Some("1big.cif")).unwrap();
        assert_eq!(parsed_single.len(), 1);
        assert_eq!(parsed_single[0].full_chain_len, 340);

        // 2. Multi-entity loop_ _entity_poly with (MSE) monomer and > 300 aa semicolon field
        let loop_seq_310 = format!("(MSE){}\n{}", "G".repeat(160), "K".repeat(149));
        let cif_loop = format!(
            "data_2ENT\n_entry.id 2ENT\nloop_\n_entity_poly.entity_id\n_entity_poly.pdbx_strand_id\n_entity_poly.pdbx_seq_one_letter_code\n1 A\n;{loop_seq_310}\n;\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.label_seq_id\n_atom_site.auth_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_PDB_model_num\n{three_res_atoms}"
        );
        let parsed_loop = parse_mmcif_bytes(cif_loop.as_bytes(), Some("2ent.cif")).unwrap();
        assert_eq!(parsed_loop[0].full_chain_len, 310);

        // 3. Legacy PDB SEQRES numRes parsing
        let pdb_seqres = b"HEADER    TEST                                    01-JAN-25   1SQR\nSEQRES   1 A  185  MET ALA VAL LEU GLY SER THR LYS ARG ASP GLU ASN GLN\nATOM      1  N   MET A  10      10.000  10.000  10.000  1.00 20.00           N\nATOM      2  CA  MET A  10      11.458  10.000  10.000  1.00 20.00           C\nATOM      3  C   MET A  10      12.009  11.420  10.000  1.00 20.00           C\nATOM      4  O   MET A  10      11.251  12.390  10.000  1.00 20.00           O\nATOM      5  N   ALA A  11      13.330  11.540  10.000  1.00 20.00           N\nATOM      6  CA  ALA A  11      13.980  12.840  10.000  1.00 20.00           C\nATOM      7  C   ALA A  11      15.490  12.710  10.000  1.00 20.00           C\nATOM      8  O   ALA A  11      16.050  11.620  10.000  1.00 20.00           O\nATOM      9  N   SER A  12      16.140  13.870  10.000  1.00 20.00           N\nATOM     10  CA  SER A  12      17.590  13.910  10.000  1.00 20.00           C\nATOM     11  C   SER A  12      18.140  15.330  10.000  1.00 20.00           C\nATOM     12  O   SER A  12      17.380  16.300  10.000  1.00 20.00           O\nEND\n";
        let parsed_pdb = parse_pdb_bytes(pdb_seqres, Some("1sqr.pdb")).unwrap();
        assert_eq!(parsed_pdb.len(), 1);
        assert_eq!(parsed_pdb[0].full_chain_len, 185);
    }

    #[test]
    fn test_mmcif_trailing_asym_model_no_coalescence_and_hetatm_aa_separation() {
        // Real wwPDB column order: auth_asym_id (col 15) and pdbx_PDB_model_num (col 16) appear AFTER
        // auth_seq_id (col 14) and Cartn_z (col 11):
        // - Chain A ends with HETATM SEP (label_seq_id = 2), followed by free non-polymer HETATM CYS
        //   (label_seq_id = ., auth_asym_id = A, auth_seq_id = 200) which must NOT enter Chain A.
        // - Chain B starts with SEP (label_seq_id = 2) and interleaves Model 1 & Model 2 for SEP 2 and
        //   ALA 3 -> chains & NMR models sharing comp_id+seq_id must NEVER coalesce!
        let cif = br"data_1COAT
_entry.id 1COAT
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM   1  N N  . CYS A 1 ? 10.000 10.000 10.000 20.00 1 CYS A 1
ATOM   2  C CA . CYS A 1 ? 11.458 10.000 10.000 20.00 1 CYS A 1
ATOM   3  C C  . CYS A 1 ? 12.009 11.420 10.000 20.00 1 CYS A 1
ATOM   4  O O  . CYS A 1 ? 11.251 12.390 10.000 20.00 1 CYS A 1
HETATM 5  N N  . SEP A 2 ? 13.330 11.540 10.000 20.00 2 SEP A 1
HETATM 6  C CA . SEP A 2 ? 13.980 12.840 10.000 20.00 2 SEP A 1
HETATM 7  C C  . SEP A 2 ? 15.490 12.710 10.000 20.00 2 SEP A 1
HETATM 8  O O  . SEP A 2 ? 16.050 11.620 10.000 20.00 2 SEP A 1
HETATM 9  P P  . SEP A 2 ? 12.500 14.000 10.000 20.00 2 SEP A 1
HETATM 10 N N  . CYS C . ? 50.000 50.000 50.000 25.00 200 CYS A 1
HETATM 11 C CA . CYS C . ? 51.458 50.000 50.000 25.00 200 CYS A 1
HETATM 12 C C  . CYS C . ? 52.009 51.420 50.000 25.00 200 CYS A 1
HETATM 13 O O  . CYS C . ? 51.251 52.390 50.000 25.00 200 CYS A 1
ATOM   14 N N  . SEP B 2 ? 30.000 10.000 10.000 20.00 2 SEP B 1
ATOM   15 C CA . SEP B 2 ? 31.458 10.000 10.000 20.00 2 SEP B 1
ATOM   16 C C  . SEP B 2 ? 32.009 11.420 10.000 20.00 2 SEP B 1
ATOM   17 O O  . SEP B 2 ? 31.251 12.390 10.000 20.00 2 SEP B 1
ATOM   18 N N  . SEP B 2 ? 90.000 90.000 90.000 20.00 2 SEP B 2
ATOM   19 C CA . SEP B 2 ? 91.458 90.000 90.000 20.00 2 SEP B 2
ATOM   20 C C  . SEP B 2 ? 92.009 91.420 90.000 20.00 2 SEP B 2
ATOM   21 O O  . SEP B 2 ? 91.251 92.390 90.000 20.00 2 SEP B 2
ATOM   22 N N  . ALA B 3 ? 33.330 11.540 10.000 20.00 3 ALA B 1
ATOM   23 C CA . ALA B 3 ? 33.980 12.840 10.000 20.00 3 ALA B 1
ATOM   24 C C  . ALA B 3 ? 35.490 12.710 10.000 20.00 3 ALA B 1
ATOM   25 O O  . ALA B 3 ? 36.050 11.620 10.000 20.00 3 ALA B 1
ATOM   26 N N  . ALA B 3 ? 93.330 91.540 90.000 20.00 3 ALA B 2
ATOM   27 C CA . ALA B 3 ? 93.980 92.840 90.000 20.00 3 ALA B 2
ATOM   28 C C  . ALA B 3 ? 95.490 92.710 90.000 20.00 3 ALA B 2
ATOM   29 O O  . ALA B 3 ? 96.050 91.620 90.000 20.00 3 ALA B 2
";
        let chains = parse_mmcif_bytes(cif, Some("1coat.cif")).unwrap();
        assert_eq!(chains.len(), 2, "Must parse Chain A and Chain B separately");
        let chain_a = &chains[0];
        assert_eq!(chain_a.primary_accession, "1COAT_A");
        assert_eq!(chain_a.models.len(), 1);
        // Only CYS(1) + modified polymer SEP(2) -> NOT free HETATM CYS(200)!
        assert_eq!(chain_a.models[0].residues, vec![Residue::C, Residue::S]);

        let chain_b = &chains[1];
        assert_eq!(chain_b.primary_accession, "1COAT_B");
        assert_eq!(
            chain_b.models.len(),
            2,
            "Model 1 and Model 2 of Chain B sharing comp_id+seq_id must not coalesce"
        );
        assert_eq!(chain_b.models[0].residues, vec![Residue::S, Residue::A]);
        assert_eq!(chain_b.models[1].residues, vec![Residue::S, Residue::A]);
        assert!((chain_b.models[0].atoms[0].ca[0] - 31.458).abs() < 1e-3);
        assert!((chain_b.models[1].atoms[0].ca[0] - 91.458).abs() < 1e-3);
    }
}
