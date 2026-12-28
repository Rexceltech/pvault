//! Stack-Allocated Per-Residue Heavy-Atom & `altLoc` Conformer Accumulator
//! (`pvault_3d::pdb_ingest::accumulator`).

use crate::nerf::{
    BOND_ANGLE_CA_C_O, BOND_ANGLE_N_C_CA_CB, BOND_LEN_C_O, BOND_LEN_CA_CB, BOND_LEN_CA_CB_PRO,
    BackboneResidueAtoms, DIHEDRAL_N_C_CA_CB, DIHEDRAL_N_C_CA_CB_PRO, NerfBondGeometry,
    dihedral_angle, nerf_place_atom_with_sincos,
};
use crate::pdb_residues::trim_ascii_fast;
use pvault_core::types::{CofactorCode, Residue};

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

/// Closed 1-byte coordinating-donor classification for non-backbone heavy atoms on modified
/// polymer `HETATM` residues (`KCX`, `SEP`, `TPO`, `PTR`, `SEC`, `CSO`, `CSD`, `OCS`, `LLP`, etc.;
/// `INV-PDB-MODIFIED-DONOR-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(super) enum ModifiedSidechainDonorKind {
    #[default]
    None = 0,
    /// Neutral polar nitrogen donor (`N`, e.g., `KCX` `NZ`, `LLP` pyridoxal N).
    NeutralPolar = 1,
    /// Oxygen donor on a modified polymer residue (`O`, e.g., `KCX` `OQ1`/`OQ2`, `SEP`/`TPO`/`PTR`
    /// `O1P`/`O2P`/`O3P`, `CSO`/`CSD` `OD*`).
    AcidicOxygen = 2,
    /// Sulfur or selenium donor (`S`/`SE`, e.g., `SEC` `SE`, `CSO`/`CSD` `SG`, `MSE` `SE`).
    SulfurOrSelenium = 3,
}

const _: () = assert!(core::mem::size_of::<ModifiedSidechainDonorKind>() == 1);

/// Compact 1-byte sidechain coordinating-atom role bitfield (`INV-PDB-MODIFIED-DONOR-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct SidechainDonorFlags(u8);

impl SidechainDonorFlags {
    pub(super) const NONE: Self = Self(0);
    pub(super) const SULFUR: Self = Self(1 << 0);
    pub(super) const ACIDIC_MODIFIED: Self = Self(1 << 1);

    #[inline]
    #[must_use]
    pub(super) const fn is_sulfur(self) -> bool {
        (self.0 & Self::SULFUR.0) != 0
    }

    #[inline]
    #[must_use]
    pub(super) const fn is_acidic_modified(self) -> bool {
        (self.0 & Self::ACIDIC_MODIFIED.0) != 0
    }

    #[inline]
    #[must_use]
    pub(super) const fn from_modified_kind(kind: ModifiedSidechainDonorKind) -> Self {
        match kind {
            ModifiedSidechainDonorKind::SulfurOrSelenium => Self::SULFUR,
            ModifiedSidechainDonorKind::AcidicOxygen => Self::ACIDIC_MODIFIED,
            ModifiedSidechainDonorKind::None | ModifiedSidechainDonorKind::NeutralPolar => {
                Self::NONE
            }
        }
    }
}

/// Classifies a non-backbone heavy atom on a modified polymer `HETATM` residue (`KCX`, `SEP`,
/// `TPO`, `PTR`, `SEC`, `CSO`, `CSD`, `LLP`, etc.) by element chemistry (`N`/`O`/`S`/`SE`),
/// falling back deterministically to the atom name prefix when `element_bytes` is blank or `.`/`?`
/// (`INV-PDB-MODIFIED-DONOR-1`).
#[inline]
#[must_use]
pub(super) const fn classify_modified_hetatm_sidechain_donor(
    atom_name_bytes: &[u8],
    element_bytes: &[u8],
) -> ModifiedSidechainDonorKind {
    if is_hydrogen_atom_bytes(atom_name_bytes, element_bytes) {
        return ModifiedSidechainDonorKind::None;
    }
    let elem = trim_ascii_fast(element_bytes);
    if !elem.is_empty() && !matches!(elem, b"." | b"?") {
        return match elem {
            b"O" | b"o" => ModifiedSidechainDonorKind::AcidicOxygen,
            b"S" | b"s" | b"SE" | b"Se" | b"se" | b"sE" => {
                ModifiedSidechainDonorKind::SulfurOrSelenium
            }
            b"N" | b"n" => ModifiedSidechainDonorKind::NeutralPolar,
            _ => ModifiedSidechainDonorKind::None,
        };
    }
    let name = trim_ascii_fast(atom_name_bytes);
    match name {
        [b'S' | b's', ..] => ModifiedSidechainDonorKind::SulfurOrSelenium,
        [b'O' | b'o', ..] => ModifiedSidechainDonorKind::AcidicOxygen,
        [b'N' | b'n', ..] => ModifiedSidechainDonorKind::NeutralPolar,
        _ => ModifiedSidechainDonorKind::None,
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

#[derive(Copy, Clone, Debug)]
pub(super) struct ResidueAtomHeader {
    pub(super) key: ResidueAccumulatorKey,
    pub(super) auth_res_seq: Option<i32>,
    pub(super) auth_ins_code: u8,
    pub(super) alt_loc: u8,
    pub(super) occ_q: u16,
    pub(super) residue: Residue,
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

/// Quantizes crystallographic occupancy (`[0.0, 1.0]`) into deterministic basis points (`0..=10_000`),
/// mapping non-finite, `<= 0.0`, or unannotated values to `0` (`INV-S1B-7`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped value in [0.0, 10_000.0] fits losslessly in u16"
)]
pub(super) fn quantize_occupancy_bps(occ: f32) -> u16 {
    if occ.is_finite() && occ > 0.0 {
        (occ.clamp(0.0, 1.0) * 10_000.0).round() as u16
    } else {
        0
    }
}

/// Pure lexicographic total-order rank key for non-blank `altLoc` conformer selection (`INV-S1B-7`):
/// `(occ_q, is_preferred_primary, Reverse(alt_loc))` — higher key strictly wins.
#[inline]
const fn alt_loc_rank_key(alt_loc: u8, occ_q: u16) -> (u16, bool, core::cmp::Reverse<u8>) {
    (
        occ_q,
        is_preferred_primary_alt_loc(alt_loc),
        core::cmp::Reverse(alt_loc),
    )
}

#[inline]
fn should_upgrade_alt_loc(
    locked_alt: u8,
    locked_occ_q: u16,
    cand_alt: u8,
    cand_occ_q: u16,
) -> bool {
    alt_loc_rank_key(cand_alt, cand_occ_q) > alt_loc_rank_key(locked_alt, locked_occ_q)
}

/// Returns `true` if `bytes` is a sulfur sidechain heavy atom name (`SG` in Cys, `SD` in Met).
#[inline]
#[must_use]
pub const fn is_sulfur_sidechain_atom_bytes(bytes: &[u8]) -> bool {
    matches!(trim_ascii_fast(bytes), b"SG" | b"SD")
}

/// Returns `true` if `alt_loc` (normalized via [`normalize_alt_loc_byte`]) is a primary conformer
/// eligible for `HETATM` metal/cofactor ingestion (`' '`, `'A'`, or `'1'`).
#[inline]
#[must_use]
pub const fn is_primary_hetatm_alt_loc(alt_loc: u8) -> bool {
    matches!(alt_loc, b' ' | b'A' | b'1')
}

/// Deterministic 64-bit FNV-1a instance key identifying a single `HETATM` molecule/ion instance
/// from `(chain_id, res_seq, ins_code)`.
#[inline]
#[must_use]
pub fn hash_hetatm_instance_key(chain: &[u8], res_seq: &[u8], ins_code: u8) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in trim_ascii_fast(chain) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3_u64);
    }
    h ^= 0xFF;
    h = h.wrapping_mul(0x0100_0000_01b3_u64);
    for &b in trim_ascii_fast(res_seq) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3_u64);
    }
    h ^= 0xFE;
    h = h.wrapping_mul(0x0100_0000_01b3_u64);
    h ^= u64::from(ins_code);
    h.wrapping_mul(0x0100_0000_01b3_u64)
}

/// Closed 5-variant element classification for non-water, non-artifact `HETATM` heavy atoms
/// (`size_of == 1`, `INV-COFACTOR-VALENCE-28A`, `INV-COF2-DIRECT-METAL-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HetatmDonorKind {
    #[default]
    None = 0,
    Nitrogen = 1,
    Oxygen = 2,
    Sulfur = 3,
    /// Biological metal center atom (`FE`, `CO`, `MG`, `MN`, `ZN`, `CU`, `NI`, `V`, `MO`, `W`,
    /// `RU`, `OS`, `PT`, `PD`, `RH`, `IR`, `CD`, `HG`, `CA`) — mutually exclusive with organic
    /// `N/O/S` co-ligand donors (`INV-COF2-DIRECT-METAL-1`).
    MetalCenter = 4,
}

const _: () = assert!(core::mem::size_of::<HetatmDonorKind>() == 1);

#[inline]
fn is_metal_element_symbol(elem: &[u8]) -> bool {
    match elem.len() {
        1 => matches!(elem[0].to_ascii_uppercase(), b'V' | b'W'),
        2 => matches!(
            [elem[0].to_ascii_uppercase(), elem[1].to_ascii_uppercase()],
            [b'F', b'E']
                | [b'C', b'O' | b'U' | b'D' | b'A']
                | [b'M', b'G' | b'N' | b'O']
                | [b'Z', b'N']
                | [b'N', b'I']
                | [b'R', b'U' | b'H']
                | [b'O', b'S']
                | [b'P', b'T' | b'D']
                | [b'I', b'R']
                | [b'H', b'G']
        ),
        _ => false,
    }
}

/// Safe disambiguated metal-atom-name detector for legacy `.pdb` polyatomic ligands (`HEM`, `SF4`,
/// `FES`, `B12`, `CLA`, `F43`, etc.) when cols 77-78 element symbols are omitted.
///
/// Accepts exact unnumbered non-carbon metal atom names (`FE`, `CO`, `MG`, `MN`, `ZN`, `CU`, `NI`,
/// `MO`, `RU`, `OS`, `PT`, `PD`, `RH`, `IR`, `HG`, `V`, `W`) AND digit-suffixed cluster/center
/// atom names (`FE1`, `CU2`, `MN1`, `MO1`, `NI1`, `CO1`, `ZN1`, `MG1`, `V1`, `W1`, ...), while
/// strictly excluding organic ring carbon atoms (`CA`, `CD`, `CG`, `CE`, `C*`).
#[inline]
fn is_safe_polyatomic_metal_atom_name(name: &[u8]) -> bool {
    if name.is_empty() {
        return false;
    }
    let b0 = name[0].to_ascii_uppercase();
    if name.len() == 1 {
        return matches!(b0, b'V' | b'W');
    }
    let b1 = name[1].to_ascii_uppercase();
    // Single-letter metal + all ASCII digits (e.g. "V1", "W1")
    if matches!(b0, b'V' | b'W') && name[1..].iter().all(u8::is_ascii_digit) {
        return true;
    }
    let is_two_letter_metal = matches!(
        [b0, b1],
        [b'F', b'E']
            | [b'C', b'O' | b'U']
            | [b'M', b'G' | b'N' | b'O']
            | [b'Z', b'N']
            | [b'N', b'I']
            | [b'R', b'U' | b'H']
            | [b'O', b'S']
            | [b'P', b'T' | b'D']
            | [b'I', b'R']
            | [b'H', b'G']
    );
    is_two_letter_metal && (name.len() == 2 || name[2..].iter().all(u8::is_ascii_digit))
}

impl HetatmDonorKind {
    /// Returns `true` strictly for organic `N`/`O`/`S` co-ligand donor atoms (never `MetalCenter`).
    #[inline]
    #[must_use]
    pub const fn is_organic_nos_donor(self) -> bool {
        matches!(self, Self::Nitrogen | Self::Oxygen | Self::Sulfur)
    }

    /// Returns `true` strictly for biological metal center atoms (`INV-COF2-DIRECT-METAL-1`).
    #[inline]
    #[must_use]
    pub const fn is_metal_center(self) -> bool {
        matches!(self, Self::MetalCenter)
    }

    /// Classifies a `HETATM` heavy atom as a `MetalCenter`, an organic `N`/`O`/`S` coordination
    /// donor, or `None`.
    ///
    /// Monoatomic metal ions (`is_monoatomic_biological_metal`) always return `MetalCenter` so one
    /// metal ion never counts as an organic co-ligand donor (`is_organic_nos_donor() == false`)
    /// while still identifying its exact metal center for `direct_metal_contact_positions`.
    #[inline]
    #[must_use]
    pub fn from_atom_and_element(
        code: CofactorCode,
        atom_name_bytes: &[u8],
        element_bytes: &[u8],
    ) -> Self {
        if code.is_monoatomic_biological_metal() {
            return Self::MetalCenter;
        }
        let elem = trim_ascii_fast(element_bytes);
        if !elem.is_empty() {
            if is_metal_element_symbol(elem) {
                return Self::MetalCenter;
            }
            return match elem {
                b"N" | b"n" => Self::Nitrogen,
                b"O" | b"o" => Self::Oxygen,
                b"S" | b"s" => Self::Sulfur,
                _ => Self::None,
            };
        }
        // Legacy `.pdb` fallback when cols 77-78 element symbol is omitted:
        let name = trim_ascii_fast(atom_name_bytes);
        if name.is_empty() {
            return Self::None;
        }
        if is_safe_polyatomic_metal_atom_name(name) {
            return Self::MetalCenter;
        }
        // Reject 2-letter metal/metalloid symbols starting with N/O/S before checking atom prefix.
        let b0 = name[0].to_ascii_uppercase();
        if name.len() >= 2 {
            let b1 = name[1].to_ascii_uppercase();
            if matches!(
                [b0, b1],
                [b'N', b'A' | b'I' | b'B' | b'D' | b'E' | b'P']
                    | [b'O', b'S']
                    | [b'S', b'C' | b'E' | b'I' | b'M' | b'N' | b'R' | b'B' | b'G']
            ) {
                return Self::None;
            }
        }
        match b0 {
            b'N' => Self::Nitrogen,
            b'O' => Self::Oxygen,
            b'S' => Self::Sulfur,
            _ => Self::None,
        }
    }
}

/// Single `MODEL 1` heavy `HETATM` atom belonging to a non-solvent biological cofactor or ligand.
#[derive(Copy, Clone, Debug)]
pub struct HetatmHeavyAtom {
    pub code: CofactorCode,
    pub xyz: [f32; 3],
    pub donor_kind: HetatmDonorKind,
    pub instance_key: u64,
}

/// Stack-allocated per-residue heavy-atom accumulator (`zero heap allocations` per atom row).
#[derive(Copy, Clone, Debug)]
pub struct ResidueAtomAccumulator {
    pub coords: [[f32; 3]; 5],
    pub chi_coords: [[f32; 3]; 4],
    pub chi_present_mask: u8,
    pub sidechain_coords: [[f32; 3]; 8],
    pub sidechain_count: u8,
    pub sidechain_is_sulfur_mask: u8,
    pub sidechain_is_acidic_mask: u8,
    pub present_mask: u8,
    pub locked_alt_loc: u8,
    pub locked_alt_occ_q: u16,
    pub backbone_nonblank_mask: u8,
    pub chi_nonblank_mask: u8,
    pub sidechain_nonblank_mask: u8,
    pub ca_b_factor: f32,
    pub seq_origin: SeqIdOrigin,
    pub res_seq: i32,
    pub ins_code: u8,
    /// Optional author sequence number (`_atom_site.auth_seq_id` / PDB `resSeq`) retained alongside
    /// `LabelPolySeq` during `MODEL 1` accumulation for `_struct_conn` fallback (`0 B` on disk).
    pub auth_res_seq: Option<i32>,
    /// Author insertion code paired with `auth_res_seq` (`b' '` when absent; `0 B` on disk).
    pub auth_ins_code: u8,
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
        let (auth_res_seq, auth_ins_code) = match seq_origin {
            SeqIdOrigin::AuthorResSeq => (Some(res_seq), ins_code),
            SeqIdOrigin::LabelPolySeq => (None, b' '),
        };
        Self {
            coords: [[0.0; 3]; 5],
            chi_coords: [[0.0; 3]; 4],
            chi_present_mask: 0,
            sidechain_coords: [[0.0; 3]; 8],
            sidechain_count: 0,
            sidechain_is_sulfur_mask: 0,
            sidechain_is_acidic_mask: 0,
            present_mask: 0,
            locked_alt_loc: b' ',
            locked_alt_occ_q: 0,
            backbone_nonblank_mask: 0,
            chi_nonblank_mask: 0,
            sidechain_nonblank_mask: 0,
            ca_b_factor: 0.0,
            seq_origin,
            res_seq,
            ins_code,
            auth_res_seq,
            auth_ins_code,
            residue,
        }
    }

    #[inline]
    pub(super) fn record_auth_seq_coord(&mut self, auth_res_seq: Option<i32>, auth_ins_code: u8) {
        if self.auth_res_seq.is_none()
            && let Some(seq) = auth_res_seq
        {
            self.auth_res_seq = Some(seq);
            self.auth_ins_code = auth_ins_code;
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

    /// Evaluates per-residue `altLoc` conformer compatibility under the strict total-order key
    /// `(occ_q, is_preferred_primary, Reverse(alt_loc))`, upgrading conformers atomically
    /// (including `self.residue` for microheterogeneity sites) while retaining shared blank `' '`
    /// atoms (`INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`, `INV-S1B-7`).
    #[inline]
    fn accept_or_upgrade_alt_loc(
        &mut self,
        alt_loc: u8,
        occ_q: u16,
        residue_opt: Option<Residue>,
    ) -> bool {
        if alt_loc == b' ' {
            return true;
        }
        if self.locked_alt_loc == b' ' {
            self.locked_alt_loc = alt_loc;
            self.locked_alt_occ_q = occ_q;
            if let Some(res) = residue_opt {
                self.residue = res;
            }
            return true;
        }
        if self.locked_alt_loc == alt_loc {
            if occ_q > self.locked_alt_occ_q {
                self.locked_alt_occ_q = occ_q;
            }
            return true;
        }
        if should_upgrade_alt_loc(self.locked_alt_loc, self.locked_alt_occ_q, alt_loc, occ_q) {
            self.present_mask &= !self.backbone_nonblank_mask;
            if (self.backbone_nonblank_mask & BackboneAtomSlot::Ca.bit()) != 0 {
                self.ca_b_factor = 0.0;
            }
            self.backbone_nonblank_mask = 0;
            self.chi_present_mask &= !self.chi_nonblank_mask;
            self.chi_nonblank_mask = 0;
            if self.sidechain_nonblank_mask != 0 {
                let mut dst = 0usize;
                let mut new_sulfur_mask = 0u8;
                let mut new_acidic_mask = 0u8;
                for src in 0..usize::from(self.sidechain_count) {
                    if (self.sidechain_nonblank_mask & (1u8 << src)) == 0 {
                        self.sidechain_coords[dst] = self.sidechain_coords[src];
                        if (self.sidechain_is_sulfur_mask & (1u8 << src)) != 0 {
                            new_sulfur_mask |= 1u8 << dst;
                        }
                        if (self.sidechain_is_acidic_mask & (1u8 << src)) != 0 {
                            new_acidic_mask |= 1u8 << dst;
                        }
                        dst += 1;
                    }
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "dst <= sidechain_count <= 8 fits in u8"
                )]
                {
                    self.sidechain_count = dst as u8;
                }
                self.sidechain_is_sulfur_mask = new_sulfur_mask;
                self.sidechain_is_acidic_mask = new_acidic_mask;
                self.sidechain_nonblank_mask = 0;
            }
            self.locked_alt_loc = alt_loc;
            self.locked_alt_occ_q = occ_q;
            if let Some(res) = residue_opt {
                self.residue = res;
            }
            return true;
        }
        false
    }

    #[inline]
    #[must_use]
    pub(super) fn will_accept_backbone_slot(
        &self,
        alt_loc: u8,
        occ_q: u16,
        slot: BackboneAtomSlot,
    ) -> bool {
        let bit = slot.bit();
        if alt_loc == b' ' || self.locked_alt_loc == b' ' || self.locked_alt_loc == alt_loc {
            return (self.present_mask & bit) == 0;
        }
        if should_upgrade_alt_loc(self.locked_alt_loc, self.locked_alt_occ_q, alt_loc, occ_q) {
            return ((self.present_mask & !self.backbone_nonblank_mask) & bit) == 0;
        }
        false
    }

    #[inline]
    pub fn record_atom(&mut self, slot: BackboneAtomSlot, xyz: [f32; 3], b_factor: f32) {
        self.record_atom_with_alt_occ_res(b' ', 0, None, slot, xyz, b_factor);
    }

    #[inline]
    pub fn record_atom_with_alt(
        &mut self,
        alt_loc: u8,
        slot: BackboneAtomSlot,
        xyz: [f32; 3],
        b_factor: f32,
    ) {
        self.record_atom_with_alt_occ_res(alt_loc, 0, None, slot, xyz, b_factor);
    }

    #[inline]
    pub(super) fn record_atom_with_alt_occ_res(
        &mut self,
        alt_loc: u8,
        occ_q: u16,
        residue: Option<Residue>,
        slot: BackboneAtomSlot,
        xyz: [f32; 3],
        b_factor: f32,
    ) {
        if !self.accept_or_upgrade_alt_loc(alt_loc, occ_q, residue) {
            return;
        }
        let bit = slot.bit();
        // Keep the first compatible occurrence (e.g. "O" over "OXT"), ensuring CA B-factor / pLDDT
        // extraction is invariant to atom row order while upgrading conformers deterministically.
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
        self.record_chi_atom_with_alt_occ_res(b' ', 0, None, slot, xyz);
    }

    #[inline]
    pub fn record_chi_atom_with_alt(&mut self, alt_loc: u8, slot: ChiAtomSlot, xyz: [f32; 3]) {
        self.record_chi_atom_with_alt_occ_res(alt_loc, 0, None, slot, xyz);
    }

    #[inline]
    pub(super) fn record_chi_atom_with_alt_occ_res(
        &mut self,
        alt_loc: u8,
        occ_q: u16,
        residue: Option<Residue>,
        slot: ChiAtomSlot,
        xyz: [f32; 3],
    ) {
        if !self.accept_or_upgrade_alt_loc(alt_loc, occ_q, residue) {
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
        self.record_sidechain_atom_with_alt_occ_res(b' ', 0, None, xyz, false);
    }

    #[inline]
    pub fn record_sidechain_atom_with_alt(&mut self, alt_loc: u8, xyz: [f32; 3]) {
        self.record_sidechain_atom_with_alt_occ_res(alt_loc, 0, None, xyz, false);
    }

    #[inline]
    pub fn record_sidechain_atom_with_alt_and_sulfur(
        &mut self,
        alt_loc: u8,
        xyz: [f32; 3],
        is_sulfur: bool,
    ) {
        self.record_sidechain_atom_with_alt_occ_res(alt_loc, 0, None, xyz, is_sulfur);
    }

    #[inline]
    pub(super) fn record_sidechain_atom_with_alt_occ_res(
        &mut self,
        alt_loc: u8,
        occ_q: u16,
        residue: Option<Residue>,
        xyz: [f32; 3],
        is_sulfur: bool,
    ) {
        let flags = if is_sulfur {
            SidechainDonorFlags::SULFUR
        } else {
            SidechainDonorFlags::NONE
        };
        self.record_sidechain_atom_with_flags(alt_loc, occ_q, residue, xyz, flags);
    }

    #[inline]
    pub(super) fn record_sidechain_atom_with_flags(
        &mut self,
        alt_loc: u8,
        occ_q: u16,
        residue: Option<Residue>,
        xyz: [f32; 3],
        donor_flags: SidechainDonorFlags,
    ) {
        if !self.accept_or_upgrade_alt_loc(alt_loc, occ_q, residue) {
            return;
        }
        let idx = self.sidechain_count as usize;
        if idx < self.sidechain_coords.len() {
            self.sidechain_coords[idx] = xyz;
            if alt_loc != b' ' {
                self.sidechain_nonblank_mask |= 1u8 << idx;
            }
            if donor_flags.is_sulfur() {
                self.sidechain_is_sulfur_mask |= 1u8 << idx;
            }
            if donor_flags.is_acidic_modified() {
                self.sidechain_is_acidic_mask |= 1u8 << idx;
            }
            self.sidechain_count += 1;
        }
    }

    /// Computes canonical IUPAC sidechain `chi_1..chi_4` dihedral angles (in radians) from the
    /// accumulated heavy atoms `(N, CA, CB, X_gamma, X_delta, X_epsilon, X_zeta)`, marking absent
    /// sidechain dihedrals as `f32::NAN` so [`crate::nerf::AnchoredTorsionFrame::from_cartesian_with_gaps_and_anchors`]
    /// encodes them out-of-band as [`crate::nerf::QuantizedAngle::UNMODELED`] without colliding
    /// with the canonical `+60.000 deg` `gauche+` rotamer well (`INV-LANE1-CHI-MASK-1`).
    #[inline]
    #[must_use]
    pub fn finalize_chi_radians(&self, bb: &BackboneResidueAtoms) -> [f32; 4] {
        let mut chis = [f32::NAN; 4];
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
