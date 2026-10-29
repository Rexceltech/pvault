//! Streaming `PDB` & `mmCIF` (`.cif`) Coordinate Parser and Provenance-Stamped `.pdb` Exporter
//! (`pvault_3d::pdb_ingest`).
//!
//! Architecture & Invariants:
//! - Zero-AST streaming coordinate extraction via stack-allocated [`ResidueAtomAccumulator`] and
//!   closed [`BackboneAtomSlot`] ADTs.
//! - Niche-optimized [`AlphaFoldFragmentId`] (`NonZeroU16`) ensuring only `F1` claims the bare
//!   canonical `UniProt` accession (`P0A6F5`) and secondary `UniProt` entry code (`CH60_ECOLI`),
//!   while `F2+` fragments use fragment-qualified identifiers (`P0A6F5-F2`).
//! - Multi-model (`MODEL 1..M`) grouping for NMR ensembles and provenance-attributed `.pdb` export.

pub mod export;
pub mod mmcif;
pub mod pdb;

pub use export::*;
pub use mmcif::*;
pub use pdb::*;

use crate::nerf::{
    BOND_ANGLE_CA_C_O, BOND_ANGLE_N_C_CA_CB, BOND_LEN_C_O, BOND_LEN_CA_CB, BackboneResidueAtoms,
    DIHEDRAL_N_C_CA_CB, NerfBondGeometry, dihedral_angle, nerf_place_atom_with_sincos,
};
use core::num::NonZeroU16;
use pvault_core::types::{ExperimentalResolution, Residue, StructureSource, TaxId};
use std::fmt::Write as _;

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
    pub fn from_atom_name(name: &str) -> Option<Self> {
        match name.trim() {
            "N" => Some(Self::N),
            "CA" => Some(Self::Ca),
            "C" => Some(Self::C),
            "O" | "OXT" => Some(Self::O),
            "CB" => Some(Self::Cb),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Stack-allocated per-residue heavy-atom accumulator (`zero heap allocations` per atom row).
#[derive(Copy, Clone, Debug)]
pub struct ResidueAtomAccumulator {
    pub coords: [[f32; 3]; 5],
    pub present_mask: u8,
    pub b_factor_sum: f32,
    pub b_factor_count: u8,
    pub res_seq: i32,
    pub ins_code: u8,
    pub residue: Residue,
}

impl ResidueAtomAccumulator {
    #[inline]
    #[must_use]
    pub const fn new(res_seq: i32, ins_code: u8, residue: Residue) -> Self {
        Self {
            coords: [[0.0; 3]; 5],
            present_mask: 0,
            b_factor_sum: 0.0,
            b_factor_count: 0,
            res_seq,
            ins_code,
            residue,
        }
    }

    #[inline]
    pub fn record_atom(&mut self, slot: BackboneAtomSlot, xyz: [f32; 3], b_factor: f32) {
        let bit = slot.bit();
        // Keep the first occurrence (e.g. "O" over "OXT" or primary altloc 'A')
        if (self.present_mask & bit) == 0 {
            self.coords[slot as usize] = xyz;
            self.present_mask |= bit;
        }
        if slot == BackboneAtomSlot::Ca || self.b_factor_count == 0 {
            self.b_factor_sum += b_factor;
            self.b_factor_count = self.b_factor_count.saturating_add(1);
        }
    }

    #[inline]
    #[must_use]
    pub const fn has_mandatory_triad(&self) -> bool {
        (self.present_mask & BackboneAtomSlot::MANDATORY_TRIAD_MASK)
            == BackboneAtomSlot::MANDATORY_TRIAD_MASK
    }

    #[inline]
    #[must_use]
    pub fn mean_b_factor(&self) -> f32 {
        if self.b_factor_count == 0 {
            0.0
        } else {
            self.b_factor_sum / f32::from(self.b_factor_count)
        }
    }

    /// Finalizes `(BackboneResidueAtoms, mean_b_factor)`, analytically reconstructing missing `O`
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
        } else {
            let geom_ca_cb = NerfBondGeometry::from_bond(BOND_LEN_CA_CB, BOND_ANGLE_N_C_CA_CB);
            let (cb_sin, cb_cos) = DIHEDRAL_N_C_CA_CB.sin_cos();
            nerf_place_atom_with_sincos(n, c, ca, geom_ca_cb, cb_sin, cb_cos)
        };

        Some((
            BackboneResidueAtoms { n, ca, c, o, cb },
            self.mean_b_factor(),
        ))
    }
}

/// Single conformational model (`MODEL 1..M`) extracted for a polypeptide chain.
#[derive(Clone, Debug)]
pub struct ParsedConformationModel {
    pub model_num: u16,
    pub residues: Vec<Residue>,
    pub atoms: Vec<BackboneResidueAtoms>,
    pub mean_plddt: u8,
    pub span_start_1based: u16,
}

/// Complete domain record for a polypeptide chain parsed from a `.cif` or `.pdb` structure.
#[derive(Clone, Debug)]
pub struct ParsedStructureChain {
    /// Primary lookup accession (e.g. `"P0A6F5"` for `AF-P0A6F5-F1`, `"P0A6F5-F2"` for `F2`, or `"1UBQ_A"`).
    pub primary_accession: String,
    /// Optional secondary `UniProt` entry code (e.g. `"CH60_ECOLI"` from `_ma_target_ref_db_details.db_code` or `DBREF`).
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
}

/// Converts a 3-letter IUPAC amino acid code (`"ALA"`, `"MSE"`, `"SEC"`, ...) to [`Residue`].
#[inline]
#[must_use]
pub fn parse_three_letter_residue(comp_id: &str) -> Option<Residue> {
    match comp_id.trim().to_ascii_uppercase().as_str() {
        "ALA" => Some(Residue::A),
        "CYS" | "CSO" | "CSD" | "CME" | "CSS" => Some(Residue::C),
        "ASP" | "IAS" => Some(Residue::D),
        "GLU" | "PCA" | "CGU" => Some(Residue::E),
        "PHE" => Some(Residue::F),
        "GLY" => Some(Residue::G),
        "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" => Some(Residue::H),
        "ILE" => Some(Residue::I),
        "LYS" | "MLY" | "KCX" | "LLP" => Some(Residue::K),
        "LEU" => Some(Residue::L),
        "MET" | "MSE" | "FME" => Some(Residue::M),
        "ASN" => Some(Residue::N),
        "PYL" => Some(Residue::O),
        "PRO" | "HYP" => Some(Residue::P),
        "GLN" => Some(Residue::Q),
        "ARG" => Some(Residue::R),
        "SER" | "SEP" => Some(Residue::S),
        "THR" | "TPO" => Some(Residue::T),
        "SEC" => Some(Residue::U),
        "VAL" => Some(Residue::V),
        "TRP" => Some(Residue::W),
        "TYR" | "PTR" | "TYS" => Some(Residue::Y),
        "ASX" => Some(Residue::B),
        "GLX" => Some(Residue::Z),
        "XLE" => Some(Residue::J),
        "UNK" | "XAA" => Some(Residue::X),
        _ => None,
    }
}

/// Converts a [`Residue`] back to its canonical 3-letter PDB residue name.
#[inline]
#[must_use]
pub const fn residue_to_three_letter(res: Residue) -> &'static str {
    match res {
        Residue::A => "ALA",
        Residue::C => "CYS",
        Residue::D => "ASP",
        Residue::E => "GLU",
        Residue::F => "PHE",
        Residue::G => "GLY",
        Residue::H => "HIS",
        Residue::I => "ILE",
        Residue::K => "LYS",
        Residue::L => "LEU",
        Residue::M => "MET",
        Residue::N => "ASN",
        Residue::O => "PYL",
        Residue::P => "PRO",
        Residue::Q => "GLN",
        Residue::R => "ARG",
        Residue::S => "SER",
        Residue::T => "THR",
        Residue::U => "SEC",
        Residue::V => "VAL",
        Residue::W => "TRP",
        Residue::Y => "TYR",
        Residue::B => "ASX",
        Residue::Z => "GLX",
        Residue::J => "XLE",
        Residue::X => "UNK",
    }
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

#[inline]
pub(super) fn is_primary_altloc(altloc: &str) -> bool {
    let bytes = altloc.trim().as_bytes();
    bytes.is_empty() || matches!(bytes[0], b'.' | b'?' | b'A' | b'a' | b'1')
}

#[derive(Default)]
pub(super) struct ExtractedStructureMeta {
    pub(super) entry_id: String,
    pub(super) db_accession: String,
    pub(super) db_code: String,
    pub(super) gene_name: String,
    pub(super) organism_scientific: String,
    pub(super) title: String,
    pub(super) tax_id: Option<TaxId>,
    pub(super) source: Option<StructureSource>,
    pub(super) resolution: Option<ExperimentalResolution>,
    pub(super) global_plddt: Option<f32>,
    pub(super) align_begin_1based: Option<u16>,
}

impl ExtractedStructureMeta {
    pub(super) fn resolve_identifiers(
        &self,
        file_name_hint: Option<&str>,
        chain_label: &str,
        num_chains: usize,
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
            StructureSource::Af3OrBoltz2
        } else {
            StructureSource::Experimental
        });

        if let Some((af_acc, frag_id)) = af_from_entry {
            let base_acc = if self.db_accession.is_empty() {
                af_acc
            } else {
                self.db_accession.as_str()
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

        let base_stem = if !self.db_accession.is_empty() && num_chains == 1 {
            self.db_accession.clone()
        } else if !self.entry_id.is_empty() {
            if num_chains > 1 && !chain_label.is_empty() {
                format!("{}_{chain_label}", self.entry_id)
            } else {
                self.entry_id.clone()
            }
        } else if let Some(hint) = file_name_hint {
            let file_base = hint.rsplit('/').next().unwrap_or(hint);
            let stem = file_base
                .strip_suffix(".gz")
                .unwrap_or(file_base)
                .strip_suffix(".cif")
                .or_else(|| {
                    file_base
                        .strip_suffix(".gz")
                        .unwrap_or(file_base)
                        .strip_suffix(".mmcif")
                })
                .or_else(|| {
                    file_base
                        .strip_suffix(".gz")
                        .unwrap_or(file_base)
                        .strip_suffix(".pdb")
                })
                .or_else(|| {
                    file_base
                        .strip_suffix(".gz")
                        .unwrap_or(file_base)
                        .strip_suffix(".ent")
                })
                .unwrap_or(file_base);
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
            if !self.db_code.is_empty() && !self.db_code.eq_ignore_ascii_case(&base_stem) {
                Some(
                    if num_chains > 1 && !chain_label.is_empty() && !self.db_code.contains('.') {
                        format!("{}_{chain_label}", self.db_code)
                    } else {
                        self.db_code.clone()
                    },
                )
            } else if !self.db_accession.is_empty()
                && !self.db_accession.eq_ignore_ascii_case(&base_stem)
            {
                Some(self.db_accession.clone())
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
    pub(super) accumulators: Vec<ResidueAtomAccumulator>,
}

impl ChainModelBuilder {
    #[inline]
    pub(super) fn push_atom(
        &mut self,
        res_seq: i32,
        ins_code: u8,
        residue: Residue,
        slot: BackboneAtomSlot,
        xyz: [f32; 3],
        b_factor: f32,
    ) {
        if let Some(last) = self.accumulators.last_mut()
            && last.res_seq == res_seq
            && last.ins_code == ins_code
        {
            last.record_atom(slot, xyz, b_factor);
            return;
        }
        let mut acc = ResidueAtomAccumulator::new(res_seq, ins_code, residue);
        acc.record_atom(slot, xyz, b_factor);
        self.accumulators.push(acc);
    }

    pub(super) fn finalize_model(
        self,
        global_plddt_override: Option<f32>,
        align_begin_override: Option<u16>,
    ) -> Option<(String, ParsedConformationModel)> {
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
        let mut b_sum = 0.0f64;

        for (pos, &idx) in valid_indices.iter().enumerate() {
            let acc = &self.accumulators[idx];
            let next_n = valid_indices
                .get(pos + 1)
                .map(|&next_idx| self.accumulators[next_idx].coords[BackboneAtomSlot::N as usize]);
            let (bb_atoms, mean_b) = acc.finalize(next_n)?;
            residues.push(acc.residue);
            atoms.push(bb_atoms);
            b_sum += f64::from(mean_b);
        }

        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "Residue count is bounded and mean B-factor/pLDDT is clamped to [0, 100]"
        )]
        let mean_b_factor = (b_sum / (residues.len() as f64)) as f32;
        let plddt_f32 = global_plddt_override.unwrap_or(mean_b_factor);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Explicitly clamped to [0.0, 100.0] before u8 cast"
        )]
        let mean_plddt = plddt_f32.round().clamp(0.0, 100.0) as u8;

        let first_res_seq = self.accumulators[valid_indices[0]].res_seq;
        let span_start_1based = align_begin_override
            .unwrap_or_else(|| u16::try_from(first_res_seq.max(1)).unwrap_or(1));

        Some((
            self.chain_label,
            ParsedConformationModel {
                model_num: self.model_num,
                residues,
                atoms,
                mean_plddt,
                span_start_1based,
            },
        ))
    }
}

/// Parsed single backbone atom record streamed from PDB or mmCIF input.
#[derive(Copy, Clone, Debug)]
pub(super) struct ParsedBackboneAtom {
    pub(super) res_seq: i32,
    pub(super) ins_code: u8,
    pub(super) residue: Residue,
    pub(super) slot: BackboneAtomSlot,
    pub(super) xyz: [f32; 3],
    pub(super) b_factor: f32,
}

#[inline]
pub(super) fn push_builder_atom(
    builders: &mut Vec<ChainModelBuilder>,
    chain_str: &str,
    model_num: u16,
    atom: ParsedBackboneAtom,
) {
    if let Some(last_b) = builders.last_mut()
        && last_b.chain_label == chain_str
        && last_b.model_num == model_num
    {
        last_b.push_atom(
            atom.res_seq,
            atom.ins_code,
            atom.residue,
            atom.slot,
            atom.xyz,
            atom.b_factor,
        );
    } else if let Some(existing) = builders
        .iter_mut()
        .find(|b| b.chain_label == chain_str && b.model_num == model_num)
    {
        existing.push_atom(
            atom.res_seq,
            atom.ins_code,
            atom.residue,
            atom.slot,
            atom.xyz,
            atom.b_factor,
        );
    } else {
        let mut b = ChainModelBuilder {
            chain_label: chain_str.to_owned(),
            model_num,
            accumulators: Vec::with_capacity(256),
        };
        b.push_atom(
            atom.res_seq,
            atom.ins_code,
            atom.residue,
            atom.slot,
            atom.xyz,
            atom.b_factor,
        );
        builders.push(b);
    }
}

pub(super) fn group_builders_into_chains(
    builders: Vec<ChainModelBuilder>,
    meta: &ExtractedStructureMeta,
    file_name_hint: Option<&str>,
) -> Vec<ParsedStructureChain> {
    let mut models_by_chain: Vec<(String, Vec<ParsedConformationModel>)> = Vec::new();
    for builder in builders {
        let Some((chain_label, model)) =
            builder.finalize_model(meta.global_plddt, meta.align_begin_1based)
        else {
            continue;
        };
        if let Some((_lbl, models)) = models_by_chain
            .iter_mut()
            .find(|(lbl, _)| lbl == &chain_label)
        {
            // Only attach MODEL 2..M if residue count and sequence match MODEL 1
            if models[0].residues == model.residues {
                models.push(model);
            }
        } else {
            models_by_chain.push((chain_label, vec![model]));
        }
    }

    let num_chains = models_by_chain.len();
    let description = meta.format_description();
    let mut out = Vec::with_capacity(num_chains);
    for (chain_label, models) in models_by_chain {
        let (primary_accession, secondary_entry_code, fragment_id, source) =
            meta.resolve_identifiers(file_name_hint, &chain_label, num_chains);
        out.push(ParsedStructureChain {
            primary_accession,
            secondary_entry_code,
            fragment_id,
            chain_label,
            description: description.clone(),
            tax_id: meta.tax_id,
            source,
            resolution: meta.resolution,
            models,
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
        assert_eq!(c.source, StructureSource::Af3OrBoltz2);
        assert_eq!(c.models.len(), 1);
        assert_eq!(
            c.models[0].residues,
            vec![Residue::M, Residue::A, Residue::S]
        );
        assert_eq!(c.models[0].mean_plddt, 93);

        let frame =
            AnchoredTorsionFrame::from_cartesian(&c.models[0].residues, &c.models[0].atoms, None)
                .unwrap();
        let pdb_text = format_pdb_with_provenance(&PdbExportSpec {
            accession: &c.primary_accession,
            description: &c.description,
            residues: &c.models[0].residues,
            frame: &frame,
            span_start_1based: 1,
            mean_plddt: c.models[0].mean_plddt,
            provenance: None,
        })
        .unwrap();
        assert!(pdb_text.contains("REMARK 800"));

        let reparsed = parse_pdb_bytes(pdb_text.as_bytes(), Some("P0A6F5.pdb")).unwrap();
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].models[0].residues, c.models[0].residues);
        let rmsd = compute_backbone_rmsd(&c.models[0].atoms, &reparsed[0].models[0].atoms);
        assert!(
            rmsd < 0.08,
            "Expected PDB export roundtrip RMSD < 0.08 Å, got {rmsd:.4} Å"
        );
    }
}
