//! Streaming `PDB` & `mmCIF` (`.cif`) Coordinate Parser (`pvault_3d::pdb_ingest`).
//!
//! Architecture & Invariants:
//! - Zero-AST streaming coordinate extraction via stack-allocated [`ResidueAtomAccumulator`] and
//!   closed [`BackboneAtomSlot`] ADTs.
//! - Niche-optimized [`AlphaFoldFragmentId`] (`NonZeroU16`) ensuring only `F1` claims the bare
//!   canonical `UniProt` accession (`P0A6F5`) and secondary `UniProt` entry code (`CH60_ECOLI`),
//!   while `F2+` fragments use fragment-qualified identifiers (`P0A6F5-F2`).
//! - Multi-model (`MODEL 1..M`) grouping for NMR ensembles and provenance-attributed `.pdb` export.

mod accumulator;
mod ascii;
pub mod assembly;
mod chain_builder;
mod entity_meta;
pub mod mmcif;
pub mod pdb;
mod quality;

#[cfg(test)]
mod tests;

pub use crate::export::{
    ExportTempFactorTrack, MmcifTemplateExportSpec, PdbExportSpec, format_mmcif_template,
    format_pdb_with_provenance,
};
pub use crate::pdb_residues::{
    parse_three_letter_residue, parse_three_letter_residue_bytes, residue_to_three_letter,
};
pub use accumulator::{
    BackboneAtomSlot, ChiAtomSlot, HetatmDonorKind, HetatmHeavyAtom, ResidueAtomAccumulator,
    SeqIdOrigin, hash_hetatm_instance_key, is_coordinating_sidechain_atom_bytes,
    is_hydrogen_atom_bytes, is_primary_hetatm_alt_loc, is_sulfur_sidechain_atom_bytes,
};
pub use assembly::{
    ExpandedOperExpression, ParsedAssemblyGenRule, ParsedAssemblyOper, ParsedChainAssembly1Info,
    Se3Transform, compute_ca_bounding_sphere, expand_oper_expression, fit_rigid_se3_kabsch,
};
pub use entity_meta::{AlphaFoldFragmentId, parse_alphafold_identifier};
pub use mmcif::*;
pub use pdb::*;
pub use quality::{
    QuantizedChainQuality, quantize_chain_quality, recompute_quality_scalars_from_slice,
};

use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, PolymerGapRun};
use crate::state3di::extract_3di_sequence_with_gaps;
use pvault_core::types::{
    CofactorCode, ExperimentalResolution, P3dLigandContactInput, RawRefSeqSegment, Residue,
    State3Di, StructureReleaseDate, StructureSource, TaxId, decode_modality_scalar_quality,
};
pub use pvault_core::types::{
    LigandContactEntry, P3dLigandContactInput as ParsedLigandContact, RawLigandChemistryDesc,
};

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
    /// Optional authentic initial public release date (`1970-01-02..=2149-06-06`; `None` when
    /// absent or unparseable, `INV-P3D-RELEASE-DATE-PRECEDENCE-3`).
    pub release_date: Option<StructureReleaseDate>,
    /// Conformational models (`models[0]` = `State 0` reference, `models[1..]` = `States 1..M` variants).
    pub models: Vec<ParsedConformationModel>,
    /// Sorted, deduplicated `CofactorCode`s with `>= 1` heavy atom within `<= 4.5 Å` of `MODEL 1`.
    pub bound_cofactors: Vec<CofactorCode>,
    /// Sorted, deduplicated 0-based `MODEL 1` residue indices within `<= 4.5 Å` of any bound cofactor.
    pub cofactor_contact_positions: Vec<u16>,
    /// Per-ligand contact & heavy-atom donor chemistry entries (`PV3DCOF2`, sorted strictly
    /// ascending by `CofactorCode`, 0-based `ModelAtomIdx0` contact positions).
    pub ligand_contacts: Vec<P3dLigandContactInput>,
    /// Canonical full polymer residue count from `_entity_poly.pdbx_seq_one_letter_code_can` / `SEQRES` (`0` when absent).
    pub full_chain_len: u32,
    /// Verified crystallized construct `SEQRES` full length paired atomically with `seqres_n_lead`
    /// (`0` whenever `SEQRES` alignment is absent, ambiguous, or overflows `u16::MAX`).
    pub seqres_full_len: u16,
    /// Exact unmodeled N-terminal `SEQRES` residue count before atom `0` (`0` when absent or ambiguous).
    pub seqres_n_lead: u16,
    /// Biological Assembly 1 symmetry operators, entity stoichiometry, and `label_asym_id` metadata (`PV3DASM1`).
    pub assembly1: ParsedChainAssembly1Info,
    /// Piecewise-affine `UniProt` reference segments for chimeric multi-segment chains (`PV3DREF1`;
    /// empty for single-accession monotonic chains and unmapped chains).
    pub ref_segments: Vec<RawRefSeqSegment>,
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
