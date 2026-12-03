//! Provenance-Stamped All-Atom `.pdb`, Unified `.cif`/`.pdb` Structure Export, & `ColabFold`
//! Template `.cif` (`mmCIF`) Exporters (`pvault_3d::export`).

mod mmcif_writer;
mod pdb_writer;
mod reconstruct;

#[cfg(test)]
mod tests;

pub use crate::pdb_residues::{
    decode_hybrid36_i32, encode_hybrid36_i32_4, encode_hybrid36_u32_5, residue_to_three_letter,
};
pub use mmcif_writer::{
    DEFAULT_MMCIF_REVISION_DATE, MmcifTemplateMetadata, format_mmcif_template,
    format_mmcif_template_with_metadata, format_multichain_mmcif_template,
    format_multichain_mmcif_template_with_metadata,
};
pub use pdb_writer::format_pdb_with_provenance;

use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use mmcif_writer::format_mmcif_export_lines;
use pdb_writer::format_pdb_export_lines;
use pvault_core::types::{DatasetProvenance, Residue, dequantize_experimental_bfactor_half};
use reconstruct::collect_export_residues;
use std::fmt::Write as _;

/// Modality-pure per-residue temperature-factor / confidence track for `.pdb` and `.cif` exports
/// (`RM-120`, `INV-P3D-PER-RESIDUE-CONFIDENCE`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub enum ExportTempFactorTrack<'a> {
    /// Unannotated structure (e.g. Solution NMR ensemble or coordinate-only model) — emits `0.00`.
    #[default]
    Unannotated,
    /// Predicted structure (`AlphaFold`, `ESMFold`, `ModelArchive`) — emits per-residue `pLDDT` (`0.00..=100.00`).
    PredictedPlddt {
        per_residue: &'a [u8],
        fallback_mean: Option<u8>,
    },
    /// Experimental structure (`wwPDB` X-ray / Cryo-EM) — emits per-residue $B$-factor in $\text{\AA}^2$
    /// (`0.5 * f32::from(q)` when `q >= 1`, or `0.00` when `q == 0` zero-occupancy/unrefined).
    ExperimentalHalfBFactor {
        per_residue: &'a [u8],
        fallback_mean_ang_sq: Option<f32>,
    },
    /// Explicit pre-decoded `f32` temperature-factor / confidence values (e.g. from WASM UI scene).
    ExplicitValues(&'a [f32]),
}

impl<'a> ExportTempFactorTrack<'a> {
    /// Constructs a modality-pure export track directly from an [`AnchoredTorsionFrame`] and
    /// optional chain-level summary scalars.
    #[inline]
    #[must_use]
    pub fn from_frame_and_scalars(
        frame: &'a AnchoredTorsionFrame,
        is_experimental: bool,
        mean_plddt: Option<u8>,
        mean_b_factor: Option<f32>,
    ) -> Self {
        if is_experimental {
            if frame.quality_q.is_empty() && mean_b_factor.is_none() {
                Self::Unannotated
            } else {
                Self::ExperimentalHalfBFactor {
                    per_residue: &frame.quality_q,
                    fallback_mean_ang_sq: mean_b_factor,
                }
            }
        } else if frame.quality_q.is_empty() && mean_plddt.is_none() {
            Self::Unannotated
        } else {
            Self::PredictedPlddt {
                per_residue: &frame.quality_q,
                fallback_mean: mean_plddt,
            }
        }
    }

    /// Evaluates the exported temperature factor / `pLDDT` value at 0-based residue index `idx`.
    #[inline]
    #[must_use]
    pub fn value_at(self, idx: usize) -> f32 {
        match self {
            Self::Unannotated => 0.0,
            Self::PredictedPlddt {
                per_residue,
                fallback_mean,
            } => {
                if per_residue.is_empty() {
                    fallback_mean.filter(|&m| m <= 100).map_or(0.0, f32::from)
                } else {
                    per_residue
                        .get(idx)
                        .copied()
                        .filter(|&q| q <= 100)
                        .map_or(0.0, f32::from)
                }
            }
            Self::ExperimentalHalfBFactor {
                per_residue,
                fallback_mean_ang_sq,
            } => {
                if per_residue.is_empty() {
                    fallback_mean_ang_sq
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(0.0)
                } else {
                    per_residue
                        .get(idx)
                        .copied()
                        .and_then(dequantize_experimental_bfactor_half)
                        .unwrap_or(0.0)
                }
            }
            Self::ExplicitValues(vals) => vals
                .get(idx)
                .copied()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(0.0),
        }
    }
}

/// Sanitizes a title or metadata string so it cannot break STAR/mmCIF single-quoted tokens or
/// 80-column PDB `TITLE` / `REMARK` records.
#[must_use]
pub fn sanitize_structure_header_text(raw: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    let mut prev_space = true;
    for ch in raw.chars() {
        let mapped = if matches!(ch, '\r' | '\n' | '\t' | '\'' | '"') || ch.is_whitespace() {
            ' '
        } else {
            ch
        };
        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    let trimmed = out.trim();
    trimmed.chars().take(max_len).collect()
}

/// Sanitizes an identifier into an alphanumeric STAR `data_<ENTRY_ID>` / `_entry.id` code.
#[must_use]
pub fn sanitize_mmcif_entry_id(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(24));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            cleaned.push(ch.to_ascii_uppercase());
        } else {
            cleaned.push('_');
        }
    }
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "PVAULT_3D".to_owned()
    } else {
        trimmed.chars().take(24).collect()
    }
}

pub(super) fn sanitize_chain_code(raw: &str, max_chars: usize) -> String {
    let cleaned: String = raw
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(max_chars)
        .collect();
    if cleaned.is_empty() {
        "A".to_owned()
    } else {
        cleaned
    }
}

/// Cohesive specification for exporting an explicit all-atom `.pdb` file with Section 0 provenance
/// attribution.
#[derive(Copy, Clone, Debug)]
pub struct PdbExportSpec<'a> {
    pub accession: &'a str,
    pub description: &'a str,
    pub residues: &'a [Residue],
    pub frame: &'a AnchoredTorsionFrame,
    pub span_start_1based: u16,
    pub temp_factors: ExportTempFactorTrack<'a>,
    pub provenance: Option<&'a DatasetProvenance>,
}

/// Output format discriminator for [`format_structure_export`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ExportFormat {
    #[default]
    Mmcif,
    Pdb,
}

/// Atom scope discriminator for [`format_structure_export`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ExportAtomScope {
    /// Full canonical IUPAC heavy sidechains (`N, CA, C, O, CB` + heavy sidechain atoms).
    #[default]
    AllAtom,
    /// Heavy mainchain + $C_\beta$ (`N, CA, C, O` + `CB` for non-Glycine).
    HeavyBackbone,
    /// $C_\alpha$-only trace (`CA` atom per residue).
    CaTrace,
}

/// Temperature-factor / quality scalar selector for [`format_structure_export`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ExportBFactorMode {
    /// Modality-native quality (`pLDDT` `0..=100` or experimental $B$-factor $\text{\AA}^2$).
    #[default]
    PlddtOrBFactor,
    /// Clade Shannon entropy $H$ (`0.00..=4.322` bits).
    ShannonEntropy,
    /// Per-residue structural `lDDT` (`0.00..=100.00`).
    Lddt,
}

impl ExportBFactorMode {
    #[inline]
    #[must_use]
    pub const fn pdb_tag(self) -> &'static str {
        match self {
            Self::PlddtOrBFactor => "PLDDT",
            Self::ShannonEntropy => "SHANNON_ENTROPY",
            Self::Lddt => "LDDT",
        }
    }

    #[inline]
    #[must_use]
    pub const fn mmcif_descriptor(self) -> &'static str {
        match self {
            Self::PlddtOrBFactor => "Per-Residue pLDDT / B-factor",
            Self::ShannonEntropy => "Clade Shannon Entropy H (bits)",
            Self::Lddt => "Per-Residue lDDT (0-100)",
        }
    }
}

/// Sequence threading mode for [`format_structure_export`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ExportSequenceMode {
    /// Native template / centroid sequence.
    #[default]
    Native,
    /// Aligned target construct sequence (skips `-`/`.` deletion gaps and threads mutations).
    ThreadedConstruct,
}

impl ExportSequenceMode {
    #[inline]
    #[must_use]
    pub const fn pdb_tag(self) -> &'static str {
        match self {
            Self::Native => "NATIVE",
            Self::ThreadedConstruct => "THREADED_CONSTRUCT",
        }
    }
}

/// Borrowed Section 0 provenance metadata for [`StructureExportSpec`].
#[derive(Copy, Clone, Debug, Default)]
pub struct ExportProvenanceInfo<'a> {
    pub source_name: &'a str,
    pub release_version: &'a str,
    pub source_url: &'a str,
    pub license_spdx: &'a str,
    pub attribution: &'a str,
    pub citation: &'a str,
    pub merkle_root_sha256: Option<&'a str>,
    pub biological_digest: Option<&'a str>,
}

/// Cohesive specification for unified `.cif` (`mmCIF`) and `.pdb` structure exports
/// (`INV-EXPORT-MODAL-ADT-1`, `INV-MMCIF-SPEC-3`, `INV-BFACTOR-METRIC-4`).
#[derive(Copy, Clone, Debug)]
pub struct StructureExportSpec<'a> {
    pub format: ExportFormat,
    pub atom_scope: ExportAtomScope,
    pub b_factor_mode: ExportBFactorMode,
    pub sequence_mode: ExportSequenceMode,
    pub start_1based: usize,
    pub end_1based: usize,
    pub include_provenance: bool,
    pub accession: &'a str,
    pub title: &'a str,
    pub chain_id: &'a str,
    pub coordinate_source: &'a str,
    pub domain_start_1based: u16,
    pub native_residues: &'a [Residue],
    pub backbone_atoms: &'a [BackboneResidueAtoms],
    pub chi_frame: Option<&'a AnchoredTorsionFrame>,
    pub temp_factors: ExportTempFactorTrack<'a>,
    pub shannon_entropies: Option<&'a [f32]>,
    pub per_residue_lddt: Option<&'a [f32]>,
    pub global_lddt: Option<f32>,
    pub target_aligned_ascii: Option<&'a [u8]>,
    pub target_label: Option<&'a str>,
    pub provenance: Option<ExportProvenanceInfo<'a>>,
}

/// Complete `.cif` or `.pdb` document plus bounded 40-line live preview.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructureExportOutput {
    pub content: String,
    pub preview_text: String,
    pub emitted_residue_count: usize,
    pub emitted_atom_count: usize,
    pub start_1based: usize,
    pub end_1based: usize,
    pub total_residues: usize,
}

/// Cohesive specification for exporting a domain-sliced `ColabFold` / `HHsearch` template `.cif` (`mmCIF`) file.
#[derive(Copy, Clone, Debug)]
pub struct MmcifTemplateExportSpec<'a> {
    pub template_id: &'a str,
    pub chain_id: &'a str,
    pub accession: &'a str,
    pub description: &'a str,
    pub residues: &'a [Residue],
    pub frame: &'a AnchoredTorsionFrame,
    pub span_start_1based: u16,
    pub temp_factors: ExportTempFactorTrack<'a>,
}

/// Cohesive specification for a single chain inside a multi-chain `mmCIF` template
/// (`INV-CF-QUATERNARY-EXP-5`, `INV-CF-CIF-FULL-POLYMER-SEQ-1`).
///
/// `residues` and `frame` hold the complete `.p3d` chain polymer (`0..full_len`) emitted in
/// `_entity_poly_seq.num` (`1..=full_len`), while `active_ranges` specifies 0-based chain-local
/// `[start..end)` intervals reconstructed into `_atom_site` (`_atom_site.label_seq_id = idx0 + 1`,
/// `_atom_site.auth_seq_id = span_start_1based + idx0`). When `active_ranges` is empty, the full
/// chain `[0..residues.len())` is reconstructed.
#[derive(Copy, Clone, Debug)]
pub struct MmcifChainSliceSpec<'a> {
    pub chain_id: &'a str,
    pub accession: &'a str,
    pub description: &'a str,
    pub residues: &'a [Residue],
    pub frame: &'a AnchoredTorsionFrame,
    pub span_start_1based: u16,
    pub temp_factors: ExportTempFactorTrack<'a>,
    pub active_ranges: &'a [core::ops::Range<usize>],
}

/// Generates a standards-compliant `.cif` (`mmCIF`) or 80-column `.pdb` document plus a bounded
/// 40-line live preview in a single pass.
#[must_use]
pub fn format_structure_export(spec: &StructureExportSpec<'_>) -> StructureExportOutput {
    let total_residues = spec.native_residues.len().min(spec.backbone_atoms.len());
    if total_residues == 0 {
        return StructureExportOutput {
            content: String::new(),
            preview_text: "Load a 3D protein structure to preview and export coordinates."
                .to_owned(),
            emitted_residue_count: 0,
            emitted_atom_count: 0,
            start_1based: 1,
            end_1based: 1,
            total_residues: 0,
        };
    }

    let raw_start = spec.start_1based.clamp(1, total_residues);
    let raw_end = spec.end_1based.clamp(1, total_residues);
    let (start_1based, end_1based) = if raw_start <= raw_end {
        (raw_start, raw_end)
    } else {
        (raw_end, raw_start)
    };

    let prepared = collect_export_residues(spec, start_1based, end_1based, total_residues);
    let emitted_residue_count = prepared.records.len();
    let (lines, emitted_atom_count) = match spec.format {
        ExportFormat::Mmcif => format_mmcif_export_lines(spec, &prepared, start_1based, end_1based),
        ExportFormat::Pdb => format_pdb_export_lines(spec, &prepared, start_1based, end_1based),
    };

    let max_preview_lines = 40usize;
    let mut preview_text = String::with_capacity(2048);
    for (idx, line) in lines.iter().take(max_preview_lines).enumerate() {
        if idx > 0 {
            preview_text.push('\n');
        }
        preview_text.push_str(line);
    }
    if lines.len() > max_preview_lines {
        let omitted = lines.len() - max_preview_lines;
        let _ = write!(
            preview_text,
            "\n# ... ({omitted} additional lines omitted in live preview; {emitted_atom_count} total atoms across {emitted_residue_count} residues)",
        );
    }

    let mut content = String::with_capacity(lines.len() * 82 + 8);
    for line in &lines {
        content.push_str(line);
        content.push('\n');
    }

    StructureExportOutput {
        content,
        preview_text,
        emitted_residue_count,
        emitted_atom_count,
        start_1based,
        end_1based,
        total_residues,
    }
}
