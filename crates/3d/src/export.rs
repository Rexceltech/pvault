//! Provenance-Stamped All-Atom `.pdb`, Unified `.cif`/`.pdb` Structure Export, & `ColabFold`
//! Template `.cif` (`mmCIF`) Exporters (`pvault_3d::export`).

use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist_sq};
use crate::sidechain::{
    PlacedHeavyAtom, ca_placed_heavy_atom, reconstruct_residue_heavy_atoms,
    reconstruct_residue_heavy_backbone,
};
use pvault_core::types::{DatasetProvenance, Residue, dequantize_experimental_bfactor_half};
use std::fmt::Write as _;

const BASE36_UPPER: &[u8; 36] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const BASE36_LOWER: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";

const HYBRID36_W4_DECIMAL_MAX: i32 = 9_999;
const HYBRID36_W4_UPPER_SPAN: i32 = 26 * 36 * 36 * 36; // 1,213,056
const HYBRID36_W4_UPPER_MAX: i32 = 10_000 + HYBRID36_W4_UPPER_SPAN - 1; // 1,223,055
const HYBRID36_W4_LOWER_MAX: i32 = HYBRID36_W4_UPPER_MAX + HYBRID36_W4_UPPER_SPAN; // 2,436,111
const HYBRID36_W4_BASE_OFFSET: u32 = 10 * 36 * 36 * 36; // 466,560

const HYBRID36_W5_DECIMAL_MAX: u32 = 99_999;
const HYBRID36_W5_UPPER_SPAN: u64 = 26 * 36 * 36 * 36 * 36; // 43,670,016
const HYBRID36_W5_UPPER_MAX: u64 = 100_000 + HYBRID36_W5_UPPER_SPAN - 1; // 43,770,015
const HYBRID36_W5_LOWER_MAX: u64 = HYBRID36_W5_UPPER_MAX + HYBRID36_W5_UPPER_SPAN; // 87,440,031
const HYBRID36_W5_BASE_OFFSET: u64 = 10 * 36 * 36 * 36 * 36; // 16,796,160

/// Maximum contiguous peptide $C - N$ bond squared distance (`6.25 Å²` = `2.50 Å`, well above
/// canonical Engh & Huber `1.329 Å` while catching deleted-gap or missing-density breaks).
const MAX_CLOSED_PEPTIDE_C_N_DIST_SQ: f32 = 6.25;

/// Encodes a signed PDB residue sequence number (`resSeq`, columns `23..=26`) into exact 4-column
/// CCI Hybrid-36 ASCII (`-999..=9,999` decimal, `10,000..=1,223,055` `A000..ZZZZ`,
/// `1,223,056..=2,436,111` `a000..zzzz`, saturating outside `[-999, 2,436,111]`).
#[inline]
#[must_use]
pub fn encode_hybrid36_i32_4(res_seq: i32) -> [u8; 4] {
    if res_seq <= HYBRID36_W4_DECIMAL_MAX {
        let clamped = res_seq.max(-999);
        let mut out = [b' '; 4];
        let is_neg = clamped < 0;
        let mut mag = clamped.unsigned_abs();
        let mut pos = 4usize;
        loop {
            pos -= 1;
            out[pos] = b'0' + u8::try_from(mag % 10).unwrap_or(0);
            mag /= 10;
            if mag == 0 {
                break;
            }
        }
        if is_neg && pos > 0 {
            out[pos - 1] = b'-';
        }
        return out;
    }
    if res_seq > HYBRID36_W4_LOWER_MAX {
        return *b"zzzz";
    }
    let (mut val, table) = if res_seq <= HYBRID36_W4_UPPER_MAX {
        (
            HYBRID36_W4_BASE_OFFSET + (res_seq - 10_000).cast_unsigned(),
            BASE36_UPPER,
        )
    } else {
        (
            HYBRID36_W4_BASE_OFFSET + (res_seq - (HYBRID36_W4_UPPER_MAX + 1)).cast_unsigned(),
            BASE36_LOWER,
        )
    };
    let mut out = [b'0'; 4];
    for slot in out.iter_mut().rev() {
        *slot = table[usize::try_from(val % 36).unwrap_or(0)];
        val /= 36;
    }
    out
}

/// Encodes an unsigned PDB atom/TER serial (`columns 7..=11`) into exact 5-column CCI Hybrid-36
/// ASCII (`0..=99,999` decimal, `100,000..=43,770,015` `A0000..ZZZZZ`,
/// `43,770,016..=87,440,031` `a0000..zzzzz`, saturating `> 87,440,031` to `"zzzzz"`).
#[inline]
#[must_use]
pub fn encode_hybrid36_u32_5(serial: u32) -> [u8; 5] {
    if serial <= HYBRID36_W5_DECIMAL_MAX {
        let mut out = [b' '; 5];
        let mut mag = serial;
        let mut pos = 5usize;
        loop {
            pos -= 1;
            out[pos] = b'0' + u8::try_from(mag % 10).unwrap_or(0);
            mag /= 10;
            if mag == 0 {
                break;
            }
        }
        return out;
    }
    let serial_u64 = u64::from(serial);
    if serial_u64 > HYBRID36_W5_LOWER_MAX {
        return *b"zzzzz";
    }
    let (mut val, table) = if serial_u64 <= HYBRID36_W5_UPPER_MAX {
        (
            HYBRID36_W5_BASE_OFFSET + (serial_u64 - 100_000),
            BASE36_UPPER,
        )
    } else {
        (
            HYBRID36_W5_BASE_OFFSET + (serial_u64 - (HYBRID36_W5_UPPER_MAX + 1)),
            BASE36_LOWER,
        )
    };
    let mut out = [b'0'; 5];
    for slot in out.iter_mut().rev() {
        *slot = table[usize::try_from(val % 36).unwrap_or(0)];
        val /= 36;
    }
    out
}

/// Decodes a 4- or 5-column decimal or CCI Hybrid-36 field (`resSeq` or `serial`) into `i32`.
#[inline]
#[must_use]
pub fn decode_hybrid36_i32(raw: &[u8]) -> Option<i32> {
    let trimmed = raw.trim_ascii();
    if trimmed.is_empty() || trimmed.len() > 5 {
        return None;
    }
    let first = trimmed[0];
    if first.is_ascii_digit() || first == b'-' || first == b'+' {
        let s = core::str::from_utf8(trimmed).ok()?;
        return s.parse::<i32>().ok();
    }
    let is_upper = first.is_ascii_uppercase();
    let is_lower = first.is_ascii_lowercase();
    if !is_upper && !is_lower {
        return None;
    }

    let mut val: i64 = 0;
    for &b in trimmed {
        let digit = if b.is_ascii_digit() {
            i64::from(b - b'0')
        } else if is_upper && b.is_ascii_uppercase() {
            i64::from(b - b'A' + 10)
        } else if is_lower && b.is_ascii_lowercase() {
            i64::from(b - b'a' + 10)
        } else {
            return None;
        };
        val = val * 36 + digit;
    }

    let width = u32::try_from(trimmed.len()).ok()?;
    let dec_ceil = 10_i64.pow(width);
    let pow36 = 36_i64.pow(width - 1);
    let base_offset = 10 * pow36;
    let case_offset = if is_lower { 26 * pow36 } else { 0 };
    let decoded = dec_ceil + case_offset + (val - base_offset);
    i32::try_from(decoded).ok()
}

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

/// Formats reconstructed Cartesian `(N, CA, C, O, CB)` + canonical IUPAC heavy sidechain atoms into
/// standard 80-column `.pdb` format with `REMARK 800` license & Section 0 cryptographic provenance
/// attribution.
pub fn format_pdb_with_provenance(spec: &PdbExportSpec<'_>) -> anyhow::Result<String> {
    let atoms = spec.frame.reconstruct_full(spec.residues)?;
    let mut out = String::with_capacity(512 + atoms.len() * 680);

    let id_code: String = sanitize_mmcif_entry_id(spec.accession)
        .chars()
        .take(12)
        .collect();
    let _ = writeln!(
        out,
        "HEADER    PVAULT 3D STRUCTURE EXPORT              {id_code}"
    );
    if !spec.description.is_empty() {
        let clean_desc = sanitize_structure_header_text(spec.description, 68);
        if !clean_desc.is_empty() {
            let _ = writeln!(out, "TITLE     {clean_desc}");
        }
    }

    write_pdb_dataset_provenance(&mut out, spec.provenance);

    let mut serial: u32 = 1;
    let base_seq = i32::from(spec.span_start_1based.max(1));
    let mut chi_buf = [0.0_f32; 4];

    for (idx, (&res, bb)) in spec.residues.iter().zip(atoms.iter()).enumerate() {
        let res_name = residue_to_three_letter(res);
        let b_val = spec.temp_factors.value_at(idx);
        let poly_off = i32::try_from(spec.frame.polymer_offset_0based(idx)).unwrap_or(i32::MAX);
        let res_seq = base_seq.saturating_add(poly_off);
        let col_u16 = u16::try_from(idx).unwrap_or(u16::MAX);

        let q_slice = spec.frame.chi_angles(idx);
        let chis_opt = if q_slice.is_empty() {
            None
        } else {
            let cnt = q_slice.len().min(4);
            for (dst, q) in chi_buf.iter_mut().zip(q_slice.iter().take(cnt)) {
                *dst = q.to_radians();
            }
            Some(&chi_buf[..cnt])
        };

        let res_atoms = reconstruct_residue_heavy_atoms(res, col_u16, bb, chis_opt);
        for atom in res_atoms.atom_slice() {
            write_pdb_atom_record(&mut out, &mut serial, 'A', res_name, res_seq, b_val, atom);
        }
    }

    let ter_serial_bytes = encode_hybrid36_u32_5(serial);
    let ter_serial = core::str::from_utf8(&ter_serial_bytes).unwrap_or("99999");
    let _ = writeln!(out, "TER   {ter_serial}");
    let _ = writeln!(out, "END");
    Ok(out)
}

fn write_pdb_dataset_provenance(out: &mut String, provenance: Option<&DatasetProvenance>) {
    if let Some(prov) = provenance {
        let pol = prov.license_policy.as_borrowed();
        let _ = writeln!(out, "REMARK 800 PVAULT SECTION 0 PROVENANCE ATTRIBUTION");
        let _ = writeln!(out, "REMARK 800 SOURCE_NAME: {}", prov.source_name);
        let _ = writeln!(out, "REMARK 800 RELEASE_VERSION: {}", prov.release_version);
        let _ = writeln!(out, "REMARK 800 SOURCE_URL: {}", prov.source_url);
        let _ = writeln!(out, "REMARK 800 LICENSE_SPDX: {}", pol.spdx_id());
        if !pol.modification_notice().is_empty() {
            let _ = writeln!(out, "REMARK 800 ATTRIBUTION: {}", pol.modification_notice());
        }
        if !pol.citation().is_empty() {
            let _ = writeln!(out, "REMARK 800 CITATION: {}", pol.citation());
        }
        if let Some(merkle) = prov.merkle_root_sha256 {
            let _ = writeln!(out, "REMARK 800 INPUT_MERKLE_SHA256: {}", merkle.to_hex());
        }
        if let Some(bio) = prov.biological_content_digest {
            let _ = writeln!(out, "REMARK 800 BIOLOGICAL_DIGEST: {}", bio.to_hex());
        }
    } else {
        let _ = writeln!(out, "REMARK 800 PVAULT 3D EXPORT (UNSTAMPED PROVENANCE)");
    }
}

#[inline]
fn write_pdb_atom_record(
    buf: &mut String,
    serial: &mut u32,
    chain_char: char,
    res_name: &str,
    res_seq: i32,
    b_val: f32,
    atom: &PlacedHeavyAtom,
) {
    let s_bytes = encode_hybrid36_u32_5(*serial);
    let r_bytes = encode_hybrid36_i32_4(res_seq);
    let s_str = core::str::from_utf8(&s_bytes).unwrap_or("99999");
    let r_str = core::str::from_utf8(&r_bytes).unwrap_or("9999");
    let elem = atom.element.symbol();
    let atom_lbl = atom.pdb_label;
    let xyz = atom.pos;
    let _ = writeln!(
        buf,
        "ATOM  {s_str} {atom_lbl:<4} {res_name:>3} {chain_char}{r_str}    {:>8.3}{:>8.3}{:>8.3}  1.00{:>6.2}          {elem:>2}",
        xyz[0], xyz[1], xyz[2], b_val
    );
    *serial = serial.saturating_add(1);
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

struct PreparedExportResidue {
    label_seq_id: usize,
    auth_seq_id: i32,
    comp_id: &'static str,
    b_factor: f32,
    backbone_n: [f32; 3],
    backbone_c: [f32; 3],
    atoms: Vec<PlacedHeavyAtom>,
}

struct PreparedExportPayload {
    poly_seq_entries: Vec<(usize, &'static str)>,
    records: Vec<PreparedExportResidue>,
    breaks: Vec<UnclosedBackboneBreak>,
}

struct UnclosedBackboneBreak {
    prev_auth_seq_id: i32,
    prev_comp_id: &'static str,
    next_auth_seq_id: i32,
    next_comp_id: &'static str,
    c_n_dist_ang: f32,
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

struct ExportPolymerTable {
    poly_seq_entries: Vec<(usize, &'static str)>,
    per_idx0_active: Vec<Option<(usize, Residue)>>,
}

fn build_export_polymer_table(
    spec: &StructureExportSpec<'_>,
    valid_chi: Option<&AnchoredTorsionFrame>,
    total_residues: usize,
) -> ExportPolymerTable {
    let threaded_target = (spec.sequence_mode == ExportSequenceMode::ThreadedConstruct)
        .then_some(spec.target_aligned_ascii)
        .flatten();

    let mut poly_seq_entries = Vec::with_capacity(total_residues);
    let mut per_idx0_active = Vec::with_capacity(total_residues);
    if let Some(target) = threaded_target {
        for idx0 in 0..total_residues {
            let Some(&t_byte) = target.get(idx0) else {
                // Skip trailing template overhang (`idx0 >= target.len()`) cleanly without native fallback.
                per_idx0_active.push(None);
                continue;
            };
            if matches!(t_byte, b'-' | b'.' | b' ') {
                per_idx0_active.push(None);
                continue;
            }
            let res = Residue::from_ascii(t_byte).unwrap_or(Residue::X);
            let label_num = poly_seq_entries.len() + 1;
            poly_seq_entries.push((label_num, residue_to_three_letter(res)));
            per_idx0_active.push(Some((label_num, res)));
        }
    } else {
        for (idx0, &res) in spec.native_residues.iter().take(total_residues).enumerate() {
            let poly_off = valid_chi.map_or(idx0, |f| f.polymer_offset_0based(idx0));
            let label_num = poly_off.saturating_add(1);
            poly_seq_entries.push((label_num, residue_to_three_letter(res)));
            per_idx0_active.push(Some((label_num, res)));
        }
    }
    ExportPolymerTable {
        poly_seq_entries,
        per_idx0_active,
    }
}

fn collect_export_residues(
    spec: &StructureExportSpec<'_>,
    start_1based: usize,
    end_1based: usize,
    total_residues: usize,
) -> PreparedExportPayload {
    let base_auth_seq = i32::from(spec.domain_start_1based.max(1));
    let valid_chi = spec
        .chi_frame
        .filter(|f| f.torsions.len() >= total_residues);
    let poly_table = build_export_polymer_table(spec, valid_chi, total_residues);

    let mut records = Vec::with_capacity(end_1based - start_1based + 1);
    let mut chi_buf = [0.0_f32; 4];

    for (idx0, active_slot) in poly_table
        .per_idx0_active
        .iter()
        .enumerate()
        .take(end_1based)
        .skip(start_1based - 1)
    {
        let Some((label_seq_id, active_res)) = *active_slot else {
            continue;
        };
        let b_factor = resolve_export_bfactor(spec, idx0);
        let col_u16 = u16::try_from(idx0).unwrap_or(u16::MAX);
        let bb = &spec.backbone_atoms[idx0];
        let scoped_atoms: Vec<PlacedHeavyAtom> = match spec.atom_scope {
            ExportAtomScope::CaTrace => vec![ca_placed_heavy_atom(col_u16, bb.ca)],
            ExportAtomScope::HeavyBackbone => {
                reconstruct_residue_heavy_backbone(active_res, col_u16, bb)
                    .atom_slice()
                    .to_vec()
            }
            ExportAtomScope::AllAtom => {
                let native_res = spec.native_residues[idx0];
                let chis_opt = if active_res == native_res {
                    valid_chi.and_then(|frame| {
                        let q_slice = frame.chi_angles(idx0);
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
                reconstruct_residue_heavy_atoms(active_res, col_u16, bb, chis_opt)
                    .atom_slice()
                    .to_vec()
            }
        };

        let poly_off = i32::try_from(valid_chi.map_or(idx0, |f| f.polymer_offset_0based(idx0)))
            .unwrap_or(i32::MAX);
        let auth_seq_id = base_auth_seq.saturating_add(poly_off);
        records.push(PreparedExportResidue {
            label_seq_id,
            auth_seq_id,
            comp_id: residue_to_three_letter(active_res),
            b_factor,
            backbone_n: bb.n,
            backbone_c: bb.c,
            atoms: scoped_atoms,
        });
    }

    let breaks = records
        .windows(2)
        .filter_map(|pair| {
            let d2 = dist_sq(pair[0].backbone_c, pair[1].backbone_n);
            (d2 > MAX_CLOSED_PEPTIDE_C_N_DIST_SQ).then(|| UnclosedBackboneBreak {
                prev_auth_seq_id: pair[0].auth_seq_id,
                prev_comp_id: pair[0].comp_id,
                next_auth_seq_id: pair[1].auth_seq_id,
                next_comp_id: pair[1].comp_id,
                c_n_dist_ang: d2.sqrt(),
            })
        })
        .collect();

    PreparedExportPayload {
        poly_seq_entries: poly_table.poly_seq_entries,
        records,
        breaks,
    }
}

fn resolve_export_bfactor(spec: &StructureExportSpec<'_>, idx0: usize) -> f32 {
    match spec.b_factor_mode {
        ExportBFactorMode::ShannonEntropy => spec
            .shannon_entropies
            .and_then(|s| s.get(idx0).copied())
            .filter(|v| v.is_finite())
            .map_or(0.0, |v| v.clamp(0.0, 4.322)),
        ExportBFactorMode::Lddt => {
            let global_unit_scale = spec.global_lddt.is_none_or(|g| g <= 1.0);
            if let Some(raw) = spec
                .per_residue_lddt
                .and_then(|s| s.get(idx0).copied())
                .filter(|v| v.is_finite())
            {
                let scaled = if (0.0..=1.0).contains(&raw) && global_unit_scale {
                    raw * 100.0
                } else {
                    raw
                };
                return scaled.clamp(0.0, 100.0);
            }
            if let Some(g) = spec.global_lddt.filter(|v| v.is_finite()) {
                let scaled = if g <= 1.0 { g * 100.0 } else { g };
                return scaled.clamp(0.0, 100.0);
            }
            100.0
        }
        ExportBFactorMode::PlddtOrBFactor => spec.temp_factors.value_at(idx0),
    }
}

fn sanitize_chain_code(raw: &str, max_chars: usize) -> String {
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

fn format_mmcif_export_lines(
    spec: &StructureExportSpec<'_>,
    prepared: &PreparedExportPayload,
    start_1based: usize,
    end_1based: usize,
) -> (Vec<String>, usize) {
    let records = &prepared.records;
    let raw_acc = if spec.accession.trim().is_empty() {
        "PVAULT_3D"
    } else {
        spec.accession.trim()
    };
    let entry_id = sanitize_mmcif_entry_id(raw_acc);
    let chain_id = sanitize_chain_code(spec.chain_id, 4);
    let fallback_title = format!("Rexceltech pvault 3D Structure {raw_acc}");
    let clean_title = sanitize_structure_header_text(
        if spec.title.trim().is_empty() {
            &fallback_title
        } else {
            spec.title
        },
        120,
    );

    let mut lines = Vec::with_capacity(48 + prepared.poly_seq_entries.len() + records.len() * 12);
    lines.push(format!("data_{entry_id}"));
    lines.push("#".to_owned());
    lines.push(format!("_entry.id {entry_id}"));
    lines.push(format!("_struct.entry_id {entry_id}"));
    lines.push(format!("_struct.title '{clean_title}'"));
    lines.push(format!(
        "_struct.pdbx_descriptor 'Residues {start_1based}..{end_1based} ({} aa) | B-factor: {}'",
        records.len(),
        spec.b_factor_mode.mmcif_descriptor()
    ));
    if !spec.accession.trim().is_empty() {
        lines.push(format!(
            "_ma_target_ref_db_details.db_accession '{}'",
            sanitize_structure_header_text(spec.accession, 64)
        ));
    }
    if spec.sequence_mode == ExportSequenceMode::ThreadedConstruct
        && let Some(lbl) = spec.target_label.filter(|s| !s.trim().is_empty())
    {
        lines.push(format!(
            "_pvault_construct.threaded_target '{}'",
            sanitize_structure_header_text(lbl, 80)
        ));
    }
    if !prepared.breaks.is_empty() {
        let mut summary = String::with_capacity(prepared.breaks.len() * 20);
        for (i, brk) in prepared.breaks.iter().take(8).enumerate() {
            if i > 0 {
                summary.push_str(", ");
            }
            let _ = write!(
                summary,
                "{}{}->{}{}:{:.2}A",
                brk.prev_comp_id,
                brk.prev_auth_seq_id,
                brk.next_comp_id,
                brk.next_auth_seq_id,
                brk.c_n_dist_ang
            );
        }
        if prepared.breaks.len() > 8 {
            let _ = write!(summary, " (+{} more)", prepared.breaks.len() - 8);
        }
        lines.push(format!(
            "_pvault_construct.unclosed_backbone_breaks '{}'",
            sanitize_structure_header_text(&summary, 160)
        ));
    }

    if spec.include_provenance {
        append_mmcif_provenance_lines(&mut lines, spec.provenance, spec.coordinate_source);
    }

    lines.push("#".to_owned());
    lines.push("loop_".to_owned());
    lines.push("_entity_poly_seq.entity_id".to_owned());
    lines.push("_entity_poly_seq.num".to_owned());
    lines.push("_entity_poly_seq.mon_id".to_owned());
    lines.push("_entity_poly_seq.hetero".to_owned());
    for &(poly_num, mon_id) in &prepared.poly_seq_entries {
        lines.push(format!("1 {poly_num} {mon_id} n"));
    }

    let atom_count = append_mmcif_atom_and_qa_loops(&mut lines, records, &chain_id);
    (lines, atom_count)
}

fn append_mmcif_atom_and_qa_loops(
    lines: &mut Vec<String>,
    records: &[PreparedExportResidue],
    chain_id: &str,
) -> usize {
    lines.push("#".to_owned());
    lines.push("loop_".to_owned());
    for col in [
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ] {
        lines.push(col.to_owned());
    }

    let mut serial = 1usize;
    for rec in records {
        for atom in &rec.atoms {
            let elem = atom.element.symbol();
            let name = atom.cif_name;
            let xyz = atom.pos;
            lines.push(format!(
                "ATOM {serial} {elem} {name} . {} {chain_id} 1 {} ? {:.3} {:.3} {:.3} 1.00 {:.2} {} {} {chain_id} {name} 1",
                rec.comp_id,
                rec.label_seq_id,
                xyz[0],
                xyz[1],
                xyz[2],
                rec.b_factor,
                rec.auth_seq_id,
                rec.comp_id
            ));
            serial += 1;
        }
    }

    lines.push("#".to_owned());
    lines.push("loop_".to_owned());
    for col in [
        "_ma_qa_metric_local.ordinal_id",
        "_ma_qa_metric_local.model_id",
        "_ma_qa_metric_local.label_asym_id",
        "_ma_qa_metric_local.label_seq_id",
        "_ma_qa_metric_local.label_comp_id",
        "_ma_qa_metric_local.metric_id",
        "_ma_qa_metric_local.metric_value",
    ] {
        lines.push(col.to_owned());
    }
    for (idx, rec) in records.iter().enumerate() {
        lines.push(format!(
            "{} 1 {chain_id} {} {} 1 {:.2}",
            idx + 1,
            rec.label_seq_id,
            rec.comp_id,
            rec.b_factor
        ));
    }
    lines.push("#".to_owned());
    serial - 1
}

fn append_mmcif_provenance_lines(
    lines: &mut Vec<String>,
    provenance: Option<ExportProvenanceInfo<'_>>,
    coordinate_source: &str,
) {
    lines.push("#".to_owned());
    lines.push("# PVAULT SECTION 0 CRYPTOGRAPHIC PROVENANCE & ATTRIBUTION".to_owned());
    if let Some(prov) = provenance {
        let spdx = if prov.license_spdx.trim().is_empty() {
            "CC-BY-4.0"
        } else {
            prov.license_spdx
        };
        lines.push(format!(
            "_pvault_provenance.source_name '{}'",
            sanitize_structure_header_text(prov.source_name, 80)
        ));
        lines.push(format!(
            "_pvault_provenance.release_version '{}'",
            sanitize_structure_header_text(prov.release_version, 64)
        ));
        lines.push(format!(
            "_pvault_provenance.source_url '{}'",
            sanitize_structure_header_text(prov.source_url, 120)
        ));
        lines.push(format!(
            "_pvault_provenance.license_spdx '{}'",
            sanitize_structure_header_text(spdx, 64)
        ));
        if !prov.attribution.trim().is_empty() {
            lines.push(format!(
                "_pvault_provenance.attribution '{}'",
                sanitize_structure_header_text(prov.attribution, 140)
            ));
        }
        if !prov.citation.trim().is_empty() {
            lines.push(format!(
                "_pvault_provenance.citation '{}'",
                sanitize_structure_header_text(prov.citation, 140)
            ));
        }
        if let Some(m) = prov.merkle_root_sha256.filter(|s| !s.trim().is_empty()) {
            lines.push(format!(
                "_pvault_provenance.input_merkle_sha256 '{}'",
                sanitize_structure_header_text(m, 80)
            ));
        }
        if let Some(b) = prov.biological_digest.filter(|s| !s.trim().is_empty()) {
            lines.push(format!(
                "_pvault_provenance.biological_digest '{}'",
                sanitize_structure_header_text(b, 80)
            ));
        }
    } else {
        let src = if coordinate_source.trim().is_empty() {
            "pvault_3d"
        } else {
            coordinate_source
        };
        lines.push(format!(
            "_pvault_provenance.coordinate_source '{}'",
            sanitize_structure_header_text(src, 64)
        ));
    }
}

fn format_pdb_export_lines(
    spec: &StructureExportSpec<'_>,
    prepared: &PreparedExportPayload,
    start_1based: usize,
    end_1based: usize,
) -> (Vec<String>, usize) {
    let records = &prepared.records;
    let raw_acc = if spec.accession.trim().is_empty() {
        "PVAULT_3D"
    } else {
        spec.accession.trim()
    };
    let id_code: String = sanitize_mmcif_entry_id(raw_acc).chars().take(12).collect();
    let chain_char = sanitize_chain_code(spec.chain_id, 1)
        .chars()
        .next()
        .unwrap_or('A');
    let fallback_title = format!("Rexceltech pvault 3D Structure {raw_acc}");
    let clean_title = sanitize_structure_header_text(
        if spec.title.trim().is_empty() {
            &fallback_title
        } else {
            spec.title
        },
        68,
    );

    let mut lines = Vec::with_capacity(28 + records.len() * 10);
    lines.push(format!(
        "HEADER    PVAULT 3D STRUCTURE EXPORT              {id_code}"
    ));
    if !clean_title.is_empty() {
        lines.push(format!("TITLE     {clean_title}"));
    }
    lines.push(format!(
        "REMARK 300 SPAN {start_1based}..{end_1based} ({} RESIDUES) | BFACTOR={} | SEQ={}",
        records.len(),
        spec.b_factor_mode.pdb_tag(),
        spec.sequence_mode.pdb_tag()
    ));
    if !prepared.breaks.is_empty() {
        lines.push(format!(
            "REMARK 300 UNCLOSED_BACKBONE_BREAKS: {}",
            prepared.breaks.len()
        ));
        for brk in prepared.breaks.iter().take(16) {
            lines.push(format!(
                "REMARK 465 UNCLOSED PEPTIDE BREAK {chain_char} {:>3} {} -> {:>3} {} (C-N={:.2} A)",
                brk.prev_comp_id,
                brk.prev_auth_seq_id,
                brk.next_comp_id,
                brk.next_auth_seq_id,
                brk.c_n_dist_ang
            ));
        }
    }

    if spec.include_provenance {
        append_pdb_provenance_lines(&mut lines, spec.provenance, spec.coordinate_source);
    }

    let mut serial: u32 = 1;
    let mut line_buf = String::with_capacity(84);
    for rec in records {
        for atom in &rec.atoms {
            line_buf.clear();
            write_pdb_atom_record(
                &mut line_buf,
                &mut serial,
                chain_char,
                rec.comp_id,
                rec.auth_seq_id,
                rec.b_factor,
                atom,
            );
            if line_buf.ends_with('\n') {
                line_buf.pop();
            }
            lines.push(line_buf.clone());
        }
    }

    let ter_serial_bytes = encode_hybrid36_u32_5(serial);
    let ter_serial = core::str::from_utf8(&ter_serial_bytes).unwrap_or("99999");
    lines.push(format!("TER   {ter_serial}"));
    lines.push("END".to_owned());
    (lines, (serial as usize).saturating_sub(1))
}

fn append_pdb_provenance_lines(
    lines: &mut Vec<String>,
    provenance: Option<ExportProvenanceInfo<'_>>,
    coordinate_source: &str,
) {
    lines.push("REMARK 800 PVAULT SECTION 0 PROVENANCE ATTRIBUTION".to_owned());
    if let Some(prov) = provenance {
        let spdx = if prov.license_spdx.trim().is_empty() {
            "CC-BY-4.0"
        } else {
            prov.license_spdx
        };
        lines.push(format!(
            "REMARK 800 SOURCE_NAME: {}",
            sanitize_structure_header_text(prov.source_name, 60)
        ));
        lines.push(format!(
            "REMARK 800 RELEASE_VERSION: {}",
            sanitize_structure_header_text(prov.release_version, 56)
        ));
        lines.push(format!(
            "REMARK 800 SOURCE_URL: {}",
            sanitize_structure_header_text(prov.source_url, 60)
        ));
        lines.push(format!(
            "REMARK 800 LICENSE_SPDX: {}",
            sanitize_structure_header_text(spdx, 56)
        ));
        if !prov.attribution.trim().is_empty() {
            lines.push(format!(
                "REMARK 800 ATTRIBUTION: {}",
                sanitize_structure_header_text(prov.attribution, 58)
            ));
        }
        if !prov.citation.trim().is_empty() {
            lines.push(format!(
                "REMARK 800 CITATION: {}",
                sanitize_structure_header_text(prov.citation, 60)
            ));
        }
        if let Some(m) = prov.merkle_root_sha256.filter(|s| !s.trim().is_empty()) {
            lines.push(format!(
                "REMARK 800 INPUT_MERKLE_SHA256: {}",
                sanitize_structure_header_text(m, 64)
            ));
        }
        if let Some(b) = prov.biological_digest.filter(|s| !s.trim().is_empty()) {
            lines.push(format!(
                "REMARK 800 BIOLOGICAL_DIGEST: {}",
                sanitize_structure_header_text(b, 64)
            ));
        }
    } else {
        let src = if coordinate_source.trim().is_empty() {
            "pvault_3d"
        } else {
            coordinate_source
        };
        lines.push(format!(
            "REMARK 800 COORDINATE_SOURCE: {}",
            sanitize_structure_header_text(src, 56)
        ));
    }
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

/// Formats reconstructed Cartesian `(N, CA, C, O, CB)` coordinates into a standards-compliant
/// `mmCIF` (`.cif`) template file for `ColabFold` / `AlphaFold2`.
pub fn format_mmcif_template(spec: &MmcifTemplateExportSpec<'_>) -> anyhow::Result<String> {
    let single = [MmcifChainSliceSpec {
        chain_id: spec.chain_id,
        accession: spec.accession,
        description: spec.description,
        residues: spec.residues,
        frame: spec.frame,
        span_start_1based: spec.span_start_1based,
        temp_factors: spec.temp_factors,
        active_ranges: &[],
    }];
    format_multichain_mmcif_template(spec.template_id, &single)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ActiveResidueSpan {
    start: usize,
    end: usize,
}

fn normalize_active_mmcif_ranges(
    active_ranges: &[core::ops::Range<usize>],
    full_len: usize,
) -> Vec<ActiveResidueSpan> {
    if full_len == 0 {
        return Vec::new();
    }
    if active_ranges.is_empty() {
        return vec![ActiveResidueSpan {
            start: 0,
            end: full_len,
        }];
    }

    let mut clamped: Vec<ActiveResidueSpan> = active_ranges
        .iter()
        .filter_map(|r| {
            let start = r.start.min(full_len);
            let end = r.end.min(full_len);
            (start < end).then_some(ActiveResidueSpan { start, end })
        })
        .collect();
    clamped.sort_unstable();

    let mut coalesced: Vec<ActiveResidueSpan> = Vec::with_capacity(clamped.len());
    for span in clamped {
        if let Some(last) = coalesced.last_mut()
            && span.start <= last.end
        {
            last.end = last.end.max(span.end);
        } else {
            coalesced.push(span);
        }
    }
    coalesced
}

struct ReconstructedMmcifSegment {
    start_idx0: usize,
    atoms: Vec<BackboneResidueAtoms>,
}

fn reconstruct_chain_active_segments(
    chain: &MmcifChainSliceSpec<'_>,
) -> anyhow::Result<(Vec<ReconstructedMmcifSegment>, usize)> {
    let full_len = chain.residues.len();
    if full_len == 0 {
        anyhow::bail!(
            "Cannot format mmCIF template chain '{}' with empty residue sequence",
            chain.chain_id
        );
    }
    if full_len != chain.frame.len() {
        anyhow::bail!("Sequence len {full_len} != frame len {}", chain.frame.len());
    }
    let ranges = normalize_active_mmcif_ranges(chain.active_ranges, full_len);
    if ranges.is_empty() {
        anyhow::bail!(
            "Cannot format mmCIF template chain '{}': active_ranges {:?} produced zero modeled residues within 0..{full_len}",
            chain.chain_id,
            chain.active_ranges
        );
    }
    let mut segments = Vec::with_capacity(ranges.len());
    let mut residue_count = 0usize;
    for seg in ranges {
        let start_idx0 = seg.start;
        let atoms = chain
            .frame
            .reconstruct_segment(chain.residues, seg.start..seg.end)?;
        residue_count = residue_count.saturating_add(atoms.len());
        segments.push(ReconstructedMmcifSegment { start_idx0, atoms });
    }
    Ok((segments, residue_count))
}

fn append_mmcif_template_chain_atoms(
    out: &mut String,
    serial: &mut u32,
    entity_id: usize,
    chain: &MmcifChainSliceSpec<'_>,
    segments: &[ReconstructedMmcifSegment],
) {
    let chain_id = if chain.chain_id.trim().is_empty() {
        "A"
    } else {
        chain.chain_id.trim()
    };
    let base_auth_seq = u32::from(chain.span_start_1based.max(1));

    for seg in segments {
        for (rel_idx, bb) in seg.atoms.iter().enumerate() {
            let idx0 = seg.start_idx0 + rel_idx;
            let res = chain.residues[idx0];
            let comp = residue_to_three_letter(res);
            let b_val = chain.temp_factors.value_at(idx0);
            let label_seq = idx0 + 1;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "0-based chain residue index fits in u32 (max chain len <= u16::MAX)"
            )]
            let auth_seq = base_auth_seq + (idx0 as u32);

            let emit_row = |buf: &mut String,
                            ser: &mut u32,
                            atom_name: &str,
                            elem: &str,
                            xyz: [f32; 3]| {
                let _ = writeln!(
                    buf,
                    "ATOM {ser} {elem} {atom_name} . {comp} {chain_id} {entity_id} {label_seq} ? {:.3} {:.3} {:.3} 1.00 {b_val:.2} {auth_seq} {comp} {chain_id} {atom_name} 1",
                    xyz[0], xyz[1], xyz[2]
                );
                *ser += 1;
            };

            emit_row(out, serial, "N", "N", bb.n);
            emit_row(out, serial, "CA", "C", bb.ca);
            emit_row(out, serial, "C", "C", bb.c);
            emit_row(out, serial, "O", "O", bb.o);
            if res != Residue::G {
                emit_row(out, serial, "CB", "C", bb.cb);
            }
        }
    }
}

/// Formats one or more chains sharing a 4-character PDB `template_id` into a single
/// standards-compliant multi-chain `mmCIF` (`.cif`) template file
/// (`INV-CF-QUATERNARY-EXP-5`, `INV-CF-CIF-FULL-POLYMER-SEQ-1`).
pub fn format_multichain_mmcif_template(
    template_id: &str,
    chains: &[MmcifChainSliceSpec<'_>],
) -> anyhow::Result<String> {
    if chains.is_empty() {
        anyhow::bail!("Cannot format mmCIF template '{template_id}' with zero chains");
    }
    let mut reconstructed = Vec::with_capacity(chains.len());
    let mut total_modeled_residues = 0usize;
    for chain in chains {
        let (segments, seg_residues) = reconstruct_chain_active_segments(chain)?;
        total_modeled_residues = total_modeled_residues.saturating_add(seg_residues);
        reconstructed.push(segments);
    }

    let full_poly_rows: usize = chains.iter().map(|c| c.residues.len()).sum();
    let mut out = String::with_capacity(768 + full_poly_rows * 16 + total_modeled_residues * 480);
    write_mmcif_template_preamble(&mut out, template_id, chains);

    let mut serial: u32 = 1;
    for (chain_idx, (chain, segments)) in chains.iter().zip(reconstructed.iter()).enumerate() {
        append_mmcif_template_chain_atoms(&mut out, &mut serial, chain_idx + 1, chain, segments);
    }
    let _ = writeln!(out, "#");
    Ok(out)
}

fn write_mmcif_template_preamble(
    out: &mut String,
    template_id: &str,
    chains: &[MmcifChainSliceSpec<'_>],
) {
    let clean_id: String = template_id
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(16)
        .collect();
    let entry_id = if clean_id.is_empty() {
        "TMPL"
    } else {
        clean_id.as_str()
    };

    let _ = writeln!(out, "data_{entry_id}\n#\n_entry.id {entry_id}");
    if let Some(first) = chains.first() {
        if !first.accession.is_empty() {
            let _ = writeln!(
                out,
                "_ma_target_ref_db_details.db_accession {}",
                first.accession
            );
        }
        if !first.description.is_empty() {
            let escaped = first.description.replace('\'', "");
            let _ = writeln!(out, "_struct.title '{escaped}'");
        }
    }
    let _ = writeln!(
        out,
        "#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id"
    );
    for (chain_idx, chain) in chains.iter().enumerate() {
        let entity_id = chain_idx + 1;
        for (idx, &res) in chain.residues.iter().enumerate() {
            let comp = residue_to_three_letter(res);
            let _ = writeln!(out, "{entity_id} {} {comp}", idx + 1);
        }
    }
    let _ = writeln!(
        out,
        "#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num"
    );
}

#[cfg(test)]
mod tests {
    use super::{
        ExportAtomScope, ExportBFactorMode, ExportFormat, ExportProvenanceInfo, ExportSequenceMode,
        ExportTempFactorTrack, MmcifChainSliceSpec, PdbExportSpec, StructureExportSpec,
        decode_hybrid36_i32, encode_hybrid36_i32_4, encode_hybrid36_u32_5,
        format_multichain_mmcif_template, format_pdb_with_provenance, format_structure_export,
    };
    use crate::nerf::{AnchoredTorsionFrame, ChiMask, QuantizedAngle, synthesize_ideal_backbone};
    use crate::pdb_ingest::parse_pdb_bytes;
    use crate::sidechain::{
        ca_placed_heavy_atom, dunbrack_modal_chis, reconstruct_residue_heavy_atoms,
        reconstruct_residue_heavy_backbone,
    };
    use pvault_core::types::Residue;

    fn sample_frame(seq: &[Residue]) -> AnchoredTorsionFrame {
        let angles: Vec<(f32, f32, f32)> = vec![(-1.05, -0.78, std::f32::consts::PI); seq.len()];
        let atoms = synthesize_ideal_backbone(seq, &angles);
        AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("valid backbone frame")
    }

    #[test]
    fn format_multichain_mmcif_emits_distinct_chains_and_continuous_serials() {
        let res_a = [Residue::M, Residue::A, Residue::G];
        let res_b = [Residue::V, Residue::L];
        let frame_a = sample_frame(&res_a);
        let frame_b = sample_frame(&res_b);
        let plddt_a = [95u8, 84, 71];
        let bfac_b = [0u8, 41];

        let cif = format_multichain_mmcif_template(
            "1abc",
            &[
                MmcifChainSliceSpec {
                    chain_id: "A",
                    accession: "1ABC_A",
                    description: "Quaternary complex chain A",
                    residues: &res_a,
                    frame: &frame_a,
                    span_start_1based: 1,
                    temp_factors: ExportTempFactorTrack::PredictedPlddt {
                        per_residue: &plddt_a,
                        fallback_mean: Some(83),
                    },
                    active_ranges: &[],
                },
                MmcifChainSliceSpec {
                    chain_id: "B",
                    accession: "1ABC_B",
                    description: "Quaternary complex chain B",
                    residues: &res_b,
                    frame: &frame_b,
                    span_start_1based: 10,
                    temp_factors: ExportTempFactorTrack::ExperimentalHalfBFactor {
                        per_residue: &bfac_b,
                        fallback_mean_ang_sq: Some(20.5),
                    },
                    active_ranges: &[],
                },
            ],
        )
        .expect("multichain mmCIF formatting succeeds");

        assert!(cif.contains("data_1abc\n"));
        assert!(cif.contains("1 1 MET\n1 2 ALA\n1 3 GLY\n2 1 VAL\n2 2 LEU\n"));
        assert!(cif.contains("ATOM 1 N N . MET A 1 1 ?"));
        assert!(cif.contains("95.00 1 MET A N 1"));
        assert!(cif.contains("84.00 2 ALA A N 1"));
        assert!(cif.contains("71.00 3 GLY A N 1"));
        assert!(cif.contains("ATOM 15 N N . VAL B 2 1 ?"));
        assert!(cif.contains("0.00 10 VAL B N 1"));
        assert!(cif.contains("20.50 11 LEU B N 1"));
    }

    #[test]
    fn format_multichain_mmcif_preserves_full_polymer_seq_and_coalesces_active_ranges() {
        let mut seq = Vec::with_capacity(200);
        let mut plddt = Vec::with_capacity(200);
        for idx in 0..200usize {
            seq.push(Residue::ALL[idx % 20]);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bounded modulo 90 fits in u8"
            )]
            plddt.push(10 + ((idx % 90) as u8));
        }
        let frame = sample_frame(&seq);
        // Short 2-residue hit (10..=11 -> 0-based 9..11) + overlapping hits (50..=75 and 60..=120 -> 0-based 49..120)
        let active_ranges = [49..75, 9..11, 59..120];
        let cif = format_multichain_mmcif_template(
            "4xyz",
            &[MmcifChainSliceSpec {
                chain_id: "A",
                accession: "4XYZ_A",
                description: "Full polymer with disjoint and overlapping active slices",
                residues: &seq,
                frame: &frame,
                span_start_1based: 20,
                temp_factors: ExportTempFactorTrack::PredictedPlddt {
                    per_residue: &plddt,
                    fallback_mean: Some(80),
                },
                active_ranges: &active_ranges,
            }],
        )
        .expect("full-polymer active-range mmCIF formatting succeeds");

        let poly_rows: Vec<&str> = cif.lines().filter(|l| l.starts_with("1 ")).collect();
        assert_eq!(
            poly_rows.len(),
            200,
            "_entity_poly_seq must emit all 200 polymer residues"
        );
        assert!(poly_rows[0].starts_with("1 1 "));
        assert!(poly_rows[199].starts_with("1 200 "));

        let mut ca_label_seqs = Vec::new();
        let mut ca_auth_seqs = Vec::new();
        for line in cif.lines().filter(|l| l.starts_with("ATOM ")) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols[3] == "CA" {
                let label_seq: usize = cols[8].parse().expect("label_seq_id");
                let b_iso: f32 = cols[14].parse().expect("B_iso");
                let auth_seq: usize = cols[15].parse().expect("auth_seq_id");
                let idx0 = label_seq - 1;
                assert!(
                    (b_iso - f32::from(plddt[idx0])).abs() < 1e-3,
                    "B-factor at idx0={idx0} must read full-chain track ({} vs {b_iso})",
                    plddt[idx0]
                );
                ca_label_seqs.push(label_seq);
                ca_auth_seqs.push(auth_seq);
            }
        }

        let mut expected_labels: Vec<usize> = (10..=11).chain(50..=120).collect();
        let expected_auths: Vec<usize> = expected_labels.iter().map(|&l| 19 + l).collect();
        assert_eq!(ca_label_seqs, expected_labels);
        assert_eq!(ca_auth_seqs, expected_auths);
        expected_labels.clear();
    }

    #[test]
    fn all_20_amino_acid_pdb_export_roundtrips_chi_dihedrals_through_pdb_ingest() {
        let mut seq = Residue::ALL[..20].to_vec();
        seq.push(Residue::U);
        let mut frame = sample_frame(&seq);
        frame.chi_slab.clear();
        for (idx, &res) in seq.iter().enumerate() {
            let mask = ChiMask::for_residue(res);
            let expected_count = mask.count();
            frame.torsions[idx].packed_meta = frame.torsions[idx].packed_meta.with_chi_mask(mask);
            let modal = dunbrack_modal_chis(res);
            for &rad in modal.iter().take(expected_count) {
                frame.chi_slab.push(QuantizedAngle::from_radians(rad));
            }
        }

        let pdb = format_pdb_with_provenance(&PdbExportSpec {
            accession: "ALL20AA",
            description: "All 20 canonical heavy sidechains plus SEC",
            residues: &seq,
            frame: &frame,
            span_start_1based: 1,
            temp_factors: ExportTempFactorTrack::Unannotated,
            provenance: None,
        })
        .expect("format all-atom PDB");
        assert!(
            !pdb.contains(" SC "),
            "legacy SC pseudo-beads must never appear"
        );

        let parsed = parse_pdb_bytes(pdb.as_bytes(), Some("all20.pdb")).expect("reparse PDB");
        assert_eq!(parsed.len(), 1);
        let reparsed_frame = parsed[0].models[0]
            .to_anchored_torsion_frame()
            .expect("reparsed torsion frame");

        for (idx, &res) in seq.iter().enumerate() {
            let orig = frame.chi_angles(idx);
            let recov = reparsed_frame.chi_angles(idx);
            assert_eq!(
                orig.len(),
                recov.len(),
                "chi angle count mismatch for {res:?} at idx {idx}"
            );
            // Selenocysteine (`SEC`) has 1 heavy sidechain torsion (`N-CA-CB-SE`);
            // all 20 canonical residues roundtrip every `chi_1..chi_k`.
            let heavy_chi_count = if res == Residue::U { 1 } else { orig.len() };
            for (chi_k, (a, b)) in orig
                .iter()
                .zip(recov.iter())
                .take(heavy_chi_count)
                .enumerate()
            {
                let mut diff_deg = (a.to_radians() - b.to_radians()).to_degrees().abs();
                if diff_deg > 180.0 {
                    diff_deg = (diff_deg - 360.0).abs();
                }
                assert!(
                    diff_deg < 0.08,
                    "chi_{} roundtrip drift for {res:?}: {diff_deg:.4} deg",
                    chi_k + 1
                );
            }
        }
    }

    #[test]
    fn format_structure_export_supports_scopes_threading_and_provenance() {
        let seq = [Residue::G, Residue::V, Residue::F, Residue::K];
        let frame = sample_frame(&seq);
        let atoms = frame.reconstruct_full(&seq).expect("backbone");
        let entropies = [0.25_f32, 1.40, 2.15, 0.80];

        // Threading W onto native Gly(0), skipping gap at Phe(2) -> emits 3 residues (TRP, VAL, LYS)
        let out_cif = format_structure_export(&StructureExportSpec {
            format: ExportFormat::Mmcif,
            atom_scope: ExportAtomScope::AllAtom,
            b_factor_mode: ExportBFactorMode::ShannonEntropy,
            sequence_mode: ExportSequenceMode::ThreadedConstruct,
            start_1based: 1,
            end_1based: 4,
            include_provenance: true,
            accession: "AF-P04637-F1",
            title: "Threaded 'construct' export",
            chain_id: "B",
            coordinate_source: "p3d",
            domain_start_1based: 10,
            native_residues: &seq,
            backbone_atoms: &atoms,
            chi_frame: Some(&frame),
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: Some(&entropies),
            per_residue_lddt: None,
            global_lddt: None,
            target_aligned_ascii: Some(b"WV-K"),
            target_label: Some("Construct_v1"),
            provenance: Some(ExportProvenanceInfo {
                source_name: "AlphaFold DB",
                release_version: "v4",
                source_url: "https://alphafold.ebi.ac.uk",
                license_spdx: "CC-BY-4.0",
                attribution: "EMBL-EBI",
                citation: "Jumper et al. 2021",
                merkle_root_sha256: Some("deadbeef"),
                biological_digest: None,
            }),
        });

        assert_eq!(out_cif.emitted_residue_count, 3);
        // TRP (14) + VAL (7) + LYS (9) = 30 heavy atoms
        assert_eq!(out_cif.emitted_atom_count, 30);
        assert!(
            out_cif
                .content
                .contains("1 1 TRP n\n1 2 VAL n\n1 3 LYS n\n")
        );
        assert!(out_cif.content.contains("ATOM 14 C CH2 . TRP B 1 1 ?"));
        assert!(
            out_cif
                .content
                .contains("_pvault_construct.threaded_target 'Construct_v1'")
        );
        assert!(
            out_cif
                .content
                .contains("_pvault_provenance.license_spdx 'CC-BY-4.0'")
        );
        assert!(!out_cif.content.contains(" SC "));

        // Verify CA trace PDB mode emits exactly 1 atom per residue
        let out_pdb = format_structure_export(&StructureExportSpec {
            format: ExportFormat::Pdb,
            atom_scope: ExportAtomScope::CaTrace,
            b_factor_mode: ExportBFactorMode::Lddt,
            sequence_mode: ExportSequenceMode::Native,
            start_1based: 2,
            end_1based: 4,
            include_provenance: true,
            accession: "1TUP_A",
            title: "CA slice",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 1,
            native_residues: &seq,
            backbone_atoms: &atoms,
            chi_frame: None,
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: Some(&[0.95, 0.88, 0.72, 0.91]),
            global_lddt: Some(0.865),
            target_aligned_ascii: None,
            target_label: None,
            provenance: None,
        });
        assert_eq!(out_pdb.emitted_residue_count, 3);
        assert_eq!(out_pdb.emitted_atom_count, 3);
        assert!(out_pdb.content.contains("88.00"));
        assert!(out_pdb.content.contains("72.00"));
        assert!(out_pdb.content.contains("91.00"));
    }

    #[test]
    fn test_format_multichain_mmcif_template_rejects_empty_chains_or_ranges() {
        assert!(format_multichain_mmcif_template("1abc", &[]).is_err());

        let seq = [Residue::A, Residue::C, Residue::D, Residue::E];
        let frame = sample_frame(&seq);

        let empty_r = 2..2;
        let oob_r = 10..20;
        for bad_ranges in [
            core::slice::from_ref(&empty_r),
            core::slice::from_ref(&oob_r),
        ] {
            let spec = MmcifChainSliceSpec {
                chain_id: "A",
                accession: "1ABC_A",
                description: "test",
                residues: &seq,
                frame: &frame,
                span_start_1based: 1,
                temp_factors: ExportTempFactorTrack::Unannotated,
                active_ranges: bad_ranges,
            };
            assert!(format_multichain_mmcif_template("1abc", &[spec]).is_err());
        }

        let mut empty_frame = frame.clone();
        empty_frame.torsions.clear();
        let empty_seq_spec = MmcifChainSliceSpec {
            chain_id: "A",
            accession: "1ABC_A",
            description: "empty",
            residues: &[],
            frame: &empty_frame,
            span_start_1based: 1,
            temp_factors: ExportTempFactorTrack::Unannotated,
            active_ranges: &[],
        };
        assert!(format_multichain_mmcif_template("1abc", &[empty_seq_spec]).is_err());
    }

    #[test]
    fn hybrid36_pdb_numbering_bijection_and_reingest_roundtrip() {
        let w4_vectors: &[(i32, &[u8; 4])] = &[
            (-999, b"-999"),
            (0, b"   0"),
            (9_999, b"9999"),
            (10_000, b"A000"),
            (10_010, b"A00A"),
            (65_535, b"B6UN"),
            (1_223_055, b"ZZZZ"),
            (1_223_056, b"a000"),
            (2_436_111, b"zzzz"),
        ];
        for &(num, expected) in w4_vectors {
            let enc = encode_hybrid36_i32_4(num);
            assert_eq!(&enc, expected, "width-4 Hybrid-36 mismatch for {num}");
            assert_eq!(
                decode_hybrid36_i32(&enc),
                Some(num),
                "width-4 Hybrid-36 decode roundtrip failed for {num}"
            );
        }
        assert_eq!(&encode_hybrid36_i32_4(-1_500), b"-999");
        assert_eq!(&encode_hybrid36_i32_4(2_500_000), b"zzzz");

        let w5_vectors: &[(u32, &[u8; 5])] = &[
            (1, b"    1"),
            (99_999, b"99999"),
            (100_000, b"A0000"),
            (43_770_015, b"ZZZZZ"),
            (43_770_016, b"a0000"),
            (87_440_031, b"zzzzz"),
        ];
        for &(num, expected) in w5_vectors {
            let enc = encode_hybrid36_u32_5(num);
            assert_eq!(&enc, expected, "width-5 Hybrid-36 mismatch for {num}");
            assert_eq!(
                decode_hybrid36_i32(&enc),
                i32::try_from(num).ok(),
                "width-5 Hybrid-36 decode roundtrip failed for {num}"
            );
        }
        assert_eq!(&encode_hybrid36_u32_5(87_440_032), b"zzzzz");

        // Verify PDB export at resSeq >= 10,000 preserves <= 80-col lines and re-ingests losslessly
        let seq = [Residue::M, Residue::K, Residue::V, Residue::L];
        let frame = sample_frame(&seq);
        let pdb = format_pdb_with_provenance(&PdbExportSpec {
            accession: "TITIN_SEG",
            description: "Titin high residue span",
            residues: &seq,
            frame: &frame,
            span_start_1based: 10_005,
            temp_factors: ExportTempFactorTrack::Unannotated,
            provenance: None,
        })
        .expect("format Hybrid-36 PDB");
        for line in pdb.lines() {
            assert!(
                line.len() <= 80,
                "PDB line exceeded 80 columns ({}): {line}",
                line.len()
            );
        }
        assert!(pdb.contains("A005"), "expected Hybrid-36 resSeq A005");
        assert!(pdb.contains("A008"), "expected Hybrid-36 resSeq A008");

        let reparsed = parse_pdb_bytes(pdb.as_bytes(), Some("titin.pdb")).expect("reparse PDB");
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].models[0].residues.len(), 4);
    }

    #[test]
    fn threaded_construct_overhang_sliced_polymer_parity_and_break_annotations() {
        let seq = [Residue::G, Residue::V, Residue::F, Residue::K];
        let frame = sample_frame(&seq);
        let atoms = frame.reconstruct_full(&seq).expect("backbone");
        let lddt = [0.95_f32, 0.88, 0.72, 0.91];

        // (a) Shorter target_aligned_ascii ("WV" on 4-aa template) skips trailing overhang (F, K)
        let overhang_cif = format_structure_export(&StructureExportSpec {
            format: ExportFormat::Mmcif,
            atom_scope: ExportAtomScope::HeavyBackbone,
            b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
            sequence_mode: ExportSequenceMode::ThreadedConstruct,
            start_1based: 1,
            end_1based: 4,
            include_provenance: false,
            accession: "OVH_TEST",
            title: "Overhang skip",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 1,
            native_residues: &seq,
            backbone_atoms: &atoms,
            chi_frame: None,
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: None,
            global_lddt: None,
            target_aligned_ascii: Some(b"WV"),
            target_label: Some("ShortTarget"),
            provenance: None,
        });
        assert_eq!(overhang_cif.emitted_residue_count, 2);
        assert!(overhang_cif.content.contains("1 1 TRP n\n1 2 VAL n\n"));
        assert!(!overhang_cif.content.contains("PHE"));
        assert!(!overhang_cif.content.contains("LYS"));

        // (b) Sliced Native export (2..=4) retains full 4-aa _entity_poly_seq and label_seq_id = 2, 3, 4
        let sliced_native_cif = format_structure_export(&StructureExportSpec {
            format: ExportFormat::Mmcif,
            atom_scope: ExportAtomScope::CaTrace,
            b_factor_mode: ExportBFactorMode::Lddt,
            sequence_mode: ExportSequenceMode::Native,
            start_1based: 2,
            end_1based: 4,
            include_provenance: true,
            accession: "NAT_SLICE",
            title: "Native sliced export",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 21,
            native_residues: &seq,
            backbone_atoms: &atoms,
            chi_frame: None,
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: Some(&lddt),
            global_lddt: Some(0.865),
            target_aligned_ascii: None,
            target_label: None,
            provenance: None,
        });
        assert_eq!(sliced_native_cif.emitted_residue_count, 3);
        assert!(
            sliced_native_cif
                .content
                .contains("1 1 GLY n\n1 2 VAL n\n1 3 PHE n\n1 4 LYS n\n")
        );
        assert!(
            sliced_native_cif
                .content
                .contains("ATOM 1 C CA . VAL A 1 2 ?")
        );
        assert!(
            sliced_native_cif
                .content
                .contains("ATOM 3 C CA . LYS A 1 4 ?")
        );
        assert!(sliced_native_cif.content.contains("1 1 A 2 VAL 1 88.00\n"));
        assert!(sliced_native_cif.content.contains("3 1 A 4 LYS 1 91.00\n"));
    }

    #[test]
    fn threaded_construct_sliced_polymer_parity_and_break_annotations() {
        let seq = [Residue::G, Residue::V, Residue::F, Residue::K];
        let frame = sample_frame(&seq);
        let atoms = frame.reconstruct_full(&seq).expect("backbone");
        let lddt = [0.95_f32, 0.88, 0.72, 0.91];

        // Sliced ThreadedConstruct (2..=4 on "WV-K") retains full 3-aa construct _entity_poly_seq
        // (1 TRP, 2 VAL, 3 LYS), emits label_seq_id = 2 (VAL) and 3 (LYS), and annotates the
        // unclosed spatial gap across deleted PHE(idx0=2)!
        let sliced_threaded_cif = format_structure_export(&StructureExportSpec {
            format: ExportFormat::Mmcif,
            atom_scope: ExportAtomScope::CaTrace,
            b_factor_mode: ExportBFactorMode::Lddt,
            sequence_mode: ExportSequenceMode::ThreadedConstruct,
            start_1based: 2,
            end_1based: 4,
            include_provenance: true,
            accession: "THR_SLICE",
            title: "Threaded sliced export",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 10,
            native_residues: &seq,
            backbone_atoms: &atoms,
            chi_frame: None,
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: Some(&lddt),
            global_lddt: Some(0.865),
            target_aligned_ascii: Some(b"WV-K"),
            target_label: Some("Construct_Gap"),
            provenance: None,
        });
        assert_eq!(sliced_threaded_cif.emitted_residue_count, 2);
        assert!(
            sliced_threaded_cif
                .content
                .contains("1 1 TRP n\n1 2 VAL n\n1 3 LYS n\n")
        );
        assert!(
            sliced_threaded_cif
                .content
                .contains("ATOM 1 C CA . VAL A 1 2 ?")
        );
        assert!(
            sliced_threaded_cif
                .content
                .contains("ATOM 2 C CA . LYS A 1 3 ?")
        );
        assert!(
            sliced_threaded_cif
                .content
                .contains("1 1 A 2 VAL 1 88.00\n")
        );
        assert!(
            sliced_threaded_cif
                .content
                .contains("2 1 A 3 LYS 1 91.00\n")
        );
        assert!(
            sliced_threaded_cif
                .content
                .contains("_pvault_construct.unclosed_backbone_breaks 'VAL11->LYS13:")
        );

        let sliced_threaded_pdb = format_structure_export(&StructureExportSpec {
            format: ExportFormat::Pdb,
            atom_scope: ExportAtomScope::CaTrace,
            b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
            sequence_mode: ExportSequenceMode::ThreadedConstruct,
            start_1based: 2,
            end_1based: 4,
            include_provenance: true,
            accession: "THR_SLICE",
            title: "Threaded sliced PDB",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 10,
            native_residues: &seq,
            backbone_atoms: &atoms,
            chi_frame: None,
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: None,
            global_lddt: None,
            target_aligned_ascii: Some(b"WV-K"),
            target_label: Some("Construct_Gap"),
            provenance: None,
        });
        assert!(sliced_threaded_pdb.content.contains("REMARK 465"));
        assert!(
            sliced_threaded_pdb
                .content
                .contains("REMARK 300 UNCLOSED_BACKBONE_BREAKS: 1")
        );
    }

    #[test]
    fn test_export_advances_resseq_across_polymer_gap_runs_and_empty_threaded_target() {
        use crate::nerf::synthesize_ideal_backbone;
        use pvault_core::types::PolymerGapRun;
        use std::f32::consts::PI;

        let seq = vec![Residue::A; 10];
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 10];
        let mut atoms = synthesize_ideal_backbone(&seq, &angles);
        for at in &mut atoms[6..] {
            for pt in [&mut at.n, &mut at.ca, &mut at.c, &mut at.o, &mut at.cb] {
                pt[0] += 18.0;
            }
        }
        let gaps = [PolymerGapRun {
            atom_idx: 6,
            missing_residues: 12,
        }];
        let frame = AnchoredTorsionFrame::from_cartesian_with_gaps(&seq, &atoms, None, &gaps)
            .expect("frame");

        let pdb_prov = format_pdb_with_provenance(&PdbExportSpec {
            accession: "GAP_EXP",
            description: "Gap export test",
            residues: &seq,
            frame: &frame,
            span_start_1based: 1,
            temp_factors: ExportTempFactorTrack::Unannotated,
            provenance: None,
        })
        .expect("format_pdb");
        assert!(pdb_prov.contains("ALA A   6 "));
        assert!(pdb_prov.contains("ALA A  19 "));
        assert!(!pdb_prov.contains("ALA A   7 "));

        let native_cif = format_structure_export(&StructureExportSpec {
            format: ExportFormat::Mmcif,
            atom_scope: ExportAtomScope::CaTrace,
            b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
            sequence_mode: ExportSequenceMode::Native,
            start_1based: 1,
            end_1based: 10,
            include_provenance: false,
            accession: "GAP_EXP",
            title: "Gap mmCIF",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 1,
            native_residues: &seq,
            backbone_atoms: &atoms,
            chi_frame: Some(&frame),
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: None,
            global_lddt: None,
            target_aligned_ascii: None,
            target_label: None,
            provenance: None,
        });
        assert!(native_cif.content.contains("1 6 ALA n\n1 19 ALA n\n"));
        assert!(native_cif.content.contains("ALA A 1 19 ?"));

        // [MEDIUM-8]: empty target_aligned_ascii = Some(b"") in ThreadedConstruct must emit 0 residues
        let empty_threaded = format_structure_export(&StructureExportSpec {
            format: ExportFormat::Pdb,
            atom_scope: ExportAtomScope::CaTrace,
            b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
            sequence_mode: ExportSequenceMode::ThreadedConstruct,
            start_1based: 1,
            end_1based: 10,
            include_provenance: false,
            accession: "EMPTY_THR",
            title: "Empty target",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 1,
            native_residues: &seq,
            backbone_atoms: &atoms,
            chi_frame: Some(&frame),
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: None,
            global_lddt: None,
            target_aligned_ascii: Some(b""),
            target_label: Some("Empty"),
            provenance: None,
        });
        assert_eq!(empty_threaded.emitted_residue_count, 0);
        assert_eq!(empty_threaded.emitted_atom_count, 0);
    }

    fn export_spec_for_parity<'a>(
        format: ExportFormat,
        atom_scope: ExportAtomScope,
        sequence_mode: ExportSequenceMode,
        native_residues: &'a [Residue],
        backbone_atoms: &'a [crate::nerf::BackboneResidueAtoms],
        chi_frame: Option<&'a AnchoredTorsionFrame>,
        target_aligned_ascii: Option<&'a [u8]>,
    ) -> StructureExportSpec<'a> {
        StructureExportSpec {
            format,
            atom_scope,
            b_factor_mode: ExportBFactorMode::PlddtOrBFactor,
            sequence_mode,
            start_1based: 1,
            end_1based: native_residues.len(),
            include_provenance: false,
            accession: "FASTPATH_TEST",
            title: "Fastpath parity",
            chain_id: "A",
            coordinate_source: "p3d",
            domain_start_1based: 5,
            native_residues,
            backbone_atoms,
            chi_frame,
            temp_factors: ExportTempFactorTrack::Unannotated,
            shannon_entropies: None,
            per_residue_lddt: None,
            global_lddt: None,
            target_aligned_ascii,
            target_label: Some("T1"),
            provenance: None,
        }
    }

    #[test]
    fn catrace_and_heavy_backbone_atoms_match_full_reconstruction_bit_identically() {
        let native = [
            Residue::G,
            Residue::P,
            Residue::W,
            Residue::A,
            Residue::B,
            Residue::Z,
            Residue::J,
            Residue::O,
            Residue::X,
            Residue::K,
        ];
        let frame = sample_frame(&native);
        let mut atoms = frame.reconstruct_full(&native).expect("backbone");
        // Collapse native Gly(0) CB onto CA so threading a non-Gly exercises resolve_non_gly_cb.
        atoms[0].cb = atoms[0].ca;

        let mut chi_buf = [0.0_f32; 4];
        for (idx0, &active_res) in native.iter().enumerate() {
            let col_u16 = u16::try_from(idx0).expect("u16");
            let q_slice = frame.chi_angles(idx0);
            let cnt = q_slice.len().min(4);
            for (dst, q) in chi_buf.iter_mut().zip(q_slice.iter().take(cnt)) {
                *dst = q.to_radians();
            }
            let chis_opt = (cnt > 0).then_some(&chi_buf[..cnt]);
            let full = reconstruct_residue_heavy_atoms(active_res, col_u16, &atoms[idx0], chis_opt);
            let full_slice = full.atom_slice();

            let ca_fast = ca_placed_heavy_atom(col_u16, atoms[idx0].ca);
            assert_eq!(ca_fast, full_slice[1], "CaTrace mismatch at {idx0}");

            let hb_fast = reconstruct_residue_heavy_backbone(active_res, col_u16, &atoms[idx0]);
            let expected_cap = if active_res == Residue::G { 4 } else { 5 };
            assert_eq!(
                hb_fast.atom_slice(),
                &full_slice[..full_slice.len().min(expected_cap)],
                "HeavyBackbone mismatch at {idx0} ({active_res:?})"
            );
        }
    }

    fn export_atom_tail(fmt: ExportFormat, line: &str) -> &str {
        match fmt {
            ExportFormat::Pdb => &line[12..],
            ExportFormat::Mmcif => line
                .split_once(' ')
                .and_then(|(_, rest)| rest.split_once(' '))
                .map_or(line, |(_, tail)| tail),
        }
    }

    fn export_is_ca_line(fmt: ExportFormat, line: &str) -> bool {
        match fmt {
            ExportFormat::Pdb => &line[12..16] == " CA ",
            ExportFormat::Mmcif => line.split_whitespace().nth(3) == Some("CA"),
        }
    }

    fn export_is_hb_line(fmt: ExportFormat, line: &str) -> bool {
        match fmt {
            ExportFormat::Pdb => {
                matches!(&line[12..16], " N  " | " CA " | " C  " | " O  " | " CB ")
            }
            ExportFormat::Mmcif => line
                .split_whitespace()
                .nth(3)
                .is_some_and(|a| matches!(a, "N" | "CA" | "C" | "O" | "CB")),
        }
    }

    #[test]
    fn gapped_pdb_and_mmcif_exports_match_across_scopes_and_threading() {
        let native = [
            Residue::G,
            Residue::P,
            Residue::W,
            Residue::A,
            Residue::B,
            Residue::Z,
            Residue::J,
            Residue::O,
            Residue::X,
            Residue::K,
        ];
        let mut frame = sample_frame(&native);
        // Inject an internal polymer gap so polymer_offset_0based(idx0) != idx0 is verified on all scopes.
        frame.gap_runs.push(pvault_core::types::PolymerGapRun {
            atom_idx: 3,
            missing_residues: 9,
        });
        let mut atoms = frame.reconstruct_full(&native).expect("backbone");
        atoms[0].cb = atoms[0].ca;
        let target = b"WPGA-ZXOKR";

        for fmt in [ExportFormat::Pdb, ExportFormat::Mmcif] {
            for seq_mode in [
                ExportSequenceMode::Native,
                ExportSequenceMode::ThreadedConstruct,
            ] {
                let ca_out = format_structure_export(&export_spec_for_parity(
                    fmt,
                    ExportAtomScope::CaTrace,
                    seq_mode,
                    &native,
                    &atoms,
                    Some(&frame),
                    Some(target),
                ));
                let hb_out = format_structure_export(&export_spec_for_parity(
                    fmt,
                    ExportAtomScope::HeavyBackbone,
                    seq_mode,
                    &native,
                    &atoms,
                    Some(&frame),
                    Some(target),
                ));
                let all_out = format_structure_export(&export_spec_for_parity(
                    fmt,
                    ExportAtomScope::AllAtom,
                    seq_mode,
                    &native,
                    &atoms,
                    Some(&frame),
                    Some(target),
                ));

                assert_eq!(ca_out.emitted_residue_count, all_out.emitted_residue_count);
                assert_eq!(hb_out.emitted_residue_count, all_out.emitted_residue_count);

                let ca_tails: Vec<&str> = ca_out
                    .content
                    .lines()
                    .filter(|l| l.starts_with("ATOM") && export_is_ca_line(fmt, l))
                    .map(|l| export_atom_tail(fmt, l))
                    .collect();
                let all_ca_tails: Vec<&str> = all_out
                    .content
                    .lines()
                    .filter(|l| l.starts_with("ATOM") && export_is_ca_line(fmt, l))
                    .map(|l| export_atom_tail(fmt, l))
                    .collect();
                assert_eq!(ca_tails, all_ca_tails);

                let hb_tails: Vec<&str> = hb_out
                    .content
                    .lines()
                    .filter(|l| l.starts_with("ATOM"))
                    .map(|l| export_atom_tail(fmt, l))
                    .collect();
                let all_hb_tails: Vec<&str> = all_out
                    .content
                    .lines()
                    .filter(|l| l.starts_with("ATOM") && export_is_hb_line(fmt, l))
                    .map(|l| export_atom_tail(fmt, l))
                    .collect();
                assert_eq!(hb_tails, all_hb_tails);
            }
        }
    }
}
