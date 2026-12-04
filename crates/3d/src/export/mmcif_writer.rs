//! Unified `.cif` (`mmCIF`) & Multi-Chain `ColabFold` Template `.cif` Writers
//! (`pvault_3d::export::mmcif_writer`).
//!
//! Emits PDBx/mmCIF files compliant with `AlphaFold2` / `ColabFold`
//! `alphafold/data/mmcif_parsing.py` (`INV-MMCIF-AF2-SCHEMA-1`, `INV-MMCIF-REVDATE-AND-RES-2`),
//! including `_pdbx_audit_revision_history`, `_refine.ls_d_res_high`, `_chem_comp`,
//! `_entity`, `_entity_poly`, `_entity_poly_seq` (with `hetero = n`), `_struct_asym`, and
//! 20-column `_atom_site`.

use super::reconstruct::{
    PreparedExportPayload, PreparedExportResidue, ReconstructedMmcifSegment,
    reconstruct_chain_active_segments,
};
use super::{
    ExportProvenanceInfo, ExportSequenceMode, MmcifChainSliceSpec, MmcifTemplateExportSpec,
    StructureExportSpec, sanitize_chain_code, sanitize_mmcif_entry_id,
    sanitize_structure_header_text,
};
use crate::pdb_residues::residue_to_three_letter;
use crate::sidechain::{
    frame_has_authentic_sidechain_chis, reconstruct_modeled_residue_heavy_atoms,
};
use pvault_core::types::{ExperimentalResolution, Residue};
use std::collections::HashSet;
use std::fmt::Write as _;

/// Canonical ISO-8601 fallback release date emitted in `_pdbx_audit_revision_history.revision_date`
/// when `.p3d` carries no stored release date (`re_ingest_required = false`; passes every
/// `AlphaFold2` / `ColabFold` `--max_template_date` filter).
pub const DEFAULT_MMCIF_REVISION_DATE: &str = "1970-01-01";

const MMCIF_SEQ_WRAP_COLS: usize = 80;

/// Optional `AlphaFold2` `mmcif_parsing.py` entry-level metadata for `mmCIF` template exports
/// (`INV-MMCIF-AF2-SCHEMA-1`, `INV-MMCIF-REVDATE-AND-RES-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MmcifTemplateMetadata<'a> {
    /// Optional crystallographic/cryo-EM resolution (`_refine.ls_d_res_high`, e.g. `1.80`; `?` when `None`).
    pub resolution: Option<ExperimentalResolution>,
    /// Optional ISO-8601 `YYYY-MM-DD` release date (`_pdbx_audit_revision_history.revision_date`);
    /// falls back to [`DEFAULT_MMCIF_REVISION_DATE`] (`"1970-01-01"`) when `None` or invalid.
    pub revision_date: Option<&'a str>,
}

const fn parse_ascii_digits(bytes: &[u8]) -> Option<u16> {
    let mut acc: u16 = 0;
    let mut idx = 0;
    while idx < bytes.len() {
        let b = bytes[idx];
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc * 10 + (b - b'0') as u16;
        idx += 1;
    }
    Some(acc)
}

const fn is_leap_year(year: u16) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

/// Strictly validates a 10-byte ASCII ISO-8601 calendar date (`YYYY-MM-DD`, years `1900..=2999`).
#[must_use]
const fn is_valid_iso8601_date(raw: &str) -> bool {
    let b = raw.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    let Some(year) = parse_ascii_digits(&[b[0], b[1], b[2], b[3]]) else {
        return false;
    };
    let Some(month) = parse_ascii_digits(&[b[5], b[6]]) else {
        return false;
    };
    let Some(day) = parse_ascii_digits(&[b[8], b[9]]) else {
        return false;
    };
    if year < 1900 || year > 2999 || month < 1 || month > 12 || day < 1 {
        return false;
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    day <= max_day
}

#[inline]
const fn resolve_mmcif_revision_date(raw: Option<&str>) -> &str {
    match raw {
        Some(date) if is_valid_iso8601_date(date) => date,
        _ => DEFAULT_MMCIF_REVISION_DATE,
    }
}

#[inline]
fn format_resolution_token(resolution: Option<ExperimentalResolution>) -> String {
    match resolution {
        Some(res) => {
            let h = res.hundredths();
            format!("{}.{:02}", h / 100, h % 100)
        }
        None => "?".to_owned(),
    }
}

#[inline]
const fn chem_comp_type_for_residue(res: Residue) -> &'static str {
    match res {
        Residue::G => "'peptide linking'",
        _ => "'L-peptide linking'",
    }
}

#[inline]
fn residue_present_bitmask(residues: impl IntoIterator<Item = Residue>) -> u32 {
    let mut mask = 0u32;
    for res in residues {
        mask |= 1u32 << (res as u8);
    }
    mask
}

#[inline]
fn is_safe_unquoted_star_token(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if matches!(
        first,
        b'_' | b'$' | b'#' | b';' | b'[' | b']' | b'\'' | b'"'
    ) {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b > b' ' && b <= b'~' && !matches!(b, b'\'' | b'"'))
}

fn append_canonical_seq_lines(lines: &mut Vec<String>, prefix: &str, seq: &str) {
    if seq.is_empty() {
        lines.push(format!("{prefix} ?"));
    } else if seq.len() <= MMCIF_SEQ_WRAP_COLS {
        lines.push(format!("{prefix} {seq}"));
    } else {
        lines.push(prefix.to_owned());
        let mut offset = 0usize;
        while offset < seq.len() {
            let end = (offset + MMCIF_SEQ_WRAP_COLS).min(seq.len());
            let chunk = &seq[offset..end];
            if offset == 0 {
                lines.push(format!(";{chunk}"));
            } else {
                lines.push(chunk.to_owned());
            }
            offset = end;
        }
        lines.push(";".to_owned());
    }
}

fn write_canonical_seq_row(out: &mut String, prefix: &str, seq: &str) {
    if seq.is_empty() {
        let _ = writeln!(out, "{prefix} ?");
    } else if seq.len() <= MMCIF_SEQ_WRAP_COLS {
        let _ = writeln!(out, "{prefix} {seq}");
    } else {
        let _ = writeln!(out, "{prefix}");
        let mut offset = 0usize;
        while offset < seq.len() {
            let end = (offset + MMCIF_SEQ_WRAP_COLS).min(seq.len());
            let chunk = &seq[offset..end];
            if offset == 0 {
                let _ = writeln!(out, ";{chunk}");
            } else {
                let _ = writeln!(out, "{chunk}");
            }
            offset = end;
        }
        let _ = writeln!(out, ";");
    }
}

fn append_export_scalar_headers(
    lines: &mut Vec<String>,
    spec: &StructureExportSpec<'_>,
    prepared: &PreparedExportPayload,
    start_1based: usize,
    end_1based: usize,
) {
    let raw_acc = if spec.accession.trim().is_empty() {
        "PVAULT_3D"
    } else {
        spec.accession.trim()
    };
    let entry_id = sanitize_mmcif_entry_id(raw_acc);
    let fallback_title = format!("Rexceltech pvault 3D Structure {raw_acc}");
    let clean_title = sanitize_structure_header_text(
        if spec.title.trim().is_empty() {
            &fallback_title
        } else {
            spec.title
        },
        120,
    );

    lines.push(format!("data_{entry_id}"));
    lines.push("#".to_owned());
    lines.push(format!("_entry.id {entry_id}"));
    lines.push("_pdbx_audit_revision_history.ordinal 1".to_owned());
    lines.push(format!(
        "_pdbx_audit_revision_history.revision_date {DEFAULT_MMCIF_REVISION_DATE}"
    ));
    lines.push("_refine.ls_d_res_high ?".to_owned());
    lines.push(format!("_struct.entry_id {entry_id}"));
    lines.push(format!("_struct.title '{clean_title}'"));
    lines.push(format!(
        "_struct.pdbx_descriptor 'Residues {start_1based}..{end_1based} ({} aa) | B-factor: {}'",
        prepared.records.len(),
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
        append_mmcif_provenance_lines(lines, spec.provenance, spec.coordinate_source);
    }
}

fn append_single_chain_af2_entity_loops(
    lines: &mut Vec<String>,
    chain_id: &str,
    poly_seq_entries: &[(usize, Residue)],
) {
    let present_mask = residue_present_bitmask(poly_seq_entries.iter().map(|&(_, r)| r));
    if present_mask != 0 {
        lines.push("#".to_owned());
        lines.push("loop_".to_owned());
        lines.push("_chem_comp.id".to_owned());
        lines.push("_chem_comp.type".to_owned());
        for &res in &Residue::ALL {
            if (present_mask & (1u32 << (res as u8))) != 0 {
                lines.push(format!(
                    "{} {}",
                    residue_to_three_letter(res),
                    chem_comp_type_for_residue(res)
                ));
            }
        }
    }

    lines.push("#".to_owned());
    lines.push("loop_".to_owned());
    lines.push("_entity.id".to_owned());
    lines.push("_entity.type".to_owned());
    lines.push("1 polymer".to_owned());

    let one_letter: String = poly_seq_entries
        .iter()
        .map(|&(_, res)| res.to_char())
        .collect();
    lines.push("#".to_owned());
    lines.push("loop_".to_owned());
    lines.push("_entity_poly.entity_id".to_owned());
    lines.push("_entity_poly.type".to_owned());
    lines.push("_entity_poly.pdbx_strand_id".to_owned());
    lines.push("_entity_poly.pdbx_seq_one_letter_code_can".to_owned());
    let poly_prefix = format!("1 'polypeptide(L)' {chain_id}");
    append_canonical_seq_lines(lines, &poly_prefix, &one_letter);

    lines.push("#".to_owned());
    lines.push("loop_".to_owned());
    lines.push("_entity_poly_seq.entity_id".to_owned());
    lines.push("_entity_poly_seq.num".to_owned());
    lines.push("_entity_poly_seq.mon_id".to_owned());
    lines.push("_entity_poly_seq.hetero".to_owned());
    for &(poly_num, res) in poly_seq_entries {
        lines.push(format!("1 {poly_num} {} n", residue_to_three_letter(res)));
    }

    lines.push("#".to_owned());
    lines.push("loop_".to_owned());
    lines.push("_struct_asym.id".to_owned());
    lines.push("_struct_asym.entity_id".to_owned());
    lines.push(format!("{chain_id} 1"));
}

#[inline]
pub(super) fn format_mmcif_export_lines(
    spec: &StructureExportSpec<'_>,
    prepared: &PreparedExportPayload,
    start_1based: usize,
    end_1based: usize,
) -> (Vec<String>, usize) {
    let chain_id = sanitize_chain_code(spec.chain_id, 4);
    let mut lines =
        Vec::with_capacity(96 + prepared.poly_seq_entries.len() + prepared.records.len() * 12);
    append_export_scalar_headers(&mut lines, spec, prepared, start_1based, end_1based);
    append_single_chain_af2_entity_loops(&mut lines, &chain_id, &prepared.poly_seq_entries);
    let atom_count = append_mmcif_atom_and_qa_loops(&mut lines, &prepared.records, &chain_id);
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

/// Formats reconstructed Cartesian heavy-atom coordinates (backbone + $C_\beta$ plus strictly
/// modeled contiguous sidechain `chi_1..chi_k` prefixes, with zero hallucinated Dunbrack
/// fallbacks) into a standards-compliant `mmCIF` (`.cif`) template file for `ColabFold` /
/// `AlphaFold2` using default metadata (`revision_date = "1970-01-01"`, `_refine.ls_d_res_high = ?`).
pub fn format_mmcif_template(spec: &MmcifTemplateExportSpec<'_>) -> anyhow::Result<String> {
    format_mmcif_template_with_metadata(spec, MmcifTemplateMetadata::default())
}

/// Formats reconstructed Cartesian heavy-atom coordinates (backbone + $C_\beta$ plus strictly
/// modeled contiguous sidechain `chi_1..chi_k` prefixes, with zero hallucinated Dunbrack
/// fallbacks) into a standards-compliant `mmCIF` (`.cif`) template file with explicit
/// [`MmcifTemplateMetadata`].
pub fn format_mmcif_template_with_metadata(
    spec: &MmcifTemplateExportSpec<'_>,
    metadata: MmcifTemplateMetadata<'_>,
) -> anyhow::Result<String> {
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
    format_multichain_mmcif_template_with_metadata(spec.template_id, &single, metadata)
}

fn append_mmcif_template_chain_atoms(
    out: &mut String,
    serial: &mut u32,
    entity_id: usize,
    sanitized_chain_id: &str,
    chain: &MmcifChainSliceSpec<'_>,
    segments: &[ReconstructedMmcifSegment],
) {
    let base_auth_seq = u32::from(chain.span_start_1based.max(1));
    let chain_len = chain.residues.len();

    for seg in segments {
        for (rel_idx, bb) in seg.atoms.iter().enumerate() {
            let idx0 = seg.start_idx0 + rel_idx;
            let res = chain.residues[idx0];
            let comp = residue_to_three_letter(res);
            let b_val = chain.temp_factors.value_at(idx0);
            let label_seq = idx0 + 1;
            let col_u16 = u16::try_from(idx0).unwrap_or(u16::MAX);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "0-based chain residue index fits in u32 (max chain len <= u16::MAX)"
            )]
            let auth_seq = base_auth_seq + (idx0 as u32);

            let heavy = reconstruct_modeled_residue_heavy_atoms(
                res,
                col_u16,
                bb,
                chain.frame,
                chain_len,
                idx0,
            );
            for atom in heavy.atom_slice() {
                let elem = atom.element.symbol();
                let atom_name = atom.cif_name;
                let xyz = atom.pos;
                let _ = writeln!(
                    out,
                    "ATOM {serial} {elem} {atom_name} . {comp} {sanitized_chain_id} {entity_id} {label_seq} ? {:.3} {:.3} {:.3} 1.00 {b_val:.2} {auth_seq} {comp} {sanitized_chain_id} {atom_name} 1",
                    xyz[0], xyz[1], xyz[2]
                );
                *serial += 1;
            }
        }
    }
}

/// Formats one or more chains sharing a 4-character PDB `template_id` into a single
/// `AlphaFold2` `mmcif_parsing.py`-compliant multi-chain `mmCIF` (`.cif`) template file
/// emitting backbone + $C_\beta$ plus strictly modeled contiguous sidechain heavy-atom prefixes
/// (zero hallucinated Dunbrack rotamers) using default metadata (`revision_date = "1970-01-01"`,
/// `_refine.ls_d_res_high = ?`) (`INV-CF-QUATERNARY-EXP-5`, `INV-CF-CIF-FULL-POLYMER-SEQ-1`,
/// `INV-MMCIF-AF2-SCHEMA-1`, `INV-CF-TEMPLATE-MODELED-SIDECHAINS-1`).
pub fn format_multichain_mmcif_template(
    template_id: &str,
    chains: &[MmcifChainSliceSpec<'_>],
) -> anyhow::Result<String> {
    format_multichain_mmcif_template_with_metadata(
        template_id,
        chains,
        MmcifTemplateMetadata::default(),
    )
}

/// Formats one or more chains sharing a 4-character PDB `template_id` into a single
/// `AlphaFold2` `mmcif_parsing.py`-compliant multi-chain `mmCIF` (`.cif`) template file
/// emitting backbone + $C_\beta$ plus strictly modeled contiguous sidechain heavy-atom prefixes
/// (zero hallucinated Dunbrack rotamers) with explicit [`MmcifTemplateMetadata`]
/// (`_refine.ls_d_res_high`, `_pdbx_audit_revision_history`)
/// (`INV-MMCIF-AF2-SCHEMA-1`, `INV-MMCIF-REVDATE-AND-RES-2`,
/// `INV-CF-TEMPLATE-MODELED-SIDECHAINS-1`).
pub fn format_multichain_mmcif_template_with_metadata(
    template_id: &str,
    chains: &[MmcifChainSliceSpec<'_>],
    metadata: MmcifTemplateMetadata<'_>,
) -> anyhow::Result<String> {
    if chains.is_empty() {
        anyhow::bail!("Cannot format mmCIF template '{template_id}' with zero chains");
    }

    let mut sanitized_chain_ids = Vec::with_capacity(chains.len());
    let mut seen_chain_ids = HashSet::with_capacity(chains.len());
    for chain in chains {
        let cid = sanitize_chain_code(chain.chain_id, 4);
        if !seen_chain_ids.insert(cid.clone()) {
            anyhow::bail!("Duplicate sanitized mmCIF chain_id '{cid}' in template '{template_id}'");
        }
        sanitized_chain_ids.push(cid);
    }

    let mut reconstructed = Vec::with_capacity(chains.len());
    let mut total_modeled_residues = 0usize;
    for chain in chains {
        let (segments, seg_residues) = reconstruct_chain_active_segments(chain)?;
        total_modeled_residues = total_modeled_residues.saturating_add(seg_residues);
        reconstructed.push(segments);
    }

    let has_modeled_sidechains = chains
        .iter()
        .any(|c| frame_has_authentic_sidechain_chis(c.frame, c.residues.len()));
    let bytes_per_residue = if has_modeled_sidechains { 800 } else { 480 };
    let full_poly_rows: usize = chains.iter().map(|c| c.residues.len()).sum();
    let mut out = String::with_capacity(
        1536 + full_poly_rows * 20 + total_modeled_residues * bytes_per_residue,
    );
    write_mmcif_template_preamble(
        &mut out,
        template_id,
        chains,
        &sanitized_chain_ids,
        metadata,
    );

    let mut serial: u32 = 1;
    for (chain_idx, ((chain, sanitized_cid), segments)) in chains
        .iter()
        .zip(sanitized_chain_ids.iter())
        .zip(reconstructed.iter())
        .enumerate()
    {
        append_mmcif_template_chain_atoms(
            &mut out,
            &mut serial,
            chain_idx + 1,
            sanitized_cid,
            chain,
            segments,
        );
    }
    let _ = writeln!(out, "#");
    Ok(out)
}

fn write_mmcif_template_scalar_header(
    out: &mut String,
    template_id: &str,
    first_chain: Option<&MmcifChainSliceSpec<'_>>,
    metadata: MmcifTemplateMetadata<'_>,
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
    let rev_date = resolve_mmcif_revision_date(metadata.revision_date);
    let res_token = format_resolution_token(metadata.resolution);

    let _ = writeln!(out, "data_{entry_id}");
    let _ = writeln!(out, "#");
    let _ = writeln!(out, "_entry.id {entry_id}");
    let _ = writeln!(out, "_pdbx_audit_revision_history.ordinal 1");
    let _ = writeln!(out, "_pdbx_audit_revision_history.revision_date {rev_date}");
    let _ = writeln!(out, "_refine.ls_d_res_high {res_token}");
    if let Some(first) = first_chain {
        let acc = first.accession.trim();
        if !acc.is_empty() {
            if is_safe_unquoted_star_token(acc) {
                let _ = writeln!(out, "_ma_target_ref_db_details.db_accession {acc}");
            } else {
                let sanitized = sanitize_structure_header_text(acc, 64);
                if !sanitized.is_empty() {
                    let _ = writeln!(out, "_ma_target_ref_db_details.db_accession '{sanitized}'");
                }
            }
        }
        if !first.description.trim().is_empty() {
            let escaped = sanitize_structure_header_text(first.description, 120);
            if !escaped.is_empty() {
                let _ = writeln!(out, "_struct.title '{escaped}'");
            }
        }
    }
}

fn write_mmcif_template_preamble(
    out: &mut String,
    template_id: &str,
    chains: &[MmcifChainSliceSpec<'_>],
    sanitized_chain_ids: &[String],
    metadata: MmcifTemplateMetadata<'_>,
) {
    write_mmcif_template_scalar_header(out, template_id, chains.first(), metadata);

    let present_mask =
        residue_present_bitmask(chains.iter().flat_map(|c| c.residues.iter().copied()));
    if present_mask != 0 {
        let _ = writeln!(out, "#\nloop_\n_chem_comp.id\n_chem_comp.type");
        for &res in &Residue::ALL {
            if (present_mask & (1u32 << (res as u8))) != 0 {
                let _ = writeln!(
                    out,
                    "{} {}",
                    residue_to_three_letter(res),
                    chem_comp_type_for_residue(res)
                );
            }
        }
    }

    let _ = writeln!(out, "#\nloop_\n_entity.id\n_entity.type");
    for chain_idx in 0..chains.len() {
        let _ = writeln!(out, "{} polymer", chain_idx + 1);
    }

    let _ = writeln!(
        out,
        "#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_strand_id\n_entity_poly.pdbx_seq_one_letter_code_can"
    );
    let mut seq_buf = String::new();
    for (chain_idx, (chain, cid)) in chains.iter().zip(sanitized_chain_ids.iter()).enumerate() {
        seq_buf.clear();
        seq_buf.reserve(chain.residues.len());
        for &res in chain.residues {
            seq_buf.push(res.to_char());
        }
        let prefix = format!("{} 'polypeptide(L)' {cid}", chain_idx + 1);
        write_canonical_seq_row(out, &prefix, &seq_buf);
    }

    let _ = writeln!(
        out,
        "#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n_entity_poly_seq.hetero"
    );
    for (chain_idx, chain) in chains.iter().enumerate() {
        let entity_id = chain_idx + 1;
        for (idx, &res) in chain.residues.iter().enumerate() {
            let comp = residue_to_three_letter(res);
            let _ = writeln!(out, "{entity_id} {} {comp} n", idx + 1);
        }
    }

    let _ = writeln!(out, "#\nloop_\n_struct_asym.id\n_struct_asym.entity_id");
    for (chain_idx, cid) in sanitized_chain_ids.iter().enumerate() {
        let _ = writeln!(out, "{cid} {}", chain_idx + 1);
    }

    let _ = writeln!(
        out,
        "#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num"
    );
}
