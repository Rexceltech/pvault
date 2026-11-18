//! 80-Column Provenance-Stamped & Unified `.pdb` Coordinate Writers
//! (`pvault_3d::export::pdb_writer`).

use super::reconstruct::PreparedExportPayload;
use super::{
    ExportProvenanceInfo, PdbExportSpec, StructureExportSpec, sanitize_chain_code,
    sanitize_mmcif_entry_id, sanitize_structure_header_text,
};
use crate::pdb_residues::{encode_hybrid36_i32_4, encode_hybrid36_u32_5, residue_to_three_letter};
use crate::sidechain::{PlacedHeavyAtom, reconstruct_residue_heavy_atoms};
use pvault_core::types::DatasetProvenance;
use std::fmt::Write as _;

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

#[inline]
pub(super) fn format_pdb_export_lines(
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
