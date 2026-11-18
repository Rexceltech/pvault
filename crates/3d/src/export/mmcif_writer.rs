//! Unified `.cif` (`mmCIF`) & Multi-Chain `ColabFold` Template `.cif` Writers
//! (`pvault_3d::export::mmcif_writer`).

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
use pvault_core::types::Residue;
use std::fmt::Write as _;

#[inline]
pub(super) fn format_mmcif_export_lines(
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
