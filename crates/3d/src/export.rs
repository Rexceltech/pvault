//! Provenance-Stamped `.pdb` & `ColabFold` / `HHsearch` Template `.cif` (`mmCIF`) Exporters
//! (`pvault_3d::export`).

use crate::nerf::AnchoredTorsionFrame;
use pvault_core::types::{DatasetProvenance, Residue};
use std::fmt::Write as _;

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

/// Cohesive specification for exporting an explicit atomistic `.pdb` file with Section 0 provenance
/// attribution.
#[derive(Copy, Clone, Debug)]
pub struct PdbExportSpec<'a> {
    pub accession: &'a str,
    pub description: &'a str,
    pub residues: &'a [Residue],
    pub frame: &'a AnchoredTorsionFrame,
    pub span_start_1based: u16,
    pub mean_plddt: u8,
    pub provenance: Option<&'a DatasetProvenance>,
}

/// Formats reconstructed Cartesian `(N, CA, C, O, CB)` coordinates into standard 80-column `.pdb`
/// format with `REMARK 800` license & Section 0 cryptographic provenance attribution.
pub fn format_pdb_with_provenance(spec: &PdbExportSpec<'_>) -> anyhow::Result<String> {
    let atoms = spec.frame.reconstruct_full(spec.residues)?;
    let mut out = String::with_capacity(512 + atoms.len() * 420);

    let id_code: String = spec.accession.chars().take(12).collect();
    let _ = writeln!(
        out,
        "HEADER    PVAULT 3D STRUCTURE EXPORT              {id_code}"
    );
    if !spec.description.is_empty() {
        let clean_desc: String = spec.description.chars().take(68).collect();
        let _ = writeln!(out, "TITLE     {clean_desc}");
    }

    if let Some(prov) = spec.provenance {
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

    let mut serial: u32 = 1;
    let b_val = f32::from(spec.mean_plddt);
    let base_seq = i32::from(spec.span_start_1based.max(1));

    for (idx, (&res, bb)) in spec.residues.iter().zip(atoms.iter()).enumerate() {
        let res_name = residue_to_three_letter(res);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Residue index fits in i32"
        )]
        let res_seq = base_seq + (idx as i32);

        let emit_atom = |buf: &mut String,
                         ser: &mut u32,
                         atom_lbl: &str,
                         element: &str,
                         xyz: [f32; 3]| {
            let s = (*ser).min(99_999);
            let r = res_seq.clamp(-999, 9999);
            let _ = writeln!(
                buf,
                "ATOM  {s:>5} {atom_lbl:<4} {res_name:>3} A{r:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00{:>6.2}          {element:>2}",
                xyz[0], xyz[1], xyz[2], b_val
            );
            *ser += 1;
        };

        emit_atom(&mut out, &mut serial, " N  ", "N", bb.n);
        emit_atom(&mut out, &mut serial, " CA ", "C", bb.ca);
        emit_atom(&mut out, &mut serial, " C  ", "C", bb.c);
        emit_atom(&mut out, &mut serial, " O  ", "O", bb.o);
        if res != Residue::G {
            emit_atom(&mut out, &mut serial, " CB ", "C", bb.cb);
        }
    }

    let _ = writeln!(out, "TER   {:>5}", serial.min(99_999));
    let _ = writeln!(out, "END");
    Ok(out)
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
    pub mean_plddt: u8,
}

/// Formats reconstructed Cartesian `(N, CA, C, O, CB)` coordinates into a standards-compliant
/// `mmCIF` (`.cif`) template file for `ColabFold` / `AlphaFold2`.
pub fn format_mmcif_template(spec: &MmcifTemplateExportSpec<'_>) -> anyhow::Result<String> {
    let atoms = spec.frame.reconstruct_full(spec.residues)?;
    let mut out = String::with_capacity(768 + atoms.len() * 480);

    let clean_id: String = spec
        .template_id
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(16)
        .collect();
    let entry_id = if clean_id.is_empty() {
        "TMPL"
    } else {
        clean_id.as_str()
    };
    let chain_id = if spec.chain_id.trim().is_empty() {
        "A"
    } else {
        spec.chain_id.trim()
    };

    let _ = writeln!(out, "data_{entry_id}");
    let _ = writeln!(out, "#");
    let _ = writeln!(out, "_entry.id {entry_id}");
    if !spec.accession.is_empty() {
        let _ = writeln!(
            out,
            "_ma_target_ref_db_details.db_accession {}",
            spec.accession
        );
    }
    if !spec.description.is_empty() {
        let escaped = spec.description.replace('\'', "");
        let _ = writeln!(out, "_struct.title '{escaped}'");
    }
    let _ = writeln!(out, "#");
    let _ = writeln!(out, "loop_");
    let _ = writeln!(out, "_entity_poly_seq.entity_id");
    let _ = writeln!(out, "_entity_poly_seq.num");
    let _ = writeln!(out, "_entity_poly_seq.mon_id");
    for (idx, &res) in spec.residues.iter().enumerate() {
        let comp = residue_to_three_letter(res);
        let _ = writeln!(out, "1 {} {comp}", idx + 1);
    }
    let _ = writeln!(out, "#");
    let _ = writeln!(out, "loop_");
    let _ = writeln!(out, "_atom_site.group_PDB");
    let _ = writeln!(out, "_atom_site.id");
    let _ = writeln!(out, "_atom_site.type_symbol");
    let _ = writeln!(out, "_atom_site.label_atom_id");
    let _ = writeln!(out, "_atom_site.label_alt_id");
    let _ = writeln!(out, "_atom_site.label_comp_id");
    let _ = writeln!(out, "_atom_site.label_asym_id");
    let _ = writeln!(out, "_atom_site.label_entity_id");
    let _ = writeln!(out, "_atom_site.label_seq_id");
    let _ = writeln!(out, "_atom_site.pdbx_PDB_ins_code");
    let _ = writeln!(out, "_atom_site.Cartn_x");
    let _ = writeln!(out, "_atom_site.Cartn_y");
    let _ = writeln!(out, "_atom_site.Cartn_z");
    let _ = writeln!(out, "_atom_site.occupancy");
    let _ = writeln!(out, "_atom_site.B_iso_or_equiv");
    let _ = writeln!(out, "_atom_site.auth_seq_id");
    let _ = writeln!(out, "_atom_site.auth_comp_id");
    let _ = writeln!(out, "_atom_site.auth_asym_id");
    let _ = writeln!(out, "_atom_site.auth_atom_id");
    let _ = writeln!(out, "_atom_site.pdbx_PDB_model_num");

    let mut serial: u32 = 1;
    let b_val = f32::from(spec.mean_plddt);
    let base_auth_seq = u32::from(spec.span_start_1based.max(1));

    for (idx, (&res, bb)) in spec.residues.iter().zip(atoms.iter()).enumerate() {
        let comp = residue_to_three_letter(res);
        let label_seq = idx + 1;
        #[expect(clippy::cast_possible_truncation, reason = "Residue index fits in u32")]
        let auth_seq = base_auth_seq + (idx as u32);

        let emit_row = |buf: &mut String,
                        ser: &mut u32,
                        atom_name: &str,
                        elem: &str,
                        xyz: [f32; 3]| {
            let _ = writeln!(
                buf,
                "ATOM {ser} {elem} {atom_name} . {comp} {chain_id} 1 {label_seq} ? {:.3} {:.3} {:.3} 1.00 {b_val:.2} {auth_seq} {comp} {chain_id} {atom_name} 1",
                xyz[0], xyz[1], xyz[2]
            );
            *ser += 1;
        };

        emit_row(&mut out, &mut serial, "N", "N", bb.n);
        emit_row(&mut out, &mut serial, "CA", "C", bb.ca);
        emit_row(&mut out, &mut serial, "C", "C", bb.c);
        emit_row(&mut out, &mut serial, "O", "O", bb.o);
        if res != Residue::G {
            emit_row(&mut out, &mut serial, "CB", "C", bb.cb);
        }
    }
    let _ = writeln!(out, "#");
    Ok(out)
}
