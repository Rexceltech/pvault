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

/// Cohesive specification for a single chain slice inside a multi-chain `mmCIF` template (`INV-CF-QUATERNARY-EXP-5`).
#[derive(Copy, Clone, Debug)]
pub struct MmcifChainSliceSpec<'a> {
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
    let single = [MmcifChainSliceSpec {
        chain_id: spec.chain_id,
        accession: spec.accession,
        description: spec.description,
        residues: spec.residues,
        frame: spec.frame,
        span_start_1based: spec.span_start_1based,
        mean_plddt: spec.mean_plddt,
    }];
    format_multichain_mmcif_template(spec.template_id, &single)
}

/// Formats one or more domain-sliced chains sharing a 4-character PDB `template_id` into a single
/// standards-compliant multi-chain `mmCIF` (`.cif`) template file (`INV-CF-QUATERNARY-EXP-5`).
pub fn format_multichain_mmcif_template(
    template_id: &str,
    chains: &[MmcifChainSliceSpec<'_>],
) -> anyhow::Result<String> {
    let mut reconstructed = Vec::with_capacity(chains.len());
    let mut total_atoms = 0usize;
    for chain in chains {
        let atoms = chain.frame.reconstruct_full(chain.residues)?;
        total_atoms = total_atoms.saturating_add(atoms.len());
        reconstructed.push(atoms);
    }

    let mut out = String::with_capacity(768 + total_atoms * 480);
    write_mmcif_template_preamble(&mut out, template_id, chains);

    let mut serial: u32 = 1;
    for (chain_idx, (chain, atoms)) in chains.iter().zip(reconstructed.iter()).enumerate() {
        let entity_id = chain_idx + 1;
        let chain_id = if chain.chain_id.trim().is_empty() {
            "A"
        } else {
            chain.chain_id.trim()
        };
        let b_val = f32::from(chain.mean_plddt);
        let base_auth_seq = u32::from(chain.span_start_1based.max(1));

        for (idx, (&res, bb)) in chain.residues.iter().zip(atoms.iter()).enumerate() {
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
                    "ATOM {ser} {elem} {atom_name} . {comp} {chain_id} {entity_id} {label_seq} ? {:.3} {:.3} {:.3} 1.00 {b_val:.2} {auth_seq} {comp} {chain_id} {atom_name} 1",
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
    use super::{MmcifChainSliceSpec, format_multichain_mmcif_template};
    use crate::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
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
                    mean_plddt: 95,
                },
                MmcifChainSliceSpec {
                    chain_id: "B",
                    accession: "1ABC_B",
                    description: "Quaternary complex chain B",
                    residues: &res_b,
                    frame: &frame_b,
                    span_start_1based: 10,
                    mean_plddt: 92,
                },
            ],
        )
        .expect("multichain mmCIF formatting succeeds");

        assert!(cif.contains("data_1abc\n"));
        assert!(cif.contains("1 1 MET\n1 2 ALA\n1 3 GLY\n2 1 VAL\n2 2 LEU\n"));
        assert!(cif.contains("ATOM 1 N N . MET A 1 1 ?"));
        assert!(cif.contains("ATOM 15 N N . VAL B 2 1 ?"));
        assert!(cif.contains("92.00 10 VAL B N 1"));
    }
}
