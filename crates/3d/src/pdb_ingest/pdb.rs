//! Single-Pass Legacy 80-Column `PDB` (`.pdb` / `.ent`) Coordinate Parser
//! (`pvault_3d::pdb_ingest::pdb`).

use super::{
    BackboneAtomSlot, ChainModelBuilder, ChiAtomSlot, ExtractedStructureMeta, HetatmHeavyAtom,
    ParsedStructureChain, group_builders_into_chains, is_coordinating_sidechain_atom_bytes,
    is_hydrogen_atom_bytes, is_primary_altloc_bytes, parse_f32_fast_bytes, parse_i32_fast_bytes,
    parse_three_letter_residue_bytes, resolve_or_create_builder_idx,
};
use pvault_core::types::{CofactorCode, ExperimentalResolution, MAX_HETATM_ATOMS_PER_ENTRY, TaxId};

#[inline]
fn apply_pdb_metadata_line(
    line: &str,
    meta: &mut ExtractedStructureMeta,
    current_model_num: &mut u16,
) {
    if line.starts_with("HEADER") {
        if line.len() >= 66 {
            let id_code = line[62..66].trim();
            if !id_code.is_empty() && id_code != "0000" && meta.entry_id.is_empty() {
                id_code.clone_into(&mut meta.entry_id);
            }
        }
    } else if let Some(sid_rest) = line.strip_prefix("REMARK  99 ASTRAL SCOPe-sid:") {
        let sid = sid_rest.trim();
        if !sid.is_empty() {
            sid.clone_into(&mut meta.entry_id);
        }
    } else if let Some(sccs_rest) = line.strip_prefix("REMARK  99 ASTRAL SCOPe-sccs:") {
        let sccs = sccs_rest.trim();
        if !sccs.is_empty() {
            sccs.clone_into(&mut meta.db_code);
            if !meta.title.is_empty() {
                meta.title.push(' ');
            }
            meta.title.push_str("SCOPe-sccs:");
            meta.title.push_str(sccs);
        }
    } else if let Some(src_pdb_rest) = line.strip_prefix("REMARK  99 ASTRAL Source-PDB:") {
        let src_pdb = src_pdb_rest.trim();
        if !src_pdb.is_empty() {
            if !meta.title.is_empty() {
                meta.title.push(' ');
            }
            meta.title.push_str("Source-PDB:");
            meta.title.push_str(src_pdb);
        }
    } else if let Some(rest) = line.strip_prefix("TITLE ") {
        let chunk = rest.get(4..).unwrap_or(rest).trim();
        if !chunk.is_empty() {
            if !meta.title.is_empty() {
                meta.title.push(' ');
            }
            meta.title.push_str(chunk);
        }
    } else if let Some(rest) = line.strip_prefix("SOURCE") {
        let body = rest.get(4..).unwrap_or(rest).trim();
        if let Some(tax_part) = body.strip_prefix("ORGANISM_TAXID:") {
            let digits = tax_part
                .trim()
                .trim_end_matches(';')
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap_or("");
            if meta.tax_id.is_none() {
                meta.tax_id = digits.parse::<u32>().ok().and_then(TaxId::new);
            }
        } else if let Some(org_part) = body.strip_prefix("ORGANISM_SCIENTIFIC:") {
            let org = org_part.trim().trim_end_matches(';').trim();
            if meta.organism_scientific.is_empty() && !org.is_empty() {
                org.clone_into(&mut meta.organism_scientific);
            }
        }
    } else if let Some(res_rest) = line.strip_prefix("REMARK   2 RESOLUTION.") {
        for tok in res_rest.split_ascii_whitespace() {
            if let Ok(ang) = tok.parse::<f32>() {
                meta.resolution = ExperimentalResolution::from_angstroms(ang);
                break;
            }
        }
    } else if line.starts_with("DBREF ") {
        let tokens: Vec<&str> = line.split_ascii_whitespace().collect();
        // Standard DBREF: DBREF <idCode> <chainID> <seqBegin> <insertBegin> <seqEnd> <insertEnd> <database> <dbAccession> <dbIdCode> <dbseqBegin> ...
        if tokens.len() >= 9 && (tokens[6] == "UNP" || tokens[6] == "SWS") {
            if meta.db_accession.is_empty() {
                tokens[7].clone_into(&mut meta.db_accession);
            }
            if meta.db_code.is_empty() {
                tokens[8].clone_into(&mut meta.db_code);
            }
            let chain_entry = meta.upsert_chain_mut(tokens[2]);
            if chain_entry.db_accession.is_empty() {
                tokens[7].clone_into(&mut chain_entry.db_accession);
            }
            if chain_entry.db_code.is_empty() {
                tokens[8].clone_into(&mut chain_entry.db_code);
            }
            if let Some(db_beg_raw) = tokens.get(9)
                && let Ok(db_beg) = db_beg_raw.parse::<u16>()
                && db_beg > 0
            {
                chain_entry.align_begin_1based = Some(
                    chain_entry
                        .align_begin_1based
                        .map_or(db_beg, |prev| prev.min(db_beg)),
                );
            }
        }
    } else if let Some(rest) = line.strip_prefix("MODEL ")
        && let Some(tok) = rest.split_ascii_whitespace().next()
        && let Ok(m) = tok.parse::<u16>()
    {
        *current_model_num = m.max(1);
    }
}

#[inline]
fn push_pdb_atom_line(
    line: &str,
    current_model_num: u16,
    builders: &mut Vec<ChainModelBuilder>,
    hetatm_atoms: &mut Vec<HetatmHeavyAtom>,
) {
    let bytes = line.as_bytes();
    if bytes.len() < 54 {
        return;
    }
    if !is_primary_altloc_bytes(&bytes[16..17]) {
        return;
    }
    let atom_name_bytes = &bytes[12..16];
    let comp_bytes = &bytes[17..20];
    let is_hetatm = bytes.starts_with(b"HETATM");
    if is_hetatm && comp_bytes.trim_ascii() == b"HOH" {
        return;
    }

    let Some(residue) = parse_three_letter_residue_bytes(comp_bytes) else {
        if is_hetatm && current_model_num == 1 && hetatm_atoms.len() < MAX_HETATM_ATOMS_PER_ENTRY {
            let elem_bytes = bytes.get(76..78).unwrap_or(&[]);
            if !is_hydrogen_atom_bytes(atom_name_bytes, elem_bytes)
                && let Ok(comp_str) = std::str::from_utf8(comp_bytes)
                && let Some(code) = CofactorCode::from_hetatm_comp_id(comp_str)
                && let (Some(x), Some(y), Some(z)) = (
                    parse_f32_fast_bytes(&bytes[30..38]),
                    parse_f32_fast_bytes(&bytes[38..46]),
                    parse_f32_fast_bytes(&bytes[46..54]),
                )
            {
                hetatm_atoms.push(HetatmHeavyAtom {
                    code,
                    xyz: [x, y, z],
                });
            }
        }
        return;
    };

    let slot_opt = BackboneAtomSlot::from_atom_name_bytes(atom_name_bytes);
    let chi_slot_opt = if slot_opt.is_none() {
        ChiAtomSlot::from_atom_name_bytes(atom_name_bytes)
    } else {
        None
    };
    let is_coord_sc = slot_opt.is_none()
        && current_model_num == 1
        && is_coordinating_sidechain_atom_bytes(atom_name_bytes);
    if slot_opt.is_none() && chi_slot_opt.is_none() && !is_coord_sc {
        return;
    }

    let chain_ch = bytes.get(21).copied().unwrap_or(b'A');
    let chain_buf = [if chain_ch.is_ascii_whitespace() {
        b'A'
    } else {
        chain_ch
    }];
    let res_seq: i32 = parse_i32_fast_bytes(&bytes[22..26])
        .or_else(|| crate::export::decode_hybrid36_i32(&bytes[22..26]))
        .unwrap_or(0);
    let ins_code = bytes.get(26).copied().unwrap_or(b' ');

    let (Some(x), Some(y), Some(z)) = (
        parse_f32_fast_bytes(&bytes[30..38]),
        parse_f32_fast_bytes(&bytes[38..46]),
        parse_f32_fast_bytes(&bytes[46..54]),
    ) else {
        return;
    };

    let b_idx = resolve_or_create_builder_idx(builders, &chain_buf, current_model_num);
    let builder = &mut builders[b_idx];
    if let Some(slot) = slot_opt {
        let b_factor = if builder.needs_b_factor(res_seq, ins_code, slot) {
            bytes
                .get(60..66)
                .and_then(parse_f32_fast_bytes)
                .unwrap_or(0.0)
        } else {
            0.0
        };
        builder.push_atom(res_seq, ins_code, residue, slot, [x, y, z], b_factor);
    } else {
        if let Some(chi_slot) = chi_slot_opt {
            builder.push_chi_atom(res_seq, ins_code, residue, chi_slot, [x, y, z]);
        }
        if is_coord_sc {
            builder.push_sidechain_atom(res_seq, ins_code, residue, [x, y, z]);
        }
    }
}

/// Parses a legacy 80-column Protein Data Bank (`.pdb`) byte slice in a single streaming pass.
pub fn parse_pdb_bytes(
    raw_bytes: &[u8],
    file_name_hint: Option<&str>,
) -> anyhow::Result<Vec<ParsedStructureChain>> {
    let text = std::str::from_utf8(raw_bytes)
        .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in PDB stream: {e}"))?;

    let mut meta = ExtractedStructureMeta::default();
    let mut builders: Vec<ChainModelBuilder> = Vec::new();
    let mut hetatm_atoms: Vec<HetatmHeavyAtom> = Vec::new();
    let mut current_model_num: u16 = 1;

    for line in text.lines() {
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            push_pdb_atom_line(line, current_model_num, &mut builders, &mut hetatm_atoms);
        } else {
            apply_pdb_metadata_line(line, &mut meta, &mut current_model_num);
        }
    }

    Ok(group_builders_into_chains(
        builders,
        &meta,
        file_name_hint,
        &hetatm_atoms,
    ))
}
