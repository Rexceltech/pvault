//! Single-Pass Legacy 80-Column `PDB` (`.pdb` / `.ent`) Coordinate Parser
//! (`pvault_3d::pdb_ingest::pdb`).

use super::ParsedStructureChain;
use super::accumulator::{
    BackboneAtomSlot, ChiAtomSlot, HetatmDonorKind, HetatmHeavyAtom, ResidueAccumulatorKey,
    ResidueAtomHeader, SeqIdOrigin, hash_hetatm_instance_key, is_coordinating_sidechain_atom_bytes,
    is_hydrogen_atom_bytes, is_primary_hetatm_alt_loc, is_sulfur_sidechain_atom_bytes,
    normalize_alt_loc_byte,
};
use super::ascii::{parse_f32_fast_bytes, parse_i32_fast_bytes, parse_u16_fast_bytes};
use super::chain_builder::{
    ChainModelBuilder, group_builders_into_chains, resolve_or_create_builder_idx,
};
use super::entity_meta::{ChainRefAlignment, ExtractedStructureMeta};
use crate::pdb_residues::{parse_three_letter_residue_bytes, trim_ascii_fast};
use pvault_core::types::{CofactorCode, ExperimentalResolution, MAX_HETATM_ATOMS_PER_ENTRY, TaxId};

#[inline]
fn parse_dbref_seq_token(tok: &str) -> Option<i32> {
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(v) = parse_i32_fast_bytes(trimmed.as_bytes()) {
        return Some(v);
    }
    // Strip an attached 1-character insertion code (e.g. "1A" or "-1B")
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[bytes.len() - 1].is_ascii_alphabetic() {
        return parse_i32_fast_bytes(&bytes[..bytes.len() - 1]);
    }
    None
}

fn parse_pdb_dbref_line(line: &str) -> Option<(&str, &str, &str, ChainRefAlignment)> {
    let bytes = line.as_bytes();
    if bytes.len() >= 60
        && bytes[11] == b' '
        && bytes[13] == b' '
        && bytes[25] == b' '
        && bytes[32] == b' '
        && bytes[41] == b' '
        && bytes[54] == b' '
        && line.is_ascii()
    {
        let db_name = trim_ascii_fast(&bytes[26..32]);
        if db_name.eq_ignore_ascii_case(b"UNP") || db_name.eq_ignore_ascii_case(b"SWS") {
            let chain_raw = line[12..13].trim();
            let chain_id = if chain_raw.is_empty() { "A" } else { chain_raw };
            let auth_seq_beg = parse_i32_fast_bytes(&bytes[14..18]);
            let db_acc = line[33..41].trim();
            let db_code = line[42..54].trim();
            let db_beg = parse_u16_fast_bytes(&bytes[55..60]).filter(|&v| v > 0);
            if !db_acc.is_empty() {
                return Some((
                    chain_id,
                    db_acc,
                    db_code,
                    ChainRefAlignment {
                        label_poly_pos: None,
                        auth_res_seq: auth_seq_beg,
                        uniprot_db_start: db_beg,
                    },
                ));
            }
        }
    }

    let tokens: Vec<&str> = line.split_ascii_whitespace().collect();
    if tokens.len() < 7 {
        return None;
    }
    let db_idx = (4..tokens.len()).find(|&idx| {
        tokens[idx].eq_ignore_ascii_case("UNP") || tokens[idx].eq_ignore_ascii_case("SWS")
    })?;
    let chain_id = tokens.get(2).copied()?;
    let auth_seq_beg = tokens.get(3).and_then(|t| parse_dbref_seq_token(t));
    let db_acc = tokens.get(db_idx + 1).copied()?;
    let db_code = tokens.get(db_idx + 2).copied().unwrap_or("");
    let db_beg = tokens
        .get(db_idx + 3)
        .and_then(|t| parse_dbref_seq_token(t))
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0);
    Some((
        chain_id,
        db_acc,
        db_code,
        ChainRefAlignment {
            label_poly_pos: None,
            auth_res_seq: auth_seq_beg,
            uniprot_db_start: db_beg,
        },
    ))
}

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
        if let Some((chain_id, db_acc, db_code, align)) = parse_pdb_dbref_line(line) {
            if meta.db_accession.is_empty() && !db_acc.is_empty() {
                db_acc.clone_into(&mut meta.db_accession);
            }
            if meta.db_code.is_empty() && !db_code.is_empty() {
                db_code.clone_into(&mut meta.db_code);
            }
            meta.ref_align.merge_earliest(align);
            let chain_entry = meta.upsert_chain_mut(chain_id);
            if chain_entry.db_accession.is_empty() && !db_acc.is_empty() {
                db_acc.clone_into(&mut chain_entry.db_accession);
            }
            if chain_entry.db_code.is_empty() && !db_code.is_empty() {
                db_code.clone_into(&mut chain_entry.db_code);
            }
            chain_entry.ref_align.merge_earliest(align);
        }
    } else if line.starts_with("SEQRES") {
        apply_pdb_seqres_line(line, meta);
    } else if let Some(rest) = line.strip_prefix("MODEL ")
        && let Some(tok) = rest.split_ascii_whitespace().next()
        && let Ok(m) = tok.parse::<u16>()
    {
        *current_model_num = m.max(1);
    }
}

#[inline]
fn apply_pdb_seqres_line(line: &str, meta: &mut ExtractedStructureMeta) {
    let bytes = line.as_bytes();
    if bytes.len() < 17 {
        return;
    }
    let Some(num_res) = parse_i32_fast_bytes(&bytes[13..17]) else {
        return;
    };
    let Ok(n) = u32::try_from(num_res) else {
        return;
    };
    if n == 0 {
        return;
    }
    let chain_str = if bytes[11] <= b' ' {
        "A"
    } else {
        std::str::from_utf8(&bytes[11..12]).unwrap_or("A")
    };
    let ce = meta.upsert_chain_mut(chain_str);
    if ce.full_chain_len == 0 {
        ce.full_chain_len = n;
    }
    if bytes.len() > 19 {
        let end = bytes.len().min(70);
        for tok in bytes[19..end].split(u8::is_ascii_whitespace) {
            if tok.is_empty() {
                continue;
            }
            if let Some(res) = parse_three_letter_residue_bytes(tok) {
                ce.seqres_residues.push(res);
            } else {
                // Keep exact 1-to-1 SEQRES indexing even for modified/non-standard monomers
                ce.seqres_residues.push(pvault_core::types::Residue::X);
            }
        }
    }
    if meta.full_chain_len == 0 {
        meta.full_chain_len = n;
    }
}

#[inline]
fn try_push_pdb_non_polymer_hetatm(
    bytes: &[u8],
    alt_loc: u8,
    current_model_num: u16,
    hetatm_atoms: &mut Vec<HetatmHeavyAtom>,
) {
    if current_model_num != 1
        || !is_primary_hetatm_alt_loc(alt_loc)
        || hetatm_atoms.len() >= MAX_HETATM_ATOMS_PER_ENTRY
    {
        return;
    }
    let atom_name_bytes = &bytes[12..16];
    let comp_bytes = &bytes[17..20];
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
        let chain_ch = bytes.get(21).copied().unwrap_or(b'A');
        let chain_buf = [if chain_ch.is_ascii_whitespace() {
            b'A'
        } else {
            chain_ch
        }];
        let res_seq_bytes = bytes.get(22..26).unwrap_or(b"0");
        let ins_code = bytes.get(26).copied().unwrap_or(b' ');
        let donor_kind = HetatmDonorKind::from_atom_and_element(code, atom_name_bytes, elem_bytes);
        let instance_key = hash_hetatm_instance_key(&chain_buf, res_seq_bytes, ins_code);
        hetatm_atoms.push(HetatmHeavyAtom {
            code,
            xyz: [x, y, z],
            donor_kind,
            instance_key,
        });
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
    let alt_loc = normalize_alt_loc_byte(&bytes[16..17]);
    let atom_name_bytes = &bytes[12..16];
    let comp_bytes = &bytes[17..20];
    let is_hetatm = bytes.starts_with(b"HETATM");
    if is_hetatm && comp_bytes.trim_ascii() == b"HOH" {
        return;
    }

    let Some(residue) = parse_three_letter_residue_bytes(comp_bytes) else {
        if is_hetatm {
            try_push_pdb_non_polymer_hetatm(bytes, alt_loc, current_model_num, hetatm_atoms);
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
    let Some(res_seq) = parse_i32_fast_bytes(&bytes[22..26])
        .or_else(|| crate::pdb_residues::decode_hybrid36_i32(&bytes[22..26]))
    else {
        return;
    };
    let ins_code = bytes.get(26).copied().unwrap_or(b' ');

    let (Some(x), Some(y), Some(z)) = (
        parse_f32_fast_bytes(&bytes[30..38]),
        parse_f32_fast_bytes(&bytes[38..46]),
        parse_f32_fast_bytes(&bytes[46..54]),
    ) else {
        return;
    };

    let hdr = ResidueAtomHeader {
        key: ResidueAccumulatorKey {
            seq_origin: SeqIdOrigin::AuthorResSeq,
            res_seq,
            ins_code,
        },
        alt_loc,
        residue,
    };
    let b_idx = resolve_or_create_builder_idx(builders, &chain_buf, current_model_num);
    let builder = &mut builders[b_idx];
    if let Some(slot) = slot_opt {
        let b_factor = if builder.needs_b_factor(hdr, slot) {
            bytes
                .get(60..66)
                .and_then(parse_f32_fast_bytes)
                .unwrap_or(0.0)
        } else {
            0.0
        };
        builder.push_atom(hdr, slot, [x, y, z], b_factor);
    } else {
        if let Some(chi_slot) = chi_slot_opt {
            builder.push_chi_atom(hdr, chi_slot, [x, y, z]);
        }
        if is_coord_sc {
            let is_sulfur = is_sulfur_sidechain_atom_bytes(atom_name_bytes);
            builder.push_sidechain_atom_with_sulfur(hdr, [x, y, z], is_sulfur);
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
