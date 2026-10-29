//! Single-Pass Legacy 80-Column `PDB` (`.pdb` / `.ent`) Coordinate Parser
//! (`pvault_3d::pdb_ingest::pdb`).

use super::{
    BackboneAtomSlot, ChainModelBuilder, ExtractedStructureMeta, ParsedBackboneAtom,
    ParsedStructureChain, group_builders_into_chains, is_primary_altloc,
    parse_three_letter_residue, push_builder_atom,
};
use pvault_core::types::{ExperimentalResolution, TaxId};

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
        // Standard DBREF: DBREF <idCode> <chainID> <seqBegin> <insertBegin> <seqEnd> <insertEnd> <database> <dbAccession> <dbIdCode> ...
        if tokens.len() >= 9 && (tokens[6] == "UNP" || tokens[6] == "SWS") {
            if meta.db_accession.is_empty() {
                tokens[7].clone_into(&mut meta.db_accession);
            }
            if meta.db_code.is_empty() {
                tokens[8].clone_into(&mut meta.db_code);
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
fn push_pdb_atom_line(line: &str, current_model_num: u16, builders: &mut Vec<ChainModelBuilder>) {
    if line.len() < 54 {
        return;
    }
    let atom_name = &line[12..16];
    let Some(slot) = BackboneAtomSlot::from_atom_name(atom_name) else {
        return;
    };
    let alt_loc = &line[16..17];
    if !is_primary_altloc(alt_loc) {
        return;
    }
    let comp_str = &line[17..20];
    if line.starts_with("HETATM") && comp_str.trim() == "HOH" {
        return;
    }
    let Some(residue) = parse_three_letter_residue(comp_str) else {
        return;
    };
    let chain_ch = line.as_bytes().get(21).copied().unwrap_or(b'A');
    let chain_buf = [if chain_ch.is_ascii_whitespace() {
        b'A'
    } else {
        chain_ch
    }];
    let chain_str = std::str::from_utf8(&chain_buf).unwrap_or("A");
    let res_seq: i32 = line[22..26].trim().parse().unwrap_or(0);
    let ins_code = line.as_bytes().get(26).copied().unwrap_or(b' ');

    let (Ok(x), Ok(y), Ok(z)) = (
        line[30..38].trim().parse::<f32>(),
        line[38..46].trim().parse::<f32>(),
        line[46..54].trim().parse::<f32>(),
    ) else {
        return;
    };
    let b_factor = line
        .get(60..66)
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(0.0);

    push_builder_atom(
        builders,
        chain_str,
        current_model_num,
        ParsedBackboneAtom {
            res_seq,
            ins_code,
            residue,
            slot,
            xyz: [x, y, z],
            b_factor,
        },
    );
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
    let mut current_model_num: u16 = 1;

    for line in text.lines() {
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            push_pdb_atom_line(line, current_model_num, &mut builders);
        } else {
            apply_pdb_metadata_line(line, &mut meta, &mut current_model_num);
        }
    }

    Ok(group_builders_into_chains(builders, &meta, file_name_hint))
}
