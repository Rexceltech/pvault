//! Single-Pass Zero-AST Streaming `mmCIF` / `ModelCIF` (`.cif`) Coordinate Parser
//! (`pvault_3d::pdb_ingest::mmcif`).

use super::{
    BackboneAtomSlot, ChainModelBuilder, ExtractedStructureMeta, ParsedBackboneAtom,
    ParsedStructureChain, group_builders_into_chains, is_primary_altloc,
    parse_three_letter_residue, push_builder_atom,
};
use pvault_core::types::{ExperimentalResolution, StructureSource, TaxId};

#[derive(Copy, Clone, Debug)]
struct MmcifAtomSiteColumns {
    group_pdb: Option<usize>,
    atom_id: Option<usize>,
    alt_id: Option<usize>,
    comp_id: Option<usize>,
    asym_id: Option<usize>,
    seq_id: Option<usize>,
    ins_code: Option<usize>,
    cartn_x: Option<usize>,
    cartn_y: Option<usize>,
    cartn_z: Option<usize>,
    b_iso: Option<usize>,
    model_num: Option<usize>,
    sifts_acc: Option<usize>,
    total_cols: usize,
}

impl MmcifAtomSiteColumns {
    const fn is_valid(&self) -> bool {
        self.atom_id.is_some()
            && self.comp_id.is_some()
            && self.asym_id.is_some()
            && self.seq_id.is_some()
            && self.cartn_x.is_some()
            && self.cartn_y.is_some()
            && self.cartn_z.is_some()
    }

    fn from_headers(headers: &[&str]) -> Option<Self> {
        if !headers
            .first()
            .is_some_and(|h| h.starts_with("_atom_site."))
        {
            return None;
        }
        let mut cols = Self {
            group_pdb: None,
            atom_id: None,
            alt_id: None,
            comp_id: None,
            asym_id: None,
            seq_id: None,
            ins_code: None,
            cartn_x: None,
            cartn_y: None,
            cartn_z: None,
            b_iso: None,
            model_num: None,
            sifts_acc: None,
            total_cols: headers.len(),
        };
        for (idx, &h) in headers.iter().enumerate() {
            match h {
                "_atom_site.group_PDB" => cols.group_pdb = Some(idx),
                "_atom_site.label_atom_id" => cols.atom_id = Some(idx),
                "_atom_site.auth_atom_id" if cols.atom_id.is_none() => {
                    cols.atom_id = Some(idx);
                }
                "_atom_site.label_alt_id" => cols.alt_id = Some(idx),
                "_atom_site.label_comp_id" => cols.comp_id = Some(idx),
                "_atom_site.auth_comp_id" if cols.comp_id.is_none() => {
                    cols.comp_id = Some(idx);
                }
                "_atom_site.auth_asym_id" => cols.asym_id = Some(idx),
                "_atom_site.label_asym_id" if cols.asym_id.is_none() => {
                    cols.asym_id = Some(idx);
                }
                "_atom_site.label_seq_id" => cols.seq_id = Some(idx),
                "_atom_site.auth_seq_id" if cols.seq_id.is_none() => {
                    cols.seq_id = Some(idx);
                }
                "_atom_site.pdbx_PDB_ins_code" => cols.ins_code = Some(idx),
                "_atom_site.Cartn_x" => cols.cartn_x = Some(idx),
                "_atom_site.Cartn_y" => cols.cartn_y = Some(idx),
                "_atom_site.Cartn_z" => cols.cartn_z = Some(idx),
                "_atom_site.B_iso_or_equiv" => cols.b_iso = Some(idx),
                "_atom_site.pdbx_PDB_model_num" => cols.model_num = Some(idx),
                "_atom_site.pdbx_sifts_xref_db_acc" => cols.sifts_acc = Some(idx),
                _ => {}
            }
        }
        cols.is_valid().then_some(cols)
    }
}

/// Tokenizes a single `mmCIF` line into borrowed string slices (handling single/double quotes)
/// into a caller-reused `tokens` buffer (`0` heap allocations per line).
#[inline]
fn tokenize_mmcif_line<'a>(line: &'a str, tokens: &mut Vec<&'a str>) {
    tokens.clear();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            let start = i + 1;
            i += 1;
            while i < len {
                if bytes[i] == quote && (i + 1 == len || bytes[i + 1].is_ascii_whitespace()) {
                    break;
                }
                i += 1;
            }
            tokens.push(&line[start..i]);
            if i < len {
                i += 1;
            }
        } else {
            let start = i;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            tokens.push(&line[start..i]);
        }
    }
}

#[inline]
fn clean_mmcif_val(val: &str) -> Option<&str> {
    let trimmed = val.trim();
    if trimmed.is_empty() || trimmed == "?" || trimmed == "." {
        None
    } else {
        Some(trimmed)
    }
}

#[inline]
fn push_mmcif_atom_row(
    cols: &MmcifAtomSiteColumns,
    tokens: &[&str],
    meta: &mut ExtractedStructureMeta,
    builders: &mut Vec<ChainModelBuilder>,
) {
    if tokens.len() < cols.total_cols.min(7) {
        return;
    }
    if let Some(g_idx) = cols.group_pdb
        && tokens.get(g_idx).copied() != Some("ATOM")
        && tokens.get(g_idx).copied() != Some("HETATM")
    {
        return;
    }
    if let Some(alt_idx) = cols.alt_id
        && let Some(&alt) = tokens.get(alt_idx)
        && !is_primary_altloc(alt)
    {
        return;
    }
    let Some(atom_name) = cols.atom_id.and_then(|i| tokens.get(i)).copied() else {
        return;
    };
    let Some(slot) = BackboneAtomSlot::from_atom_name(atom_name) else {
        return;
    };
    let Some(comp_str) = cols.comp_id.and_then(|i| tokens.get(i)).copied() else {
        return;
    };
    let Some(residue) = parse_three_letter_residue(comp_str) else {
        return;
    };
    // Skip non-polymer HETATM rows (water/ligands) while keeping modified amino acids (MSE/SEP)
    if let Some(g_idx) = cols.group_pdb
        && tokens.get(g_idx).copied() == Some("HETATM")
        && comp_str == "HOH"
    {
        return;
    }
    let chain_str = cols
        .asym_id
        .and_then(|i| tokens.get(i))
        .copied()
        .and_then(clean_mmcif_val)
        .unwrap_or("A");
    let res_seq: i32 = cols
        .seq_id
        .and_then(|i| tokens.get(i))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let ins_code = cols
        .ins_code
        .and_then(|i| tokens.get(i))
        .copied()
        .and_then(clean_mmcif_val)
        .and_then(|s| s.as_bytes().first().copied())
        .unwrap_or(b' ');
    let (Some(x), Some(y), Some(z)) = (
        cols.cartn_x
            .and_then(|i| tokens.get(i))
            .and_then(|s| s.parse::<f32>().ok()),
        cols.cartn_y
            .and_then(|i| tokens.get(i))
            .and_then(|s| s.parse::<f32>().ok()),
        cols.cartn_z
            .and_then(|i| tokens.get(i))
            .and_then(|s| s.parse::<f32>().ok()),
    ) else {
        return;
    };
    let b_iso = cols
        .b_iso
        .and_then(|i| tokens.get(i))
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.0);
    let model_num: u16 = cols
        .model_num
        .and_then(|i| tokens.get(i))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    if meta.db_accession.is_empty()
        && let Some(s_idx) = cols.sifts_acc
        && let Some(&s_val) = tokens.get(s_idx)
        && let Some(cleaned) = clean_mmcif_val(s_val)
    {
        cleaned.clone_into(&mut meta.db_accession);
    }

    push_builder_atom(
        builders,
        chain_str,
        model_num,
        ParsedBackboneAtom {
            res_seq,
            ins_code,
            residue,
            slot,
            xyz: [x, y, z],
            b_factor: b_iso,
        },
    );
}

#[inline]
fn apply_mmcif_metadata_kv(key: &str, raw_val: &str, meta: &mut ExtractedStructureMeta) {
    let Some(val) = clean_mmcif_val(raw_val) else {
        return;
    };
    match key {
        "_entry.id" => val.clone_into(&mut meta.entry_id),
        "_database_2.database_id" if val.eq_ignore_ascii_case("AlphaFoldDB") => {
            meta.source = Some(StructureSource::Af3OrBoltz2);
        }
        "_entity.pdbx_description" | "_struct.title" if meta.title.is_empty() => {
            val.clone_into(&mut meta.title);
        }
        "_ma_target_ref_db_details.db_accession" | "_struct_ref.pdbx_db_accession"
            if meta.db_accession.is_empty() =>
        {
            val.clone_into(&mut meta.db_accession);
        }
        "_ma_target_ref_db_details.db_code" | "_struct_ref.db_code" if meta.db_code.is_empty() => {
            val.clone_into(&mut meta.db_code);
        }
        "_ma_target_ref_db_details.gene_name" if meta.gene_name.is_empty() => {
            val.clone_into(&mut meta.gene_name);
        }
        "_ma_target_ref_db_details.ncbi_taxonomy_id"
        | "_entity_src_nat.pdbx_ncbi_taxonomy_id"
        | "_entity_src_gen.pdbx_gene_src_ncbi_taxonomy_id"
            if meta.tax_id.is_none() =>
        {
            meta.tax_id = val.parse::<u32>().ok().and_then(TaxId::new);
        }
        "_ma_target_ref_db_details.organism_scientific"
        | "_entity_src_nat.pdbx_organism_scientific"
        | "_entity_src_gen.pdbx_gene_src_scientific_name"
            if meta.organism_scientific.is_empty() =>
        {
            val.clone_into(&mut meta.organism_scientific);
        }
        "_ma_target_ref_db_details.seq_db_align_begin" if meta.align_begin_1based.is_none() => {
            meta.align_begin_1based = val.parse::<u16>().ok().filter(|&v| v > 0);
        }
        "_ma_qa_metric_global.metric_value" if meta.global_plddt.is_none() => {
            meta.global_plddt = val.parse::<f32>().ok();
        }
        "_refine.ls_d_res_high" | "_em_3d_reconstruction.resolution"
            if meta.resolution.is_none() =>
        {
            meta.resolution = val
                .parse::<f32>()
                .ok()
                .and_then(ExperimentalResolution::from_angstroms);
        }
        _ => {}
    }
}

/// Parses an `mmCIF` / `AlphaFold` `ModelCIF` (`.cif`) byte slice in a single streaming pass.
pub fn parse_mmcif_bytes(
    raw_bytes: &[u8],
    file_name_hint: Option<&str>,
) -> anyhow::Result<Vec<ParsedStructureChain>> {
    let text = std::str::from_utf8(raw_bytes)
        .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF stream: {e}"))?;

    let mut meta = ExtractedStructureMeta::default();
    let mut builders: Vec<ChainModelBuilder> = Vec::new();
    let mut tokens: Vec<&str> = Vec::with_capacity(32);

    let mut in_loop_headers = false;
    let mut current_loop_headers: Vec<&str> = Vec::with_capacity(32);
    let mut atom_cols: Option<MmcifAtomSiteColumns> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            if line.starts_with('#') {
                in_loop_headers = false;
                atom_cols = None;
                current_loop_headers.clear();
            }
            continue;
        }

        if let Some(data_id) = line.strip_prefix("data_") {
            if meta.entry_id.is_empty() {
                data_id.trim().clone_into(&mut meta.entry_id);
            }
            continue;
        }

        if line == "loop_" {
            in_loop_headers = true;
            atom_cols = None;
            current_loop_headers.clear();
            continue;
        }

        if in_loop_headers {
            if line.starts_with('_') {
                let col_tag = line.split_ascii_whitespace().next().unwrap_or(line);
                current_loop_headers.push(col_tag);
                continue;
            }
            in_loop_headers = false;
            atom_cols = MmcifAtomSiteColumns::from_headers(&current_loop_headers);
        }

        if let Some(ref cols) = atom_cols {
            if line.starts_with('_') {
                atom_cols = None;
            } else {
                tokenize_mmcif_line(line, &mut tokens);
                push_mmcif_atom_row(cols, &tokens, &mut meta, &mut builders);
                continue;
            }
        }

        if line.starts_with('_') {
            tokenize_mmcif_line(line, &mut tokens);
            if tokens.len() >= 2 {
                apply_mmcif_metadata_kv(tokens[0], tokens[1], &mut meta);
            }
        }
    }

    Ok(group_builders_into_chains(builders, &meta, file_name_hint))
}
