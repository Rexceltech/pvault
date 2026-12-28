//! Single-Pass Zero-AST Streaming `mmCIF` / `ModelCIF` (`.cif`) Coordinate Parser
//! (`pvault_3d::pdb_ingest::mmcif`).

use super::ParsedStructureChain;
use super::accumulator::{
    BackboneAtomSlot, ChiAtomSlot, HetatmDonorKind, HetatmHeavyAtom, ModifiedSidechainDonorKind,
    ResidueAccumulatorKey, ResidueAtomHeader, SeqIdOrigin, SidechainDonorFlags,
    classify_modified_hetatm_sidechain_donor, hash_hetatm_instance_key,
    is_coordinating_sidechain_atom_bytes, is_hydrogen_atom_bytes, is_primary_hetatm_alt_loc,
    is_sulfur_sidechain_atom_bytes, normalize_alt_loc_byte, quantize_occupancy_bps,
};
use super::ascii::{parse_f32_fast_bytes, parse_i32_fast_bytes, parse_u16_fast_bytes};
use super::assembly::{ParsedAssemblyGenRule, ParsedAssemblyOper, Se3Transform};
use super::chain_builder::{
    ChainModelBuilder, group_builders_into_chains, resolve_or_create_builder_idx,
};
use super::entity_meta::{
    ExtractedStructureMeta, MaQaMetricDef, MaQaMetricGlobalRow, RawDisulfideBondRecord,
    RawDisulfidePartnerRef, RawStructRefSeqSegment, count_mmcif_entity_poly_residues,
    is_plddt_metric_label, is_uniprot_db_name,
};
use crate::pdb_residues::{parse_three_letter_residue_bytes, trim_ascii_fast};
use pvault_core::types::{
    CofactorCode, ExperimentalResolution, MAX_HETATM_ATOMS_PER_ENTRY, Residue,
    StructureReleaseDate, TaxId,
};

const MAX_MMCIF_COLS: usize = 48;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MmcifAtomKind {
    Backbone(BackboneAtomSlot),
    Sidechain {
        chi_slot: Option<ChiAtomSlot>,
        coordinating: bool,
        donor_flags: SidechainDonorFlags,
    },
    HetatmLigand,
}

#[derive(Copy, Clone, Debug)]
struct MmcifAtomSiteColumns {
    group_pdb: Option<u8>,
    type_symbol: Option<u8>,
    atom_id: Option<u8>,
    alt_id: Option<u8>,
    comp_id: Option<u8>,
    asym_id: Option<u8>,
    label_asym_id: Option<u8>,
    label_entity_id: Option<u8>,
    label_seq_id: Option<u8>,
    auth_seq_id: Option<u8>,
    ins_code: Option<u8>,
    cartn_x: Option<u8>,
    cartn_y: Option<u8>,
    cartn_z: Option<u8>,
    occupancy: Option<u8>,
    b_iso: Option<u8>,
    model_num: Option<u8>,
    sifts_acc: Option<u8>,
    total_cols: u8,
    max_col_xyz: u8,
    max_col_xyz_b: u8,
    max_col_base: u8,
    max_col_with_sifts: u8,
}

impl MmcifAtomSiteColumns {
    #[inline]
    fn tok<'a>(col: Option<u8>, tokens: &[&'a [u8]]) -> Option<&'a [u8]> {
        tokens.get(usize::from(col?)).copied()
    }

    const fn is_valid(&self) -> bool {
        self.atom_id.is_some()
            && self.comp_id.is_some()
            && self.asym_id.is_some()
            && (self.label_seq_id.is_some() || self.auth_seq_id.is_some())
            && self.cartn_x.is_some()
            && self.cartn_y.is_some()
            && self.cartn_z.is_some()
            && (self.max_col_with_sifts as usize) < MAX_MMCIF_COLS
    }

    fn from_headers(headers: &[&str]) -> Option<Self> {
        if !headers
            .first()
            .is_some_and(|h| h.starts_with("_atom_site."))
        {
            return None;
        }
        let total_cols = u8::try_from(headers.len()).ok()?;
        let mut cols = Self {
            group_pdb: None,
            type_symbol: None,
            atom_id: None,
            alt_id: None,
            comp_id: None,
            asym_id: None,
            label_asym_id: None,
            label_entity_id: None,
            label_seq_id: None,
            auth_seq_id: None,
            ins_code: None,
            cartn_x: None,
            cartn_y: None,
            cartn_z: None,
            occupancy: None,
            b_iso: None,
            model_num: None,
            sifts_acc: None,
            total_cols,
            max_col_xyz: 0,
            max_col_xyz_b: 0,
            max_col_base: 0,
            max_col_with_sifts: 0,
        };
        for (idx_usize, &h) in headers.iter().enumerate() {
            let idx = u8::try_from(idx_usize).ok()?;
            match h {
                "_atom_site.group_PDB" => cols.group_pdb = Some(idx),
                "_atom_site.type_symbol" => cols.type_symbol = Some(idx),
                "_atom_site.label_atom_id" => cols.atom_id = Some(idx),
                "_atom_site.auth_atom_id" if cols.atom_id.is_none() => {
                    cols.atom_id = Some(idx);
                }
                "_atom_site.label_alt_id" => cols.alt_id = Some(idx),
                "_atom_site.auth_alt_id" if cols.alt_id.is_none() => {
                    cols.alt_id = Some(idx);
                }
                "_atom_site.label_comp_id" => cols.comp_id = Some(idx),
                "_atom_site.auth_comp_id" if cols.comp_id.is_none() => {
                    cols.comp_id = Some(idx);
                }
                "_atom_site.auth_asym_id" => cols.asym_id = Some(idx),
                "_atom_site.label_asym_id" => {
                    cols.label_asym_id = Some(idx);
                    if cols.asym_id.is_none() {
                        cols.asym_id = Some(idx);
                    }
                }
                "_atom_site.label_entity_id" => cols.label_entity_id = Some(idx),
                "_atom_site.label_seq_id" => cols.label_seq_id = Some(idx),
                "_atom_site.auth_seq_id" => cols.auth_seq_id = Some(idx),
                "_atom_site.pdbx_PDB_ins_code" => cols.ins_code = Some(idx),
                "_atom_site.Cartn_x" => cols.cartn_x = Some(idx),
                "_atom_site.Cartn_y" => cols.cartn_y = Some(idx),
                "_atom_site.Cartn_z" => cols.cartn_z = Some(idx),
                "_atom_site.occupancy" => cols.occupancy = Some(idx),
                "_atom_site.B_iso_or_equiv" => cols.b_iso = Some(idx),
                "_atom_site.pdbx_PDB_model_num" => cols.model_num = Some(idx),
                "_atom_site.pdbx_sifts_xref_db_acc" => cols.sifts_acc = Some(idx),
                _ => {}
            }
        }
        let xyz_indices = [
            cols.group_pdb,
            cols.type_symbol,
            cols.atom_id,
            cols.alt_id,
            cols.comp_id,
            cols.asym_id,
            cols.label_seq_id,
            cols.auth_seq_id,
            cols.ins_code,
            cols.cartn_x,
            cols.cartn_y,
            cols.cartn_z,
            cols.occupancy,
            cols.model_num,
        ];
        cols.max_col_xyz = xyz_indices.into_iter().flatten().max().unwrap_or(0);
        cols.max_col_xyz_b = cols.max_col_xyz.max(cols.b_iso.unwrap_or(0));
        cols.max_col_base = cols
            .max_col_xyz_b
            .max(cols.asym_id.unwrap_or(0))
            .max(cols.model_num.unwrap_or(0))
            .max(cols.label_entity_id.unwrap_or(0));
        cols.max_col_with_sifts = cols
            .max_col_base
            .max(cols.sifts_acc.unwrap_or(0))
            .max(cols.label_asym_id.unwrap_or(0));
        cols.is_valid().then_some(cols)
    }
}

/// Tokenizes a single `mmCIF` metadata line into borrowed string slices (handling single/double quotes)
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
fn classify_mmcif_atom_token(tok: &[u8], is_hetatm_line: bool) -> Option<MmcifAtomKind> {
    if let Some(slot) = BackboneAtomSlot::from_atom_name_bytes(tok) {
        Some(MmcifAtomKind::Backbone(slot))
    } else {
        let chi_slot = ChiAtomSlot::from_atom_name_bytes(tok);
        let coordinating = is_coordinating_sidechain_atom_bytes(tok);
        if chi_slot.is_some() || coordinating {
            let donor_flags = if coordinating && is_sulfur_sidechain_atom_bytes(tok) {
                SidechainDonorFlags::SULFUR
            } else {
                SidechainDonorFlags::NONE
            };
            Some(MmcifAtomKind::Sidechain {
                chi_slot,
                coordinating,
                donor_flags,
            })
        } else if is_hetatm_line {
            Some(MmcifAtomKind::HetatmLigand)
        } else {
            None
        }
    }
}

#[inline]
fn cursor_matches_row_tokens(
    cols: &MmcifAtomSiteColumns,
    cursor: &ActiveMmcifResidueCursor<'_>,
    tokens_so_far: &[&[u8]],
    is_hetatm_line: bool,
) -> bool {
    if is_hetatm_line != cursor.is_hetatm {
        return false;
    }
    let lbl_tok = MmcifAtomSiteColumns::tok(cols.label_seq_id, tokens_so_far).unwrap_or(&[]);
    let auth_tok = MmcifAtomSiteColumns::tok(cols.auth_seq_id, tokens_so_far).unwrap_or(&[]);
    let asym_tok = MmcifAtomSiteColumns::tok(cols.asym_id, tokens_so_far).unwrap_or(b"A");
    let model_tok = MmcifAtomSiteColumns::tok(cols.model_num, tokens_so_far).unwrap_or(b"1");
    if lbl_tok != cursor.label_seq_tok
        || auth_tok != cursor.auth_seq_tok
        || MmcifAtomSiteColumns::tok(cols.comp_id, tokens_so_far) != Some(cursor.comp_tok)
        || asym_tok != cursor.asym_tok
        || model_tok != cursor.model_tok
    {
        return false;
    }
    let alt_loc =
        MmcifAtomSiteColumns::tok(cols.alt_id, tokens_so_far).map_or(b' ', normalize_alt_loc_byte);
    if alt_loc != cursor.alt_loc {
        return false;
    }
    let ins_code = MmcifAtomSiteColumns::tok(cols.ins_code, tokens_so_far)
        .and_then(clean_mmcif_val_bytes)
        .and_then(|s| s.first().copied())
        .unwrap_or(b' ');
    ins_code == cursor.raw_ins_code
}

#[inline]
fn next_mmcif_token<'a>(bytes: &'a [u8], i: &mut usize) -> Option<&'a [u8]> {
    let len = bytes.len();
    while *i < len && bytes[*i] <= b' ' {
        *i += 1;
    }
    if *i >= len || bytes[*i] == b'#' {
        return None;
    }
    let b_start = bytes[*i];
    if b_start == b'\'' || b_start == b'"' {
        let start = *i + 1;
        *i += 1;
        while *i < len {
            if bytes[*i] == b_start && (*i + 1 == len || bytes[*i + 1] <= b' ') {
                break;
            }
            *i += 1;
        }
        let slice = &bytes[start..*i];
        if *i < len {
            *i += 1;
        }
        Some(slice)
    } else {
        let start = *i;
        *i += 1;
        while *i < len && bytes[*i] > b' ' {
            *i += 1;
        }
        Some(&bytes[start..*i])
    }
}

/// Scans an `_atom_site` row into a fixed stack slice array up to `max_target_col`,
/// rejecting irrelevant sidechain/hydrogen atoms immediately upon reaching the `atom_id` column,
/// and pruning columns beyond `max_col_xyz` / `B_iso_or_equiv` for subsequent backbone atoms
/// (`CA`, `C`, `CB`, `O`) of the active residue.
#[inline]
fn scan_mmcif_atom_tokens<'a>(
    bytes: &'a [u8],
    cols: &MmcifAtomSiteColumns,
    need_sifts: bool,
    cursor: &ActiveMmcifResidueCursor<'a>,
    out: &mut [&'a [u8]; MAX_MMCIF_COLS],
) -> Option<(usize, MmcifAtomKind, bool)> {
    let atom_col = usize::from(cols.atom_id?);
    let group_col = cols.group_pdb.map(usize::from);
    let max_xyz_col = usize::from(cols.max_col_xyz);
    let mut max_target_col = usize::from(if need_sifts {
        cols.max_col_with_sifts
    } else {
        cols.max_col_base
    });
    let mut is_hetatm_line = group_col == Some(0) && bytes.starts_with(b"HETATM");
    let mut i = 0usize;
    let mut col_idx = 0usize;
    let mut found_kind: Option<MmcifAtomKind> = None;
    let mut deferred_non_protein = false;
    let mut same_res_continuation = false;

    while let Some(tok) = next_mmcif_token(bytes, &mut i) {
        if Some(col_idx) == group_col {
            is_hetatm_line = tok == b"HETATM";
            if deferred_non_protein {
                if is_hetatm_line {
                    found_kind = Some(MmcifAtomKind::HetatmLigand);
                    deferred_non_protein = false;
                } else {
                    return None;
                }
            }
        }
        if col_idx == atom_col {
            if let Some(kind) = classify_mmcif_atom_token(tok, is_hetatm_line) {
                found_kind = Some(kind);
            } else if group_col.is_some_and(|g| g > atom_col) {
                deferred_non_protein = true;
            } else {
                return None;
            }
        }
        out[col_idx] = tok;
        if col_idx == max_xyz_col
            && !need_sifts
            && cursor.valid
            && cursor.residue.is_some()
            && let Some(kind) = found_kind
        {
            let tokens_so_far = &out[..=col_idx];
            match kind {
                MmcifAtomKind::Backbone(slot) => {
                    let slot_bit = 1u8 << (slot as u8);
                    if (cursor.seen_slots_mask & slot_bit) == 0
                        && cursor_matches_row_tokens(cols, cursor, tokens_so_far, is_hetatm_line)
                    {
                        same_res_continuation = true;
                        if slot != BackboneAtomSlot::Ca {
                            return Some((col_idx + 1, kind, true));
                        }
                        max_target_col = usize::from(cols.max_col_xyz_b);
                    }
                }
                MmcifAtomKind::Sidechain { .. } => {
                    if cursor_matches_row_tokens(cols, cursor, tokens_so_far, is_hetatm_line) {
                        return Some((col_idx + 1, kind, true));
                    }
                }
                MmcifAtomKind::HetatmLigand => {}
            }
        }
        if col_idx >= max_target_col {
            return Some((col_idx + 1, found_kind?, same_res_continuation));
        }
        col_idx += 1;
    }

    if col_idx >= usize::from(cols.total_cols.min(7)) {
        Some((col_idx, found_kind?, same_res_continuation))
    } else {
        None
    }
}

#[inline]
fn clean_mmcif_val(val: &str) -> Option<&str> {
    let trimmed = val.trim_ascii();
    if trimmed.is_empty() || trimmed == "?" || trimmed == "." {
        None
    } else {
        Some(trimmed)
    }
}

#[inline]
const fn clean_mmcif_val_bytes(val: &[u8]) -> Option<&[u8]> {
    let trimmed = trim_ascii_fast(val);
    if trimmed.is_empty() || matches!(trimmed, b"?" | b".") {
        None
    } else {
        Some(trimmed)
    }
}

/// Per-residue cursor caching parsed residue/chain/model identifiers across consecutive backbone
/// atoms (`N`, `CA`, `C`, `CB`, `O`) of the same residue.
#[derive(Copy, Clone, Default)]
struct ActiveMmcifResidueCursor<'a> {
    valid: bool,
    is_hetatm: bool,
    seen_slots_mask: u8,
    label_seq_tok: &'a [u8],
    auth_seq_tok: &'a [u8],
    raw_ins_code: u8,
    alt_loc: u8,
    comp_tok: &'a [u8],
    asym_tok: &'a [u8],
    model_tok: &'a [u8],
    seq_origin: SeqIdOrigin,
    res_seq: i32,
    eff_ins_code: u8,
    auth_res_seq: Option<i32>,
    residue: Option<Residue>,
    builder_idx: usize,
}

#[derive(Copy, Clone)]
struct MmcifRowResidueKey<'a> {
    is_hetatm: bool,
    label_seq_tok: &'a [u8],
    auth_seq_tok: &'a [u8],
    raw_ins_code: u8,
    alt_loc: u8,
    occ_q: u16,
    comp_tok: &'a [u8],
    asym_tok: &'a [u8],
    model_tok: &'a [u8],
    slot_bit: u8,
}

#[inline]
fn parse_mmcif_auth_seq_opt(auth_seq_tok: &[u8]) -> Option<i32> {
    clean_mmcif_val_bytes(auth_seq_tok).and_then(|auth_clean| {
        parse_i32_fast_bytes(auth_clean)
            .or_else(|| crate::pdb_residues::decode_hybrid36_i32(auth_clean))
    })
}

#[inline]
fn parse_mmcif_seq_coord(
    label_seq_tok: &[u8],
    auth_seq_tok: &[u8],
    raw_ins_code: u8,
) -> Option<(SeqIdOrigin, i32, u8, Option<i32>)> {
    let auth_seq_opt = parse_mmcif_auth_seq_opt(auth_seq_tok);
    if let Some(lbl_clean) = clean_mmcif_val_bytes(label_seq_tok)
        && let Some(seq) = parse_i32_fast_bytes(lbl_clean)
    {
        return Some((SeqIdOrigin::LabelPolySeq, seq, b' ', auth_seq_opt));
    }
    if let Some(seq) = auth_seq_opt {
        return Some((SeqIdOrigin::AuthorResSeq, seq, raw_ins_code, Some(seq)));
    }
    None
}

impl<'a> ActiveMmcifResidueCursor<'a> {
    #[inline]
    fn resolve_or_update(
        &mut self,
        key: MmcifRowResidueKey<'a>,
        builders: &mut Vec<ChainModelBuilder>,
    ) -> Option<(ResidueAtomHeader, usize)> {
        if self.valid
            && self.is_hetatm == key.is_hetatm
            && self.label_seq_tok == key.label_seq_tok
            && self.auth_seq_tok == key.auth_seq_tok
            && self.raw_ins_code == key.raw_ins_code
            && self.comp_tok == key.comp_tok
            && self.asym_tok == key.asym_tok
            && self.model_tok == key.model_tok
        {
            if self.alt_loc == key.alt_loc {
                self.seen_slots_mask |= key.slot_bit;
            } else {
                self.alt_loc = key.alt_loc;
                self.seen_slots_mask = key.slot_bit;
            }
            let res = self.residue?;
            return Some((
                ResidueAtomHeader {
                    key: ResidueAccumulatorKey {
                        seq_origin: self.seq_origin,
                        res_seq: self.res_seq,
                        ins_code: self.eff_ins_code,
                    },
                    auth_res_seq: self.auth_res_seq,
                    auth_ins_code: self.raw_ins_code,
                    alt_loc: key.alt_loc,
                    occ_q: key.occ_q,
                    residue: res,
                },
                self.builder_idx,
            ));
        }
        let parsed_res = parse_three_letter_residue_bytes(key.comp_tok);
        let (seq_origin, parsed_seq, eff_ins_code, auth_res_seq) =
            parse_mmcif_seq_coord(key.label_seq_tok, key.auth_seq_tok, key.raw_ins_code)?;
        let b_idx = if parsed_res.is_some() {
            let chain_bytes = clean_mmcif_val_bytes(key.asym_tok).unwrap_or(b"A");
            let model_num = parse_u16_fast_bytes(key.model_tok).unwrap_or(1);
            resolve_or_create_builder_idx(builders, chain_bytes, model_num)
        } else {
            0
        };
        *self = Self {
            valid: true,
            is_hetatm: key.is_hetatm,
            seen_slots_mask: key.slot_bit,
            label_seq_tok: key.label_seq_tok,
            auth_seq_tok: key.auth_seq_tok,
            raw_ins_code: key.raw_ins_code,
            alt_loc: key.alt_loc,
            comp_tok: key.comp_tok,
            asym_tok: key.asym_tok,
            model_tok: key.model_tok,
            seq_origin,
            res_seq: parsed_seq,
            eff_ins_code,
            auth_res_seq,
            residue: parsed_res,
            builder_idx: b_idx,
        };
        Some((
            ResidueAtomHeader {
                key: ResidueAccumulatorKey {
                    seq_origin,
                    res_seq: parsed_seq,
                    ins_code: eff_ins_code,
                },
                auth_res_seq,
                auth_ins_code: key.raw_ins_code,
                alt_loc: key.alt_loc,
                occ_q: key.occ_q,
                residue: parsed_res?,
            },
            b_idx,
        ))
    }
}

#[derive(Copy, Clone)]
struct MmcifHetatmProvenance<'a> {
    comp_tok: &'a [u8],
    entity_id_tok: Option<&'a [u8]>,
    has_valid_label_seq_id: bool,
}

#[inline]
fn is_excluded_polymer_ptm_hetatm(
    meta: &ExtractedStructureMeta,
    comp_tok: &[u8],
    entity_id_tok: Option<&[u8]>,
    has_valid_label_seq_id: bool,
) -> bool {
    let on_polymer_entity =
        has_valid_label_seq_id && entity_id_tok.is_some_and(|ent| meta.is_polymer_entity_id(ent));
    on_polymer_entity || meta.is_polymer_linking_ccd_code(trim_ascii_fast(comp_tok))
}

fn compact_excluded_polymer_ptm_hetatms(
    meta: &ExtractedStructureMeta,
    hetatm_atoms: &mut Vec<HetatmHeavyAtom>,
    provenance: &[MmcifHetatmProvenance<'_>],
) {
    if hetatm_atoms.is_empty()
        || (meta.polymer_entity_ids.is_empty() && meta.polymer_linking_ccd_codes.is_empty())
    {
        return;
    }
    let mut write_idx = 0usize;
    for read_idx in 0..hetatm_atoms.len() {
        let prov = provenance[read_idx];
        if !is_excluded_polymer_ptm_hetatm(
            meta,
            prov.comp_tok,
            prov.entity_id_tok,
            prov.has_valid_label_seq_id,
        ) {
            if write_idx != read_idx {
                hetatm_atoms[write_idx] = hetatm_atoms[read_idx];
            }
            write_idx += 1;
        }
    }
    hetatm_atoms.truncate(write_idx);
}

struct MmcifAtomRowSink<'a> {
    row_tokens: [&'a [u8]; MAX_MMCIF_COLS],
    cursor: ActiveMmcifResidueCursor<'a>,
    meta: ExtractedStructureMeta,
    builders: Vec<ChainModelBuilder>,
    hetatm_atoms: Vec<HetatmHeavyAtom>,
    hetatm_provenance: Vec<MmcifHetatmProvenance<'a>>,
}

impl Default for MmcifAtomRowSink<'_> {
    fn default() -> Self {
        Self {
            row_tokens: [&[]; MAX_MMCIF_COLS],
            cursor: ActiveMmcifResidueCursor::default(),
            meta: ExtractedStructureMeta::default(),
            builders: Vec::new(),
            hetatm_atoms: Vec::new(),
            hetatm_provenance: Vec::new(),
        }
    }
}

#[inline]
fn try_push_mmcif_non_polymer_hetatm<'a>(
    cols: &MmcifAtomSiteColumns,
    tokens: &[&'a [u8]],
    meta: &ExtractedStructureMeta,
    hetatm_atoms: &mut Vec<HetatmHeavyAtom>,
    hetatm_provenance: &mut Vec<MmcifHetatmProvenance<'a>>,
) -> bool {
    let Some(comp_tok) = MmcifAtomSiteColumns::tok(cols.comp_id, tokens) else {
        return true;
    };
    if trim_ascii_fast(comp_tok) == b"HOH" {
        return true;
    }
    let has_valid_label_seq_id = cols.label_seq_id.is_some_and(|c| {
        MmcifAtomSiteColumns::tok(Some(c), tokens)
            .and_then(clean_mmcif_val_bytes)
            .is_some()
    });
    let is_polymer_hetatm = parse_three_letter_residue_bytes(comp_tok).is_some()
        && (cols.label_seq_id.is_none() || has_valid_label_seq_id);
    if is_polymer_hetatm {
        return false;
    }
    let entity_id_tok =
        MmcifAtomSiteColumns::tok(cols.label_entity_id, tokens).and_then(clean_mmcif_val_bytes);
    if is_excluded_polymer_ptm_hetatm(meta, comp_tok, entity_id_tok, has_valid_label_seq_id) {
        return true;
    }
    let model_tok = MmcifAtomSiteColumns::tok(cols.model_num, tokens).unwrap_or(b"1");
    let model_num = parse_u16_fast_bytes(model_tok).unwrap_or(1);
    let alt_loc =
        MmcifAtomSiteColumns::tok(cols.alt_id, tokens).map_or(b' ', normalize_alt_loc_byte);
    if model_num == 1
        && is_primary_hetatm_alt_loc(alt_loc)
        && hetatm_atoms.len() < MAX_HETATM_ATOMS_PER_ENTRY
    {
        let atom_tok = MmcifAtomSiteColumns::tok(cols.atom_id, tokens).unwrap_or(&[]);
        let elem_tok = MmcifAtomSiteColumns::tok(cols.type_symbol, tokens).unwrap_or(&[]);
        if !is_hydrogen_atom_bytes(atom_tok, elem_tok)
            && let Ok(comp_str) = std::str::from_utf8(comp_tok)
            && let Some(code) = CofactorCode::from_hetatm_comp_id(comp_str)
            && let (Some(x), Some(y), Some(z)) = (
                MmcifAtomSiteColumns::tok(cols.cartn_x, tokens).and_then(parse_f32_fast_bytes),
                MmcifAtomSiteColumns::tok(cols.cartn_y, tokens).and_then(parse_f32_fast_bytes),
                MmcifAtomSiteColumns::tok(cols.cartn_z, tokens).and_then(parse_f32_fast_bytes),
            )
        {
            let chain_tok = MmcifAtomSiteColumns::tok(cols.asym_id, tokens).unwrap_or(b"A");
            let seq_tok = MmcifAtomSiteColumns::tok(cols.auth_seq_id, tokens)
                .filter(|t| clean_mmcif_val_bytes(t).is_some())
                .or_else(|| MmcifAtomSiteColumns::tok(cols.label_seq_id, tokens))
                .unwrap_or(b"0");
            let ins_code = MmcifAtomSiteColumns::tok(cols.ins_code, tokens)
                .and_then(clean_mmcif_val_bytes)
                .and_then(|t| t.first().copied())
                .unwrap_or(b' ');
            let donor_kind = HetatmDonorKind::from_atom_and_element(code, atom_tok, elem_tok);
            let instance_key = hash_hetatm_instance_key(chain_tok, seq_tok, ins_code);
            hetatm_atoms.push(HetatmHeavyAtom {
                code,
                xyz: [x, y, z],
                donor_kind,
                instance_key,
            });
            hetatm_provenance.push(MmcifHetatmProvenance {
                comp_tok,
                entity_id_tok,
                has_valid_label_seq_id,
            });
        }
    }
    true
}

#[derive(Copy, Clone)]
struct MmcifRowDispatchFlags {
    is_hetatm: bool,
    same_res_continuation: bool,
    slot_bit: u8,
    alt_loc: u8,
    occ_q: u16,
}

#[inline]
fn resolve_mmcif_row_residue<'a>(
    cols: &MmcifAtomSiteColumns,
    tokens: &[&'a [u8]],
    flags: MmcifRowDispatchFlags,
    cursor: &mut ActiveMmcifResidueCursor<'a>,
    builders: &mut Vec<ChainModelBuilder>,
) -> Option<(ResidueAtomHeader, usize)> {
    if flags.same_res_continuation {
        let res = cursor.residue?;
        cursor.seen_slots_mask |= flags.slot_bit;
        return Some((
            ResidueAtomHeader {
                key: ResidueAccumulatorKey {
                    seq_origin: cursor.seq_origin,
                    res_seq: cursor.res_seq,
                    ins_code: cursor.eff_ins_code,
                },
                auth_res_seq: cursor.auth_res_seq,
                auth_ins_code: cursor.raw_ins_code,
                alt_loc: flags.alt_loc,
                occ_q: flags.occ_q,
                residue: res,
            },
            cursor.builder_idx,
        ));
    }
    let comp_tok = MmcifAtomSiteColumns::tok(cols.comp_id, tokens)?;
    let label_seq_tok = MmcifAtomSiteColumns::tok(cols.label_seq_id, tokens).unwrap_or(&[]);
    let auth_seq_tok = MmcifAtomSiteColumns::tok(cols.auth_seq_id, tokens).unwrap_or(&[]);
    let asym_tok = MmcifAtomSiteColumns::tok(cols.asym_id, tokens).unwrap_or(b"A");
    let raw_ins_code = MmcifAtomSiteColumns::tok(cols.ins_code, tokens)
        .and_then(clean_mmcif_val_bytes)
        .and_then(|s| s.first().copied())
        .unwrap_or(b' ');
    let model_tok = MmcifAtomSiteColumns::tok(cols.model_num, tokens).unwrap_or(b"1");
    let key = MmcifRowResidueKey {
        is_hetatm: flags.is_hetatm,
        label_seq_tok,
        auth_seq_tok,
        raw_ins_code,
        alt_loc: flags.alt_loc,
        occ_q: flags.occ_q,
        comp_tok,
        asym_tok,
        model_tok,
        slot_bit: flags.slot_bit,
    };
    cursor.resolve_or_update(key, builders)
}

#[inline]
fn capture_chain_atom_metadata(
    cols: &MmcifAtomSiteColumns,
    tokens: &[&[u8]],
    need_sifts: bool,
    builder: &mut ChainModelBuilder,
    meta: &mut ExtractedStructureMeta,
) {
    if need_sifts
        && let Some(s_val) = MmcifAtomSiteColumns::tok(cols.sifts_acc, tokens)
        && let Some(cleaned) = clean_mmcif_val_bytes(s_val)
        && let Ok(s_str) = std::str::from_utf8(cleaned)
    {
        if builder.sifts_accession.is_empty() {
            s_str.clone_into(&mut builder.sifts_accession);
        }
        if meta.db_accession.is_empty() {
            s_str.clone_into(&mut meta.db_accession);
        }
    }
    if let Some(la_tok) = MmcifAtomSiteColumns::tok(cols.label_asym_id, tokens)
        && let Some(cleaned) = clean_mmcif_val_bytes(la_tok)
        && !builder
            .label_asym_ids
            .iter()
            .any(|existing| existing.as_bytes() == cleaned)
        && let Ok(la_str) = std::str::from_utf8(cleaned)
    {
        builder.label_asym_ids.push(la_str.to_owned());
    }
    if builder.entity_id.is_empty()
        && let Some(ent_tok) = MmcifAtomSiteColumns::tok(cols.label_entity_id, tokens)
        && let Some(cleaned) = clean_mmcif_val_bytes(ent_tok)
        && let Ok(ent_str) = std::str::from_utf8(cleaned)
    {
        ent_str.clone_into(&mut builder.entity_id);
    }
}

#[inline]
fn record_mmcif_atom_coords(
    cols: &MmcifAtomSiteColumns,
    tokens: &[&[u8]],
    atom_kind: MmcifAtomKind,
    hdr: ResidueAtomHeader,
    builder: &mut ChainModelBuilder,
) {
    let (Some(x), Some(y), Some(z)) = (
        MmcifAtomSiteColumns::tok(cols.cartn_x, tokens).and_then(parse_f32_fast_bytes),
        MmcifAtomSiteColumns::tok(cols.cartn_y, tokens).and_then(parse_f32_fast_bytes),
        MmcifAtomSiteColumns::tok(cols.cartn_z, tokens).and_then(parse_f32_fast_bytes),
    ) else {
        return;
    };
    match atom_kind {
        MmcifAtomKind::Backbone(slot) => {
            let b_iso = if builder.needs_b_factor(hdr, slot) {
                MmcifAtomSiteColumns::tok(cols.b_iso, tokens)
                    .and_then(parse_f32_fast_bytes)
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            builder.push_atom(hdr, slot, [x, y, z], b_iso);
        }
        MmcifAtomKind::Sidechain {
            chi_slot,
            coordinating,
            donor_flags,
        } => {
            if let Some(c_slot) = chi_slot {
                builder.push_chi_atom(hdr, c_slot, [x, y, z]);
            }
            if coordinating && builder.model_num == 1 {
                builder.push_sidechain_atom_with_flags(hdr, [x, y, z], donor_flags);
            }
        }
        MmcifAtomKind::HetatmLigand => {}
    }
}

#[inline]
fn push_mmcif_atom_row<'a>(
    cols: &MmcifAtomSiteColumns,
    line_bytes: &'a [u8],
    sink: &mut MmcifAtomRowSink<'a>,
) {
    let cur_b = sink
        .cursor
        .valid
        .then(|| sink.builders.get(sink.cursor.builder_idx))
        .flatten();
    let need_sifts = cols.sifts_acc.is_some() && cur_b.is_none_or(|b| b.sifts_accession.is_empty());
    let need_label_meta = (cols.label_asym_id.is_some()
        && cur_b.is_none_or(|b| b.label_asym_ids.is_empty()))
        || (cols.label_entity_id.is_some() && cur_b.is_none_or(|b| b.entity_id.is_empty()));
    let Some((num_tokens, atom_kind, same_res_continuation)) = scan_mmcif_atom_tokens(
        line_bytes,
        cols,
        need_sifts || need_label_meta,
        &sink.cursor,
        &mut sink.row_tokens,
    ) else {
        return;
    };
    let tokens = &sink.row_tokens[..num_tokens];

    let is_hetatm = cols.group_pdb.is_some()
        && match MmcifAtomSiteColumns::tok(cols.group_pdb, tokens) {
            Some(b"ATOM") => false,
            Some(b"HETATM") => true,
            _ => return,
        };

    let alt_loc =
        MmcifAtomSiteColumns::tok(cols.alt_id, tokens).map_or(b' ', normalize_alt_loc_byte);

    if is_hetatm
        && try_push_mmcif_non_polymer_hetatm(
            cols,
            tokens,
            &sink.meta,
            &mut sink.hetatm_atoms,
            &mut sink.hetatm_provenance,
        )
    {
        return;
    }

    let atom_kind = if is_hetatm {
        let atom_tok = MmcifAtomSiteColumns::tok(cols.atom_id, tokens).unwrap_or(&[]);
        let elem_tok = MmcifAtomSiteColumns::tok(cols.type_symbol, tokens).unwrap_or(&[]);
        match atom_kind {
            MmcifAtomKind::Backbone(slot) => MmcifAtomKind::Backbone(slot),
            MmcifAtomKind::Sidechain { chi_slot, .. } => {
                let mod_kind = classify_modified_hetatm_sidechain_donor(atom_tok, elem_tok);
                let coordinating = mod_kind != ModifiedSidechainDonorKind::None;
                MmcifAtomKind::Sidechain {
                    chi_slot,
                    coordinating,
                    donor_flags: SidechainDonorFlags::from_modified_kind(mod_kind),
                }
            }
            MmcifAtomKind::HetatmLigand => {
                let mod_kind = classify_modified_hetatm_sidechain_donor(atom_tok, elem_tok);
                if mod_kind == ModifiedSidechainDonorKind::None {
                    return;
                }
                MmcifAtomKind::Sidechain {
                    chi_slot: None,
                    coordinating: true,
                    donor_flags: SidechainDonorFlags::from_modified_kind(mod_kind),
                }
            }
        }
    } else {
        atom_kind
    };

    let slot_bit = match atom_kind {
        MmcifAtomKind::Backbone(slot) => 1u8 << (slot as u8),
        MmcifAtomKind::Sidechain { .. } => 0,
        MmcifAtomKind::HetatmLigand => return,
    };

    let occ_q = if alt_loc == b' ' {
        0
    } else {
        MmcifAtomSiteColumns::tok(cols.occupancy, tokens)
            .and_then(parse_f32_fast_bytes)
            .map_or(0, quantize_occupancy_bps)
    };

    let Some((hdr, builder_idx)) = resolve_mmcif_row_residue(
        cols,
        tokens,
        MmcifRowDispatchFlags {
            is_hetatm,
            same_res_continuation,
            slot_bit,
            alt_loc,
            occ_q,
        },
        &mut sink.cursor,
        &mut sink.builders,
    ) else {
        return;
    };

    let builder = &mut sink.builders[builder_idx];
    if !same_res_continuation || need_sifts || need_label_meta {
        capture_chain_atom_metadata(cols, tokens, need_sifts, builder, &mut sink.meta);
    }
    record_mmcif_atom_coords(cols, tokens, atom_kind, hdr, builder);
}

#[inline]
fn apply_mmcif_entity_src_kv(key: &str, val: &str, meta: &mut ExtractedStructureMeta) -> bool {
    match key {
        "_entity_src_nat.entity_id" => {
            if meta.pending_scalar_src_nat.entity_id.is_empty() {
                val.clone_into(&mut meta.pending_scalar_src_nat.entity_id);
            }
        }
        "_entity_src_nat.gene_src_gene" | "_entity_src_nat.pdbx_gene_src_gene" => {
            if meta.pending_scalar_src_nat.gene_name.is_empty() {
                val.clone_into(&mut meta.pending_scalar_src_nat.gene_name);
            }
        }
        "_entity_src_gen.entity_id" => {
            if meta.pending_scalar_src_gen.entity_id.is_empty() {
                val.clone_into(&mut meta.pending_scalar_src_gen.entity_id);
            }
        }
        "_entity_src_gen.pdbx_gene_src_gene" => {
            if meta.pending_scalar_src_gen.gene_name.is_empty() {
                val.clone_into(&mut meta.pending_scalar_src_gen.gene_name);
            }
        }
        "_entity_src_nat.pdbx_ncbi_taxonomy_id" => {
            let parsed = val.parse::<u32>().ok().and_then(TaxId::new);
            if meta.pending_scalar_src_nat.tax_id.is_none() {
                meta.pending_scalar_src_nat.tax_id = parsed;
            }
            if meta.tax_id.is_none() {
                meta.tax_id = parsed;
            }
        }
        "_entity_src_gen.pdbx_gene_src_ncbi_taxonomy_id" => {
            let parsed = val.parse::<u32>().ok().and_then(TaxId::new);
            if meta.pending_scalar_src_gen.tax_id.is_none() {
                meta.pending_scalar_src_gen.tax_id = parsed;
            }
            if meta.tax_id.is_none() {
                meta.tax_id = parsed;
            }
        }
        "_entity_src_nat.pdbx_organism_scientific" => {
            if meta.pending_scalar_src_nat.organism_scientific.is_empty() {
                val.clone_into(&mut meta.pending_scalar_src_nat.organism_scientific);
            }
            if meta.organism_scientific.is_empty() {
                val.clone_into(&mut meta.organism_scientific);
            }
        }
        "_entity_src_gen.pdbx_gene_src_scientific_name" => {
            if meta.pending_scalar_src_gen.organism_scientific.is_empty() {
                val.clone_into(&mut meta.pending_scalar_src_gen.organism_scientific);
            }
            if meta.organism_scientific.is_empty() {
                val.clone_into(&mut meta.organism_scientific);
            }
        }
        _ => return false,
    }
    true
}

#[inline]
fn apply_mmcif_struct_ref_kv(key: &str, val: &str, meta: &mut ExtractedStructureMeta) -> bool {
    match key {
        "_struct_ref.id" => {
            if meta.pending_scalar_struct_ref.ref_id.is_empty() {
                val.clone_into(&mut meta.pending_scalar_struct_ref.ref_id);
            }
        }
        "_struct_ref.entity_id" => {
            if meta.pending_scalar_struct_ref.entity_id.is_empty() {
                val.clone_into(&mut meta.pending_scalar_struct_ref.entity_id);
            }
        }
        "_struct_ref.db_name" => {
            if meta.pending_scalar_struct_ref.db_name.is_empty() {
                val.clone_into(&mut meta.pending_scalar_struct_ref.db_name);
            }
            if meta.db_name.is_empty() {
                val.clone_into(&mut meta.db_name);
            }
        }
        "_struct_ref.pdbx_db_accession" => {
            if meta.pending_scalar_struct_ref.db_accession.is_empty() {
                val.clone_into(&mut meta.pending_scalar_struct_ref.db_accession);
            }
            if meta.db_accession.is_empty() {
                val.clone_into(&mut meta.db_accession);
            }
        }
        "_struct_ref.db_code" => {
            if meta.pending_scalar_struct_ref.db_code.is_empty() {
                val.clone_into(&mut meta.pending_scalar_struct_ref.db_code);
            }
            if meta.db_code.is_empty() {
                val.clone_into(&mut meta.db_code);
            }
        }
        _ => return apply_mmcif_struct_ref_seq_kv(key, val, meta),
    }
    true
}

#[inline]
fn apply_mmcif_struct_ref_seq_kv(key: &str, val: &str, meta: &mut ExtractedStructureMeta) -> bool {
    let sseq = &mut meta.pending_scalar_struct_ref_seq;
    match key {
        "_struct_ref_seq.ref_id" => {
            if sseq.seg.ref_id.is_empty() {
                val.clone_into(&mut sseq.seg.ref_id);
            }
        }
        "_struct_ref_seq.pdbx_strand_id" | "_struct_ref_seq.strand_id" => {
            if sseq.strand_id.is_empty() {
                val.clone_into(&mut sseq.strand_id);
            }
        }
        "_struct_ref_seq.pdbx_db_accession" => {
            if sseq.seg.db_accession.is_empty() {
                val.clone_into(&mut sseq.seg.db_accession);
            }
            if meta.db_accession.is_empty() {
                val.clone_into(&mut meta.db_accession);
            }
        }
        "_struct_ref_seq.seq_db_align_begin" | "_struct_ref_seq.db_align_beg" => {
            let parsed = val.parse::<u16>().ok().filter(|&v| v > 0);
            if sseq.seg.db_align_beg.is_none() {
                sseq.seg.db_align_beg = parsed;
            }
            if meta.ref_align.uniprot_db_start.is_none() {
                meta.ref_align.uniprot_db_start = parsed;
            }
        }
        "_struct_ref_seq.seq_db_align_end" | "_struct_ref_seq.db_align_end" => {
            if sseq.seg.db_align_end.is_none() {
                sseq.seg.db_align_end = val.parse::<u16>().ok().filter(|&v| v > 0);
            }
        }
        "_struct_ref_seq.seq_align_beg" => {
            let parsed = val.parse::<i32>().ok();
            if sseq.seg.seq_align_beg.is_none() {
                sseq.seg.seq_align_beg = parsed;
            }
            if meta.ref_align.label_poly_pos.is_none() {
                meta.ref_align.label_poly_pos = parsed;
            }
        }
        "_struct_ref_seq.seq_align_end" => {
            if sseq.seg.seq_align_end.is_none() {
                sseq.seg.seq_align_end = val.parse::<i32>().ok();
            }
        }
        "_struct_ref_seq.pdbx_auth_seq_align_beg" | "_struct_ref_seq.auth_seq_align_beg" => {
            let parsed = val.parse::<i32>().ok();
            if sseq.seg.auth_seq_align_beg.is_none() {
                sseq.seg.auth_seq_align_beg = parsed;
            }
            if meta.ref_align.auth_res_seq.is_none() {
                meta.ref_align.auth_res_seq = parsed;
            }
        }
        "_struct_ref_seq.pdbx_auth_seq_align_end" | "_struct_ref_seq.auth_seq_align_end" => {
            if sseq.seg.auth_seq_align_end.is_none() {
                sseq.seg.auth_seq_align_end = val.parse::<i32>().ok();
            }
        }
        _ => return false,
    }
    true
}

#[inline]
fn apply_mmcif_metadata_kv(key: &str, raw_val: &str, meta: &mut ExtractedStructureMeta) {
    let Some(val) = clean_mmcif_val(raw_val) else {
        return;
    };
    if apply_mmcif_entity_src_kv(key, val, meta) || apply_mmcif_struct_ref_kv(key, val, meta) {
        return;
    }
    match key {
        "_entry.id" => val.clone_into(&mut meta.entry_id),
        "_database_2.database_id" if val.eq_ignore_ascii_case("AlphaFoldDB") => {
            meta.is_alphafold_db = true;
        }
        "_entity.pdbx_description" | "_struct.title" if meta.title.is_empty() => {
            val.clone_into(&mut meta.title);
        }
        "_ma_target_ref_db_details.db_accession" if meta.db_accession.is_empty() => {
            val.clone_into(&mut meta.db_accession);
        }
        "_ma_target_ref_db_details.db_code" if meta.db_code.is_empty() => {
            val.clone_into(&mut meta.db_code);
        }
        "_ma_target_ref_db_details.gene_name" if meta.gene_name.is_empty() => {
            val.clone_into(&mut meta.gene_name);
            meta.scalar_gene_from_ma = true;
        }
        "_ma_target_ref_db_details.ncbi_taxonomy_id" if meta.tax_id.is_none() => {
            meta.tax_id = val.parse::<u32>().ok().and_then(TaxId::new);
        }
        "_ma_target_ref_db_details.organism_scientific" if meta.organism_scientific.is_empty() => {
            val.clone_into(&mut meta.organism_scientific);
        }
        "_ma_target_ref_db_details.seq_db_align_begin"
            if meta.ref_align.uniprot_db_start.is_none() =>
        {
            meta.ref_align.uniprot_db_start = val.parse::<u16>().ok().filter(|&v| v > 0);
        }
        "_ma_target_ref_db_details.seq_label_begin" if meta.ref_align.label_poly_pos.is_none() => {
            meta.ref_align.label_poly_pos = val.parse::<i32>().ok();
        }
        "_ma_qa_metric.id" if meta.pending_scalar_ma_qa_metric.id.is_empty() => {
            val.clone_into(&mut meta.pending_scalar_ma_qa_metric.id);
        }
        "_ma_qa_metric.name" if meta.pending_scalar_ma_qa_metric.name.is_empty() => {
            val.clone_into(&mut meta.pending_scalar_ma_qa_metric.name);
        }
        "_ma_qa_metric.type" if meta.pending_scalar_ma_qa_metric.metric_type.is_empty() => {
            val.clone_into(&mut meta.pending_scalar_ma_qa_metric.metric_type);
        }
        "_ma_qa_metric_global.metric_id"
            if meta.pending_scalar_ma_qa_global.metric_id.is_empty() =>
        {
            val.clone_into(&mut meta.pending_scalar_ma_qa_global.metric_id);
        }
        "_ma_qa_metric_global.model_id" if meta.pending_scalar_ma_qa_global.model_id.is_empty() => {
            val.clone_into(&mut meta.pending_scalar_ma_qa_global.model_id);
        }
        "_ma_qa_metric_global.metric_value" if meta.pending_scalar_ma_qa_global.value.is_none() => {
            meta.pending_scalar_ma_qa_global.value = val.parse::<f32>().ok();
        }
        "_refine.ls_d_res_high" | "_em_3d_reconstruction.resolution"
            if meta.resolution.is_none() =>
        {
            meta.resolution = val
                .parse::<f32>()
                .ok()
                .and_then(ExperimentalResolution::from_angstroms);
        }
        "_entity_poly.entity_id" => {
            meta.record_polymer_entity_id(val);
        }
        "_entity_poly.pdbx_seq_one_letter_code_can" => {
            let n = count_mmcif_entity_poly_residues(val);
            if n > 0 {
                meta.full_chain_len = n;
            }
        }
        "_entity_poly.pdbx_seq_one_letter_code" if meta.full_chain_len == 0 => {
            let n = count_mmcif_entity_poly_residues(val);
            if n > 0 {
                meta.full_chain_len = n;
            }
        }
        "_chem_comp.id" => {
            val.clone_into(&mut meta.pending_scalar_chem_comp.id);
            meta.flush_pending_scalar_chem_comp();
        }
        "_chem_comp.type" => {
            val.clone_into(&mut meta.pending_scalar_chem_comp.comp_type);
            meta.flush_pending_scalar_chem_comp();
        }
        _ => {
            if !apply_mmcif_release_date_kv(key, val, meta)
                && !apply_mmcif_struct_conn_kv(key, val, meta)
            {
                apply_mmcif_assembly_kv(key, val, meta);
            }
        }
    }
}

fn apply_mmcif_release_date_kv(key: &str, val: &str, meta: &mut ExtractedStructureMeta) -> bool {
    match key {
        "_pdbx_audit_revision_history.revision_date" => {
            meta.record_primary_revision_date(StructureReleaseDate::parse_iso_ymd(val));
            true
        }
        "_database_PDB_rev.date" => {
            meta.record_legacy_pdb_rev_date(StructureReleaseDate::parse_iso_ymd(val));
            true
        }
        "_database_PDB_rev.date_original"
        | "_pdbx_database_status.recvd_initial_deposition_date" => {
            meta.record_fallback_deposition_date(StructureReleaseDate::parse_iso_ymd(val));
            true
        }
        _ => false,
    }
}

fn oper_matrix_slot(tag: &str) -> Option<usize> {
    match tag {
        "_pdbx_struct_oper_list.matrix[1][1]" => Some(0),
        "_pdbx_struct_oper_list.matrix[1][2]" => Some(1),
        "_pdbx_struct_oper_list.matrix[1][3]" => Some(2),
        "_pdbx_struct_oper_list.matrix[2][1]" => Some(3),
        "_pdbx_struct_oper_list.matrix[2][2]" => Some(4),
        "_pdbx_struct_oper_list.matrix[2][3]" => Some(5),
        "_pdbx_struct_oper_list.matrix[3][1]" => Some(6),
        "_pdbx_struct_oper_list.matrix[3][2]" => Some(7),
        "_pdbx_struct_oper_list.matrix[3][3]" => Some(8),
        _ => None,
    }
}

fn oper_vector_slot(tag: &str) -> Option<usize> {
    match tag {
        "_pdbx_struct_oper_list.vector[1]" => Some(0),
        "_pdbx_struct_oper_list.vector[2]" => Some(1),
        "_pdbx_struct_oper_list.vector[3]" => Some(2),
        _ => None,
    }
}

fn apply_mmcif_struct_conn_kv(key: &str, val: &str, meta: &mut ExtractedStructureMeta) -> bool {
    if !key.starts_with("_struct_conn.") {
        return false;
    }
    if key == "_struct_conn.id" && !meta.pending_scalar_struct_conn.conn_type_id.is_empty() {
        meta.flush_pending_scalar_struct_conn();
    }
    let sc = &mut meta.pending_scalar_struct_conn;
    match key {
        "_struct_conn.conn_type_id" => val.clone_into(&mut sc.conn_type_id),
        "_struct_conn.ptnr1_label_asym_id" => val.clone_into(&mut sc.bond.ptnr1.label_asym_id),
        "_struct_conn.ptnr1_auth_asym_id" => val.clone_into(&mut sc.bond.ptnr1.auth_asym_id),
        "_struct_conn.ptnr1_label_seq_id" => {
            sc.bond.ptnr1.label_seq_id = parse_i32_fast_bytes(val.as_bytes());
        }
        "_struct_conn.ptnr1_auth_seq_id" => {
            sc.bond.ptnr1.auth_seq_id = parse_mmcif_auth_seq_opt(val.as_bytes());
        }
        "_struct_conn.pdbx_ptnr1_PDB_ins_code" => {
            let b = val.as_bytes().first().copied().unwrap_or(b' ');
            sc.bond.ptnr1.ins_code = if matches!(b, b'.' | b'?') { b' ' } else { b };
        }
        "_struct_conn.ptnr1_symmetry" => val.clone_into(&mut sc.bond.ptnr1.symmetry),
        "_struct_conn.ptnr2_label_asym_id" => val.clone_into(&mut sc.bond.ptnr2.label_asym_id),
        "_struct_conn.ptnr2_auth_asym_id" => val.clone_into(&mut sc.bond.ptnr2.auth_asym_id),
        "_struct_conn.ptnr2_label_seq_id" => {
            sc.bond.ptnr2.label_seq_id = parse_i32_fast_bytes(val.as_bytes());
        }
        "_struct_conn.ptnr2_auth_seq_id" => {
            sc.bond.ptnr2.auth_seq_id = parse_mmcif_auth_seq_opt(val.as_bytes());
        }
        "_struct_conn.pdbx_ptnr2_PDB_ins_code" => {
            let b = val.as_bytes().first().copied().unwrap_or(b' ');
            sc.bond.ptnr2.ins_code = if matches!(b, b'.' | b'?') { b' ' } else { b };
        }
        "_struct_conn.ptnr2_symmetry" => val.clone_into(&mut sc.bond.ptnr2.symmetry),
        _ => {}
    }
    true
}

fn apply_mmcif_assembly_kv(key: &str, val: &str, meta: &mut ExtractedStructureMeta) {
    if key == "_pdbx_struct_oper_list.id" {
        val.clone_into(&mut meta.pending_kv_oper.id);
    } else if let Some(slot) = oper_matrix_slot(key) {
        meta.pending_kv_oper.rot[slot] = val.parse::<f64>().ok();
    } else if let Some(slot) = oper_vector_slot(key) {
        meta.pending_kv_oper.trans[slot] = val.parse::<f64>().ok();
    } else if key == "_pdbx_struct_assembly_gen.assembly_id" {
        val.clone_into(&mut meta.pending_kv_assembly_gen.assembly_id);
    } else if key == "_pdbx_struct_assembly_gen.oper_expression" {
        val.clone_into(&mut meta.pending_kv_assembly_gen.oper_expression);
    } else if key == "_pdbx_struct_assembly_gen.asym_id_list" {
        val.clone_into(&mut meta.pending_kv_assembly_gen.asym_id_list);
    }
}

/// Closed discriminator for `mmCIF` `loop_` categories (`INV-P3D-MMCIF-LOOP-XREF-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MmcifMetadataTableKind {
    Entity = 0,
    EntityPoly = 1,
    EntitySrcNat = 2,
    EntitySrcGen = 3,
    StructRef = 4,
    StructRefSeq = 5,
    StructOperList = 6,
    StructAssemblyGen = 7,
    MaQaMetric = 8,
    MaQaMetricGlobal = 9,
    ChemComp = 10,
    PdbxAuditRevisionHistory = 11,
    DatabasePdbRev = 12,
    PdbxDatabaseStatus = 13,
    StructConn = 14,
}

impl MmcifMetadataTableKind {
    #[inline]
    fn from_first_header(col_tag: &str) -> Option<Self> {
        if col_tag.starts_with("_entity.") {
            Some(Self::Entity)
        } else if col_tag.starts_with("_entity_poly.") {
            Some(Self::EntityPoly)
        } else if col_tag.starts_with("_entity_src_nat.") {
            Some(Self::EntitySrcNat)
        } else if col_tag.starts_with("_entity_src_gen.") {
            Some(Self::EntitySrcGen)
        } else if col_tag.starts_with("_struct_ref.") {
            Some(Self::StructRef)
        } else if col_tag.starts_with("_struct_ref_seq.") {
            Some(Self::StructRefSeq)
        } else if col_tag.starts_with("_struct_conn.") {
            Some(Self::StructConn)
        } else if col_tag.starts_with("_pdbx_struct_oper_list.") {
            Some(Self::StructOperList)
        } else if col_tag.starts_with("_pdbx_struct_assembly_gen.") {
            Some(Self::StructAssemblyGen)
        } else if col_tag.starts_with("_ma_qa_metric.") {
            Some(Self::MaQaMetric)
        } else if col_tag.starts_with("_ma_qa_metric_global.") {
            Some(Self::MaQaMetricGlobal)
        } else if col_tag.starts_with("_chem_comp.") {
            Some(Self::ChemComp)
        } else if col_tag.starts_with("_pdbx_audit_revision_history.") {
            Some(Self::PdbxAuditRevisionHistory)
        } else if col_tag.starts_with("_database_PDB_rev.") {
            Some(Self::DatabasePdbRev)
        } else if col_tag.starts_with("_pdbx_database_status.") {
            Some(Self::PdbxDatabaseStatus)
        } else {
            None
        }
    }
}

/// Dedicated column offsets for `_struct_ref_seq` (`INV-S1B-7`).
#[derive(Copy, Clone, Debug)]
struct MmcifStructRefSeqTable {
    num_cols: u8,
    ref_id: Option<u8>,
    strand_id: Option<u8>,
    db_acc: Option<u8>,
    seq_align_beg: Option<u8>,
    seq_align_end: Option<u8>,
    auth_seq_align_beg: Option<u8>,
    auth_seq_align_end: Option<u8>,
    db_align_beg: Option<u8>,
    db_align_end: Option<u8>,
}

impl MmcifStructRefSeqTable {
    fn from_headers(headers: &[&str]) -> Option<Self> {
        let num_cols = u8::try_from(headers.len()).ok()?;
        if num_cols == 0 {
            return None;
        }
        let mut t = Self {
            num_cols,
            ref_id: None,
            strand_id: None,
            db_acc: None,
            seq_align_beg: None,
            seq_align_end: None,
            auth_seq_align_beg: None,
            auth_seq_align_end: None,
            db_align_beg: None,
            db_align_end: None,
        };
        for (i, &h) in headers.iter().enumerate() {
            let idx = u8::try_from(i).ok()?;
            match h {
                "_struct_ref_seq.ref_id" => t.ref_id = Some(idx),
                "_struct_ref_seq.pdbx_strand_id" | "_struct_ref_seq.strand_id"
                    if t.strand_id.is_none() =>
                {
                    t.strand_id = Some(idx);
                }
                "_struct_ref_seq.pdbx_db_accession" => t.db_acc = Some(idx),
                "_struct_ref_seq.seq_align_beg" => t.seq_align_beg = Some(idx),
                "_struct_ref_seq.seq_align_end" => t.seq_align_end = Some(idx),
                "_struct_ref_seq.pdbx_auth_seq_align_beg"
                | "_struct_ref_seq.auth_seq_align_beg"
                    if t.auth_seq_align_beg.is_none() =>
                {
                    t.auth_seq_align_beg = Some(idx);
                }
                "_struct_ref_seq.pdbx_auth_seq_align_end"
                | "_struct_ref_seq.auth_seq_align_end"
                    if t.auth_seq_align_end.is_none() =>
                {
                    t.auth_seq_align_end = Some(idx);
                }
                "_struct_ref_seq.seq_db_align_begin" | "_struct_ref_seq.db_align_beg"
                    if t.db_align_beg.is_none() =>
                {
                    t.db_align_beg = Some(idx);
                }
                "_struct_ref_seq.seq_db_align_end" | "_struct_ref_seq.db_align_end"
                    if t.db_align_end.is_none() =>
                {
                    t.db_align_end = Some(idx);
                }
                _ => {}
            }
        }
        Some(t)
    }

    fn apply_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let Some(strand) = MmcifStandardMetaTable::cell(self.strand_id, row) else {
            return;
        };
        let ref_id = MmcifStandardMetaTable::cell(self.ref_id, row).unwrap_or("");
        let db_acc = MmcifStandardMetaTable::cell(self.db_acc, row).unwrap_or("");
        let db_align_beg = MmcifStandardMetaTable::cell(self.db_align_beg, row)
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|&v| v > 0);
        let db_align_end = MmcifStandardMetaTable::cell(self.db_align_end, row)
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|&v| v > 0);
        let seq_align_beg = MmcifStandardMetaTable::cell(self.seq_align_beg, row)
            .and_then(|v| v.parse::<i32>().ok());
        let seq_align_end = MmcifStandardMetaTable::cell(self.seq_align_end, row)
            .and_then(|v| v.parse::<i32>().ok());
        let auth_seq_align_beg = MmcifStandardMetaTable::cell(self.auth_seq_align_beg, row)
            .and_then(|v| v.parse::<i32>().ok());
        let auth_seq_align_end = MmcifStandardMetaTable::cell(self.auth_seq_align_end, row)
            .and_then(|v| v.parse::<i32>().ok());
        let ce = meta.upsert_chain_mut(strand);
        ce.raw_ref_segments.push(RawStructRefSeqSegment {
            ref_id: ref_id.to_owned(),
            db_accession: db_acc.to_owned(),
            seq_align_beg,
            seq_align_end,
            auth_seq_align_beg,
            auth_seq_align_end,
            db_align_beg,
            db_align_end,
        });
    }
}

/// Column offsets for standard entity/xref/ModelCIF QA `mmCIF` metadata `loop_` tables.
#[derive(Copy, Clone, Debug)]
struct MmcifStandardMetaTable {
    kind: MmcifMetadataTableKind,
    num_cols: u8,
    col_a: Option<u8>,
    col_b: Option<u8>,
    col_c: Option<u8>,
    col_d: Option<u8>,
    col_e: Option<u8>,
}

/// Column offsets for `_pdbx_struct_oper_list` (`13` matrix/vector/id columns).
#[derive(Copy, Clone, Debug)]
struct MmcifOperListTable {
    num_cols: u8,
    id: Option<u8>,
    matrix: [Option<u8>; 9],
    vector: [Option<u8>; 3],
}

impl MmcifOperListTable {
    fn from_headers(headers: &[&str]) -> Option<Self> {
        let num_cols = u8::try_from(headers.len()).ok()?;
        if num_cols == 0 {
            return None;
        }
        let mut table = Self {
            num_cols,
            id: None,
            matrix: [None; 9],
            vector: [None; 3],
        };
        for (i, &h) in headers.iter().enumerate() {
            let idx = u8::try_from(i).ok()?;
            if h == "_pdbx_struct_oper_list.id" {
                table.id = Some(idx);
            } else if let Some(slot) = oper_matrix_slot(h) {
                table.matrix[slot] = Some(idx);
            } else if let Some(slot) = oper_vector_slot(h) {
                table.vector[slot] = Some(idx);
            }
        }
        Some(table)
    }

    fn apply_row(&self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let Some(id) = MmcifStandardMetaTable::cell(self.id, row) else {
            return;
        };
        let mut rot = [0.0f64; 9];
        for (dst, col) in rot.iter_mut().zip(self.matrix) {
            let Some(val) = MmcifStandardMetaTable::cell(col, row).and_then(|s| s.parse().ok())
            else {
                return;
            };
            *dst = val;
        }
        let mut trans = [0.0f64; 3];
        for (dst, col) in trans.iter_mut().zip(self.vector) {
            let Some(val) = MmcifStandardMetaTable::cell(col, row).and_then(|s| s.parse().ok())
            else {
                return;
            };
            *dst = val;
        }
        if let Some(transform) = Se3Transform::from_row_major_f64(rot, trans)
            && !meta.assembly_opers.iter().any(|o| o.id == id)
        {
            meta.assembly_opers.push(ParsedAssemblyOper {
                id: id.to_owned(),
                transform,
            });
        }
    }
}

/// Column offsets for `_pdbx_struct_assembly_gen`.
#[derive(Copy, Clone, Debug)]
struct MmcifAssemblyGenTable {
    num_cols: u8,
    assembly_id: Option<u8>,
    oper_expression: Option<u8>,
    asym_id_list: Option<u8>,
}

impl MmcifAssemblyGenTable {
    fn from_headers(headers: &[&str]) -> Option<Self> {
        let num_cols = u8::try_from(headers.len()).ok()?;
        if num_cols == 0 {
            return None;
        }
        let mut table = Self {
            num_cols,
            assembly_id: None,
            oper_expression: None,
            asym_id_list: None,
        };
        for (i, &h) in headers.iter().enumerate() {
            let idx = u8::try_from(i).ok()?;
            match h {
                "_pdbx_struct_assembly_gen.assembly_id" => table.assembly_id = Some(idx),
                "_pdbx_struct_assembly_gen.oper_expression" => table.oper_expression = Some(idx),
                "_pdbx_struct_assembly_gen.asym_id_list" => table.asym_id_list = Some(idx),
                _ => {}
            }
        }
        Some(table)
    }

    fn apply_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let Some(asm_id) = MmcifStandardMetaTable::cell(self.assembly_id, row) else {
            return;
        };
        if asm_id != "1" {
            return;
        }
        let (Some(expr), Some(asym_raw)) = (
            MmcifStandardMetaTable::cell(self.oper_expression, row),
            MmcifStandardMetaTable::cell(self.asym_id_list, row),
        ) else {
            return;
        };
        let asym_ids: Vec<String> = asym_raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        if !asym_ids.is_empty() {
            meta.assembly1_gen_rules.push(ParsedAssemblyGenRule {
                oper_expression: expr.to_owned(),
                asym_ids,
            });
        }
    }
}

/// Column offsets for `_struct_conn` authoritative disulfide extraction (`INV-P3D-MMCIF-SSBOND-1`).
#[derive(Copy, Clone, Debug)]
struct MmcifStructConnTable {
    num_cols: u8,
    conn_type_id: Option<u8>,
    p1_label_asym: Option<u8>,
    p1_auth_asym: Option<u8>,
    p1_label_seq: Option<u8>,
    p1_auth_seq: Option<u8>,
    p1_ins_code: Option<u8>,
    p1_sym: Option<u8>,
    p2_label_asym: Option<u8>,
    p2_auth_asym: Option<u8>,
    p2_label_seq: Option<u8>,
    p2_auth_seq: Option<u8>,
    p2_ins_code: Option<u8>,
    p2_sym: Option<u8>,
}

impl MmcifStructConnTable {
    fn from_headers(headers: &[&str]) -> Option<Self> {
        let num_cols = u8::try_from(headers.len()).ok()?;
        if num_cols == 0 {
            return None;
        }
        let mut t = Self {
            num_cols,
            conn_type_id: None,
            p1_label_asym: None,
            p1_auth_asym: None,
            p1_label_seq: None,
            p1_auth_seq: None,
            p1_ins_code: None,
            p1_sym: None,
            p2_label_asym: None,
            p2_auth_asym: None,
            p2_label_seq: None,
            p2_auth_seq: None,
            p2_ins_code: None,
            p2_sym: None,
        };
        for (i, &h) in headers.iter().enumerate() {
            let idx = u8::try_from(i).ok()?;
            match h {
                "_struct_conn.conn_type_id" => t.conn_type_id = Some(idx),
                "_struct_conn.ptnr1_label_asym_id" => t.p1_label_asym = Some(idx),
                "_struct_conn.ptnr1_auth_asym_id" => t.p1_auth_asym = Some(idx),
                "_struct_conn.ptnr1_label_seq_id" => t.p1_label_seq = Some(idx),
                "_struct_conn.ptnr1_auth_seq_id" => t.p1_auth_seq = Some(idx),
                "_struct_conn.pdbx_ptnr1_PDB_ins_code" => t.p1_ins_code = Some(idx),
                "_struct_conn.ptnr1_symmetry" => t.p1_sym = Some(idx),
                "_struct_conn.ptnr2_label_asym_id" => t.p2_label_asym = Some(idx),
                "_struct_conn.ptnr2_auth_asym_id" => t.p2_auth_asym = Some(idx),
                "_struct_conn.ptnr2_label_seq_id" => t.p2_label_seq = Some(idx),
                "_struct_conn.ptnr2_auth_seq_id" => t.p2_auth_seq = Some(idx),
                "_struct_conn.pdbx_ptnr2_PDB_ins_code" => t.p2_ins_code = Some(idx),
                "_struct_conn.ptnr2_symmetry" => t.p2_sym = Some(idx),
                _ => {}
            }
        }
        Some(t)
    }

    fn apply_row(&self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let Some(conn_type) = MmcifStandardMetaTable::cell(self.conn_type_id, row) else {
            return;
        };
        if !conn_type.eq_ignore_ascii_case("disulf") {
            return;
        }
        let build_partner = |la, aa, ls, aseq, ic, sym| RawDisulfidePartnerRef {
            label_asym_id: MmcifStandardMetaTable::cell(la, row)
                .unwrap_or("")
                .to_owned(),
            auth_asym_id: MmcifStandardMetaTable::cell(aa, row)
                .unwrap_or("")
                .to_owned(),
            label_seq_id: MmcifStandardMetaTable::cell(ls, row)
                .and_then(|s| parse_i32_fast_bytes(s.as_bytes())),
            auth_seq_id: MmcifStandardMetaTable::cell(aseq, row)
                .and_then(|s| parse_mmcif_auth_seq_opt(s.as_bytes())),
            ins_code: MmcifStandardMetaTable::cell(ic, row)
                .and_then(|s| s.as_bytes().first().copied())
                .unwrap_or(b' '),
            symmetry: MmcifStandardMetaTable::cell(sym, row)
                .unwrap_or("")
                .to_owned(),
        };
        meta.raw_disulfides.push(RawDisulfideBondRecord {
            ptnr1: build_partner(
                self.p1_label_asym,
                self.p1_auth_asym,
                self.p1_label_seq,
                self.p1_auth_seq,
                self.p1_ins_code,
                self.p1_sym,
            ),
            ptnr2: build_partner(
                self.p2_label_asym,
                self.p2_auth_asym,
                self.p2_label_seq,
                self.p2_auth_seq,
                self.p2_ins_code,
                self.p2_sym,
            ),
        });
    }
}

/// Closed ADT dispatching `mmCIF` metadata `loop_` tables (`INV-P3D-MMCIF-LOOP-XREF-1`).
#[derive(Copy, Clone, Debug)]
enum MmcifMetaLoopTable {
    Standard(MmcifStandardMetaTable),
    StructRefSeq(MmcifStructRefSeqTable),
    StructOperList(MmcifOperListTable),
    StructAssemblyGen(MmcifAssemblyGenTable),
    StructConn(MmcifStructConnTable),
}

impl MmcifMetaLoopTable {
    #[inline]
    const fn num_cols(&self) -> u8 {
        match self {
            Self::Standard(t) => t.num_cols,
            Self::StructRefSeq(t) => t.num_cols,
            Self::StructOperList(t) => t.num_cols,
            Self::StructAssemblyGen(t) => t.num_cols,
            Self::StructConn(t) => t.num_cols,
        }
    }

    fn from_headers(kind: MmcifMetadataTableKind, headers: &[&str]) -> Option<Self> {
        match kind {
            MmcifMetadataTableKind::StructRefSeq => {
                MmcifStructRefSeqTable::from_headers(headers).map(Self::StructRefSeq)
            }
            MmcifMetadataTableKind::StructOperList => {
                MmcifOperListTable::from_headers(headers).map(Self::StructOperList)
            }
            MmcifMetadataTableKind::StructAssemblyGen => {
                MmcifAssemblyGenTable::from_headers(headers).map(Self::StructAssemblyGen)
            }
            MmcifMetadataTableKind::StructConn => {
                MmcifStructConnTable::from_headers(headers).map(Self::StructConn)
            }
            _ => MmcifStandardMetaTable::from_headers(kind, headers).map(Self::Standard),
        }
    }

    fn apply_row(&self, row: &[String], meta: &mut ExtractedStructureMeta) {
        match self {
            Self::Standard(t) => t.apply_row(row, meta),
            Self::StructRefSeq(t) => t.apply_row(row, meta),
            Self::StructOperList(t) => t.apply_row(row, meta),
            Self::StructAssemblyGen(t) => t.apply_row(row, meta),
            Self::StructConn(t) => t.apply_row(row, meta),
        }
    }
}

impl MmcifStandardMetaTable {
    fn from_headers(kind: MmcifMetadataTableKind, headers: &[&str]) -> Option<Self> {
        let num_cols = u8::try_from(headers.len()).ok()?;
        if num_cols == 0 {
            return None;
        }
        let mut table = Self {
            kind,
            num_cols,
            col_a: None,
            col_b: None,
            col_c: None,
            col_d: None,
            col_e: None,
        };
        for (i, &h) in headers.iter().enumerate() {
            let idx = u8::try_from(i).ok()?;
            match (kind, h) {
                (MmcifMetadataTableKind::Entity, "_entity.id")
                | (MmcifMetadataTableKind::EntityPoly, "_entity_poly.entity_id")
                | (MmcifMetadataTableKind::EntitySrcNat, "_entity_src_nat.entity_id")
                | (MmcifMetadataTableKind::EntitySrcGen, "_entity_src_gen.entity_id")
                | (MmcifMetadataTableKind::StructRef, "_struct_ref.id")
                | (MmcifMetadataTableKind::MaQaMetric, "_ma_qa_metric.id")
                | (MmcifMetadataTableKind::MaQaMetricGlobal, "_ma_qa_metric_global.metric_id")
                | (MmcifMetadataTableKind::ChemComp, "_chem_comp.id")
                | (
                    MmcifMetadataTableKind::PdbxAuditRevisionHistory,
                    "_pdbx_audit_revision_history.revision_date",
                )
                | (MmcifMetadataTableKind::DatabasePdbRev, "_database_PDB_rev.date")
                | (
                    MmcifMetadataTableKind::PdbxDatabaseStatus,
                    "_pdbx_database_status.recvd_initial_deposition_date",
                ) => {
                    table.col_a = Some(idx);
                }
                (MmcifMetadataTableKind::Entity, "_entity.pdbx_description")
                | (MmcifMetadataTableKind::EntityPoly, "_entity_poly.pdbx_strand_id")
                | (MmcifMetadataTableKind::EntitySrcNat, "_entity_src_nat.pdbx_ncbi_taxonomy_id")
                | (
                    MmcifMetadataTableKind::EntitySrcGen,
                    "_entity_src_gen.pdbx_gene_src_ncbi_taxonomy_id",
                )
                | (MmcifMetadataTableKind::StructRef, "_struct_ref.entity_id")
                | (MmcifMetadataTableKind::MaQaMetric, "_ma_qa_metric.name")
                | (MmcifMetadataTableKind::MaQaMetricGlobal, "_ma_qa_metric_global.model_id")
                | (MmcifMetadataTableKind::ChemComp, "_chem_comp.type")
                | (MmcifMetadataTableKind::DatabasePdbRev, "_database_PDB_rev.date_original") => {
                    table.col_b = Some(idx);
                }
                (
                    MmcifMetadataTableKind::EntitySrcNat,
                    "_entity_src_nat.pdbx_organism_scientific",
                )
                | (
                    MmcifMetadataTableKind::EntitySrcGen,
                    "_entity_src_gen.pdbx_gene_src_scientific_name",
                )
                | (
                    MmcifMetadataTableKind::EntityPoly,
                    "_entity_poly.pdbx_seq_one_letter_code_can",
                )
                | (MmcifMetadataTableKind::StructRef, "_struct_ref.db_name")
                | (MmcifMetadataTableKind::MaQaMetric, "_ma_qa_metric.type")
                | (MmcifMetadataTableKind::MaQaMetricGlobal, "_ma_qa_metric_global.metric_value") =>
                {
                    table.col_c = Some(idx);
                }
                (MmcifMetadataTableKind::EntitySrcGen, "_entity_src_gen.pdbx_gene_src_gene")
                | (MmcifMetadataTableKind::EntityPoly, "_entity_poly.pdbx_seq_one_letter_code")
                | (MmcifMetadataTableKind::StructRef, "_struct_ref.db_code") => {
                    table.col_d = Some(idx);
                }
                (
                    MmcifMetadataTableKind::EntitySrcNat,
                    "_entity_src_nat.gene_src_gene" | "_entity_src_nat.pdbx_gene_src_gene",
                ) if table.col_d.is_none() => table.col_d = Some(idx),
                (MmcifMetadataTableKind::StructRef, "_struct_ref.pdbx_db_accession") => {
                    table.col_e = Some(idx);
                }
                _ => {}
            }
        }
        Some(table)
    }

    #[inline]
    fn cell(col: Option<u8>, row: &[String]) -> Option<&str> {
        row.get(usize::from(col?)).and_then(|s| clean_mmcif_val(s))
    }

    fn apply_row(&self, row: &[String], meta: &mut ExtractedStructureMeta) {
        match self.kind {
            MmcifMetadataTableKind::Entity => self.apply_entity_row(row, meta),
            MmcifMetadataTableKind::EntityPoly => self.apply_entity_poly_row(row, meta),
            MmcifMetadataTableKind::EntitySrcNat | MmcifMetadataTableKind::EntitySrcGen => {
                self.apply_entity_src_row(row, meta);
            }
            MmcifMetadataTableKind::StructRef => self.apply_struct_ref_row(row, meta),
            MmcifMetadataTableKind::MaQaMetric => self.apply_ma_qa_metric_row(row, meta),
            MmcifMetadataTableKind::MaQaMetricGlobal => {
                self.apply_ma_qa_metric_global_row(row, meta);
            }
            MmcifMetadataTableKind::ChemComp => self.apply_chem_comp_row(row, meta),
            MmcifMetadataTableKind::PdbxAuditRevisionHistory => {
                if let Some(d) = Self::cell(self.col_a, row) {
                    meta.record_primary_revision_date(StructureReleaseDate::parse_iso_ymd(d));
                }
            }
            MmcifMetadataTableKind::DatabasePdbRev => {
                if let Some(d) = Self::cell(self.col_a, row) {
                    meta.record_legacy_pdb_rev_date(StructureReleaseDate::parse_iso_ymd(d));
                }
                if let Some(d) = Self::cell(self.col_b, row) {
                    meta.record_fallback_deposition_date(StructureReleaseDate::parse_iso_ymd(d));
                }
            }
            MmcifMetadataTableKind::PdbxDatabaseStatus => {
                if let Some(d) = Self::cell(self.col_a, row) {
                    meta.record_fallback_deposition_date(StructureReleaseDate::parse_iso_ymd(d));
                }
            }
            MmcifMetadataTableKind::StructRefSeq
            | MmcifMetadataTableKind::StructOperList
            | MmcifMetadataTableKind::StructAssemblyGen
            | MmcifMetadataTableKind::StructConn => {}
        }
    }

    fn apply_chem_comp_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        if let (Some(id), Some(comp_type)) =
            (Self::cell(self.col_a, row), Self::cell(self.col_b, row))
        {
            meta.record_chem_comp(id, comp_type);
        }
    }

    fn apply_ma_qa_metric_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let Some(id) = Self::cell(self.col_a, row) else {
            return;
        };
        let name = Self::cell(self.col_b, row).unwrap_or("");
        let mtype = Self::cell(self.col_c, row).unwrap_or("");
        let is_plddt = is_plddt_metric_label(name) || is_plddt_metric_label(mtype);
        if !meta.ma_qa_metrics.iter().any(|m| m.id == id) {
            meta.ma_qa_metrics.push(MaQaMetricDef {
                id: id.to_owned(),
                is_plddt,
            });
        }
    }

    fn apply_ma_qa_metric_global_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let Some(value) = Self::cell(self.col_c, row).and_then(|s| s.parse::<f32>().ok()) else {
            return;
        };
        let metric_id = Self::cell(self.col_a, row).unwrap_or("").to_owned();
        let model_id = Self::cell(self.col_b, row).unwrap_or("").to_owned();
        meta.ma_qa_global_rows.push(MaQaMetricGlobalRow {
            metric_id,
            model_id,
            value,
        });
    }

    fn apply_entity_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        if let Some(eid) = Self::cell(self.col_a, row)
            && let Some(desc) = Self::cell(self.col_b, row)
        {
            let ent = meta.upsert_entity_mut(eid);
            if ent.description.is_empty() {
                desc.clone_into(&mut ent.description);
            }
            if meta.title.is_empty() {
                desc.clone_into(&mut meta.title);
            }
        }
    }

    fn apply_entity_poly_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let Some(eid) = Self::cell(self.col_a, row) else {
            return;
        };
        meta.record_polymer_entity_id(eid);
        let strands_opt = Self::cell(self.col_b, row);
        let seq_len = Self::cell(self.col_c, row)
            .map(count_mmcif_entity_poly_residues)
            .filter(|&n| n > 0)
            .or_else(|| {
                Self::cell(self.col_d, row)
                    .map(count_mmcif_entity_poly_residues)
                    .filter(|&n| n > 0)
            })
            .unwrap_or(0);
        let ent = meta.upsert_entity_mut(eid);
        if let Some(strands_raw) = strands_opt {
            for strand in strands_raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if !ent
                    .strand_ids
                    .iter()
                    .any(|s| s.eq_ignore_ascii_case(strand))
                {
                    ent.strand_ids.push(strand.to_owned());
                }
            }
        }
        if seq_len > 0 && ent.full_chain_len == 0 {
            ent.full_chain_len = seq_len;
        }
        if seq_len > 0 && meta.full_chain_len == 0 {
            meta.full_chain_len = seq_len;
        }
    }

    fn apply_entity_src_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let Some(eid) = Self::cell(self.col_a, row) else {
            return;
        };
        let tax_opt = Self::cell(self.col_b, row)
            .and_then(|v| v.parse::<u32>().ok())
            .and_then(TaxId::new);
        let org_opt = Self::cell(self.col_c, row);
        let gene_opt = Self::cell(self.col_d, row);
        let ent = meta.upsert_entity_mut(eid);
        if ent.tax_id.is_none() {
            ent.tax_id = tax_opt;
        }
        if let Some(org) = org_opt
            && ent.organism_scientific.is_empty()
        {
            org.clone_into(&mut ent.organism_scientific);
        }
        if let Some(gene) = gene_opt
            && ent.gene_name.is_empty()
        {
            gene.clone_into(&mut ent.gene_name);
        }
        if meta.tax_id.is_none() {
            meta.tax_id = tax_opt;
        }
        if let Some(org) = org_opt
            && meta.organism_scientific.is_empty()
        {
            org.clone_into(&mut meta.organism_scientific);
        }
        if let Some(gene) = gene_opt
            && meta.gene_name.is_empty()
        {
            gene.clone_into(&mut meta.gene_name);
        }
    }

    fn apply_struct_ref_row(self, row: &[String], meta: &mut ExtractedStructureMeta) {
        let ref_id = Self::cell(self.col_a, row).unwrap_or("1");
        let eid = Self::cell(self.col_b, row).unwrap_or("");
        let db_name = Self::cell(self.col_c, row).unwrap_or("");
        let is_unp = is_uniprot_db_name(db_name);
        let db_code = Self::cell(self.col_d, row).unwrap_or("");
        let db_acc = Self::cell(self.col_e, row).unwrap_or("");
        let sr = meta.upsert_struct_ref_mut(ref_id);
        sr.is_uniprot = is_unp;
        if !eid.is_empty() && sr.entity_id.is_empty() {
            eid.clone_into(&mut sr.entity_id);
        }
        if is_unp {
            if !db_acc.is_empty() && sr.db_accession.is_empty() {
                db_acc.clone_into(&mut sr.db_accession);
            }
            if !db_code.is_empty() && sr.db_code.is_empty() {
                db_code.clone_into(&mut sr.db_code);
            }
            if !db_acc.is_empty() && meta.db_accession.is_empty() {
                db_acc.clone_into(&mut meta.db_accession);
            }
            if !db_code.is_empty() && meta.db_code.is_empty() {
                db_code.clone_into(&mut meta.db_code);
            }
        }
    }
}

/// Accumulates tokens across single-line and `;...;` multi-line text fields inside metadata loops.
#[derive(Default)]
struct MmcifMetaRowAccumulator {
    tokens: Vec<String>,
    in_semicolon: bool,
    semicolon_buf: String,
}

impl MmcifMetaRowAccumulator {
    fn clear(&mut self) {
        self.tokens.clear();
        self.in_semicolon = false;
        self.semicolon_buf.clear();
    }

    fn flush_complete_rows(
        &mut self,
        table: &MmcifMetaLoopTable,
        meta: &mut ExtractedStructureMeta,
    ) {
        let ncols = usize::from(table.num_cols());
        if ncols == 0 {
            return;
        }
        while self.tokens.len() >= ncols {
            table.apply_row(&self.tokens[..ncols], meta);
            self.tokens.drain(..ncols);
        }
    }

    fn feed_line<'a>(
        &mut self,
        raw_line: &'a [u8],
        trimmed_bytes: &'a [u8],
        table: &MmcifMetaLoopTable,
        kv_tokens: &mut Vec<&'a str>,
        meta: &mut ExtractedStructureMeta,
    ) -> anyhow::Result<()> {
        let starts_at_col0_semicolon = raw_line.first() == Some(&b';');
        if self.in_semicolon {
            if starts_at_col0_semicolon {
                self.in_semicolon = false;
                let completed = std::mem::take(&mut self.semicolon_buf);
                self.tokens.push(completed);
                let after_semi = trim_ascii_fast(&raw_line[1..]);
                if !after_semi.is_empty() {
                    let line = std::str::from_utf8(after_semi)
                        .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF loop: {e}"))?;
                    tokenize_mmcif_line(line, kv_tokens);
                    for &tok in kv_tokens.iter() {
                        self.tokens.push(tok.to_owned());
                    }
                }
                self.flush_complete_rows(table, meta);
            } else if self.semicolon_buf.len() < 131_072
                && let Ok(s) = std::str::from_utf8(trimmed_bytes)
                && !s.is_empty()
            {
                if !self.semicolon_buf.is_empty() {
                    self.semicolon_buf.push(' ');
                }
                self.semicolon_buf.push_str(s);
            }
            return Ok(());
        }

        if starts_at_col0_semicolon {
            self.in_semicolon = true;
            self.semicolon_buf.clear();
            let after_semi = trim_ascii_fast(&raw_line[1..]);
            if let Ok(s) = std::str::from_utf8(after_semi)
                && !s.is_empty()
            {
                self.semicolon_buf.push_str(s);
            }
            return Ok(());
        }

        let line = std::str::from_utf8(trimmed_bytes)
            .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF loop: {e}"))?;
        tokenize_mmcif_line(line, kv_tokens);
        for &tok in kv_tokens.iter() {
            self.tokens.push(tok.to_owned());
        }
        self.flush_complete_rows(table, meta);
        Ok(())
    }
}

#[derive(Copy, Clone, Debug)]
enum MmcifLoopState {
    Outside,
    HeaderStart,
    AtomSiteHeaders,
    MetaHeaders(MmcifMetadataTableKind),
    NonAtomHeaders,
    AtomSiteRows(MmcifAtomSiteColumns),
    MetaRows(MmcifMetaLoopTable),
    NonAtomRows,
}

impl MmcifLoopState {
    #[inline]
    fn advance_headers<'a>(
        &mut self,
        bytes: &'a [u8],
        b0: u8,
        current_loop_headers: &mut Vec<&'a str>,
        meta_accum: &mut MmcifMetaRowAccumulator,
    ) -> anyhow::Result<bool> {
        match *self {
            Self::HeaderStart => {
                if b0 == b'_' {
                    let line = std::str::from_utf8(bytes)
                        .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF header: {e}"))?;
                    let col_tag = line.split_ascii_whitespace().next().unwrap_or(line);
                    if col_tag.starts_with("_atom_site.") {
                        current_loop_headers.push(col_tag);
                        *self = Self::AtomSiteHeaders;
                    } else if let Some(kind) = MmcifMetadataTableKind::from_first_header(col_tag) {
                        current_loop_headers.push(col_tag);
                        *self = Self::MetaHeaders(kind);
                    } else {
                        *self = Self::NonAtomHeaders;
                    }
                    return Ok(true);
                }
                *self = Self::Outside;
            }
            Self::AtomSiteHeaders => {
                if b0 == b'_' {
                    let line = std::str::from_utf8(bytes)
                        .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF header: {e}"))?;
                    let col_tag = line.split_ascii_whitespace().next().unwrap_or(line);
                    current_loop_headers.push(col_tag);
                    return Ok(true);
                }
                *self = MmcifAtomSiteColumns::from_headers(current_loop_headers)
                    .map_or(Self::NonAtomRows, Self::AtomSiteRows);
            }
            Self::MetaHeaders(kind) => {
                if b0 == b'_' {
                    let line = std::str::from_utf8(bytes)
                        .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF header: {e}"))?;
                    let col_tag = line.split_ascii_whitespace().next().unwrap_or(line);
                    current_loop_headers.push(col_tag);
                    return Ok(true);
                }
                meta_accum.clear();
                *self = MmcifMetaLoopTable::from_headers(kind, current_loop_headers)
                    .map_or(Self::NonAtomRows, Self::MetaRows);
            }
            Self::NonAtomHeaders => {
                if b0 == b'_' {
                    let _ = std::str::from_utf8(bytes)
                        .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF header: {e}"))?;
                    return Ok(true);
                }
                *self = Self::NonAtomRows;
            }
            Self::Outside | Self::AtomSiteRows(_) | Self::MetaRows(_) | Self::NonAtomRows => {}
        }
        Ok(false)
    }
}

/// Scans for the next `\n` byte using 64-bit SWAR (`0x0A` broadcast + Mycroft zero-byte detection),
/// returning `(line_without_newline, remaining_bytes_after_newline)`.
#[inline]
const fn next_line_swar(bytes: &[u8]) -> (&[u8], &[u8]) {
    const NL_BROADCAST: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const LO_BYTES: u64 = 0x0101_0101_0101_0101;
    const HI_BYTES: u64 = 0x8080_8080_8080_8080;

    let len = bytes.len();
    let mut offset = 0usize;
    while offset + 8 <= len {
        let word = u64::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        let xored = word ^ NL_BROADCAST;
        let mask = xored.wrapping_sub(LO_BYTES) & !xored & HI_BYTES;
        if mask != 0 {
            let pos = offset + ((mask.trailing_zeros() >> 3) as usize);
            let (_, after) = bytes.split_at(pos + 1);
            let (line, _) = bytes.split_at(pos);
            return (line, after);
        }
        offset += 8;
    }
    while offset < len {
        if bytes[offset] == b'\n' {
            let (_, after) = bytes.split_at(offset + 1);
            let (line, _) = bytes.split_at(offset);
            return (line, after);
        }
        offset += 1;
    }
    (bytes, &[])
}

#[derive(Default)]
struct OutsideSemicolonKv {
    pending_key: String,
    in_semicolon: bool,
    buf: String,
}

impl OutsideSemicolonKv {
    fn clear(&mut self) {
        self.pending_key.clear();
        self.in_semicolon = false;
        self.buf.clear();
    }

    fn try_consume_line<'a>(
        &mut self,
        raw_line: &'a [u8],
        trimmed_bytes: &'a [u8],
        kv_tokens: &mut Vec<&'a str>,
        meta: &mut ExtractedStructureMeta,
    ) -> bool {
        let starts_at_col0_semicolon = raw_line.first() == Some(&b';');
        if self.in_semicolon {
            if starts_at_col0_semicolon {
                self.in_semicolon = false;
                if let Some(val) = clean_mmcif_val(&self.buf) {
                    apply_mmcif_metadata_kv(&self.pending_key, val, meta);
                }
                self.clear();
            } else if self.buf.len() < 131_072
                && let Ok(s) = std::str::from_utf8(trimmed_bytes)
                && !s.is_empty()
            {
                if !self.buf.is_empty() {
                    self.buf.push(' ');
                }
                self.buf.push_str(s);
            }
            return true;
        }
        if !self.pending_key.is_empty() {
            if starts_at_col0_semicolon {
                self.in_semicolon = true;
                self.buf.clear();
                let after_semi = trim_ascii_fast(&raw_line[1..]);
                if let Ok(s) = std::str::from_utf8(after_semi)
                    && !s.is_empty()
                {
                    self.buf.push_str(s);
                }
                return true;
            }
            let b0 = trimmed_bytes.first().copied().unwrap_or(0);
            let is_star_value_line = b0 != b'_'
                && b0 != b'#'
                && trimmed_bytes != b"loop_"
                && !trimmed_bytes.starts_with(b"data_");
            if is_star_value_line {
                if let Ok(line) = std::str::from_utf8(trimmed_bytes) {
                    tokenize_mmcif_line(line, kv_tokens);
                    if let Some(&val) = kv_tokens.first() {
                        apply_mmcif_metadata_kv(&self.pending_key, val, meta);
                    }
                }
                self.clear();
                return true;
            }
            self.clear();
        }
        false
    }
}

#[inline]
fn apply_outside_loop_line<'a>(
    bytes: &'a [u8],
    b0: u8,
    kv_tokens: &mut Vec<&'a str>,
    outside_semi: &mut OutsideSemicolonKv,
    meta: &mut ExtractedStructureMeta,
) -> anyhow::Result<()> {
    outside_semi.clear();
    if b0 == b'_' {
        let line = std::str::from_utf8(bytes)
            .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF stream: {e}"))?;
        tokenize_mmcif_line(line, kv_tokens);
        if kv_tokens.len() >= 2 {
            apply_mmcif_metadata_kv(kv_tokens[0], kv_tokens[1], meta);
        } else if kv_tokens.len() == 1 {
            kv_tokens[0].clone_into(&mut outside_semi.pending_key);
        }
    } else if bytes.starts_with(b"data_") && meta.entry_id.is_empty() {
        let line = std::str::from_utf8(bytes)
            .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF stream: {e}"))?;
        if let Some(data_id) = line.strip_prefix("data_") {
            data_id.trim_ascii().clone_into(&mut meta.entry_id);
        }
    }
    Ok(())
}

/// Parses an `mmCIF` / `AlphaFold` `ModelCIF` (`.cif`) byte slice in a single streaming pass.
pub fn parse_mmcif_bytes(
    raw_bytes: &[u8],
    file_name_hint: Option<&str>,
) -> anyhow::Result<Vec<ParsedStructureChain>> {
    let mut sink = MmcifAtomRowSink::default();
    let mut kv_tokens: Vec<&str> = Vec::with_capacity(8);
    let mut current_loop_headers: Vec<&str> = Vec::with_capacity(32);
    let mut meta_accum = MmcifMetaRowAccumulator::default();
    let mut outside_semi = OutsideSemicolonKv::default();
    let mut loop_state = MmcifLoopState::Outside;

    let mut rem = raw_bytes;
    while !rem.is_empty() {
        let (raw_line, rest) = next_line_swar(rem);
        rem = rest;
        let bytes = trim_ascii_fast(raw_line);
        let Some(&b0) = bytes.first() else {
            continue;
        };

        if let MmcifLoopState::MetaRows(ref table) = loop_state
            && (meta_accum.in_semicolon || b0 == b';')
        {
            meta_accum.feed_line(raw_line, bytes, table, &mut kv_tokens, &mut sink.meta)?;
            continue;
        }

        if matches!(loop_state, MmcifLoopState::Outside)
            && outside_semi.try_consume_line(raw_line, bytes, &mut kv_tokens, &mut sink.meta)
        {
            continue;
        }

        if b0 == b'#' || b0 == b';' {
            if b0 == b'#' {
                loop_state = MmcifLoopState::Outside;
                current_loop_headers.clear();
                meta_accum.clear();
                outside_semi.clear();
                sink.cursor.valid = false;
            }
            continue;
        }

        if bytes == b"loop_" {
            loop_state = MmcifLoopState::HeaderStart;
            current_loop_headers.clear();
            meta_accum.clear();
            outside_semi.clear();
            sink.cursor.valid = false;
            continue;
        }

        if loop_state.advance_headers(bytes, b0, &mut current_loop_headers, &mut meta_accum)? {
            continue;
        }

        match loop_state {
            MmcifLoopState::AtomSiteRows(ref cols) => {
                if b0 != b'_' && !bytes.starts_with(b"data_") {
                    push_mmcif_atom_row(cols, bytes, &mut sink);
                    continue;
                }
                loop_state = MmcifLoopState::Outside;
                sink.cursor.valid = false;
            }
            MmcifLoopState::MetaRows(ref table) => {
                if b0 != b'_' && !bytes.starts_with(b"data_") {
                    meta_accum.feed_line(raw_line, bytes, table, &mut kv_tokens, &mut sink.meta)?;
                    continue;
                }
                meta_accum.clear();
                loop_state = MmcifLoopState::Outside;
            }
            MmcifLoopState::NonAtomRows => {
                if b0 != b'_' && !bytes.starts_with(b"data_") {
                    continue;
                }
                loop_state = MmcifLoopState::Outside;
            }
            MmcifLoopState::Outside
            | MmcifLoopState::HeaderStart
            | MmcifLoopState::AtomSiteHeaders
            | MmcifLoopState::MetaHeaders(_)
            | MmcifLoopState::NonAtomHeaders => {}
        }

        apply_outside_loop_line(bytes, b0, &mut kv_tokens, &mut outside_semi, &mut sink.meta)?;
    }

    if sink.builders.is_empty() {
        let _ = std::str::from_utf8(raw_bytes)
            .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in mmCIF stream: {e}"))?;
    }

    sink.meta.finalize_extracted_metadata();
    compact_excluded_polymer_ptm_hetatms(
        &sink.meta,
        &mut sink.hetatm_atoms,
        &sink.hetatm_provenance,
    );

    Ok(group_builders_into_chains(
        sink.builders,
        &sink.meta,
        file_name_hint,
        &sink.hetatm_atoms,
    ))
}
