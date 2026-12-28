//! Single-Pass Legacy 80-Column `PDB` (`.pdb` / `.ent`) Coordinate Parser
//! (`pvault_3d::pdb_ingest::pdb`).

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
    ChainRefAlignment, ExtractedStructureMeta, RawDisulfideBondRecord, RawDisulfidePartnerRef,
    RawStructRefSeqSegment,
};
use crate::pdb_residues::{parse_three_letter_residue_bytes, trim_ascii_fast};
use pvault_core::types::{
    CofactorCode, ExperimentalResolution, MAX_HETATM_ATOMS_PER_ENTRY, StructureReleaseDate, TaxId,
};

/// Stack-allocated per-chain `TER` terminator tracker within the active `MODEL` (`INV-S1B-7`).
#[derive(Default)]
struct PdbChainTerminationSet {
    terminated_mask: u128,
    last_polymer_chain: Option<u8>,
}

impl PdbChainTerminationSet {
    #[inline]
    fn reset(&mut self) {
        self.terminated_mask = 0;
        self.last_polymer_chain = None;
    }

    #[inline]
    fn record_polymer_chain(&mut self, chain_byte: u8) {
        self.last_polymer_chain = Some(chain_byte);
    }

    #[inline]
    fn mark_ter_line(&mut self, line: &str) {
        let bytes = line.as_bytes();
        let chain_opt = if bytes.len() > 21 && !bytes[21].is_ascii_whitespace() {
            Some(bytes[21])
        } else {
            self.last_polymer_chain
        };
        if let Some(ch) = chain_opt
            && ch < 128
        {
            self.terminated_mask |= 1u128 << ch;
        }
    }

    #[inline]
    fn is_terminated(&self, chain_byte: u8) -> bool {
        chain_byte < 128 && (self.terminated_mask & (1u128 << chain_byte)) != 0
    }
}

/// Pending `DBREF1` record awaiting its immediately paired `DBREF2` continuation line.
#[derive(Clone, Debug)]
struct PendingPdbDbref1 {
    chain_id: String,
    is_uniprot: bool,
    auth_seq_beg: Option<i32>,
    auth_seq_end: Option<i32>,
    db_code: String,
}

#[derive(Default)]
struct PendingBiomtMatrix {
    op_num: u32,
    rows: [Option<[f64; 4]>; 3],
}

/// Streaming parser for legacy `.pdb` `REMARK 350` Biological Assembly 1 (`BIOMOLECULE: 1`,
/// `APPLY THE FOLLOWING TO CHAINS`, `AND CHAINS`, `BIOMT1`/`BIOMT2`/`BIOMT3`) (`INV-S1B-7`).
#[derive(Default)]
struct PdbRemark350State {
    in_biomolecule_1: bool,
    active_chains: Vec<String>,
    group_oper_ids: Vec<String>,
    pending_biomt: Option<PendingBiomtMatrix>,
    next_oper_seq: u32,
}

impl PdbRemark350State {
    fn commit_pending_biomt(&mut self, meta: &mut ExtractedStructureMeta) {
        let Some(biomt) = self.pending_biomt.take() else {
            return;
        };
        let (Some(r0), Some(r1), Some(r2)) = (biomt.rows[0], biomt.rows[1], biomt.rows[2]) else {
            return;
        };
        let rot = [
            r0[0], r0[1], r0[2], r1[0], r1[1], r1[2], r2[0], r2[1], r2[2],
        ];
        let trans = [r0[3], r1[3], r2[3]];
        if let Some(transform) = Se3Transform::from_row_major_f64(rot, trans) {
            self.next_oper_seq = self.next_oper_seq.saturating_add(1);
            let op_id = self.next_oper_seq.to_string();
            meta.assembly_opers.push(ParsedAssemblyOper {
                id: op_id.clone(),
                transform,
            });
            self.group_oper_ids.push(op_id);
        }
    }

    fn flush_active_group(&mut self, meta: &mut ExtractedStructureMeta) {
        self.commit_pending_biomt(meta);
        if !self.active_chains.is_empty() && !self.group_oper_ids.is_empty() {
            meta.assembly1_gen_rules.push(ParsedAssemblyGenRule {
                oper_expression: self.group_oper_ids.join(","),
                asym_ids: core::mem::take(&mut self.active_chains),
            });
        } else {
            self.active_chains.clear();
        }
        self.group_oper_ids.clear();
    }

    fn flush(&mut self, meta: &mut ExtractedStructureMeta) {
        self.flush_active_group(meta);
        self.in_biomolecule_1 = false;
    }

    fn feed_line(&mut self, line: &str, meta: &mut ExtractedStructureMeta) {
        let rest = line.strip_prefix("REMARK 350").unwrap_or("").trim();
        if let Some(bio_rest) = rest.strip_prefix("BIOMOLECULE:") {
            self.flush_active_group(meta);
            let bio_id = bio_rest
                .trim()
                .split_ascii_whitespace()
                .next()
                .unwrap_or("");
            self.in_biomolecule_1 = bio_id == "1";
            return;
        }
        if !self.in_biomolecule_1 {
            return;
        }
        if let Some(chain_list) = rest.strip_prefix("APPLY THE FOLLOWING TO CHAINS:") {
            self.flush_active_group(meta);
            append_remark350_chains(chain_list, &mut self.active_chains);
            return;
        }
        if let Some(chain_list) = rest.strip_prefix("AND CHAINS:") {
            append_remark350_chains(chain_list, &mut self.active_chains);
            return;
        }
        let row_idx = if rest.starts_with("BIOMT1") {
            0usize
        } else if rest.starts_with("BIOMT2") {
            1usize
        } else if rest.starts_with("BIOMT3") {
            2usize
        } else {
            return;
        };
        let Some((op_num, vals)) = parse_biomt_row(line, &rest[6..]) else {
            return;
        };
        let same_op = self
            .pending_biomt
            .as_ref()
            .is_some_and(|p| p.op_num == op_num);
        if !same_op {
            self.commit_pending_biomt(meta);
            self.pending_biomt = Some(PendingBiomtMatrix {
                op_num,
                rows: [None; 3],
            });
        }
        if let Some(pending) = self.pending_biomt.as_mut() {
            pending.rows[row_idx] = Some(vals);
            if pending.rows.iter().all(Option::is_some) {
                self.commit_pending_biomt(meta);
            }
        }
    }
}

fn append_remark350_chains(chain_list: &str, dst: &mut Vec<String>) {
    for raw in chain_list.split(',') {
        let ch = raw.trim();
        if !ch.is_empty() && !dst.iter().any(|existing| existing == ch) {
            dst.push(ch.to_owned());
        }
    }
}

fn parse_biomt_row(full_line: &str, after_tag: &str) -> Option<(u32, [f64; 4])> {
    let mut toks = after_tag.split_ascii_whitespace();
    let op_num = toks.next()?.parse::<u32>().ok()?;
    let rem: Vec<&str> = toks.collect();
    if rem.len() >= 4
        && let (Ok(r0), Ok(r1), Ok(r2), Ok(t)) = (
            rem[0].parse::<f64>(),
            rem[1].parse::<f64>(),
            rem[2].parse::<f64>(),
            rem[3].parse::<f64>(),
        )
    {
        return Some((op_num, [r0, r1, r2, t]));
    }
    // Fixed-width PDB fallback when negative values touch adjacent columns without whitespace.
    if full_line.is_ascii() && full_line.len() >= 68 {
        let r0 = full_line[23..33].trim().parse::<f64>().ok()?;
        let r1 = full_line[33..43].trim().parse::<f64>().ok()?;
        let r2 = full_line[43..53].trim().parse::<f64>().ok()?;
        let t = full_line[53..68].trim().parse::<f64>().ok()?;
        return Some((op_num, [r0, r1, r2, t]));
    }
    None
}

struct ParsedPdbDbref<'a> {
    chain_id: &'a str,
    db_acc: &'a str,
    db_code: &'a str,
    seg: RawStructRefSeqSegment,
}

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

fn parse_pdb_dbref_line(line: &str) -> Option<ParsedPdbDbref<'_>> {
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
            let auth_seq_end = parse_i32_fast_bytes(&bytes[20..24]);
            let db_acc = line[33..41].trim();
            let db_code = line[42..54].trim();
            let db_beg = parse_u16_fast_bytes(&bytes[55..60]).filter(|&v| v > 0);
            let db_end = bytes
                .get(62..67)
                .and_then(parse_u16_fast_bytes)
                .filter(|&v| v > 0);
            if !db_acc.is_empty() {
                return Some(ParsedPdbDbref {
                    chain_id,
                    db_acc,
                    db_code,
                    seg: RawStructRefSeqSegment {
                        ref_id: String::new(),
                        db_accession: db_acc.to_owned(),
                        seq_align_beg: None,
                        seq_align_end: None,
                        auth_seq_align_beg: auth_seq_beg,
                        auth_seq_align_end: auth_seq_end,
                        db_align_beg: db_beg,
                        db_align_end: db_end,
                    },
                });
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
    let auth_seq_end = tokens.get(4).and_then(|t| parse_dbref_seq_token(t));
    let db_acc = tokens.get(db_idx + 1).copied()?;
    let db_code = tokens.get(db_idx + 2).copied().unwrap_or("");
    let db_beg = tokens
        .get(db_idx + 3)
        .and_then(|t| parse_dbref_seq_token(t))
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0);
    let db_end = tokens
        .get(db_idx + 4)
        .and_then(|t| parse_dbref_seq_token(t))
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0);
    Some(ParsedPdbDbref {
        chain_id,
        db_acc,
        db_code,
        seg: RawStructRefSeqSegment {
            ref_id: String::new(),
            db_accession: db_acc.to_owned(),
            seq_align_beg: None,
            seq_align_end: None,
            auth_seq_align_beg: auth_seq_beg,
            auth_seq_align_end: auth_seq_end,
            db_align_beg: db_beg,
            db_align_end: db_end,
        },
    })
}

fn parse_pdb_dbref1_line(line: &str) -> Option<PendingPdbDbref1> {
    let bytes = line.as_bytes();
    if bytes.len() >= 32
        && bytes[11] == b' '
        && bytes[13] == b' '
        && bytes[25] == b' '
        && (bytes.len() == 32 || bytes[32] == b' ')
        && line.is_ascii()
    {
        let db_name = trim_ascii_fast(&bytes[26..32]);
        if !db_name.is_empty() {
            let chain_raw = line[12..13].trim();
            let chain_id = if chain_raw.is_empty() { "A" } else { chain_raw };
            let auth_seq_beg = parse_i32_fast_bytes(&bytes[14..18]);
            let auth_seq_end = parse_i32_fast_bytes(&bytes[20..24]);
            let is_uniprot =
                db_name.eq_ignore_ascii_case(b"UNP") || db_name.eq_ignore_ascii_case(b"SWS");
            let db_code = line
                .get(47..line.len().min(67))
                .map_or("", str::trim)
                .to_owned();
            return Some(PendingPdbDbref1 {
                chain_id: chain_id.to_owned(),
                is_uniprot,
                auth_seq_beg,
                auth_seq_end,
                db_code,
            });
        }
    }
    let tokens: Vec<&str> = line.split_ascii_whitespace().collect();
    if tokens.len() < 6 {
        return None;
    }
    let chain_id = tokens[2].to_owned();
    let auth_seq_beg = parse_dbref_seq_token(tokens[3]);
    let auth_seq_end = parse_dbref_seq_token(tokens[4]);
    let is_uniprot = tokens[5].eq_ignore_ascii_case("UNP") || tokens[5].eq_ignore_ascii_case("SWS");
    let db_code = tokens.get(6).copied().unwrap_or("").to_owned();
    Some(PendingPdbDbref1 {
        chain_id,
        is_uniprot,
        auth_seq_beg,
        auth_seq_end,
        db_code,
    })
}

fn parse_pdb_dbref2_line(line: &str) -> Option<(&str, &str, Option<u16>, Option<u16>)> {
    let bytes = line.as_bytes();
    if bytes.len() >= 55
        && bytes[11] == b' '
        && bytes[13] == b' '
        && bytes[17] == b' '
        && bytes[40] == b' '
        && line.is_ascii()
    {
        let chain_raw = line[12..13].trim();
        let chain_id = if chain_raw.is_empty() { "A" } else { chain_raw };
        let db_acc = line[18..40].trim();
        let db_beg = parse_u16_fast_bytes(&bytes[45..55]).filter(|&v| v > 0);
        let db_end = bytes
            .get(57..bytes.len().min(67))
            .and_then(parse_u16_fast_bytes)
            .filter(|&v| v > 0);
        if !db_acc.is_empty() {
            return Some((chain_id, db_acc, db_beg, db_end));
        }
    }
    let tokens: Vec<&str> = line.split_ascii_whitespace().collect();
    if tokens.len() < 5 {
        return None;
    }
    let chain_id = tokens[2];
    let db_acc = tokens[3];
    let db_beg = parse_dbref_seq_token(tokens[4])
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0);
    let db_end = tokens
        .get(5)
        .and_then(|t| parse_dbref_seq_token(t))
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0);
    Some((chain_id, db_acc, db_beg, db_end))
}

fn record_pdb_uniprot_dbref(
    meta: &mut ExtractedStructureMeta,
    chain_id: &str,
    db_acc: &str,
    db_code: &str,
    seg: RawStructRefSeqSegment,
) {
    if meta.db_accession.is_empty() && !db_acc.is_empty() {
        db_acc.clone_into(&mut meta.db_accession);
    }
    if meta.db_code.is_empty() && !db_code.is_empty() {
        db_code.clone_into(&mut meta.db_code);
    }
    meta.ref_align.merge_earliest(ChainRefAlignment {
        label_poly_pos: None,
        auth_res_seq: seg.auth_seq_align_beg,
        uniprot_db_start: seg.db_align_beg,
    });
    let chain_entry = meta.upsert_chain_mut(chain_id);
    if chain_entry.db_accession.is_empty() && !db_acc.is_empty() {
        db_acc.clone_into(&mut chain_entry.db_accession);
    }
    if chain_entry.db_code.is_empty() && !db_code.is_empty() {
        db_code.clone_into(&mut chain_entry.db_code);
    }
    chain_entry.raw_ref_segments.push(seg);
}

struct PdbStreamState {
    current_model_num: u16,
    ter_set: PdbChainTerminationSet,
    pending_dbref1: Option<PendingPdbDbref1>,
    remark350: PdbRemark350State,
}

impl Default for PdbStreamState {
    fn default() -> Self {
        Self {
            current_model_num: 1,
            ter_set: PdbChainTerminationSet::default(),
            pending_dbref1: None,
            remark350: PdbRemark350State::default(),
        }
    }
}

fn apply_pdb_dbref_record(
    line: &str,
    meta: &mut ExtractedStructureMeta,
    state: &mut PdbStreamState,
) -> bool {
    if line.starts_with("DBREF ") {
        if let Some(parsed) = parse_pdb_dbref_line(line) {
            record_pdb_uniprot_dbref(
                meta,
                parsed.chain_id,
                parsed.db_acc,
                parsed.db_code,
                parsed.seg,
            );
        }
        return true;
    }
    if line.starts_with("DBREF1") {
        state.pending_dbref1 = parse_pdb_dbref1_line(line);
        return true;
    }
    if line.starts_with("DBREF2") {
        if let Some(p1) = state.pending_dbref1.take()
            && p1.is_uniprot
            && let Some((chain_id, db_acc, db_beg, db_end)) = parse_pdb_dbref2_line(line)
            && p1.chain_id.eq_ignore_ascii_case(chain_id)
        {
            record_pdb_uniprot_dbref(
                meta,
                chain_id,
                db_acc,
                &p1.db_code,
                RawStructRefSeqSegment {
                    ref_id: String::new(),
                    db_accession: db_acc.to_owned(),
                    seq_align_beg: None,
                    seq_align_end: None,
                    auth_seq_align_beg: p1.auth_seq_beg,
                    auth_seq_align_end: p1.auth_seq_end,
                    db_align_beg: db_beg,
                    db_align_end: db_end,
                },
            );
        }
        return true;
    }
    false
}

fn parse_pdb_revdat1_date(line: &str) -> Option<StructureReleaseDate> {
    let bytes = line.as_bytes();
    if line.is_ascii()
        && bytes.len() >= 22
        && let Some(mod_num) = parse_u16_fast_bytes(&bytes[7..10])
    {
        if mod_num != 1 {
            return None;
        }
        let end = bytes.len().min(23);
        if let Some(d) = StructureReleaseDate::parse_pdb_dd_mmm_yy(&line[13..end]) {
            return Some(d);
        }
    }
    let mut toks = line.split_ascii_whitespace();
    if toks.next() != Some("REVDAT") || toks.next() != Some("1") {
        return None;
    }
    let third = toks.next()?;
    if let Some(d) = StructureReleaseDate::parse_pdb_dd_mmm_yy(third) {
        return Some(d);
    }
    if third.bytes().all(|b| b.is_ascii_digit()) {
        return toks
            .next()
            .and_then(StructureReleaseDate::parse_pdb_dd_mmm_yy);
    }
    None
}

fn parse_pdb_header_date(line: &str) -> Option<StructureReleaseDate> {
    if !line.is_ascii() || line.len() < 59 {
        return None;
    }
    let end = line.len().min(60);
    StructureReleaseDate::parse_pdb_dd_mmm_yy(&line[50..end])
}

fn parse_pdb_ssbond_line(line: &str) -> Option<RawDisulfideBondRecord> {
    let bytes = line.as_bytes();
    if bytes.len() < 35 {
        return None;
    }
    let ch1 = bytes.get(15).copied().unwrap_or(b' ');
    let chain1 = if ch1.is_ascii_whitespace() {
        "A".to_owned()
    } else {
        (ch1 as char).to_string()
    };
    let seq1 = parse_i32_fast_bytes(&bytes[17..21])
        .or_else(|| crate::pdb_residues::decode_hybrid36_i32(&bytes[17..21]))?;
    let ins1 = bytes.get(21).copied().unwrap_or(b' ');

    let ch2 = bytes.get(29).copied().unwrap_or(b' ');
    let chain2 = if ch2.is_ascii_whitespace() {
        "A".to_owned()
    } else {
        (ch2 as char).to_string()
    };
    let seq2 = parse_i32_fast_bytes(&bytes[31..35])
        .or_else(|| crate::pdb_residues::decode_hybrid36_i32(&bytes[31..35]))?;
    let ins2 = bytes.get(35).copied().unwrap_or(b' ');

    let sym1 = bytes
        .get(59..bytes.len().min(65))
        .and_then(|sl| std::str::from_utf8(sl).ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("1555")
        .to_owned();
    let sym2 = bytes
        .get(66..bytes.len().min(72))
        .and_then(|sl| std::str::from_utf8(sl).ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("1555")
        .to_owned();

    Some(RawDisulfideBondRecord {
        ptnr1: RawDisulfidePartnerRef {
            label_asym_id: String::new(),
            auth_asym_id: chain1,
            label_seq_id: None,
            auth_seq_id: Some(seq1),
            ins_code: ins1,
            symmetry: sym1,
        },
        ptnr2: RawDisulfidePartnerRef {
            label_asym_id: String::new(),
            auth_asym_id: chain2,
            label_seq_id: None,
            auth_seq_id: Some(seq2),
            ins_code: ins2,
            symmetry: sym2,
        },
    })
}

#[cold]
fn apply_pdb_metadata_line(
    line: &str,
    meta: &mut ExtractedStructureMeta,
    state: &mut PdbStreamState,
) {
    if !line.starts_with("DBREF2") {
        state.pending_dbref1 = None;
    }
    if apply_pdb_dbref_record(line, meta, state) {
        return;
    }
    if line.starts_with("SSBOND") {
        if let Some(bond) = parse_pdb_ssbond_line(line) {
            meta.raw_disulfides.push(bond);
        }
        return;
    }
    if line.starts_with("TER") {
        state.ter_set.mark_ter_line(line);
    } else if line.starts_with("ENDMDL") {
        state.ter_set.reset();
    } else if line.starts_with("REMARK 350") {
        state.remark350.feed_line(line, meta);
    } else if line.starts_with("REVDAT") {
        meta.record_primary_revision_date(parse_pdb_revdat1_date(line));
    } else if line.starts_with("HEADER") {
        if line.is_ascii() && line.len() >= 66 {
            let id_code = line[62..66].trim();
            if !id_code.is_empty() && id_code != "0000" && meta.entry_id.is_empty() {
                id_code.clone_into(&mut meta.entry_id);
            }
        }
        meta.record_fallback_deposition_date(parse_pdb_header_date(line));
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
    } else if line.starts_with("SEQRES") {
        apply_pdb_seqres_line(line, meta);
    } else if let Some(rest) = line.strip_prefix("MODEL ")
        && let Some(tok) = rest.split_ascii_whitespace().next()
        && let Ok(m) = tok.parse::<u16>()
    {
        state.current_model_num = m.max(1);
        state.ter_set.reset();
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
fn classify_pdb_polymer_sidechain_donor(
    is_hetatm: bool,
    atom_name_bytes: &[u8],
    line_bytes: &[u8],
) -> (bool, SidechainDonorFlags) {
    if is_hetatm {
        let elem_bytes = line_bytes.get(76..78).unwrap_or(&[]);
        let mod_kind = classify_modified_hetatm_sidechain_donor(atom_name_bytes, elem_bytes);
        (
            mod_kind != ModifiedSidechainDonorKind::None,
            SidechainDonorFlags::from_modified_kind(mod_kind),
        )
    } else if is_coordinating_sidechain_atom_bytes(atom_name_bytes) {
        let flags = if is_sulfur_sidechain_atom_bytes(atom_name_bytes) {
            SidechainDonorFlags::SULFUR
        } else {
            SidechainDonorFlags::NONE
        };
        (true, flags)
    } else {
        (false, SidechainDonorFlags::NONE)
    }
}

#[inline]
fn push_pdb_atom_line(
    line: &str,
    state: &mut PdbStreamState,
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

    let chain_ch = bytes.get(21).copied().unwrap_or(b'A');
    let chain_norm = if chain_ch.is_ascii_whitespace() {
        b'A'
    } else {
        chain_ch
    };
    let chain_buf = [chain_norm];

    // Free amino acid HETATM ligands appearing after a chain's TER record must never append to
    // the polymer chain; route directly to non-polymer HETATM extraction (`INV-S1B-7`).
    if is_hetatm && state.ter_set.is_terminated(chain_norm) {
        try_push_pdb_non_polymer_hetatm(bytes, alt_loc, state.current_model_num, hetatm_atoms);
        return;
    }

    let Some(residue) = parse_three_letter_residue_bytes(comp_bytes) else {
        if is_hetatm {
            try_push_pdb_non_polymer_hetatm(bytes, alt_loc, state.current_model_num, hetatm_atoms);
        }
        return;
    };
    if !is_hetatm {
        state.ter_set.record_polymer_chain(chain_norm);
    }

    let slot_opt = BackboneAtomSlot::from_atom_name_bytes(atom_name_bytes);
    let chi_slot_opt = if slot_opt.is_none() {
        ChiAtomSlot::from_atom_name_bytes(atom_name_bytes)
    } else {
        None
    };
    let (is_coord_sc, donor_flags) = if slot_opt.is_none() && state.current_model_num == 1 {
        classify_pdb_polymer_sidechain_donor(is_hetatm, atom_name_bytes, bytes)
    } else {
        (false, SidechainDonorFlags::NONE)
    };
    if slot_opt.is_none() && chi_slot_opt.is_none() && !is_coord_sc {
        return;
    }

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

    let occ_q = if alt_loc == b' ' {
        0
    } else {
        bytes
            .get(54..60)
            .and_then(parse_f32_fast_bytes)
            .map_or(0, quantize_occupancy_bps)
    };
    let hdr = ResidueAtomHeader {
        key: ResidueAccumulatorKey {
            seq_origin: SeqIdOrigin::AuthorResSeq,
            res_seq,
            ins_code,
        },
        auth_res_seq: Some(res_seq),
        auth_ins_code: ins_code,
        alt_loc,
        occ_q,
        residue,
    };
    let b_idx = resolve_or_create_builder_idx(builders, &chain_buf, state.current_model_num);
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
            builder.push_sidechain_atom_with_flags(hdr, [x, y, z], donor_flags);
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
    let mut state = PdbStreamState::default();

    for line in text.lines() {
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            if state.pending_dbref1.is_some() {
                state.pending_dbref1 = None;
            }
            push_pdb_atom_line(line, &mut state, &mut builders, &mut hetatm_atoms);
        } else {
            apply_pdb_metadata_line(line, &mut meta, &mut state);
        }
    }

    state.remark350.flush(&mut meta);
    meta.finalize_extracted_metadata();

    Ok(group_builders_into_chains(
        builders,
        &meta,
        file_name_hint,
        &hetatm_atoms,
    ))
}
