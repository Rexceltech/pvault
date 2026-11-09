//! Binary `PageSlot` Encoding/Decoding & Description Template Expansion (`pvault_storage::metadata::page_slot_codec`).

use crate::metadata::page_builder::{
    PreDecomposedDescMeta, PreDecomposedRepId, PreDecomposedTaxSpan,
};
use pvault_core::types::TaxId;
use std::collections::HashMap;

/// Sentinel byte replacing `"<Organism> TaxID=<id>"` after `"Tax="` when `<Organism>` matches
/// the canonical organism name registered for `<id>` in `tax_organism_names`.
pub const TAX_ORGANISM_SENTINEL_BYTE: u8 = 0x01;
pub const TAX_ORGANISM_SENTINEL_STR: &str = "\x01";

/// Sentinel byte replacing `<rep>` after `"RepID="` when `<rep>` equals `accession`.
pub const REP_ID_EXACT_SENTINEL_BYTE: u8 = 0x02;
pub const REP_ID_EXACT_SENTINEL_STR: &str = "\x02";

/// Sentinel byte replacing `<rep>` after `"RepID="` when `<rep>` equals `accession` stripped of its
/// `"UniRef100_"` / `"UniRef90_"` / `"UniRef50_"` prefix.
pub const REP_ID_STRIPPED_SENTINEL_BYTE: u8 = 0x03;
pub const REP_ID_STRIPPED_SENTINEL_STR: &str = "\x03";

/// Sentinel byte replacing `" n=1 Tax=<Organism> TaxID=<id>"` when `<Organism>` matches
/// the canonical organism name registered for `<id>` in `tax_organism_names`.
pub const TAX_N1_ORGANISM_SENTINEL_BYTE: u8 = 0x04;
pub const TAX_N1_ORGANISM_SENTINEL_STR: &str = "\x04";

/// Encodes a single sequence slot into `buf` as prose-only (`INV-P2-PROSE-DESC`):
/// `0x00` for an empty description, `1..=254` for a short description of length `1..=254`,
/// or `0xFF + u16_le` for a description of length `>= 255`.
/// Zero accession bytes are written to `HeaderPages` (`desc.pdesc`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "norm_desc.len() < 255 is checked by the preceding branch"
)]
pub(super) fn encode_page_slot_parts(norm_desc: &[u8], buf: &mut Vec<u8>) {
    if norm_desc.is_empty() {
        buf.push(0);
    } else if norm_desc.len() >= 255 {
        buf.push(0xFF);
        let dlen_u16 = u16::try_from(norm_desc.len()).unwrap_or(u16::MAX);
        buf.extend_from_slice(&dlen_u16.to_le_bytes());
        buf.extend_from_slice(&norm_desc[..usize::from(dlen_u16)]);
    } else {
        buf.push(norm_desc.len() as u8);
        buf.extend_from_slice(norm_desc);
    }
}

/// Decodes prose-only slots `0..=target_slot` from a decompressed binary page buffer and invokes
/// `f("", raw_description)` on `target_slot` (`INV-P2-PROSE-DESC`).
pub fn decode_page_slot_with<'a, R, FSp, F>(
    page_bytes: &'a [u8],
    target_slot: usize,
    sp_lookup: FSp,
    f: F,
) -> anyhow::Result<R>
where
    FSp: Fn(usize) -> Option<&'a str>,
    F: FnOnce(&str, &str) -> R,
{
    let mut cursor = (0u16, 0u32);
    decode_page_slot_from_cursor_with(page_bytes, target_slot, &mut cursor, sp_lookup, f)
}

/// Decodes prose-only slots up to `target_slot` from a decompressed binary page buffer, resuming
/// in $O(1)$ from `cursor = (next_slot, next_byte_offset)` when `target_slot >= next_slot`
/// (`INV-P3D-SEQUENTIAL-PACK-IO`).
pub fn decode_page_slot_from_cursor_with<'a, R, FSp, F>(
    page_bytes: &'a [u8],
    target_slot: usize,
    cursor: &mut (u16, u32),
    _sp_lookup: FSp,
    f: F,
) -> anyhow::Result<R>
where
    FSp: Fn(usize) -> Option<&'a str>,
    F: FnOnce(&str, &str) -> R,
{
    let (start_slot, mut cur) =
        if usize::from(cursor.0) <= target_slot && (cursor.1 as usize) <= page_bytes.len() {
            (usize::from(cursor.0), cursor.1 as usize)
        } else {
            (0usize, 0usize)
        };
    for slot in start_slot..=target_slot {
        let Some(&tag) = page_bytes.get(cur) else {
            anyhow::bail!("Truncated prose header page at slot {slot}");
        };
        cur += 1;
        let desc_len = if tag == 0 {
            0usize
        } else if tag == 0xFF {
            let lb = page_bytes
                .get(cur..cur + 2)
                .ok_or_else(|| anyhow::anyhow!("Truncated long_desc length at slot {slot}"))?;
            cur += 2;
            u16::from_le_bytes([lb[0], lb[1]]) as usize
        } else {
            tag as usize
        };
        let end = cur
            .checked_add(desc_len)
            .ok_or_else(|| anyhow::anyhow!("Prose description overflow at slot {slot}"))?;
        let desc_slice = page_bytes
            .get(cur..end)
            .ok_or_else(|| anyhow::anyhow!("Truncated prose description at slot {slot}"))?;
        cur = end;
        if slot == target_slot {
            *cursor = (
                u16::try_from(target_slot.saturating_add(1)).unwrap_or(u16::MAX),
                u32::try_from(cur).unwrap_or(u32::MAX),
            );
            let raw_desc_str = simdutf8::basic::from_utf8(desc_slice)?;
            return Ok(f("", raw_desc_str));
        }
    }
    anyhow::bail!("Target slot {target_slot} not reached in prose header page")
}

#[inline]
fn strip_uniref_prefix(acc: &str) -> Option<&str> {
    acc.strip_prefix("UniRef100_")
        .or_else(|| acc.strip_prefix("UniRef90_"))
        .or_else(|| acc.strip_prefix("UniRef50_"))
}

#[inline]
fn find_eq_tag_in_bytes(bytes: &[u8], start: usize, tag_before_eq: &[u8]) -> Option<usize> {
    let tag_len = tag_before_eq.len();
    let mut eq_idx = start + tag_len;
    while eq_idx < bytes.len() {
        let rel = memchr::memchr(b'=', &bytes[eq_idx..])?;
        let pos_eq = eq_idx + rel;
        if &bytes[pos_eq - tag_len..pos_eq] == tag_before_eq {
            return Some(pos_eq - tag_len);
        }
        eq_idx = pos_eq + 1;
    }
    None
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "parse_rep_id_match_at is only called when description.len() <= u16::MAX"
)]
fn parse_rep_id_match_at(
    accession: &str,
    description: &str,
    tail_start: usize,
    rep_pos_abs: usize,
) -> Option<PreDecomposedRepId> {
    let bytes = description.as_bytes();
    let rep_start = rep_pos_abs + "RepID=".len();
    let rep_len = bytes[rep_start..]
        .iter()
        .take_while(|b| !b.is_ascii_whitespace())
        .count();
    let rep_end = rep_start + rep_len;
    let rep_val = &description[rep_start..rep_end];
    if rep_val.is_empty() {
        return None;
    }
    let rep_sentinel = if rep_val == accession {
        REP_ID_EXACT_SENTINEL_BYTE
    } else if strip_uniref_prefix(accession) == Some(rep_val) {
        REP_ID_STRIPPED_SENTINEL_BYTE
    } else {
        return None;
    };
    let copy_end_abs = if rep_pos_abs > tail_start && bytes[rep_pos_abs - 1] == b' ' {
        rep_pos_abs - 1
    } else {
        rep_start
    };
    Some(PreDecomposedRepId {
        copy_end: copy_end_abs as u16,
        after_rep_end: rep_end as u16,
        rep_sentinel,
    })
}

#[inline]
fn parse_rep_id_match(
    accession: &str,
    description: &str,
    tail_start: usize,
) -> Option<PreDecomposedRepId> {
    let rep_pos_abs = find_eq_tag_in_bytes(description.as_bytes(), tail_start, b"RepID")?;
    parse_rep_id_match_at(accession, description, tail_start, rep_pos_abs)
}

#[derive(Default)]
struct SinglePassDescTags {
    first_tax_pos: Option<usize>,
    first_tax_id_pos: Option<usize>,
    first_os_pos: Option<usize>,
    first_ox_pos: Option<usize>,
    first_rep_pos: Option<usize>,
    rep_gene_sym_pos: Option<usize>,
    pe: pvault_core::types::ProteinExistence,
    gn_sym: Option<pvault_core::types::GeneSymbol>,
    rep_gene_sym: Option<pvault_core::types::GeneSymbol>,
    cluster_lead_gene_sym: Option<pvault_core::types::GeneSymbol>,
    has_sentinel: bool,
}

impl SinglePassDescTags {
    #[inline]
    fn scan(description: &str, has_tax_id: bool) -> Self {
        use pvault_core::types::{GeneSymbol, ProteinExistence};

        let bytes = description.as_bytes();
        let mut tags = Self::default();
        if bytes.iter().any(|&b| b.wrapping_sub(1) < 4) {
            tags.has_sentinel = true;
            return tags;
        }
        tags.cluster_lead_gene_sym = GeneSymbol::extract_from_uniref_cluster_desc(description);
        if bytes.len() < 3 {
            return tags;
        }
        let mut eq_idx = 2usize;
        while eq_idx < bytes.len() {
            let Some(rel) = memchr::memchr(b'=', &bytes[eq_idx..]) else {
                break;
            };
            let pos_eq = eq_idx + rel;
            let prev2 = &bytes[pos_eq - 2..pos_eq];
            if prev2 == b"PE" {
                if tags.pe == ProteinExistence::Unknown {
                    let tag_start = pos_eq - 2;
                    let valid_boundary =
                        tag_start == 0 || bytes[tag_start - 1].is_ascii_whitespace();
                    let val_idx = pos_eq + 1;
                    if valid_boundary && let Some(&d) = bytes.get(val_idx) {
                        let next_ok = bytes
                            .get(val_idx + 1)
                            .is_none_or(|b| b.is_ascii_whitespace() || *b == b';');
                        if next_ok
                            && let Some(parsed_pe) = ProteinExistence::from_u8(d.wrapping_sub(b'0'))
                            && parsed_pe != ProteinExistence::Unknown
                        {
                            tags.pe = parsed_pe;
                        }
                    }
                }
            } else if prev2 == b"GN" {
                if tags.gn_sym.is_none() {
                    let tag_start = pos_eq - 2;
                    if tag_start == 0 || bytes[tag_start - 1].is_ascii_whitespace() {
                        tags.gn_sym = GeneSymbol::from_ascii_token(&description[pos_eq + 1..]);
                    }
                }
            } else if has_tax_id && prev2 == b"OS" {
                if tags.first_os_pos.is_none() {
                    tags.first_os_pos = Some(pos_eq - 2);
                }
            } else if has_tax_id && prev2 == b"OX" {
                if tags.first_ox_pos.is_none()
                    && pos_eq >= 3
                    && bytes[pos_eq - 3] == b' '
                    && let Some(os_p) = tags.first_os_pos
                    && pos_eq - 3 >= os_p + 3
                {
                    tags.first_ox_pos = Some(pos_eq - 3);
                }
            } else if has_tax_id && pos_eq >= 3 && &bytes[pos_eq - 3..pos_eq] == b"Tax" {
                if tags.first_tax_pos.is_none() {
                    tags.first_tax_pos = Some(pos_eq - 3);
                }
            } else if pos_eq >= 5 && &bytes[pos_eq - 5..pos_eq] == b"RepID" {
                let tag_start = pos_eq - 5;
                if tags.first_rep_pos.is_none() {
                    tags.first_rep_pos = Some(tag_start);
                }
                if tags.gn_sym.is_none()
                    && tags.rep_gene_sym_pos.is_none()
                    && (tag_start == 0 || bytes[tag_start - 1].is_ascii_whitespace())
                {
                    let start = pos_eq + 1;
                    let tok_len = bytes[start..]
                        .iter()
                        .take_while(|b| !b.is_ascii_whitespace())
                        .count();
                    tags.rep_gene_sym_pos = Some(tag_start);
                    tags.rep_gene_sym = GeneSymbol::extract_from_accession_only(
                        &description[start..start + tok_len],
                    );
                }
            } else if has_tax_id
                && pos_eq >= 6
                && &bytes[pos_eq - 6..pos_eq] == b" TaxID"
                && tags.first_tax_id_pos.is_none()
                && let Some(tax_p) = tags.first_tax_pos
                && pos_eq - 6 >= tax_p + 4
            {
                tags.first_tax_id_pos = Some(pos_eq - 6);
            }
            eq_idx = pos_eq + 1;
        }
        tags
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "description.len() <= u16::MAX checked by caller before span offset conversion"
)]
fn extract_pre_decomposed_tax_span(
    description: &str,
    tags: &SinglePassDescTags,
    tid: TaxId,
) -> (PreDecomposedTaxSpan, usize) {
    let bytes = description.as_bytes();
    let raw_tax = tid.get();
    if let (Some(tax_pos), Some(org_end)) = (tags.first_tax_pos, tags.first_tax_id_pos) {
        let org_start = tax_pos + 4;
        let org_name = &description[org_start..org_end];
        let id_start = org_end + " TaxID=".len();
        let id_len = bytes[id_start..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        let id_end = id_start + id_len;
        let id_str = &description[id_start..id_end];
        if !org_name.is_empty()
            && !id_str.starts_with('0')
            && id_str.parse::<u32>().ok() == Some(raw_tax)
        {
            let (prefix_end, tax_sentinel) =
                if tax_pos >= 5 && &bytes[tax_pos - 5..tax_pos] == b" n=1 " {
                    (tax_pos - 5, TAX_N1_ORGANISM_SENTINEL_BYTE)
                } else {
                    (org_start, TAX_ORGANISM_SENTINEL_BYTE)
                };
            return (
                PreDecomposedTaxSpan::TaxIdMatch {
                    prefix_end: prefix_end as u16,
                    org_start: org_start as u16,
                    org_end: org_end as u16,
                    id_end: id_end as u16,
                    tax_sentinel,
                },
                id_end,
            );
        }
    }

    if let (Some(os_pos), Some(org_end)) = (tags.first_os_pos, tags.first_ox_pos) {
        let org_start = os_pos + 3;
        if org_end > org_start {
            return (
                PreDecomposedTaxSpan::SwissProtOs {
                    org_start: org_start as u16,
                    org_end: org_end as u16,
                },
                0,
            );
        }
    }
    (PreDecomposedTaxSpan::None, 0)
}

/// Single-pass `=`-anchored parser extracting [`PreDecomposedDescMeta`], [`ProteinExistence`],
/// [`GeneSymbol`], and `uniref_cluster_reviewed` simultaneously from `(accession, description, tax_id)`.
pub(super) fn parse_pre_decomposed_all(
    accession: &str,
    description: &str,
    tax_id: Option<TaxId>,
) -> (
    PreDecomposedDescMeta,
    pvault_core::types::ProteinExistence,
    Option<pvault_core::types::GeneSymbol>,
    bool,
) {
    use pvault_core::types::{GeneSymbol, ProteinExistence};

    if description.is_empty() {
        return (
            PreDecomposedDescMeta::Empty,
            ProteinExistence::Unknown,
            GeneSymbol::extract_from_accession_only(accession),
            false,
        );
    }
    if description.len() > usize::from(u16::MAX) {
        return (
            PreDecomposedDescMeta::Fallback,
            ProteinExistence::extract_from_description(description),
            GeneSymbol::extract_from_header(accession, description),
            GeneSymbol::extract_from_uniref_cluster_desc(description).is_some(),
        );
    }
    let tags = SinglePassDescTags::scan(description, tax_id.is_some());
    if tags.has_sentinel {
        return (
            PreDecomposedDescMeta::Verbatim,
            ProteinExistence::extract_from_description(description),
            GeneSymbol::extract_from_header(accession, description),
            GeneSymbol::extract_from_uniref_cluster_desc(description).is_some(),
        );
    }
    let (tax_span, tail_start) = tax_id.map_or((PreDecomposedTaxSpan::None, 0), |tid| {
        extract_pre_decomposed_tax_span(description, &tags, tid)
    });

    let rep_match = match tags.first_rep_pos {
        Some(rep_pos_abs) if rep_pos_abs >= tail_start => {
            parse_rep_id_match_at(accession, description, tail_start, rep_pos_abs)
        }
        Some(_) => parse_rep_id_match(accession, description, tail_start),
        None => None,
    };

    let uniref_cluster_reviewed = tags.cluster_lead_gene_sym.is_some();
    let gene_symbol = tags
        .gn_sym
        .or(tags.rep_gene_sym)
        .or(tags.cluster_lead_gene_sym)
        .or_else(|| {
            let rep_gene_evaluated_at_matched_rep = rep_match.is_some()
                && tags
                    .rep_gene_sym_pos
                    .is_some_and(|p| p >= tail_start && Some(p) == tags.first_rep_pos);
            if rep_gene_evaluated_at_matched_rep {
                None
            } else {
                GeneSymbol::extract_from_accession_only(accession)
            }
        });

    (
        PreDecomposedDescMeta::Parsed {
            tax_span,
            rep_match,
        },
        tags.pe,
        gene_symbol,
        uniref_cluster_reviewed,
    )
}

#[inline]
fn append_pre_decomposed_rep_tail(
    description: &str,
    tail_start: usize,
    rep_match: Option<PreDecomposedRepId>,
    out_buf: &mut Vec<u8>,
) {
    let bytes = description.as_bytes();
    if let Some(rep) = rep_match {
        let copy_end = rep.copy_end as usize;
        let after_end = rep.after_rep_end as usize;
        out_buf.extend_from_slice(&bytes[tail_start..copy_end]);
        out_buf.push(rep.rep_sentinel);
        out_buf.extend_from_slice(&bytes[after_end..]);
    } else {
        out_buf.extend_from_slice(&bytes[tail_start..]);
    }
}

/// Phase A of two-phase deterministic `HeaderPageSpooler` encoding:
/// updates `tax_organisms` in strict `SeqId` order and returns `true` when the sequence's
/// `Tax=<Organism> TaxID=<id>` span matches the canonical organism name for `tax_id`.
#[inline]
pub(crate) fn resolve_tax_canonical_match<S: std::hash::BuildHasher>(
    description: &str,
    tax_id: Option<TaxId>,
    desc_meta: PreDecomposedDescMeta,
    tax_organisms: &mut HashMap<u32, String, S>,
) -> bool {
    match desc_meta {
        PreDecomposedDescMeta::Empty | PreDecomposedDescMeta::Verbatim => false,
        PreDecomposedDescMeta::Fallback => {
            let Some(tid) = tax_id else {
                return false;
            };
            let raw_tax = tid.get();
            if let Some(tax_pos) = description.find("Tax=") {
                let org_start = tax_pos + 4;
                if let Some(rel_end) = description[org_start..].find(" TaxID=") {
                    let org_end = org_start + rel_end;
                    let org_name = &description[org_start..org_end];
                    let id_start = org_end + " TaxID=".len();
                    let id_len = description[id_start..]
                        .bytes()
                        .take_while(u8::is_ascii_digit)
                        .count();
                    let id_str = &description[id_start..id_start + id_len];
                    if !org_name.is_empty()
                        && !id_str.starts_with('0')
                        && id_str.parse::<u32>().ok() == Some(raw_tax)
                    {
                        if let Some(canonical) = tax_organisms.get(&raw_tax) {
                            return canonical == org_name;
                        }
                        tax_organisms.insert(raw_tax, org_name.to_string());
                        return true;
                    }
                }
            }
            if !tax_organisms.contains_key(&raw_tax)
                && let Some(os_pos) = description.find("OS=")
            {
                let org_start = os_pos + 3;
                if let Some(rel_end) = description[org_start..].find(" OX=") {
                    let org_name = &description[org_start..org_start + rel_end];
                    if !org_name.is_empty() {
                        tax_organisms.insert(raw_tax, org_name.to_string());
                    }
                }
            }
            false
        }
        PreDecomposedDescMeta::Parsed { tax_span, .. } => match tax_span {
            PreDecomposedTaxSpan::TaxIdMatch {
                org_start, org_end, ..
            } => {
                let raw_tax = tax_id.map_or(0, TaxId::get);
                let org_name = &description[org_start as usize..org_end as usize];
                if let Some(canonical) = tax_organisms.get(&raw_tax) {
                    canonical == org_name
                } else {
                    tax_organisms.insert(raw_tax, org_name.to_string());
                    true
                }
            }
            PreDecomposedTaxSpan::SwissProtOs { org_start, org_end } => {
                let raw_tax = tax_id.map_or(0, TaxId::get);
                tax_organisms.entry(raw_tax).or_insert_with(|| {
                    description[org_start as usize..org_end as usize].to_string()
                });
                false
            }
            PreDecomposedTaxSpan::None => false,
        },
    }
}

/// Phase B of two-phase deterministic `HeaderPageSpooler` encoding:
/// formats the normalized description on a Rayon worker thread with zero mutable state.
#[inline]
pub(super) fn append_resolved_description(
    accession: &str,
    description: &str,
    desc_meta: PreDecomposedDescMeta,
    tax_canonical_match: bool,
    out_buf: &mut Vec<u8>,
) {
    match desc_meta {
        PreDecomposedDescMeta::Empty => {}
        PreDecomposedDescMeta::Verbatim => {
            out_buf.extend_from_slice(description.as_bytes());
        }
        PreDecomposedDescMeta::Fallback => {
            if description.as_bytes().iter().any(|&b| {
                b == TAX_ORGANISM_SENTINEL_BYTE
                    || b == REP_ID_EXACT_SENTINEL_BYTE
                    || b == REP_ID_STRIPPED_SENTINEL_BYTE
                    || b == TAX_N1_ORGANISM_SENTINEL_BYTE
            }) {
                out_buf.extend_from_slice(description.as_bytes());
                return;
            }
            if tax_canonical_match && let Some(tax_pos) = description.find("Tax=") {
                let org_start = tax_pos + 4;
                if let Some(rel_end) = description[org_start..].find(" TaxID=") {
                    let org_end = org_start + rel_end;
                    let id_start = org_end + " TaxID=".len();
                    let id_len = description[id_start..]
                        .bytes()
                        .take_while(u8::is_ascii_digit)
                        .count();
                    let id_end = id_start + id_len;
                    if tax_pos >= 5 && &description[tax_pos - 5..tax_pos] == " n=1 " {
                        out_buf.extend_from_slice(&description.as_bytes()[..tax_pos - 5]);
                        out_buf.push(TAX_N1_ORGANISM_SENTINEL_BYTE);
                    } else {
                        out_buf.extend_from_slice(&description.as_bytes()[..org_start]);
                        out_buf.push(TAX_ORGANISM_SENTINEL_BYTE);
                    }
                    append_rep_id_normalized(accession, &description[id_end..], out_buf);
                    return;
                }
            }
            append_rep_id_normalized(accession, description, out_buf);
        }
        PreDecomposedDescMeta::Parsed {
            tax_span,
            rep_match,
        } => match tax_span {
            PreDecomposedTaxSpan::TaxIdMatch {
                prefix_end,
                id_end,
                tax_sentinel,
                ..
            } => {
                if tax_canonical_match {
                    out_buf.extend_from_slice(&description.as_bytes()[..prefix_end as usize]);
                    out_buf.push(tax_sentinel);
                    append_pre_decomposed_rep_tail(
                        description,
                        id_end as usize,
                        rep_match,
                        out_buf,
                    );
                } else {
                    append_pre_decomposed_rep_tail(description, 0, rep_match, out_buf);
                }
            }
            PreDecomposedTaxSpan::SwissProtOs { .. } | PreDecomposedTaxSpan::None => {
                append_pre_decomposed_rep_tail(description, 0, rep_match, out_buf);
            }
        },
    }
}

pub(super) fn append_pre_decomposed_description<S: std::hash::BuildHasher>(
    accession: &str,
    description: &str,
    tax_id: Option<TaxId>,
    desc_meta: PreDecomposedDescMeta,
    tax_organisms: &mut HashMap<u32, String, S>,
    out_buf: &mut Vec<u8>,
) {
    let tax_canonical_match =
        resolve_tax_canonical_match(description, tax_id, desc_meta, tax_organisms);
    append_resolved_description(
        accession,
        description,
        desc_meta,
        tax_canonical_match,
        out_buf,
    );
}

fn append_rep_id_normalized(accession: &str, text: &str, out_buf: &mut Vec<u8>) {
    if let Some(rep_pos) = text.find("RepID=") {
        let rep_start = rep_pos + "RepID=".len();
        let rep_len = text[rep_start..]
            .bytes()
            .take_while(|b| !b.is_ascii_whitespace())
            .count();
        let rep_end = rep_start + rep_len;
        let rep_val = &text[rep_start..rep_end];
        if !rep_val.is_empty() {
            if rep_val == accession {
                if rep_pos > 0 && text.as_bytes()[rep_pos - 1] == b' ' {
                    out_buf.extend_from_slice(&text.as_bytes()[..rep_pos - 1]);
                } else {
                    out_buf.extend_from_slice(&text.as_bytes()[..rep_start]);
                }
                out_buf.push(REP_ID_EXACT_SENTINEL_BYTE);
                out_buf.extend_from_slice(&text.as_bytes()[rep_end..]);
                return;
            } else if let Some(stripped) = strip_uniref_prefix(accession)
                && rep_val == stripped
            {
                if rep_pos > 0 && text.as_bytes()[rep_pos - 1] == b' ' {
                    out_buf.extend_from_slice(&text.as_bytes()[..rep_pos - 1]);
                } else {
                    out_buf.extend_from_slice(&text.as_bytes()[..rep_start]);
                }
                out_buf.push(REP_ID_STRIPPED_SENTINEL_BYTE);
                out_buf.extend_from_slice(&text.as_bytes()[rep_end..]);
                return;
            }
        }
    }
    out_buf.extend_from_slice(text.as_bytes());
}

/// Locates the tax sentinel (`0x04` or `0x01`) in `bytes`, returning `(pos, sentinel_byte)`.
/// Preserves exact precedence of `TAX_N1_ORGANISM_SENTINEL_BYTE` (`0x04`) over `TAX_ORGANISM_SENTINEL_BYTE` (`0x01`).
#[inline]
#[must_use]
pub(crate) fn find_tax_sentinel(bytes: &[u8]) -> Option<(usize, u8)> {
    if let [.., b_penult, b_last] = bytes {
        if (*b_penult == TAX_N1_ORGANISM_SENTINEL_BYTE || *b_penult == TAX_ORGANISM_SENTINEL_BYTE)
            && (*b_last == REP_ID_EXACT_SENTINEL_BYTE || *b_last == REP_ID_STRIPPED_SENTINEL_BYTE)
        {
            return Some((bytes.len() - 2, *b_penult));
        }
        if *b_last == TAX_N1_ORGANISM_SENTINEL_BYTE || *b_last == TAX_ORGANISM_SENTINEL_BYTE {
            return Some((bytes.len() - 1, *b_last));
        }
    }
    let pos = memchr::memchr2(
        TAX_N1_ORGANISM_SENTINEL_BYTE,
        TAX_ORGANISM_SENTINEL_BYTE,
        bytes,
    )?;
    let b = bytes[pos];
    if b == TAX_ORGANISM_SENTINEL_BYTE
        && let Some(rel) = memchr::memchr(TAX_N1_ORGANISM_SENTINEL_BYTE, &bytes[pos + 1..])
    {
        return Some((pos + 1 + rel, TAX_N1_ORGANISM_SENTINEL_BYTE));
    }
    Some((pos, b))
}

/// Locates the `RepID=` sentinel (`0x02` or `0x03`) in `bytes`, returning `(pos, sentinel_byte)`.
/// Preserves exact precedence of `REP_ID_EXACT_SENTINEL_BYTE` (`0x02`) over `REP_ID_STRIPPED_SENTINEL_BYTE` (`0x03`).
#[inline]
#[must_use]
pub(crate) fn find_rep_sentinel(bytes: &[u8]) -> Option<(usize, u8)> {
    if let [.., b_last] = bytes
        && (*b_last == REP_ID_EXACT_SENTINEL_BYTE || *b_last == REP_ID_STRIPPED_SENTINEL_BYTE)
    {
        if bytes.len() == 1 || *b_last == REP_ID_EXACT_SENTINEL_BYTE {
            return Some((bytes.len() - 1, *b_last));
        }
        if let [.., b_penult, _] = bytes
            && (*b_penult == TAX_N1_ORGANISM_SENTINEL_BYTE
                || *b_penult == TAX_ORGANISM_SENTINEL_BYTE)
        {
            return Some((bytes.len() - 1, *b_last));
        }
    }
    let pos = memchr::memchr2(
        REP_ID_EXACT_SENTINEL_BYTE,
        REP_ID_STRIPPED_SENTINEL_BYTE,
        bytes,
    )?;
    let b = bytes[pos];
    if b == REP_ID_STRIPPED_SENTINEL_BYTE
        && let Some(rel) = memchr::memchr(REP_ID_EXACT_SENTINEL_BYTE, &bytes[pos + 1..])
    {
        return Some((pos + 1 + rel, REP_ID_EXACT_SENTINEL_BYTE));
    }
    Some((pos, b))
}

#[inline]
fn expand_rep_id_into(accession: &str, text: &str, out: &mut String) {
    if let Some((pos, b)) = find_rep_sentinel(text.as_bytes()) {
        let prefix = &text[..pos];
        let suffix = &text[pos + 1..];
        out.push_str(prefix);
        if !prefix.ends_with("RepID=") {
            out.push_str(" RepID=");
        }
        if b == REP_ID_EXACT_SENTINEL_BYTE {
            out.push_str(accession);
        } else {
            out.push_str(strip_uniref_prefix(accession).unwrap_or(accession));
        }
        out.push_str(suffix);
    } else {
        out.push_str(text);
    }
}

/// Expands `TAX_N1_ORGANISM_SENTINEL_STR` (`"\x04"`), `TAX_ORGANISM_SENTINEL_STR` (`"\x01"`),
/// and `RepID=` sentinels (`"\x02"`, `"\x03"`) into `out` (clearing `out` first) so batch page
/// scans reuse a single heap buffer across all slots and pages.
#[inline]
pub fn expand_normalized_description_into(
    accession: &str,
    raw_desc: &str,
    tax_id_and_org: Option<(TaxId, &str)>,
    out: &mut String,
) {
    out.clear();
    if let Some((tid, org_name)) = tax_id_and_org
        && let Some((pos, b)) = find_tax_sentinel(raw_desc.as_bytes())
    {
        let prefix = &raw_desc[..pos];
        let suffix = &raw_desc[pos + 1..];
        if b == TAX_N1_ORGANISM_SENTINEL_BYTE {
            out.reserve(raw_desc.len() + org_name.len() + accession.len() + 32);
            out.push_str(prefix);
            out.push_str(" n=1 Tax=");
        } else {
            out.reserve(raw_desc.len() + org_name.len() + accession.len() + 24);
            out.push_str(prefix);
        }
        out.push_str(org_name);
        out.push_str(" TaxID=");
        let _ = core::fmt::Write::write_fmt(out, format_args!("{}", tid.get()));
        expand_rep_id_into(accession, suffix, out);
        return;
    }
    if find_rep_sentinel(raw_desc.as_bytes()).is_some() {
        out.reserve(raw_desc.len() + accession.len() + 8);
        expand_rep_id_into(accession, raw_desc, out);
        return;
    }
    out.push_str(raw_desc);
}

/// Expands `TAX_N1_ORGANISM_SENTINEL_STR` (`"\x04"`), `TAX_ORGANISM_SENTINEL_STR` (`"\x01"`),
/// and `RepID=` sentinels (`"\x02"`, `"\x03"`) back to `"[ n=1 Tax=]{organism_name} TaxID={tax_id}"`
/// and `" RepID={rep}"` on read.
#[must_use]
pub fn expand_normalized_description(
    accession: &str,
    raw_desc: &str,
    tax_id_and_org: Option<(TaxId, &str)>,
) -> String {
    let mut out = String::new();
    expand_normalized_description_into(accession, raw_desc, tax_id_and_org, &mut out);
    out
}
