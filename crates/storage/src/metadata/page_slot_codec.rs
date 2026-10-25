//! Binary `PageSlot` Encoding/Decoding & Description Template Expansion (`pvault_storage::metadata::page_slot_codec`).

use crate::metadata::accession::AccessionRange;
use crate::metadata::page_builder::{
    PagePrefixKind, PreDecomposedDescMeta, PreDecomposedRepId, PreDecomposedTaxSpan,
};
use pvault_core::types::TaxId;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::num::NonZeroU16;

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

/// Encodes a single sequence slot into `buf` using binary decomposed tokens and 1-to-2-byte
/// `species_dict` IDs.
#[expect(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    reason = "slot fields are bounded (LCP <= 255, short suffix < 16, species ID <= 32767, compact span <= 255, short desc < 255)"
)]
pub(super) fn encode_page_slot_parts(
    prefix_kind: PagePrefixKind,
    stem: &[u8],
    species: Option<&str>,
    species_id: Option<NonZeroU16>,
    range: Option<AccessionRange>,
    norm_desc: &[u8],
    prev_stem_buf: &mut Vec<u8>,
    buf: &mut Vec<u8>,
) {
    let lcp = prev_stem_buf
        .iter()
        .zip(stem.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(255) as u8;
    let suffix = &stem[lcp as usize..];
    let suffix_len = suffix.len();

    let range_mode: u8 = match range {
        None => PAGE_SLOT_RANGE_NONE,
        Some(r) if r.span <= 255 => PAGE_SLOT_RANGE_COMPACT,
        Some(_) => PAGE_SLOT_RANGE_WIDE,
    };
    let mut flags: u8 = (prefix_kind as u8) | (range_mode << PAGE_SLOT_RANGE_SHIFT);
    if species.is_some() {
        flags |= PAGE_SLOT_FLAG_HAS_SPECIES;
    }
    if !norm_desc.is_empty() {
        flags |= PAGE_SLOT_FLAG_HAS_DESC;
    }
    let long_stem = lcp >= 16 || suffix_len >= 16;
    if long_stem {
        flags |= PAGE_SLOT_FLAG_LONG_STEM;
    }
    let long_desc = norm_desc.len() >= 255;
    if long_desc {
        flags |= PAGE_SLOT_FLAG_LONG_DESC;
    }
    buf.push(flags);

    if long_stem {
        buf.push(lcp);
        let slen_u16 = u16::try_from(suffix_len).unwrap_or(u16::MAX);
        buf.extend_from_slice(&slen_u16.to_le_bytes());
    } else {
        buf.push((lcp << 4) | (suffix_len as u8));
    }
    buf.extend_from_slice(&suffix[..suffix_len.min(usize::from(u16::MAX))]);

    prev_stem_buf.truncate(lcp as usize);
    prev_stem_buf.extend_from_slice(&suffix[..suffix_len.min(usize::from(u16::MAX))]);

    if let Some(sp) = species {
        if let Some(id) = species_id
            && id.get() <= 32_767
        {
            let raw_id = id.get();
            if raw_id <= 127 {
                buf.push(raw_id as u8);
            } else {
                buf.push(0x80 | ((raw_id >> 8) as u8));
                buf.push((raw_id & 0xFF) as u8);
            }
        } else {
            let sp_bytes = sp.as_bytes();
            buf.push(0x00);
            buf.push(sp_bytes.len() as u8);
            buf.extend_from_slice(sp_bytes);
        }
    }

    if let Some(r) = range {
        buf.extend_from_slice(&r.start.to_le_bytes());
        if r.span <= 255 {
            buf.push(r.span as u8);
        } else {
            buf.extend_from_slice(&r.span.to_le_bytes());
        }
    }

    if !norm_desc.is_empty() {
        if long_desc {
            let dlen_u16 = u16::try_from(norm_desc.len()).unwrap_or(u16::MAX);
            buf.extend_from_slice(&dlen_u16.to_le_bytes());
            buf.extend_from_slice(&norm_desc[..usize::from(dlen_u16)]);
        } else {
            buf.push(norm_desc.len() as u8);
            buf.extend_from_slice(norm_desc);
        }
    }
}

/// Binary `PageSlot` header flag & range mode constants.
const PAGE_SLOT_PREFIX_MASK: u8 = 0x03;
const PAGE_SLOT_RANGE_SHIFT: u8 = 2;
const PAGE_SLOT_RANGE_MASK: u8 = 0x03;
const PAGE_SLOT_RANGE_NONE: u8 = 0;
const PAGE_SLOT_RANGE_COMPACT: u8 = 1;
const PAGE_SLOT_RANGE_WIDE: u8 = 2;
const PAGE_SLOT_FLAG_HAS_SPECIES: u8 = 1 << 4;
const PAGE_SLOT_FLAG_HAS_DESC: u8 = 1 << 5;
const PAGE_SLOT_FLAG_LONG_STEM: u8 = 1 << 6;
const PAGE_SLOT_FLAG_LONG_DESC: u8 = 1 << 7;

struct DecodedPageSlot<'a> {
    prefix_kind: PagePrefixKind,
    sp_str: Option<&'a str>,
    range_coords: Option<AccessionRange>,
    desc_slice: &'a [u8],
}

fn decode_slot_range_and_desc<'a>(
    page_bytes: &'a [u8],
    cur: &mut usize,
    slot: usize,
    range_mode: u8,
    has_desc: bool,
    long_desc: bool,
) -> anyhow::Result<(Option<AccessionRange>, &'a [u8])> {
    let range_coords = match range_mode {
        PAGE_SLOT_RANGE_NONE => None,
        PAGE_SLOT_RANGE_COMPACT => {
            let rb = page_bytes
                .get(*cur..*cur + 3)
                .ok_or_else(|| anyhow::anyhow!("Truncated compact range at slot {slot}"))?;
            *cur += 3;
            let start = u16::from_le_bytes([rb[0], rb[1]]);
            let span = u16::from(rb[2]);
            Some(AccessionRange { start, span })
        }
        _ => {
            let rb = page_bytes
                .get(*cur..*cur + 4)
                .ok_or_else(|| anyhow::anyhow!("Truncated wide range at slot {slot}"))?;
            *cur += 4;
            let start = u16::from_le_bytes([rb[0], rb[1]]);
            let span = u16::from_le_bytes([rb[2], rb[3]]);
            Some(AccessionRange { start, span })
        }
    };

    let desc_slice: &[u8] = if has_desc {
        let d_len = if long_desc {
            let db = page_bytes
                .get(*cur..*cur + 2)
                .ok_or_else(|| anyhow::anyhow!("Truncated long_desc len at slot {slot}"))?;
            *cur += 2;
            u16::from_le_bytes([db[0], db[1]]) as usize
        } else {
            let b = *page_bytes
                .get(*cur)
                .ok_or_else(|| anyhow::anyhow!("Truncated short_desc len at slot {slot}"))?;
            *cur += 1;
            b as usize
        };
        let d_end = cur
            .checked_add(d_len)
            .ok_or_else(|| anyhow::anyhow!("Description slice overflow at slot {slot}"))?;
        let ds = page_bytes
            .get(*cur..d_end)
            .ok_or_else(|| anyhow::anyhow!("Truncated description bytes at slot {slot}"))?;
        *cur = d_end;
        ds
    } else {
        &[]
    };

    Ok((range_coords, desc_slice))
}

fn step_page_slot<'a, FSp>(
    page_bytes: &'a [u8],
    cur: &mut usize,
    slot: usize,
    stem_buf: &mut Vec<u8>,
    sp_lookup: &FSp,
) -> anyhow::Result<DecodedPageSlot<'a>>
where
    FSp: Fn(usize) -> Option<&'a str>,
{
    let Some(&flags) = page_bytes.get(*cur) else {
        anyhow::bail!("Truncated binary header page at slot {slot}");
    };
    *cur += 1;

    let prefix_kind = PagePrefixKind::from_u8(flags & PAGE_SLOT_PREFIX_MASK);
    let range_mode = (flags >> PAGE_SLOT_RANGE_SHIFT) & PAGE_SLOT_RANGE_MASK;
    let has_species = (flags & PAGE_SLOT_FLAG_HAS_SPECIES) != 0;
    let has_desc = (flags & PAGE_SLOT_FLAG_HAS_DESC) != 0;
    let long_stem = (flags & PAGE_SLOT_FLAG_LONG_STEM) != 0;
    let long_desc = (flags & PAGE_SLOT_FLAG_LONG_DESC) != 0;

    let (lcp, suffix_len) = if long_stem {
        let hdr = page_bytes
            .get(*cur..*cur + 3)
            .ok_or_else(|| anyhow::anyhow!("Truncated long_stem header at slot {slot}"))?;
        *cur += 3;
        (
            hdr[0] as usize,
            u16::from_le_bytes([hdr[1], hdr[2]]) as usize,
        )
    } else {
        let b = *page_bytes
            .get(*cur)
            .ok_or_else(|| anyhow::anyhow!("Truncated short_stem header at slot {slot}"))?;
        *cur += 1;
        ((b >> 4) as usize, (b & 0x0F) as usize)
    };

    if lcp > stem_buf.len() {
        anyhow::bail!("Invalid stem LCP {lcp} > {} at slot {slot}", stem_buf.len());
    }
    let suffix_end = cur
        .checked_add(suffix_len)
        .ok_or_else(|| anyhow::anyhow!("Stem suffix overflow at slot {slot}"))?;
    let suffix_bytes = page_bytes
        .get(*cur..suffix_end)
        .ok_or_else(|| anyhow::anyhow!("Truncated stem suffix at slot {slot}"))?;
    stem_buf.truncate(lcp);
    stem_buf.extend_from_slice(suffix_bytes);
    *cur = suffix_end;

    let sp_str =
        if has_species {
            let b0 = *page_bytes
                .get(*cur)
                .ok_or_else(|| anyhow::anyhow!("Truncated species tag at slot {slot}"))?;
            *cur += 1;
            if b0 == 0 {
                let sp_len = *page_bytes.get(*cur).ok_or_else(|| {
                    anyhow::anyhow!("Truncated literal species len at slot {slot}")
                })? as usize;
                *cur += 1;
                let sp_end = cur
                    .checked_add(sp_len)
                    .ok_or_else(|| anyhow::anyhow!("Species slice overflow at slot {slot}"))?;
                let s = page_bytes
                    .get(*cur..sp_end)
                    .ok_or_else(|| anyhow::anyhow!("Truncated species bytes at slot {slot}"))?;
                *cur = sp_end;
                Some(std::str::from_utf8(s)?)
            } else {
                let sp_id = if (b0 & 0x80) == 0 {
                    b0 as usize
                } else {
                    let b1 = *page_bytes.get(*cur).ok_or_else(|| {
                        anyhow::anyhow!("Truncated 2-byte species ID at slot {slot}")
                    })? as usize;
                    *cur += 1;
                    (((b0 & 0x7F) as usize) << 8) | b1
                };
                if sp_id == 0 {
                    anyhow::bail!("Invalid zero species_id at slot {slot}");
                }
                let resolved = sp_lookup(sp_id - 1).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Species dictionary index {} out of bounds at slot {slot}",
                        sp_id - 1
                    )
                })?;
                Some(resolved)
            }
        } else {
            None
        };

    let (range_coords, desc_slice) =
        decode_slot_range_and_desc(page_bytes, cur, slot, range_mode, has_desc, long_desc)?;

    Ok(DecodedPageSlot {
        prefix_kind,
        sp_str,
        range_coords,
        desc_slice,
    })
}

/// Decodes slots `0..=target_slot` from a decompressed binary page buffer and invokes `f(accession, raw_description)`
/// on `target_slot`.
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
    let mut cur = 0usize;
    let mut stem_buf = Vec::with_capacity(64);

    for slot in 0..=target_slot {
        let decoded = step_page_slot(page_bytes, &mut cur, slot, &mut stem_buf, &sp_lookup)?;
        if slot == target_slot {
            let prefix_str = decoded.prefix_kind.as_str();
            let stem_str = std::str::from_utf8(&stem_buf)?;
            let raw_desc_str = std::str::from_utf8(decoded.desc_slice)?;

            if prefix_str.is_empty() && decoded.sp_str.is_none() && decoded.range_coords.is_none() {
                return Ok(f(stem_str, raw_desc_str));
            }

            let mut full_acc = String::with_capacity(
                prefix_str.len() + stem_str.len() + decoded.sp_str.map_or(0, |s| s.len() + 1) + 12,
            );
            full_acc.push_str(prefix_str);
            full_acc.push_str(stem_str);
            if let Some(sp) = decoded.sp_str {
                full_acc.push('_');
                full_acc.push_str(sp);
            }
            if let Some(r) = decoded.range_coords {
                let _ = write!(full_acc, "/{}-{}", r.start, r.end());
            }
            return Ok(f(&full_acc, raw_desc_str));
        }
    }

    anyhow::bail!("Target slot {target_slot} not reached in binary header page")
}

/// Decodes slots `0..slot_count` in a single linear pass over a decompressed binary header page
/// buffer, invoking `visitor(slot_idx, accession)` with a borrowed accession slice.
///
/// Reduces full-page accession traversal from $\sum_{k=1}^{128} k = 8,256$ front-coded steps and
/// $128$ page decompressions to $128$ steps and $1$ page decompression.
pub fn decode_page_slots_accessions<'a, FSp, F>(
    page_bytes: &'a [u8],
    slot_count: usize,
    sp_lookup: FSp,
    mut visitor: F,
) -> anyhow::Result<()>
where
    FSp: Fn(usize) -> Option<&'a str>,
    F: FnMut(usize, &str),
{
    let mut cur = 0usize;
    let mut stem_buf = Vec::with_capacity(64);
    let mut full_acc = String::with_capacity(64);

    for slot in 0..slot_count {
        let decoded = step_page_slot(page_bytes, &mut cur, slot, &mut stem_buf, &sp_lookup)?;
        let prefix_str = decoded.prefix_kind.as_str();
        let stem_str = std::str::from_utf8(&stem_buf)?;

        if prefix_str.is_empty() && decoded.sp_str.is_none() && decoded.range_coords.is_none() {
            visitor(slot, stem_str);
            continue;
        }

        full_acc.clear();
        full_acc.push_str(prefix_str);
        full_acc.push_str(stem_str);
        if let Some(sp) = decoded.sp_str {
            full_acc.push('_');
            full_acc.push_str(sp);
        }
        if let Some(r) = decoded.range_coords {
            let _ = write!(full_acc, "/{}-{}", r.start, r.end());
        }
        visitor(slot, &full_acc);
    }

    Ok(())
}

#[inline]
fn strip_uniref_prefix(acc: &str) -> Option<&str> {
    acc.strip_prefix("UniRef100_")
        .or_else(|| acc.strip_prefix("UniRef90_"))
        .or_else(|| acc.strip_prefix("UniRef50_"))
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "parse_rep_id_match is only called when description.len() <= u16::MAX"
)]
fn parse_rep_id_match(
    accession: &str,
    description: &str,
    tail_start: usize,
) -> Option<PreDecomposedRepId> {
    let text = &description[tail_start..];
    let rep_pos = text.find("RepID=")?;
    let rep_start = rep_pos + "RepID=".len();
    let rep_len = text[rep_start..]
        .bytes()
        .take_while(|b| !b.is_ascii_whitespace())
        .count();
    let rep_end = rep_start + rep_len;
    let rep_val = &text[rep_start..rep_end];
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
    let copy_end_rel = if rep_pos > 0 && text.as_bytes()[rep_pos - 1] == b' ' {
        rep_pos - 1
    } else {
        rep_start
    };
    Some(PreDecomposedRepId {
        copy_end: (tail_start + copy_end_rel) as u16,
        after_rep_end: (tail_start + rep_end) as u16,
        rep_sentinel,
    })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "description.len() > u16::MAX returns PreDecomposedDescMeta::Fallback at line 808"
)]
pub(super) fn parse_pre_decomposed_desc(
    accession: &str,
    description: &str,
    tax_id: Option<TaxId>,
) -> PreDecomposedDescMeta {
    if description.is_empty() {
        return PreDecomposedDescMeta::Empty;
    }
    if description.len() > usize::from(u16::MAX) {
        return PreDecomposedDescMeta::Fallback;
    }
    if description.as_bytes().iter().any(|&b| {
        b == TAX_ORGANISM_SENTINEL_BYTE
            || b == REP_ID_EXACT_SENTINEL_BYTE
            || b == REP_ID_STRIPPED_SENTINEL_BYTE
            || b == TAX_N1_ORGANISM_SENTINEL_BYTE
    }) {
        return PreDecomposedDescMeta::Verbatim;
    }

    let mut tax_span = PreDecomposedTaxSpan::None;
    let mut tail_start = 0usize;

    if let Some(tid) = tax_id {
        let raw_tax = tid.get();
        let mut matched_tax_id = false;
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
                let id_end = id_start + id_len;
                let id_str = &description[id_start..id_end];
                if !org_name.is_empty()
                    && !id_str.starts_with('0')
                    && id_str.parse::<u32>().ok() == Some(raw_tax)
                {
                    let (prefix_end, tax_sentinel) =
                        if tax_pos >= 5 && &description[tax_pos - 5..tax_pos] == " n=1 " {
                            (tax_pos - 5, TAX_N1_ORGANISM_SENTINEL_BYTE)
                        } else {
                            (org_start, TAX_ORGANISM_SENTINEL_BYTE)
                        };
                    tax_span = PreDecomposedTaxSpan::TaxIdMatch {
                        prefix_end: prefix_end as u16,
                        org_start: org_start as u16,
                        org_end: org_end as u16,
                        id_end: id_end as u16,
                        tax_sentinel,
                    };
                    tail_start = id_end;
                    matched_tax_id = true;
                }
            }
        }

        if !matched_tax_id && let Some(os_pos) = description.find("OS=") {
            let org_start = os_pos + 3;
            if let Some(rel_end) = description[org_start..].find(" OX=") {
                let org_end = org_start + rel_end;
                if org_end > org_start {
                    tax_span = PreDecomposedTaxSpan::SwissProtOs {
                        org_start: org_start as u16,
                        org_end: org_end as u16,
                    };
                }
            }
        }
    }

    let rep_match = parse_rep_id_match(accession, description, tail_start);
    PreDecomposedDescMeta::Parsed {
        tax_span,
        rep_match,
    }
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
pub(crate) fn resolve_tax_canonical_match(
    description: &str,
    tax_id: Option<TaxId>,
    desc_meta: PreDecomposedDescMeta,
    tax_organisms: &mut HashMap<u32, String>,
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
                        let canonical = tax_organisms
                            .entry(raw_tax)
                            .or_insert_with(|| org_name.to_string());
                        return canonical == org_name;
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
                let canonical = tax_organisms
                    .entry(raw_tax)
                    .or_insert_with(|| org_name.to_string());
                canonical == org_name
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
                    append_rep_id_normalized(accession, description, out_buf);
                }
            }
            PreDecomposedTaxSpan::SwissProtOs { .. } | PreDecomposedTaxSpan::None => {
                append_pre_decomposed_rep_tail(description, 0, rep_match, out_buf);
            }
        },
    }
}

pub(super) fn append_pre_decomposed_description(
    accession: &str,
    description: &str,
    tax_id: Option<TaxId>,
    desc_meta: PreDecomposedDescMeta,
    tax_organisms: &mut HashMap<u32, String>,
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

#[inline]
fn expand_rep_id_into(accession: &str, text: &str, out: &mut String) {
    if let Some((prefix, suffix)) = text.split_once(REP_ID_EXACT_SENTINEL_STR) {
        out.push_str(prefix);
        if !prefix.ends_with("RepID=") {
            out.push_str(" RepID=");
        }
        out.push_str(accession);
        out.push_str(suffix);
    } else if let Some((prefix, suffix)) = text.split_once(REP_ID_STRIPPED_SENTINEL_STR) {
        out.push_str(prefix);
        if !prefix.ends_with("RepID=") {
            out.push_str(" RepID=");
        }
        out.push_str(strip_uniref_prefix(accession).unwrap_or(accession));
        out.push_str(suffix);
    } else {
        out.push_str(text);
    }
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
    if let Some((prefix, suffix)) = raw_desc.split_once(TAX_N1_ORGANISM_SENTINEL_STR)
        && let Some((tid, org_name)) = tax_id_and_org
    {
        let mut out = String::with_capacity(raw_desc.len() + org_name.len() + accession.len() + 32);
        out.push_str(prefix);
        out.push_str(" n=1 Tax=");
        out.push_str(org_name);
        out.push_str(" TaxID=");
        let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{}", tid.get()));
        expand_rep_id_into(accession, suffix, &mut out);
        return out;
    }
    if let Some((prefix, suffix)) = raw_desc.split_once(TAX_ORGANISM_SENTINEL_STR)
        && let Some((tid, org_name)) = tax_id_and_org
    {
        let mut out = String::with_capacity(raw_desc.len() + org_name.len() + accession.len() + 24);
        out.push_str(prefix);
        out.push_str(org_name);
        out.push_str(" TaxID=");
        let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{}", tid.get()));
        expand_rep_id_into(accession, suffix, &mut out);
        return out;
    }
    if raw_desc
        .as_bytes()
        .iter()
        .any(|&b| b == REP_ID_EXACT_SENTINEL_BYTE || b == REP_ID_STRIPPED_SENTINEL_BYTE)
    {
        let mut out = String::with_capacity(raw_desc.len() + accession.len() + 8);
        expand_rep_id_into(accession, raw_desc, &mut out);
        return out;
    }
    raw_desc.to_string()
}
