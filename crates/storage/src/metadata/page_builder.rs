//! Co-Located 128-Sequence Binary Header Page Spooler & Parallel Page Compression (`pvault_storage::metadata::page_builder`).
//!
//! Encodes each 128-sequence `page_arena` block as compact binary `PageSlot` records:
//! - Elides `"UniRef100_"` / `"UniRef90_"` / `"UniRef50_"` prefixes via a 2-bit `PagePrefixKind` tag.
//! - Decomposes `<STEM>[_<SPECIES>][/<START>-<END>]` via [`decompose_accession`] so coordinate spans
//!   use 3–4 binary bytes instead of 7–11 ASCII bytes and stems front-code (`lcp`) against the previous
//!   sequence in the same 128-sequence page.
//! - Elides description length and delimiter bytes when a sequence's description is empty (`HasDescription == 0`).
//! - Normalizes repeated `" n=1 Tax=<Organism> TaxID=<id>"` (`0x04`), `"Tax=<Organism> TaxID=<id>"` (`0x01`),
//!   and `"RepID=<rep>"` (`0x02` exact / `0x03` stripped) substrings.
//! - Stores `page_offsets: [u64; page_count + 1]` (`8 B/page` instead of `16 B/page` `HeaderPageEntryV2`).

use crate::metadata::accession::{AccessionRange, SpeciesMnemonic, decompose_accession};
use crate::metadata::io::{
    write_byte_slice_u64_io, write_pod_slice_io, write_u32_io, write_u64_io,
};
use crate::metadata::{HeaderPageCodec, HeaderPageTrigramBloom256, MetadataIndex};
use crate::spool::{BufTempFile, ColdPackSink};
use pvault_core::types::{EcNumber, GeneSymbol, ProteinExistence, SubcellularLocationSet, TaxId};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::num::NonZeroU16;
use std::path::Path;

pub(crate) use crate::metadata::page_slot_codec::resolve_tax_canonical_match;
pub use crate::metadata::page_slot_codec::{
    REP_ID_EXACT_SENTINEL_BYTE, REP_ID_EXACT_SENTINEL_STR, REP_ID_STRIPPED_SENTINEL_BYTE,
    REP_ID_STRIPPED_SENTINEL_STR, TAX_N1_ORGANISM_SENTINEL_BYTE, TAX_N1_ORGANISM_SENTINEL_STR,
    TAX_ORGANISM_SENTINEL_BYTE, TAX_ORGANISM_SENTINEL_STR, decode_page_slot_from_cursor_with,
    decode_page_slot_with, expand_normalized_description,
};
use crate::metadata::page_slot_codec::{
    append_pre_decomposed_description, append_resolved_description, encode_page_slot_parts,
    parse_pre_decomposed_all,
};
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
    let push_rep = |acc: &str, text: &str, buf: &mut String| {
        if let Some((prefix, suffix)) = text.split_once(REP_ID_EXACT_SENTINEL_STR) {
            buf.push_str(prefix);
            if !prefix.ends_with("RepID=") {
                buf.push_str(" RepID=");
            }
            buf.push_str(acc);
            buf.push_str(suffix);
        } else if let Some((prefix, suffix)) = text.split_once(REP_ID_STRIPPED_SENTINEL_STR) {
            buf.push_str(prefix);
            if !prefix.ends_with("RepID=") {
                buf.push_str(" RepID=");
            }
            let stripped = acc
                .strip_prefix("UniRef100_")
                .or_else(|| acc.strip_prefix("UniRef90_"))
                .or_else(|| acc.strip_prefix("UniRef50_"))
                .unwrap_or(acc);
            buf.push_str(stripped);
            buf.push_str(suffix);
        } else {
            buf.push_str(text);
        }
    };
    if let Some((prefix, suffix)) = raw_desc.split_once(TAX_N1_ORGANISM_SENTINEL_STR)
        && let Some((tid, org_name)) = tax_id_and_org
    {
        out.reserve(raw_desc.len() + org_name.len() + accession.len() + 32);
        out.push_str(prefix);
        out.push_str(" n=1 Tax=");
        out.push_str(org_name);
        out.push_str(" TaxID=");
        let _ = core::fmt::Write::write_fmt(out, format_args!("{}", tid.get()));
        push_rep(accession, suffix, out);
        return;
    }
    if let Some((prefix, suffix)) = raw_desc.split_once(TAX_ORGANISM_SENTINEL_STR)
        && let Some((tid, org_name)) = tax_id_and_org
    {
        out.reserve(raw_desc.len() + org_name.len() + accession.len() + 24);
        out.push_str(prefix);
        out.push_str(org_name);
        out.push_str(" TaxID=");
        let _ = core::fmt::Write::write_fmt(out, format_args!("{}", tid.get()));
        push_rep(accession, suffix, out);
        return;
    }
    if raw_desc
        .as_bytes()
        .iter()
        .any(|&b| b == REP_ID_EXACT_SENTINEL_BYTE || b == REP_ID_STRIPPED_SENTINEL_BYTE)
    {
        out.reserve(raw_desc.len() + accession.len() + 8);
        push_rep(accession, raw_desc, out);
        return;
    }
    out.push_str(raw_desc);
}

/// Number of 128-sequence header pages queued before parallel compression and sink flush (`64` pages = `8,192` sequences).
const PARALLEL_PAGE_BATCH_LIMIT: usize = 64;

/// Pre-resolved sequence header input for Phase B parallel 128-sequence `PageSlot` formatting.
#[derive(Copy, Clone, Debug)]
pub struct ResolvedPageSlotInput<'a> {
    pub accession: &'a str,
    pub description: &'a str,
    pub desc_meta: PreDecomposedDescMeta,
    pub tax_canonical_match: bool,
}

/// Borrowed pre-decomposed sequence header input for single-sequence header page pushes.
#[derive(Copy, Clone, Debug)]
pub struct PreDecomposedHeaderInput<'a> {
    pub accession: &'a str,
    pub meta: &'a PreDecomposedMemberMeta,
    pub description: &'a str,
    pub tax_id: Option<TaxId>,
}

/// Closed 2-bit domain enum for common `UniRef` accession prefixes.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PagePrefixKind {
    None = 0,
    UniRef100 = 1,
    UniRef90 = 2,
    UniRef50 = 3,
}

impl PagePrefixKind {
    #[inline]
    #[must_use]
    pub fn split_prefix(acc: &str) -> (Self, &str) {
        if let Some(rest) = acc.strip_prefix("UniRef100_") {
            (Self::UniRef100, rest)
        } else if let Some(rest) = acc.strip_prefix("UniRef90_") {
            (Self::UniRef90, rest)
        } else if let Some(rest) = acc.strip_prefix("UniRef50_") {
            (Self::UniRef50, rest)
        } else {
            (Self::None, acc)
        }
    }

    #[inline]
    pub(super) const fn from_u8(bits: u8) -> Self {
        match bits & 0x03 {
            1 => Self::UniRef100,
            2 => Self::UniRef90,
            3 => Self::UniRef50,
            _ => Self::None,
        }
    }
}

/// Pre-parsed taxonomy organism span inside a member description.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PreDecomposedTaxSpan {
    None,
    TaxIdMatch {
        prefix_end: u16,
        org_start: u16,
        org_end: u16,
        id_end: u16,
        tax_sentinel: u8,
    },
    SwissProtOs {
        org_start: u16,
        org_end: u16,
    },
}

/// Pre-parsed `RepID=` sentinel match inside a member description.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PreDecomposedRepId {
    pub copy_end: u16,
    pub after_rep_end: u16,
    pub rep_sentinel: u8,
}

/// Pre-decomposed description normalization state computed on Rayon worker threads.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PreDecomposedDescMeta {
    Empty,
    Verbatim,
    Fallback,
    Parsed {
        tax_span: PreDecomposedTaxSpan,
        rep_match: Option<PreDecomposedRepId>,
    },
}

/// Pre-decomposed member accession and description metadata computed in parallel on Rayon workers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PreDecomposedMemberMeta {
    pub prefix_kind: PagePrefixKind,
    pub stem_start: u16,
    pub stem_end: u16,
    pub species_start: u16,
    pub species_end: u16,
    pub species_mnemonic: Option<SpeciesMnemonic>,
    pub range: Option<AccessionRange>,
    pub desc: PreDecomposedDescMeta,
    pub pe: ProteinExistence,
    pub reviewed: bool,
    pub gene_symbol: Option<GeneSymbol>,
    pub locations: SubcellularLocationSet,
    pub ec: Option<EcNumber>,
}

impl PreDecomposedMemberMeta {
    /// Fixed binary wire size (`64` bytes, 1 cache line) inside a Pass 2 `UnifiedSpoolRecord`.
    pub const WIRE_BYTES: usize = 64;

    /// Pre-parses `accession` (without description context; falls back to on-demand description parsing).
    #[must_use]
    pub fn from_accession(accession: &str) -> Self {
        Self::from_member_inner(
            accession,
            "",
            PreDecomposedDescMeta::Fallback,
            ProteinExistence::Unknown,
            GeneSymbol::extract_from_header(accession, ""),
            false,
            None,
        )
        .0
    }

    /// Pre-parses both `accession` and `description` on a Rayon worker thread so the main-thread
    /// `flush_pending_clusters` loop performs zero substring searches or integer parses.
    #[must_use]
    pub fn from_member(accession: &str, description: &str, tax_id: Option<TaxId>) -> Self {
        Self::from_member_with_resolved_tax(accession, description, tax_id).0
    }

    /// Pre-parses `accession` and `description` and resolves `tax_id` (falling back to the global
    /// `UniProtReferenceTable` entry or species mnemonic in a single lookup) on a worker thread.
    #[must_use]
    pub fn from_member_with_resolved_tax(
        accession: &str,
        description: &str,
        tax_id: Option<TaxId>,
    ) -> (Self, Option<TaxId>) {
        let (desc, pe, gene_symbol, uniref_cluster_reviewed) =
            parse_pre_decomposed_all(accession, description, tax_id);
        Self::from_member_inner(
            accession,
            description,
            desc,
            pe,
            gene_symbol,
            uniref_cluster_reviewed,
            tax_id,
        )
    }

    fn from_member_inner(
        accession: &str,
        description: &str,
        desc: PreDecomposedDescMeta,
        mut pe: ProteinExistence,
        mut gene_symbol: Option<GeneSymbol>,
        uniref_cluster_reviewed: bool,
        mut resolved_tax_id: Option<TaxId>,
    ) -> (Self, Option<TaxId>) {
        let (prefix_kind, rest) = PagePrefixKind::split_prefix(accession);
        let mut reviewed = rest.starts_with("sp|")
            || (accession
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_whitespace)
                && ProteinExistence::is_reviewed_accession(accession))
            || (uniref_cluster_reviewed && !matches!(prefix_kind, PagePrefixKind::None));
        let mut locations = SubcellularLocationSet::EMPTY;
        let mut ec = EcNumber::extract_from_description(description);
        let ref_table = crate::metadata::uniprot_ref::global_uniprot_reference();
        if let Some(rt) = ref_table.as_deref()
            && let Some(rec) = rt.lookup_member(accession, description)
        {
            reviewed = true;
            if pe == ProteinExistence::Unknown && rec.pe != ProteinExistence::Unknown {
                pe = rec.pe;
            }
            if rec.gene_symbol.is_some() {
                gene_symbol = rec.gene_symbol;
            }
            if ec.is_none() {
                ec = rec.ec;
            }
            locations = rec.locations;
            if resolved_tax_id.is_none() {
                resolved_tax_id = rec.tax_id;
            }
        }
        let prefix_len = accession.len() - rest.len();
        let dec = decompose_accession(rest);
        let stem_start = u16::try_from(prefix_len).unwrap_or(0);
        let stem_end = u16::try_from(prefix_len + dec.stem.len()).unwrap_or(0);
        let (species_start, species_end, species_mnemonic) = if let Some(sp) = dec.species {
            if resolved_tax_id.is_none()
                && let Some(rt) = ref_table.as_deref()
            {
                resolved_tax_id = rt.lookup_mnemonic_tax_id(sp);
            }
            let sp_off = prefix_len + dec.stem.len() + 1;
            (
                u16::try_from(sp_off).unwrap_or(0),
                u16::try_from(sp_off + sp.len()).unwrap_or(0),
                SpeciesMnemonic::from_ascii_str(sp),
            )
        } else {
            (0, 0, None)
        };
        (
            Self {
                prefix_kind,
                stem_start,
                stem_end,
                species_start,
                species_end,
                species_mnemonic,
                range: dec.range,
                desc,
                pe,
                reviewed,
                gene_symbol,
                locations,
                ec,
            },
            resolved_tax_id,
        )
    }

    /// Serializes `self` into a 64-byte fixed-stride binary wire record.
    #[inline]
    #[must_use]
    pub fn to_wire_bytes(&self) -> [u8; Self::WIRE_BYTES] {
        let mut out = [0u8; Self::WIRE_BYTES];
        let mut flags = (self.prefix_kind as u8) & 0x03;
        if let Some(rng) = self.range {
            flags |= 0x04;
            out[12..14].copy_from_slice(&rng.start.to_le_bytes());
            out[14..16].copy_from_slice(&rng.span.to_le_bytes());
        }
        let desc_tag: u8 = match self.desc {
            PreDecomposedDescMeta::Empty => 0,
            PreDecomposedDescMeta::Verbatim => 1,
            PreDecomposedDescMeta::Fallback => 2,
            PreDecomposedDescMeta::Parsed {
                tax_span,
                rep_match,
            } => {
                match tax_span {
                    PreDecomposedTaxSpan::None => {}
                    PreDecomposedTaxSpan::TaxIdMatch {
                        prefix_end,
                        org_start,
                        org_end,
                        id_end,
                        tax_sentinel,
                    } => {
                        flags |= 1 << 5;
                        out[1] = tax_sentinel;
                        out[16..18].copy_from_slice(&prefix_end.to_le_bytes());
                        out[18..20].copy_from_slice(&org_start.to_le_bytes());
                        out[20..22].copy_from_slice(&org_end.to_le_bytes());
                        out[22..24].copy_from_slice(&id_end.to_le_bytes());
                    }
                    PreDecomposedTaxSpan::SwissProtOs { org_start, org_end } => {
                        flags |= 2 << 5;
                        out[18..20].copy_from_slice(&org_start.to_le_bytes());
                        out[20..22].copy_from_slice(&org_end.to_le_bytes());
                    }
                }
                if let Some(rep) = rep_match {
                    flags |= 0x80;
                    out[2] = rep.rep_sentinel;
                    out[24..26].copy_from_slice(&rep.copy_end.to_le_bytes());
                    out[26..28].copy_from_slice(&rep.after_rep_end.to_le_bytes());
                }
                3
            }
        };
        flags |= (desc_tag & 0x03) << 3;
        out[0] = flags;
        out[3] = (self.pe.as_u8() & 0x07) | (u8::from(self.reviewed) << 3);
        out[4..6].copy_from_slice(&self.stem_start.to_le_bytes());
        out[6..8].copy_from_slice(&self.stem_end.to_le_bytes());
        out[8..10].copy_from_slice(&self.species_start.to_le_bytes());
        out[10..12].copy_from_slice(&self.species_end.to_le_bytes());
        if let Some(sym) = self.gene_symbol {
            let gb = sym.as_bytes();
            #[expect(clippy::cast_possible_truncation, reason = "gb.len() <= 16")]
            {
                out[28] = gb.len() as u8;
            }
            out[29..29 + gb.len()].copy_from_slice(gb);
        }
        out[45..47].copy_from_slice(&self.locations.bits().to_le_bytes());
        if let Some(ec) = self.ec {
            let eb = ec.as_bytes();
            #[expect(clippy::cast_possible_truncation, reason = "eb.len() <= 16")]
            {
                out[47] = eb.len() as u8;
            }
            out[48..48 + eb.len()].copy_from_slice(eb);
        }
        out
    }

    /// Reconstructs `Self` from a 64-byte binary wire record and the borrowed `accession` slice
    /// with zero substring scanning.
    #[inline]
    #[must_use]
    pub fn from_wire_bytes(accession: &str, wire: &[u8; Self::WIRE_BYTES]) -> Self {
        let flags = wire[0];
        let prefix_kind = PagePrefixKind::from_u8(flags & 0x03);
        let has_range = (flags & 0x04) != 0;
        let desc_tag = (flags >> 3) & 0x03;
        let tax_span_tag = (flags >> 5) & 0x03;
        let has_rep_match = (flags & 0x80) != 0;
        let pe = ProteinExistence::from_u8(wire[3] & 0x07).unwrap_or(ProteinExistence::Unknown);
        let reviewed = (wire[3] & 0x08) != 0;
        let gene_len = (wire[28] as usize).min(GeneSymbol::MAX_LEN);
        let gene_symbol = if gene_len > 0 {
            core::str::from_utf8(&wire[29..29 + gene_len])
                .ok()
                .and_then(GeneSymbol::from_ascii_token)
        } else {
            None
        };
        let locations = SubcellularLocationSet::from_raw(u16::from_le_bytes([wire[45], wire[46]]));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "EcNumber::MAX_LEN == 16 <= u8::MAX"
        )]
        let ec_len = wire[47].min(EcNumber::MAX_LEN as u8);
        let mut ec_arr = [0u8; EcNumber::MAX_LEN];
        ec_arr[..ec_len as usize].copy_from_slice(&wire[48..48 + (ec_len as usize)]);
        let ec = EcNumber::from_wire_bytes(&ec_arr, ec_len);

        let stem_start = u16::from_le_bytes([wire[4], wire[5]]);
        let stem_end = u16::from_le_bytes([wire[6], wire[7]]);
        let species_start = u16::from_le_bytes([wire[8], wire[9]]);
        let species_end = u16::from_le_bytes([wire[10], wire[11]]);
        let species_mnemonic = if species_end > species_start {
            accession
                .get(species_start as usize..species_end as usize)
                .and_then(SpeciesMnemonic::from_ascii_str)
        } else {
            None
        };
        let range = if has_range {
            Some(AccessionRange {
                start: u16::from_le_bytes([wire[12], wire[13]]),
                span: u16::from_le_bytes([wire[14], wire[15]]),
            })
        } else {
            None
        };
        let desc = match desc_tag {
            0 => PreDecomposedDescMeta::Empty,
            1 => PreDecomposedDescMeta::Verbatim,
            2 => PreDecomposedDescMeta::Fallback,
            _ => {
                let tax_span = match tax_span_tag {
                    1 => PreDecomposedTaxSpan::TaxIdMatch {
                        prefix_end: u16::from_le_bytes([wire[16], wire[17]]),
                        org_start: u16::from_le_bytes([wire[18], wire[19]]),
                        org_end: u16::from_le_bytes([wire[20], wire[21]]),
                        id_end: u16::from_le_bytes([wire[22], wire[23]]),
                        tax_sentinel: wire[1],
                    },
                    2 => PreDecomposedTaxSpan::SwissProtOs {
                        org_start: u16::from_le_bytes([wire[18], wire[19]]),
                        org_end: u16::from_le_bytes([wire[20], wire[21]]),
                    },
                    _ => PreDecomposedTaxSpan::None,
                };
                let rep_match = if has_rep_match {
                    Some(PreDecomposedRepId {
                        copy_end: u16::from_le_bytes([wire[24], wire[25]]),
                        after_rep_end: u16::from_le_bytes([wire[26], wire[27]]),
                        rep_sentinel: wire[2],
                    })
                } else {
                    None
                };
                PreDecomposedDescMeta::Parsed {
                    tax_span,
                    rep_match,
                }
            }
        };
        Self {
            prefix_kind,
            stem_start,
            stem_end,
            species_start,
            species_end,
            species_mnemonic,
            range,
            desc,
            pe,
            reviewed,
            gene_symbol,
            locations,
            ec,
        }
    }

    #[inline]
    #[must_use]
    pub fn stem_bytes<'a>(&self, accession: &'a str) -> &'a [u8] {
        &accession.as_bytes()[self.stem_start as usize..self.stem_end as usize]
    }

    #[inline]
    #[must_use]
    pub fn species_str<'a>(&self, accession: &'a str) -> Option<&'a str> {
        if self.species_end > self.species_start {
            accession.get(self.species_start as usize..self.species_end as usize)
        } else {
            None
        }
    }
}

struct RawHeaderPage {
    bytes: Vec<u8>,
    non_empty: bool,
    bloom: HeaderPageTrigramBloom256,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
enum PageArenaDestination {
    #[default]
    Undecided,
    InlineSection4,
    ExternalColdPack {
        flushed_zone_base_offset: Option<u64>,
    },
}

#[inline]
fn rebase_external_page_entry(rel_entry: u64, zone_base: u64) -> anyhow::Result<u64> {
    if rel_entry == 0 {
        return Ok(0);
    }
    let rel_off = rel_entry & 0x0000_0FFF_FFFF_FFFF;
    let len_bits = rel_entry & !0x0000_0FFF_FFFF_FFFF;
    let abs_off = zone_base
        .checked_add(rel_off)
        .ok_or_else(|| anyhow::anyhow!("Header page external pack offset overflow"))?;
    if abs_off >= (1u64 << 44) {
        anyhow::bail!("Header page external pack bounds overflow (off={abs_off})");
    }
    Ok(abs_off | len_bits)
}

/// Bounded-memory spooler for 128-sequence binary-encoded header pages (`page_offsets` + `page_arena`).
pub struct HeaderPageSpooler {
    page_codec: HeaderPageCodec,
    arena_dest: PageArenaDestination,
    page_count: u32,
    leading_empty_page_count: u32,
    page_arena_byte_len: u64,
    page_offsets_mem: Vec<u64>,
    page_arena_mem: Vec<u8>,
    page_blooms_mem: Vec<HeaderPageTrigramBloom256>,
    page_offsets_spool: Option<BufTempFile>,
    page_arena_spool: Option<BufTempFile>,
    pending_page_buf: Vec<u8>,
    pending_page_bloom: HeaderPageTrigramBloom256,
    pending_page_count: usize,
    pending_page_non_empty: bool,
    has_non_empty_pages: bool,
    desc_scratch: Vec<u8>,
    queued_pages: Vec<RawHeaderPage>,
}

impl HeaderPageSpooler {
    #[must_use]
    pub fn new(page_codec: HeaderPageCodec) -> Self {
        Self {
            page_codec,
            arena_dest: PageArenaDestination::Undecided,
            page_count: 0,
            leading_empty_page_count: 0,
            page_arena_byte_len: 0,
            page_offsets_mem: Vec::new(),
            page_arena_mem: Vec::new(),
            page_blooms_mem: Vec::new(),
            page_offsets_spool: None,
            page_arena_spool: None,
            pending_page_buf: Vec::new(),
            pending_page_bloom: HeaderPageTrigramBloom256::ZERO,
            pending_page_count: 0,
            pending_page_non_empty: false,
            has_non_empty_pages: false,
            desc_scratch: Vec::new(),
            queued_pages: Vec::with_capacity(PARALLEL_PAGE_BATCH_LIMIT),
        }
    }

    #[inline]
    fn bind_arena_destination(&mut self, use_external_pack: bool) -> anyhow::Result<()> {
        match (self.arena_dest, use_external_pack) {
            (PageArenaDestination::Undecided, true) => {
                self.arena_dest = PageArenaDestination::ExternalColdPack {
                    flushed_zone_base_offset: None,
                };
                Ok(())
            }
            (PageArenaDestination::Undecided, false) => {
                self.arena_dest = PageArenaDestination::InlineSection4;
                Ok(())
            }
            (
                PageArenaDestination::ExternalColdPack {
                    flushed_zone_base_offset: None,
                },
                true,
            )
            | (PageArenaDestination::InlineSection4, false) => Ok(()),
            (
                PageArenaDestination::ExternalColdPack {
                    flushed_zone_base_offset: Some(_),
                },
                true,
            ) => {
                anyhow::bail!(
                    "HeaderPageSpooler invariant violation: external cold pack zone already flushed"
                )
            }
            (PageArenaDestination::InlineSection4, true)
            | (PageArenaDestination::ExternalColdPack { .. }, false) => {
                anyhow::bail!(
                    "HeaderPageSpooler invariant violation (no mixed page sink): mixed non-pack (page_arena_byte_len={}) and cold_pack page flushes",
                    self.page_arena_byte_len
                )
            }
        }
    }

    pub const fn set_page_codec(&mut self, codec: HeaderPageCodec) {
        self.page_codec = codec;
    }

    /// Appends a sequence's `(accession, description)` into the active 128-sequence binary page buffer.
    pub fn push_sequence_header<S: std::hash::BuildHasher>(
        &mut self,
        accession: &str,
        description: &str,
        tax_id: Option<TaxId>,
        _species_id: Option<NonZeroU16>,
        tax_organisms: &mut HashMap<u32, String, S>,
        spool_dir: Option<&Path>,
    ) -> anyhow::Result<()> {
        let meta = PreDecomposedMemberMeta::from_member(accession, description, tax_id);
        self.push_pre_decomposed_header(
            PreDecomposedHeaderInput {
                accession,
                meta: &meta,
                description,
                tax_id,
            },
            tax_organisms,
            spool_dir,
        )
    }

    /// Appends a pre-decomposed sequence's header into the active 128-sequence binary page buffer.
    pub fn push_pre_decomposed_header<S: std::hash::BuildHasher>(
        &mut self,
        input: PreDecomposedHeaderInput<'_>,
        tax_organisms: &mut HashMap<u32, String, S>,
        spool_dir: Option<&Path>,
    ) -> anyhow::Result<()> {
        self.push_pre_decomposed_header_with_pack(input, tax_organisms, spool_dir, None)
    }

    /// Appends a pre-decomposed sequence's header into the active 128-sequence binary page buffer,
    /// staging full page batches for `cold_pack` when `Some`.
    pub fn push_pre_decomposed_header_with_pack<S: std::hash::BuildHasher>(
        &mut self,
        input: PreDecomposedHeaderInput<'_>,
        tax_organisms: &mut HashMap<u32, String, S>,
        spool_dir: Option<&Path>,
        cold_pack: Option<&ColdPackSink>,
    ) -> anyhow::Result<()> {
        let is_external = cold_pack.is_some();
        if input.description.is_empty() && !self.pending_page_non_empty {
            self.pending_page_count += 1;
            if self.pending_page_count == MetadataIndex::SEQS_PER_HEADER_PAGE {
                self.seal_current_page_with_pack(spool_dir, is_external)?;
            }
            return Ok(());
        }
        if !self.pending_page_non_empty {
            self.pending_page_buf.resize(self.pending_page_count, 0u8);
            self.pending_page_non_empty = true;
        }
        self.desc_scratch.clear();
        if !input.description.is_empty() {
            self.pending_page_bloom
                .insert_ascii_bytes(input.description.as_bytes());
            append_pre_decomposed_description(
                input.accession,
                input.description,
                input.tax_id,
                input.meta.desc,
                tax_organisms,
                &mut self.desc_scratch,
            );
        }
        encode_page_slot_parts(&self.desc_scratch, &mut self.pending_page_buf);
        self.pending_page_count += 1;

        if self.pending_page_count == MetadataIndex::SEQS_PER_HEADER_PAGE {
            self.seal_current_page_with_pack(spool_dir, is_external)?;
        }
        Ok(())
    }

    #[inline]
    fn append_resolved_slot(&mut self, slot: &ResolvedPageSlotInput<'_>) {
        if slot.description.is_empty() && !self.pending_page_non_empty {
            self.pending_page_count += 1;
            return;
        }
        if !self.pending_page_non_empty {
            self.pending_page_buf.resize(self.pending_page_count, 0u8);
            self.pending_page_non_empty = true;
        }
        self.desc_scratch.clear();
        if !slot.description.is_empty() {
            self.pending_page_bloom
                .insert_ascii_bytes(slot.description.as_bytes());
            append_resolved_description(
                slot.accession,
                slot.description,
                slot.desc_meta,
                slot.tax_canonical_match,
                &mut self.desc_scratch,
            );
        }
        encode_page_slot_parts(&self.desc_scratch, &mut self.pending_page_buf);
        self.pending_page_count += 1;
    }

    /// Encodes a batch of Phase-A-resolved sequence headers, formatting all
    /// complete 128-sequence pages in parallel across Rayon worker threads while preserving
    /// exact `SeqId` page boundary alignment.
    pub fn push_resolved_batch(
        &mut self,
        inputs: &[ResolvedPageSlotInput<'_>],
        spool_dir: Option<&Path>,
    ) -> anyhow::Result<()> {
        self.push_resolved_batch_with_pack(inputs, spool_dir, None)
    }

    /// Encodes a batch of Phase-A-resolved sequence headers, staging
    /// compressed 128-sequence header pages for `cold_pack` when `Some`.
    pub fn push_resolved_batch_with_pack(
        &mut self,
        inputs: &[ResolvedPageSlotInput<'_>],
        spool_dir: Option<&Path>,
        cold_pack: Option<&ColdPackSink>,
    ) -> anyhow::Result<()> {
        let is_external = cold_pack.is_some();
        if inputs.is_empty() {
            return Ok(());
        }
        if !self.pending_page_non_empty
            && !self.has_non_empty_pages
            && self.queued_pages.is_empty()
            && inputs.iter().all(|slot| slot.description.is_empty())
        {
            if is_external {
                self.bind_arena_destination(true)?;
            }
            let total_slots = self.pending_page_count + inputs.len();
            let full_pages = u32::try_from(total_slots / MetadataIndex::SEQS_PER_HEADER_PAGE)?;
            self.pending_page_count = total_slots % MetadataIndex::SEQS_PER_HEADER_PAGE;
            self.leading_empty_page_count =
                self.leading_empty_page_count
                    .checked_add(full_pages)
                    .ok_or_else(|| anyhow::anyhow!("Header page count overflow"))?;
            self.page_count = self
                .page_count
                .checked_add(full_pages)
                .ok_or_else(|| anyhow::anyhow!("Header page count overflow"))?;
            return Ok(());
        }
        let mut cursor = 0usize;
        if self.pending_page_count > 0 {
            let needed = MetadataIndex::SEQS_PER_HEADER_PAGE - self.pending_page_count;
            let take = needed.min(inputs.len());
            for slot in &inputs[..take] {
                self.append_resolved_slot(slot);
            }
            if self.pending_page_count == MetadataIndex::SEQS_PER_HEADER_PAGE {
                self.seal_current_page_with_pack(spool_dir, is_external)?;
            }
            cursor += take;
        }

        let rem = &inputs[cursor..];
        let full_pages_count = rem.len() / MetadataIndex::SEQS_PER_HEADER_PAGE;
        let full_seqs_len = full_pages_count * MetadataIndex::SEQS_PER_HEADER_PAGE;
        if full_pages_count > 0 {
            if !self.queued_pages.is_empty() {
                self.flush_queued_pages_with_pack(spool_dir, is_external)?;
            }
            let codec = self.page_codec;
            let wave_limit = crate::config::PvaultResourceConfig::global()
                .ingest
                .header_page_wave_limit();
            let wave_seqs = wave_limit * MetadataIndex::SEQS_PER_HEADER_PAGE;
            let full_slice = &rem[..full_seqs_len];
            for wave_slice in full_slice.chunks(wave_seqs) {
                let wave_pages = wave_slice.len() / MetadataIndex::SEQS_PER_HEADER_PAGE;
                let compressed_batch: Vec<(Option<Vec<u8>>, HeaderPageTrigramBloom256)> =
                    if wave_pages == 1 {
                        vec![Self::format_and_compress_full_page(wave_slice, codec)?]
                    } else {
                        wave_slice
                            .par_chunks_exact(MetadataIndex::SEQS_PER_HEADER_PAGE)
                            .map(|page_slots| {
                                Self::format_and_compress_full_page(page_slots, codec)
                            })
                            .collect::<anyhow::Result<
                                Vec<(Option<Vec<u8>>, HeaderPageTrigramBloom256)>,
                            >>()?
                    };
                self.write_compressed_page_batch_with_pack(
                    compressed_batch,
                    spool_dir,
                    is_external,
                )?;
            }
        }

        for slot in &rem[full_seqs_len..] {
            self.append_resolved_slot(slot);
            if self.pending_page_count == MetadataIndex::SEQS_PER_HEADER_PAGE {
                self.seal_current_page_with_pack(spool_dir, is_external)?;
            }
        }
        Ok(())
    }

    fn format_and_compress_full_page(
        page_slots: &[ResolvedPageSlotInput<'_>],
        codec: HeaderPageCodec,
    ) -> anyhow::Result<(Option<Vec<u8>>, HeaderPageTrigramBloom256)> {
        if page_slots.iter().all(|slot| slot.description.is_empty()) {
            return Ok((None, HeaderPageTrigramBloom256::ZERO));
        }
        let mut page_buf = Vec::with_capacity(4096);
        let mut desc_scratch = Vec::with_capacity(256);
        Self::format_and_compress_full_page_with_scratch(
            page_slots,
            codec,
            &mut page_buf,
            &mut desc_scratch,
        )
    }

    fn format_and_compress_full_page_with_scratch(
        page_slots: &[ResolvedPageSlotInput<'_>],
        codec: HeaderPageCodec,
        page_buf: &mut Vec<u8>,
        desc_scratch: &mut Vec<u8>,
    ) -> anyhow::Result<(Option<Vec<u8>>, HeaderPageTrigramBloom256)> {
        if page_slots.iter().all(|slot| slot.description.is_empty()) {
            return Ok((None, HeaderPageTrigramBloom256::ZERO));
        }
        page_buf.clear();
        let mut non_empty = false;
        let mut bloom = HeaderPageTrigramBloom256::ZERO;
        for slot in page_slots {
            if !slot.description.is_empty() {
                non_empty = true;
                bloom.insert_ascii_bytes(slot.description.as_bytes());
            }
            desc_scratch.clear();
            if !slot.description.is_empty() {
                append_resolved_description(
                    slot.accession,
                    slot.description,
                    slot.desc_meta,
                    slot.tax_canonical_match,
                    desc_scratch,
                );
            }
            encode_page_slot_parts(desc_scratch, page_buf);
        }
        if non_empty {
            Ok((Some(codec.compress(page_buf)?), bloom))
        } else {
            Ok((None, HeaderPageTrigramBloom256::ZERO))
        }
    }

    fn seal_current_page_with_pack(
        &mut self,
        spool_dir: Option<&Path>,
        is_external: bool,
    ) -> anyhow::Result<()> {
        if self.pending_page_count == 0 {
            return Ok(());
        }
        if !self.pending_page_non_empty && !self.has_non_empty_pages && self.queued_pages.is_empty()
        {
            if is_external {
                self.bind_arena_destination(true)?;
            }
            self.pending_page_count = 0;
            self.pending_page_bloom = HeaderPageTrigramBloom256::ZERO;
            self.leading_empty_page_count = self
                .leading_empty_page_count
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("Header page count overflow"))?;
            self.page_count = self
                .page_count
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("Header page count overflow"))?;
            return Ok(());
        }
        let non_empty = self.pending_page_non_empty;
        let bytes = if non_empty {
            std::mem::replace(&mut self.pending_page_buf, Vec::with_capacity(4096))
        } else {
            self.pending_page_buf.clear();
            Vec::new()
        };
        let bloom = std::mem::replace(
            &mut self.pending_page_bloom,
            HeaderPageTrigramBloom256::ZERO,
        );
        self.pending_page_count = 0;
        self.pending_page_non_empty = false;

        self.queued_pages.push(RawHeaderPage {
            bytes,
            non_empty,
            bloom,
        });
        if self.queued_pages.len() >= PARALLEL_PAGE_BATCH_LIMIT {
            self.flush_queued_pages_with_pack(spool_dir, is_external)?;
        }
        Ok(())
    }

    /// Compresses all queued 128-sequence pages in parallel across Rayon worker threads
    /// and writes their `u64` `page_offsets` and compressed payloads in order.
    pub fn flush_queued_pages(&mut self, spool_dir: Option<&Path>) -> anyhow::Result<()> {
        self.flush_queued_pages_with_pack(spool_dir, false)
    }

    fn flush_queued_pages_with_pack(
        &mut self,
        spool_dir: Option<&Path>,
        is_external: bool,
    ) -> anyhow::Result<()> {
        if self.queued_pages.is_empty() {
            return Ok(());
        }
        let codec = self.page_codec;
        let pages = std::mem::take(&mut self.queued_pages);
        let compressed_batch: Vec<(Option<Vec<u8>>, HeaderPageTrigramBloom256)> = if pages.len()
            == 1
        {
            pages
                .iter()
                .map(|page| {
                    if page.non_empty {
                        Ok((Some(codec.compress(&page.bytes)?), page.bloom))
                    } else {
                        Ok((None, HeaderPageTrigramBloom256::ZERO))
                    }
                })
                .collect::<anyhow::Result<Vec<(Option<Vec<u8>>, HeaderPageTrigramBloom256)>>>()?
        } else {
            pages
                .par_iter()
                .map(|page| {
                    if page.non_empty {
                        Ok((Some(codec.compress(&page.bytes)?), page.bloom))
                    } else {
                        Ok((None, HeaderPageTrigramBloom256::ZERO))
                    }
                })
                .collect::<anyhow::Result<Vec<(Option<Vec<u8>>, HeaderPageTrigramBloom256)>>>()?
        };
        self.write_compressed_page_batch_with_pack(compressed_batch, spool_dir, is_external)
    }

    fn backfill_leading_empty_pages(&mut self) -> anyhow::Result<()> {
        if self.leading_empty_page_count == 0 {
            return Ok(());
        }
        let empty_pages = self.leading_empty_page_count;
        self.leading_empty_page_count = 0;
        self.page_blooms_mem.resize(
            self.page_blooms_mem.len() + empty_pages as usize,
            HeaderPageTrigramBloom256::ZERO,
        );
        if let Some(d_spool) = &mut self.page_offsets_spool {
            const ZERO_CHUNK: [u8; 4096] = [0u8; 4096];
            let mut rem_bytes = u64::from(empty_pages) * 8;
            while rem_bytes > 0 {
                let step = usize::try_from(rem_bytes.min(ZERO_CHUNK.len() as u64))
                    .unwrap_or(ZERO_CHUNK.len());
                d_spool.writer.write_all(&ZERO_CHUNK[..step])?;
                rem_bytes -= step as u64;
            }
        } else {
            self.page_offsets_mem
                .resize(self.page_offsets_mem.len() + empty_pages as usize, 0u64);
        }
        Ok(())
    }

    fn ensure_spools_initialized(&mut self, spool_dir: Option<&Path>) -> anyhow::Result<()> {
        if let Some(dir) = spool_dir
            && self.page_offsets_spool.is_none()
        {
            let mut d_spool = BufTempFile::create(dir)?;
            if !self.page_offsets_mem.is_empty() {
                d_spool
                    .writer
                    .write_all(bytemuck::cast_slice(&self.page_offsets_mem))?;
                self.page_offsets_mem = Vec::new();
            }
            self.page_offsets_spool = Some(d_spool);
            let mut a_spool = BufTempFile::create(dir)?;
            if !self.page_arena_mem.is_empty() {
                a_spool.writer.write_all(&self.page_arena_mem)?;
                self.page_arena_mem = Vec::new();
            }
            self.page_arena_spool = Some(a_spool);
        }
        Ok(())
    }

    fn write_compressed_page_batch_with_pack(
        &mut self,
        compressed_batch: Vec<(Option<Vec<u8>>, HeaderPageTrigramBloom256)>,
        spool_dir: Option<&Path>,
        is_external: bool,
    ) -> anyhow::Result<()> {
        self.bind_arena_destination(is_external)?;

        if !self.has_non_empty_pages && compressed_batch.iter().all(|(c, _)| c.is_none()) {
            let batch_pages = u32::try_from(compressed_batch.len())?;
            self.leading_empty_page_count = self
                .leading_empty_page_count
                .checked_add(batch_pages)
                .ok_or_else(|| anyhow::anyhow!("Header page count overflow"))?;
            self.page_count = self
                .page_count
                .checked_add(batch_pages)
                .ok_or_else(|| anyhow::anyhow!("Header page count overflow"))?;
            return Ok(());
        }

        self.ensure_spools_initialized(spool_dir)?;
        self.backfill_leading_empty_pages()?;

        for (comp_opt, bloom) in compressed_batch {
            self.page_blooms_mem.push(bloom);
            let rel_off = self.page_arena_byte_len;
            let entry: u64 = if let Some(ref comp) = comp_opt {
                self.has_non_empty_pages = true;
                let byte_len = u32::try_from(comp.len())?;
                if is_external && (rel_off >= (1u64 << 44) || byte_len >= (1u32 << 20)) {
                    anyhow::bail!(
                        "Header page external pack bounds overflow (off={rel_off}, len={byte_len})"
                    );
                }
                self.page_arena_byte_len = self
                    .page_arena_byte_len
                    .checked_add(u64::from(byte_len))
                    .ok_or_else(|| anyhow::anyhow!("Header page_arena overflow"))?;
                if is_external {
                    (rel_off & 0x0000_0FFF_FFFF_FFFF) | (u64::from(byte_len) << 44)
                } else {
                    rel_off
                }
            } else if is_external {
                0
            } else {
                rel_off
            };
            self.page_count += 1;

            if let Some(d_spool) = &mut self.page_offsets_spool {
                d_spool.writer.write_all(&entry.to_le_bytes())?;
                if let (Some(a_spool), Some(comp)) = (&mut self.page_arena_spool, comp_opt) {
                    a_spool.writer.write_all(&comp)?;
                }
            } else {
                self.page_offsets_mem.push(entry);
                if let Some(comp) = comp_opt {
                    self.page_arena_mem.extend_from_slice(&comp);
                }
            }
        }
        Ok(())
    }

    fn flush_staged_zone_to_cold_pack(
        &mut self,
        spool_dir: Option<&Path>,
        cold_pack: &mut ColdPackSink,
    ) -> anyhow::Result<()> {
        if let PageArenaDestination::ExternalColdPack {
            flushed_zone_base_offset: Some(_),
        } = self.arena_dest
        {
            return Ok(());
        }
        let zone_base = if !self.has_non_empty_pages || self.page_arena_byte_len == 0 {
            self.page_arena_spool = None;
            self.page_arena_mem.clear();
            self.page_arena_byte_len = 0;
            cold_pack.current_offset()
        } else if let Some(a_spool) = self.page_arena_spool.take() {
            let mut reader = a_spool.into_reader()?;
            let base = cold_pack.append_reader(&mut reader, self.page_arena_byte_len, spool_dir)?;
            self.page_arena_byte_len = 0;
            base
        } else {
            let mut slice_reader = std::io::Cursor::new(std::mem::take(&mut self.page_arena_mem));
            let base =
                cold_pack.append_reader(&mut slice_reader, self.page_arena_byte_len, spool_dir)?;
            self.page_arena_byte_len = 0;
            base
        };
        self.arena_dest = PageArenaDestination::ExternalColdPack {
            flushed_zone_base_offset: Some(zone_base),
        };
        Ok(())
    }

    /// Seals any partial trailing 128-sequence page and flushes all staged header pages into Zone 2
    /// of `cold_pack` (`INV-PVPACK-PLANAR-SOA`) so Section 4 finalization can execute concurrently
    /// without holding `&mut ColdPackSink`.
    pub fn seal_and_flush_to_cold_pack(
        &mut self,
        spool_dir: Option<&Path>,
        cold_pack: &mut ColdPackSink,
    ) -> anyhow::Result<()> {
        self.bind_arena_destination(true)?;
        self.seal_current_page_with_pack(spool_dir, true)?;
        self.flush_queued_pages_with_pack(spool_dir, true)?;
        self.flush_staged_zone_to_cold_pack(spool_dir, cold_pack)
    }

    fn write_rebased_external_page_dir_into<W: Write>(
        &mut self,
        zone_base: u64,
        out: &mut W,
    ) -> anyhow::Result<()> {
        if let Some(d_spool) = self.page_offsets_spool.take() {
            let mut reader = d_spool.into_reader()?;
            write_u32_io(out, self.page_count)?;
            let mut raw_buf = [0u8; 4096];
            let mut rem_entries = self.page_count as usize;
            while rem_entries > 0 {
                let batch_entries = rem_entries.min(raw_buf.len() / 8);
                let byte_slice = &mut raw_buf[..batch_entries * 8];
                reader.read_exact(byte_slice)?;
                for chunk in byte_slice.as_chunks_mut::<8>().0 {
                    let rel = u64::from_le_bytes(*chunk);
                    let abs = rebase_external_page_entry(rel, zone_base)?;
                    *chunk = abs.to_le_bytes();
                }
                out.write_all(byte_slice)?;
                rem_entries -= batch_entries;
            }
        } else {
            for entry in &mut self.page_offsets_mem {
                *entry = rebase_external_page_entry(*entry, zone_base)?;
            }
            write_pod_slice_io(out, &self.page_offsets_mem)?;
        }
        write_u64_io(out, 0u64)?;
        write_pod_slice_io(out, &self.page_blooms_mem)
    }

    /// Finalizes any partial trailing page, compresses all remaining queued pages, and writes
    /// `page_offsets: [u64; page_count + 1]` + `page_arena` into `out`.
    pub fn finish_into<W: Write>(
        self,
        spool_dir: Option<&Path>,
        out: &mut W,
    ) -> anyhow::Result<()> {
        self.finish_into_with_pack(spool_dir, None, out)
    }

    /// Finalizes any partial trailing page and writes `page_dir` + `page_arena` into `out`.
    /// When `cold_pack` is `Some` (or `seal_and_flush_to_cold_pack` was called), writes
    /// self-describing `[u64; page_count]` entries and `page_arena_byte_len = 0`.
    pub fn finish_into_with_pack<W: Write>(
        mut self,
        spool_dir: Option<&Path>,
        cold_pack: Option<&mut ColdPackSink>,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let is_external = cold_pack.is_some();
        if is_external {
            self.bind_arena_destination(true)?;
        }
        if self.pending_page_count > 0 || !self.queued_pages.is_empty() {
            self.seal_current_page_with_pack(spool_dir, is_external)?;
            self.flush_queued_pages_with_pack(spool_dir, is_external)?;
        }
        if let Some(pack) = cold_pack {
            self.flush_staged_zone_to_cold_pack(spool_dir, pack)?;
        }

        // Phase 2 (`INV-P2-PROSE-DESC`): When zero non-empty prose descriptions exist in the vault
        // (e.g., `pfam_a_seed`, `pfam_a_rp15`, `pfam_a_rp35`, `pfam_a`), elide `page_offsets` entirely (`0` pages, `0 B`)!
        if !self.has_non_empty_pages {
            self.page_offsets_spool = None;
            self.page_arena_spool = None;
            self.page_offsets_mem.clear();
            self.page_arena_mem.clear();
            self.page_blooms_mem.clear();
            write_u32_io(out, 0u32)?;
            write_u64_io(out, 0u64)?;
            write_u32_io(out, 0u32)?;
            return Ok(());
        }

        if let PageArenaDestination::ExternalColdPack {
            flushed_zone_base_offset,
        } = self.arena_dest
        {
            anyhow::ensure!(
                self.page_arena_byte_len == 0
                    && self.page_arena_mem.is_empty()
                    && self.page_arena_spool.is_none(),
                "HeaderPageSpooler invariant violation (no mixed page sink): mixed non-pack (page_arena_byte_len={}) and cold_pack page flushes",
                self.page_arena_byte_len
            );
            let zone_base = flushed_zone_base_offset.ok_or_else(|| {
                anyhow::anyhow!(
                    "HeaderPageSpooler external cold pack zone was not flushed before finish"
                )
            })?;
            return self.write_rebased_external_page_dir_into(zone_base, out);
        }

        let offsets_count = self
            .page_count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Header page_offsets count overflow"))?;

        if let Some(mut d_spool) = self.page_offsets_spool.take() {
            d_spool
                .writer
                .write_all(&self.page_arena_byte_len.to_le_bytes())?;
            let mut reader = d_spool.into_reader()?;
            write_u32_io(out, offsets_count)?;
            std::io::copy(&mut reader, out)?;
        } else {
            self.page_offsets_mem.push(self.page_arena_byte_len);
            write_pod_slice_io(out, &self.page_offsets_mem)?;
        }

        if let Some(a_spool) = self.page_arena_spool.take() {
            let mut reader = a_spool.into_reader()?;
            write_u64_io(out, self.page_arena_byte_len)?;
            std::io::copy(&mut reader, out)?;
        } else {
            write_byte_slice_u64_io(out, &self.page_arena_mem)?;
        }
        write_pod_slice_io(out, &self.page_blooms_mem)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pre_decomposed_uniref_cluster_header_gene_and_reviewed() {
        let curated = PreDecomposedMemberMeta::from_member(
            "UniRef100_Q9ZV48",
            "TPS11_ARATH Cluster: Probable alpha,alpha-trehalose-phosphate synthase [UDP-forming] 11",
            TaxId::new(3702),
        );
        assert_eq!(
            curated.gene_symbol.as_ref().map(GeneSymbol::as_str),
            Some("TPS11")
        );
        assert!(curated.reviewed);
        let wire = curated.to_wire_bytes();
        let roundtrip = PreDecomposedMemberMeta::from_wire_bytes("UniRef100_Q9ZV48", &wire);
        assert_eq!(roundtrip, curated);

        let unreviewed = PreDecomposedMemberMeta::from_member(
            "UniRef100_Q0WMH3",
            "Q0WMH3_ARATH Cluster: 60S ribosomal protein L13a (Fragment)",
            TaxId::new(3702),
        );
        assert_eq!(unreviewed.gene_symbol, None);
        assert!(!unreviewed.reviewed);

        let stockholm_repid = PreDecomposedMemberMeta::from_member(
            "UniRef100_P24941",
            "Cluster: Cyclin-dependent kinase 2 n=5 Tax=Homo sapiens TaxID=9606 RepID=CDK2_HUMAN PE=3",
            TaxId::new(9606),
        );
        assert_eq!(
            stockholm_repid.gene_symbol.as_ref().map(GeneSymbol::as_str),
            Some("CDK2")
        );
        assert!(!stockholm_repid.reviewed);
    }
}
