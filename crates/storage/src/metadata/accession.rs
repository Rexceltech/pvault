//! Front-Coded Accession Decomposition & Bucket Entry Codec (`pvault_storage::metadata::accession`).
//!
//! Decomposes `<STEM>[_<SPECIES>][/<START>-<END>]` identifiers losslessly into front-coded stems,
//! a compact `u16` species mnemonic dictionary, binary `AccessionRange { start, span }` coordinates,
//! and `u24`/`u32` `SeqId`s (with 100% lossless fallback for arbitrary string IDs).

use std::collections::HashMap;
use std::num::NonZeroU16;

/// Maximum number of distinct species mnemonics interned into `species_dict` (`1..=32,767`,
/// fitting in both a 1-or-2-byte `PageSlot` varint and a `u16` accession bucket slot).
pub const MAX_INTERNED_SPECIES: usize = 32_767;

/// Stack-inline (`9-byte` `Copy`) representation of a `1..=8` byte uppercase ASCII species mnemonic
/// (e.g. `"HUMAN"`, `"ECOLI"`, `"9BACT"`), eliminating heap `String` allocations in `species_set`
/// and `species_dict`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SpeciesMnemonic {
    bytes: [u8; 8],
    len: u8,
}

impl std::hash::Hash for SpeciesMnemonic {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // `bytes[len..8]` is guaranteed zero-padded on construction (`from_ascii_bytes`),
        // so `u64::from_ne_bytes(self.bytes)` uniquely identifies every `1..=8` byte non-NUL ASCII mnemonic.
        state.write_u64(u64::from_ne_bytes(self.bytes));
    }
}

/// Fast 64-bit `SplitMix64` mixer for [`SpeciesMnemonic`] keys (`species_map`).
#[derive(Default, Clone, Copy)]
pub struct SpeciesHasher(u64);

impl std::hash::Hasher for SpeciesHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .wrapping_mul(0x517c_c1b7_2722_0a95)
                .wrapping_add(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

/// Zero-overhead `BuildHasher` for `HashMap<SpeciesMnemonic, NonZeroU16, SpeciesBuildHasher>`.
pub type SpeciesBuildHasher = std::hash::BuildHasherDefault<SpeciesHasher>;

/// Fast `SplitMix64`-hashed map from raw NCBI `TaxId` (`u32`) to canonical organism name.
pub type TaxOrganismMap = HashMap<u32, String, SpeciesBuildHasher>;

impl SpeciesMnemonic {
    #[inline]
    #[must_use]
    pub fn from_ascii_bytes(b: &[u8]) -> Option<Self> {
        if b.is_empty() || b.len() > 8 {
            return None;
        }
        let mut bytes = [0u8; 8];
        bytes[..b.len()].copy_from_slice(b);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "b.len() is explicitly verified to be in 1..=8"
        )]
        let len = b.len() as u8;
        Some(Self { bytes, len })
    }

    #[inline]
    #[must_use]
    pub fn from_ascii_str(s: &str) -> Option<Self> {
        Self::from_ascii_bytes(s.as_bytes())
    }

    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(self.as_bytes()).unwrap_or("")
    }
}

impl Ord for SpeciesMnemonic {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

impl PartialOrd for SpeciesMnemonic {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Residue coordinate range `/<START>-<END>` decomposed from a canonical Pfam/UniProt accession.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AccessionRange {
    pub start: u16,
    pub span: u16,
}

impl AccessionRange {
    #[inline]
    #[must_use]
    pub const fn end(self) -> u16 {
        self.start.saturating_add(self.span)
    }
}

/// Lossless structural decomposition of an accession identifier.
#[derive(Copy, Clone, Debug)]
pub struct DecomposedAccession<'a> {
    pub stem: &'a [u8],
    pub species: Option<&'a str>,
    pub range: Option<AccessionRange>,
}

#[inline]
fn parse_u16_decimal_non_zero_lead(bytes: &[u8]) -> Option<u16> {
    if bytes.is_empty() || bytes.len() > 5 || bytes[0] == b'0' {
        return None;
    }
    let mut acc = 0u32;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc * 10 + u32::from(d);
    }
    u16::try_from(acc).ok()
}

/// Strips a canonical `/<START>-<END>` coordinate suffix (`1 <= start <= end <= u16::MAX`)
/// from `bytes`, returning `(base_bytes, Optional<AccessionRange>)`.
#[inline]
#[must_use]
pub fn strip_canonical_accession_range_bytes(bytes: &[u8]) -> (&[u8], Option<AccessionRange>) {
    if let Some(rel_slash) = bytes.iter().rev().position(|&b| b == b'/') {
        let slash_pos = bytes.len() - 1 - rel_slash;
        if slash_pos > 0 {
            let rng_bytes = &bytes[slash_pos + 1..];
            if let Some(dash_pos) = rng_bytes.iter().position(|&b| b == b'-')
                && let (Some(start), Some(end)) = (
                    parse_u16_decimal_non_zero_lead(&rng_bytes[..dash_pos]),
                    parse_u16_decimal_non_zero_lead(&rng_bytes[dash_pos + 1..]),
                )
                && start >= 1
                && end >= start
            {
                return (
                    &bytes[..slash_pos],
                    Some(AccessionRange {
                        start,
                        span: end - start,
                    }),
                );
            }
        }
    }
    (bytes, None)
}

/// Losslessly decomposes an accession of the form `<STEM>[_<SPECIES>][/<START>-<END>]`.
/// Any string that does not strictly match canonical formatting rules falls back to storing
/// the literal bytes in `stem` so reconstruction is a 100% byte-for-byte bijection.
#[must_use]
pub fn decompose_accession(acc: &str) -> DecomposedAccession<'_> {
    let bytes = acc.as_bytes();
    let (base_bytes, range) = strip_canonical_accession_range_bytes(bytes);
    let base = &acc[..base_bytes.len()];

    if let Some(us_pos) = base.rfind('_') {
        let sp = &base[us_pos + 1..];
        if us_pos > 0
            && !sp.is_empty()
            && sp.len() <= 8
            && sp
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            && sp.bytes().any(|b| b.is_ascii_uppercase())
        {
            return DecomposedAccession {
                stem: &bytes[..us_pos],
                species: Some(sp),
                range,
            };
        }
    }

    DecomposedAccession {
        stem: base_bytes,
        species: None,
        range,
    }
}

/// Returns the `<STEM>[_<SPECIES>]` byte slice of `acc` (stripping any canonical `/<START>-<END>`
/// coordinate suffix recognized by [`decompose_accession`]).
#[inline]
#[must_use]
pub fn accession_stem_with_species_bytes(acc: &[u8]) -> &[u8] {
    strip_canonical_accession_range_bytes(acc).0
}

/// Returns the `<STEM>[_<SPECIES>]` slice of `acc` (stripping any canonical `/<START>-<END>`
/// coordinate suffix recognized by [`decompose_accession`]).
#[inline]
#[must_use]
pub fn accession_stem_with_species_slice(acc: &str) -> &str {
    let base_len = strip_canonical_accession_range_bytes(acc.as_bytes())
        .0
        .len();
    &acc[..base_len]
}

#[inline]
fn decompose_accession_bytes(bytes: &[u8]) -> (&[u8], Option<&[u8]>, Option<AccessionRange>) {
    let (base_bytes, range) = strip_canonical_accession_range_bytes(bytes);
    if let Some(us_pos) = base_bytes.iter().rposition(|&b| b == b'_') {
        let sp = &base_bytes[us_pos + 1..];
        if us_pos > 0
            && !sp.is_empty()
            && sp.len() <= 8
            && sp
                .iter()
                .all(|&b| b.is_ascii_uppercase() || b.is_ascii_digit())
            && sp.iter().any(u8::is_ascii_uppercase)
        {
            return (&bytes[..us_pos], Some(sp), range);
        }
    }
    (base_bytes, None, range)
}

/// Encodes a single sorted accession entry from raw bytes into `buf` using front-coding against `prev_stem`,
/// $O(1)$ species dictionary lookup, compact `AccessionRange` coordinate packing,
/// and 24-bit/32-bit `SeqId`, returning the new stem slice for the next entry's LCP.
#[expect(
    clippy::cast_possible_truncation,
    reason = "LCP is clamped to <= 255, short suffix_len is < 16, and compact range span is <= 255"
)]
pub fn encode_accession_entry_bytes<'a, S: std::hash::BuildHasher>(
    acc_bytes: &'a [u8],
    seq_id_u32: u32,
    prev_stem: &[u8],
    species_map: &HashMap<SpeciesMnemonic, NonZeroU16, S>,
    use_u24_seq_id: bool,
    buf: &mut Vec<u8>,
) -> &'a [u8] {
    let (mut stem, species_bytes, range) = decompose_accession_bytes(acc_bytes);

    let sp_id: u16 = if let Some(sp) = species_bytes {
        if let Some(mnemonic) = SpeciesMnemonic::from_ascii_bytes(sp)
            && let Some(&id) = species_map.get(&mnemonic)
        {
            id.get()
        } else {
            let stem_with_sp_len = stem.len() + 1 + sp.len();
            stem = &acc_bytes[..stem_with_sp_len];
            0
        }
    } else {
        0
    };

    let lcp = prev_stem
        .iter()
        .zip(stem.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(255) as u8;
    let suffix = &stem[lcp as usize..];
    let suffix_len = suffix.len();

    let range_mode: u8 = match range {
        None => 0,
        Some(r) if r.span <= 255 => 1,
        Some(_) => 2,
    };
    let has_species = u8::from(sp_id != 0);
    let long_stem = u8::from(lcp >= 16 || suffix_len >= 16);

    let flags = range_mode | (has_species << 2) | (long_stem << 3);
    buf.push(flags);

    if long_stem == 0 {
        buf.push((lcp << 4) | (suffix_len as u8));
    } else {
        buf.push(lcp);
        let slen_u16 = u16::try_from(suffix_len).unwrap_or(u16::MAX);
        buf.extend_from_slice(&slen_u16.to_le_bytes());
    }
    buf.extend_from_slice(suffix);

    if sp_id != 0 {
        buf.extend_from_slice(&sp_id.to_le_bytes());
    }

    if let Some(r) = range {
        buf.extend_from_slice(&r.start.to_le_bytes());
        if r.span <= 255 {
            buf.push(r.span as u8);
        } else {
            buf.extend_from_slice(&r.span.to_le_bytes());
        }
    }

    if use_u24_seq_id {
        let b = seq_id_u32.to_le_bytes();
        buf.extend_from_slice(&[b[0], b[1], b[2]]);
    } else {
        buf.extend_from_slice(&seq_id_u32.to_le_bytes());
    }

    stem
}

/// Encodes a single sorted accession entry into `buf` using front-coding against `prev_stem`,
/// $O(1)$ species dictionary lookup, compact `AccessionRange` coordinate packing,
/// and 24-bit/32-bit `SeqId`, returning the new stem slice for the next entry's LCP.
#[inline]
pub fn encode_accession_entry<'a, S: std::hash::BuildHasher>(
    acc: &'a str,
    seq_id_u32: u32,
    prev_stem: &[u8],
    species_map: &HashMap<SpeciesMnemonic, NonZeroU16, S>,
    use_u24_seq_id: bool,
    buf: &mut Vec<u8>,
) -> &'a [u8] {
    encode_accession_entry_bytes(
        acc.as_bytes(),
        seq_id_u32,
        prev_stem,
        species_map,
        use_u24_seq_id,
        buf,
    )
}

/// Domain state indicating whether a `.pvault` [`crate::metadata::MetadataIndex`] contains any
/// accession beginning with `"UniRef100_"`.
///
/// Hoisting this single $O(\log B)$ probe outside the cross-vault `.p3d` join loop avoids
/// $550,122$ speculative `"UniRef100_{acc}"` string allocations and bucket binary searches
/// on Pfam or Swiss-Prot vaults where zero accessions carry the `UniRef100_` prefix.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UniRef100PrefixPresence {
    Present,
    Absent,
}

/// Domain state indicating whether a `.pvault` [`crate::metadata::MetadataIndex`] contains any
/// `UniProt` pipe-delimited accessions beginning with `"sp|"` or `"tr|"` (`INV-P3DJOIN-UNIPROT-PIPE`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UniProtPipePrefixPresence {
    pub has_sp_pipe: bool,
    pub has_tr_pipe: bool,
}

/// Closed domain state indicating whether a `.pvault` [`crate::metadata::MetadataIndex`]
/// interns any `<STEM>_<SPECIES>` identifiers in `species_dict`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SpeciesNamespacePresence {
    Present,
    Absent,
}

/// Decoded binary fields for a single front-coded accession bucket slot before species string
/// lookup or UTF-8 validation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RawDecodedSlot {
    pub seq_id_raw: u32,
    pub sp_id: u16,
    pub range: Option<AccessionRange>,
}

/// Zero-allocation borrowed view of a bucket's uncompressed slot-0 entry (`lcp == 0`,
/// zero-allocation bucket search).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RawAccessionSlotRef<'a> {
    pub stem_bytes: &'a [u8],
    pub sp_id: u16,
    pub range: Option<AccessionRange>,
    pub seq_id_raw: u32,
    pub next_cursor: usize,
}

#[inline]
fn write_u16_decimal_ascii(mut val: u16, out: &mut [u8]) -> usize {
    if val == 0 {
        out[0] = b'0';
        return 1;
    }
    let mut tmp = [0u8; 5];
    let mut idx = 5usize;
    while val > 0 {
        idx -= 1;
        tmp[idx] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    let len = 5 - idx;
    out[..len].copy_from_slice(&tmp[idx..]);
    len
}

#[inline]
fn format_range_ascii_stack(range: AccessionRange, buf: &mut [u8; 16]) -> &[u8] {
    buf[0] = b'/';
    let mut pos = 1 + write_u16_decimal_ascii(range.start, &mut buf[1..]);
    buf[pos] = b'-';
    pos += 1;
    pos += write_u16_decimal_ascii(range.end(), &mut buf[pos..]);
    &buf[..pos]
}

/// Compares the first `common = a.len().min(b.len())` bytes of `a` and `b` in registers
/// via big-endian `movbe` loads for `0..=24` byte slices (covering bare stems, `sp|...|` prefixes,
/// and `UniRef100_<accession>` identifiers) without calling `libc::memcmp`.
#[inline]
pub(crate) fn cmp_short_ascii_prefix(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
    let common = a.len().min(b.len());
    if common >= 8 {
        let a0 = u64::from_be_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
        let b0 = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        if a0 != b0 {
            return a0.cmp(&b0);
        }
        if common > 16 {
            let a1 = u64::from_be_bytes([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]]);
            let b1 = u64::from_be_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
            if a1 != b1 {
                return a1.cmp(&b1);
            }
            if common > 24 {
                return a[16..common].cmp(&b[16..common]);
            }
        }
        let off = common - 8;
        let a_tail = u64::from_be_bytes([
            a[off],
            a[off + 1],
            a[off + 2],
            a[off + 3],
            a[off + 4],
            a[off + 5],
            a[off + 6],
            a[off + 7],
        ]);
        let b_tail = u64::from_be_bytes([
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ]);
        return a_tail.cmp(&b_tail);
    }
    if common >= 4 {
        let a0 = u32::from_be_bytes([a[0], a[1], a[2], a[3]]);
        let b0 = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        if a0 != b0 {
            return a0.cmp(&b0);
        }
        let off = common - 4;
        let a1 = u32::from_be_bytes([a[off], a[off + 1], a[off + 2], a[off + 3]]);
        let b1 = u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
        return a1.cmp(&b1);
    }
    for i in 0..common {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    std::cmp::Ordering::Equal
}

/// Compares `a` and `b` in exact lexicographical byte order using register `movbe` loads
/// for short `0..=16` byte ASCII slices.
#[inline]
pub(crate) fn cmp_short_ascii_slices(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
    cmp_short_ascii_prefix(a, b).then_with(|| a.len().cmp(&b.len()))
}

/// Lazily compares `<stem_bytes>[_<species>]` against `target` in lexicographical ASCII byte order,
/// returning `(ord_vs_target, starts_with_target, resolved_species_opt)`.
///
/// Only invokes `species_lookup` when `sp_id != 0` AND `stem_bytes` is a prefix of `target`.
#[inline]
pub fn cmp_stem_and_species_bytes<'a, F>(
    stem_bytes: &[u8],
    sp_id: u16,
    species_lookup: F,
    target: &[u8],
) -> (std::cmp::Ordering, bool, Option<&'a str>)
where
    F: Fn(usize) -> Option<&'a str>,
{
    let prefix_ord = cmp_short_ascii_prefix(stem_bytes, target);
    if sp_id == 0 {
        let ord = prefix_ord.then_with(|| stem_bytes.len().cmp(&target.len()));
        let starts = prefix_ord.is_eq() && stem_bytes.len() >= target.len();
        return (ord, starts, None);
    }

    match prefix_ord {
        std::cmp::Ordering::Less => return (std::cmp::Ordering::Less, false, None),
        std::cmp::Ordering::Greater => return (std::cmp::Ordering::Greater, false, None),
        std::cmp::Ordering::Equal => {}
    }

    if target.len() < stem_bytes.len() {
        let sp = species_lookup((sp_id - 1) as usize);
        return (std::cmp::Ordering::Greater, true, sp);
    }

    let Some(sp) = species_lookup((sp_id - 1) as usize) else {
        let ord = stem_bytes.len().cmp(&target.len());
        return (ord, stem_bytes.len() >= target.len(), None);
    };

    if target.len() == stem_bytes.len() {
        return (std::cmp::Ordering::Greater, true, Some(sp));
    }

    match b'_'.cmp(&target[stem_bytes.len()]) {
        std::cmp::Ordering::Less => (std::cmp::Ordering::Less, false, None),
        std::cmp::Ordering::Greater => (std::cmp::Ordering::Greater, false, None),
        std::cmp::Ordering::Equal => {
            let target_after_us = &target[stem_bytes.len() + 1..];
            let sp_bytes = sp.as_bytes();
            let sp_pref = cmp_short_ascii_prefix(sp_bytes, target_after_us);
            let ord = sp_pref.then_with(|| sp_bytes.len().cmp(&target_after_us.len()));
            let starts = sp_pref.is_eq() && sp_bytes.len() >= target_after_us.len();
            (ord, starts, Some(sp))
        }
    }
}

impl<'a> RawAccessionSlotRef<'a> {
    /// Decodes the uncompressed slot-0 header (`lcp == 0`) directly from `raw_bucket` with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn decode_slot0(raw_bucket: &'a [u8], use_u24_seq_id: bool) -> Option<Self> {
        let mut cur = 0usize;
        let flags = *raw_bucket.get(cur)?;
        cur += 1;
        let range_mode = flags & 0x03;
        let has_species = (flags & 0x04) != 0;
        let long_stem = (flags & 0x08) != 0;

        let (lcp, suffix_len) = if long_stem {
            let hdr = raw_bucket.get(cur..cur.checked_add(3)?)?;
            let l = hdr[0] as usize;
            let s = u16::from_le_bytes([hdr[1], hdr[2]]) as usize;
            cur += 3;
            (l, s)
        } else {
            let b = *raw_bucket.get(cur)?;
            cur += 1;
            ((b >> 4) as usize, (b & 0x0F) as usize)
        };
        if lcp != 0 {
            return None;
        }
        let suffix_end = cur.checked_add(suffix_len)?;
        let stem_bytes = raw_bucket.get(cur..suffix_end)?;
        cur = suffix_end;

        let sp_id = if has_species {
            let sp_bytes = raw_bucket.get(cur..cur.checked_add(2)?)?;
            let id = u16::from_le_bytes([sp_bytes[0], sp_bytes[1]]);
            cur += 2;
            id
        } else {
            0
        };

        let range = match range_mode {
            0 => None,
            1 => {
                let r_bytes = raw_bucket.get(cur..cur.checked_add(3)?)?;
                let start = u16::from_le_bytes([r_bytes[0], r_bytes[1]]);
                let span = u16::from(r_bytes[2]);
                cur += 3;
                Some(AccessionRange { start, span })
            }
            _ => {
                let r_bytes = raw_bucket.get(cur..cur.checked_add(4)?)?;
                let start = u16::from_le_bytes([r_bytes[0], r_bytes[1]]);
                let span = u16::from_le_bytes([r_bytes[2], r_bytes[3]]);
                cur += 4;
                Some(AccessionRange { start, span })
            }
        };

        let seq_id_raw = if use_u24_seq_id {
            let id_bytes = raw_bucket.get(cur..cur.checked_add(3)?)?;
            let v = u32::from_le_bytes([id_bytes[0], id_bytes[1], id_bytes[2], 0]);
            cur += 3;
            v
        } else {
            let id_bytes = raw_bucket.get(cur..cur.checked_add(4)?)?;
            let v = u32::from_le_bytes([id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]]);
            cur += 4;
            v
        };

        Some(Self {
            stem_bytes,
            sp_id,
            range,
            seq_id_raw,
            next_cursor: cur,
        })
    }

    /// Compares `<stem_bytes>[_<species>]` against `target_stem` with zero heap allocation,
    /// returning `(ord_vs_target, starts_with_target)`.
    #[inline]
    pub fn cmp_stem_with_species<'s, F>(
        &self,
        species_lookup: F,
        target_stem: &str,
    ) -> (std::cmp::Ordering, bool)
    where
        F: Fn(usize) -> Option<&'s str>,
    {
        let (ord, starts, _) = cmp_stem_and_species_bytes(
            self.stem_bytes,
            self.sp_id,
            species_lookup,
            target_stem.as_bytes(),
        );
        (ord, starts)
    }

    /// Compares the full reconstructed accession `<stem_bytes>[_<species>][/<start>-<end>]` against
    /// `target` in exact lexicographical ASCII byte order with zero heap allocation.
    #[inline]
    pub fn cmp_full_accession<'s, F>(&self, species_lookup: F, target: &str) -> std::cmp::Ordering
    where
        F: Fn(usize) -> Option<&'s str>,
    {
        self.cmp_full_accession_prefix(species_lookup, target)
            .ordering()
    }

    /// Compares the full reconstructed accession `<stem_bytes>[_<species>][/<start>-<end>]` against
    /// `prefix` in exact lexicographical ASCII byte order with zero heap allocation, returning an
    /// exhaustive [`PrefixCompareOutcome`] with illegal states unrepresentable.
    #[inline]
    pub fn cmp_full_accession_prefix<'s, F>(
        &self,
        species_lookup: F,
        prefix: &str,
    ) -> PrefixCompareOutcome
    where
        F: Fn(usize) -> Option<&'s str>,
    {
        let mut rem = prefix.as_bytes();
        if let Some(done) = advance_prefix_segment(self.stem_bytes, &mut rem) {
            return done;
        }
        if self.sp_id != 0
            && let Some(sp) = species_lookup((self.sp_id - 1) as usize)
        {
            if let Some(done) = advance_prefix_segment(b"_", &mut rem) {
                return done;
            }
            if let Some(done) = advance_prefix_segment(sp.as_bytes(), &mut rem) {
                return done;
            }
        }
        if let Some(r) = self.range {
            let mut range_buf = [0u8; 16];
            let range_bytes = format_range_ascii_stack(r, &mut range_buf);
            if let Some(done) = advance_prefix_segment(range_bytes, &mut rem) {
                return done;
            }
        }
        if rem.is_empty() {
            PrefixCompareOutcome::ExactPrefix
        } else {
            PrefixCompareOutcome::BeforePrefix
        }
    }
}

/// Exhaustive 4-state lexicographical + prefix outcome comparing a slot accession against `prefix`
/// (eliminating impossible `(Less, true)` / `(Equal, false)` tuple states).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrefixCompareOutcome {
    BeforePrefix = 0,
    ExactPrefix = 1,
    StartsWithPrefix = 2,
    AfterPrefix = 3,
}

impl PrefixCompareOutcome {
    #[inline]
    #[must_use]
    pub const fn ordering(self) -> std::cmp::Ordering {
        match self {
            Self::BeforePrefix => std::cmp::Ordering::Less,
            Self::ExactPrefix => std::cmp::Ordering::Equal,
            Self::StartsWithPrefix | Self::AfterPrefix => std::cmp::Ordering::Greater,
        }
    }

    #[inline]
    #[must_use]
    pub const fn starts_with_prefix(self) -> bool {
        matches!(self, Self::ExactPrefix | Self::StartsWithPrefix)
    }
}

#[inline]
fn advance_prefix_segment(seg: &[u8], rem: &mut &[u8]) -> Option<PrefixCompareOutcome> {
    if seg.is_empty() {
        return None;
    }
    if rem.is_empty() {
        return Some(PrefixCompareOutcome::StartsWithPrefix);
    }
    let common = seg.len().min(rem.len());
    match cmp_short_ascii_slices(&seg[..common], &rem[..common]) {
        std::cmp::Ordering::Less => Some(PrefixCompareOutcome::BeforePrefix),
        std::cmp::Ordering::Greater => Some(PrefixCompareOutcome::AfterPrefix),
        std::cmp::Ordering::Equal => {
            *rem = &rem[common..];
            if rem.is_empty() && common < seg.len() {
                Some(PrefixCompareOutcome::StartsWithPrefix)
            } else {
                None
            }
        }
    }
}

/// Borrowed front-coded accession bucket entry decoded without formatting or re-parsing
/// `/{start}-{end}` domain coordinate suffixes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedAccessionStemEntry<'a> {
    pub seq_id: pvault_core::types::SeqId,
    pub stem_with_species: &'a str,
    pub domain_range: Option<AccessionRange>,
}

impl<'a> DecodedAccessionStemEntry<'a> {
    /// Converts this pre-decomposed bucket entry into an [`crate::p3d::AccessionDomainQuery`]
    /// in $O(1)$ without formatting `/{start}-{end}` or re-parsing integers via `str::parse`.
    #[inline]
    #[must_use]
    pub fn to_domain_query(self) -> crate::p3d::AccessionDomainQuery<'a> {
        if let Some(r) = self.domain_range {
            let trimmed = self.stem_with_species.trim();
            let (stem_without_range, bare_accession) =
                crate::p3d::AccessionDomainQuery::parse_stem_without_range(trimmed);
            let domain_range_1based = NonZeroU16::new(r.start)
                .zip(NonZeroU16::new(r.end()))
                .filter(|(s, e)| s <= e);
            crate::p3d::AccessionDomainQuery {
                raw_query: trimmed,
                stem_without_range,
                bare_accession,
                domain_range_1based,
            }
        } else {
            crate::p3d::AccessionDomainQuery::parse(self.stem_with_species)
        }
    }
}

/// Decodes a single front-coded accession slot from `slice[*cur..]`, updating `stem_buf` in place
/// and returning [`RawDecodedSlot`] without looking up `species_dict` or validating UTF-8.
#[inline]
pub fn decode_raw_accession_slot(
    slice: &[u8],
    cur: &mut usize,
    use_u24_seq_id: bool,
    stem_buf: &mut Vec<u8>,
) -> Option<RawDecodedSlot> {
    let flags = *slice.get(*cur)?;
    *cur = cur.checked_add(1)?;
    let range_mode = flags & 0x03;
    let has_species = (flags & 0x04) != 0;
    let long_stem = (flags & 0x08) != 0;

    let (lcp, suffix_len) = if long_stem {
        let hdr = slice.get(*cur..cur.checked_add(3)?)?;
        let l = hdr[0] as usize;
        let s = u16::from_le_bytes([hdr[1], hdr[2]]) as usize;
        *cur += 3;
        (l, s)
    } else {
        let b = *slice.get(*cur)?;
        *cur += 1;
        ((b >> 4) as usize, (b & 0x0F) as usize)
    };

    if lcp > stem_buf.len() {
        return None;
    }
    let suffix_end = cur.checked_add(suffix_len)?;
    let suffix_bytes = slice.get(*cur..suffix_end)?;
    stem_buf.truncate(lcp);
    stem_buf.extend_from_slice(suffix_bytes);
    *cur = suffix_end;

    let sp_id = if has_species {
        let sp_bytes = slice.get(*cur..cur.checked_add(2)?)?;
        let id = u16::from_le_bytes([sp_bytes[0], sp_bytes[1]]);
        *cur += 2;
        id
    } else {
        0
    };

    let range = match range_mode {
        0 => None,
        1 => {
            let r_bytes = slice.get(*cur..cur.checked_add(3)?)?;
            let start = u16::from_le_bytes([r_bytes[0], r_bytes[1]]);
            let span = u16::from(r_bytes[2]);
            *cur += 3;
            Some(AccessionRange { start, span })
        }
        _ => {
            let r_bytes = slice.get(*cur..cur.checked_add(4)?)?;
            let start = u16::from_le_bytes([r_bytes[0], r_bytes[1]]);
            let span = u16::from_le_bytes([r_bytes[2], r_bytes[3]]);
            *cur += 4;
            Some(AccessionRange { start, span })
        }
    };

    let seq_id_raw = if use_u24_seq_id {
        let id_bytes = slice.get(*cur..cur.checked_add(3)?)?;
        let v = u32::from_le_bytes([id_bytes[0], id_bytes[1], id_bytes[2], 0]);
        *cur += 3;
        v
    } else {
        let id_bytes = slice.get(*cur..cur.checked_add(4)?)?;
        let v = u32::from_le_bytes([id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]]);
        *cur += 4;
        v
    };

    Some(RawDecodedSlot {
        seq_id_raw,
        sp_id,
        range,
    })
}

/// Advances `*cur` and updates `stem_buf` for an unmasked front-coded accession slot without
/// decoding `sp_id`, `range`, or `seq_id_raw`.
#[inline]
pub fn skip_raw_accession_slot(
    slice: &[u8],
    cur: &mut usize,
    use_u24_seq_id: bool,
    stem_buf: &mut Vec<u8>,
) -> bool {
    const TRAILER_WITHOUT_SEQ_ID: [usize; 8] = [0, 3, 4, 4, 2, 5, 6, 6];
    let Some(&flags) = slice.get(*cur) else {
        return false;
    };
    *cur += 1;
    let (lcp, suffix_len) = if (flags & 0x08) != 0 {
        let Some(hdr) = slice.get(*cur..*cur + 3) else {
            return false;
        };
        *cur += 3;
        (
            hdr[0] as usize,
            u16::from_le_bytes([hdr[1], hdr[2]]) as usize,
        )
    } else {
        let Some(&b) = slice.get(*cur) else {
            return false;
        };
        *cur += 1;
        ((b >> 4) as usize, (b & 0x0F) as usize)
    };
    if lcp > stem_buf.len() {
        return false;
    }
    let Some(suffix_end) = cur.checked_add(suffix_len) else {
        return false;
    };
    let Some(suffix_bytes) = slice.get(*cur..suffix_end) else {
        return false;
    };
    stem_buf.truncate(lcp);
    stem_buf.extend_from_slice(suffix_bytes);
    let trailer =
        TRAILER_WITHOUT_SEQ_ID[(flags & 0x07) as usize] + if use_u24_seq_id { 3 } else { 4 };
    let Some(next_cur) = suffix_end.checked_add(trailer) else {
        return false;
    };
    if next_cur > slice.len() {
        return false;
    }
    *cur = next_cur;
    true
}

/// Decodes a single front-coded accession entry from `slice[*cur..]`, updating `stem_buf` and `full_str`
/// in place and returning its raw `u32` `SeqId` (or `None` if `slice` is truncated/corrupted).
pub fn decode_accession_entry<'a, F>(
    slice: &[u8],
    cur: &mut usize,
    species_lookup: F,
    use_u24_seq_id: bool,
    stem_buf: &mut Vec<u8>,
    full_str: &mut String,
) -> Option<u32>
where
    F: Fn(usize) -> Option<&'a str>,
{
    let (seq_id_raw, range) = decode_accession_stem_entry(
        slice,
        cur,
        species_lookup,
        use_u24_seq_id,
        stem_buf,
        full_str,
    )?;
    if let Some(r) = range {
        let mut range_buf = [0u8; 16];
        let range_bytes = format_range_ascii_stack(r, &mut range_buf);
        if let Ok(range_str) = std::str::from_utf8(range_bytes) {
            full_str.push_str(range_str);
        }
    }
    Some(seq_id_raw)
}

/// Formats a [`RawDecodedSlot`] and its reconstructed `stem_buf` into a full accession string.
#[inline]
pub fn format_decoded_accession_slot<'a, F>(
    stem_buf: &[u8],
    slot: RawDecodedSlot,
    species_lookup: F,
    full_str: &mut String,
) where
    F: Fn(usize) -> Option<&'a str>,
{
    full_str.clear();
    full_str.push_str(std::str::from_utf8(stem_buf).unwrap_or(""));
    if slot.sp_id != 0
        && let Some(sp) = species_lookup((slot.sp_id - 1) as usize)
    {
        full_str.push('_');
        full_str.push_str(sp);
    }
    if let Some(r) = slot.range {
        let mut range_buf = [0u8; 16];
        let range_bytes = format_range_ascii_stack(r, &mut range_buf);
        if let Ok(range_str) = std::str::from_utf8(range_bytes) {
            full_str.push_str(range_str);
        }
    }
}

/// Decodes a single front-coded accession entry from `slice[*cur..]`, populating `stem_with_species_buf`
/// with `<STEM>[_<SPECIES>]` (eliding `/{start}-{end}` string formatting) and returning
/// `(seq_id_raw, Option<AccessionRange>)`.
pub fn decode_accession_stem_entry<'a, F>(
    slice: &[u8],
    cur: &mut usize,
    species_lookup: F,
    use_u24_seq_id: bool,
    stem_buf: &mut Vec<u8>,
    stem_with_species_buf: &mut String,
) -> Option<(u32, Option<AccessionRange>)>
where
    F: Fn(usize) -> Option<&'a str>,
{
    let slot = decode_raw_accession_slot(slice, cur, use_u24_seq_id, stem_buf)?;
    stem_with_species_buf.clear();
    stem_with_species_buf.push_str(std::str::from_utf8(stem_buf).unwrap_or(""));
    if slot.sp_id != 0
        && let Some(sp) = species_lookup((slot.sp_id - 1) as usize)
    {
        stem_with_species_buf.push('_');
        stem_with_species_buf.push_str(sp);
    }
    Some((slot.seq_id_raw, slot.range))
}

/// Maximum front-coded accession bucket count (`128` entries/bucket = `1,048,576` sequences)
/// permitted for trigram-Bloom-pruned secondary pipe-entry (`|<ENTRY>`) substring fallback
/// (`INV-ACC-STEM-O-LOG-B-1`, `INV-ACC-PREFIX-BOUNDED-PIPE-3`). Covers `sprot2503.pvault`
/// (`4,482` buckets) while strictly excluding multi-hundred-million-sequence vaults (`pfam_a`,
/// `uniref30_2601`, `colabfold_envdb`).
pub const COMPACT_PIPE_ENTRY_SCAN_MAX_BUCKETS: usize = 8_192;

/// Maximum bucket count (`8,192` sequences) permitted for pipe-entry fallback in
/// [`crate::metadata::MetadataIndex::lookup_accession_stem_fast`].
const TINY_PIPE_ENTRY_SCAN_MAX_BUCKETS: usize = 64;

/// Closed vault-size policy governing secondary pipe-entry (`|<ENTRY>`) substring fallback
/// inside [`crate::metadata::MetadataIndex::lookup_accession_stem_inner`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PipeEntryScanMode {
    CompactVaultOnly = 1,
    TinyVaultOnly = 2,
}

impl PipeEntryScanMode {
    #[inline]
    const fn max_buckets(self) -> usize {
        match self {
            Self::CompactVaultOnly => COMPACT_PIPE_ENTRY_SCAN_MAX_BUCKETS,
            Self::TinyVaultOnly => TINY_PIPE_ENTRY_SCAN_MAX_BUCKETS,
        }
    }
}

/// Closed boundary verification policy for sorted prefix probes inside
/// [`crate::metadata::MetadataIndex::lookup_accession_stem_inner`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ProbeBoundaryMode {
    /// Raw or undelimited prefix probe requiring explicit stem/delimiter boundary checks.
    VerifyDelimited = 1,
    /// Probe synthesized by appending a delimiter (`'|'` or `'_'`) to a validated non-empty,
    /// non-delimiter-terminated token.
    DelimitedByConstruction = 2,
}

/// Hoisted vault-level namespace flags for $O(\log B)$ stem prefix probing.
#[derive(Copy, Clone, Debug)]
struct StemNamespaceFlags {
    exclusively_uniref100: bool,
    pipe: UniProtPipePrefixPresence,
    has_uniref: bool,
}

/// Cohesive accumulator state for $O(\log B)$ stem prefix probing.
struct StemProbeState<'a> {
    base: &'a str,
    bare: &'a str,
    max_hits: usize,
    scan_limit: std::num::NonZeroU32,
    filtered: Vec<(pvault_core::types::SeqId, String)>,
}

#[inline]
fn is_delimiter_terminated(s: &str) -> bool {
    s.ends_with(['|', '_', '/', '.'])
}

#[inline]
fn is_canonical_uniprot_accession_ascii_ci(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 6 && bytes.len() != 10 {
        return false;
    }
    let mut upper = [0u8; 10];
    for (dst, &b) in upper.iter_mut().zip(bytes.iter()) {
        if !b.is_ascii() {
            return false;
        }
        *dst = b.to_ascii_uppercase();
    }
    std::str::from_utf8(&upper[..bytes.len()])
        .is_ok_and(crate::pdom::is_canonical_uniprot_accession)
}

#[inline]
fn extract_pipe_entry_stem(base: &str) -> Option<&str> {
    let after_db = base
        .strip_prefix("sp|")
        .or_else(|| base.strip_prefix("tr|"))?;
    let (_, entry_part) = after_db.split_once('|')?;
    let entry_stem = extract_uniprot_protein_stem(entry_part);
    (!entry_stem.is_empty()).then_some(entry_stem)
}

impl crate::metadata::MetadataIndex {
    /// Scans the CSR `tax_organism_names` dictionary (and unified canonical model organism names /
    /// mnemonics via `INV-SPECIES-MNEMONIC-UNIFIED-8`) for case-insensitive substring matches to
    /// `query` and returns the union `RoaringBitmap` of matching `SeqId`s.
    #[must_use]
    pub fn filter_by_species(&self, query: &str) -> roaring::RoaringBitmap {
        use roaring::MultiOps;

        let trimmed = query.trim();
        if trimmed.is_empty() {
            return roaring::RoaringBitmap::new();
        }
        let q_bytes = trimmed.as_bytes();
        let contains_ci = |haystack: &str| {
            crate::metadata::index::contains_ascii_case_insensitive(haystack.as_bytes(), q_bytes)
        };
        let match_decimal = trimmed.bytes().all(|b| b.is_ascii_digit());
        let prematched = crate::metadata::collect_matching_species_alias_tax_ids(None, contains_ci);

        let mut bitmaps = Vec::new();
        for rank_idx in 0..self.tax_dir_count() {
            let Some(entry) = self.tax_dir_entry(rank_idx) else {
                continue;
            };
            let Some(tax_id) = pvault_core::types::TaxId::new(entry.key_id) else {
                continue;
            };
            if crate::metadata::species_tax_matches_matcher(
                self,
                rank_idx,
                tax_id,
                &prematched,
                match_decimal,
                contains_ci,
            ) && let Some(bm) = self.bitmap_for_tax_rank(rank_idx)
                && !bm.is_empty()
            {
                bitmaps.push(bm);
            }
        }
        match bitmaps.len() {
            0 => roaring::RoaringBitmap::new(),
            1 => bitmaps.pop().unwrap_or_default(),
            _ => bitmaps.union(),
        }
    }

    /// Resolves an unversioned/un-ranged accession stem (e.g. `"P00533"`, `"P00533_HUMAN"`,
    /// `"P00533.2/712-979"`, `"UniRef100_P00533"`, `"sp|P00533|EGFR_HUMAN"`, or bare `"C5CXH0"`
    /// against `"UniRef100_C5CXH0"`) across the front-coded accession index in $O(\log B)$ time,
    /// permitting a pre-scan-bounded secondary pipe-entry fallback only on compact vaults
    /// (`bucket_count() <= COMPACT_PIPE_ENTRY_SCAN_MAX_BUCKETS`, `INV-ACC-STEM-O-LOG-B-1`).
    #[must_use]
    pub fn lookup_accession_stem(
        &self,
        query_stem: &str,
        limit: std::num::NonZeroU32,
    ) -> Vec<(pvault_core::types::SeqId, String)> {
        self.lookup_accession_stem_inner(query_stem, limit, PipeEntryScanMode::CompactVaultOnly)
    }

    /// Resolves `query_stem` in $O(\log B)$ time using strictly sorted prefix probes
    /// (`scan_accession_prefix` across raw, `UniRef{100,90,50}_`, `sp|<tok>|`, and `tr|<tok>|`
    /// keys), permitting a bounded `<= 64`-bucket pipe-entry scan only on tiny (`<= 8,192`-sequence)
    /// vaults and never scanning large multi-million-sequence arenas.
    #[must_use]
    pub fn lookup_accession_stem_fast(
        &self,
        query_stem: &str,
        limit: std::num::NonZeroU32,
    ) -> Vec<(pvault_core::types::SeqId, String)> {
        self.lookup_accession_stem_inner(query_stem, limit, PipeEntryScanMode::TinyVaultOnly)
    }

    #[inline]
    fn lookup_accession_stem_inner(
        &self,
        query_stem: &str,
        limit: std::num::NonZeroU32,
        mode: PipeEntryScanMode,
    ) -> Vec<(pvault_core::types::SeqId, String)> {
        self.lookup_accession_stem_with_pipe_ceiling(query_stem, limit, mode.max_buckets())
    }

    pub(crate) fn lookup_accession_stem_with_pipe_ceiling(
        &self,
        query_stem: &str,
        limit: std::num::NonZeroU32,
        max_pipe_scan_buckets: usize,
    ) -> Vec<(pvault_core::types::SeqId, String)> {
        let base = extract_uniprot_protein_stem(query_stem);
        let bare = strip_uniref_prefix(base);
        if base.is_empty() || bare.is_empty() {
            return Vec::new();
        }
        let scan_limit = std::num::NonZeroU32::new(limit.get().saturating_mul(4).clamp(64, 4096))
            .unwrap_or(limit);
        let mut state = StemProbeState {
            base,
            bare,
            max_hits: limit.get() as usize,
            scan_limit,
            filtered: Vec::new(),
        };

        let ns = self.detect_stem_namespace_flags();
        if !ns.exclusively_uniref100 && Self::base_prefix_possible_in_vault(base, ns) {
            self.collect_undelimited_with_underscore_jump(&mut state, base, bare);
        }
        self.probe_stem_token_namespaces(&mut state, bare, ns);

        let canon_ac = crate::pdom::extract_uniprot_protein_stem(query_stem);
        if !canon_ac.is_empty()
            && canon_ac != bare
            && crate::pdom::is_canonical_uniprot_accession(canon_ac)
        {
            self.probe_stem_token_namespaces(&mut state, canon_ac, ns);
        }

        if state.filtered.is_empty()
            && !ns.exclusively_uniref100
            && let Some(entry) = extract_pipe_entry_stem(base)
            && entry != bare
            && entry != base
        {
            self.collect_undelimited_with_underscore_jump(&mut state, entry, entry);
        }

        if state.filtered.is_empty()
            && !is_delimiter_terminated(bare)
            && !is_canonical_uniprot_accession_ascii_ci(bare)
            && let Some(ref_table) = crate::metadata::global_uniprot_reference()
            && let Some(rec) = ref_table.lookup_member(bare, "")
        {
            let primary = rec.primary_acc.as_str();
            if !primary.is_empty() && !primary.eq_ignore_ascii_case(bare) {
                self.probe_stem_token_namespaces(&mut state, primary, ns);
            }
        }

        if state.filtered.is_empty()
            && bare.len() >= 3
            && !is_delimiter_terminated(bare)
            && !is_canonical_uniprot_accession_ascii_ci(bare)
            && (ns.pipe.has_sp_pipe || ns.pipe.has_tr_pipe)
            && self.bucket_count() <= max_pipe_scan_buckets
        {
            self.append_pipe_entry_stem_fallback(bare, &mut state);
        }
        state.filtered
    }

    #[inline]
    fn detect_stem_namespace_flags(&self) -> StemNamespaceFlags {
        if self.is_exclusively_uniref100() {
            return StemNamespaceFlags {
                exclusively_uniref100: true,
                pipe: UniProtPipePrefixPresence {
                    has_sp_pipe: false,
                    has_tr_pipe: false,
                },
                has_uniref: true,
            };
        }
        StemNamespaceFlags {
            exclusively_uniref100: false,
            pipe: self.uniprot_pipe_prefix_presence(),
            has_uniref: self.has_accession_prefix("UniRef"),
        }
    }

    #[inline]
    fn base_prefix_possible_in_vault(base: &str, ns: StemNamespaceFlags) -> bool {
        if base.starts_with("sp|") && !ns.pipe.has_sp_pipe {
            return false;
        }
        if base.starts_with("tr|") && !ns.pipe.has_tr_pipe {
            return false;
        }
        if base.starts_with("UniRef") && !ns.has_uniref {
            return false;
        }
        true
    }

    fn collect_stem_prefix_hits(
        &self,
        state: &mut StemProbeState<'_>,
        prefix: &str,
        expected_tok: &str,
        boundary: ProbeBoundaryMode,
    ) -> usize {
        if state.filtered.len() >= state.max_hits || prefix.is_empty() {
            return 0;
        }
        let raw_hits = self.scan_accession_prefix(prefix, state.scan_limit);
        let raw_len = raw_hits.len();
        for (seq_id, acc) in raw_hits {
            let accepted = match boundary {
                ProbeBoundaryMode::DelimitedByConstruction => true,
                ProbeBoundaryMode::VerifyDelimited => {
                    let cand_stem = extract_uniprot_protein_stem(&acc);
                    let cand_bare = strip_uniref_prefix(cand_stem);
                    cand_stem.eq_ignore_ascii_case(state.base)
                        || cand_bare.eq_ignore_ascii_case(state.bare)
                        || cand_bare.eq_ignore_ascii_case(expected_tok)
                        || has_delimited_stem_prefix(&acc, prefix)
                        || has_delimited_stem_prefix(cand_bare, expected_tok)
                }
            };
            if accepted && !state.filtered.iter().any(|(sid, _)| *sid == seq_id) {
                state.filtered.push((seq_id, acc));
                if state.filtered.len() >= state.max_hits {
                    break;
                }
            }
        }
        raw_len
    }

    fn collect_undelimited_with_underscore_jump(
        &self,
        state: &mut StemProbeState<'_>,
        prefix: &str,
        expected_tok: &str,
    ) {
        let raw_len = self.collect_stem_prefix_hits(
            state,
            prefix,
            expected_tok,
            ProbeBoundaryMode::VerifyDelimited,
        );
        if raw_len >= state.scan_limit.get() as usize
            && state.filtered.len() < state.max_hits
            && !is_delimiter_terminated(prefix)
        {
            let with_us = format!("{prefix}_");
            self.collect_stem_prefix_hits(
                state,
                &with_us,
                expected_tok,
                ProbeBoundaryMode::DelimitedByConstruction,
            );
        }
    }

    fn probe_stem_token_namespaces(
        &self,
        state: &mut StemProbeState<'_>,
        tok: &str,
        ns: StemNamespaceFlags,
    ) {
        if tok.is_empty() || state.filtered.len() >= state.max_hits {
            return;
        }
        if ns.exclusively_uniref100 {
            let prefixed = format!("UniRef100_{tok}");
            self.collect_undelimited_with_underscore_jump(state, &prefixed, tok);
            return;
        }
        if tok != state.base {
            self.collect_undelimited_with_underscore_jump(state, tok, tok);
        }
        if !is_delimiter_terminated(tok) {
            if ns.pipe.has_sp_pipe {
                let sp_pref = format!("sp|{tok}|");
                self.collect_stem_prefix_hits(
                    state,
                    &sp_pref,
                    tok,
                    ProbeBoundaryMode::DelimitedByConstruction,
                );
            }
            if ns.pipe.has_tr_pipe {
                let tr_pref = format!("tr|{tok}|");
                self.collect_stem_prefix_hits(
                    state,
                    &tr_pref,
                    tok,
                    ProbeBoundaryMode::DelimitedByConstruction,
                );
            }
        }
        if ns.has_uniref {
            for uniref_prefix in ["UniRef100_", "UniRef90_", "UniRef50_"] {
                let prefixed = format!("{uniref_prefix}{tok}");
                if prefixed != state.base {
                    self.collect_undelimited_with_underscore_jump(state, &prefixed, tok);
                }
            }
        }
    }

    fn append_pipe_entry_stem_fallback(&self, bare: &str, state: &mut StemProbeState<'_>) {
        let needle = format!("|{bare}");
        let bm = self.scan_accession_contains_observed(&needle, None);
        for raw_id in bm {
            if let Some(seq_id) = pvault_core::types::SeqId::new(raw_id)
                && !state.filtered.iter().any(|(sid, _)| *sid == seq_id)
                && let Ok(acc) = self.get_accession(seq_id)
            {
                let entry_part = acc
                    .strip_prefix("sp|")
                    .or_else(|| acc.strip_prefix("tr|"))
                    .and_then(|s| s.split_once('|').map(|(_, entry)| entry))
                    .unwrap_or(acc.as_str());
                let entry_stem = extract_uniprot_protein_stem(entry_part);
                if entry_stem.eq_ignore_ascii_case(bare)
                    || has_delimited_stem_prefix(entry_stem, bare)
                {
                    state.filtered.push((seq_id, acc));
                    if state.filtered.len() >= state.max_hits {
                        break;
                    }
                }
            }
        }
    }

    /// Computes the lexicographical accession rank (`0..num_seqs`) for `seq_id` in $O(1)$
    /// time directly from `seq_to_acc_slot` (`INV-P2-PROSE-DESC`).
    #[must_use]
    pub fn accession_rank(&self, seq_id: pvault_core::types::SeqId) -> Option<u32> {
        let (bucket_idx, slot_in_bucket) = self.seq_to_acc_slot_entry(seq_id.get() as usize)?;
        u32::try_from(bucket_idx * crate::metadata::ACC_BUCKET_SIZE + slot_in_bucket).ok()
    }
}

#[inline]
fn has_delimited_stem_prefix(s: &str, prefix: &str) -> bool {
    s.strip_prefix(prefix).is_some_and(|rest| {
        rest.is_empty()
            || rest.starts_with('.')
            || rest.starts_with('/')
            || rest.starts_with('_')
            || rest.starts_with('|')
    })
}

/// Strips an optional `UniRef100_`, `UniRef90_`, `UniRef50_`, or `sp|<acc>|` / `tr|<acc>|` prefix from an accession stem.
#[inline]
#[must_use]
pub fn strip_uniref_prefix(accession: &str) -> &str {
    if let Some(after_db) = accession
        .strip_prefix("sp|")
        .or_else(|| accession.strip_prefix("tr|"))
    {
        return after_db
            .split_once('|')
            .map_or(after_db, |(acc_part, _)| acc_part);
    }
    pvault_core::types::accession::strip_uniref_page_prefix_opt(accession).unwrap_or(accession)
}

/// Extracts the base protein identifier stem before version `.v` or domain range `/start-end`
/// (e.g. `"P00533_HUMAN/712-979"` -> `"P00533_HUMAN"`, `"Q9Y6K9.1"` -> `"Q9Y6K9"`).
#[inline]
#[must_use]
pub fn extract_uniprot_protein_stem(accession: &str) -> &str {
    let trimmed = accession.trim();
    let without_range = trimmed.split('/').next().unwrap_or(trimmed);
    without_range.split('.').next().unwrap_or(without_range)
}

/// Parses an optional 1-based `/start-end` Pfam/UniProt domain coordinate suffix from an accession
/// header (e.g. `"P00533_HUMAN/712-979"` -> `Some(CanonicalSpan0::from_raw(711, 268))`).
#[inline]
#[must_use]
pub fn parse_accession_residue_span(accession: &str) -> Option<pvault_core::types::CanonicalSpan0> {
    let (_, range_part) = accession.trim().split_once('/')?;
    let clean_range = range_part.split_whitespace().next().unwrap_or(range_part);
    let (s_str, e_str) = clean_range.split_once('-')?;
    let start_1based = s_str.parse::<u16>().ok()?;
    let end_1based = e_str.parse::<u16>().ok()?;
    if start_1based == 0 || end_1based < start_1based {
        return None;
    }
    let start0 = start_1based - 1;
    let len = end_1based.saturating_sub(start_1based).saturating_add(1);
    pvault_core::types::CanonicalSpan0::from_raw(start0, len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_accession_slot_cmp_and_starts_with_matches_reconstructed_oracle() {
        let cases = [
            (
                b"sp|P04637|P53".as_slice(),
                1u16,
                None,
                "sp|P04637|P53_HUMAN",
            ),
            (
                b"NOTC1".as_slice(),
                1u16,
                Some(AccessionRange {
                    start: 19,
                    span: 37,
                }),
                "NOTC1_HUMAN/19-56",
            ),
            (
                b"UniRef100_P04637".as_slice(),
                0u16,
                None,
                "UniRef100_P04637",
            ),
        ];
        let sp_lookup = |idx: usize| (idx == 0).then_some("HUMAN");
        for (stem_bytes, sp_id, range, full) in cases {
            let slot = RawAccessionSlotRef {
                stem_bytes,
                sp_id,
                range,
                seq_id_raw: 7,
                next_cursor: 0,
            };
            for prefix_len in 0..=full.len() {
                let prefix = &full[..prefix_len];
                let out = slot.cmp_full_accession_prefix(sp_lookup, prefix);
                assert_eq!(
                    (out.ordering(), out.starts_with_prefix()),
                    (full.cmp(prefix), full.starts_with(prefix)),
                    "prefix='{prefix}' on full='{full}'"
                );
            }
            for probe in [
                "sp|P04636|",
                "sp|P04637|",
                "sp|P04637-2|",
                "sp|P04638|",
                "NOTC1_HUMAN/19-55",
                "NOTC1_HUMAN/19-57",
                "NOTC1_HUMAN/19-560",
                "UniRef100_P046370",
            ] {
                let out = slot.cmp_full_accession_prefix(sp_lookup, probe);
                assert_eq!(
                    (out.ordering(), out.starts_with_prefix()),
                    (full.cmp(probe), full.starts_with(probe)),
                    "probe='{probe}' on full='{full}'"
                );
            }
        }
    }

    #[test]
    fn accession_range_end_saturates_at_u16_max() {
        let exact_max = AccessionRange {
            start: 10,
            span: u16::MAX - 10,
        };
        assert_eq!(exact_max.end(), u16::MAX);

        let overflowing = AccessionRange {
            start: u16::MAX - 2,
            span: 10,
        };
        assert_eq!(overflowing.end(), u16::MAX);
    }

    #[test]
    fn filter_by_species_union_retains_overlapping_seq_across_matching_taxa() -> anyhow::Result<()>
    {
        use crate::metadata::{
            CsrStringSpool, HeaderPageCodec, MetadataIndex, StreamingMetadataBuilder,
        };
        use bytes::Bytes;
        use pvault_core::types::TaxId;
        use roaring::RoaringBitmap;

        let mut builder = StreamingMetadataBuilder::new(HeaderPageCodec::Zstd);
        builder.push_sequence(
            "SEQ0",
            "Protein A OS=Homo sapiens OX=9606",
            TaxId::new(9606),
            None,
            100,
        )?;
        builder.push_sequence(
            "SEQ1",
            "Protein B OS=Homo sapiens neanderthalensis OX=63221",
            TaxId::new(63221),
            None,
            100,
        )?;
        builder.push_sequence(
            "SEQ2",
            "Protein C OS=Homo sapiens neanderthalensis OX=63221",
            TaxId::new(63221),
            None,
            100,
        )?;
        let mut raw = builder.finish(CsrStringSpool::new())?;

        let mut bm_12 = Vec::new();
        RoaringBitmap::from_iter([1u32, 2u32]).serialize_into(&mut bm_12)?;
        let mut bm_01 = Vec::new();
        RoaringBitmap::from_iter([0u32, 1u32]).serialize_into(&mut bm_01)?;
        assert_eq!(bm_12.len(), bm_01.len());

        let mut patched = 0usize;
        for pos in 0..=raw.len().saturating_sub(bm_12.len()) {
            if raw[pos..pos + bm_12.len()] == bm_12[..] {
                raw[pos..pos + bm_01.len()].copy_from_slice(&bm_01);
                patched += 1;
            }
        }
        assert!(patched >= 1, "expected tax 63221 bitmap to be patched");

        let idx = MetadataIndex::from_owned_bytes(Bytes::from(raw))?;
        let hits = idx.filter_by_species("Homo sapiens");
        assert!(
            hits.contains(0),
            "SeqId(0) present in both tax 9606 and 63221 bitmaps must be retained"
        );
        assert_eq!(hits.iter().collect::<Vec<_>>(), vec![0, 1]);
        Ok(())
    }
}
