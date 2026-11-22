//! Flat reusable byte arenas, open-addressing `#=GS` table, and raw byte helpers for
//! zero-UTF8 Stockholm ingestion (`pvault_ingest::stockholm::arena`).

use pvault_core::types::TaxId;
use std::borrow::Cow;

/// Per-vector capacity ceiling (`8 MiB`) enforced when clamping reusable worker-local
/// arenas after processing an oversized giant superfamily.
pub(super) const REUSABLE_ARENA_CLAMP_BYTES: usize = 8 * 1024 * 1024;

const EMPTY_SLOT: u32 = u32::MAX;
const NO_CHUNK: u32 = u32::MAX;

#[inline]
pub(super) fn clamp_reusable_vec<T>(v: &mut Vec<T>, max_bytes: usize) {
    v.clear();
    let elem_size = core::mem::size_of::<T>().max(1);
    let max_elems = max_bytes / elem_size;
    if v.capacity() > max_elems {
        v.shrink_to(max_elems);
    }
}

/// Returns `true` for all ASCII whitespace bytes matched by `char::is_whitespace`
/// (`' '`, `'\t'`, `'\n'`, `'\x0B'`, `'\x0C'`, `'\r'`).
#[inline]
pub(super) const fn is_stockholm_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

#[inline]
pub(super) fn trim_stockholm_ws_start(mut s: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = s.split_first() {
        if is_stockholm_ws(first) {
            s = rest;
        } else {
            break;
        }
    }
    s
}

#[inline]
pub(super) fn trim_stockholm_ws(mut s: &[u8]) -> &[u8] {
    s = trim_stockholm_ws_start(s);
    while let Some((&last, rest)) = s.split_last() {
        if is_stockholm_ws(last) {
            s = rest;
        } else {
            break;
        }
    }
    s
}

/// Splits the leading non-whitespace token and remaining bytes (with leading whitespace skipped).
#[inline]
pub(super) fn split_first_ws_token(s: &[u8]) -> Option<(&[u8], &[u8])> {
    let s = trim_stockholm_ws_start(s);
    if s.is_empty() {
        return None;
    }
    let mut end = 0usize;
    while end < s.len() && !is_stockholm_ws(s[end]) {
        end += 1;
    }
    let tok = &s[..end];
    let rest = trim_stockholm_ws_start(&s[end..]);
    Some((tok, rest))
}

/// Splits the second whitespace-delimited alignment token on a sequence row using SIMD `memchr3`
/// (`' '`, `'\t'`, `'\r'`) so rows with no trailing tokens scan in one vectorized check while
/// rows containing a 3rd whitespace-separated token truncate identically to `split_whitespace`.
#[inline]
pub(super) fn take_first_aln_token(rest: &[u8]) -> &[u8] {
    if let Some(pos) = memchr::memchr3(b' ', b'\t', b'\r', rest) {
        let prefix = &rest[..pos];
        if let Some(vt_pos) = memchr::memchr2(0x0B, 0x0C, prefix) {
            &prefix[..vt_pos]
        } else {
            prefix
        }
    } else if let Some(vt_pos) = memchr::memchr2(0x0B, 0x0C, rest) {
        &rest[..vt_pos]
    } else {
        rest
    }
}

/// Normalizes raw bytes into guaranteed-valid UTF-8 bytes matching `String::from_utf8_lossy`
/// bit-for-bit, with a zero-allocation ASCII and `simdutf8` fast path.
#[inline]
pub(super) fn normalize_utf8_bytes(raw: &[u8]) -> Cow<'_, [u8]> {
    if raw.is_ascii() || simdutf8::basic::from_utf8(raw).is_ok() {
        Cow::Borrowed(raw)
    } else {
        Cow::Owned(String::from_utf8_lossy(raw).into_owned().into_bytes())
    }
}

/// Normalizes a `#=GF` / `#=GS DE|OS` metadata payload into trimmed UTF-8 bytes matching
/// `String::from_utf8_lossy(raw).trim()` (handling both ASCII and Unicode whitespace).
#[inline]
pub(super) fn normalize_trimmed_metadata_bytes(raw: &[u8]) -> Cow<'_, [u8]> {
    let ascii_trimmed = trim_stockholm_ws(raw);
    if ascii_trimmed.is_ascii() {
        return Cow::Borrowed(ascii_trimmed);
    }
    if let Ok(s) = simdutf8::basic::from_utf8(ascii_trimmed) {
        Cow::Borrowed(s.trim().as_bytes())
    } else {
        let lossy = String::from_utf8_lossy(ascii_trimmed);
        Cow::Owned(lossy.trim().as_bytes().to_vec())
    }
}

#[inline]
fn hash_bytes_fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3_u64);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd_u64);
    h ^= h >> 33;
    h
}

/// Byte-slice `TaxId` extractor (`OX=`, `TaxID=`, `taxid=`, `TaxID:`, `taxid:`) shared by
/// both zero-UTF8 `#=GS` parsing and the public `extract_tax_id(&str)` API.
#[inline]
#[must_use]
pub(super) fn extract_tax_id_bytes(bytes: &[u8]) -> Option<TaxId> {
    if bytes.len() < 4 {
        return None;
    }
    let mut i = 2usize;
    while i < bytes.len() {
        let Some(rel) = memchr::memchr2(b'=', b':', &bytes[i..]) else {
            break;
        };
        let pos = i + rel;
        let next_idx = pos + 1;
        if next_idx >= bytes.len() {
            break;
        }
        let next_b = bytes[next_idx];
        let prev_b = bytes[pos - 1];
        if (!next_b.is_ascii_digit() && !next_b.is_ascii_whitespace())
            || (prev_b != b'X' && prev_b != b'D' && prev_b != b'd')
        {
            i = next_idx;
            continue;
        }
        let b = bytes[pos];
        let matched = if b == b'=' {
            &bytes[pos - 2..pos] == b"OX"
                || (pos >= 5
                    && (&bytes[pos - 5..pos] == b"TaxID" || &bytes[pos - 5..pos] == b"taxid"))
        } else {
            pos >= 5 && (&bytes[pos - 5..pos] == b"TaxID" || &bytes[pos - 5..pos] == b"taxid")
        };
        if matched {
            let mut j = pos + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let mut val = 0u32;
            let mut digits = 0usize;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                val = val
                    .checked_mul(10)?
                    .checked_add(u32::from(bytes[j] - b'0'))?;
                digits += 1;
                j += 1;
            }
            if digits > 0
                && val > 0
                && let Some(t) = TaxId::new(val)
            {
                return Some(t);
            }
        }
        i = pos + 1;
    }
    None
}

/// Extracts a canonical `UniProt` primary accession stem directly from `#=GS ... AC <rest>` bytes.
#[inline]
pub(super) fn parse_gs_uniprot_ac_bytes(rest: &[u8]) -> Option<&[u8]> {
    let mut start = 0usize;
    while start < rest.len() && matches!(rest[start], b';' | b' ' | b'\t') {
        start += 1;
    }
    if start >= rest.len() {
        return None;
    }
    let mut end = start;
    while end < rest.len() && !matches!(rest[end], b';' | b' ' | b'\t') {
        end += 1;
    }
    let first_tok = &rest[start..end];
    let stem_raw = match memchr::memchr(b'.', first_tok) {
        Some(dot) => &first_tok[..dot],
        None => first_tok,
    };
    let stem = trim_stockholm_ws(stem_raw);
    if !stem.is_ascii() {
        return None;
    }
    let stem_str = simdutf8::basic::from_utf8(stem).ok()?;
    pvault_storage::pdom::is_canonical_uniprot_accession(stem_str).then_some(stem)
}

#[inline]
pub(super) fn format_stockholm_member_accession(raw_name: &str, gs_ac: Option<&str>) -> String {
    let trimmed = raw_name.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("sp|")
        || trimmed.starts_with("tr|")
        || trimmed.starts_with("UniRef")
        || trimmed.contains('|')
    {
        return raw_name.to_owned();
    }
    let (base_bytes, _) =
        pvault_storage::metadata::accession::strip_canonical_accession_range_bytes(
            trimmed.as_bytes(),
        );
    let base = &trimmed[..base_bytes.len()];
    let range_suffix = &trimmed[base_bytes.len()..];

    if let Some(rt) = pvault_storage::metadata::global_uniprot_reference() {
        if let Cow::Owned(sprot) = rt.normalize_sprot_accession(trimmed) {
            return sprot;
        }
        if let Some(ac) = gs_ac
            && let Some(rec) = rt.lookup_by_token(ac)
        {
            let primary = rec.primary_acc.as_str();
            let entry = rec.entry_name.as_str();
            if !primary.is_empty() && !entry.is_empty() {
                return format!("sp|{primary}|{entry}{range_suffix}");
            }
        }
    }

    if let Some(ac) = gs_ac {
        let base_no_ver = base.split('.').next().unwrap_or(base);
        if !base_no_ver.is_empty() && !base_no_ver.eq_ignore_ascii_case(ac) {
            return format!("tr|{ac}|{base_no_ver}{range_suffix}");
        }
    }
    raw_name.to_owned()
}

#[inline]
pub(super) fn canonical_domain_instance_key(acc: &str) -> String {
    let (_, range) =
        pvault_storage::metadata::accession::strip_canonical_accession_range_bytes(acc.as_bytes());
    let ref_table = pvault_storage::metadata::global_uniprot_reference();
    let stem = pvault_storage::pdom::resolve_canonical_protein_stem(acc, ref_table.as_deref());
    match range {
        Some(r) => format!("{stem}/{}-{}", r.start, r.end()),
        None => stem.to_owned(),
    }
}

/// Flat 1D CSR arena of validated UTF-8 sequence names (`bytes` + `offsets`), eliminating
/// per-sequence `String` heap allocations inside `StockholmBlockBuilder` and `RawStockholmBlock`.
pub(super) struct FlatNameArena {
    pub(super) bytes: Vec<u8>,
    pub(super) offsets: Vec<u32>,
}

impl Default for FlatNameArena {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatNameArena {
    pub(super) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            offsets: vec![0],
        }
    }

    pub(super) fn with_capacity(num_seqs: usize, approx_bytes: usize) -> Self {
        let mut offsets = Vec::with_capacity(num_seqs.saturating_add(1));
        offsets.push(0);
        Self {
            bytes: Vec::with_capacity(approx_bytes),
            offsets,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(super) fn estimated_bytes(&self) -> usize {
        self.bytes.len() + self.offsets.len() * 4
    }

    #[inline]
    pub(super) fn push_normalized_bytes(&mut self, norm_utf8: &[u8]) -> anyhow::Result<()> {
        self.bytes.extend_from_slice(norm_utf8);
        self.offsets.push(u32::try_from(self.bytes.len())?);
        Ok(())
    }

    pub(super) fn append_arena(&mut self, other: &Self) -> anyhow::Result<()> {
        if other.is_empty() {
            return Ok(());
        }
        let base = u32::try_from(self.bytes.len())?;
        self.bytes.extend_from_slice(&other.bytes);
        let _ = u32::try_from(self.bytes.len())?;
        self.offsets.reserve(other.len());
        for &off in &other.offsets[1..] {
            let shifted = base
                .checked_add(off)
                .ok_or_else(|| anyhow::anyhow!("Stockholm sequence name arena exceeds 4 GiB"))?;
            self.offsets.push(shifted);
        }
        Ok(())
    }

    #[inline]
    pub(super) fn get_bytes(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        &self.bytes[s..e]
    }

    #[inline]
    pub(super) fn get_str(&self, idx: usize) -> &str {
        simdutf8::basic::from_utf8(self.get_bytes(idx)).unwrap_or("")
    }

    #[inline]
    pub(super) fn first_bytes(&self) -> Option<&[u8]> {
        (!self.is_empty()).then(|| self.get_bytes(0))
    }

    #[inline]
    pub(super) fn contains_bytes(&self, needle: &[u8]) -> bool {
        self.contains_bytes_from(0, needle)
    }

    #[inline]
    pub(super) fn contains_bytes_from(&self, start_idx: usize, needle: &[u8]) -> bool {
        let needle_len = needle.len();
        let n = self.len();
        for idx in start_idx..n {
            let s = self.offsets[idx] as usize;
            let e = self.offsets[idx + 1] as usize;
            if e - s == needle_len && &self.bytes[s..e] == needle {
                return true;
            }
        }
        false
    }

    pub(super) fn clear_and_clamp(&mut self) {
        clamp_reusable_vec(&mut self.bytes, REUSABLE_ARENA_CLAMP_BYTES);
        clamp_reusable_vec(&mut self.offsets, REUSABLE_ARENA_CLAMP_BYTES);
        self.offsets.push(0);
    }

    pub(super) fn take_reusable(&mut self) -> Self {
        Self {
            bytes: std::mem::take(&mut self.bytes),
            offsets: std::mem::replace(&mut self.offsets, vec![0]),
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct FlatGsEntry {
    key_hash: u64,
    key_start: u32,
    key_len: u32,
    desc_head: u32,
    desc_tail: u32,
    desc_total_len: u32,
    ac_start: u32,
    ac_len: u32,
    tax_id: Option<TaxId>,
}

#[derive(Copy, Clone, Debug)]
struct DescChunk {
    start: u32,
    len: u32,
    next: u32,
}

/// Flat byte-arena + open-addressing hash table storing Stockholm `#=GS` annotations
/// (`DE`, `OS`, `AC`, `OX=`) with zero per-sequence heap `String` allocations.
#[derive(Default)]
pub(super) struct FlatGsTable {
    entries: Vec<FlatGsEntry>,
    desc_chunks: Vec<DescChunk>,
    key_bytes: Vec<u8>,
    desc_bytes: Vec<u8>,
    ac_bytes: Vec<u8>,
    slots: Vec<u32>,
}

impl FlatGsTable {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn with_capacity(num_entries: usize) -> Self {
        let cap_slots = num_entries
            .saturating_mul(2)
            .max(16)
            .checked_next_power_of_two()
            .unwrap_or(16);
        Self {
            entries: Vec::with_capacity(num_entries),
            desc_chunks: Vec::with_capacity(num_entries),
            key_bytes: Vec::with_capacity(num_entries.saturating_mul(24)),
            desc_bytes: Vec::with_capacity(num_entries.saturating_mul(48)),
            ac_bytes: Vec::with_capacity(num_entries.saturating_mul(12)),
            slots: if num_entries == 0 {
                Vec::new()
            } else {
                vec![EMPTY_SLOT; cap_slots]
            },
        }
    }

    #[inline]
    pub(super) fn estimated_bytes(&self) -> usize {
        self.entries.len() * core::mem::size_of::<FlatGsEntry>()
            + self.desc_chunks.len() * core::mem::size_of::<DescChunk>()
            + self.key_bytes.len()
            + self.desc_bytes.len()
            + self.ac_bytes.len()
            + self.slots.len() * 4
    }

    pub(super) fn clear_and_clamp(&mut self) {
        clamp_reusable_vec(&mut self.entries, REUSABLE_ARENA_CLAMP_BYTES);
        clamp_reusable_vec(&mut self.desc_chunks, REUSABLE_ARENA_CLAMP_BYTES);
        clamp_reusable_vec(&mut self.key_bytes, REUSABLE_ARENA_CLAMP_BYTES);
        clamp_reusable_vec(&mut self.desc_bytes, REUSABLE_ARENA_CLAMP_BYTES);
        clamp_reusable_vec(&mut self.ac_bytes, REUSABLE_ARENA_CLAMP_BYTES);
        clamp_reusable_vec(&mut self.slots, REUSABLE_ARENA_CLAMP_BYTES);
    }

    pub(super) fn take_reusable(&mut self) -> Self {
        std::mem::take(self)
    }

    fn rehash(&mut self, new_slot_count: usize) {
        let cap = new_slot_count.max(16).next_power_of_two();
        self.slots.clear();
        self.slots.resize(cap, EMPTY_SLOT);
        let mask = cap - 1;
        for (idx, entry) in self.entries.iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "entries.len() is bounded by u32 via checked insertion"
            )]
            let entry_idx = idx as u32;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "mask < cap <= usize::MAX; masking hash extracts low slot index bits"
            )]
            let mut slot = (entry.key_hash as usize) & mask;
            while self.slots[slot] != EMPTY_SLOT {
                slot = (slot + 1) & mask;
            }
            self.slots[slot] = entry_idx;
        }
    }

    #[inline]
    fn find_entry_idx(&self, key: &[u8], key_hash: u64) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mask < slots.len() <= usize::MAX; masking hash extracts low slot index bits"
        )]
        let mut slot = (key_hash as usize) & mask;
        loop {
            let cur = self.slots[slot];
            if cur == EMPTY_SLOT {
                return None;
            }
            let idx = cur as usize;
            let e = self.entries[idx];
            if e.key_hash == key_hash && e.key_len as usize == key.len() {
                let s = e.key_start as usize;
                if &self.key_bytes[s..s + key.len()] == key {
                    return Some(idx);
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    fn get_or_insert_entry(&mut self, key: &[u8]) -> anyhow::Result<usize> {
        let key_hash = hash_bytes_fnv1a(key);
        if let Some(idx) = self.find_entry_idx(key, key_hash) {
            return Ok(idx);
        }
        let next_entries = self.entries.len() + 1;
        if self.slots.is_empty() || next_entries.saturating_mul(2) > self.slots.len() {
            let new_cap = (self.slots.len().max(16)).saturating_mul(2);
            self.rehash(new_cap);
        }
        let key_start = u32::try_from(self.key_bytes.len())?;
        let key_len = u32::try_from(key.len())?;
        self.key_bytes.extend_from_slice(key);
        let _ = u32::try_from(self.key_bytes.len())?;
        let entry_idx_u32 = u32::try_from(self.entries.len())?;
        if entry_idx_u32 == EMPTY_SLOT {
            anyhow::bail!("Stockholm #=GS entry count overflow");
        }
        self.entries.push(FlatGsEntry {
            key_hash,
            key_start,
            key_len,
            desc_head: NO_CHUNK,
            desc_tail: NO_CHUNK,
            desc_total_len: 0,
            ac_start: 0,
            ac_len: 0,
            tax_id: None,
        });
        let mask = self.slots.len() - 1;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mask < slots.len() <= usize::MAX; masking hash extracts low slot index bits"
        )]
        let mut slot = (key_hash as usize) & mask;
        while self.slots[slot] != EMPTY_SLOT {
            slot = (slot + 1) & mask;
        }
        self.slots[slot] = entry_idx_u32;
        Ok(entry_idx_u32 as usize)
    }

    /// Parses one `#=GS <seq_name> <feat> <rest>` payload (after stripping `#=GS `) directly on
    /// raw bytes, decoding UTF-8 solely on `DE`/`OS` descriptions and non-ASCII sequence names.
    pub(super) fn parse_gs_line_bytes(&mut self, gs: &[u8]) -> anyhow::Result<()> {
        let Some((seq_name_raw, after_name)) = split_first_ws_token(gs) else {
            return Ok(());
        };
        let Some((feat, after_feat)) = split_first_ws_token(after_name) else {
            return Ok(());
        };
        let rest_ascii = trim_stockholm_ws(after_feat);
        let is_de_os = feat == b"DE" || feat == b"OS";
        let parsed_ac = (feat == b"AC")
            .then(|| parse_gs_uniprot_ac_bytes(rest_ascii))
            .flatten();
        let tax = extract_tax_id_bytes(rest_ascii);
        if !is_de_os && tax.is_none() && parsed_ac.is_none() {
            return Ok(());
        }
        let key_norm = normalize_utf8_bytes(seq_name_raw);
        let desc_norm = if is_de_os {
            normalize_trimmed_metadata_bytes(after_feat)
        } else {
            Cow::Borrowed(&[][..])
        };
        self.upsert_normalized(
            key_norm.as_ref(),
            is_de_os,
            desc_norm.as_ref(),
            tax,
            parsed_ac,
        )
    }

    pub(super) fn upsert_normalized(
        &mut self,
        key_norm: &[u8],
        is_de_os: bool,
        desc_norm: &[u8],
        tax: Option<TaxId>,
        ac_norm: Option<&[u8]>,
    ) -> anyhow::Result<()> {
        let idx = self.get_or_insert_entry(key_norm)?;
        if is_de_os {
            self.append_description(idx, desc_norm)?;
        }
        if let Some(t) = tax {
            self.entries[idx].tax_id = Some(t);
        }
        if let Some(ac) = ac_norm
            && !ac.is_empty()
        {
            let ac_start = u32::try_from(self.ac_bytes.len())?;
            let ac_len = u32::try_from(ac.len())?;
            self.ac_bytes.extend_from_slice(ac);
            let _ = u32::try_from(self.ac_bytes.len())?;
            self.entries[idx].ac_start = ac_start;
            self.entries[idx].ac_len = ac_len;
        }
        Ok(())
    }

    fn append_description(&mut self, entry_idx: usize, desc_norm: &[u8]) -> anyhow::Result<()> {
        let cur_total = self.entries[entry_idx].desc_total_len;
        if cur_total == 0 {
            if desc_norm.is_empty() {
                return Ok(());
            }
            let start = u32::try_from(self.desc_bytes.len())?;
            let len = u32::try_from(desc_norm.len())?;
            self.desc_bytes.extend_from_slice(desc_norm);
            let _ = u32::try_from(self.desc_bytes.len())?;
            let chunk_idx = u32::try_from(self.desc_chunks.len())?;
            if chunk_idx == NO_CHUNK {
                anyhow::bail!("Stockholm #=GS description chunk overflow");
            }
            self.desc_chunks.push(DescChunk {
                start,
                len,
                next: NO_CHUNK,
            });
            self.entries[entry_idx].desc_head = chunk_idx;
            self.entries[entry_idx].desc_tail = chunk_idx;
            self.entries[entry_idx].desc_total_len = len;
            return Ok(());
        }

        // Preserve exact legacy separator semantics: whenever `description` was non-empty,
        // append `' '` followed by `desc_norm` (even if `desc_norm` is empty).
        let add_len = u32::try_from(1usize.saturating_add(desc_norm.len()))?;
        let new_total = cur_total
            .checked_add(add_len)
            .ok_or_else(|| anyhow::anyhow!("Stockholm #=GS description exceeds 4 GiB"))?;
        let tail_idx = self.entries[entry_idx].desc_tail as usize;
        let tail_end =
            (self.desc_chunks[tail_idx].start as usize) + (self.desc_chunks[tail_idx].len as usize);

        if tail_end == self.desc_bytes.len() {
            // Fast path: consecutive DE/OS lines coalesce in-place onto the tail chunk.
            self.desc_bytes.push(b' ');
            self.desc_bytes.extend_from_slice(desc_norm);
            let _ = u32::try_from(self.desc_bytes.len())?;
            self.desc_chunks[tail_idx].len = self.desc_chunks[tail_idx]
                .len
                .checked_add(add_len)
                .ok_or_else(|| anyhow::anyhow!("Stockholm #=GS chunk length overflow"))?;
            self.entries[entry_idx].desc_total_len = new_total;
            return Ok(());
        }

        let start = u32::try_from(self.desc_bytes.len())?;
        self.desc_bytes.push(b' ');
        self.desc_bytes.extend_from_slice(desc_norm);
        let _ = u32::try_from(self.desc_bytes.len())?;
        let new_chunk_idx = u32::try_from(self.desc_chunks.len())?;
        if new_chunk_idx == NO_CHUNK {
            anyhow::bail!("Stockholm #=GS description chunk overflow");
        }
        self.desc_chunks.push(DescChunk {
            start,
            len: add_len,
            next: NO_CHUNK,
        });
        self.desc_chunks[tail_idx].next = new_chunk_idx;
        self.entries[entry_idx].desc_tail = new_chunk_idx;
        self.entries[entry_idx].desc_total_len = new_total;
        Ok(())
    }

    #[inline]
    pub(super) fn uniprot_ac(&self, raw_name: &str) -> Option<&str> {
        let key = raw_name.as_bytes();
        let idx = self.find_entry_idx(key, hash_bytes_fnv1a(key))?;
        let e = self.entries[idx];
        if e.ac_len == 0 {
            return None;
        }
        let s = e.ac_start as usize;
        let slice = &self.ac_bytes[s..s + e.ac_len as usize];
        simdutf8::basic::from_utf8(slice).ok()
    }

    pub(super) fn write_entry_desc_bytes(&self, entry_idx: usize, out: &mut Vec<u8>) {
        let e = self.entries[entry_idx];
        if e.desc_total_len == 0 || e.desc_head == NO_CHUNK {
            return;
        }
        out.reserve(e.desc_total_len as usize);
        let mut cur = e.desc_head;
        while cur != NO_CHUNK {
            let ch = self.desc_chunks[cur as usize];
            let s = ch.start as usize;
            out.extend_from_slice(&self.desc_bytes[s..s + ch.len as usize]);
            cur = ch.next;
        }
    }

    pub(super) fn lookup_for_spool(
        &self,
        raw_name: &[u8],
    ) -> Option<(usize, Option<TaxId>, &[u8])> {
        let idx = self.find_entry_idx(raw_name, hash_bytes_fnv1a(raw_name))?;
        let e = self.entries[idx];
        let ac = if e.ac_len == 0 {
            &[][..]
        } else {
            let s = e.ac_start as usize;
            &self.ac_bytes[s..s + e.ac_len as usize]
        };
        Some((idx, e.tax_id, ac))
    }

    /// Resolves `(enriched_accession, description, tax_id)` for `raw_name` identically to
    /// legacy `StockholmGsAnnotation::into_resolved_header`.
    pub(super) fn resolve_header(&self, raw_name: &str) -> (String, String, Option<TaxId>) {
        let key = raw_name.as_bytes();
        let Some(idx) = self.find_entry_idx(key, hash_bytes_fnv1a(key)) else {
            let enriched_acc = format_stockholm_member_accession(raw_name, None);
            let tax =
                pvault_storage::metadata::extract_uniprot_mnemonic_tax_id(raw_name).or_else(|| {
                    pvault_storage::metadata::extract_uniprot_mnemonic_tax_id(&enriched_acc)
                });
            return (enriched_acc, String::new(), tax);
        };
        let e = self.entries[idx];
        let ac_opt = if e.ac_len == 0 {
            None
        } else {
            let s = e.ac_start as usize;
            simdutf8::basic::from_utf8(&self.ac_bytes[s..s + e.ac_len as usize]).ok()
        };
        let desc = if e.desc_total_len == 0 || e.desc_head == NO_CHUNK {
            String::new()
        } else {
            let mut buf = Vec::with_capacity(e.desc_total_len as usize);
            self.write_entry_desc_bytes(idx, &mut buf);
            String::from_utf8(buf).unwrap_or_default()
        };
        let enriched_acc = format_stockholm_member_accession(raw_name, ac_opt);
        let tax = e
            .tax_id
            .filter(|t| t.get() > 0)
            .or_else(|| extract_tax_id_bytes(desc.as_bytes()))
            .or_else(|| pvault_storage::metadata::extract_uniprot_mnemonic_tax_id(raw_name))
            .or_else(|| pvault_storage::metadata::extract_uniprot_mnemonic_tax_id(&enriched_acc));
        (enriched_acc, desc, tax)
    }
}

#[derive(Copy, Clone, Debug)]
struct FlatGsEvent {
    key_start: u32,
    key_len: u32,
    desc_start: u32,
    desc_len: u32,
    ac_start: u32,
    ac_len: u32,
    tax_id: Option<TaxId>,
    is_de_os: bool,
}

/// Lossless flat `#=GS` event log used inside parallel `PartialChunkParse` workers so
/// empty `DE`/`OS` lines and key normalization replay identically across slice boundaries.
#[derive(Default)]
pub(super) struct FlatGsEventArena {
    bytes: Vec<u8>,
    events: Vec<FlatGsEvent>,
}

impl FlatGsEventArena {
    pub(super) fn parse_gs_line_bytes(&mut self, gs: &[u8]) -> anyhow::Result<()> {
        let Some((seq_name_raw, after_name)) = split_first_ws_token(gs) else {
            return Ok(());
        };
        let Some((feat, after_feat)) = split_first_ws_token(after_name) else {
            return Ok(());
        };
        let rest_ascii = trim_stockholm_ws(after_feat);
        let is_de_os = feat == b"DE" || feat == b"OS";
        let parsed_ac = (feat == b"AC")
            .then(|| parse_gs_uniprot_ac_bytes(rest_ascii))
            .flatten();
        let tax = extract_tax_id_bytes(rest_ascii);
        if !is_de_os && tax.is_none() && parsed_ac.is_none() {
            return Ok(());
        }
        let key_norm = normalize_utf8_bytes(seq_name_raw);
        let key_start = u32::try_from(self.bytes.len())?;
        let key_len = u32::try_from(key_norm.len())?;
        self.bytes.extend_from_slice(key_norm.as_ref());

        let (desc_start, desc_len) = if is_de_os {
            let desc_norm = normalize_trimmed_metadata_bytes(after_feat);
            let s = u32::try_from(self.bytes.len())?;
            let l = u32::try_from(desc_norm.len())?;
            self.bytes.extend_from_slice(desc_norm.as_ref());
            (s, l)
        } else {
            (0, 0)
        };

        let (ac_start, ac_len) = if let Some(ac) = parsed_ac {
            let s = u32::try_from(self.bytes.len())?;
            let l = u32::try_from(ac.len())?;
            self.bytes.extend_from_slice(ac);
            (s, l)
        } else {
            (0, 0)
        };
        let _ = u32::try_from(self.bytes.len())?;

        self.events.push(FlatGsEvent {
            key_start,
            key_len,
            desc_start,
            desc_len,
            ac_start,
            ac_len,
            tax_id: tax,
            is_de_os,
        });
        Ok(())
    }

    pub(super) fn replay_into(&self, table: &mut FlatGsTable) -> anyhow::Result<()> {
        for &ev in &self.events {
            let ks = ev.key_start as usize;
            let key = &self.bytes[ks..ks + ev.key_len as usize];
            let desc = if ev.is_de_os {
                let ds = ev.desc_start as usize;
                &self.bytes[ds..ds + ev.desc_len as usize]
            } else {
                &[][..]
            };
            let ac = if ev.ac_len > 0 {
                let acs = ev.ac_start as usize;
                Some(&self.bytes[acs..acs + ev.ac_len as usize])
            } else {
                None
            };
            table.upsert_normalized(key, ev.is_de_os, desc, ev.tax_id, ac)?;
        }
        Ok(())
    }
}
