//! Zero-copy `.pdom` (`PVDOM23`) domain architecture sidecar parser, normalized `DomainLocusId`
//! connected-component builder, per-family `[p10, p50]` domain length table, flat-arena protein
//! stem interner, and streaming atomic writer (`pvault_storage::pdom`).

use crate::backend::{LocalMmapStorage, VaultStorage};
use crate::format::{
    CACHE_LINE_ALIGN, IntegrityPolicy, PinnedIndexView, RawHeader, align_up,
    compute_sidecar_header_crc32c, dom_sidecar_companion_path, validate_sidecar_header,
};
use crate::metadata::{MetadataIndex, UniProtReferenceTable};
use crate::spool::{StagingTargetGuard, staging_path, sync_parent_dir};
use core::hash::Hasher;
use core::ops::Range;
use memmap2::Mmap;
use pvault_core::types::{
    CanonicalSpan1, DomainLocusId, FamilyId, PDOM_FLAG_PROTEIN_CSR, PVDOM_SIDECAR_MAGIC, PfamTier,
    RawCanonicalDomainLocus, RawDomSidecarDirectory, SectionKind, SeqId, SidecarHeader,
    SidecarKind,
};
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Seek, SeekFrom, Write};
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};

/// Flat-arena canonical protein stem interner mapping unique `UniProt` protein stems (`&[u8]`)
/// to monotonic dense `protein_id: u32` ordinals (`0..num_proteins`, `INV-PFAM39-RAM-BUDGET-2`).
///
/// Stores all unique stem byte slices in one contiguous `Vec<u8>` indexed by `offsets: Vec<u64>`
/// and an open-addressed power-of-two `buckets: Vec<u32>` hash table (`u32::MAX` empty sentinel,
/// `75%` max load factor), eliminating tens of millions of per-key heap allocations during
/// `Pfam-A.full` (`~55M` proteins) ingestion and `pvault refresh-pdom`.
#[derive(Clone, Debug)]
pub struct CompactStemInterner {
    bytes: Vec<u8>,
    offsets: Vec<u64>,
    buckets: Vec<u32>,
}

impl Default for CompactStemInterner {
    fn default() -> Self {
        Self::new()
    }
}

impl CompactStemInterner {
    const EMPTY_BUCKET: u32 = u32::MAX;

    /// Creates an empty interner with zero bucket table allocation until the first stem is interned.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            offsets: vec![0],
            buckets: Vec::new(),
        }
    }

    /// Creates an interner pre-sized for `expected_proteins` unique stems (assuming ~10 bytes/stem).
    #[must_use]
    pub fn with_capacity(expected_proteins: usize) -> Self {
        if expected_proteins == 0 {
            return Self::new();
        }
        let min_buckets = expected_proteins
            .saturating_mul(4)
            .div_ceil(3)
            .max(16)
            .next_power_of_two();
        let mut offsets = Vec::with_capacity(expected_proteins.saturating_add(1));
        offsets.push(0);
        Self {
            bytes: Vec::with_capacity(expected_proteins.saturating_mul(10)),
            offsets,
            buckets: vec![Self::EMPTY_BUCKET; min_buckets],
        }
    }

    /// Number of unique stems currently interned (`0..=u32::MAX - 1`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Returns `true` iff zero stems have been interned.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn hash_stem(stem: &[u8]) -> u64 {
        let mut h = crate::metadata::accession::SpeciesHasher::default();
        h.write(stem);
        let raw = h.finish();
        // Full 64-bit SplitMix64 avalanche prevents consecutive-slot linear-probing
        // primary clustering on sequential `UniProt` stems (`A0Axxxxxxx0..9`).
        h.write_u64(raw);
        h.finish()
    }

    #[inline]
    fn stem_bytes(&self, id: u32) -> &[u8] {
        let idx = id as usize;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Flat stem byte arena offsets are bounded by host usize"
        )]
        let start = self.offsets[idx] as usize;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Flat stem byte arena offsets are bounded by host usize"
        )]
        let end = self.offsets[idx + 1] as usize;
        &self.bytes[start..end]
    }

    fn grow_if_needed(&mut self) {
        let next_count = self.len().saturating_add(1);
        let cap = self.buckets.len();
        if cap > 0 && next_count.saturating_mul(4) <= cap.saturating_mul(3) {
            return;
        }
        let new_cap = cap.saturating_mul(2).max(16).next_power_of_two();
        let mask = new_cap - 1;
        let mut new_buckets = vec![Self::EMPTY_BUCKET; new_cap];
        let count = self.len();
        for id_usize in 0..count {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "intern() enforces count < u32::MAX"
            )]
            let id = id_usize as u32;
            let stem = self.stem_bytes(id);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Bitmasking hash with power-of-two table mask produces a valid bucket index"
            )]
            let mut slot = (Self::hash_stem(stem) as usize) & mask;
            while new_buckets[slot] != Self::EMPTY_BUCKET {
                slot = (slot + 1) & mask;
            }
            new_buckets[slot] = id;
        }
        self.buckets = new_buckets;
    }

    /// Interns `stem`, returning its existing `protein_id` or allocating the next monotonic `u32` ID.
    pub fn intern(&mut self, stem: &[u8]) -> anyhow::Result<u32> {
        self.grow_if_needed();
        let mask = self.buckets.len() - 1;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Bitmasking hash with power-of-two table mask produces a valid bucket index"
        )]
        let mut slot = (Self::hash_stem(stem) as usize) & mask;
        loop {
            let existing = self.buckets[slot];
            if existing == Self::EMPTY_BUCKET {
                let next_usize = self.len();
                let next_id = u32::try_from(next_usize)
                    .ok()
                    .filter(|&id| id != Self::EMPTY_BUCKET)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "CompactStemInterner exceeded maximum u32::MAX - 1 unique proteins"
                        )
                    })?;
                self.bytes.extend_from_slice(stem);
                self.offsets.push(self.bytes.len() as u64);
                self.buckets[slot] = next_id;
                return Ok(next_id);
            }
            if self.stem_bytes(existing) == stem {
                return Ok(existing);
            }
            slot = (slot + 1) & mask;
        }
    }
}

#[inline]
const fn is_upper_alnum(b: u8) -> bool {
    b.is_ascii_uppercase() || b.is_ascii_digit()
}

#[inline]
const fn is_non_opq_upper(b: u8) -> bool {
    b.is_ascii_uppercase() && !matches!(b, b'O' | b'P' | b'Q')
}

/// Returns `true` iff `s` matches the official 6- or 10-character `UniProtKB` accession syntax
/// (`[OPQ][0-9][A-Z0-9]{3}[0-9]` or `[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}`).
#[inline]
#[must_use]
pub const fn is_canonical_uniprot_accession(s: &str) -> bool {
    let b = s.as_bytes();
    match b.len() {
        6 => {
            let opq_form = matches!(b[0], b'O' | b'P' | b'Q')
                && b[1].is_ascii_digit()
                && is_upper_alnum(b[2])
                && is_upper_alnum(b[3])
                && is_upper_alnum(b[4])
                && b[5].is_ascii_digit();
            let alpha_form = is_non_opq_upper(b[0])
                && b[1].is_ascii_digit()
                && b[2].is_ascii_uppercase()
                && is_upper_alnum(b[3])
                && is_upper_alnum(b[4])
                && b[5].is_ascii_digit();
            opq_form || alpha_form
        }
        10 => {
            is_non_opq_upper(b[0])
                && b[1].is_ascii_digit()
                && b[2].is_ascii_uppercase()
                && is_upper_alnum(b[3])
                && is_upper_alnum(b[4])
                && b[5].is_ascii_digit()
                && b[6].is_ascii_uppercase()
                && is_upper_alnum(b[7])
                && is_upper_alnum(b[8])
                && b[9].is_ascii_digit()
        }
        _ => false,
    }
}

/// Extracts the canonical parent `UniProt` protein stem from an accession string
/// (stripping Pfam `/start-end` domain coordinates, `sp|...|` / `tr|...|` / `UniRef*_` prefixes,
/// `.version` suffixes, and `_<SPECIES>` suffixes whenever the prefix is a canonical 6- or 10-char
/// `UniProtKB` accession such as `A0A023GPK8_9BACT` -> `A0A023GPK8` or `P00533_HUMAN` -> `P00533`).
#[inline]
#[must_use]
pub fn extract_uniprot_protein_stem(acc: &str) -> &str {
    let trimmed = acc.trim();
    let without_range = trimmed.split('/').next().unwrap_or(trimmed);
    let stripped_uniref = without_range
        .strip_prefix("UniRef100_")
        .or_else(|| without_range.strip_prefix("UniRef90_"))
        .or_else(|| without_range.strip_prefix("UniRef50_"))
        .unwrap_or(without_range);
    let core_tok = if let Some(rest) = stripped_uniref
        .strip_prefix("sp|")
        .or_else(|| stripped_uniref.strip_prefix("tr|"))
    {
        rest.split('|').next().unwrap_or(rest)
    } else {
        stripped_uniref
    };
    let no_ver = core_tok.split('.').next().unwrap_or(core_tok);
    if let Some((prefix, species)) = no_ver.split_once('_')
        && !species.is_empty()
        && is_canonical_uniprot_accession(prefix)
    {
        return prefix;
    }
    no_ver
}

/// Resolves the canonical parent protein stem for `acc`, additionally translating Swiss-Prot
/// `<ENTRY>_<SPECIES>` mnemonics (e.g. `"EGFR_HUMAN"`) to their primary accession (`"P00533"`)
/// when `uniprot_ref` is available (`INV-PDOM-LOCUS-COALESCE-1`).
#[inline]
#[must_use]
pub fn resolve_canonical_protein_stem<'a>(
    acc: &'a str,
    uniprot_ref: Option<&'a UniProtReferenceTable>,
) -> &'a str {
    let stem = extract_uniprot_protein_stem(acc);
    if !is_canonical_uniprot_accession(stem)
        && let Some(rt) = uniprot_ref
        && let Some(rec) = rt.lookup_by_token(stem)
        && !rec.primary_acc.as_str().is_empty()
    {
        return rec.primary_acc.as_str();
    }
    stem
}

struct ParsedPdomLocusCsr<'a> {
    seq_to_protein_id: &'a [u32],
    seq_to_locus_id: &'a [DomainLocusId],
    protein_locus_offsets: &'a [u32],
    loci: &'a [RawCanonicalDomainLocus],
    locus_seq_offsets: &'a [u32],
    locus_seq_ids: &'a [u32],
}

impl ParsedPdomLocusCsr<'_> {
    const EMPTY: Self = Self {
        seq_to_protein_id: &[],
        seq_to_locus_id: &[],
        protein_locus_offsets: &[],
        loci: &[],
        locus_seq_offsets: &[],
        locus_seq_ids: &[],
    };
}

fn cast_aligned_pod_slice<'a, T: bytemuck::Pod>(
    raw: &'a [u8],
    offset: u64,
    count: usize,
    label: &str,
) -> anyhow::Result<&'a [T]> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit .pdom section offsets fit in 64-bit host usize"
    )]
    let off = offset as usize;
    if !off.is_multiple_of(CACHE_LINE_ALIGN) {
        anyhow::bail!("Domain sidecar {label} offset {off} is not 64-byte aligned");
    }
    let byte_len = count
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| anyhow::anyhow!("Domain sidecar {label} byte length overflow"))?;
    let bytes = raw
        .get(off..off.saturating_add(byte_len))
        .ok_or_else(|| anyhow::anyhow!("Domain sidecar {label} out of bounds"))?;
    bytemuck::try_cast_slice(bytes)
        .map_err(|e| anyhow::anyhow!("Unaligned Domain sidecar {label} slice: {e}"))
}

fn parse_pdom_locus_csr<'a>(
    raw: &'a [u8],
    dir: &RawDomSidecarDirectory,
    len: usize,
    policy: IntegrityPolicy,
) -> anyhow::Result<ParsedPdomLocusCsr<'a>> {
    if (dir.flags & PDOM_FLAG_PROTEIN_CSR) == 0 {
        return Ok(ParsedPdomLocusCsr::EMPTY);
    }
    let num_proteins = dir.num_proteins as usize;
    let num_loci = dir.num_loci as usize;
    let seq_to_protein_id: &'a [u32] =
        cast_aligned_pod_slice(raw, dir.seq_to_protein_id_offset, len, "seq_to_protein_id")?;
    let seq_to_locus_id: &'a [DomainLocusId] =
        cast_aligned_pod_slice(raw, dir.seq_to_locus_id_offset, len, "seq_to_locus_id")?;
    let protein_locus_offsets: &'a [u32] = cast_aligned_pod_slice(
        raw,
        dir.protein_locus_offsets_offset,
        num_proteins.saturating_add(1),
        "protein_locus_offsets",
    )?;
    if protein_locus_offsets.first().copied() != Some(0) {
        anyhow::bail!("Domain sidecar protein_locus_offsets[0] must be 0");
    }
    let total_prot_loci = *protein_locus_offsets.last().unwrap_or(&0) as usize;
    if total_prot_loci != num_loci {
        anyhow::bail!(
            "Domain sidecar protein_locus_offsets end {total_prot_loci} != num_loci {num_loci}"
        );
    }
    let loci: &'a [RawCanonicalDomainLocus] =
        cast_aligned_pod_slice(raw, dir.loci_offset, num_loci, "loci")?;
    let locus_seq_offsets: &'a [u32] = cast_aligned_pod_slice(
        raw,
        dir.locus_seq_offsets_offset,
        num_loci.saturating_add(1),
        "locus_seq_offsets",
    )?;
    if locus_seq_offsets.first().copied() != Some(0) {
        anyhow::bail!("Domain sidecar locus_seq_offsets[0] must be 0");
    }
    let total_locus_seqs = *locus_seq_offsets.last().unwrap_or(&0) as usize;
    if total_locus_seqs > len {
        anyhow::bail!("Domain sidecar locus_seq_offsets end {total_locus_seqs} > num_seqs {len}");
    }
    let locus_seq_ids: &'a [u32] = cast_aligned_pod_slice(
        raw,
        dir.locus_seq_ids_offset,
        total_locus_seqs,
        "locus_seq_ids",
    )?;

    let csr = ParsedPdomLocusCsr {
        seq_to_protein_id,
        seq_to_locus_id,
        protein_locus_offsets,
        loci,
        locus_seq_offsets,
        locus_seq_ids,
    };
    if policy.should_verify_all() || len <= 65_536 {
        csr.validate_invariants(len, num_proteins, num_loci)?;
    }
    Ok(csr)
}

impl ParsedPdomLocusCsr<'_> {
    fn validate_invariants(
        &self,
        len: usize,
        num_proteins: usize,
        num_loci: usize,
    ) -> anyhow::Result<()> {
        if !self.protein_locus_offsets.windows(2).all(|w| w[0] <= w[1]) {
            anyhow::bail!("Domain sidecar protein_locus_offsets is not monotonic");
        }
        if !self.locus_seq_offsets.windows(2).all(|w| w[0] <= w[1]) {
            anyhow::bail!("Domain sidecar locus_seq_offsets is not monotonic");
        }
        if !self
            .seq_to_protein_id
            .iter()
            .all(|&pid| pid == u32::MAX || (pid as usize) < num_proteins)
        {
            anyhow::bail!("Domain sidecar seq_to_protein_id contains out-of-range protein_id");
        }
        if !self
            .seq_to_locus_id
            .iter()
            .all(|&lid| lid.is_unmapped() || lid.as_usize() < num_loci)
        {
            anyhow::bail!("Domain sidecar seq_to_locus_id contains out-of-range DomainLocusId");
        }
        if !self.loci.iter().all(|loc| {
            (loc.rep_seq_id as usize) < len
                && ((loc.canonical_start_1based == 0 && loc.canonical_end_1based == 0)
                    || (loc.canonical_start_1based >= 1
                        && loc.canonical_start_1based <= loc.canonical_end_1based))
        }) {
            anyhow::bail!("Domain sidecar loci contains invalid rep_seq_id or canonical span");
        }
        if !self.locus_seq_ids.iter().all(|&sid| (sid as usize) < len) {
            anyhow::bail!("Domain sidecar locus_seq_ids contains out-of-range SeqId");
        }
        Ok(())
    }
}

/// Zero-copy view over a `PVDOM23` `.pdom` domain/tier sidecar (`SidecarHeader` +
/// `RawDomSidecarDirectory` + `domain_bounds` + `family_ids` + `tier_masks` + precomputed
/// `Seed`/`Full` tier `RoaringBitmap`s + normalized `ProteinId -> DomainLocusId -> SeqId` CSR +
/// canonical `family_len_p10_p50` table).
#[derive(Copy, Clone, Debug)]
pub struct DomainSidecarView<'a> {
    header: &'a SidecarHeader,
    dir: &'a RawDomSidecarDirectory,
    domain_bounds: &'a [[u16; 2]],
    family_ids: &'a [u32],
    tier_masks: &'a [u8],
    seed_bitmap_bytes: &'a [u8],
    full_bitmap_bytes: &'a [u8],
    seq_to_protein_id: &'a [u32],
    seq_to_locus_id: &'a [DomainLocusId],
    protein_locus_offsets: &'a [u32],
    loci: &'a [RawCanonicalDomainLocus],
    locus_seq_offsets: &'a [u32],
    locus_seq_ids: &'a [u32],
    family_len_p10_p50: &'a [[u16; 2]],
}

impl<'a> DomainSidecarView<'a> {
    /// Parses and validates a `PVDOM23` `.pdom` buffer against the parent `RawHeader`.
    pub fn parse_and_validate(
        raw: &'a [u8],
        parent_header: &RawHeader,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<Self> {
        if let Some(magic) = raw.get(..8)
            && magic != PVDOM_SIDECAR_MAGIC
        {
            let got = String::from_utf8_lossy(magic);
            anyhow::bail!(
                "Domain sidecar (.pdom) magic mismatch: expected PVDOM23, got {got:?} ({magic:?}) — rebuild with `pvault refresh-pdom <vault.pvault>` or re-ingest with `pvault ingest`"
            );
        }
        let (header, _payload) = validate_sidecar_header(
            raw,
            PVDOM_SIDECAR_MAGIC,
            SidecarKind::DomainTable,
            parent_header,
            policy,
        )?;
        if raw.len() < 192 {
            anyhow::bail!("Domain sidecar (.pdom) too small for RawDomSidecarDirectory");
        }
        let dir: &'a RawDomSidecarDirectory = bytemuck::try_from_bytes(&raw[64..192])
            .map_err(|e| anyhow::anyhow!("Unaligned RawDomSidecarDirectory: {e}"))?;
        if dir.reserved != 0 {
            anyhow::bail!(
                "Domain sidecar RawDomSidecarDirectory reserved field must be zero (got {})",
                dir.reserved
            );
        }
        let len = dir.num_seqs as usize;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "num_seqs fits in 64-bit host usize"
        )]
        let expected_seqs = parent_header.num_seqs as usize;
        if len != expected_seqs {
            anyhow::bail!("Domain sidecar num_seqs {len} != parent num_seqs {expected_seqs}");
        }
        let domain_bounds: &'a [[u16; 2]] =
            cast_aligned_pod_slice(raw, dir.domain_bounds_offset, len, "domain_bounds")?;
        let family_ids: &'a [u32] =
            cast_aligned_pod_slice(raw, dir.family_id_offset, len, "family_ids")?;
        let tier_masks: &'a [u8] =
            cast_aligned_pod_slice(raw, dir.tier_mask_offset, len, "tier_masks")?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit .pdom offsets fit in 64-bit host usize"
        )]
        let (seed_off, full_off) = (
            dir.seed_bitmap_offset as usize,
            dir.full_bitmap_offset as usize,
        );
        if !seed_off.is_multiple_of(CACHE_LINE_ALIGN) {
            anyhow::bail!("Domain sidecar seed_bitmap_offset {seed_off} is not 64-byte aligned");
        }
        let seed_bitmap_bytes = raw
            .get(seed_off..seed_off.saturating_add(dir.seed_bitmap_len as usize))
            .ok_or_else(|| anyhow::anyhow!("Domain sidecar seed_bitmap out of bounds"))?;
        let full_bitmap_bytes = raw
            .get(full_off..full_off.saturating_add(dir.full_bitmap_len as usize))
            .ok_or_else(|| anyhow::anyhow!("Domain sidecar full_bitmap out of bounds"))?;
        let csr = parse_pdom_locus_csr(raw, dir, len, policy)?;
        let family_len_p10_p50: &'a [[u16; 2]] = cast_aligned_pod_slice(
            raw,
            dir.family_len_p10_p50_offset,
            dir.num_families as usize,
            "family_len_p10_p50",
        )?;
        if (policy.should_verify_all() || len <= 65_536)
            && !family_len_p10_p50
                .iter()
                .all(|&[p10, p50]| (p10 == 0 && p50 == 0) || (p10 >= 1 && p10 <= p50))
        {
            anyhow::bail!(
                "Domain sidecar family_len_p10_p50 contains invalid quantile bounds (expected [0, 0] or 1 <= p10 <= p50)"
            );
        }
        Ok(Self {
            header,
            dir,
            domain_bounds,
            family_ids,
            tier_masks,
            seed_bitmap_bytes,
            full_bitmap_bytes,
            seq_to_protein_id: csr.seq_to_protein_id,
            seq_to_locus_id: csr.seq_to_locus_id,
            protein_locus_offsets: csr.protein_locus_offsets,
            loci: csr.loci,
            locus_seq_offsets: csr.locus_seq_offsets,
            locus_seq_ids: csr.locus_seq_ids,
            family_len_p10_p50,
        })
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a SidecarHeader {
        self.header
    }

    #[inline]
    #[must_use]
    pub const fn directory(&self) -> &'a RawDomSidecarDirectory {
        self.dir
    }

    #[inline]
    #[must_use]
    pub const fn domain_bounds(&self) -> &'a [[u16; 2]] {
        self.domain_bounds
    }

    #[inline]
    #[must_use]
    pub const fn family_ids(&self) -> &'a [u32] {
        self.family_ids
    }

    #[inline]
    #[must_use]
    pub const fn tier_masks(&self) -> &'a [u8] {
        self.tier_masks
    }

    /// Returns `true` when this `.pdom` sidecar carries the normalized `ProteinId -> DomainLocusId -> SeqId` CSR.
    #[inline]
    #[must_use]
    pub const fn has_protein_csr(&self) -> bool {
        (self.dir.flags & PDOM_FLAG_PROTEIN_CSR) != 0
    }

    /// Returns the number of distinct parent proteins in the CSR (`0` if absent).
    #[inline]
    #[must_use]
    pub const fn num_proteins(&self) -> u32 {
        self.dir.num_proteins
    }

    /// Returns the number of deduplicated canonical domain loci in the CSR (`0` if absent).
    #[inline]
    #[must_use]
    pub const fn num_loci(&self) -> u32 {
        self.dir.num_loci
    }

    /// Returns the dense family table cardinality (`0..num_families`) for `family_len_p10_p50`.
    #[inline]
    #[must_use]
    pub const fn num_families(&self) -> u32 {
        self.dir.num_families
    }

    /// Returns the zero-copy `[[p10, p50]; num_families]` canonical Pfam domain length table.
    #[inline]
    #[must_use]
    pub const fn family_len_p10_p50(&self) -> &'a [[u16; 2]] {
        self.family_len_p10_p50
    }

    /// Returns the precomputed canonical `(p10, p50)` domain residue length bounds for `family_id`
    /// in $O(1)$ directly from the `mmap`'d `.pdom` slice, or `None` if `family_id` is out of
    /// range or has zero valid domain spans.
    #[inline]
    #[must_use]
    pub fn family_canonical_len_bounds(&self, family_id: u32) -> Option<(u16, u16)> {
        let &[p10, p50] = self.family_len_p10_p50.get(family_id as usize)?;
        (p10 > 0 && p10 <= p50).then_some((p10, p50))
    }

    /// Returns the zero-copy slice of all [`RawCanonicalDomainLocus`] records (`[RawCanonicalDomainLocus; num_loci]`).
    #[inline]
    #[must_use]
    pub const fn loci(&self) -> &'a [RawCanonicalDomainLocus] {
        self.loci
    }

    /// Returns the zero-copy `SeqId -> protein_id` slice (`[u32; num_seqs]`), or `&[]` if absent.
    #[inline]
    #[must_use]
    pub const fn seq_to_protein_id(&self) -> &'a [u32] {
        self.seq_to_protein_id
    }

    /// Returns the zero-copy `SeqId -> DomainLocusId` slice (`[DomainLocusId; num_seqs]`), or `&[]` if absent.
    #[inline]
    #[must_use]
    pub const fn seq_to_locus_id(&self) -> &'a [DomainLocusId] {
        self.seq_to_locus_id
    }

    /// Returns the zero-copy `protein_locus_offsets` CSR slice (`[u32; num_proteins + 1]`), or `&[]` if absent.
    #[inline]
    #[must_use]
    pub const fn protein_locus_offsets(&self) -> &'a [u32] {
        self.protein_locus_offsets
    }

    /// Returns the zero-copy `locus_seq_offsets` CSR slice (`[u32; num_loci + 1]`), or `&[]` if absent.
    #[inline]
    #[must_use]
    pub const fn locus_seq_offsets(&self) -> &'a [u32] {
        self.locus_seq_offsets
    }

    /// Returns the flat zero-copy `locus_seq_ids` backing CSR slice across all loci.
    #[inline]
    #[must_use]
    pub const fn all_locus_seq_ids(&self) -> &'a [u32] {
        self.locus_seq_ids
    }

    /// Returns the parent `protein_id` (`0..num_proteins`) for `seq_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn protein_id_for_seq(&self, seq_id: SeqId) -> Option<u32> {
        let &pid = self.seq_to_protein_id.get(seq_id.get() as usize)?;
        (pid < self.dir.num_proteins).then_some(pid)
    }

    /// Returns the canonical [`DomainLocusId`] (`0..num_loci`) for `seq_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn locus_id_for_seq(&self, seq_id: SeqId) -> Option<DomainLocusId> {
        let &lid = self.seq_to_locus_id.get(seq_id.get() as usize)?;
        (!lid.is_unmapped() && lid.get() < self.dir.num_loci).then_some(lid)
    }

    /// Returns the contiguous `0..num_loci` index range of canonical loci belonging to `protein_id`.
    #[inline]
    #[must_use]
    pub fn protein_locus_range(&self, protein_id: u32) -> Range<usize> {
        let idx = protein_id as usize;
        let Some(&start) = self.protein_locus_offsets.get(idx) else {
            return 0..0;
        };
        let Some(&end) = self.protein_locus_offsets.get(idx + 1) else {
            return 0..0;
        };
        let (s, e) = (start as usize, end as usize);
        if s <= e && e <= self.loci.len() {
            s..e
        } else {
            0..0
        }
    }

    /// Returns the N-to-C pre-sorted slice of [`RawCanonicalDomainLocus`] records belonging to `protein_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn protein_loci(&self, protein_id: u32) -> &'a [RawCanonicalDomainLocus] {
        let r = self.protein_locus_range(protein_id);
        self.loci.get(r).unwrap_or(&[])
    }

    /// Returns the priority-ordered (`Seed -> Full -> longest span`) member `SeqId`s of `locus_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn locus_seq_ids(&self, locus_id: DomainLocusId) -> &'a [u32] {
        if locus_id.is_unmapped() {
            return &[];
        }
        let idx = locus_id.as_usize();
        let Some(&start) = self.locus_seq_offsets.get(idx) else {
            return &[];
        };
        let Some(&end) = self.locus_seq_offsets.get(idx + 1) else {
            return &[];
        };
        self.locus_seq_ids
            .get(start as usize..end as usize)
            .unwrap_or(&[])
    }

    /// Resolves the active `(SeqId, Option<CanonicalSpan1>)` for `(locus_idx, locus)` under an
    /// optional `universe_mask` (`None` on full `pfam_a`, `Some(&tier_bm)` on virtual tier views),
    /// returning `None` when zero members of this locus survive `umask` (`INV-PDOM-LOCUS-COALESCE-1`).
    #[inline]
    #[must_use]
    pub fn resolve_active_locus_for_mask(
        &self,
        locus_idx: usize,
        locus: &RawCanonicalDomainLocus,
        umask: Option<&roaring::RoaringBitmap>,
    ) -> Option<(SeqId, Option<CanonicalSpan1>)> {
        match umask {
            None => Some((SeqId::new(locus.rep_seq_id)?, locus.canonical_span())),
            Some(mask) if mask.contains(locus.rep_seq_id) => {
                Some((SeqId::new(locus.rep_seq_id)?, locus.canonical_span()))
            }
            Some(mask) => {
                let lid = DomainLocusId::new(u32::try_from(locus_idx).ok()?)?;
                for &raw_sid in self.locus_seq_ids(lid) {
                    if mask.contains(raw_sid) {
                        let sid = SeqId::new(raw_sid)?;
                        return Some((sid, self.domain_span1_for_seq(sid)));
                    }
                }
                None
            }
        }
    }

    /// Returns the 1-based inclusive `(start, end)` domain residue bounds for `seq_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn domain_bounds_for_seq(&self, seq_id: SeqId) -> Option<(NonZeroU16, NonZeroU16)> {
        let &[s, e] = self.domain_bounds.get(seq_id.get() as usize)?;
        (s <= e).then(|| Some((NonZeroU16::new(s)?, NonZeroU16::new(e)?)))?
    }

    /// Returns the typed 1-based inclusive [`CanonicalSpan1`] for `seq_id` in $O(1)$ (`None` when `[0, 0]`).
    #[inline]
    #[must_use]
    pub fn domain_span1_for_seq(&self, seq_id: SeqId) -> Option<CanonicalSpan1> {
        let &[s, e] = self.domain_bounds.get(seq_id.get() as usize)?;
        CanonicalSpan1::from_raw_1based(s, e)
    }

    /// Returns the `FamilyId` for `seq_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn family_id_for_seq(&self, seq_id: SeqId) -> Option<FamilyId> {
        let &raw = self.family_ids.get(seq_id.get() as usize)?;
        FamilyId::new(raw)
    }

    /// Deserializes the precomputed `RoaringBitmap` of all `SeqId`s matching `tier` (`INV-P2-PFAM-TIERS`, `INV-METADATA-UNCHECKED-ROARING`, `INV-ROARING-INMEM-NONRUN-1`).
    #[must_use]
    pub fn tier_bitmap(&self, tier: PfamTier) -> roaring::RoaringBitmap {
        let bytes = self.tier_bitmap_bytes(tier);
        let mut bm = roaring::RoaringBitmap::deserialize_unchecked_from(bytes).unwrap_or_default();
        bm.remove_run_compression();
        bm
    }

    /// Borrows a zero-copy [`pvault_core::roaring_view::RoaringView`] over the precomputed `tier`
    /// bitmap without allocating or deserializing onto the heap.
    #[inline]
    #[must_use]
    pub fn tier_bitmap_view(
        &self,
        tier: PfamTier,
    ) -> Option<pvault_core::roaring_view::RoaringView<'_>> {
        pvault_core::roaring_view::RoaringView::parse(self.tier_bitmap_bytes(tier))
    }

    #[inline]
    const fn tier_bitmap_bytes(&self, tier: PfamTier) -> &[u8] {
        match tier {
            PfamTier::Seed => self.seed_bitmap_bytes,
            PfamTier::Full => self.full_bitmap_bytes,
        }
    }

    /// Returns the non-bitmap random-access byte spans (`domain_bounds..seed_bitmap_offset` and, when
    /// `PDOM_FLAG_PROTEIN_CSR` is present, `seq_to_protein_id_offset..total_bytes`) eligible for
    /// page-safe interior `MADV_RANDOM` while leaving the middle serialized tier `RoaringBitmap`
    /// region on `MADV_NORMAL` (`INV-MADVISE-PAGE-SAFE-1`, `INV-MADVISE-BITMAP-READAHEAD-1`).
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit .pdom section offsets fit in 64-bit host usize"
    )]
    pub const fn random_access_relative_spans(&self, total_bytes: usize) -> [Range<usize>; 2] {
        let span0 =
            (self.dir.domain_bounds_offset as usize)..(self.dir.seed_bitmap_offset as usize);
        let span1 = if self.has_protein_csr() {
            (self.dir.seq_to_protein_id_offset as usize)..total_bytes
        } else {
            0..0
        };
        [span0, span1]
    }
}

fn serialize_tier_bitmaps(tier_masks: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut seed_bm = roaring::RoaringBitmap::new();
    let mut full_bm = roaring::RoaringBitmap::new();
    let mut seed_run: Option<(u32, u32)> = None;
    let mut full_run: Option<(u32, u32)> = None;
    let push_run =
        |bm: &mut roaring::RoaringBitmap, run: &mut Option<(u32, u32)>, seq_id: u32| match run {
            Some((_, end)) if *end + 1 == seq_id => *end = seq_id,
            Some((start, end)) => {
                bm.insert_range(*start..=*end);
                *run = Some((seq_id, seq_id));
            }
            None => *run = Some((seq_id, seq_id)),
        };
    for (idx, &mask) in tier_masks.iter().enumerate() {
        #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
        let seq_id = idx as u32;
        if PfamTier::Seed.matches_mask(mask) {
            push_run(&mut seed_bm, &mut seed_run, seq_id);
        }
        if PfamTier::Full.matches_mask(mask) {
            push_run(&mut full_bm, &mut full_run, seq_id);
        }
    }
    if let Some((start, end)) = seed_run {
        seed_bm.insert_range(start..=end);
    }
    if let Some((start, end)) = full_run {
        full_bm.insert_range(start..=end);
    }
    let mut seed_bytes = Vec::with_capacity(seed_bm.serialized_size());
    let _ = seed_bm.serialize_into(&mut seed_bytes);
    let mut full_bytes = Vec::with_capacity(full_bm.serialized_size());
    let _ = full_bm.serialize_into(&mut full_bytes);
    (seed_bytes, full_bytes)
}

#[inline]
const fn tier_priority_rank(mask: u8) -> u8 {
    if PfamTier::Seed.matches_mask(mask) {
        0
    } else if PfamTier::Full.matches_mask(mask) {
        1
    } else {
        2
    }
}

#[inline]
fn spans_share_locus(a: [u16; 2], b: [u16; 2]) -> bool {
    let (sa, ea) = (u32::from(a[0]), u32::from(a[1]));
    let (sb, eb) = (u32::from(b[0]), u32::from(b[1]));
    let ov_start = sa.max(sb);
    let ov_end = ea.min(eb);
    if ov_end < ov_start {
        return false;
    }
    let overlap = ov_end - ov_start + 1;
    let min_len = (ea - sa + 1).min(eb - sb + 1);
    2 * overlap >= min_len
}

/// Cohesive borrowed per-sequence column inputs for building a `PVDOM23` `.pdom` sidecar.
#[derive(Copy, Clone, Debug)]
pub struct PdomSidecarColumns<'a> {
    pub domain_bounds: &'a [[u16; 2]],
    pub family_ids: &'a [u32],
    pub tier_masks: &'a [u8],
    pub seq_to_protein_id: &'a [u32],
    pub num_proteins: u32,
}

/// Hard cardinality ceiling for dense `family_len_p10_p50` tables (~64 MiB max) preventing
/// pathological allocation on corrupted sparse `family_id` values near `u32::MAX - 1`.
const MAX_PDOM_FAMILIES: usize = 16_777_216;

/// Computes exact per-family `[p10, p50]` domain residue length quantiles (`end - start + 1` for
/// valid 1-based inclusive spans `1 <= start <= end`) using a flat 1D CSR (`fam_offsets` +
/// `lengths: Vec<u16>`, zero jagged `Vec<Vec<u16>>`) and linear-time `select_nth_unstable`.
///
/// Families with zero valid domain spans receive `[0, 0]`.
fn compute_family_len_p10_p50(
    family_ids: &[u32],
    domain_bounds: &[[u16; 2]],
) -> anyhow::Result<Vec<[u16; 2]>> {
    debug_assert_eq!(family_ids.len(), domain_bounds.len());
    let Some(max_fid) = family_ids
        .iter()
        .copied()
        .filter(|&fid| FamilyId::new(fid).is_some())
        .max()
    else {
        return Ok(Vec::new());
    };
    let num_families_u32 = max_fid.checked_add(1).ok_or_else(|| {
        anyhow::anyhow!("Domain sidecar family_id {max_fid} overflows dense num_families")
    })?;
    let num_families = usize::try_from(num_families_u32)?;
    if num_families > MAX_PDOM_FAMILIES {
        anyhow::bail!(
            "Domain sidecar num_families ({num_families}) exceeds maximum dense bound ({MAX_PDOM_FAMILIES})"
        );
    }

    let mut fam_offsets = vec![0u32; num_families + 1];
    for (&fid, &[s, e]) in family_ids.iter().zip(domain_bounds.iter()) {
        if FamilyId::new(fid).is_some() && s >= 1 && s <= e {
            fam_offsets[fid as usize + 1] += 1;
        }
    }
    for i in 0..num_families {
        fam_offsets[i + 1] += fam_offsets[i];
    }
    let total_valid = fam_offsets[num_families] as usize;
    if total_valid == 0 {
        return Ok(vec![[0u16; 2]; num_families]);
    }

    let mut write_heads = fam_offsets[..num_families].to_vec();
    let mut lengths = vec![0u16; total_valid];
    for (&fid, &[s, e]) in family_ids.iter().zip(domain_bounds.iter()) {
        if FamilyId::new(fid).is_some() && s >= 1 && s <= e {
            let pos = write_heads[fid as usize] as usize;
            lengths[pos] = (e - s) + 1;
            write_heads[fid as usize] += 1;
        }
    }
    drop(write_heads);

    let mut out = vec![[0u16; 2]; num_families];
    for (fid, slot) in out.iter_mut().enumerate() {
        let start = fam_offsets[fid] as usize;
        let end = fam_offsets[fid + 1] as usize;
        let slice = &mut lengths[start..end];
        let k = slice.len();
        if k == 0 {
            continue;
        }
        let p50_idx = usize::try_from(((k - 1) as u64 * 50) / 100)?;
        let p10_idx = usize::try_from(((k - 1) as u64 * 10) / 100)?;
        let (_, &mut p50, _) = slice.select_nth_unstable(p50_idx);
        let p10 = if p10_idx == p50_idx {
            p50
        } else {
            *slice[..p50_idx].select_nth_unstable(p10_idx).1
        };
        *slot = [p10, p50];
    }
    Ok(out)
}

struct BuiltLocusCsr {
    seq_to_locus_id: Vec<u32>,
    protein_locus_offsets: Vec<u32>,
    loci: Vec<RawCanonicalDomainLocus>,
    locus_seq_offsets: Vec<u32>,
    locus_seq_ids: Vec<u32>,
}

/// Reusable per-protein flat scratch buffers eliminating per-locus `Vec<u32>` heap allocations
/// across ~170M loci (`INV-PFAM39-RAM-BUDGET-2`).
#[derive(Default)]
struct LocusBuildScratch {
    uf_parent: Vec<usize>,
    comp_pairs: Vec<(usize, u32)>,
    prot_members: Vec<u32>,
    prot_loci: Vec<(RawCanonicalDomainLocus, Range<usize>)>,
}

impl LocusBuildScratch {
    #[inline]
    fn clear_protein(&mut self) {
        self.prot_members.clear();
        self.prot_loci.clear();
    }

    #[inline]
    fn push_singleton_locus(&mut self, loc: RawCanonicalDomainLocus, sid: u32) {
        let start = self.prot_members.len();
        self.prot_members.push(sid);
        self.prot_loci.push((loc, start..start + 1));
    }
}

fn coalesce_ranged_family_group(
    fam_id: u32,
    sorted_sids: &[u32],
    cols: &PdomSidecarColumns<'_>,
    scratch: &mut LocusBuildScratch,
) {
    let k = sorted_sids.len();
    if k == 0 {
        return;
    }
    if k == 1 {
        let sid = sorted_sids[0];
        let [s, e] = cols.domain_bounds[sid as usize];
        scratch.push_singleton_locus(
            RawCanonicalDomainLocus {
                family_id: fam_id,
                rep_seq_id: sid,
                canonical_start_1based: s,
                canonical_end_1based: e,
                combined_tier_mask: cols.tier_masks[sid as usize],
                reserved: [0; 3],
            },
            sid,
        );
        return;
    }

    scratch.uf_parent.clear();
    scratch.uf_parent.extend(0..k);
    let find_root = |parents: &mut [usize], mut x: usize| -> usize {
        while parents[x] != x {
            let gp = parents[parents[x]];
            parents[x] = gp;
            x = gp;
        }
        x
    };

    for (i, &sid_i) in sorted_sids.iter().enumerate() {
        let bi = cols.domain_bounds[sid_i as usize];
        for (off, &sid_j) in sorted_sids[i + 1..].iter().enumerate() {
            let j = i + 1 + off;
            let bj = cols.domain_bounds[sid_j as usize];
            if bj[0] > bi[1] {
                break;
            }
            if spans_share_locus(bi, bj) {
                let ri = find_root(&mut scratch.uf_parent, i);
                let rj = find_root(&mut scratch.uf_parent, j);
                if ri != rj {
                    scratch.uf_parent[rj.max(ri)] = ri.min(rj);
                }
            }
        }
    }

    scratch.comp_pairs.clear();
    for (idx, &sid) in sorted_sids.iter().enumerate() {
        let root = find_root(&mut scratch.uf_parent, idx);
        scratch.comp_pairs.push((root, sid));
    }
    scratch.comp_pairs.sort_unstable_by_key(|&(root, _)| root);

    let mut start = 0usize;
    while start < k {
        let root = scratch.comp_pairs[start].0;
        let mut end = start + 1;
        while end < k && scratch.comp_pairs[end].0 == root {
            end += 1;
        }
        let mem_start = scratch.prot_members.len();
        for &(_, sid) in &scratch.comp_pairs[start..end] {
            scratch.prot_members.push(sid);
        }
        let mem_end = scratch.prot_members.len();
        let members = &mut scratch.prot_members[mem_start..mem_end];
        members.sort_unstable_by_key(|&sid| {
            let [s, e] = cols.domain_bounds[sid as usize];
            let span_len = e.saturating_sub(s).saturating_add(1);
            (
                tier_priority_rank(cols.tier_masks[sid as usize]),
                core::cmp::Reverse(span_len),
                s,
                e,
                sid,
            )
        });
        let rep_sid = members[0];
        let [rep_s, rep_e] = cols.domain_bounds[rep_sid as usize];
        let combined_mask = members
            .iter()
            .fold(0u8, |acc, &sid| acc | cols.tier_masks[sid as usize]);
        scratch.prot_loci.push((
            RawCanonicalDomainLocus {
                family_id: fam_id,
                rep_seq_id: rep_sid,
                canonical_start_1based: rep_s,
                canonical_end_1based: rep_e,
                combined_tier_mask: combined_mask,
                reserved: [0; 3],
            },
            mem_start..mem_end,
        ));
        start = end;
    }
}

fn group_mapped_seqs_by_protein(
    seq_to_protein_id: &[u32],
    num_proteins: u32,
) -> (Vec<u32>, Vec<u32>) {
    let np = num_proteins as usize;
    let mut prot_counts = vec![0u32; np + 1];
    for &pid in seq_to_protein_id {
        if (pid as usize) < np {
            prot_counts[pid as usize + 1] += 1;
        }
    }
    for i in 0..np {
        prot_counts[i + 1] += prot_counts[i];
    }
    let total_mapped = prot_counts[np] as usize;
    let mut write_heads = prot_counts[..np].to_vec();
    let mut prot_sids = vec![0u32; total_mapped];
    for (sid, &pid) in seq_to_protein_id.iter().enumerate() {
        if (pid as usize) < np {
            let pos = write_heads[pid as usize] as usize;
            #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
            {
                prot_sids[pos] = sid as u32;
            }
            write_heads[pid as usize] += 1;
        }
    }
    (prot_counts, prot_sids)
}

fn build_normalized_locus_csr(cols: &PdomSidecarColumns<'_>) -> BuiltLocusCsr {
    let n = cols.tier_masks.len();
    let np = cols.num_proteins as usize;
    let (prot_counts, prot_sids) =
        group_mapped_seqs_by_protein(cols.seq_to_protein_id, cols.num_proteins);
    let total_mapped = prot_sids.len();

    let mut seq_to_locus_id = vec![DomainLocusId::UNMAPPED.get(); n];
    let mut protein_locus_offsets = Vec::with_capacity(np + 1);
    protein_locus_offsets.push(0);
    let mut loci = Vec::with_capacity(total_mapped);
    let mut locus_seq_offsets = Vec::with_capacity(total_mapped + 1);
    locus_seq_offsets.push(0);
    let mut locus_seq_ids = Vec::with_capacity(total_mapped);

    let mut ranged_buf: Vec<u32> = Vec::new();
    let mut scratch = LocusBuildScratch::default();

    for p in 0..np {
        let p_start = prot_counts[p] as usize;
        let p_end = prot_counts[p + 1] as usize;
        ranged_buf.clear();
        scratch.clear_protein();

        for &sid in &prot_sids[p_start..p_end] {
            let [s, e] = cols.domain_bounds[sid as usize];
            let fam_id = cols.family_ids[sid as usize];
            if FamilyId::new(fam_id).is_some() && s >= 1 && s <= e {
                ranged_buf.push(sid);
            } else {
                let (cs, ce) = if s >= 1 && s <= e { (s, e) } else { (0, 0) };
                scratch.push_singleton_locus(
                    RawCanonicalDomainLocus {
                        family_id: fam_id,
                        rep_seq_id: sid,
                        canonical_start_1based: cs,
                        canonical_end_1based: ce,
                        combined_tier_mask: cols.tier_masks[sid as usize],
                        reserved: [0; 3],
                    },
                    sid,
                );
            }
        }

        ranged_buf.sort_unstable_by_key(|&sid| {
            let [s, e] = cols.domain_bounds[sid as usize];
            (cols.family_ids[sid as usize], s, e, sid)
        });
        let mut g_start = 0usize;
        while g_start < ranged_buf.len() {
            let fam_id = cols.family_ids[ranged_buf[g_start] as usize];
            let mut g_end = g_start + 1;
            while g_end < ranged_buf.len() && cols.family_ids[ranged_buf[g_end] as usize] == fam_id
            {
                g_end += 1;
            }
            coalesce_ranged_family_group(fam_id, &ranged_buf[g_start..g_end], cols, &mut scratch);
            g_start = g_end;
        }

        scratch.prot_loci.sort_unstable_by_key(|(loc, _)| {
            (
                loc.canonical_start_1based == 0,
                loc.canonical_start_1based,
                loc.canonical_end_1based,
                loc.family_id,
                loc.rep_seq_id,
            )
        });

        for &(loc, ref mem_range) in &scratch.prot_loci {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "num_loci <= num_seqs < u32::MAX"
            )]
            let locus_idx_u32 = loci.len() as u32;
            loci.push(loc);
            for &sid in &scratch.prot_members[mem_range.clone()] {
                seq_to_locus_id[sid as usize] = locus_idx_u32;
                locus_seq_ids.push(sid);
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "locus_seq_ids.len() <= num_seqs"
            )]
            locus_seq_offsets.push(locus_seq_ids.len() as u32);
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "loci.len() <= num_seqs < u32::MAX"
        )]
        protein_locus_offsets.push(loci.len() as u32);
    }

    BuiltLocusCsr {
        seq_to_locus_id,
        protein_locus_offsets,
        loci,
        locus_seq_offsets,
        locus_seq_ids,
    }
}

struct Crc32cStreamWriter<W: Write> {
    inner: W,
    bytes_written: usize,
    payload_crc: u32,
}

impl<W: Write> Crc32cStreamWriter<W> {
    const ZERO_PAD: [u8; CACHE_LINE_ALIGN] = [0u8; CACHE_LINE_ALIGN];

    fn new(inner: W) -> Self {
        Self {
            inner,
            bytes_written: 0,
            payload_crc: 0,
        }
    }

    fn write_header_placeholder(&mut self) -> anyhow::Result<()> {
        self.inner.write_all(&Self::ZERO_PAD)?;
        self.bytes_written += Self::ZERO_PAD.len();
        Ok(())
    }

    fn write_payload(&mut self, data: &[u8]) -> anyhow::Result<()> {
        self.payload_crc = crc32c::crc32c_append(self.payload_crc, data);
        self.inner.write_all(data)?;
        self.bytes_written += data.len();
        Ok(())
    }

    fn pad_to_offset(&mut self, target_offset: usize) -> anyhow::Result<()> {
        debug_assert!(target_offset >= self.bytes_written);
        let mut remaining = target_offset.saturating_sub(self.bytes_written);
        while remaining > 0 {
            let chunk = remaining.min(Self::ZERO_PAD.len());
            self.write_payload(&Self::ZERO_PAD[..chunk])?;
            remaining -= chunk;
        }
        Ok(())
    }
}

struct PdomLayout {
    dir: RawDomSidecarDirectory,
    total_end: usize,
}

#[derive(Copy, Clone)]
struct PdomLayoutSizes {
    num_seqs: usize,
    num_proteins: u32,
    num_families: usize,
    seed_len: usize,
    full_len: usize,
}

fn compute_pdom_layout(sizes: PdomLayoutSizes, csr: &BuiltLocusCsr) -> anyhow::Result<PdomLayout> {
    let n = sizes.num_seqs;
    let num_seqs = u32::try_from(n)?;
    let num_loci = u32::try_from(csr.loci.len())?;
    let num_families = u32::try_from(sizes.num_families)?;
    let seed_bitmap_len = u32::try_from(sizes.seed_len)?;
    let full_bitmap_len = u32::try_from(sizes.full_len)?;

    let bounds_off = 192usize;
    let fam_off = align_up(bounds_off + n * 4, CACHE_LINE_ALIGN);
    let mask_off = align_up(fam_off + n * 4, CACHE_LINE_ALIGN);
    let seed_off = align_up(mask_off + n, CACHE_LINE_ALIGN);
    let full_off = align_up(seed_off + sizes.seed_len, 8);
    let seq_to_prot_off = align_up(full_off + sizes.full_len, CACHE_LINE_ALIGN);
    let seq_to_locus_off = align_up(seq_to_prot_off + n * 4, CACHE_LINE_ALIGN);
    let prot_locus_offsets_off = align_up(seq_to_locus_off + n * 4, CACHE_LINE_ALIGN);
    let loci_off = align_up(
        prot_locus_offsets_off + csr.protein_locus_offsets.len() * 4,
        CACHE_LINE_ALIGN,
    );
    let locus_seq_offsets_off = align_up(
        loci_off + csr.loci.len() * core::mem::size_of::<RawCanonicalDomainLocus>(),
        CACHE_LINE_ALIGN,
    );
    let locus_seq_ids_off = align_up(
        locus_seq_offsets_off + csr.locus_seq_offsets.len() * 4,
        CACHE_LINE_ALIGN,
    );
    let family_len_p10_p50_off = align_up(
        locus_seq_ids_off + csr.locus_seq_ids.len() * 4,
        CACHE_LINE_ALIGN,
    );
    let total_end = align_up(
        family_len_p10_p50_off + sizes.num_families * 4,
        CACHE_LINE_ALIGN,
    );

    Ok(PdomLayout {
        dir: RawDomSidecarDirectory {
            num_seqs,
            flags: PDOM_FLAG_PROTEIN_CSR,
            domain_bounds_offset: bounds_off as u64,
            family_id_offset: fam_off as u64,
            tier_mask_offset: mask_off as u64,
            seed_bitmap_offset: seed_off as u64,
            full_bitmap_offset: full_off as u64,
            seed_bitmap_len,
            full_bitmap_len,
            num_proteins: sizes.num_proteins,
            num_loci,
            seq_to_protein_id_offset: seq_to_prot_off as u64,
            seq_to_locus_id_offset: seq_to_locus_off as u64,
            protein_locus_offsets_offset: prot_locus_offsets_off as u64,
            loci_offset: loci_off as u64,
            locus_seq_offsets_offset: locus_seq_offsets_off as u64,
            locus_seq_ids_offset: locus_seq_ids_off as u64,
            family_len_p10_p50_offset: family_len_p10_p50_off as u64,
            num_families,
            reserved: 0,
        },
        total_end,
    })
}

fn build_pdom_sidecar_header(parent_header: &RawHeader, payload_crc32c: u32) -> SidecarHeader {
    #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
    let expected_num_seqs = parent_header.num_seqs as u32;
    let mut hdr = SidecarHeader {
        sidecar_magic: PVDOM_SIDECAR_MAGIC,
        sidecar_kind: SidecarKind::DomainTable as u16,
        section_count: 12,
        parent_p1d_crc32c: parent_header.descriptor(SectionKind::Header).crc32c,
        parent_dataset_uuid: parent_header.dataset_uuid,
        expected_num_seqs,
        flags: PDOM_FLAG_PROTEIN_CSR,
        payload_crc32c,
        header_crc32c: 0,
        reserved: [0; 16],
    };
    hdr.header_crc32c = compute_sidecar_header_crc32c(&hdr);
    hdr
}

fn write_dom_sidecar_to_writer<W: Write + Seek>(
    writer: W,
    parent_header: &RawHeader,
    cols: &PdomSidecarColumns<'_>,
) -> anyhow::Result<(RawDomSidecarDirectory, usize)> {
    debug_assert_eq!(cols.domain_bounds.len(), cols.tier_masks.len());
    debug_assert_eq!(cols.family_ids.len(), cols.tier_masks.len());
    debug_assert_eq!(cols.seq_to_protein_id.len(), cols.tier_masks.len());
    let n = cols.tier_masks.len();

    // Compute and drop temporary flat-CSR length buffers BEFORE `build_normalized_locus_csr`
    // so peak RSS of `.pdom` emission stays unchanged (`INV-PFAM39-RAM-BUDGET-2`).
    let family_len_p10_p50 = compute_family_len_p10_p50(cols.family_ids, cols.domain_bounds)?;
    let (seed_bytes, full_bytes) = serialize_tier_bitmaps(cols.tier_masks);
    let csr = build_normalized_locus_csr(cols);
    let layout = compute_pdom_layout(
        PdomLayoutSizes {
            num_seqs: n,
            num_proteins: cols.num_proteins,
            num_families: family_len_p10_p50.len(),
            seed_len: seed_bytes.len(),
            full_len: full_bytes.len(),
        },
        &csr,
    )?;
    let dir = layout.dir;

    let mut out = Crc32cStreamWriter::new(writer);
    out.write_header_placeholder()?;
    out.write_payload(bytemuck::bytes_of(&dir))?;

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit .pdom offsets fit in 64-bit host usize"
    )]
    let sections: [(usize, &[u8]); 12] = [
        (
            dir.domain_bounds_offset as usize,
            bytemuck::cast_slice(cols.domain_bounds),
        ),
        (
            dir.family_id_offset as usize,
            bytemuck::cast_slice(cols.family_ids),
        ),
        (dir.tier_mask_offset as usize, cols.tier_masks),
        (dir.seed_bitmap_offset as usize, &seed_bytes),
        (dir.full_bitmap_offset as usize, &full_bytes),
        (
            dir.seq_to_protein_id_offset as usize,
            bytemuck::cast_slice(cols.seq_to_protein_id),
        ),
        (
            dir.seq_to_locus_id_offset as usize,
            bytemuck::cast_slice(&csr.seq_to_locus_id),
        ),
        (
            dir.protein_locus_offsets_offset as usize,
            bytemuck::cast_slice(&csr.protein_locus_offsets),
        ),
        (dir.loci_offset as usize, bytemuck::cast_slice(&csr.loci)),
        (
            dir.locus_seq_offsets_offset as usize,
            bytemuck::cast_slice(&csr.locus_seq_offsets),
        ),
        (
            dir.locus_seq_ids_offset as usize,
            bytemuck::cast_slice(&csr.locus_seq_ids),
        ),
        (
            dir.family_len_p10_p50_offset as usize,
            bytemuck::cast_slice(&family_len_p10_p50),
        ),
    ];

    for (offset, bytes) in sections {
        out.pad_to_offset(offset)?;
        out.write_payload(bytes)?;
    }
    out.pad_to_offset(layout.total_end)?;

    let hdr = build_pdom_sidecar_header(parent_header, out.payload_crc);
    let mut inner = out.inner;
    inner.flush()?;
    inner.seek(SeekFrom::Start(0))?;
    inner.write_all(bytemuck::bytes_of(&hdr))?;
    inner.flush()?;
    Ok((dir, layout.total_end))
}

/// Streams a `PVDOM23` `.pdom` domain/tier sidecar directly to `target_pdom` atomically via
/// `<target_pdom>.tmp.<pid>.<nonce>`, `BufWriter<File>`, incremental CRC32C, `File::sync_all()`,
/// `std::fs::rename`, and `sync_parent_dir` — eliminating full-file heap copies (`INV-PFAM39-RAM-BUDGET-2`,
/// `INV-PVAULT-DEPLOY-3`).
pub fn write_dom_sidecar_atomic_streaming(
    target_pdom: &Path,
    parent_header: &RawHeader,
    cols: &PdomSidecarColumns<'_>,
) -> anyhow::Result<PdomUpgradeStats> {
    let pdom_tmp = staging_path(target_pdom);
    let pdom_guard = StagingTargetGuard::new_file(pdom_tmp.clone());
    let (dir, bytes_written) = {
        let f = File::create(&pdom_tmp)?;
        let mut bw = BufWriter::with_capacity(1024 * 1024, f);
        let res = write_dom_sidecar_to_writer(&mut bw, parent_header, cols)?;
        bw.flush()?;
        bw.get_ref().sync_all()?;
        res
    };
    fs::rename(&pdom_tmp, target_pdom)?;
    sync_parent_dir(target_pdom);
    pdom_guard.disarm();
    Ok(PdomUpgradeStats {
        num_seqs: dir.num_seqs,
        num_proteins: dir.num_proteins,
        num_loci: dir.num_loci,
        num_families: dir.num_families,
        bytes_written,
        output_path: target_pdom.to_path_buf(),
    })
}

/// Serializes a `PVDOM23` `.pdom` domain/tier sidecar into an in-memory `Vec<u8>` using the
/// canonical streaming layout writer (`INV-PDOM-LOCUS-COALESCE-1`).
#[must_use]
pub fn build_dom_sidecar_bytes_with_proteins(
    parent_header: &RawHeader,
    domain_bounds: &[[u16; 2]],
    family_ids: &[u32],
    tier_masks: &[u8],
    seq_to_protein_id: &[u32],
    num_proteins: u32,
) -> Vec<u8> {
    let cols = PdomSidecarColumns {
        domain_bounds,
        family_ids,
        tier_masks,
        seq_to_protein_id,
        num_proteins,
    };
    let mut cursor = Cursor::new(Vec::new());
    let _ = write_dom_sidecar_to_writer(&mut cursor, parent_header, &cols);
    cursor.into_inner()
}

/// Persists `bytes` to `target_pdom` atomically and crash-safely via `<target_pdom>.tmp.<pid>.<nonce>`,
/// `File::sync_all()`, `std::fs::rename`, and `sync_parent_dir` (`INV-PVAULT-DEPLOY-3`).
pub fn write_pdom_sidecar_atomic(target_pdom: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let pdom_tmp = staging_path(target_pdom);
    let pdom_guard = StagingTargetGuard::new_file(pdom_tmp.clone());
    {
        let mut f = File::create(&pdom_tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&pdom_tmp, target_pdom)?;
    sync_parent_dir(target_pdom);
    pdom_guard.disarm();
    Ok(())
}

/// Summary telemetry returned by [`upgrade_pdom_sidecar_atomic`] and [`write_dom_sidecar_atomic_streaming`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdomUpgradeStats {
    pub num_seqs: u32,
    pub num_proteins: u32,
    pub num_loci: u32,
    pub num_families: u32,
    pub bytes_written: usize,
    pub output_path: PathBuf,
}

/// Legacy `PVDOM22` magic accepted strictly inside the offline [`upgrade_pdom_sidecar_atomic`]
/// upgrader (`pvault refresh-pdom`) to extract unchanged base columns (`domain_bounds`,
/// `family_ids`, `tier_masks`) when upgrading an on-disk `PVDOM22` sidecar to `PVDOM23` without
/// re-ingesting `.pvault` / `.pvpack`. Never accepted by runtime [`DomainSidecarView`].
const PVDOM22_UPGRADE_SOURCE_MAGIC: [u8; 8] = *b"PVDOM22\0";

struct ExtractedPdomBaseColumns<'a> {
    domain_bounds: &'a [[u16; 2]],
    family_ids: &'a [u32],
    tier_masks: &'a [u8],
}

fn extract_pdom_base_columns_for_upgrade<'a>(
    raw: &'a [u8],
    parent_header: &RawHeader,
) -> anyhow::Result<ExtractedPdomBaseColumns<'a>> {
    if raw.len() < 192 {
        anyhow::bail!(
            "Existing .pdom sidecar too small ({} < 192 bytes)",
            raw.len()
        );
    }
    let expected_magic = if raw.get(..8) == Some(PVDOM22_UPGRADE_SOURCE_MAGIC.as_slice()) {
        PVDOM22_UPGRADE_SOURCE_MAGIC
    } else {
        PVDOM_SIDECAR_MAGIC
    };
    validate_sidecar_header(
        raw,
        expected_magic,
        SidecarKind::DomainTable,
        parent_header,
        IntegrityPolicy::VerifyAllCrc32c,
    )?;
    // Offsets `64..96` (`num_seqs`, `flags`, `domain_bounds_offset`, `family_id_offset`,
    // `tier_mask_offset`) are bit-for-bit identical across `PVDOM22` and `PVDOM23`.
    let num_seqs = u32::from_le_bytes([raw[64], raw[65], raw[66], raw[67]]) as usize;
    let expected_seqs = usize::try_from(parent_header.num_seqs)?;
    if num_seqs != expected_seqs {
        anyhow::bail!("Existing .pdom num_seqs ({num_seqs}) != parent num_seqs ({expected_seqs})");
    }
    let bounds_off = u64::from_le_bytes([
        raw[72], raw[73], raw[74], raw[75], raw[76], raw[77], raw[78], raw[79],
    ]);
    let fam_off = u64::from_le_bytes([
        raw[80], raw[81], raw[82], raw[83], raw[84], raw[85], raw[86], raw[87],
    ]);
    let mask_off = u64::from_le_bytes([
        raw[88], raw[89], raw[90], raw[91], raw[92], raw[93], raw[94], raw[95],
    ]);
    let domain_bounds: &'a [[u16; 2]] =
        cast_aligned_pod_slice(raw, bounds_off, num_seqs, "domain_bounds")?;
    let family_ids: &'a [u32] = cast_aligned_pod_slice(raw, fam_off, num_seqs, "family_ids")?;
    let tier_masks: &'a [u8] = cast_aligned_pod_slice(raw, mask_off, num_seqs, "tier_masks")?;
    Ok(ExtractedPdomBaseColumns {
        domain_bounds,
        family_ids,
        tier_masks,
    })
}

/// Rebuilds or upgrades a companion `<vault>.pdom` (`PVDOM22` -> `PVDOM23` or `PVDOM23` refresh)
/// in-place or to an explicit `output_pdom` path using zero-copy Section 4 accession streaming
/// (`LocalMmapStorage` + `PinnedIndexView` + `MetadataIndex`), [`CompactStemInterner`], flat-CSR
/// `[p10, p50]` quantile synthesis, and streaming atomic I/O (`INV-PFAM39-RAM-BUDGET-2`).
pub fn upgrade_pdom_sidecar_atomic(
    vault_path: &Path,
    uniprot_ref: Option<&UniProtReferenceTable>,
    output_pdom: Option<&Path>,
) -> anyhow::Result<PdomUpgradeStats> {
    let storage = LocalMmapStorage::open_without_dom_sidecar(vault_path)?;
    let index_view = PinnedIndexView::from_validated(storage.index_bytes());
    let parent_header = index_view.header();
    let local_index_path = storage
        .local_index_path()
        .ok_or_else(|| anyhow::anyhow!("Missing local_index_path on LocalMmapStorage"))?;
    let source_pdom = dom_sidecar_companion_path(local_index_path);
    if !source_pdom.is_file() {
        anyhow::bail!(
            "Companion .pdom sidecar {} does not exist for {}",
            source_pdom.display(),
            vault_path.display()
        );
    }
    let dom_file = File::open(&source_pdom)?;
    #[expect(
        unsafe_code,
        reason = "Mmap::map over immutable existing companion .pdom sidecar before atomic rename replacement"
    )]
    // SAFETY: `source_pdom` is opened read-only and replaced via `fs::rename` from a distinct `.tmp.<pid>.<nonce>` inode.
    let dom_mmap = unsafe { Mmap::map(&dom_file)? };
    let existing = extract_pdom_base_columns_for_upgrade(&dom_mmap, parent_header)?;

    let num_seqs_usize = existing.tier_masks.len();
    let meta = MetadataIndex::from_owned_bytes(storage.metadata_arena_bytes())?;
    let mut seq_to_protein_id = vec![u32::MAX; num_seqs_usize];
    let mut stem_interner = CompactStemInterner::with_capacity(num_seqs_usize / 3);
    let mut intern_err: Option<anyhow::Error> = None;

    meta.for_each_seq_accession(|sid, acc| {
        if intern_err.is_some() {
            return;
        }
        let idx = sid.get() as usize;
        if idx >= num_seqs_usize {
            return;
        }
        let stem = resolve_canonical_protein_stem(acc, uniprot_ref).as_bytes();
        match stem_interner.intern(stem) {
            Ok(pid) => seq_to_protein_id[idx] = pid,
            Err(e) => intern_err = Some(e),
        }
    })?;
    if let Some(err) = intern_err {
        return Err(err);
    }
    let num_proteins = u32::try_from(stem_interner.len())?;
    drop(stem_interner);

    let cols = PdomSidecarColumns {
        domain_bounds: existing.domain_bounds,
        family_ids: existing.family_ids,
        tier_masks: existing.tier_masks,
        seq_to_protein_id: &seq_to_protein_id,
        num_proteins,
    };
    let target_path = output_pdom.unwrap_or(&source_pdom).to_path_buf();
    let stats = write_dom_sidecar_atomic_streaming(&target_path, parent_header, &cols)?;
    drop(dom_mmap);
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use proptest::prelude::*;
    use pvault_core::types::{PVAULT_MAGIC, TopologyMode};

    #[repr(C, align(64))]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AlignedCacheLine([u8; 64]);

    fn copy_to_aligned(raw: &[u8]) -> Vec<AlignedCacheLine> {
        let mut lines = vec![AlignedCacheLine::zeroed(); raw.len().div_ceil(64)];
        bytemuck::cast_slice_mut::<AlignedCacheLine, u8>(&mut lines)[..raw.len()]
            .copy_from_slice(raw);
        lines
    }

    #[test]
    fn test_canonical_uniprot_accession_and_stem_normalization() {
        assert!(is_canonical_uniprot_accession("P00533"));
        assert!(is_canonical_uniprot_accession("Q9ZV48"));
        assert!(is_canonical_uniprot_accession("C5CXH0"));
        assert!(is_canonical_uniprot_accession("A0A023GPK8"));
        assert!(!is_canonical_uniprot_accession("EGFR"));
        assert!(!is_canonical_uniprot_accession("EGFR_HUMAN"));

        assert_eq!(
            extract_uniprot_protein_stem("A0A023GPK8_9BACT/12-95"),
            "A0A023GPK8"
        );
        assert_eq!(
            extract_uniprot_protein_stem("A0A023GPK8.1/12-96"),
            "A0A023GPK8"
        );
        assert_eq!(
            extract_uniprot_protein_stem("tr|A0A023GPK8|A0A023GPK8_9BACT/12-95"),
            "A0A023GPK8"
        );
        assert_eq!(
            extract_uniprot_protein_stem("sp|P00533|EGFR_HUMAN/57-167"),
            "P00533"
        );
        assert_eq!(
            extract_uniprot_protein_stem("P00533_HUMAN/57-167"),
            "P00533"
        );
        assert_eq!(
            extract_uniprot_protein_stem("EGFR_HUMAN/57-167"),
            "EGFR_HUMAN"
        );
    }

    #[test]
    fn test_compact_stem_interner_dedups_grows_and_preserves_order() -> anyhow::Result<()> {
        let mut interner = CompactStemInterner::new();
        assert!(interner.is_empty());
        let p0 = interner.intern(b"P00533")?;
        let p1 = interner.intern(b"A0A023GPK8")?;
        let p0_dup = interner.intern(b"P00533")?;
        let p_empty = interner.intern(b"")?;
        let p_long = interner.intern(b"VERY_LONG_CANONICAL_STEM_IDENTIFIER_1234567890")?;
        assert_eq!(p0, 0);
        assert_eq!(p1, 1);
        assert_eq!(p0_dup, 0);
        assert_eq!(p_empty, 2);
        assert_eq!(p_long, 3);
        // Trigger multiple hash-table doublings and verify stable IDs.
        for i in 0..512u32 {
            let key = format!("A0A{i:07}");
            let id = interner.intern(key.as_bytes())?;
            assert_eq!(id, 4 + i);
        }
        assert_eq!(interner.len(), 516);
        assert_eq!(interner.intern(b"P00533")?, 0);
        assert_eq!(interner.intern(b"A0A0000255")?, 4 + 255);
        assert_eq!(interner.intern(b"")?, 2);

        // Regression guard: sequential UniProt stems must avalanche across hash buckets
        // rather than colliding onto consecutive linear-probing slots.
        let h0 = CompactStemInterner::hash_stem(b"A0A0000000");
        let h1 = CompactStemInterner::hash_stem(b"A0A0000001");
        let h2 = CompactStemInterner::hash_stem(b"A0A0000002");
        assert_ne!(h1, h0.wrapping_add(1));
        assert_ne!(h2, h1.wrapping_add(1));
        Ok(())
    }

    #[test]
    fn test_pvdom23_connected_components_singleton_zero_bounds_and_mask_resolution() {
        let mut parent_header = RawHeader::zeroed();
        parent_header.magic = PVAULT_MAGIC;
        parent_header.num_seqs = 6;
        parent_header.dataset_uuid = [0x11; 16];
        parent_header.descriptor_mut(SectionKind::Header).crc32c = 0xCAFE_BABE;

        // Seq 0..=2 use `FamilyId(0)` (`PF00001`): Seed 57..=167 (111), Full 57..=168 (112), Full 110..=168 (59) -> 1 coalesced locus!
        // Seq 3: [0, 0] un-ranged singleton; Seq 4: second distinct repeat 300..=400 (101); Seq 5: un-familied (`u32::MAX`) singleton at 57..=167!
        let bounds = [
            [57u16, 167],
            [57, 168],
            [110, 168],
            [0, 0],
            [300, 400],
            [57, 167],
        ];
        let fams = [0u32, 0, 0, 0, 0, u32::MAX];
        let masks = [
            PfamTier::Seed as u8,
            PfamTier::Full as u8,
            PfamTier::Full as u8,
            PfamTier::Seed as u8,
            PfamTier::Full as u8,
            PfamTier::Seed as u8,
        ];
        let pids = [0u32, 0, 0, 0, 0, 0];
        let raw_vec =
            build_dom_sidecar_bytes_with_proteins(&parent_header, &bounds, &fams, &masks, &pids, 1);
        let aligned = copy_to_aligned(&raw_vec);
        let raw = &bytemuck::cast_slice::<AlignedCacheLine, u8>(&aligned)[..raw_vec.len()];

        let view = DomainSidecarView::parse_and_validate(
            raw,
            &parent_header,
            IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("PVDOM23 valid");
        assert_eq!(view.header().section_count, 12);
        assert_eq!(view.directory().reserved, 0);
        assert_eq!(view.num_families(), 1);
        // Family 0 valid lengths sorted: [59, 101, 111, 112] (k = 4 -> p10_idx = 0 -> 59, p50_idx = 1 -> 101)
        assert_eq!(view.family_canonical_len_bounds(0), Some((59, 101)));
        assert_eq!(view.family_canonical_len_bounds(1), None);
        assert_eq!(view.family_canonical_len_bounds(u32::MAX), None);
        assert_eq!(view.num_loci(), 4);
        let loci = view.protein_loci(0);
        assert_eq!(loci.len(), 4);
        // Sorted by (s == 0, s, e, family_id, rep_seq_id): [57..=167, fam 0], [57..=167, fam u32::MAX], [300..=400], [0, 0]
        assert_eq!(loci[0].rep_seq_id, 0);
        assert_eq!(
            loci[0].canonical_span(),
            CanonicalSpan1::from_raw_1based(57, 167)
        );
        assert_eq!(
            loci[0].combined_tier_mask,
            (PfamTier::Seed as u8) | (PfamTier::Full as u8)
        );
        assert_eq!(
            view.locus_seq_ids(DomainLocusId::new(0).unwrap()),
            &[0, 1, 2]
        );
        assert_eq!(loci[1].rep_seq_id, 5);
        assert_eq!(loci[1].family_id, u32::MAX);
        assert_eq!(loci[2].rep_seq_id, 4);
        assert_eq!(loci[3].rep_seq_id, 3);
        assert_eq!(loci[3].canonical_span(), None);

        let full_bm = view.tier_bitmap(PfamTier::Full);
        assert_eq!(
            view.resolve_active_locus_for_mask(0, &loci[0], Some(&full_bm)),
            Some((
                SeqId::new(1).unwrap(),
                CanonicalSpan1::from_raw_1based(57, 168)
            ))
        );
        assert_eq!(
            view.resolve_active_locus_for_mask(3, &loci[3], Some(&full_bm)),
            None
        );
    }

    #[test]
    fn test_pvdom23_streaming_parity_and_fail_closed_validation() {
        let mut parent_header = RawHeader::zeroed();
        parent_header.magic = PVAULT_MAGIC;
        parent_header.num_seqs = 3;
        parent_header.dataset_uuid = [0x22; 16];
        parent_header.descriptor_mut(SectionKind::Header).crc32c = 0xCAFE_BABE;

        let bounds = [[10u16, 80], [12, 82], [100, 150]];
        let fams = [0u32, 0, 1];
        let masks = [
            PfamTier::Seed as u8,
            PfamTier::Full as u8,
            PfamTier::Full as u8,
        ];
        let pids = [0u32, 0, 1];
        let raw_vec =
            build_dom_sidecar_bytes_with_proteins(&parent_header, &bounds, &fams, &masks, &pids, 2);

        // Verify streaming atomic file output is bit-for-bit identical to in-memory buffer.
        let tmp = tempfile::tempdir().expect("tempdir");
        let streamed_path = tmp.path().join("streamed.pdom");
        let cols = PdomSidecarColumns {
            domain_bounds: &bounds,
            family_ids: &fams,
            tier_masks: &masks,
            seq_to_protein_id: &pids,
            num_proteins: 2,
        };
        let stats = write_dom_sidecar_atomic_streaming(&streamed_path, &parent_header, &cols)
            .expect("streaming write");
        let on_disk = fs::read(&streamed_path).expect("read streamed");
        assert_eq!(stats.bytes_written, raw_vec.len());
        assert_eq!(stats.num_families, 2);
        assert_eq!(on_disk, raw_vec);

        // Verify fail-closed rejection of legacy PVDOM22 magic with actionable refresh-pdom hint.
        let mut stale_magic = raw_vec.clone();
        stale_magic[..8].copy_from_slice(b"PVDOM22\0");
        let aligned_stale = copy_to_aligned(&stale_magic);
        let stale_err = DomainSidecarView::parse_and_validate(
            &bytemuck::cast_slice::<AlignedCacheLine, u8>(&aligned_stale)[..stale_magic.len()],
            &parent_header,
            IntegrityPolicy::HeaderOnlyFastOpen,
        )
        .expect_err("PVDOM22 must fail closed");
        let stale_msg = format!("{stale_err:#}");
        assert!(
            stale_msg.contains("PVDOM23") && stale_msg.contains("refresh-pdom"),
            "PVDOM22 rejection must mention PVDOM23 and refresh-pdom; got: {stale_msg}"
        );

        let mut bad_res = raw_vec;
        let mut dir_mut: RawDomSidecarDirectory = bytemuck::pod_read_unaligned(&bad_res[64..192]);
        dir_mut.reserved = 1;
        bad_res[64..192].copy_from_slice(bytemuck::bytes_of(&dir_mut));
        let mut hdr_mut: SidecarHeader = bytemuck::pod_read_unaligned(&bad_res[..64]);
        hdr_mut.payload_crc32c = crc32c::crc32c(&bad_res[64..]);
        hdr_mut.header_crc32c = compute_sidecar_header_crc32c(&hdr_mut);
        bad_res[..64].copy_from_slice(bytemuck::bytes_of(&hdr_mut));
        let aligned_bad = copy_to_aligned(&bad_res);
        assert!(
            DomainSidecarView::parse_and_validate(
                &bytemuck::cast_slice::<AlignedCacheLine, u8>(&aligned_bad)[..bad_res.len()],
                &parent_header,
                IntegrityPolicy::VerifyAllCrc32c,
            )
            .is_err()
        );
    }

    #[test]
    fn test_pvdom23_family_len_p10_p50_quantiles_alignment_crc_and_invariants() {
        // Construct skewed/variable-length families plus sparse/empty/extreme-length edge cases:
        // - Family 0: 11 skewed lengths (scrambled): [40, 45, 50, 120, 130, 140, 145, 150, 155, 160, 400]
        //   k=11 -> p10_idx = (10*10)/100 = 1 -> 45; p50_idx = (10*50)/100 = 5 -> 140
        // - Family 1: sparse gap (0 sequences) -> [0, 0] -> None
        // - Family 2: [0, 0] un-ranged sequence only -> [0, 0] -> None
        // - Family 3: singleton [1, u16::MAX] (len = 65535) -> (65535, 65535)
        // - Family 4: 2 sequences of lengths [80, 220] -> k=2 -> p10_idx=0, p50_idx=0 -> (80, 80)
        // - Family 5: 10 sequences of lengths 10,20,...,100 (reversed) -> k=10 -> p10_idx=0 (10), p50_idx=4 (50)
        let mut bounds: Vec<[u16; 2]> = Vec::new();
        let mut fams: Vec<u32> = Vec::new();
        let mut masks: Vec<u8> = Vec::new();
        let mut pids: Vec<u32> = Vec::new();

        for (i, &len) in [400u16, 140, 40, 155, 120, 45, 160, 50, 145, 130, 150]
            .iter()
            .enumerate()
        {
            let start = 10u16 + u16::try_from(i).expect("small");
            bounds.push([start, start + len - 1]);
            fams.push(0);
            masks.push(PfamTier::Full as u8);
            pids.push(u32::try_from(i).expect("small"));
        }
        // Family 2 un-ranged [0, 0]
        bounds.push([0, 0]);
        fams.push(2);
        masks.push(PfamTier::Seed as u8);
        pids.push(11);
        // Family 3 extreme span [1, u16::MAX]
        bounds.push([1, u16::MAX]);
        fams.push(3);
        masks.push(PfamTier::Seed as u8);
        pids.push(12);
        // Family 4 (k = 2)
        for (k, &len) in [220u16, 80].iter().enumerate() {
            bounds.push([5, 5 + len - 1]);
            fams.push(4);
            masks.push(PfamTier::Full as u8);
            pids.push(13 + u32::try_from(k).expect("small"));
        }
        // Family 5 (k = 10, reversed 100..=10 step 10)
        for step in (1u16..=10).rev() {
            let len = step * 10;
            bounds.push([1, len]);
            fams.push(5);
            masks.push(PfamTier::Full as u8);
            pids.push(15 + u32::from(step));
        }

        let mut parent_header = RawHeader::zeroed();
        parent_header.magic = PVAULT_MAGIC;
        parent_header.num_seqs = bounds.len() as u64;
        parent_header.dataset_uuid = [0x33; 16];
        parent_header.descriptor_mut(SectionKind::Header).crc32c = 0x1234_5678;

        let raw_vec = build_dom_sidecar_bytes_with_proteins(
            &parent_header,
            &bounds,
            &fams,
            &masks,
            &pids,
            30,
        );
        let aligned = copy_to_aligned(&raw_vec);
        let raw = &bytemuck::cast_slice::<AlignedCacheLine, u8>(&aligned)[..raw_vec.len()];
        let view = DomainSidecarView::parse_and_validate(
            raw,
            &parent_header,
            IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("valid PVDOM23");

        let dir = view.directory();
        assert_eq!(dir.family_len_p10_p50_offset % 64, 0, "64-byte alignment");
        assert_eq!(view.num_families(), 6);
        assert_eq!(view.family_canonical_len_bounds(0), Some((45, 140)));
        assert_eq!(view.family_canonical_len_bounds(1), None);
        assert_eq!(view.family_canonical_len_bounds(2), None);
        assert_eq!(
            view.family_canonical_len_bounds(3),
            Some((u16::MAX, u16::MAX))
        );
        assert_eq!(view.family_canonical_len_bounds(4), Some((80, 80)));
        assert_eq!(view.family_canonical_len_bounds(5), Some((10, 50)));
        assert_eq!(view.family_canonical_len_bounds(6), None);

        // Corrupting a byte inside `family_len_p10_p50` must fail CRC32C validation.
        let fam_tbl_off = usize::try_from(dir.family_len_p10_p50_offset).expect("fits");
        let mut bad_crc = raw_vec.clone();
        bad_crc[fam_tbl_off] ^= 0xFF;
        let aligned_bad_crc = copy_to_aligned(&bad_crc);
        assert!(
            DomainSidecarView::parse_and_validate(
                &bytemuck::cast_slice::<AlignedCacheLine, u8>(&aligned_bad_crc)[..bad_crc.len()],
                &parent_header,
                IntegrityPolicy::VerifyAllCrc32c,
            )
            .is_err(),
            "corrupted family_len_p10_p50 must fail CRC32C"
        );

        // Inverted quantile bounds (p10 > p50) with recomputed CRCs must still fail closed.
        let mut inverted = raw_vec;
        inverted[fam_tbl_off..fam_tbl_off + 4].copy_from_slice(bytemuck::bytes_of(&[200u16, 100]));
        let mut hdr_mut: SidecarHeader = bytemuck::pod_read_unaligned(&inverted[..64]);
        hdr_mut.payload_crc32c = crc32c::crc32c(&inverted[64..]);
        hdr_mut.header_crc32c = compute_sidecar_header_crc32c(&hdr_mut);
        inverted[..64].copy_from_slice(bytemuck::bytes_of(&hdr_mut));
        let aligned_inv = copy_to_aligned(&inverted);
        assert!(
            DomainSidecarView::parse_and_validate(
                &bytemuck::cast_slice::<AlignedCacheLine, u8>(&aligned_inv)[..inverted.len()],
                &parent_header,
                IntegrityPolicy::VerifyAllCrc32c,
            )
            .is_err(),
            "inverted p10 > p50 must fail closed"
        );
    }

    proptest! {
        #[test]
        fn prop_pvdom23_locus_coalescing_and_p10_p50_are_permutation_invariant(
            intervals in prop::collection::vec((1u16..=300u16, 10u16..=80u16, 0u8..2u8), 1..16)
        ) {
            let n = intervals.len();
            let mut parent_header = RawHeader::zeroed();
            parent_header.magic = PVAULT_MAGIC;
            parent_header.num_seqs = n as u64;

            let bounds: Vec<[u16; 2]> = intervals
                .iter()
                .map(|&(s, len, _)| [s, s.saturating_add(len)])
                .collect();
            let fams = vec![7u32; n];
            let masks: Vec<u8> = intervals.iter().map(|&(_, _, t)| 1u8 << t).collect();
            let pids = vec![0u32; n];

            let raw_fwd = build_dom_sidecar_bytes_with_proteins(
                &parent_header, &bounds, &fams, &masks, &pids, 1,
            );
            let aligned_fwd = copy_to_aligned(&raw_fwd);
            let view_fwd = DomainSidecarView::parse_and_validate(
                &bytemuck::cast_slice::<AlignedCacheLine, u8>(&aligned_fwd)[..raw_fwd.len()],
                &parent_header,
                IntegrityPolicy::VerifyAllCrc32c,
            ).expect("fwd valid");

            // Reverse order of input sequences and verify identical locus count, canonical spans, and [p10, p50].
            let rev_bounds: Vec<[u16; 2]> = bounds.iter().copied().rev().collect();
            let rev_masks: Vec<u8> = masks.iter().copied().rev().collect();
            let raw_rev = build_dom_sidecar_bytes_with_proteins(
                &parent_header, &rev_bounds, &fams, &rev_masks, &pids, 1,
            );
            let aligned_rev = copy_to_aligned(&raw_rev);
            let view_rev = DomainSidecarView::parse_and_validate(
                &bytemuck::cast_slice::<AlignedCacheLine, u8>(&aligned_rev)[..raw_rev.len()],
                &parent_header,
                IntegrityPolicy::VerifyAllCrc32c,
            ).expect("rev valid");

            prop_assert_eq!(view_fwd.num_loci(), view_rev.num_loci());
            prop_assert_eq!(
                view_fwd.family_canonical_len_bounds(7),
                view_rev.family_canonical_len_bounds(7)
            );
            let (p10, p50) = view_fwd.family_canonical_len_bounds(7).expect("non-empty family 7");
            prop_assert!(1 <= p10 && p10 <= p50);
            for (lf, lr) in view_fwd.protein_loci(0).iter().zip(view_rev.protein_loci(0)) {
                prop_assert_eq!(lf.combined_tier_mask, lr.combined_tier_mask);
            }
        }
    }

    #[test]
    fn test_upgrade_pdom_sidecar_atomic_upgrades_pvdom22_to_pvdom23_and_unifies_trembl_stems()
    -> anyhow::Result<()> {
        use crate::writer::{IngestCluster, IngestMember, VaultWriter};
        use pvault_core::types::{EntropyBin, Residue, SequenceDelta, VaultEntityKind};

        let dir = tempfile::tempdir()?;
        let vault_path = dir.path().join("mini_pfam.pvault");
        let centroid: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut writer = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::DomainSlice);
        let cluster = IngestCluster {
            family_accession: "PF00001".to_owned(),
            family_id_name: "7tm_1".to_owned(),
            col_entropy_bins: vec![EntropyBin::Conserved; 20],
            centroid,
            members: vec![
                IngestMember::centroid(
                    "A0A023GPK8_9BACT/12-31".to_owned(),
                    String::new(),
                    None,
                    20,
                ),
                IngestMember::aligned_member(
                    "A0A023GPK8.1/12-41".to_owned(),
                    String::new(),
                    None,
                    20,
                    100,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
                IngestMember::aligned_member(
                    "P00533_HUMAN/10-59".to_owned(),
                    String::new(),
                    None,
                    20,
                    100,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
            ],
        };
        writer.add_cluster_with_tiers(
            cluster,
            &[
                PfamTier::Seed as u8,
                PfamTier::Full as u8,
                PfamTier::Full as u8,
            ],
        )?;
        writer.finish(&vault_path)?;

        // Downgrade on-disk .pdom header to legacy PVDOM22 (clearing bytes 176..192 to reserved=[0,0])
        // to prove runtime open fails closed while `upgrade_pdom_sidecar_atomic` upgrades cleanly to PVDOM23.
        let pdom_path = dom_sidecar_companion_path(&vault_path);
        let mut legacy = fs::read(&pdom_path)?;
        legacy[176..192].fill(0);
        let mut hdr: SidecarHeader = bytemuck::pod_read_unaligned(&legacy[..64]);
        hdr.sidecar_magic = PVDOM22_UPGRADE_SOURCE_MAGIC;
        hdr.section_count = 11;
        hdr.payload_crc32c = crc32c::crc32c(&legacy[64..]);
        hdr.header_crc32c = compute_sidecar_header_crc32c(&hdr);
        legacy[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        fs::write(&pdom_path, &legacy)?;

        let open_err = LocalMmapStorage::open(&vault_path)
            .err()
            .expect("PVDOM22 must fail closed on open");
        assert!(
            format!("{open_err:#}").contains("refresh-pdom"),
            "open failure on PVDOM22 must include actionable refresh-pdom hint"
        );

        let stats = upgrade_pdom_sidecar_atomic(&vault_path, None, None)?;
        assert_eq!(stats.num_seqs, 3);
        assert_eq!(stats.num_proteins, 2);
        assert_eq!(stats.num_loci, 2);
        assert_eq!(stats.num_families, 1);

        let reopened = LocalMmapStorage::open(&vault_path)?;
        let parent_hdr = PinnedIndexView::from_validated(reopened.index_bytes()).header();
        let dom = DomainSidecarView::parse_and_validate(
            reopened
                .dom_sidecar_bytes()
                .expect("upgraded PVDOM23 attached"),
            parent_hdr,
            IntegrityPolicy::VerifyAllCrc32c,
        )?;
        assert_eq!(dom.num_proteins(), 2);
        assert_eq!(dom.num_loci(), 2);
        assert_eq!(dom.num_families(), 1);
        // Domain lengths for family 0: [20 (12..=31), 30 (12..=41), 50 (10..=59)] -> k=3 -> p10_idx=0 (20), p50_idx=1 (30).
        assert_eq!(dom.family_canonical_len_bounds(0), Some((20, 30)));
        assert_eq!(
            dom.protein_loci(0)[0].combined_tier_mask,
            (PfamTier::Seed as u8) | (PfamTier::Full as u8)
        );
        Ok(())
    }
}
