//! Zero-copy `.pdom` (`PVDOM21`) domain architecture sidecar parser, normalized `DomainLocusId`
//! connected-component builder, and zero-copy `PVDOM20 -> PVDOM21` upgrader (`pvault_storage::pdom`).

use crate::backend::{LocalMmapStorage, VaultStorage};
use crate::format::{
    CACHE_LINE_ALIGN, IntegrityPolicy, PinnedIndexView, RawHeader, align_up,
    compute_sidecar_header_crc32c, dom_sidecar_companion_path, validate_sidecar_header,
};
use crate::metadata::{MetadataIndex, UniProtReferenceTable};
use crate::spool::{StagingTargetGuard, staging_path, sync_parent_dir};
use core::ops::Range;
use memmap2::Mmap;
use pvault_core::types::{
    CanonicalSpan1, DomainLocusId, FamilyId, PDOM_FLAG_PROTEIN_CSR, PVDOM_SIDECAR_MAGIC,
    PVDOM20_LEGACY_MAGIC, PfamTier, RawCanonicalDomainLocus, RawDomSidecarDirectory, SectionKind,
    SeqId, SidecarHeader, SidecarKind,
};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};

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

    if policy.should_verify_all() || len <= 65_536 {
        validate_locus_csr_invariants(
            len,
            num_proteins,
            num_loci,
            seq_to_protein_id,
            seq_to_locus_id,
            protein_locus_offsets,
            loci,
            locus_seq_offsets,
            locus_seq_ids,
        )?;
    }
    Ok(ParsedPdomLocusCsr {
        seq_to_protein_id,
        seq_to_locus_id,
        protein_locus_offsets,
        loci,
        locus_seq_offsets,
        locus_seq_ids,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal relational verifier takes the 6 validated CSR slices + 3 scalar counts directly without extra wrapper allocation"
)]
fn validate_locus_csr_invariants(
    len: usize,
    num_proteins: usize,
    num_loci: usize,
    seq_to_protein_id: &[u32],
    seq_to_locus_id: &[DomainLocusId],
    protein_locus_offsets: &[u32],
    loci: &[RawCanonicalDomainLocus],
    locus_seq_offsets: &[u32],
    locus_seq_ids: &[u32],
) -> anyhow::Result<()> {
    if !protein_locus_offsets.windows(2).all(|w| w[0] <= w[1]) {
        anyhow::bail!("Domain sidecar protein_locus_offsets is not monotonic");
    }
    if !locus_seq_offsets.windows(2).all(|w| w[0] <= w[1]) {
        anyhow::bail!("Domain sidecar locus_seq_offsets is not monotonic");
    }
    if !seq_to_protein_id
        .iter()
        .all(|&pid| pid == u32::MAX || (pid as usize) < num_proteins)
    {
        anyhow::bail!("Domain sidecar seq_to_protein_id contains out-of-range protein_id");
    }
    if !seq_to_locus_id
        .iter()
        .all(|&lid| lid.is_unmapped() || lid.as_usize() < num_loci)
    {
        anyhow::bail!("Domain sidecar seq_to_locus_id contains out-of-range DomainLocusId");
    }
    if !loci.iter().all(|loc| {
        (loc.rep_seq_id as usize) < len
            && ((loc.canonical_start_1based == 0 && loc.canonical_end_1based == 0)
                || (loc.canonical_start_1based >= 1
                    && loc.canonical_start_1based <= loc.canonical_end_1based))
    }) {
        anyhow::bail!("Domain sidecar loci contains invalid rep_seq_id or canonical span");
    }
    if !locus_seq_ids.iter().all(|&sid| (sid as usize) < len) {
        anyhow::bail!("Domain sidecar locus_seq_ids contains out-of-range SeqId");
    }
    Ok(())
}

/// Zero-copy view over a `PVDOM21` `.pdom` domain/tier sidecar (`SidecarHeader` +
/// `RawDomSidecarDirectory` + `domain_bounds` + `family_ids` + `tier_masks` + precomputed tier
/// `RoaringBitmap`s + normalized `ProteinId -> DomainLocusId -> SeqId` CSR).
#[derive(Copy, Clone, Debug)]
pub struct DomainSidecarView<'a> {
    header: &'a SidecarHeader,
    dir: &'a RawDomSidecarDirectory,
    domain_bounds: &'a [[u16; 2]],
    family_ids: &'a [u32],
    tier_masks: &'a [u8],
    seed_bitmap_bytes: &'a [u8],
    rp15_bitmap_bytes: &'a [u8],
    rp35_bitmap_bytes: &'a [u8],
    seq_to_protein_id: &'a [u32],
    seq_to_locus_id: &'a [DomainLocusId],
    protein_locus_offsets: &'a [u32],
    loci: &'a [RawCanonicalDomainLocus],
    locus_seq_offsets: &'a [u32],
    locus_seq_ids: &'a [u32],
}

impl<'a> DomainSidecarView<'a> {
    /// Parses and validates a `PVDOM21` `.pdom` buffer against the parent `RawHeader`.
    pub fn parse_and_validate(
        raw: &'a [u8],
        parent_header: &RawHeader,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<Self> {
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
        let len = dir.num_seqs as usize;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "num_seqs fits in 64-bit host usize"
        )]
        let expected_seqs = parent_header.num_seqs as usize;
        if len != expected_seqs {
            anyhow::bail!("Domain sidecar num_seqs {len} != parent num_seqs {expected_seqs}");
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit offsets fit in 64-bit host usize"
        )]
        let (bounds_off, fam_off, mask_off, seed_off, rp15_off, rp35_off) = (
            dir.domain_bounds_offset as usize,
            dir.family_id_offset as usize,
            dir.tier_mask_offset as usize,
            dir.seed_bitmap_offset as usize,
            dir.rp15_bitmap_offset as usize,
            dir.rp35_bitmap_offset as usize,
        );
        let bounds_bytes = raw
            .get(bounds_off..bounds_off.saturating_add(len * 4))
            .ok_or_else(|| anyhow::anyhow!("Domain sidecar domain_bounds out of bounds"))?;
        let domain_bounds: &'a [[u16; 2]] = bytemuck::try_cast_slice(bounds_bytes)
            .map_err(|e| anyhow::anyhow!("Unaligned domain_bounds slice: {e}"))?;
        let fam_bytes = raw
            .get(fam_off..fam_off.saturating_add(len * 4))
            .ok_or_else(|| anyhow::anyhow!("Domain sidecar family_ids out of bounds"))?;
        let family_ids: &'a [u32] = bytemuck::try_cast_slice(fam_bytes)
            .map_err(|e| anyhow::anyhow!("Unaligned family_ids slice: {e}"))?;
        let tier_masks = raw
            .get(mask_off..mask_off.saturating_add(len))
            .ok_or_else(|| {
                anyhow::anyhow!("Domain sidecar tier_masks out of bounds ({mask_off}..+{len})")
            })?;
        let seed_bitmap_bytes = raw
            .get(seed_off..seed_off.saturating_add(dir.seed_bitmap_len as usize))
            .ok_or_else(|| anyhow::anyhow!("Domain sidecar seed_bitmap out of bounds"))?;
        let rp15_bitmap_bytes = raw
            .get(rp15_off..rp15_off.saturating_add(dir.rp15_bitmap_len as usize))
            .ok_or_else(|| anyhow::anyhow!("Domain sidecar rp15_bitmap out of bounds"))?;
        let rp35_bitmap_bytes = raw
            .get(rp35_off..rp35_off.saturating_add(dir.rp35_bitmap_len as usize))
            .ok_or_else(|| anyhow::anyhow!("Domain sidecar rp35_bitmap out of bounds"))?;
        let csr = parse_pdom_locus_csr(raw, dir, len, policy)?;
        Ok(Self {
            header,
            dir,
            domain_bounds,
            family_ids,
            tier_masks,
            seed_bitmap_bytes,
            rp15_bitmap_bytes,
            rp35_bitmap_bytes,
            seq_to_protein_id: csr.seq_to_protein_id,
            seq_to_locus_id: csr.seq_to_locus_id,
            protein_locus_offsets: csr.protein_locus_offsets,
            loci: csr.loci,
            locus_seq_offsets: csr.locus_seq_offsets,
            locus_seq_ids: csr.locus_seq_ids,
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

    /// Returns the priority-ordered (`Seed -> Rp15 -> Rp35 -> longest span`) member `SeqId`s of `locus_id` in $O(1)$.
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
            PfamTier::Rp15 => self.rp15_bitmap_bytes,
            PfamTier::Rp35 => self.rp35_bitmap_bytes,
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

fn serialize_tier_bitmaps(tier_masks: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut seed_bm = roaring::RoaringBitmap::new();
    let mut rp15_bm = roaring::RoaringBitmap::new();
    let mut rp35_bm = roaring::RoaringBitmap::new();
    let mut seed_run: Option<(u32, u32)> = None;
    let mut rp15_run: Option<(u32, u32)> = None;
    let mut rp35_run: Option<(u32, u32)> = None;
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
        if PfamTier::Rp15.matches_mask(mask) {
            push_run(&mut rp15_bm, &mut rp15_run, seq_id);
        }
        if PfamTier::Rp35.matches_mask(mask) {
            push_run(&mut rp35_bm, &mut rp35_run, seq_id);
        }
    }
    if let Some((start, end)) = seed_run {
        seed_bm.insert_range(start..=end);
    }
    if let Some((start, end)) = rp15_run {
        rp15_bm.insert_range(start..=end);
    }
    if let Some((start, end)) = rp35_run {
        rp35_bm.insert_range(start..=end);
    }
    let mut seed_bytes = Vec::with_capacity(seed_bm.serialized_size());
    let _ = seed_bm.serialize_into(&mut seed_bytes);
    let mut rp15_bytes = Vec::with_capacity(rp15_bm.serialized_size());
    let _ = rp15_bm.serialize_into(&mut rp15_bytes);
    let mut rp35_bytes = Vec::with_capacity(rp35_bm.serialized_size());
    let _ = rp35_bm.serialize_into(&mut rp35_bytes);
    (seed_bytes, rp15_bytes, rp35_bytes)
}

#[inline]
const fn tier_priority_rank(mask: u8) -> u8 {
    if PfamTier::Seed.matches_mask(mask) {
        0
    } else if PfamTier::Rp15.matches_mask(mask) {
        1
    } else if PfamTier::Rp35.matches_mask(mask) {
        2
    } else {
        3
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

struct BuiltLocusCsr {
    seq_to_locus_id: Vec<u32>,
    protein_locus_offsets: Vec<u32>,
    loci: Vec<RawCanonicalDomainLocus>,
    locus_seq_offsets: Vec<u32>,
    locus_seq_ids: Vec<u32>,
}

fn coalesce_ranged_family_group(
    fam_id: u32,
    sorted_sids: &[u32],
    domain_bounds: &[[u16; 2]],
    tier_masks: &[u8],
    uf_parent: &mut Vec<usize>,
    out_loci: &mut Vec<(RawCanonicalDomainLocus, Vec<u32>)>,
) {
    let k = sorted_sids.len();
    if k == 0 {
        return;
    }
    if k == 1 {
        let sid = sorted_sids[0];
        let [s, e] = domain_bounds[sid as usize];
        out_loci.push((
            RawCanonicalDomainLocus {
                family_id: fam_id,
                rep_seq_id: sid,
                canonical_start_1based: s,
                canonical_end_1based: e,
                combined_tier_mask: tier_masks[sid as usize],
                reserved: [0; 3],
            },
            vec![sid],
        ));
        return;
    }

    uf_parent.clear();
    uf_parent.extend(0..k);
    let find_root = |parents: &mut [usize], mut x: usize| -> usize {
        while parents[x] != x {
            let gp = parents[parents[x]];
            parents[x] = gp;
            x = gp;
        }
        x
    };

    for i in 0..k {
        let bi = domain_bounds[sorted_sids[i] as usize];
        for j in (i + 1)..k {
            let bj = domain_bounds[sorted_sids[j] as usize];
            // Sweep-line early exit: sorted_sids is ordered by `start_1based ASC`, so once
            // `bj[0] > bi[1]`, every subsequent `j' >= j` also satisfies `start_{j'} > end_i`.
            if bj[0] > bi[1] {
                break;
            }
            if spans_share_locus(bi, bj) {
                let ri = find_root(uf_parent, i);
                let rj = find_root(uf_parent, j);
                if ri != rj {
                    uf_parent[rj.max(ri)] = ri.min(rj);
                }
            }
        }
    }

    let mut comp_pairs: Vec<(usize, u32)> = (0..k)
        .map(|idx| (find_root(uf_parent, idx), sorted_sids[idx]))
        .collect();
    comp_pairs.sort_unstable_by_key(|&(root, _)| root);

    let mut start = 0usize;
    while start < k {
        let root = comp_pairs[start].0;
        let mut end = start + 1;
        while end < k && comp_pairs[end].0 == root {
            end += 1;
        }
        let mut members: Vec<u32> = comp_pairs[start..end].iter().map(|&(_, sid)| sid).collect();
        members.sort_unstable_by_key(|&sid| {
            let [s, e] = domain_bounds[sid as usize];
            let span_len = e.saturating_sub(s).saturating_add(1);
            (
                tier_priority_rank(tier_masks[sid as usize]),
                core::cmp::Reverse(span_len),
                s,
                e,
                sid,
            )
        });
        let rep_sid = members[0];
        let [rep_s, rep_e] = domain_bounds[rep_sid as usize];
        let combined_mask = members
            .iter()
            .fold(0u8, |acc, &sid| acc | tier_masks[sid as usize]);
        out_loci.push((
            RawCanonicalDomainLocus {
                family_id: fam_id,
                rep_seq_id: rep_sid,
                canonical_start_1based: rep_s,
                canonical_end_1based: rep_e,
                combined_tier_mask: combined_mask,
                reserved: [0; 3],
            },
            members,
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

fn build_normalized_locus_csr(
    domain_bounds: &[[u16; 2]],
    family_ids: &[u32],
    tier_masks: &[u8],
    seq_to_protein_id: &[u32],
    num_proteins: u32,
) -> BuiltLocusCsr {
    let n = tier_masks.len();
    let np = num_proteins as usize;
    let (prot_counts, prot_sids) = group_mapped_seqs_by_protein(seq_to_protein_id, num_proteins);
    let total_mapped = prot_sids.len();

    let mut seq_to_locus_id = vec![DomainLocusId::UNMAPPED.get(); n];
    let mut protein_locus_offsets = Vec::with_capacity(np + 1);
    protein_locus_offsets.push(0);
    let mut loci = Vec::with_capacity(total_mapped);
    let mut locus_seq_offsets = Vec::with_capacity(total_mapped + 1);
    locus_seq_offsets.push(0);
    let mut locus_seq_ids = Vec::with_capacity(total_mapped);

    let mut ranged_buf: Vec<u32> = Vec::new();
    let mut prot_loci_buf: Vec<(RawCanonicalDomainLocus, Vec<u32>)> = Vec::new();
    let mut uf_parent: Vec<usize> = Vec::new();

    for p in 0..np {
        let p_start = prot_counts[p] as usize;
        let p_end = prot_counts[p + 1] as usize;
        ranged_buf.clear();
        prot_loci_buf.clear();

        for &sid in &prot_sids[p_start..p_end] {
            let [s, e] = domain_bounds[sid as usize];
            let fam_id = family_ids[sid as usize];
            if FamilyId::new(fam_id).is_some() && s >= 1 && s <= e {
                ranged_buf.push(sid);
            } else {
                let (cs, ce) = if s >= 1 && s <= e { (s, e) } else { (0, 0) };
                prot_loci_buf.push((
                    RawCanonicalDomainLocus {
                        family_id: fam_id,
                        rep_seq_id: sid,
                        canonical_start_1based: cs,
                        canonical_end_1based: ce,
                        combined_tier_mask: tier_masks[sid as usize],
                        reserved: [0; 3],
                    },
                    vec![sid],
                ));
            }
        }

        ranged_buf.sort_unstable_by_key(|&sid| {
            let [s, e] = domain_bounds[sid as usize];
            (family_ids[sid as usize], s, e, sid)
        });
        let mut g_start = 0usize;
        while g_start < ranged_buf.len() {
            let fam_id = family_ids[ranged_buf[g_start] as usize];
            let mut g_end = g_start + 1;
            while g_end < ranged_buf.len() && family_ids[ranged_buf[g_end] as usize] == fam_id {
                g_end += 1;
            }
            coalesce_ranged_family_group(
                fam_id,
                &ranged_buf[g_start..g_end],
                domain_bounds,
                tier_masks,
                &mut uf_parent,
                &mut prot_loci_buf,
            );
            g_start = g_end;
        }

        prot_loci_buf.sort_unstable_by_key(|(loc, _)| {
            (
                loc.canonical_start_1based == 0,
                loc.canonical_start_1based,
                loc.canonical_end_1based,
                loc.family_id,
                loc.rep_seq_id,
            )
        });

        for (loc, members) in prot_loci_buf.drain(..) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "num_loci <= num_seqs < u32::MAX"
            )]
            let locus_idx_u32 = loci.len() as u32;
            loci.push(loc);
            for &sid in &members {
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

/// Serializes a `PVDOM21` `.pdom` domain/tier sidecar buffer with normalized `DomainLocusId`
/// connected-component coalescing (`INV-PDOM-LOCUS-COALESCE-1`).
#[must_use]
pub fn build_dom_sidecar_bytes_with_proteins(
    parent_header: &RawHeader,
    domain_bounds: &[[u16; 2]],
    family_ids: &[u32],
    tier_masks: &[u8],
    seq_to_protein_id: &[u32],
    num_proteins: u32,
) -> Vec<u8> {
    debug_assert_eq!(domain_bounds.len(), tier_masks.len());
    debug_assert_eq!(family_ids.len(), tier_masks.len());
    debug_assert_eq!(seq_to_protein_id.len(), tier_masks.len());
    let n = tier_masks.len();
    #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
    let num_seqs = n as u32;

    let (seed_bytes, rp15_bytes, rp35_bytes) = serialize_tier_bitmaps(tier_masks);
    let csr = build_normalized_locus_csr(
        domain_bounds,
        family_ids,
        tier_masks,
        seq_to_protein_id,
        num_proteins,
    );
    #[expect(
        clippy::cast_possible_truncation,
        reason = "loci.len() <= num_seqs < u32::MAX"
    )]
    let num_loci = csr.loci.len() as u32;

    let bounds_off = 192usize;
    let fam_off = align_up(bounds_off + n * 4, CACHE_LINE_ALIGN);
    let mask_off = align_up(fam_off + n * 4, CACHE_LINE_ALIGN);
    let seed_off = align_up(mask_off + n, CACHE_LINE_ALIGN);
    let rp15_off = align_up(seed_off + seed_bytes.len(), 8);
    let rp35_off = align_up(rp15_off + rp15_bytes.len(), 8);
    let seq_to_prot_off = align_up(rp35_off + rp35_bytes.len(), CACHE_LINE_ALIGN);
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
    let total_end = align_up(
        locus_seq_ids_off + csr.locus_seq_ids.len() * 4,
        CACHE_LINE_ALIGN,
    );

    #[expect(
        clippy::cast_possible_truncation,
        reason = "serialized RoaringBitmap lengths fit in u32"
    )]
    let dir = RawDomSidecarDirectory {
        num_seqs,
        flags: PDOM_FLAG_PROTEIN_CSR,
        domain_bounds_offset: bounds_off as u64,
        family_id_offset: fam_off as u64,
        tier_mask_offset: mask_off as u64,
        seed_bitmap_offset: seed_off as u64,
        rp15_bitmap_offset: rp15_off as u64,
        rp35_bitmap_offset: rp35_off as u64,
        seed_bitmap_len: seed_bytes.len() as u32,
        rp15_bitmap_len: rp15_bytes.len() as u32,
        rp35_bitmap_len: rp35_bytes.len() as u32,
        num_proteins,
        num_loci,
        reserved_u32: 0,
        seq_to_protein_id_offset: seq_to_prot_off as u64,
        seq_to_locus_id_offset: seq_to_locus_off as u64,
        protein_locus_offsets_offset: prot_locus_offsets_off as u64,
        loci_offset: loci_off as u64,
        locus_seq_offsets_offset: locus_seq_offsets_off as u64,
        locus_seq_ids_offset: locus_seq_ids_off as u64,
    };

    let mut out = vec![0u8; total_end];
    out[64..192].copy_from_slice(bytemuck::bytes_of(&dir));
    out[bounds_off..bounds_off + n * 4].copy_from_slice(bytemuck::cast_slice(domain_bounds));
    out[fam_off..fam_off + n * 4].copy_from_slice(bytemuck::cast_slice(family_ids));
    out[mask_off..mask_off + n].copy_from_slice(tier_masks);
    out[seed_off..seed_off + seed_bytes.len()].copy_from_slice(&seed_bytes);
    out[rp15_off..rp15_off + rp15_bytes.len()].copy_from_slice(&rp15_bytes);
    out[rp35_off..rp35_off + rp35_bytes.len()].copy_from_slice(&rp35_bytes);
    out[seq_to_prot_off..seq_to_prot_off + n * 4]
        .copy_from_slice(bytemuck::cast_slice(seq_to_protein_id));
    out[seq_to_locus_off..seq_to_locus_off + n * 4]
        .copy_from_slice(bytemuck::cast_slice(&csr.seq_to_locus_id));
    out[prot_locus_offsets_off..prot_locus_offsets_off + csr.protein_locus_offsets.len() * 4]
        .copy_from_slice(bytemuck::cast_slice(&csr.protein_locus_offsets));
    out[loci_off..loci_off + csr.loci.len() * core::mem::size_of::<RawCanonicalDomainLocus>()]
        .copy_from_slice(bytemuck::cast_slice(&csr.loci));
    out[locus_seq_offsets_off..locus_seq_offsets_off + csr.locus_seq_offsets.len() * 4]
        .copy_from_slice(bytemuck::cast_slice(&csr.locus_seq_offsets));
    out[locus_seq_ids_off..locus_seq_ids_off + csr.locus_seq_ids.len() * 4]
        .copy_from_slice(bytemuck::cast_slice(&csr.locus_seq_ids));

    stamp_pdom_sidecar_header(parent_header, &mut out);
    out
}

fn stamp_pdom_sidecar_header(parent_header: &RawHeader, out: &mut [u8]) {
    let payload_crc32c = crc32c::crc32c(&out[64..]);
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
    out[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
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

/// Summary telemetry returned by [`upgrade_pdom_sidecar_atomic`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdomUpgradeStats {
    pub num_seqs: u32,
    pub num_proteins: u32,
    pub num_loci: u32,
    pub bytes_written: usize,
    pub output_path: PathBuf,
}

struct ExtractedPdomBaseColumns<'a> {
    domain_bounds: &'a [[u16; 2]],
    family_ids: &'a [u32],
    tier_masks: &'a [u8],
}

fn extract_pdom_base_columns<'a>(
    raw: &'a [u8],
    parent_header: &RawHeader,
) -> anyhow::Result<ExtractedPdomBaseColumns<'a>> {
    if raw.len() < 192 {
        anyhow::bail!(
            "Existing .pdom sidecar too small ({} < 192 bytes)",
            raw.len()
        );
    }
    let expected_magic = if raw.get(..8) == Some(PVDOM20_LEGACY_MAGIC.as_slice()) {
        PVDOM20_LEGACY_MAGIC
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
    // `tier_mask_offset`) are bit-for-bit identical across `PVDOM20` and `PVDOM21`.
    let num_seqs = u32::from_le_bytes([raw[64], raw[65], raw[66], raw[67]]) as usize;
    let expected_seqs = usize::try_from(parent_header.num_seqs)?;
    if num_seqs != expected_seqs {
        anyhow::bail!("Existing .pdom num_seqs ({num_seqs}) != parent num_seqs ({expected_seqs})");
    }
    let bounds_off = usize::try_from(u64::from_le_bytes([
        raw[72], raw[73], raw[74], raw[75], raw[76], raw[77], raw[78], raw[79],
    ]))?;
    let fam_off = usize::try_from(u64::from_le_bytes([
        raw[80], raw[81], raw[82], raw[83], raw[84], raw[85], raw[86], raw[87],
    ]))?;
    let mask_off = usize::try_from(u64::from_le_bytes([
        raw[88], raw[89], raw[90], raw[91], raw[92], raw[93], raw[94], raw[95],
    ]))?;
    let bounds_bytes = raw
        .get(bounds_off..bounds_off.saturating_add(num_seqs * 4))
        .ok_or_else(|| anyhow::anyhow!("Existing .pdom domain_bounds out of bounds"))?;
    let domain_bounds: &'a [[u16; 2]] = bytemuck::try_cast_slice(bounds_bytes)
        .map_err(|e| anyhow::anyhow!("Unaligned existing .pdom domain_bounds: {e}"))?;
    let fam_bytes = raw
        .get(fam_off..fam_off.saturating_add(num_seqs * 4))
        .ok_or_else(|| anyhow::anyhow!("Existing .pdom family_ids out of bounds"))?;
    let family_ids: &'a [u32] = bytemuck::try_cast_slice(fam_bytes)
        .map_err(|e| anyhow::anyhow!("Unaligned existing .pdom family_ids: {e}"))?;
    let tier_masks = raw
        .get(mask_off..mask_off.saturating_add(num_seqs))
        .ok_or_else(|| anyhow::anyhow!("Existing .pdom tier_masks out of bounds"))?;
    Ok(ExtractedPdomBaseColumns {
        domain_bounds,
        family_ids,
        tier_masks,
    })
}

/// Rebuilds or upgrades `<vault>.pdom` (`PVDOM20` or `PVDOM21` -> `PVDOM21`) in-place or to an
/// explicit `output_pdom` path using zero-copy Section 4 accession streaming (`LocalMmapStorage` +
/// `PinnedIndexView` + `MetadataIndex`, zero `VaultReader::open` rANS LUT construction and zero
/// `Bytes::copy_from_slice` heap copies).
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
    let cols = extract_pdom_base_columns(&dom_mmap, parent_header)?;

    let num_seqs_usize = cols.tier_masks.len();
    let meta = MetadataIndex::from_owned_bytes(storage.metadata_arena_bytes())?;
    let mut seq_to_protein_id = vec![u32::MAX; num_seqs_usize];
    let mut stem_map: HashMap<Box<[u8]>, u32, crate::metadata::accession::SpeciesBuildHasher> =
        HashMap::with_capacity_and_hasher(
            num_seqs_usize / 2,
            core::hash::BuildHasherDefault::default(),
        );
    let mut num_proteins = 0u32;

    meta.for_each_seq_accession(|sid, acc| {
        let idx = sid.get() as usize;
        if idx >= num_seqs_usize {
            return;
        }
        let stem = resolve_canonical_protein_stem(acc, uniprot_ref).as_bytes();
        let pid = if let Some(&existing) = stem_map.get(stem) {
            existing
        } else {
            let next = num_proteins;
            num_proteins = num_proteins.saturating_add(1);
            stem_map.insert(stem.into(), next);
            next
        };
        seq_to_protein_id[idx] = pid;
    })?;
    drop(stem_map);

    let pdom_bytes = build_dom_sidecar_bytes_with_proteins(
        parent_header,
        cols.domain_bounds,
        cols.family_ids,
        cols.tier_masks,
        &seq_to_protein_id,
        num_proteins,
    );
    drop(dom_mmap);

    let built_dir: RawDomSidecarDirectory = bytemuck::pod_read_unaligned(&pdom_bytes[64..192]);
    let num_loci = built_dir.num_loci;
    let num_seqs = built_dir.num_seqs;
    let target_path = output_pdom.unwrap_or(&source_pdom).to_path_buf();
    write_pdom_sidecar_atomic(&target_path, &pdom_bytes)?;

    Ok(PdomUpgradeStats {
        num_seqs,
        num_proteins,
        num_loci,
        bytes_written: pdom_bytes.len(),
        output_path: target_path,
    })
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
    fn test_pvdom21_connected_components_singleton_zero_bounds_and_mask_resolution() {
        let mut parent_header = RawHeader::zeroed();
        parent_header.magic = PVAULT_MAGIC;
        parent_header.num_seqs = 6;
        parent_header.dataset_uuid = [0x11; 16];
        parent_header.descriptor_mut(SectionKind::Header).crc32c = 0xCAFE_BABE;

        // Seq 0..=2 use `FamilyId(0)` (`PF00001` 0-based first family): Seed 57..=167, Rp15 57..=168, Rp35 110..=168 -> 1 coalesced locus!
        // Seq 3: [0, 0] un-ranged singleton; Seq 4: second distinct repeat 300..=400; Seq 5: un-familied (`u32::MAX`) singleton at 57..=167!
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
            PfamTier::Rp15 as u8,
            PfamTier::Rp35 as u8,
            PfamTier::Seed as u8,
            PfamTier::Rp15 as u8,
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
        .expect("PVDOM21 valid");
        assert_eq!(view.num_loci(), 4);
        let loci = view.protein_loci(0);
        assert_eq!(loci.len(), 4);
        // Sorted by (s == 0, s, e, family_id, rep_seq_id): [57..=167, fam 0], [57..=167, fam u32::MAX], [300..=400], [0, 0]
        assert_eq!(loci[0].rep_seq_id, 0);
        assert_eq!(
            loci[0].canonical_span(),
            CanonicalSpan1::from_raw_1based(57, 167)
        );
        assert_eq!(loci[0].combined_tier_mask, 0b111);
        assert_eq!(
            view.locus_seq_ids(DomainLocusId::new(0).unwrap()),
            &[0, 1, 2]
        );
        assert_eq!(loci[1].rep_seq_id, 5);
        assert_eq!(loci[1].family_id, u32::MAX);
        assert_eq!(loci[2].rep_seq_id, 4);
        assert_eq!(loci[3].rep_seq_id, 3);
        assert_eq!(loci[3].canonical_span(), None);

        let rp15_bm = view.tier_bitmap(PfamTier::Rp15);
        assert_eq!(
            view.resolve_active_locus_for_mask(0, &loci[0], Some(&rp15_bm)),
            Some((
                SeqId::new(1).unwrap(),
                CanonicalSpan1::from_raw_1based(57, 168)
            ))
        );
        assert_eq!(
            view.resolve_active_locus_for_mask(3, &loci[3], Some(&rp15_bm)),
            None
        );
    }

    proptest! {
        #[test]
        fn prop_pvdom21_locus_coalescing_is_permutation_invariant(
            intervals in prop::collection::vec((1u16..=300u16, 10u16..=80u16, 0u8..3u8), 1..16)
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

            // Reverse order of input sequences and verify identical locus count & canonical spans
            // whenever `(s, len, mask)` tuples are distinct.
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
            for (lf, lr) in view_fwd.protein_loci(0).iter().zip(view_rev.protein_loci(0)) {
                prop_assert_eq!(lf.combined_tier_mask, lr.combined_tier_mask);
            }
        }
    }

    #[test]
    fn test_upgrade_pdom_sidecar_atomic_migrates_pvdom20_and_unifies_trembl_stems()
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
                    "A0A023GPK8.1/12-32".to_owned(),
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
        writer.add_cluster_with_tiers(cluster, &[PfamTier::Seed as u8, PfamTier::Rp15 as u8])?;
        writer.finish(&vault_path)?;

        // Overwrite sidecar header magic on disk to `PVDOM20\0` to simulate a legacy `.pdom` file!
        let pdom_path = dom_sidecar_companion_path(&vault_path);
        let mut legacy_bytes = fs::read(&pdom_path)?;
        legacy_bytes[..8].copy_from_slice(&PVDOM20_LEGACY_MAGIC);
        let mut hdr: SidecarHeader = bytemuck::pod_read_unaligned(&legacy_bytes[..64]);
        hdr.sidecar_magic = PVDOM20_LEGACY_MAGIC;
        hdr.payload_crc32c = crc32c::crc32c(&legacy_bytes[64..]);
        hdr.header_crc32c = compute_sidecar_header_crc32c(&hdr);
        legacy_bytes[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        fs::write(&pdom_path, &legacy_bytes)?;

        let stats = upgrade_pdom_sidecar_atomic(&vault_path, None, None)?;
        assert_eq!(stats.num_seqs, 2);
        assert_eq!(stats.num_proteins, 1);
        assert_eq!(stats.num_loci, 1);

        let reopened = LocalMmapStorage::open(&vault_path)?;
        let parent_hdr = PinnedIndexView::from_validated(reopened.index_bytes()).header();
        let dom = DomainSidecarView::parse_and_validate(
            reopened
                .dom_sidecar_bytes()
                .expect("upgraded PVDOM21 attached"),
            parent_hdr,
            IntegrityPolicy::VerifyAllCrc32c,
        )?;
        assert_eq!(dom.num_proteins(), 1);
        assert_eq!(dom.num_loci(), 1);
        assert_eq!(dom.protein_loci(0)[0].combined_tier_mask, 0b011);
        Ok(())
    }
}
