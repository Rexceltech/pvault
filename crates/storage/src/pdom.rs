//! Zero-copy `.pdom` domain architecture sidecar parser and builder (`pvault_storage::pdom`).

use crate::format::{
    CACHE_LINE_ALIGN, IntegrityPolicy, RawHeader, align_up, compute_sidecar_header_crc32c,
    validate_sidecar_header,
};
use pvault_core::types::{
    FamilyId, PDOM_FLAG_PROTEIN_CSR, PVDOM_SIDECAR_MAGIC, PfamTier, RawDomSidecarDirectory,
    SectionKind, SeqId, SidecarHeader, SidecarKind,
};
use std::num::NonZeroU16;

/// Extracts the canonical parent `UniProt` protein stem from an accession string
/// (stripping Pfam `/start-end` domain coordinates, `sp|...|` / `UniRef*_` prefixes, and `.version` suffixes).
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
    core_tok.split('.').next().unwrap_or(core_tok)
}

fn parse_pdom_protein_csr<'a>(
    raw: &'a [u8],
    dir: &RawDomSidecarDirectory,
    len: usize,
    policy: IntegrityPolicy,
) -> anyhow::Result<(&'a [u32], &'a [u32], &'a [u32])> {
    if (dir.flags & PDOM_FLAG_PROTEIN_CSR) == 0 {
        return Ok((&[], &[], &[]));
    }
    let num_proteins = dir.num_proteins as usize;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit offsets fit in 64-bit host usize"
    )]
    let (seq_to_prot_off, prot_offsets_off, prot_seq_ids_off) = (
        dir.seq_to_protein_id_offset as usize,
        dir.protein_dom_offsets_offset as usize,
        dir.protein_dom_seq_ids_offset as usize,
    );
    if !seq_to_prot_off.is_multiple_of(CACHE_LINE_ALIGN)
        || !prot_offsets_off.is_multiple_of(CACHE_LINE_ALIGN)
        || !prot_seq_ids_off.is_multiple_of(CACHE_LINE_ALIGN)
    {
        anyhow::bail!("Domain sidecar protein CSR section offsets are not 64-byte aligned");
    }
    let s2p_bytes = raw
        .get(seq_to_prot_off..seq_to_prot_off.saturating_add(len * 4))
        .ok_or_else(|| anyhow::anyhow!("Domain sidecar seq_to_protein_id out of bounds"))?;
    let seq_to_protein_id: &'a [u32] = bytemuck::try_cast_slice(s2p_bytes)
        .map_err(|e| anyhow::anyhow!("Unaligned seq_to_protein_id slice: {e}"))?;

    let offsets_count = num_proteins.saturating_add(1);
    let po_bytes = raw
        .get(prot_offsets_off..prot_offsets_off.saturating_add(offsets_count * 4))
        .ok_or_else(|| anyhow::anyhow!("Domain sidecar protein_dom_offsets out of bounds"))?;
    let protein_dom_offsets: &'a [u32] = bytemuck::try_cast_slice(po_bytes)
        .map_err(|e| anyhow::anyhow!("Unaligned protein_dom_offsets slice: {e}"))?;
    if protein_dom_offsets.first().copied() != Some(0) {
        anyhow::bail!("Domain sidecar protein_dom_offsets[0] must be 0");
    }
    let total_dom_seqs = *protein_dom_offsets.last().unwrap_or(&0) as usize;
    if total_dom_seqs > len {
        anyhow::bail!("Domain sidecar protein_dom_offsets end {total_dom_seqs} > num_seqs {len}");
    }
    let psi_bytes = raw
        .get(prot_seq_ids_off..prot_seq_ids_off.saturating_add(total_dom_seqs * 4))
        .ok_or_else(|| anyhow::anyhow!("Domain sidecar protein_dom_seq_ids out of bounds"))?;
    let protein_dom_seq_ids: &'a [u32] = bytemuck::try_cast_slice(psi_bytes)
        .map_err(|e| anyhow::anyhow!("Unaligned protein_dom_seq_ids slice: {e}"))?;

    if policy.should_verify_all() || len <= 65_536 {
        if !protein_dom_offsets.windows(2).all(|w| w[0] <= w[1]) {
            anyhow::bail!("Domain sidecar protein_dom_offsets is not monotonic");
        }
        if !seq_to_protein_id
            .iter()
            .all(|&pid| pid == u32::MAX || (pid as usize) < num_proteins)
        {
            anyhow::bail!("Domain sidecar seq_to_protein_id contains out-of-range protein_id");
        }
        if !protein_dom_seq_ids.iter().all(|&sid| (sid as usize) < len) {
            anyhow::bail!("Domain sidecar protein_dom_seq_ids contains out-of-range SeqId");
        }
    }
    Ok((seq_to_protein_id, protein_dom_offsets, protein_dom_seq_ids))
}

/// Zero-copy view over a `.pdom` domain/tier sidecar (`SidecarHeader` + `RawDomSidecarDirectory` + `domain_bounds` + `family_ids` + `tier_masks` + precomputed tier `RoaringBitmap`s + optional protein-to-domain CSR).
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
    protein_dom_offsets: &'a [u32],
    protein_dom_seq_ids: &'a [u32],
}

impl<'a> DomainSidecarView<'a> {
    /// Parses and validates a `.pdom` buffer against the parent `RawHeader`.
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
        let (seq_to_protein_id, protein_dom_offsets, protein_dom_seq_ids) =
            parse_pdom_protein_csr(raw, dir, len, policy)?;
        Ok(Self {
            header,
            dir,
            domain_bounds,
            family_ids,
            tier_masks,
            seed_bitmap_bytes,
            rp15_bitmap_bytes,
            rp35_bitmap_bytes,
            seq_to_protein_id,
            protein_dom_offsets,
            protein_dom_seq_ids,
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

    /// Returns `true` when this `.pdom` sidecar carries the pre-sorted protein-to-domain CSR (`PDOM_FLAG_PROTEIN_CSR`).
    #[inline]
    #[must_use]
    pub const fn has_protein_csr(&self) -> bool {
        (self.dir.flags & PDOM_FLAG_PROTEIN_CSR) != 0
    }

    /// Returns the number of distinct parent proteins in the protein-to-domain CSR (`0` if absent).
    #[inline]
    #[must_use]
    pub const fn num_proteins(&self) -> u32 {
        self.dir.num_proteins
    }

    /// Returns the zero-copy `SeqId -> protein_id` slice (`[u32; num_seqs]`), or `&[]` if absent.
    #[inline]
    #[must_use]
    pub const fn seq_to_protein_id(&self) -> &'a [u32] {
        self.seq_to_protein_id
    }

    /// Returns the zero-copy `protein_dom_offsets` CSR slice (`[u32; num_proteins + 1]`), or `&[]` if absent.
    #[inline]
    #[must_use]
    pub const fn protein_dom_offsets(&self) -> &'a [u32] {
        self.protein_dom_offsets
    }

    /// Returns the zero-copy N-to-C pre-sorted `protein_dom_seq_ids` CSR slice, or `&[]` if absent.
    #[inline]
    #[must_use]
    pub const fn protein_dom_seq_ids(&self) -> &'a [u32] {
        self.protein_dom_seq_ids
    }

    /// Returns the parent `protein_id` (`0..num_proteins`) for `seq_id` in $O(1)$ (`INV-PDOM-PROTEIN-CSR`).
    #[inline]
    #[must_use]
    pub fn protein_id_for_seq(&self, seq_id: SeqId) -> Option<u32> {
        let &pid = self.seq_to_protein_id.get(seq_id.get() as usize)?;
        (pid < self.dir.num_proteins).then_some(pid)
    }

    /// Returns the N-to-C (`env_start`-sorted) slice of domain `SeqId`s belonging to `protein_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn protein_domains(&self, protein_id: u32) -> &'a [u32] {
        let idx = protein_id as usize;
        let Some(&start) = self.protein_dom_offsets.get(idx) else {
            return &[];
        };
        let Some(&end) = self.protein_dom_offsets.get(idx + 1) else {
            return &[];
        };
        self.protein_dom_seq_ids
            .get(start as usize..end as usize)
            .unwrap_or(&[])
    }

    /// Returns the 1-based inclusive `(start, end)` domain residue bounds for `seq_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn domain_bounds_for_seq(&self, seq_id: SeqId) -> Option<(NonZeroU16, NonZeroU16)> {
        let &[s, e] = self.domain_bounds.get(seq_id.get() as usize)?;
        Some((NonZeroU16::new(s)?, NonZeroU16::new(e)?))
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
    pub const fn random_access_relative_spans(
        &self,
        total_bytes: usize,
    ) -> [core::ops::Range<usize>; 2] {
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

fn build_sorted_protein_domain_csr(
    domain_bounds: &[[u16; 2]],
    seq_to_protein_id: &[u32],
    num_proteins: u32,
) -> (Vec<u32>, Vec<u32>) {
    let np = num_proteins as usize;
    let mut protein_dom_offsets = vec![0u32; np + 1];
    for &pid in seq_to_protein_id {
        if (pid as usize) < np {
            protein_dom_offsets[pid as usize + 1] += 1;
        }
    }
    for i in 0..np {
        protein_dom_offsets[i + 1] += protein_dom_offsets[i];
    }
    let total_mapped = protein_dom_offsets[np] as usize;
    let mut write_heads = protein_dom_offsets[..np].to_vec();
    let mut protein_dom_seq_ids = vec![0u32; total_mapped];
    for (sid, &pid) in seq_to_protein_id.iter().enumerate() {
        if (pid as usize) < np {
            let pos = write_heads[pid as usize] as usize;
            #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
            {
                protein_dom_seq_ids[pos] = sid as u32;
            }
            write_heads[pid as usize] += 1;
        }
    }
    for p in 0..np {
        let start = protein_dom_offsets[p] as usize;
        let end = protein_dom_offsets[p + 1] as usize;
        if end - start > 1 {
            protein_dom_seq_ids[start..end].sort_unstable_by_key(|&sid| {
                let b = domain_bounds[sid as usize];
                (b[0], b[1], sid)
            });
        }
    }
    (protein_dom_offsets, protein_dom_seq_ids)
}

/// Serializes a `.pdom` domain/tier sidecar buffer with an explicit `seq_to_protein_id` parent protein mapping (`INV-PDOM-PROTEIN-CSR`, `RM-81`).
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
    let (protein_dom_offsets, protein_dom_seq_ids) =
        build_sorted_protein_domain_csr(domain_bounds, seq_to_protein_id, num_proteins);

    let bounds_off = 192usize;
    let fam_off = align_up(bounds_off + n * 4, CACHE_LINE_ALIGN);
    let mask_off = align_up(fam_off + n * 4, CACHE_LINE_ALIGN);
    let seed_off = align_up(mask_off + n, CACHE_LINE_ALIGN);
    let rp15_off = align_up(seed_off + seed_bytes.len(), 8);
    let rp35_off = align_up(rp15_off + rp15_bytes.len(), 8);
    let seq_to_prot_off = align_up(rp35_off + rp35_bytes.len(), CACHE_LINE_ALIGN);
    let prot_offsets_off = align_up(seq_to_prot_off + n * 4, CACHE_LINE_ALIGN);
    let prot_seq_ids_off = align_up(
        prot_offsets_off + protein_dom_offsets.len() * 4,
        CACHE_LINE_ALIGN,
    );
    let total_end = align_up(
        prot_seq_ids_off + protein_dom_seq_ids.len() * 4,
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
        seq_to_protein_id_offset: seq_to_prot_off as u64,
        protein_dom_offsets_offset: prot_offsets_off as u64,
        protein_dom_seq_ids_offset: prot_seq_ids_off as u64,
        reserved: [0; 8],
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
    out[prot_offsets_off..prot_offsets_off + protein_dom_offsets.len() * 4]
        .copy_from_slice(bytemuck::cast_slice(&protein_dom_offsets));
    out[prot_seq_ids_off..prot_seq_ids_off + protein_dom_seq_ids.len() * 4]
        .copy_from_slice(bytemuck::cast_slice(&protein_dom_seq_ids));

    let payload_crc32c = crc32c::crc32c(&out[64..]);
    #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
    let expected_num_seqs = parent_header.num_seqs as u32;
    let mut hdr = SidecarHeader {
        sidecar_magic: PVDOM_SIDECAR_MAGIC,
        sidecar_kind: SidecarKind::DomainTable as u16,
        section_count: 9,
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
    out
}
