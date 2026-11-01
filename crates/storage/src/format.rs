//! Dual-Mode Binary Layout Specification (`.pvault` v1.1) (`pvault_storage::format`).
//!
//! Architecture & Invariants://! - All primary on-disk index tables (`RawHeader`, `RawClusterMeta`, `RawSeqEntry`, `RawConformationEntry`)
//!   are `#[repr(C)]`, safely castable directly from a byte slice via `bytemuck::Pod + bytemuck::Zeroable`,
//!   and aligned to 64-byte CPU cache lines (with 4096-byte OS page boundaries between major sections).
//! - Point lookups (`SeqId -> RawSeqEntry`) and cluster membership lookups (`ClusterId -> Range<SeqId>`)
//!   are strictly O(1) arithmetic over the pinned index region with zero heap allocations.

use crate::syncmer_index::SyncmerIndexView;
use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::biophysics::SoaBiophysView;
use pvault_core::types::{
    CANONICAL_SEQ_CHECKPOINT_STRIDE, ClusterDeltaOffset, ClusterId, ClusterMemberRole, FamilyId,
    PROVENANCE_BLOCK_BYTES, PROVENANCE_BLOCK_OFFSET, PVDOM_SIDECAR_MAGIC, PfamTier, ProvenanceView,
    RawClusterBiophysZone, RawClusterMeta, RawDomSidecarDirectory, RawMemberDeltaEntry,
    RawProvenanceBlock, RawSectionDescriptor, RawSeqBiophys, RawSeqEntry, SEQ_CHECKPOINT_STRIDE,
    SectionKind, SeqId, SidecarHeader, SidecarKind, aligned_member_deltas_byte_len,
    aligned_seq_checkpoints_byte_len, aligned_seq_lens_byte_len, expected_seq_dir_v2_byte_len,
    expected_soa_biophys_index_byte_len,
};
use std::num::NonZeroU16;

pub const PVAULT_MAGIC: [u8; 8] = *b"PVAULT20";
pub const PVPACK_MAGIC: [u8; 8] = *b"PVPACK10";
pub const PAGE_ALIGN: usize = 4096;
pub const CACHE_LINE_ALIGN: usize = 64;
pub const HEADER_PAGE_BYTES: usize = 32 * 1024; // 32 KB Section 0
pub const ENT_CHECKPOINT_STRIDE: usize = 32;

pub const SECTION_HEADER: usize = SectionKind::Header.as_usize();
pub const SECTION_CLUSTER_DIR: usize = SectionKind::ClusterDir.as_usize();
pub const SECTION_SEQ_DIR: usize = SectionKind::SeqDir.as_usize();
pub const SECTION_CENTROID_ARENA: usize = SectionKind::CentroidArena.as_usize();
pub const SECTION_METADATA_ARENA: usize = SectionKind::MetadataArena.as_usize();
pub const SECTION_SYNCMER_INDEX: usize = SectionKind::SyncmerIndex.as_usize();
pub const SECTION_BIOPHYS_INDEX: usize = SectionKind::BiophysIndex.as_usize();
pub const SECTION_DELTA_ARENA: usize = SectionKind::DeltaArena.as_usize();

/// Explicit checksum verification policy when opening or validating a `.pvault` pinned index.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IntegrityPolicy {
    /// Verifies the Section 0 Header CRC32C and section alignment/bounds in $O(1)$ time without
    /// scanning multi-megabyte index sections (`Sections 1..=4`).
    HeaderOnlyFastOpen,
    /// Computes and verifies hardware CRC32C checksums across all pinned index sections.
    VerifyAllCrc32c,
}

impl IntegrityPolicy {
    #[inline]
    #[must_use]
    pub const fn should_verify_all(self) -> bool {
        matches!(self, Self::VerifyAllCrc32c)
    }
}

/// Section 0 Fixed Header (`stored in a 32,768-byte 4096B-aligned section`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawHeader {
    pub magic: [u8; 8],
    pub topology_mode: u8,
    pub pad: [u8; 7],
    pub flags: u64,
    pub dataset_uuid: [u8; 16],
    pub num_seqs: u64,
    pub num_clusters: u64,
    pub num_multi_clusters: u64,
    pub multi_member_seq_end: u64,
    pub total_residues: u64,
    pub centroid_aa_bytes: u64,
    pub section_descriptors: [RawSectionDescriptor; SectionKind::COUNT],
    pub global_rans_cdfs: FrozenStaticCdfTables,
}

const _: () = assert!(core::mem::size_of::<RawHeader>() <= PROVENANCE_BLOCK_OFFSET);

/// Validates and decodes a zero-copy [`ProvenanceView`] from the trailing `1,024` bytes of Section 0
/// (`PROVENANCE_BLOCK_OFFSET..HEADER_PAGE_BYTES`).
pub fn validate_section0_provenance_block(
    raw: &[u8],
) -> anyhow::Result<Option<ProvenanceView<'_>>> {
    let prov_bytes = raw
        .get(PROVENANCE_BLOCK_OFFSET..PROVENANCE_BLOCK_OFFSET + PROVENANCE_BLOCK_BYTES)
        .ok_or_else(|| anyhow::anyhow!("Section 0 buffer too small for RawProvenanceBlock"))?;
    let block: &RawProvenanceBlock = bytemuck::try_from_bytes(prov_bytes)
        .map_err(|e| anyhow::anyhow!("Unaligned Section 0 RawProvenanceBlock: {e}"))?;
    ProvenanceView::parse_and_validate(block)
}

impl RawHeader {
    #[inline]
    #[must_use]
    pub const fn descriptor(&self, kind: SectionKind) -> &RawSectionDescriptor {
        &self.section_descriptors[kind.as_usize()]
    }

    #[inline]
    pub const fn descriptor_mut(&mut self, kind: SectionKind) -> &mut RawSectionDescriptor {
        &mut self.section_descriptors[kind.as_usize()]
    }
}

/// 64-byte Tail Footer appended at the end of Monolithic Mode A `.pvault` files
/// to verify file completeness and repeat root index directory metadata.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawFooter {
    pub magic: [u8; 8],
    pub index_total_bytes: u64,
    pub num_seqs: u64,
    pub num_clusters: u64,
    pub total_residues: u64,
    pub header_crc32c: u32,
    pub footer_crc32c: u32,
    pub reserved: [u8; 16],
}

const _: () = assert!(core::mem::size_of::<RawFooter>() == 64);

/// 64-byte Header prepended at offset `0..64` of companion cold payload files (`*.pvpack` and
/// `*.p3d.pack`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvpackHeader {
    pub magic: [u8; 8],
    pub num_seqs: u64,
    pub num_clusters: u64,
    pub total_residues: u64,
    pub header_crc32c: u32,
    pub payload_crc32c: u32,
    pub pack_header_crc32c: u32,
    pub reserved: [u8; 20],
}

const _: () = assert!(core::mem::size_of::<RawPvpackHeader>() == 64);

/// 64-byte Tail Footer appended at the end of companion cold payload files (`*.pvpack` and
/// `*.p3d.pack`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPvpackFooter {
    pub magic: [u8; 8],
    pub payload_total_bytes: u64,
    pub header_crc32c: u32,
    pub payload_crc32c: u32,
    pub biological_digest: [u8; 32],
    pub footer_crc32c: u32,
    pub reserved: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<RawPvpackFooter>() == 64);

/// Computes the self-consistent CRC32C of [`RawPvpackHeader`] with `pack_header_crc32c` zeroed.
#[must_use]
pub fn compute_pvpack_header_crc32c(hdr: &RawPvpackHeader) -> u32 {
    let mut copy = *hdr;
    copy.pack_header_crc32c = 0;
    crc32c::crc32c(bytemuck::bytes_of(&copy))
}

/// Computes the self-consistent CRC32C of [`RawPvpackFooter`] with `footer_crc32c` zeroed.
#[must_use]
pub fn compute_pvpack_footer_crc32c(ftr: &RawPvpackFooter) -> u32 {
    let mut copy = *ftr;
    copy.footer_crc32c = 0;
    crc32c::crc32c(bytemuck::bytes_of(&copy))
}

/// Validates a companion cold payload file (`*.pvpack` or `*.p3d.pack`) in $O(1)$ time against
/// the parent hot index's `header_crc32c`, `payload_crc32c`, cardinalities, and optional
/// `biological_digest`.
pub fn validate_pvpack_envelope(
    pack_bytes: &[u8],
    expected_header_crc32c: u32,
    expected_payload_crc32c: u32,
    expected_seqs: u64,
    expected_clusters: u64,
    expected_bio_digest: Option<[u8; 32]>,
) -> anyhow::Result<u64> {
    let min_bytes =
        core::mem::size_of::<RawPvpackHeader>() + core::mem::size_of::<RawPvpackFooter>();
    if pack_bytes.len() < min_bytes {
        anyhow::bail!(
            "Companion cold pack file too small ({} bytes < {min_bytes} bytes)",
            pack_bytes.len()
        );
    }
    let hdr: RawPvpackHeader = bytemuck::pod_read_unaligned(&pack_bytes[..64]);
    if hdr.magic != PVPACK_MAGIC {
        anyhow::bail!("Invalid companion pack header magic: {:?}", hdr.magic);
    }
    let actual_hdr_crc = compute_pvpack_header_crc32c(&hdr);
    if hdr.pack_header_crc32c != actual_hdr_crc {
        anyhow::bail!(
            "Companion pack header CRC32C mismatch: expected 0x{:08x}, got 0x{actual_hdr_crc:08x}",
            hdr.pack_header_crc32c
        );
    }
    let ftr_start = pack_bytes.len() - 64;
    let ftr: RawPvpackFooter = bytemuck::pod_read_unaligned(&pack_bytes[ftr_start..]);
    if ftr.magic != PVPACK_MAGIC {
        anyhow::bail!("Invalid companion pack footer magic: {:?}", ftr.magic);
    }
    let actual_ftr_crc = compute_pvpack_footer_crc32c(&ftr);
    if ftr.footer_crc32c != actual_ftr_crc {
        anyhow::bail!(
            "Companion pack footer CRC32C mismatch: expected 0x{:08x}, got 0x{actual_ftr_crc:08x}",
            ftr.footer_crc32c
        );
    }
    if ftr.payload_total_bytes != ftr_start as u64 {
        anyhow::bail!(
            "Companion pack payload_total_bytes {} != footer offset {ftr_start}",
            ftr.payload_total_bytes
        );
    }
    if hdr.header_crc32c != expected_header_crc32c || ftr.header_crc32c != expected_header_crc32c {
        anyhow::bail!(
            "Companion pack header_crc32c mismatch against hot index (expected 0x{expected_header_crc32c:08x}, got header=0x{:08x}, footer=0x{:08x})",
            hdr.header_crc32c,
            ftr.header_crc32c
        );
    }
    if hdr.payload_crc32c != expected_payload_crc32c
        || ftr.payload_crc32c != expected_payload_crc32c
    {
        anyhow::bail!(
            "Companion pack payload_crc32c mismatch against hot index (expected 0x{expected_payload_crc32c:08x}, got header=0x{:08x}, footer=0x{:08x})",
            hdr.payload_crc32c,
            ftr.payload_crc32c
        );
    }
    if hdr.num_seqs != expected_seqs || hdr.num_clusters != expected_clusters {
        anyhow::bail!(
            "Companion pack cardinality mismatch against hot index: expected (seqs={expected_seqs}, clusters={expected_clusters}), got (seqs={}, clusters={})",
            hdr.num_seqs,
            hdr.num_clusters
        );
    }
    if let Some(exp_digest) = expected_bio_digest
        && ftr.biological_digest != exp_digest
    {
        anyhow::bail!("Companion pack biological_digest mismatch against hot index provenance");
    }
    Ok(ftr.payload_total_bytes)
}

/// Derives the companion cold payload path (`<stem>.pvpack` or `core.pvpack`) for a monolithic `.pvault` or `core.p1d` path.
#[must_use]
pub fn pvpack_companion_path(pvault_path: &std::path::Path) -> std::path::PathBuf {
    if pvault_path.file_name().and_then(|n| n.to_str()) == Some("core.p1d") {
        pvault_path.with_file_name("core.pvpack")
    } else if pvault_path.extension().and_then(|e| e.to_str()) == Some("pvault") {
        pvault_path.with_extension("pvpack")
    } else {
        let mut s = pvault_path.as_os_str().to_os_string();
        s.push(".pvpack");
        std::path::PathBuf::from(s)
    }
}

/// Derives the companion cold conformation pack path (`<path>.pack`, e.g., `afdb.p3d.pack`) for a `.p3d` path.
#[must_use]
pub fn p3d_pack_companion_path(p3d_path: &std::path::Path) -> std::path::PathBuf {
    let mut s = p3d_path.as_os_str().to_os_string();
    s.push(".pack");
    std::path::PathBuf::from(s)
}

/// Derives the companion Phase 3 1D protein core path (`<path>.p1d`, e.g., `afdb.p3d.p1d`) for a `.p3d` path (`INV-P3-UNIFIED-PK`).
#[must_use]
pub fn p3d_p1d_companion_path(p3d_path: &std::path::Path) -> std::path::PathBuf {
    let mut s = p3d_path.as_os_str().to_os_string();
    s.push(".p1d");
    std::path::PathBuf::from(s)
}

/// Derives the companion `.pdom` domain/tier sidecar path for a `.pvault` or `core.p1d` path.
#[must_use]
pub fn dom_sidecar_companion_path(pvault_path: &std::path::Path) -> std::path::PathBuf {
    if pvault_path.file_name().and_then(|n| n.to_str()) == Some("core.p1d") {
        pvault_path.with_file_name("dom.pdom")
    } else if pvault_path.extension().and_then(|e| e.to_str()) == Some("pvault") {
        pvault_path.with_extension("pdom")
    } else {
        let mut s = pvault_path.as_os_str().to_os_string();
        s.push(".pdom");
        std::path::PathBuf::from(s)
    }
}

/// Computes the self-consistent CRC32C of [`SidecarHeader`] with `header_crc32c` zeroed.
#[must_use]
pub fn compute_sidecar_header_crc32c(hdr: &SidecarHeader) -> u32 {
    let mut copy = *hdr;
    copy.header_crc32c = 0;
    crc32c::crc32c(bytemuck::bytes_of(&copy))
}

/// Validates a 64-byte [`SidecarHeader`] against the parent `core.p1d` [`RawHeader`].
pub fn validate_sidecar_header<'a>(
    raw: &'a [u8],
    expected_magic: [u8; 8],
    expected_kind: SidecarKind,
    parent_header: &RawHeader,
    policy: IntegrityPolicy,
) -> anyhow::Result<(&'a SidecarHeader, &'a [u8])> {
    if raw.len() < core::mem::size_of::<SidecarHeader>() {
        anyhow::bail!("Sidecar buffer too small ({} bytes < 64 bytes)", raw.len());
    }
    let hdr: &'a SidecarHeader = bytemuck::try_from_bytes(&raw[..64])
        .map_err(|e| anyhow::anyhow!("Unaligned SidecarHeader: {e}"))?;
    if hdr.sidecar_magic != expected_magic {
        anyhow::bail!(
            "Sidecar magic mismatch: expected {:?}, got {:?}",
            expected_magic,
            hdr.sidecar_magic
        );
    }
    if hdr.sidecar_kind != expected_kind as u16 {
        anyhow::bail!(
            "Sidecar kind mismatch: expected {}, got {}",
            expected_kind as u16,
            hdr.sidecar_kind
        );
    }
    let actual_hdr_crc = compute_sidecar_header_crc32c(hdr);
    if hdr.header_crc32c != actual_hdr_crc {
        anyhow::bail!(
            "Sidecar header CRC32C mismatch: expected 0x{:08x}, got 0x{actual_hdr_crc:08x}",
            hdr.header_crc32c
        );
    }
    if hdr.parent_dataset_uuid != parent_header.dataset_uuid {
        anyhow::bail!("Sidecar parent_dataset_uuid mismatch against core.p1d RawHeader");
    }
    let expected_parent_crc = parent_header.descriptor(SectionKind::Header).crc32c;
    if hdr.parent_p1d_crc32c != expected_parent_crc {
        anyhow::bail!(
            "Sidecar parent_p1d_crc32c mismatch: expected 0x{expected_parent_crc:08x}, got 0x{:08x}",
            hdr.parent_p1d_crc32c
        );
    }
    if u64::from(hdr.expected_num_seqs) != parent_header.num_seqs {
        anyhow::bail!(
            "Sidecar cardinality mismatch: expected seqs={}, got seqs={}",
            parent_header.num_seqs,
            hdr.expected_num_seqs,
        );
    }
    let payload = &raw[64..];
    if policy.should_verify_all() {
        let actual_payload_crc = crc32c::crc32c(payload);
        if hdr.payload_crc32c != actual_payload_crc {
            anyhow::bail!(
                "Sidecar payload CRC32C mismatch: expected 0x{:08x}, got 0x{actual_payload_crc:08x}",
                hdr.payload_crc32c
            );
        }
    }
    Ok((hdr, payload))
}

/// Zero-copy view over a `.pdom` domain/tier sidecar (`SidecarHeader` + `RawDomSidecarDirectory` + `domain_bounds` + `family_ids` + `tier_masks` + precomputed tier `RoaringBitmap`s).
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
        Ok(Self {
            header,
            dir,
            domain_bounds,
            family_ids,
            tier_masks,
            seed_bitmap_bytes,
            rp15_bitmap_bytes,
            rp35_bitmap_bytes,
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

    #[inline]
    #[must_use]
    pub fn has_tier(&self, seq_id: SeqId, tier: PfamTier) -> bool {
        self.tier_masks
            .get(seq_id.get() as usize)
            .is_some_and(|&m| tier.matches_mask(m))
    }

    /// Deserializes the precomputed `RoaringBitmap` of all `SeqId`s matching `tier` (`INV-P2-PFAM-TIERS`, `INV-METADATA-UNCHECKED-ROARING`, `INV-ROARING-INMEM-NONRUN-1`).
    #[must_use]
    pub fn tier_bitmap(&self, tier: PfamTier) -> roaring::RoaringBitmap {
        let bytes = match tier {
            PfamTier::Seed => self.seed_bitmap_bytes,
            PfamTier::Rp15 => self.rp15_bitmap_bytes,
            PfamTier::Rp35 => self.rp35_bitmap_bytes,
        };
        let mut bm = roaring::RoaringBitmap::deserialize_unchecked_from(bytes).unwrap_or_default();
        bm.remove_run_compression();
        bm
    }
}

/// Serializes a `.pdom` domain/tier sidecar buffer bound to `parent_header` (`INV-P2-SIDECAR-DOM`, `INV-P2-PFAM-TIERS`).
#[must_use]
pub fn build_dom_sidecar_bytes(
    parent_header: &RawHeader,
    domain_bounds: &[[u16; 2]],
    family_ids: &[u32],
    tier_masks: &[u8],
) -> Vec<u8> {
    debug_assert_eq!(domain_bounds.len(), tier_masks.len());
    debug_assert_eq!(family_ids.len(), tier_masks.len());
    let n = tier_masks.len();
    #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
    let num_seqs = n as u32;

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

    let bounds_off = 192usize;
    let fam_off = align_up(bounds_off + n * 4, CACHE_LINE_ALIGN);
    let mask_off = align_up(fam_off + n * 4, CACHE_LINE_ALIGN);
    let seed_off = align_up(mask_off + n, CACHE_LINE_ALIGN);
    let rp15_off = align_up(seed_off + seed_bytes.len(), 8);
    let rp35_off = align_up(rp15_off + rp15_bytes.len(), 8);
    let total_end = align_up(rp35_off + rp35_bytes.len(), CACHE_LINE_ALIGN);

    #[expect(
        clippy::cast_possible_truncation,
        reason = "serialized RoaringBitmap lengths fit in u32"
    )]
    let dir = RawDomSidecarDirectory {
        num_seqs,
        flags: 0,
        domain_bounds_offset: bounds_off as u64,
        family_id_offset: fam_off as u64,
        tier_mask_offset: mask_off as u64,
        seed_bitmap_offset: seed_off as u64,
        rp15_bitmap_offset: rp15_off as u64,
        rp35_bitmap_offset: rp35_off as u64,
        seed_bitmap_len: seed_bytes.len() as u32,
        rp15_bitmap_len: rp15_bytes.len() as u32,
        rp35_bitmap_len: rp35_bytes.len() as u32,
        reserved: [0; 15],
    };

    let mut out = vec![0u8; total_end];
    out[64..192].copy_from_slice(bytemuck::bytes_of(&dir));
    out[bounds_off..bounds_off + n * 4].copy_from_slice(bytemuck::cast_slice(domain_bounds));
    out[fam_off..fam_off + n * 4].copy_from_slice(bytemuck::cast_slice(family_ids));
    out[mask_off..mask_off + n].copy_from_slice(tier_masks);
    out[seed_off..seed_off + seed_bytes.len()].copy_from_slice(&seed_bytes);
    out[rp15_off..rp15_off + rp15_bytes.len()].copy_from_slice(&rp15_bytes);
    out[rp35_off..rp35_off + rp35_bytes.len()].copy_from_slice(&rp35_bytes);

    let payload_crc32c = crc32c::crc32c(&out[64..]);
    #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
    let expected_num_seqs = parent_header.num_seqs as u32;
    let mut hdr = SidecarHeader {
        sidecar_magic: PVDOM_SIDECAR_MAGIC,
        sidecar_kind: SidecarKind::DomainTable as u16,
        section_count: 6,
        parent_p1d_crc32c: parent_header.descriptor(SectionKind::Header).crc32c,
        parent_dataset_uuid: parent_header.dataset_uuid,
        expected_num_seqs,
        flags: 0,
        payload_crc32c,
        header_crc32c: 0,
        reserved: [0; 16],
    };
    hdr.header_crc32c = compute_sidecar_header_crc32c(&hdr);
    out[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
    out
}

/// Rounds `val` up to the next multiple of `align` (`align` must be a power of two).
#[inline]
#[must_use]
pub const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

/// Zero-copy domain view over Section 2 (`pad64([u16; num_seqs])` + `pad64([RawMemberDeltaEntry; num_non_centroids])` +
/// `pad64([ClusterDeltaOffset; ceil(num_non_centroids / 16)])`).
#[derive(Copy, Clone, Debug)]
pub struct SeqDirView<'a> {
    seq_lens: &'a [u16],
    member_deltas: &'a [RawMemberDeltaEntry],
    checkpoints: &'a [ClusterDeltaOffset],
}

impl<'a> SeqDirView<'a> {
    #[inline]
    #[must_use]
    pub const fn seq_lens(self) -> &'a [u16] {
        self.seq_lens
    }

    #[inline]
    #[must_use]
    pub const fn member_deltas(self) -> &'a [RawMemberDeltaEntry] {
        self.member_deltas
    }

    #[inline]
    #[must_use]
    pub const fn checkpoints(self) -> &'a [ClusterDeltaOffset] {
        self.checkpoints
    }

    #[inline]
    #[must_use]
    pub fn seq_len(self, seq_id: SeqId) -> Option<u16> {
        self.seq_lens.get(seq_id.get() as usize).copied()
    }

    /// Resolves the `RawMemberDeltaEntry` for a non-centroid member `seq_id` belonging to `cluster_id`
    /// (`first_seq_id < seq_id < multi_member_seq_end`) in $O(1)$ via `nc_idx = seq_id - cluster_id - 1`.
    #[inline]
    #[must_use]
    pub fn member_delta(
        self,
        seq_id: SeqId,
        cluster_id: ClusterId,
        first_seq_id: u32,
    ) -> Option<RawMemberDeltaEntry> {
        let raw_id = seq_id.get();
        if raw_id <= first_seq_id {
            return None;
        }
        let nc_idx = raw_id.checked_sub(cluster_id.get().checked_add(1)?)? as usize;
        self.member_deltas.get(nc_idx).copied()
    }

    /// Resolves the intra-cluster byte offset for `seq_id` (belonging to multi-member `cluster_id`
    /// starting at `first_seq_id`) in **at most 15 `u16` additions (`< 4 ns`)**.
    #[inline]
    #[must_use]
    pub fn delta_offset(
        self,
        seq_id: SeqId,
        cluster_id: ClusterId,
        first_seq_id: u32,
    ) -> Option<ClusterDeltaOffset> {
        let raw_id = seq_id.get();
        if raw_id < first_seq_id || (raw_id as usize) >= self.seq_lens.len() {
            return None;
        }
        if raw_id == first_seq_id {
            return Some(ClusterDeltaOffset(0));
        }
        let c_raw = cluster_id.get();
        let nc_idx = raw_id.checked_sub(c_raw.checked_add(1)?)? as usize;
        let first_nc_idx = first_seq_id.checked_sub(c_raw)? as usize;
        if nc_idx >= self.member_deltas.len() || first_nc_idx > nc_idx {
            return None;
        }
        let cp_mask = !(SEQ_CHECKPOINT_STRIDE - 1);
        let cp_nc_idx = nc_idx & cp_mask;
        let (mut offset, scan_start) = if cp_nc_idx >= first_nc_idx {
            let cp_idx = nc_idx / SEQ_CHECKPOINT_STRIDE;
            let base = self.checkpoints.get(cp_idx)?.as_u32();
            (base, cp_nc_idx)
        } else {
            (0u32, first_nc_idx)
        };

        for entry in &self.member_deltas[scan_start..nc_idx] {
            offset = offset.saturating_add(u32::from(entry.local_delta_len));
        }
        Some(ClusterDeltaOffset(offset))
    }
}

/// Shared bounds, 64-byte alignment, and optional CRC32C section slicer used by both
/// `PinnedIndexView` (`.pvault`) and `P3dPinnedIndexView` (`.p3d`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit section descriptor offsets map directly into 64-bit host slice indices"
)]
pub(crate) fn slice_validated_section<'a>(
    raw: &'a [u8],
    desc: &RawSectionDescriptor,
    sec_idx: usize,
    sec_name: &str,
    policy: IntegrityPolicy,
) -> anyhow::Result<&'a [u8]> {
    let start = desc.offset as usize;
    let len = desc.byte_len as usize;
    if len == 0 {
        return Ok(&[]);
    }
    if !start.is_multiple_of(CACHE_LINE_ALIGN) {
        anyhow::bail!("Section {sec_idx} ({sec_name}) offset {start} is not 64-byte aligned");
    }
    let end = start
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("Section {sec_name} range overflow"))?;
    let bytes = raw.get(start..end).ok_or_else(|| {
        anyhow::anyhow!(
            "Section {sec_name} ({start}..{end}) exceeds pinned index length {}",
            raw.len()
        )
    })?;
    if policy.should_verify_all() {
        let crc = crc32c::crc32c(bytes);
        if crc != desc.crc32c {
            anyhow::bail!(
                "Section {sec_idx} ({sec_name}) CRC32C mismatch: expected 0x{:08x}, got 0x{crc:08x}",
                desc.crc32c
            );
        }
    }
    Ok(bytes)
}

/// Shared `bytemuck::Pod` slice caster and count validator used by both `.pvault` and `.p3d` index views.
#[expect(
    clippy::cast_possible_truncation,
    reason = "expected_count fits in 64-bit usize"
)]
pub(crate) fn cast_validated_pod_section<'a, T: bytemuck::Pod>(
    raw: &'a [u8],
    desc: &RawSectionDescriptor,
    sec_idx: usize,
    sec_name: &str,
    expected_count: u64,
    policy: IntegrityPolicy,
) -> anyhow::Result<&'a [T]> {
    let bytes = slice_validated_section(raw, desc, sec_idx, sec_name, policy)?;
    let slice: &'a [T] = if bytes.is_empty() {
        &[]
    } else {
        bytemuck::try_cast_slice(bytes)
            .map_err(|e| anyhow::anyhow!("{sec_name} slice cast error: {e}"))?
    };
    if slice.len() != expected_count as usize {
        anyhow::bail!(
            "{sec_name} directory count {} != expected {expected_count}",
            slice.len()
        );
    }
    Ok(slice)
}

/// Zero-copy domain view over Section 6 (`SoaBiophysView` 14-column planar layout + `[RawClusterBiophysZone; num_multi_clusters]`).
#[derive(Copy, Clone, Debug)]
pub struct BiophysIndexView<'a> {
    soa: Option<SoaBiophysView<'a>>,
}

impl<'a> BiophysIndexView<'a> {
    #[inline]
    #[must_use]
    pub const fn soa(self) -> Option<SoaBiophysView<'a>> {
        self.soa
    }

    #[inline]
    #[must_use]
    pub fn raw_seq_biophys(self, seq_idx: usize) -> Option<RawSeqBiophys> {
        Some(self.soa?.raw_seq_biophys(seq_idx))
    }

    #[inline]
    #[must_use]
    pub fn cluster_zones(self) -> &'a [RawClusterBiophysZone] {
        self.soa.map_or(&[], |s| s.zones())
    }
}

/// Zero-copy, bounds-and-CRC32C-verified view over the pinned index region (`Sections 0..=6`).
#[derive(Clone, Copy)]
pub struct PinnedIndexView<'a> {
    raw: &'a [u8],
    header: &'a RawHeader,
    clusters: &'a [RawClusterMeta],
    seq_dir: SeqDirView<'a>,
    centroid_arena: &'a [u8],
    metadata_arena: &'a [u8],
    syncmer_arena: &'a [u8],
    biophys_index: BiophysIndexView<'a>,
}

/// Computes the Section 0 Header CRC32C (covering the entire `RawHeader` with
/// `section_descriptors[0].crc32c` zeroed so the checksum is self-consistent).
#[must_use]
pub fn compute_header_crc32c(header: &RawHeader) -> u32 {
    let mut copy = *header;
    copy.descriptor_mut(SectionKind::Header).crc32c = 0;
    crc32c::crc32c(bytemuck::bytes_of(&copy))
}

/// Exponential galloping search returning the largest index `rel` in `rem` (`rem` non-empty and
/// `rem[0].first_seq_id <= raw_id`) such that `rem[rel].first_seq_id <= raw_id` (`INV-SORT-CLUSTER-GALLOP-11`).
#[inline]
#[must_use]
pub fn gallop_cluster_index(rem: &[RawClusterMeta], raw_id: u32) -> usize {
    debug_assert!(!rem.is_empty() && rem[0].first_seq_id <= raw_id);
    let mut lo = 0usize;
    let mut step = 1usize;
    while step < rem.len() && rem[step].first_seq_id <= raw_id {
        lo = step;
        step <<= 1;
    }
    let hi = step.min(rem.len());
    lo + rem[lo + 1..hi].partition_point(|c| c.first_seq_id <= raw_id)
}

/// Stateful $O(1)$ sequential cursor over members of a single cluster
/// (`INV-CLUSTER-MEMBER-O1-RESOLVE-11`, `INV-STORAGE-CLUSTER-CURSOR-SLICE-16`).
///
/// Pre-slices the cluster's `seq_lens` and `member_deltas` sub-slices once at construction time and
/// advances `running_delta_offset` in a single `u32` addition (`prev_offset + prev_delta_len`)
/// whenever `seq_id` is consecutive (`raw_id == expected_next_raw_id`), falling back to
/// [`SeqDirView::delta_offset`] only when non-consecutive `seq_id` gaps occur.
#[derive(Copy, Clone, Debug)]
pub struct SequentialClusterMemberCursor<'a> {
    seq_dir: SeqDirView<'a>,
    cluster_seq_lens: &'a [u16],
    cluster_deltas: &'a [RawMemberDeltaEntry],
    cluster_id: ClusterId,
    first_seq_id: u32,
    expected_next_raw_id: u32,
    running_delta_offset: u32,
}

impl SequentialClusterMemberCursor<'_> {
    /// Resolves `(pct_id_to_centroid, ClusterMemberRole)` for `raw_id` within this cluster in $O(1)$
    /// without reading `seq_lens` or constructing [`SeqId`] (`INV-STORAGE-CLUSTER-CURSOR-SLICE-16`).
    #[inline]
    #[must_use]
    pub fn resolve_role_and_pct_id(&mut self, raw_id: u32) -> Option<(u8, ClusterMemberRole)> {
        let rel_idx = raw_id.checked_sub(self.first_seq_id)? as usize;
        if rel_idx >= self.cluster_seq_lens.len() {
            return None;
        }
        if rel_idx == 0 || self.cluster_deltas.is_empty() {
            return Some((100, ClusterMemberRole::Centroid));
        }
        let d = *self.cluster_deltas.get(rel_idx - 1)?;
        let offset = if raw_id == self.expected_next_raw_id {
            ClusterDeltaOffset(self.running_delta_offset)
        } else {
            let seq_id = SeqId::new(raw_id)?;
            self.seq_dir
                .delta_offset(seq_id, self.cluster_id, self.first_seq_id)?
        };
        self.expected_next_raw_id = raw_id.saturating_add(1);
        self.running_delta_offset = offset.as_u32().saturating_add(u32::from(d.local_delta_len));
        Some((
            d.pct_id_to_centroid,
            ClusterMemberRole::DeltaRecord {
                offset,
                byte_len: d.local_delta_len,
            },
        ))
    }

    /// Resolves `(RawSeqEntry, ClusterMemberRole)` for `seq_id` within this cluster in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn resolve(&mut self, seq_id: SeqId) -> Option<(RawSeqEntry, ClusterMemberRole)> {
        let raw_id = seq_id.get();
        let rel_idx = raw_id.checked_sub(self.first_seq_id)? as usize;
        let &seq_len = self.cluster_seq_lens.get(rel_idx)?;
        if rel_idx == 0 || self.cluster_deltas.is_empty() {
            return Some((
                RawSeqEntry {
                    seq_len,
                    local_delta_len: 0,
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                },
                ClusterMemberRole::Centroid,
            ));
        }
        let d = *self.cluster_deltas.get(rel_idx - 1)?;
        let offset = if raw_id == self.expected_next_raw_id {
            ClusterDeltaOffset(self.running_delta_offset)
        } else {
            self.seq_dir
                .delta_offset(seq_id, self.cluster_id, self.first_seq_id)?
        };
        self.expected_next_raw_id = raw_id.saturating_add(1);
        self.running_delta_offset = offset.as_u32().saturating_add(u32::from(d.local_delta_len));
        Some((
            RawSeqEntry {
                seq_len,
                local_delta_len: d.local_delta_len,
                pct_id_to_centroid: d.pct_id_to_centroid,
                cov_to_centroid: d.cov_to_centroid,
            },
            ClusterMemberRole::DeltaRecord {
                offset,
                byte_len: d.local_delta_len,
            },
        ))
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit .pvault section offsets and ClusterId indices map into 64-bit host slice indices and u32 ClusterId"
)]
impl<'a> PinnedIndexView<'a> {
    /// Validates magic, section bounds, alignment, and CRC32C checksums (per `policy`) before casting
    /// the pinned index slices via `bytemuck`.
    pub fn parse_and_validate(raw: &'a [u8], policy: IntegrityPolicy) -> anyhow::Result<Self> {
        let header_size = core::mem::size_of::<RawHeader>();
        if raw.len() < HEADER_PAGE_BYTES {
            anyhow::bail!(
                "Index buffer too small ({} bytes < {} bytes)",
                raw.len(),
                HEADER_PAGE_BYTES
            );
        }

        let header: &'a RawHeader = bytemuck::try_from_bytes(&raw[..header_size])
            .map_err(|e| anyhow::anyhow!("Unaligned or invalid RawHeader: {e}"))?;

        if header.magic != PVAULT_MAGIC {
            anyhow::bail!("Invalid .pvault magic: {:?}", header.magic);
        }

        // Always verify Section 0 Header CRC32C (< 2 us for 18 KB header)
        let sec0 = header.descriptor(SectionKind::Header);
        if sec0.byte_len > 0 {
            let actual_crc = compute_header_crc32c(header);
            if actual_crc != sec0.crc32c {
                anyhow::bail!(
                    "Section 0 Header CRC32C mismatch: expected 0x{:08x}, got 0x{actual_crc:08x}",
                    sec0.crc32c
                );
            }
        }
        let _ = validate_section0_provenance_block(raw)?;

        if header.num_multi_clusters > header.num_clusters {
            anyhow::bail!(
                "Invalid RawHeader: num_multi_clusters ({}) > num_clusters ({})",
                header.num_multi_clusters,
                header.num_clusters
            );
        }
        if header.multi_member_seq_end > header.num_seqs
            || header.multi_member_seq_end < header.num_multi_clusters
        {
            anyhow::bail!(
                "Invalid RawHeader: multi_member_seq_end ({}) out of bounds for num_multi_clusters ({}) and num_seqs ({})",
                header.multi_member_seq_end,
                header.num_multi_clusters,
                header.num_seqs
            );
        }
        let expected_singletons = header.num_clusters - header.num_multi_clusters;
        let actual_singletons = header.num_seqs - header.multi_member_seq_end;
        if expected_singletons != actual_singletons {
            anyhow::bail!(
                "Invalid RawHeader singleton partition: num_clusters - num_multi_clusters ({expected_singletons}) != num_seqs - multi_member_seq_end ({actual_singletons})"
            );
        }

        let clusters: &'a [RawClusterMeta] = Self::cast_pod_section(
            raw,
            header,
            SectionKind::ClusterDir,
            header.num_multi_clusters,
            policy,
        )?;
        let seq_dir = Self::parse_seq_dir_section(raw, header, policy)?;
        let centroid_arena = Self::slice_section(raw, header, SectionKind::CentroidArena, policy)?;
        let metadata_arena = Self::slice_section(raw, header, SectionKind::MetadataArena, policy)?;
        let syncmer_arena = Self::slice_section(raw, header, SectionKind::SyncmerIndex, policy)?;
        let _ = SyncmerIndexView::parse_and_validate(syncmer_arena, header.num_clusters)?;
        let biophys_index = Self::parse_biophys_index_section(raw, header, policy)?;

        Ok(Self {
            raw,
            header,
            clusters,
            seq_dir,
            centroid_arena,
            metadata_arena,
            syncmer_arena,
            biophys_index,
        })
    }

    /// Reconstructs a `PinnedIndexView` in $O(1)$ without re-hashing CRC32C from `raw` bytes that
    /// were already validated by `parse_and_validate` during `VaultReader::open`.
    #[must_use]
    pub fn from_validated(raw: &'a [u8]) -> Self {
        let header_size = core::mem::size_of::<RawHeader>();
        let header: &'a RawHeader = bytemuck::from_bytes(&raw[..header_size]);
        let slice_fast = |kind: SectionKind| -> &'a [u8] {
            let desc = header.descriptor(kind);
            let start = desc.offset as usize;
            let len = desc.byte_len as usize;
            if len == 0 {
                &[]
            } else {
                &raw[start..start + len]
            }
        };

        let cluster_bytes = slice_fast(SectionKind::ClusterDir);
        let clusters: &'a [RawClusterMeta] = if cluster_bytes.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(cluster_bytes)
        };

        let seq_bytes = slice_fast(SectionKind::SeqDir);
        let num_seqs = header.num_seqs as usize;
        let num_non_centroids = (header.multi_member_seq_end - header.num_multi_clusters) as usize;
        let seq_dir = if seq_bytes.is_empty() {
            SeqDirView {
                seq_lens: &[],
                member_deltas: &[],
                checkpoints: &[],
            }
        } else {
            let lens_byte_len = num_seqs * core::mem::size_of::<u16>();
            let deltas_start = aligned_seq_lens_byte_len(num_seqs);
            let deltas_byte_len = num_non_centroids * core::mem::size_of::<RawMemberDeltaEntry>();
            let cp_start = deltas_start + aligned_member_deltas_byte_len(num_non_centroids);
            let num_cps = num_non_centroids.div_ceil(SEQ_CHECKPOINT_STRIDE);
            let cp_byte_len = num_cps * core::mem::size_of::<ClusterDeltaOffset>();
            let lens_bytes = &seq_bytes[..lens_byte_len];
            let delta_bytes = &seq_bytes[deltas_start..deltas_start + deltas_byte_len];
            let cp_bytes = &seq_bytes[cp_start..cp_start + cp_byte_len];
            SeqDirView {
                seq_lens: if lens_bytes.is_empty() {
                    &[]
                } else {
                    bytemuck::cast_slice(lens_bytes)
                },
                member_deltas: if delta_bytes.is_empty() {
                    &[]
                } else {
                    bytemuck::cast_slice(delta_bytes)
                },
                checkpoints: if cp_bytes.is_empty() {
                    &[]
                } else {
                    bytemuck::cast_slice(cp_bytes)
                },
            }
        };

        let centroid_arena = slice_fast(SectionKind::CentroidArena);
        let metadata_arena = slice_fast(SectionKind::MetadataArena);
        let syncmer_arena = slice_fast(SectionKind::SyncmerIndex);

        let biophys_bytes = slice_fast(SectionKind::BiophysIndex);
        let biophys_index = if biophys_bytes.is_empty() {
            BiophysIndexView { soa: None }
        } else {
            BiophysIndexView {
                soa: SoaBiophysView::from_bytes(
                    biophys_bytes,
                    num_seqs,
                    header.num_multi_clusters as usize,
                ),
            }
        };

        Self {
            raw,
            header,
            clusters,
            seq_dir,
            centroid_arena,
            metadata_arena,
            syncmer_arena,
            biophys_index,
        }
    }

    fn parse_seq_dir_section(
        raw: &'a [u8],
        header: &RawHeader,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<SeqDirView<'a>> {
        let bytes = Self::slice_section(raw, header, SectionKind::SeqDir, policy)?;
        let num_seqs = header.num_seqs as usize;
        let num_non_centroids = (header.multi_member_seq_end - header.num_multi_clusters) as usize;
        let expected_bytes = expected_seq_dir_v2_byte_len(num_seqs, num_non_centroids);
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "Section 2 (Sequence Directory v2) byte length {} != expected {} for {num_seqs} sequences and {num_non_centroids} non-centroids",
                bytes.len(),
                expected_bytes
            );
        }
        if bytes.is_empty() {
            return Ok(SeqDirView {
                seq_lens: &[],
                member_deltas: &[],
                checkpoints: &[],
            });
        }
        let lens_byte_len = num_seqs * core::mem::size_of::<u16>();
        let deltas_start = aligned_seq_lens_byte_len(num_seqs);
        let deltas_byte_len = num_non_centroids * core::mem::size_of::<RawMemberDeltaEntry>();
        let cp_start = deltas_start + aligned_member_deltas_byte_len(num_non_centroids);
        let num_cps = num_non_centroids.div_ceil(SEQ_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps * core::mem::size_of::<ClusterDeltaOffset>();

        let lens_bytes = &bytes[..lens_byte_len];
        let delta_bytes = &bytes[deltas_start..deltas_start + deltas_byte_len];
        let cp_bytes = &bytes[cp_start..cp_start + cp_byte_len];

        let seq_lens: &'a [u16] = if lens_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(lens_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir seq_lens slice cast error: {e}"))?
        };
        let member_deltas: &'a [RawMemberDeltaEntry] = if delta_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(delta_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir member_deltas slice cast error: {e}"))?
        };
        let checkpoints: &'a [ClusterDeltaOffset] = if cp_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(cp_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir checkpoints slice cast error: {e}"))?
        };
        Ok(SeqDirView {
            seq_lens,
            member_deltas,
            checkpoints,
        })
    }

    fn parse_biophys_index_section(
        raw: &'a [u8],
        header: &RawHeader,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<BiophysIndexView<'a>> {
        let bytes = Self::slice_section(raw, header, SectionKind::BiophysIndex, policy)?;
        let num_seqs = header.num_seqs as usize;
        let num_multi_clusters = header.num_multi_clusters as usize;
        let expected_bytes = expected_soa_biophys_index_byte_len(num_seqs, num_multi_clusters);
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "Section 6 (SoaBiophysIndex) byte length {} != expected {} for {num_seqs} sequences and {num_multi_clusters} multi-member clusters",
                bytes.len(),
                expected_bytes
            );
        }
        if bytes.is_empty() {
            return Ok(BiophysIndexView { soa: None });
        }
        let soa =
            SoaBiophysView::from_bytes(bytes, num_seqs, num_multi_clusters).ok_or_else(|| {
                anyhow::anyhow!("Invalid Section 6 (SoaBiophysView) header or column descriptors")
            })?;
        Ok(BiophysIndexView { soa: Some(soa) })
    }

    fn slice_section(
        raw: &'a [u8],
        header: &RawHeader,
        kind: SectionKind,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<&'a [u8]> {
        slice_validated_section(
            raw,
            header.descriptor(kind),
            kind.as_usize(),
            kind.name(),
            policy,
        )
    }

    fn cast_pod_section<T: bytemuck::Pod>(
        raw: &'a [u8],
        header: &RawHeader,
        kind: SectionKind,
        expected_count: u64,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<&'a [T]> {
        cast_validated_pod_section(
            raw,
            header.descriptor(kind),
            kind.as_usize(),
            kind.name(),
            expected_count,
            policy,
        )
    }

    #[inline]
    #[must_use]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.raw
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a RawHeader {
        self.header
    }

    /// Slice of multi-member cluster records (`0..num_multi_clusters`) in Section 1 (`ClusterDir`).
    #[inline]
    #[must_use]
    pub const fn clusters(&self) -> &'a [RawClusterMeta] {
        self.clusters
    }

    #[inline]
    #[must_use]
    pub const fn seq_dir(&self) -> SeqDirView<'a> {
        self.seq_dir
    }

    #[inline]
    #[must_use]
    pub const fn seq_lens(&self) -> &'a [u16] {
        self.seq_dir.seq_lens()
    }

    #[inline]
    #[must_use]
    pub const fn centroid_arena(&self) -> &'a [u8] {
        self.centroid_arena
    }

    #[inline]
    #[must_use]
    pub const fn metadata_arena(&self) -> &'a [u8] {
        self.metadata_arena
    }

    #[inline]
    #[must_use]
    pub const fn syncmer_arena(&self) -> &'a [u8] {
        self.syncmer_arena
    }

    #[inline]
    #[must_use]
    pub fn syncmer_index(&self) -> Option<SyncmerIndexView<'a>> {
        SyncmerIndexView::from_validated(self.syncmer_arena)
    }

    /// Returns the zero-copy [`ProvenanceView`] decoded from Section 0 (`31,744..32,768`),
    /// or `None` if the vault is unstamped (`magic == [0u8; 8]`).
    #[inline]
    #[must_use]
    pub fn provenance_view(&self) -> Option<ProvenanceView<'a>> {
        validate_section0_provenance_block(self.raw).ok().flatten()
    }

    /// O(1) zero-allocation point lookup `SeqId -> RawSeqEntry` when `(cluster_id, first_seq_id)` are known.
    #[inline]
    #[must_use]
    pub fn seq_entry_in_cluster(
        &self,
        cluster_id: ClusterId,
        first_seq_id: u32,
        seq_id: SeqId,
    ) -> Option<RawSeqEntry> {
        let raw_id = seq_id.get();
        let seq_len = self.seq_dir.seq_len(seq_id)?;
        if raw_id == first_seq_id || u64::from(raw_id) >= self.header.multi_member_seq_end {
            Some(RawSeqEntry {
                seq_len,
                local_delta_len: 0,
                pct_id_to_centroid: 100,
                cov_to_centroid: 100,
            })
        } else {
            let d = self
                .seq_dir
                .member_delta(seq_id, cluster_id, first_seq_id)?;
            Some(RawSeqEntry {
                seq_len,
                local_delta_len: d.local_delta_len,
                pct_id_to_centroid: d.pct_id_to_centroid,
                cov_to_centroid: d.cov_to_centroid,
            })
        }
    }

    /// Point lookup `SeqId -> RawSeqEntry` synthesizing centroid/singleton attributes seamlessly.
    #[inline]
    #[must_use]
    pub fn seq_entry(&self, seq_id: SeqId) -> Option<RawSeqEntry> {
        let raw_id = seq_id.get();
        let seq_len = self.seq_dir.seq_len(seq_id)?;
        if u64::from(raw_id) >= self.header.multi_member_seq_end {
            return Some(RawSeqEntry {
                seq_len,
                local_delta_len: 0,
                pct_id_to_centroid: 100,
                cov_to_centroid: 100,
            });
        }
        let cid = self.cluster_id_for_seq(seq_id)?;
        let meta = self.clusters.get(cid.get() as usize)?;
        self.seq_entry_in_cluster(cid, meta.first_seq_id, seq_id)
    }

    /// Resolves the owning `ClusterId` for `seq_id` ($O(1)$ for Range B singletons, $O(\log C_{\text{multi}})$ for Range A).
    #[inline]
    #[must_use]
    pub fn cluster_id_for_seq(&self, seq_id: SeqId) -> Option<ClusterId> {
        let raw_id = seq_id.get();
        if u64::from(raw_id) >= self.header.num_seqs {
            return None;
        }
        if u64::from(raw_id) >= self.header.multi_member_seq_end {
            let singleton_rank = u64::from(raw_id) - self.header.multi_member_seq_end;
            let cid = (self.header.num_multi_clusters + singleton_rank) as u32;
            return ClusterId::new(cid);
        }
        let idx = self
            .clusters
            .partition_point(|c| c.first_seq_id <= raw_id)
            .checked_sub(1)?;
        let meta = self.clusters.get(idx)?;
        if meta.seq_id_range().contains(&raw_id) {
            ClusterId::new(idx as u32)
        } else {
            None
        }
    }

    /// Resolves `(ClusterId, RawClusterMeta)` for `seq_id` starting from `start_cluster_idx`,
    /// checking the current and immediately adjacent cluster in $O(1)$ before binary searching
    /// the remaining prefix or suffix (or resolving Range B singletons in $O(1)$).
    #[inline]
    #[must_use]
    pub fn cluster_id_for_seq_from(
        &self,
        seq_id: SeqId,
        start_cluster_idx: usize,
    ) -> Option<(ClusterId, RawClusterMeta)> {
        let raw_id = seq_id.get();
        if u64::from(raw_id) >= self.header.num_seqs {
            return None;
        }
        if u64::from(raw_id) >= self.header.multi_member_seq_end {
            let singleton_rank = u64::from(raw_id) - self.header.multi_member_seq_end;
            let cid = ClusterId::new((self.header.num_multi_clusters + singleton_rank) as u32)?;
            let meta = self.cluster_meta(cid)?;
            return Some((cid, meta));
        }
        if self.clusters.is_empty() {
            return None;
        }
        let cur_idx = start_cluster_idx.min(self.clusters.len() - 1);
        let cur_meta = self.clusters[cur_idx];
        if cur_meta.seq_id_range().contains(&raw_id) {
            let cid = ClusterId::new(cur_idx as u32)?;
            return Some((cid, cur_meta));
        }
        let idx = if raw_id > cur_meta.first_seq_id {
            let next_idx = cur_idx + 1;
            let next_meta = *self.clusters.get(next_idx)?;
            if next_meta.seq_id_range().contains(&raw_id) {
                let cid = ClusterId::new(next_idx as u32)?;
                return Some((cid, next_meta));
            }
            if raw_id < next_meta.first_seq_id {
                return None;
            }
            next_idx + gallop_cluster_index(&self.clusters[next_idx..], raw_id)
        } else {
            self.clusters[..cur_idx]
                .partition_point(|c| c.first_seq_id <= raw_id)
                .checked_sub(1)?
        };
        let meta = *self.clusters.get(idx)?;
        if meta.seq_id_range().contains(&raw_id) {
            let cid = ClusterId::new(idx as u32)?;
            Some((cid, meta))
        } else {
            None
        }
    }

    /// Resolves a cluster member's `RawSeqEntry` and its `ClusterMemberRole` (`Centroid` vs
    /// `DeltaRecord { offset, byte_len }`) in $O(1)$ (**at most 15 `u16` additions, `< 4 ns`**)
    /// when `cluster_id` is already known (`INV-ZERO-REDUNDANT-CLUSTER-LOOKUP`).
    #[inline]
    #[must_use]
    pub fn resolve_cluster_member_with_id(
        &self,
        cluster_id: ClusterId,
        cluster_meta: &RawClusterMeta,
        seq_id: SeqId,
    ) -> Option<(RawSeqEntry, ClusterMemberRole)> {
        let raw_id = seq_id.get();
        if !cluster_meta.seq_id_range().contains(&raw_id) {
            return None;
        }
        if raw_id == cluster_meta.first_seq_id || cluster_meta.member_count <= 1 {
            let seq_len = self.seq_dir.seq_len(seq_id)?;
            return Some((
                RawSeqEntry {
                    seq_len,
                    local_delta_len: 0,
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                },
                ClusterMemberRole::Centroid,
            ));
        }
        let entry = self.seq_entry_in_cluster(cluster_id, cluster_meta.first_seq_id, seq_id)?;
        let offset = self
            .seq_dir
            .delta_offset(seq_id, cluster_id, cluster_meta.first_seq_id)?;
        let role = ClusterMemberRole::DeltaRecord {
            offset,
            byte_len: entry.local_delta_len,
        };
        Some((entry, role))
    }

    /// Creates a stateful [`SequentialClusterMemberCursor`] for `cluster_id` and `cluster_meta`
    /// (`INV-CLUSTER-MEMBER-O1-RESOLVE-11`, `INV-STORAGE-CLUSTER-CURSOR-SLICE-16`).
    #[inline]
    #[must_use]
    pub fn sequential_cluster_member_cursor(
        &self,
        cluster_id: ClusterId,
        cluster_meta: &RawClusterMeta,
    ) -> SequentialClusterMemberCursor<'a> {
        let first_seq_id = cluster_meta.first_seq_id;
        let range_end = first_seq_id.saturating_add(cluster_meta.member_count);
        let lens = self.seq_dir.seq_lens;
        let start_idx = (first_seq_id as usize).min(lens.len());
        let end_idx = (range_end as usize).min(lens.len());
        let cluster_seq_lens = &lens[start_idx..end_idx];

        let cluster_deltas = if cluster_meta.member_count > 1
            && u64::from(first_seq_id) < self.header.multi_member_seq_end
            && let Some(first_nc) = first_seq_id.checked_sub(cluster_id.get())
        {
            let deltas = self.seq_dir.member_deltas;
            let nc_start = (first_nc as usize).min(deltas.len());
            let nc_end = nc_start
                .saturating_add((cluster_meta.member_count - 1) as usize)
                .min(deltas.len());
            &deltas[nc_start..nc_end]
        } else {
            &[]
        };

        SequentialClusterMemberCursor {
            seq_dir: self.seq_dir,
            cluster_seq_lens,
            cluster_deltas,
            cluster_id,
            first_seq_id,
            expected_next_raw_id: first_seq_id.saturating_add(1),
            running_delta_offset: 0,
        }
    }

    /// Resolves `ClusterId` for `cluster_meta` in $O(1)$ safe pointer-address arithmetic when
    /// `cluster_meta` is a borrowed element of `self.clusters`, falling back to
    /// `self.cluster_id_for_seq` for synthetic/stack-allocated `RawClusterMeta` values
    /// (`INV-CLUSTER-MEMBER-O1-RESOLVE-11`).
    #[inline]
    fn cluster_id_for_meta(&self, cluster_meta: &RawClusterMeta) -> Option<ClusterId> {
        let elem_size = core::mem::size_of::<RawClusterMeta>();
        let base_addr = self.clusters.as_ptr().addr();
        let meta_addr = core::ptr::from_ref(cluster_meta).addr();
        let byte_diff = meta_addr.wrapping_sub(base_addr);
        if byte_diff.is_multiple_of(elem_size) {
            let idx = byte_diff / elem_size;
            if let Some(c) = self.clusters.get(idx)
                && c.first_seq_id == cluster_meta.first_seq_id
                && let Ok(idx_u32) = u32::try_from(idx)
                && let Some(cid) = ClusterId::new(idx_u32)
            {
                return Some(cid);
            }
        }
        self.cluster_id_for_seq(SeqId::new(cluster_meta.first_seq_id)?)
    }

    /// Resolves a cluster member's `RawSeqEntry` and its `ClusterMemberRole` (`Centroid` vs
    /// `DeltaRecord { offset, byte_len }`).
    #[inline]
    #[must_use]
    pub fn resolve_cluster_member(
        &self,
        cluster_meta: &RawClusterMeta,
        seq_id: SeqId,
    ) -> Option<(RawSeqEntry, ClusterMemberRole)> {
        let raw_id = seq_id.get();
        if !cluster_meta.seq_id_range().contains(&raw_id) {
            return None;
        }
        if raw_id == cluster_meta.first_seq_id || cluster_meta.member_count <= 1 {
            let seq_len = self.seq_dir.seq_len(seq_id)?;
            return Some((
                RawSeqEntry {
                    seq_len,
                    local_delta_len: 0,
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                },
                ClusterMemberRole::Centroid,
            ));
        }
        let cid = self.cluster_id_for_meta(cluster_meta)?;
        self.resolve_cluster_member_with_id(cid, cluster_meta, seq_id)
    }

    /// Total number of clusters (`num_multi_clusters` + singletons) in the vault.
    #[inline]
    #[must_use]
    pub const fn num_clusters(&self) -> usize {
        self.header.num_clusters as usize
    }

    /// Number of multi-member clusters (`member_count >= 2`) in `ClusterDir`.
    #[inline]
    #[must_use]
    pub const fn num_multi_clusters(&self) -> usize {
        self.header.num_multi_clusters as usize
    }

    /// Resolves `cluster_id`'s `SeqId` range (`first_seq_id..first_seq_id + member_count`) in $O(1)$
    /// without scanning checkpoints.
    #[inline]
    #[must_use]
    pub fn cluster_seq_id_range(&self, cluster_id: ClusterId) -> core::ops::Range<u32> {
        let c_idx = cluster_id.get() as usize;
        if let Some(m) = self.clusters.get(c_idx) {
            m.seq_id_range()
        } else if (c_idx as u64) < self.header.num_clusters {
            let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
            let seq_id_raw = (self.header.multi_member_seq_end + singleton_rank) as u32;
            seq_id_raw..seq_id_raw.saturating_add(1)
        } else {
            0..0
        }
    }

    /// Resolves `cluster_id`'s canonical sequence length in $O(1)$ without constructing full `RawClusterMeta`.
    #[inline]
    #[must_use]
    pub fn cluster_centroid_len(&self, cluster_id: ClusterId) -> Option<u16> {
        let c_idx = cluster_id.get() as usize;
        if let Some(m) = self.clusters.get(c_idx) {
            Some(m.centroid_len)
        } else if (c_idx as u64) < self.header.num_clusters {
            let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
            let seq_idx = (self.header.multi_member_seq_end + singleton_rank) as usize;
            self.seq_dir.seq_lens().get(seq_idx).copied()
        } else {
            None
        }
    }

    /// Resolves `cluster_id`'s 5-bit packed AA byte offset in Sub-arena 3A in $O(1)$ via
    /// `canonical_seq_checkpoints` (`64`-cluster stride).
    #[inline]
    #[must_use]
    pub fn canonical_seq_offset(&self, cluster_id: ClusterId) -> Option<u64> {
        let c_idx = cluster_id.get() as usize;
        if let Some(m) = self.clusters.get(c_idx) {
            return Some(m.centroid_data_offset);
        }
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let cp_table_start = align_up(self.header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
        let num_seq_cps =
            (self.header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
        let cp_table_end = cp_table_start.checked_add(num_seq_cps * core::mem::size_of::<u64>())?;
        let cp_bytes = self.centroid_arena.get(cp_table_start..cp_table_end)?;
        let cp_slice: &[u64] = bytemuck::try_cast_slice(cp_bytes).ok()?;
        let cp_idx = c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE;
        let mut offset = *cp_slice.get(cp_idx)?;
        let scan_start = cp_idx * CANONICAL_SEQ_CHECKPOINT_STRIDE;
        for k in scan_start..c_idx {
            let len = if let Some(m) = self.clusters.get(k) {
                m.centroid_len as usize
            } else {
                let rank = (k as u64) - self.header.num_multi_clusters;
                let s_idx = (self.header.multi_member_seq_end + rank) as usize;
                (*self.seq_dir.seq_lens().get(s_idx)?) as usize
            };
            offset = offset.saturating_add(pvault_core::packed::packed_5bit_byte_len(len) as u64);
        }
        Some(offset)
    }

    /// Resolves `(seq_len, centroid_data_offset)` for a Range B singleton (`raw_seq_id >= multi_member_seq_end`),
    /// reusing a monotonic `(next_c_idx, next_offset)` cursor within the same 64-cluster checkpoint block.
    #[inline]
    #[must_use]
    pub fn resolve_singleton_len_and_offset_from(
        &self,
        seq_id: SeqId,
        cursor: &mut Option<(usize, u64)>,
    ) -> Option<(u16, u64)> {
        let raw_id = seq_id.get();
        if u64::from(raw_id) < self.header.multi_member_seq_end
            || u64::from(raw_id) >= self.header.num_seqs
        {
            return None;
        }
        let seq_lens = self.seq_dir.seq_lens();
        let seq_len = *seq_lens.get(raw_id as usize)?;
        let singleton_rank = u64::from(raw_id) - self.header.multi_member_seq_end;
        let c_idx = (self.header.num_multi_clusters + singleton_rank) as usize;
        let cp_idx = c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE;

        let (scan_start, mut offset) = match *cursor {
            Some((prev_c_idx, prev_off))
                if prev_c_idx <= c_idx
                    && prev_c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE == cp_idx =>
            {
                (prev_c_idx, prev_off)
            }
            _ => {
                let cp_table_start =
                    align_up(self.header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
                let num_seq_cps =
                    (self.header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
                let cp_table_end =
                    cp_table_start.checked_add(num_seq_cps * core::mem::size_of::<u64>())?;
                let cp_bytes = self.centroid_arena.get(cp_table_start..cp_table_end)?;
                let cp_slice: &[u64] = bytemuck::try_cast_slice(cp_bytes).ok()?;
                (
                    cp_idx * CANONICAL_SEQ_CHECKPOINT_STRIDE,
                    *cp_slice.get(cp_idx)?,
                )
            }
        };

        for k in scan_start..c_idx {
            let len = if let Some(m) = self.clusters.get(k) {
                m.centroid_len as usize
            } else {
                let rank = (k as u64) - self.header.num_multi_clusters;
                let s_idx = (self.header.multi_member_seq_end + rank) as usize;
                (*seq_lens.get(s_idx)?) as usize
            };
            offset = offset.saturating_add(pvault_core::packed::packed_5bit_byte_len(len) as u64);
        }
        let next_off = offset
            .saturating_add(pvault_core::packed::packed_5bit_byte_len(seq_len as usize) as u64);
        *cursor = Some((c_idx + 1, next_off));
        Some((seq_len, offset))
    }

    /// O(1) zero-allocation cluster lookup `ClusterId -> RawClusterMeta` (synthesizing Range B singletons on the fly).
    #[inline]
    #[must_use]
    pub fn cluster_meta(&self, cluster_id: ClusterId) -> Option<RawClusterMeta> {
        let c_idx = cluster_id.get() as usize;
        if let Some(&meta) = self.clusters.get(c_idx) {
            return Some(meta);
        }
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
        let seq_id_raw = (self.header.multi_member_seq_end + singleton_rank) as u32;
        let centroid_len = *self.seq_dir.seq_lens().get(seq_id_raw as usize)?;
        let centroid_data_offset = self.canonical_seq_offset(cluster_id)?;
        Some(RawClusterMeta {
            first_seq_id: seq_id_raw,
            member_count: 1,
            centroid_len,
            delta_shard_id: pvault_core::types::ShardId::MONOLITHIC.get(),
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset,
        })
    }

    /// Returns the contiguous 5-bit AA sub-arena prefix `[0..aa_arena_aligned_bytes)` of Section 3
    /// (`CentroidArena`).
    #[inline]
    #[must_use]
    pub fn centroid_aa_arena(&self) -> &'a [u8] {
        let aa_raw_end = self.header.centroid_aa_bytes as usize;
        if aa_raw_end == 0 {
            return &[];
        }
        let aligned_end = align_up(aa_raw_end, CACHE_LINE_ALIGN).min(self.centroid_arena.len());
        &self.centroid_arena[..aligned_end]
    }

    /// Returns the relative byte spans (`seq_lens_span`, `member_deltas_only_span`, `member_deltas_and_checkpoints_span`)
    /// inside Section 2 (`SeqDir`, `INV-MADVISE-SUBSPAN-LAYOUT-2`).
    #[inline]
    #[must_use]
    pub fn seq_dir_relative_spans(
        &self,
    ) -> (
        core::ops::Range<usize>,
        core::ops::Range<usize>,
        core::ops::Range<usize>,
    ) {
        let sec_len = self.header.descriptor(SectionKind::SeqDir).byte_len as usize;
        if sec_len == 0 {
            return (0..0, 0..0, 0..0);
        }
        let num_seqs = self.header.num_seqs as usize;
        let num_non_centroids =
            (self.header.multi_member_seq_end - self.header.num_multi_clusters) as usize;
        let deltas_start = aligned_seq_lens_byte_len(num_seqs).min(sec_len);
        let deltas_end = deltas_start
            .saturating_add(aligned_member_deltas_byte_len(num_non_centroids))
            .min(sec_len);
        let cp_end = deltas_end
            .saturating_add(aligned_seq_checkpoints_byte_len(num_non_centroids))
            .min(sec_len);
        (
            0..deltas_start,
            deltas_start..deltas_end,
            deltas_start..cp_end,
        )
    }

    /// Returns the relative byte spans (`aa_arena_span`, `checkpoints_span`, `entropy_arena_span`)
    /// inside Section 3 (`CentroidArena`, `INV-MADVISE-SUBSPAN-LAYOUT-2`).
    #[inline]
    #[must_use]
    pub fn centroid_arena_relative_spans(
        &self,
    ) -> (
        core::ops::Range<usize>,
        core::ops::Range<usize>,
        core::ops::Range<usize>,
    ) {
        let sec_len = self.centroid_arena.len();
        if sec_len == 0 {
            return (0..0, 0..0, 0..0);
        }
        let seq_cp_start =
            align_up(self.header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN).min(sec_len);
        let num_seq_cps =
            (self.header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
        let ent_cp_start = seq_cp_start
            .saturating_add(num_seq_cps.saturating_mul(core::mem::size_of::<u64>()))
            .min(sec_len);
        let num_ent_cps = self.clusters.len().div_ceil(ENT_CHECKPOINT_STRIDE);
        let ent_cp_end = ent_cp_start
            .saturating_add(num_ent_cps.saturating_mul(core::mem::size_of::<u64>()))
            .min(sec_len);
        let ent_arena_start = align_up(ent_cp_end, CACHE_LINE_ALIGN).min(sec_len);
        (
            0..seq_cp_start,
            seq_cp_start..ent_arena_start,
            ent_arena_start..sec_len,
        )
    }

    /// Resolves cluster `cluster_id`'s 2-bit packed Shannon entropy bin slice from the
    /// de-interleaved `ent_sub_arena` in Section 3 (`CentroidArena`)
    /// in $O(1)$ time via the 32-cluster stride checkpoint table.
    ///
    /// Singleton clusters (`member_count <= 1` or Range B `c_idx >= num_multi_clusters`) store `0`
    /// entropy bytes on disk and return `Some(&[])`.
    #[inline]
    #[must_use]
    pub fn centroid_entropy_slice(&self, cluster_id: ClusterId) -> Option<&'a [u8]> {
        let c_idx = cluster_id.get() as usize;
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let Some(meta) = self.clusters.get(c_idx) else {
            // Range B singleton
            return Some(&[]);
        };
        if meta.member_count <= 1 {
            return Some(&[]);
        }
        let seq_cp_start = align_up(self.header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
        let num_seq_cps =
            (self.header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
        let ent_cp_start = seq_cp_start.checked_add(num_seq_cps * core::mem::size_of::<u64>())?;
        let num_ent_cps = self.clusters.len().div_ceil(ENT_CHECKPOINT_STRIDE);
        let ent_cp_bytes_len = num_ent_cps.checked_mul(core::mem::size_of::<u64>())?;
        let ent_cp_end = ent_cp_start.checked_add(ent_cp_bytes_len)?;
        let ent_arena_start = align_up(ent_cp_end, CACHE_LINE_ALIGN);
        let cp_bytes = self.centroid_arena.get(ent_cp_start..ent_cp_end)?;
        let cp_slice: &[u64] = bytemuck::try_cast_slice(cp_bytes).ok()?;
        let cp_idx = c_idx / ENT_CHECKPOINT_STRIDE;
        let mut ent_off = (*cp_slice.get(cp_idx)?) as usize;
        let scan_start = cp_idx * ENT_CHECKPOINT_STRIDE;
        for m in &self.clusters[scan_start..c_idx] {
            if m.member_count > 1 {
                ent_off = ent_off.checked_add(pvault_core::packed::packed_2bit_byte_len(
                    m.centroid_len as usize,
                ))?;
            }
        }
        let ent_len = pvault_core::packed::packed_2bit_byte_len(meta.centroid_len as usize);
        let abs_start = ent_arena_start.checked_add(ent_off)?;
        self.centroid_arena
            .get(abs_start..abs_start.checked_add(ent_len)?)
    }

    /// Unpacks the 2-bit Shannon entropy bins for `cluster_id` into a reusable `Vec<EntropyBin>` buffer.
    #[inline]
    pub fn unpack_centroid_entropy_into(
        &self,
        cluster_id: ClusterId,
        out: &mut Vec<pvault_core::types::EntropyBin>,
    ) -> bool {
        let Some(len_u16) = self.cluster_centroid_len(cluster_id) else {
            return false;
        };
        let len = len_u16 as usize;
        let c_idx = cluster_id.get() as usize;
        let is_singleton = self.clusters.get(c_idx).is_none_or(|m| m.member_count <= 1);
        if is_singleton {
            out.clear();
            out.resize(len, pvault_core::types::EntropyBin::Conserved);
            return true;
        }
        let Some(slice) = self.centroid_entropy_slice(cluster_id) else {
            return false;
        };
        pvault_core::packed::unpack_entropy_2bit_into(slice, len, out);
        true
    }

    /// Unpacks the 2-bit Shannon entropy bins for `cluster_id` from the de-interleaved `ent_sub_arena`.
    #[inline]
    #[must_use]
    pub fn unpack_centroid_entropy(
        &self,
        cluster_id: ClusterId,
    ) -> Option<Vec<pvault_core::types::EntropyBin>> {
        let len = self.cluster_centroid_len(cluster_id)? as usize;
        let mut out = Vec::with_capacity(len);
        self.unpack_centroid_entropy_into(cluster_id, &mut out)
            .then_some(out)
    }

    /// Computes the percentage (`0.0..=100.0`) of centroid columns in `cluster_id` with
    /// `EntropyBin::Conserved` ($H < 0.25\text{ bits}$) in $O(L / 32)$ time via SWAR `POPCNT`
    /// without allocating a `Vec<EntropyBin>`.
    #[inline]
    #[must_use]
    pub fn cluster_conserved_pct(&self, cluster_id: ClusterId) -> Option<f32> {
        let centroid_len = self.cluster_centroid_len(cluster_id)?;
        if centroid_len == 0 {
            return Some(0.0);
        }
        let c_idx = cluster_id.get() as usize;
        if self.clusters.get(c_idx).is_none_or(|m| m.member_count <= 1) {
            return Some(100.0);
        }
        let slice = self.centroid_entropy_slice(cluster_id)?;
        let conserved =
            pvault_core::packed::count_conserved_entropy_2bit(slice, centroid_len as usize);
        Some((100.0 * (conserved as f32)) / f32::from(centroid_len))
    }

    #[inline]
    #[must_use]
    pub const fn biophys_index(&self) -> BiophysIndexView<'a> {
        self.biophys_index
    }

    /// Returns the zero-copy 14-column planar [`SoaBiophysView`] in Section 6 (`BiophysIndex`).
    #[inline]
    #[must_use]
    pub const fn soa_biophys(&self) -> Option<SoaBiophysView<'a>> {
        self.biophys_index.soa()
    }

    /// Reconstructs a `RawSeqBiophys` record for `seq_idx` from the planar `SoaBiophysView`.
    #[inline]
    #[must_use]
    pub fn seq_biophys_at(&self, seq_idx: usize) -> Option<RawSeqBiophys> {
        self.biophys_index.raw_seq_biophys(seq_idx)
    }

    /// Reconstructs a `RawSeqBiophys` record for `seq_id` from the planar `SoaBiophysView`.
    #[inline]
    #[must_use]
    pub fn seq_biophys(&self, seq_id: SeqId) -> Option<RawSeqBiophys> {
        self.biophys_index.raw_seq_biophys(seq_id.get() as usize)
    }

    /// Zero-copy slice view of all `RawClusterBiophysZone` records (`0..num_multi_clusters`) in Section 6 (`BiophysIndex`).
    #[inline]
    #[must_use]
    pub fn cluster_biophys_zones(&self) -> &'a [RawClusterBiophysZone] {
        self.biophys_index.cluster_zones()
    }

    /// Resolves or synthesizes the `RawClusterBiophysZone` for `cluster_id` (Range A multi-member or Range B singleton).
    #[inline]
    #[must_use]
    pub fn cluster_biophys_zone(&self, cluster_id: ClusterId) -> Option<RawClusterBiophysZone> {
        let c_idx = cluster_id.get() as usize;
        let zones = self.biophys_index.cluster_zones();
        if let Some(&zone) = zones.get(c_idx) {
            return Some(zone);
        }
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
        let seq_idx = (self.header.multi_member_seq_end + singleton_rank) as usize;
        let seq_len = *self.seq_dir.seq_lens().get(seq_idx)?;
        let soa = self.soa_biophys()?;
        let raw = soa.raw_seq_biophys(seq_idx);
        Some(soa.singleton_zone(seq_idx, seq_len, raw))
    }
}
