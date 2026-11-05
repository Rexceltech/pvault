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
    CANONICAL_SEQ_CHECKPOINT_STRIDE, ClusterBiophysZone, ClusterDeltaOffset, ClusterId,
    ClusterMemberRole, DELTA_CHECKPOINT_STRIDE, FamilyId, PDOM_FLAG_PROTEIN_CSR,
    PROVENANCE_BLOCK_BYTES, PROVENANCE_BLOCK_OFFSET, PVDOM_SIDECAR_MAGIC, PfamTier, ProvenanceView,
    RawClusterDecodeMeta, RawClusterMeta, RawDomSidecarDirectory, RawProvenanceBlock,
    RawSectionDescriptor, RawSeqBiophys, RawSeqEntry, SEQ_CHECKPOINT_STRIDE, SectionKind, SeqId,
    SidecarHeader, SidecarKind, aligned_cluster_centroid_lens_byte_len,
    aligned_cluster_decode_meta_byte_len, aligned_cluster_seq_offsets_byte_len,
    aligned_member_delta_lens_byte_len, aligned_member_u8_col_byte_len,
    aligned_seq_checkpoints_byte_len, aligned_seq_lens_byte_len, expected_cluster_dir_byte_len,
    expected_seq_dir_v2_byte_len, expected_soa_biophys_index_byte_len,
    soa_biophys_column_stats_offset,
};
pub use pvault_core::types::{PVAULT_MAGIC, RawVaultColumnStats};
use std::num::NonZeroU16;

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

/// Serializes a `.pdom` domain/tier sidecar buffer bound to `parent_header` (`INV-P2-SIDECAR-DOM`, `INV-P2-PFAM-TIERS`, `INV-PDOM-PROTEIN-CSR`).
#[must_use]
pub fn build_dom_sidecar_bytes(
    parent_header: &RawHeader,
    domain_bounds: &[[u16; 2]],
    family_ids: &[u32],
    tier_masks: &[u8],
) -> Vec<u8> {
    #[expect(clippy::cast_possible_truncation, reason = "SeqId indices fit in u32")]
    let num_seqs = tier_masks.len() as u32;
    let identity_proteins: Vec<u32> = (0..num_seqs).collect();
    build_dom_sidecar_bytes_with_proteins(
        parent_header,
        domain_bounds,
        family_ids,
        tier_masks,
        &identity_proteins,
        num_seqs,
    )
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

/// Rounds `val` up to the next multiple of `align` (`align` must be a power of two).
#[inline]
#[must_use]
pub const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

/// Zero-copy planar view over Section 1 (`ClusterDir`, `INV-CLUSTER-DIR-HOT-CSR`):
/// - `seq_offsets: [u32; C + 1]` (`member_count(c) = seq_offsets[c+1] - seq_offsets[c]`),
/// - `centroid_lens: [u16; C]`,
/// - `decode_meta: [RawClusterDecodeMeta; C]`,
/// - `delta_checkpoints: [u64; C.div_ceil(64)]`,
/// - `canonical_seq_checkpoints: [u64; num_clusters.div_ceil(64)]` (borrowed from Section 3).
#[derive(Copy, Clone, Debug, Default)]
pub struct ClusterDirView<'a> {
    seq_offsets: &'a [u32],
    centroid_lens: &'a [u16],
    decode_meta: &'a [RawClusterDecodeMeta],
    delta_checkpoints: &'a [u64],
    canonical_seq_checkpoints: &'a [u64],
    base_c: usize,
}

impl<'a> ClusterDirView<'a> {
    /// Constructs a `ClusterDirView` from validated planar sub-slices.
    #[inline]
    #[must_use]
    pub const fn new(
        seq_offsets: &'a [u32],
        centroid_lens: &'a [u16],
        decode_meta: &'a [RawClusterDecodeMeta],
        delta_checkpoints: &'a [u64],
        canonical_seq_checkpoints: &'a [u64],
    ) -> Self {
        Self {
            seq_offsets,
            centroid_lens,
            decode_meta,
            delta_checkpoints,
            canonical_seq_checkpoints,
            base_c: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.centroid_lens.len()
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.centroid_lens.is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn base_cluster_index(self) -> usize {
        self.base_c
    }

    /// Monotonic `C + 1` CSR sequence offset array (`&[]` when `self.is_empty()`).
    #[inline]
    #[must_use]
    pub const fn seq_offsets(self) -> &'a [u32] {
        self.seq_offsets
    }

    /// Planar centroid length array (`[u16; C]`).
    #[inline]
    #[must_use]
    pub const fn centroid_lens(self) -> &'a [u16] {
        self.centroid_lens
    }

    /// Cold cluster decode metadata array (`[RawClusterDecodeMeta; num_multi_clusters]`).
    #[inline]
    #[must_use]
    pub const fn decode_meta(self) -> &'a [RawClusterDecodeMeta] {
        self.decode_meta
    }

    /// 64-cluster stride `DeltaArena` base byte offset checkpoints.
    #[inline]
    #[must_use]
    pub const fn delta_checkpoints(self) -> &'a [u64] {
        self.delta_checkpoints
    }

    /// 64-cluster stride `CentroidArena` 5-bit AA base byte offset checkpoints.
    #[inline]
    #[must_use]
    pub const fn canonical_seq_checkpoints(self) -> &'a [u64] {
        self.canonical_seq_checkpoints
    }

    /// Returns a sub-view over `range` (`start..end` within `0..self.len()`) in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn subslice(self, range: core::ops::Range<usize>) -> Self {
        let end = range.end.min(self.centroid_lens.len());
        let start = range.start.min(end);
        if start == end {
            return Self {
                seq_offsets: &[],
                centroid_lens: &[],
                decode_meta: self.decode_meta,
                delta_checkpoints: self.delta_checkpoints,
                canonical_seq_checkpoints: self.canonical_seq_checkpoints,
                base_c: self.base_c + start,
            };
        }
        Self {
            seq_offsets: &self.seq_offsets[start..=end],
            centroid_lens: &self.centroid_lens[start..end],
            decode_meta: self.decode_meta,
            delta_checkpoints: self.delta_checkpoints,
            canonical_seq_checkpoints: self.canonical_seq_checkpoints,
            base_c: self.base_c + start,
        }
    }

    #[inline]
    #[must_use]
    pub fn first_seq_id(self, rel_c: usize) -> Option<u32> {
        if rel_c >= self.centroid_lens.len() {
            return None;
        }
        Some(self.seq_offsets[rel_c])
    }

    #[inline]
    #[must_use]
    pub fn member_count(self, rel_c: usize) -> Option<u32> {
        if rel_c >= self.centroid_lens.len() {
            return None;
        }
        Some(self.seq_offsets[rel_c + 1] - self.seq_offsets[rel_c])
    }

    #[inline]
    #[must_use]
    pub fn seq_id_range(self, rel_c: usize) -> Option<core::ops::Range<u32>> {
        if rel_c >= self.centroid_lens.len() {
            return None;
        }
        Some(self.seq_offsets[rel_c]..self.seq_offsets[rel_c + 1])
    }

    #[inline]
    #[must_use]
    pub fn centroid_len(self, rel_c: usize) -> Option<u16> {
        self.centroid_lens.get(rel_c).copied()
    }

    /// Reconstructs the hot scan fields (`first_seq_id`, `member_count`, `centroid_len`) of
    /// [`RawClusterMeta`] for `rel_c` touching only `seq_offsets` and `centroid_lens` (`6 B/cluster`).
    #[inline]
    #[must_use]
    pub fn hot_meta_at(self, rel_c: usize) -> RawClusterMeta {
        if rel_c >= self.centroid_lens.len() || rel_c + 1 >= self.seq_offsets.len() {
            return RawClusterMeta {
                first_seq_id: 0,
                member_count: 0,
                centroid_len: 0,
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            };
        }
        let first_seq_id = self.seq_offsets[rel_c];
        let member_count = self.seq_offsets[rel_c + 1] - first_seq_id;
        let centroid_len = self.centroid_lens[rel_c];
        RawClusterMeta {
            first_seq_id,
            member_count,
            centroid_len,
            delta_shard_id: 0,
            delta_block_len: 0,
            delta_block_offset: 0,
            centroid_data_offset: 0,
        }
    }

    /// Reconstructs the complete [`RawClusterMeta`] (including cold `DeltaArena` and `CentroidArena`
    /// byte offsets) for `rel_c` in $O(1)$ (`2` checkpoint array loads, zero loop).
    #[inline]
    #[must_use]
    pub fn get(self, rel_c: usize) -> Option<RawClusterMeta> {
        if rel_c >= self.centroid_lens.len() {
            return None;
        }
        let first_seq_id = self.seq_offsets[rel_c];
        let member_count = self.seq_offsets[rel_c + 1] - first_seq_id;
        let centroid_len = self.centroid_lens[rel_c];
        let abs_c = self.base_c + rel_c;
        let dm = *self.decode_meta.get(abs_c)?;
        let cp_idx = abs_c / DELTA_CHECKPOINT_STRIDE;
        let delta_base = *self.delta_checkpoints.get(cp_idx)?;
        let centroid_base = self
            .canonical_seq_checkpoints
            .get(abs_c / CANONICAL_SEQ_CHECKPOINT_STRIDE)
            .copied()
            .unwrap_or(0);
        Some(RawClusterMeta {
            first_seq_id,
            member_count,
            centroid_len,
            delta_shard_id: dm.delta_shard_id,
            delta_block_len: dm.delta_block_len,
            delta_block_offset: delta_base + u64::from(dm.delta_rel_offset),
            centroid_data_offset: centroid_base + u64::from(dm.centroid_rel_offset),
        })
    }

    #[inline]
    #[must_use]
    pub fn first(self) -> Option<RawClusterMeta> {
        self.get(0)
    }

    #[inline]
    #[must_use]
    pub fn last(self) -> Option<RawClusterMeta> {
        self.len().checked_sub(1).and_then(|idx| self.get(idx))
    }

    /// Iterates over reconstructed [`RawClusterMeta`] records in `0..self.len()`.
    #[inline]
    pub fn iter(self) -> impl ExactSizeIterator<Item = RawClusterMeta> + DoubleEndedIterator + 'a {
        (0..self.len()).map(move |i| {
            self.get(i).unwrap_or(RawClusterMeta {
                first_seq_id: 0,
                member_count: 0,
                centroid_len: 0,
                delta_shard_id: 0,
                delta_block_len: 0,
                delta_block_offset: 0,
                centroid_data_offset: 0,
            })
        })
    }
}

/// Zero-copy planar domain view over Section 2 (`SeqDir`, `INV-SEQ-DIR-PLANAR-MEMBERS`):
/// `pad64([u16; num_seqs])` + `pad64([u16; M])` + `pad64([u8; M])` + `pad64([u8; M])` +
/// `pad64([ClusterDeltaOffset; ceil(M / 16)])`.
#[derive(Copy, Clone, Debug, Default)]
pub struct SeqDirView<'a> {
    seq_lens: &'a [u16],
    member_delta_lens: &'a [u16],
    member_pct_id: &'a [u8],
    member_cov: &'a [u8],
    checkpoints: &'a [ClusterDeltaOffset],
}

impl<'a> SeqDirView<'a> {
    /// Constructs a [`SeqDirView`] from pre-validated planar slices.
    #[inline]
    #[must_use]
    pub const fn new(
        seq_lens: &'a [u16],
        member_delta_lens: &'a [u16],
        member_pct_id: &'a [u8],
        member_cov: &'a [u8],
        checkpoints: &'a [ClusterDeltaOffset],
    ) -> Self {
        Self {
            seq_lens,
            member_delta_lens,
            member_pct_id,
            member_cov,
            checkpoints,
        }
    }

    #[inline]
    #[must_use]
    pub const fn seq_lens(self) -> &'a [u16] {
        self.seq_lens
    }

    #[inline]
    #[must_use]
    pub const fn member_delta_lens(self) -> &'a [u16] {
        self.member_delta_lens
    }

    #[inline]
    #[must_use]
    pub const fn member_pct_id(self) -> &'a [u8] {
        self.member_pct_id
    }

    #[inline]
    #[must_use]
    pub const fn member_cov(self) -> &'a [u8] {
        self.member_cov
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

    /// Resolves `(local_delta_len, pct_id_to_centroid, cov_to_centroid)` for a non-centroid member
    /// `seq_id` belonging to `cluster_id` (`first_seq_id < seq_id < multi_member_seq_end`) in $O(1)$
    /// via `nc_idx = seq_id - cluster_id - 1`.
    #[inline]
    #[must_use]
    pub fn member_delta_attrs(
        self,
        seq_id: SeqId,
        cluster_id: ClusterId,
        first_seq_id: u32,
    ) -> Option<(u16, u8, u8)> {
        let raw_id = seq_id.get();
        if raw_id <= first_seq_id {
            return None;
        }
        let nc_idx = raw_id.checked_sub(cluster_id.get().checked_add(1)?)? as usize;
        let &delta_len = self.member_delta_lens.get(nc_idx)?;
        let &pct_id = self.member_pct_id.get(nc_idx)?;
        let &cov = self.member_cov.get(nc_idx)?;
        Some((delta_len, pct_id, cov))
    }

    /// Resolves the intra-cluster byte offset for `seq_id` (belonging to multi-member `cluster_id`
    /// starting at `first_seq_id`) in **at most 15 contiguous `u16` additions (`< 3 ns`)**.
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
        if nc_idx >= self.member_delta_lens.len() || first_nc_idx > nc_idx {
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

        for &dlen in &self.member_delta_lens[scan_start..nc_idx] {
            offset = offset.saturating_add(u32::from(dlen));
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

/// Zero-copy domain view over Section 6 (`SoaBiophysView` planar layout + planar cluster zone arrays).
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
    pub fn cluster_zone(self, c_idx: usize) -> Option<ClusterBiophysZone> {
        self.soa?.cluster_zone(c_idx)
    }
}

/// Zero-copy, bounds-and-CRC32C-verified view over the pinned index region (`Sections 0..=6`).
#[derive(Clone, Copy)]
pub struct PinnedIndexView<'a> {
    raw: &'a [u8],
    header: &'a RawHeader,
    cluster_dir: ClusterDirView<'a>,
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

/// Exponential galloping search over a monotonic `u32` `seq_offsets` slice (`len = K + 1`)
/// returning the largest cluster index `rel < K` such that `seq_offsets[rel] <= raw_id`
/// (`INV-SORT-CLUSTER-GALLOP-11`, `INV-CLUSTER-DIR-HOT-CSR`).
#[inline]
#[must_use]
pub fn gallop_cluster_seq_offset(seq_offsets: &[u32], raw_id: u32) -> usize {
    let num_c = seq_offsets.len().saturating_sub(1);
    debug_assert!(num_c > 0 && seq_offsets[0] <= raw_id);
    let starts = &seq_offsets[..num_c];
    let mut lo = 0usize;
    let mut step = 1usize;
    while step < starts.len() && starts[step] <= raw_id {
        lo = step;
        step <<= 1;
    }
    let hi = step.min(starts.len());
    lo + starts[lo + 1..hi].partition_point(|&first_seq_id| first_seq_id <= raw_id)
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

/// Relative byte spans inside Section 2 (`SeqDir`) for `madvise` partitioning
/// (`INV-SEQ-DIR-PLANAR-MEMBERS` & `INV-MADVISE-SUBSPAN-LAYOUT-2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqDirRelativeSpans {
    /// Hot `seq_lens: [u16; num_seqs]` column (`MADV_HUGEPAGE` + startup `MADV_WILLNEED`).
    pub seq_lens: core::ops::Range<usize>,
    /// Random-access `member_delta_lens: [u16; M]` table (page-safe interior `MADV_RANDOM`).
    pub member_delta_lens: core::ops::Range<usize>,
    /// Hot contiguous `member_pct_id: [u8; M]` + `member_cov: [u8; M]` planar scan/sort columns (`MADV_HUGEPAGE`).
    pub member_similarity_cols: core::ops::Range<usize>,
    /// Random-access 16-member stride `checkpoints: [ClusterDeltaOffset; ceil(M / 16)]` table (page-safe interior `MADV_RANDOM`).
    pub checkpoints: core::ops::Range<usize>,
}

/// Stateful $O(1)$ sequential cursor over members of a single cluster
/// (`INV-CLUSTER-MEMBER-O1-RESOLVE-11`, `INV-STORAGE-CLUSTER-CURSOR-SLICE-16`).
///
/// Pre-slices the cluster's `seq_lens`, `member_delta_lens`, `member_pct_id`, and `member_cov`
/// sub-slices once at construction time and advances `running_delta_offset` in a single `u32`
/// addition (`prev_offset + prev_delta_len`) whenever `seq_id` is consecutive
/// (`raw_id == expected_next_raw_id`), falling back to [`SeqDirView::delta_offset`] only when
/// non-consecutive `seq_id` gaps occur.
#[derive(Copy, Clone, Debug)]
pub struct SequentialClusterMemberCursor<'a> {
    seq_dir: SeqDirView<'a>,
    cluster_seq_lens: &'a [u16],
    cluster_delta_lens: &'a [u16],
    cluster_pct_id: &'a [u8],
    cluster_cov: &'a [u8],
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
        if rel_idx == 0 || self.cluster_delta_lens.is_empty() {
            return Some((100, ClusterMemberRole::Centroid));
        }
        let d_idx = rel_idx - 1;
        let &delta_len = self.cluster_delta_lens.get(d_idx)?;
        let &pct_id = self.cluster_pct_id.get(d_idx)?;
        let offset = if raw_id == self.expected_next_raw_id {
            ClusterDeltaOffset(self.running_delta_offset)
        } else {
            let seq_id = SeqId::new(raw_id)?;
            self.seq_dir
                .delta_offset(seq_id, self.cluster_id, self.first_seq_id)?
        };
        self.expected_next_raw_id = raw_id.saturating_add(1);
        self.running_delta_offset = offset.as_u32().saturating_add(u32::from(delta_len));
        Some((
            pct_id,
            ClusterMemberRole::DeltaRecord {
                offset,
                byte_len: delta_len,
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
        if rel_idx == 0 || self.cluster_delta_lens.is_empty() {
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
        let d_idx = rel_idx - 1;
        let &delta_len = self.cluster_delta_lens.get(d_idx)?;
        let &pct_id = self.cluster_pct_id.get(d_idx)?;
        let &cov = self.cluster_cov.get(d_idx)?;
        let offset = if raw_id == self.expected_next_raw_id {
            ClusterDeltaOffset(self.running_delta_offset)
        } else {
            self.seq_dir
                .delta_offset(seq_id, self.cluster_id, self.first_seq_id)?
        };
        self.expected_next_raw_id = raw_id.saturating_add(1);
        self.running_delta_offset = offset.as_u32().saturating_add(u32::from(delta_len));
        Some((
            RawSeqEntry {
                seq_len,
                local_delta_len: delta_len,
                pct_id_to_centroid: pct_id,
                cov_to_centroid: cov,
            },
            ClusterMemberRole::DeltaRecord {
                offset,
                byte_len: delta_len,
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

        let centroid_arena = Self::slice_section(raw, header, SectionKind::CentroidArena, policy)?;
        let canonical_seq_checkpoints =
            Self::parse_canonical_seq_checkpoints(centroid_arena, header)?;
        let cluster_dir =
            Self::parse_cluster_dir_section(raw, header, canonical_seq_checkpoints, policy)?;
        let seq_dir = Self::parse_seq_dir_section(raw, header, policy)?;
        let metadata_arena = Self::slice_section(raw, header, SectionKind::MetadataArena, policy)?;
        let syncmer_arena = Self::slice_section(raw, header, SectionKind::SyncmerIndex, policy)?;
        let _ = SyncmerIndexView::parse_and_validate(syncmer_arena, header.num_clusters)?;
        let biophys_index = Self::parse_biophys_index_section(raw, header, policy)?;

        Ok(Self {
            raw,
            header,
            cluster_dir,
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

        let centroid_arena = slice_fast(SectionKind::CentroidArena);
        let canonical_seq_checkpoints = if centroid_arena.is_empty() || header.num_clusters == 0 {
            &[]
        } else {
            let cp_start = align_up(header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
            let num_seq_cps =
                (header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
            let cp_len = num_seq_cps * core::mem::size_of::<u64>();
            bytemuck::cast_slice(&centroid_arena[cp_start..cp_start + cp_len])
        };

        let cluster_bytes = slice_fast(SectionKind::ClusterDir);
        let num_multi = header.num_multi_clusters as usize;
        let cluster_dir =
            Self::build_validated_cluster_dir(cluster_bytes, num_multi, canonical_seq_checkpoints);

        let seq_bytes = slice_fast(SectionKind::SeqDir);
        let num_seqs = header.num_seqs as usize;
        let num_non_centroids = (header.multi_member_seq_end - header.num_multi_clusters) as usize;
        let seq_dir = Self::build_validated_seq_dir(seq_bytes, num_seqs, num_non_centroids);

        let metadata_arena = slice_fast(SectionKind::MetadataArena);
        let syncmer_arena = slice_fast(SectionKind::SyncmerIndex);

        let biophys_bytes = slice_fast(SectionKind::BiophysIndex);
        let biophys_index = if biophys_bytes.is_empty() {
            BiophysIndexView { soa: None }
        } else {
            BiophysIndexView {
                soa: SoaBiophysView::from_bytes(biophys_bytes, num_seqs, num_multi),
            }
        };

        Self {
            raw,
            header,
            cluster_dir,
            seq_dir,
            centroid_arena,
            metadata_arena,
            syncmer_arena,
            biophys_index,
        }
    }

    fn build_validated_cluster_dir(
        cluster_bytes: &'a [u8],
        num_multi: usize,
        canonical_seq_checkpoints: &'a [u64],
    ) -> ClusterDirView<'a> {
        if cluster_bytes.is_empty() || num_multi == 0 {
            return ClusterDirView::new(&[], &[], &[], &[], canonical_seq_checkpoints);
        }
        let off_raw_len = (num_multi + 1) * core::mem::size_of::<u32>();
        let lens_start = aligned_cluster_seq_offsets_byte_len(num_multi);
        let lens_raw_len = num_multi * core::mem::size_of::<u16>();
        let meta_start = lens_start + aligned_cluster_centroid_lens_byte_len(num_multi);
        let meta_raw_len = num_multi * core::mem::size_of::<RawClusterDecodeMeta>();
        let cp_start = meta_start + aligned_cluster_decode_meta_byte_len(num_multi);
        let num_cps = num_multi.div_ceil(DELTA_CHECKPOINT_STRIDE);
        let cp_raw_len = num_cps * core::mem::size_of::<u64>();
        ClusterDirView::new(
            bytemuck::cast_slice(&cluster_bytes[..off_raw_len]),
            bytemuck::cast_slice(&cluster_bytes[lens_start..lens_start + lens_raw_len]),
            bytemuck::cast_slice(&cluster_bytes[meta_start..meta_start + meta_raw_len]),
            bytemuck::cast_slice(&cluster_bytes[cp_start..cp_start + cp_raw_len]),
            canonical_seq_checkpoints,
        )
    }

    fn build_validated_seq_dir(
        seq_bytes: &'a [u8],
        num_seqs: usize,
        num_non_centroids: usize,
    ) -> SeqDirView<'a> {
        if seq_bytes.is_empty() {
            return SeqDirView::default();
        }
        let lens_byte_len = num_seqs * core::mem::size_of::<u16>();
        let dlens_start = aligned_seq_lens_byte_len(num_seqs);
        let dlens_byte_len = num_non_centroids * core::mem::size_of::<u16>();
        let pct_start = dlens_start + aligned_member_delta_lens_byte_len(num_non_centroids);
        let u8_aligned = aligned_member_u8_col_byte_len(num_non_centroids);
        let cov_start = pct_start + u8_aligned;
        let cp_start = cov_start + u8_aligned;
        let num_cps = num_non_centroids.div_ceil(SEQ_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps * core::mem::size_of::<ClusterDeltaOffset>();
        let lens_bytes = &seq_bytes[..lens_byte_len];
        let dlens_bytes = &seq_bytes[dlens_start..dlens_start + dlens_byte_len];
        let pct_bytes = &seq_bytes[pct_start..pct_start + num_non_centroids];
        let cov_bytes = &seq_bytes[cov_start..cov_start + num_non_centroids];
        let cp_bytes = &seq_bytes[cp_start..cp_start + cp_byte_len];
        SeqDirView {
            seq_lens: if lens_bytes.is_empty() {
                &[]
            } else {
                bytemuck::cast_slice(lens_bytes)
            },
            member_delta_lens: if dlens_bytes.is_empty() {
                &[]
            } else {
                bytemuck::cast_slice(dlens_bytes)
            },
            member_pct_id: pct_bytes,
            member_cov: cov_bytes,
            checkpoints: if cp_bytes.is_empty() {
                &[]
            } else {
                bytemuck::cast_slice(cp_bytes)
            },
        }
    }

    fn parse_canonical_seq_checkpoints(
        centroid_arena: &'a [u8],
        header: &RawHeader,
    ) -> anyhow::Result<&'a [u64]> {
        if centroid_arena.is_empty() || header.num_clusters == 0 {
            return Ok(&[]);
        }
        let cp_table_start = align_up(header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
        let num_seq_cps = (header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
        let cp_table_end = cp_table_start
            .checked_add(num_seq_cps * core::mem::size_of::<u64>())
            .ok_or_else(|| anyhow::anyhow!("CentroidArena canonical_seq_checkpoints overflow"))?;
        let cp_bytes = centroid_arena
            .get(cp_table_start..cp_table_end)
            .ok_or_else(|| {
                anyhow::anyhow!("CentroidArena canonical_seq_checkpoints out of bounds")
            })?;
        bytemuck::try_cast_slice(cp_bytes)
            .map_err(|e| anyhow::anyhow!("CentroidArena canonical_seq_checkpoints cast error: {e}"))
    }

    fn parse_cluster_dir_section(
        raw: &'a [u8],
        header: &RawHeader,
        canonical_seq_checkpoints: &'a [u64],
        policy: IntegrityPolicy,
    ) -> anyhow::Result<ClusterDirView<'a>> {
        let bytes = Self::slice_section(raw, header, SectionKind::ClusterDir, policy)?;
        let num_multi = header.num_multi_clusters as usize;
        let expected_bytes = expected_cluster_dir_byte_len(num_multi);
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "Section 1 (ClusterDir) byte length {} != expected {} for {num_multi} multi-member clusters",
                bytes.len(),
                expected_bytes
            );
        }
        if bytes.is_empty() || num_multi == 0 {
            return Ok(ClusterDirView::new(
                &[],
                &[],
                &[],
                &[],
                canonical_seq_checkpoints,
            ));
        }
        let off_raw_len = (num_multi + 1) * core::mem::size_of::<u32>();
        let lens_start = aligned_cluster_seq_offsets_byte_len(num_multi);
        let lens_raw_len = num_multi * core::mem::size_of::<u16>();
        let meta_start = lens_start + aligned_cluster_centroid_lens_byte_len(num_multi);
        let meta_raw_len = num_multi * core::mem::size_of::<RawClusterDecodeMeta>();
        let cp_start = meta_start + aligned_cluster_decode_meta_byte_len(num_multi);
        let num_cps = num_multi.div_ceil(DELTA_CHECKPOINT_STRIDE);
        let cp_raw_len = num_cps * core::mem::size_of::<u64>();

        let seq_offsets: &'a [u32] = bytemuck::try_cast_slice(&bytes[..off_raw_len])
            .map_err(|e| anyhow::anyhow!("ClusterDir seq_offsets cast error: {e}"))?;
        if seq_offsets[0] != 0 || u64::from(seq_offsets[num_multi]) != header.multi_member_seq_end {
            anyhow::bail!(
                "ClusterDir seq_offsets boundary mismatch: start={}, end={}, expected multi_member_seq_end={}",
                seq_offsets[0],
                seq_offsets[num_multi],
                header.multi_member_seq_end
            );
        }
        let centroid_lens: &'a [u16] =
            bytemuck::try_cast_slice(&bytes[lens_start..lens_start + lens_raw_len])
                .map_err(|e| anyhow::anyhow!("ClusterDir centroid_lens cast error: {e}"))?;
        let decode_meta: &'a [RawClusterDecodeMeta] =
            bytemuck::try_cast_slice(&bytes[meta_start..meta_start + meta_raw_len])
                .map_err(|e| anyhow::anyhow!("ClusterDir decode_meta cast error: {e}"))?;
        let delta_checkpoints: &'a [u64] =
            bytemuck::try_cast_slice(&bytes[cp_start..cp_start + cp_raw_len])
                .map_err(|e| anyhow::anyhow!("ClusterDir delta_checkpoints cast error: {e}"))?;

        Ok(ClusterDirView::new(
            seq_offsets,
            centroid_lens,
            decode_meta,
            delta_checkpoints,
            canonical_seq_checkpoints,
        ))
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
                "Section 2 (Sequence Directory) byte length {} != expected {} for {num_seqs} sequences and {num_non_centroids} non-centroids",
                bytes.len(),
                expected_bytes
            );
        }
        if bytes.is_empty() {
            return Ok(SeqDirView::default());
        }
        let lens_byte_len = num_seqs * core::mem::size_of::<u16>();
        let dlens_start = aligned_seq_lens_byte_len(num_seqs);
        let dlens_byte_len = num_non_centroids * core::mem::size_of::<u16>();
        let pct_start = dlens_start + aligned_member_delta_lens_byte_len(num_non_centroids);
        let u8_aligned = aligned_member_u8_col_byte_len(num_non_centroids);
        let cov_start = pct_start + u8_aligned;
        let cp_start = cov_start + u8_aligned;
        let num_cps = num_non_centroids.div_ceil(SEQ_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps * core::mem::size_of::<ClusterDeltaOffset>();

        let lens_bytes = &bytes[..lens_byte_len];
        let dlens_bytes = &bytes[dlens_start..dlens_start + dlens_byte_len];
        let pct_bytes = &bytes[pct_start..pct_start + num_non_centroids];
        let cov_bytes = &bytes[cov_start..cov_start + num_non_centroids];
        let cp_bytes = &bytes[cp_start..cp_start + cp_byte_len];

        let seq_lens: &'a [u16] = if lens_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(lens_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir seq_lens slice cast error: {e}"))?
        };
        let member_delta_lens: &'a [u16] = if dlens_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(dlens_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir member_delta_lens slice cast error: {e}"))?
        };
        let checkpoints: &'a [ClusterDeltaOffset] = if cp_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(cp_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir checkpoints slice cast error: {e}"))?
        };
        Ok(SeqDirView {
            seq_lens,
            member_delta_lens,
            member_pct_id: pct_bytes,
            member_cov: cov_bytes,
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
        let multi_member_seq_end = header.multi_member_seq_end as usize;
        let expected_bytes =
            expected_soa_biophys_index_byte_len(num_seqs, num_multi_clusters, multi_member_seq_end);
        let legacy_expected_bytes =
            soa_biophys_column_stats_offset(num_seqs, num_multi_clusters, multi_member_seq_end);
        if bytes.len() != expected_bytes && bytes.len() != legacy_expected_bytes {
            anyhow::bail!(
                "Section 6 (SoaBiophysIndex) byte length {} != expected {} (or legacy {}) for {num_seqs} sequences and {num_multi_clusters} multi-member clusters",
                bytes.len(),
                expected_bytes,
                legacy_expected_bytes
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

    /// Zero-copy planar view of multi-member cluster records (`0..num_multi_clusters`) in Section 1 (`ClusterDir`).
    #[inline]
    #[must_use]
    pub const fn clusters(&self) -> ClusterDirView<'a> {
        self.cluster_dir
    }

    /// Alias for [`Self::clusters`] returning the planar [`ClusterDirView`].
    #[inline]
    #[must_use]
    pub const fn cluster_dir(&self) -> ClusterDirView<'a> {
        self.cluster_dir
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
            let (local_delta_len, pct_id_to_centroid, cov_to_centroid) = self
                .seq_dir
                .member_delta_attrs(seq_id, cluster_id, first_seq_id)?;
            Some(RawSeqEntry {
                seq_len,
                local_delta_len,
                pct_id_to_centroid,
                cov_to_centroid,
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
        let first_seq_id = self.cluster_dir.first_seq_id(cid.get() as usize)?;
        self.seq_entry_in_cluster(cid, first_seq_id, seq_id)
    }

    /// Resolves the owning `ClusterId` for `seq_id` ($O(1)$ for Range B singletons, $O(\log C_{\text{multi}})$ over `u32` `seq_offsets` for Range A).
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
        let offsets = self.cluster_dir.seq_offsets();
        let num_multi = self.cluster_dir.len();
        if num_multi == 0 {
            return None;
        }
        let idx = offsets[..num_multi]
            .partition_point(|&first_seq_id| first_seq_id <= raw_id)
            .checked_sub(1)?;
        if raw_id < offsets[idx + 1] {
            ClusterId::new(idx as u32)
        } else {
            None
        }
    }

    /// Resolves `(ClusterId, RawClusterMeta)` for `seq_id` starting from `start_cluster_idx`,
    /// checking the current and immediately adjacent cluster in $O(1)$ over `seq_offsets` before
    /// galloping/binary searching the remaining prefix or suffix (or resolving Range B singletons in $O(1)$).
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
        let num_multi = self.cluster_dir.len();
        if num_multi == 0 {
            return None;
        }
        let offsets = self.cluster_dir.seq_offsets();
        let cur_idx = start_cluster_idx.min(num_multi - 1);
        let cur_start = offsets[cur_idx];
        let cur_end = offsets[cur_idx + 1];
        if (cur_start..cur_end).contains(&raw_id) {
            let cid = ClusterId::new(cur_idx as u32)?;
            return Some((cid, self.cluster_dir.get(cur_idx)?));
        }
        let idx = if raw_id >= cur_end {
            let next_idx = cur_idx + 1;
            if next_idx >= num_multi {
                return None;
            }
            let next_start = offsets[next_idx];
            let next_end = offsets[next_idx + 1];
            if (next_start..next_end).contains(&raw_id) {
                let cid = ClusterId::new(next_idx as u32)?;
                return Some((cid, self.cluster_dir.get(next_idx)?));
            }
            if raw_id < next_start {
                return None;
            }
            next_idx + gallop_cluster_seq_offset(&offsets[next_idx..], raw_id)
        } else {
            offsets[..cur_idx]
                .partition_point(|&first_seq_id| first_seq_id <= raw_id)
                .checked_sub(1)?
        };
        if (offsets[idx]..offsets[idx + 1]).contains(&raw_id) {
            let cid = ClusterId::new(idx as u32)?;
            Some((cid, self.cluster_dir.get(idx)?))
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

        let (cluster_delta_lens, cluster_pct_id, cluster_cov) = if cluster_meta.member_count > 1
            && u64::from(first_seq_id) < self.header.multi_member_seq_end
            && let Some(first_nc) = first_seq_id.checked_sub(cluster_id.get())
        {
            let dlens = self.seq_dir.member_delta_lens;
            let nc_start = (first_nc as usize).min(dlens.len());
            let nc_end = nc_start
                .saturating_add((cluster_meta.member_count - 1) as usize)
                .min(dlens.len());
            (
                &dlens[nc_start..nc_end],
                &self.seq_dir.member_pct_id[nc_start..nc_end],
                &self.seq_dir.member_cov[nc_start..nc_end],
            )
        } else {
            (&[][..], &[][..], &[][..])
        };

        SequentialClusterMemberCursor {
            seq_dir: self.seq_dir,
            cluster_seq_lens,
            cluster_delta_lens,
            cluster_pct_id,
            cluster_cov,
            cluster_id,
            first_seq_id,
            expected_next_raw_id: first_seq_id.saturating_add(1),
            running_delta_offset: 0,
        }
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
        let cid = self.cluster_id_for_seq(SeqId::new(cluster_meta.first_seq_id)?)?;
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
        if let Some(rng) = self.cluster_dir.seq_id_range(c_idx) {
            rng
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
        if let Some(len) = self.cluster_dir.centroid_len(c_idx) {
            Some(len)
        } else if (c_idx as u64) < self.header.num_clusters {
            let singleton_rank = (c_idx as u64) - self.header.num_multi_clusters;
            let seq_idx = (self.header.multi_member_seq_end + singleton_rank) as usize;
            self.seq_dir.seq_lens().get(seq_idx).copied()
        } else {
            None
        }
    }

    /// Resolves `cluster_id`'s 5-bit packed AA byte offset in Sub-arena 3A in $O(1)$ via
    /// `canonical_seq_checkpoints` (`64`-cluster stride, 2 loads for Range A, `< 64`-step scan for Range B).
    #[inline]
    #[must_use]
    pub fn canonical_seq_offset(&self, cluster_id: ClusterId) -> Option<u64> {
        let c_idx = cluster_id.get() as usize;
        let cp_slice = self.cluster_dir.canonical_seq_checkpoints();
        if let Some(dm) = self.cluster_dir.decode_meta().get(c_idx) {
            let base = *cp_slice.get(c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE)?;
            return Some(base + u64::from(dm.centroid_rel_offset));
        }
        if (c_idx as u64) >= self.header.num_clusters {
            return None;
        }
        let cp_idx = c_idx / CANONICAL_SEQ_CHECKPOINT_STRIDE;
        let mut offset = *cp_slice.get(cp_idx)?;
        let scan_start = cp_idx * CANONICAL_SEQ_CHECKPOINT_STRIDE;
        let centroid_lens = self.cluster_dir.centroid_lens();
        let seq_lens = self.seq_dir.seq_lens();
        for k in scan_start..c_idx {
            let len = if let Some(&c_len) = centroid_lens.get(k) {
                c_len as usize
            } else {
                let rank = (k as u64) - self.header.num_multi_clusters;
                let s_idx = (self.header.multi_member_seq_end + rank) as usize;
                (*seq_lens.get(s_idx)?) as usize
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
                let cp_slice = self.cluster_dir.canonical_seq_checkpoints();
                (
                    cp_idx * CANONICAL_SEQ_CHECKPOINT_STRIDE,
                    *cp_slice.get(cp_idx)?,
                )
            }
        };

        let centroid_lens = self.cluster_dir.centroid_lens();
        for k in scan_start..c_idx {
            let len = if let Some(&c_len) = centroid_lens.get(k) {
                c_len as usize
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

    /// O(1) zero-allocation cluster lookup `ClusterId -> RawClusterMeta` (synthesizing Range A and Range B records on the fly).
    #[inline]
    #[must_use]
    pub fn cluster_meta(&self, cluster_id: ClusterId) -> Option<RawClusterMeta> {
        let c_idx = cluster_id.get() as usize;
        if let Some(meta) = self.cluster_dir.get(c_idx) {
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

    /// Returns the relative byte spans inside Section 2 (`SeqDir`) for `madvise` partitioning
    /// (`INV-SEQ-DIR-PLANAR-MEMBERS` & `INV-MADVISE-SUBSPAN-LAYOUT-2`).
    #[inline]
    #[must_use]
    pub fn seq_dir_relative_spans(&self) -> SeqDirRelativeSpans {
        let sec_len = self.header.descriptor(SectionKind::SeqDir).byte_len as usize;
        if sec_len == 0 {
            return SeqDirRelativeSpans {
                seq_lens: 0..0,
                member_delta_lens: 0..0,
                member_similarity_cols: 0..0,
                checkpoints: 0..0,
            };
        }
        let num_seqs = self.header.num_seqs as usize;
        let num_non_centroids =
            (self.header.multi_member_seq_end - self.header.num_multi_clusters) as usize;
        let deltas_start = aligned_seq_lens_byte_len(num_seqs).min(sec_len);
        let sim_cols_start = deltas_start
            .saturating_add(aligned_member_delta_lens_byte_len(num_non_centroids))
            .min(sec_len);
        let sim_cols_bytes = aligned_member_u8_col_byte_len(num_non_centroids).saturating_mul(2);
        let cp_start = sim_cols_start.saturating_add(sim_cols_bytes).min(sec_len);
        let cp_end = cp_start
            .saturating_add(aligned_seq_checkpoints_byte_len(num_non_centroids))
            .min(sec_len);
        SeqDirRelativeSpans {
            seq_lens: 0..deltas_start,
            member_delta_lens: deltas_start..sim_cols_start,
            member_similarity_cols: sim_cols_start..cp_start,
            checkpoints: cp_start..cp_end,
        }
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
        let num_ent_cps = self.cluster_dir.len().div_ceil(ENT_CHECKPOINT_STRIDE);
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
        let centroid_lens = self.cluster_dir.centroid_lens();
        let Some(&centroid_len) = centroid_lens.get(c_idx) else {
            // Range B singleton
            return Some(&[]);
        };
        let seq_cp_start = align_up(self.header.centroid_aa_bytes as usize, CACHE_LINE_ALIGN);
        let num_seq_cps =
            (self.header.num_clusters as usize).div_ceil(CANONICAL_SEQ_CHECKPOINT_STRIDE);
        let ent_cp_start = seq_cp_start.checked_add(num_seq_cps * core::mem::size_of::<u64>())?;
        let num_ent_cps = centroid_lens.len().div_ceil(ENT_CHECKPOINT_STRIDE);
        let ent_cp_bytes_len = num_ent_cps.checked_mul(core::mem::size_of::<u64>())?;
        let ent_cp_end = ent_cp_start.checked_add(ent_cp_bytes_len)?;
        let ent_arena_start = align_up(ent_cp_end, CACHE_LINE_ALIGN);
        let cp_bytes = self.centroid_arena.get(ent_cp_start..ent_cp_end)?;
        let cp_slice: &[u64] = bytemuck::try_cast_slice(cp_bytes).ok()?;
        let cp_idx = c_idx / ENT_CHECKPOINT_STRIDE;
        let mut ent_off = (*cp_slice.get(cp_idx)?) as usize;
        let scan_start = cp_idx * ENT_CHECKPOINT_STRIDE;
        for &c_len in &centroid_lens[scan_start..c_idx] {
            ent_off =
                ent_off.checked_add(pvault_core::packed::packed_2bit_byte_len(c_len as usize))?;
        }
        let ent_len = pvault_core::packed::packed_2bit_byte_len(centroid_len as usize);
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
        let is_singleton = c_idx >= self.cluster_dir.len();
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
        if c_idx >= self.cluster_dir.len() {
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

    /// Returns the zero-copy planar [`SoaBiophysView`] in Section 6 (`BiophysIndex`).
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

    /// Resolves or synthesizes the [`ClusterBiophysZone`] for `cluster_id` (Range A multi-member or Range B singleton).
    #[inline]
    #[must_use]
    pub fn cluster_biophys_zone(&self, cluster_id: ClusterId) -> Option<ClusterBiophysZone> {
        let c_idx = cluster_id.get() as usize;
        if let Some(zone) = self.biophys_index.cluster_zone(c_idx) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[repr(C, align(64))]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AlignedCacheLine([u8; 64]);

    #[test]
    fn test_domain_sidecar_random_access_relative_spans_with_and_without_protein_csr() {
        let mut parent_header = RawHeader::zeroed();
        parent_header.magic = PVAULT_MAGIC;
        parent_header.num_seqs = 3;
        parent_header.dataset_uuid = [0x42; 16];
        parent_header.descriptor_mut(SectionKind::Header).crc32c = 0xDEAD_BEEF;

        let domain_bounds = [[1u16, 50], [10, 80], [5, 40]];
        let family_ids = [1u32, 2, 1];
        let tier_masks = [0b111u8, 0b010, 0b001];
        let seq_to_protein_id = [0u32, 0, 1];
        let unaligned_raw = build_dom_sidecar_bytes_with_proteins(
            &parent_header,
            &domain_bounds,
            &family_ids,
            &tier_masks,
            &seq_to_protein_id,
            2,
        );
        let mut aligned_lines = vec![AlignedCacheLine::zeroed(); unaligned_raw.len().div_ceil(64)];
        let raw: &mut [u8] =
            &mut bytemuck::cast_slice_mut::<AlignedCacheLine, u8>(&mut aligned_lines)
                [..unaligned_raw.len()];
        raw.copy_from_slice(&unaligned_raw);

        let view_with_csr = DomainSidecarView::parse_and_validate(
            raw,
            &parent_header,
            IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("valid .pdom with protein CSR");
        assert!(view_with_csr.has_protein_csr());
        let [span0, span1] = view_with_csr.random_access_relative_spans(raw.len());
        let dir = view_with_csr.directory();
        let bitmap_end =
            usize::try_from(dir.rp35_bitmap_offset).expect("fits") + (dir.rp35_bitmap_len as usize);
        assert_eq!(span0.start, 192);
        assert_eq!(
            span0.end,
            usize::try_from(dir.seed_bitmap_offset).expect("fits")
        );
        assert!(span0.end <= bitmap_end);
        assert!(bitmap_end <= span1.start);
        assert_eq!(
            span1.start,
            usize::try_from(dir.seq_to_protein_id_offset).expect("fits")
        );
        assert_eq!(span1.end, raw.len());

        // Clear PDOM_FLAG_PROTEIN_CSR in directory and recompute CRCs to test legacy/no-CSR path.
        let mut dir_no_csr: RawDomSidecarDirectory = *bytemuck::from_bytes(&raw[64..192]);
        dir_no_csr.flags &= !PDOM_FLAG_PROTEIN_CSR;
        raw[64..192].copy_from_slice(bytemuck::bytes_of(&dir_no_csr));
        let payload_crc = crc32c::crc32c(&raw[64..]);
        let mut hdr_no_csr: SidecarHeader = *bytemuck::from_bytes(&raw[..64]);
        hdr_no_csr.flags &= !PDOM_FLAG_PROTEIN_CSR;
        hdr_no_csr.payload_crc32c = payload_crc;
        hdr_no_csr.header_crc32c = compute_sidecar_header_crc32c(&hdr_no_csr);
        raw[..64].copy_from_slice(bytemuck::bytes_of(&hdr_no_csr));

        let view_no_csr = DomainSidecarView::parse_and_validate(
            raw,
            &parent_header,
            IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("valid .pdom without protein CSR");
        assert!(!view_no_csr.has_protein_csr());
        let [no_csr_span0, no_csr_span1] = view_no_csr.random_access_relative_spans(raw.len());
        assert_eq!(no_csr_span0, span0);
        assert_eq!(no_csr_span1, 0..0);
        assert!(no_csr_span1.is_empty());
    }
}
