//! Dual-Mode Binary Layout Specification (`.pvault` v1.1) (`pvault_storage::format`).
//!
//! Architecture & Invariants://! - All primary on-disk index tables (`RawHeader`, `RawClusterMeta`, `RawSeqEntry`, `RawConformationEntry`)
//!   are `#[repr(C)]`, safely castable directly from a byte slice via `bytemuck::Pod + bytemuck::Zeroable`,
//!   and aligned to 64-byte CPU cache lines (with 4096-byte OS page boundaries between major sections).
//! - Point lookups (`SeqId -> RawSeqEntry`) and cluster membership lookups (`ClusterId -> Range<SeqId>`)
//!   are strictly O(1) arithmetic over the pinned index region with zero heap allocations.

use crate::syncmer_index::SyncmerIndexView;
use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::types::{
    ClusterDeltaOffset, ClusterId, ClusterMemberRole, PROVENANCE_BLOCK_BYTES,
    PROVENANCE_BLOCK_OFFSET, ProvenanceView, RawClusterBiophysZone, RawClusterMeta,
    RawProvenanceBlock, RawSectionDescriptor, RawSeqBiophys, RawSeqEntry, SEQ_CHECKPOINT_STRIDE,
    SectionKind, SeqId, aligned_seq_biophys_byte_len, aligned_seq_entries_byte_len,
    expected_biophys_index_byte_len, expected_seq_dir_byte_len,
};

pub const PVAULT_MAGIC: [u8; 8] = *b"PVAULT11";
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
    pub num_seqs: u64,
    pub num_clusters: u64,
    pub total_residues: u64,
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

/// Derives the companion cold payload path (`<stem>.pvpack`) for a monolithic `.pvault` path.
#[must_use]
pub fn pvpack_companion_path(pvault_path: &std::path::Path) -> std::path::PathBuf {
    if pvault_path.extension().and_then(|e| e.to_str()) == Some("pvault") {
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

/// Rounds `val` up to the next multiple of `align` (`align` must be a power of two).
#[inline]
#[must_use]
pub const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

/// Zero-copy domain view over Section 2 (`[RawSeqEntry; N]` + `[ClusterDeltaOffset; ceil(N / 16)]`).
#[derive(Copy, Clone, Debug)]
pub struct SeqDirView<'a> {
    entries: &'a [RawSeqEntry],
    checkpoints: &'a [ClusterDeltaOffset],
}

impl<'a> SeqDirView<'a> {
    #[inline]
    #[must_use]
    pub const fn entries(self) -> &'a [RawSeqEntry] {
        self.entries
    }

    #[inline]
    #[must_use]
    pub const fn checkpoints(self) -> &'a [ClusterDeltaOffset] {
        self.checkpoints
    }

    /// Resolves the intra-cluster byte offset for `seq_id` (belonging to a cluster starting at
    /// `first_seq_id`) in **at most 15 `u16` additions (`< 4 ns`)**.
    #[inline]
    #[must_use]
    pub fn delta_offset(self, seq_id: SeqId, first_seq_id: u32) -> Option<ClusterDeltaOffset> {
        let raw_id = seq_id.get();
        if raw_id < first_seq_id || (raw_id as usize) >= self.entries.len() {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SEQ_CHECKPOINT_STRIDE is 16"
        )]
        let cp_mask = !((SEQ_CHECKPOINT_STRIDE as u32) - 1);
        let cp_seq_id = raw_id & cp_mask;
        let (mut offset, scan_start) = if cp_seq_id >= first_seq_id {
            let cp_idx = (raw_id as usize) / SEQ_CHECKPOINT_STRIDE;
            let base = self.checkpoints.get(cp_idx)?.as_u32();
            (base, cp_seq_id as usize)
        } else {
            (0u32, first_seq_id as usize)
        };

        for entry in &self.entries[scan_start..raw_id as usize] {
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

/// Zero-copy domain view over Section 6 (`pad64([RawSeqBiophys; num_seqs])` + `[RawClusterBiophysZone; num_clusters]`).
#[derive(Copy, Clone, Debug)]
pub struct BiophysIndexView<'a> {
    seq_biophys: &'a [RawSeqBiophys],
    cluster_zones: &'a [RawClusterBiophysZone],
}

impl<'a> BiophysIndexView<'a> {
    #[inline]
    #[must_use]
    pub const fn seq_biophys(self) -> &'a [RawSeqBiophys] {
        self.seq_biophys
    }

    #[inline]
    #[must_use]
    pub const fn cluster_zones(self) -> &'a [RawClusterBiophysZone] {
        self.cluster_zones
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

        let clusters: &'a [RawClusterMeta] = Self::cast_pod_section(
            raw,
            header,
            SectionKind::ClusterDir,
            header.num_clusters,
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
        let entries_byte_len = num_seqs * core::mem::size_of::<RawSeqEntry>();
        let cp_start = aligned_seq_entries_byte_len(num_seqs);
        let seq_dir = if seq_bytes.is_empty() {
            SeqDirView {
                entries: &[],
                checkpoints: &[],
            }
        } else {
            let entry_bytes = &seq_bytes[..entries_byte_len];
            let cp_bytes = &seq_bytes[cp_start..];
            SeqDirView {
                entries: bytemuck::cast_slice(entry_bytes),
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
            BiophysIndexView {
                seq_biophys: &[],
                cluster_zones: &[],
            }
        } else {
            let members_byte_len = num_seqs * core::mem::size_of::<RawSeqBiophys>();
            let zones_start = aligned_seq_biophys_byte_len(num_seqs);
            let member_bytes = &biophys_bytes[..members_byte_len];
            let zone_bytes = &biophys_bytes[zones_start..];
            BiophysIndexView {
                seq_biophys: if member_bytes.is_empty() {
                    &[]
                } else {
                    bytemuck::cast_slice(member_bytes)
                },
                cluster_zones: if zone_bytes.is_empty() {
                    &[]
                } else {
                    bytemuck::cast_slice(zone_bytes)
                },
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
        let expected_bytes = expected_seq_dir_byte_len(num_seqs);
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "Section 2 (Sequence Directory) byte length {} != expected {} for {num_seqs} sequences",
                bytes.len(),
                expected_bytes
            );
        }
        if bytes.is_empty() {
            return Ok(SeqDirView {
                entries: &[],
                checkpoints: &[],
            });
        }
        let entries_byte_len = num_seqs * core::mem::size_of::<RawSeqEntry>();
        let cp_start = aligned_seq_entries_byte_len(num_seqs);
        let entry_bytes = &bytes[..entries_byte_len];
        let cp_bytes = &bytes[cp_start..];
        let entries: &'a [RawSeqEntry] = bytemuck::try_cast_slice(entry_bytes)
            .map_err(|e| anyhow::anyhow!("SeqDir entries slice cast error: {e}"))?;
        let checkpoints: &'a [ClusterDeltaOffset] = if cp_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(cp_bytes)
                .map_err(|e| anyhow::anyhow!("SeqDir checkpoints slice cast error: {e}"))?
        };
        Ok(SeqDirView {
            entries,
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
        let num_clusters = header.num_clusters as usize;
        let expected_bytes = expected_biophys_index_byte_len(num_seqs, num_clusters);
        if bytes.len() != expected_bytes {
            anyhow::bail!(
                "Section 6 (BiophysIndex) byte length {} != expected {} for {num_seqs} sequences and {num_clusters} clusters",
                bytes.len(),
                expected_bytes
            );
        }
        if bytes.is_empty() {
            return Ok(BiophysIndexView {
                seq_biophys: &[],
                cluster_zones: &[],
            });
        }
        let members_byte_len = num_seqs * core::mem::size_of::<RawSeqBiophys>();
        let zones_start = aligned_seq_biophys_byte_len(num_seqs);
        let member_bytes = &bytes[..members_byte_len];
        let zone_bytes = &bytes[zones_start..];
        let seq_biophys: &'a [RawSeqBiophys] = if member_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(member_bytes)
                .map_err(|e| anyhow::anyhow!("BiophysIndex seq_biophys slice cast error: {e}"))?
        };
        let cluster_zones: &'a [RawClusterBiophysZone] = if zone_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(zone_bytes)
                .map_err(|e| anyhow::anyhow!("BiophysIndex cluster_zones slice cast error: {e}"))?
        };
        if seq_biophys.len() != num_seqs || cluster_zones.len() != num_clusters {
            anyhow::bail!(
                "Section 6 (BiophysIndex) cardinality mismatch: got ({}, {}), expected ({num_seqs}, {num_clusters})",
                seq_biophys.len(),
                cluster_zones.len()
            );
        }
        Ok(BiophysIndexView {
            seq_biophys,
            cluster_zones,
        })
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
    pub const fn seqs(&self) -> &'a [RawSeqEntry] {
        self.seq_dir.entries()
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

    /// Zero-copy slice view of all `RawSeqEntry` records in Section 2 (`SeqDir`).
    #[inline]
    #[must_use]
    pub const fn seq_entries(&self) -> &'a [RawSeqEntry] {
        self.seq_dir.entries()
    }

    /// O(1) zero-allocation point lookup `SeqId -> &RawSeqEntry`.
    #[inline]
    #[must_use]
    pub fn seq_entry(&self, seq_id: SeqId) -> Option<&'a RawSeqEntry> {
        self.seq_dir.entries().get(seq_id.get() as usize)
    }

    /// Resolves the owning `ClusterId` for `seq_id` in $O(\log C)$ via binary search over `clusters`.
    #[inline]
    #[must_use]
    pub fn cluster_id_for_seq(&self, seq_id: SeqId) -> Option<ClusterId> {
        let raw_id = seq_id.get();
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

    /// Resolves `(ClusterId, &RawClusterMeta)` for `seq_id` starting from `start_cluster_idx`,
    /// checking the current and immediately adjacent cluster in $O(1)$ before binary searching
    /// the remaining prefix or suffix.
    #[inline]
    #[must_use]
    pub fn cluster_id_for_seq_from(
        &self,
        seq_id: SeqId,
        start_cluster_idx: usize,
    ) -> Option<(ClusterId, &'a RawClusterMeta)> {
        if self.clusters.is_empty() {
            return None;
        }
        let raw_id = seq_id.get();
        let cur_idx = start_cluster_idx.min(self.clusters.len() - 1);
        let cur_meta = &self.clusters[cur_idx];
        if cur_meta.seq_id_range().contains(&raw_id) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clusters.len() is bounded by u32::MAX in Section 1"
            )]
            let cid = ClusterId::new(cur_idx as u32)?;
            return Some((cid, cur_meta));
        }
        let idx = if raw_id > cur_meta.first_seq_id {
            let next_idx = cur_idx + 1;
            let next_meta = self.clusters.get(next_idx)?;
            if next_meta.seq_id_range().contains(&raw_id) {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "clusters.len() is bounded by u32::MAX in Section 1"
                )]
                let cid = ClusterId::new(next_idx as u32)?;
                return Some((cid, next_meta));
            }
            if raw_id < next_meta.first_seq_id {
                return None;
            }
            let rel = self.clusters[next_idx..]
                .partition_point(|c| c.first_seq_id <= raw_id)
                .checked_sub(1)?;
            next_idx + rel
        } else {
            self.clusters[..cur_idx]
                .partition_point(|c| c.first_seq_id <= raw_id)
                .checked_sub(1)?
        };
        let meta = self.clusters.get(idx)?;
        if meta.seq_id_range().contains(&raw_id) {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clusters.len() is bounded by u32::MAX in Section 1"
            )]
            let cid = ClusterId::new(idx as u32)?;
            Some((cid, meta))
        } else {
            None
        }
    }

    /// Resolves a cluster member's `&RawSeqEntry` and its `ClusterMemberRole` (`Centroid` vs
    /// `DeltaRecord { offset, byte_len }`) in **at most 15 `u16` additions (`< 4 ns`)**.
    #[inline]
    #[must_use]
    pub fn resolve_cluster_member(
        &self,
        cluster_meta: &RawClusterMeta,
        seq_id: SeqId,
    ) -> Option<(&'a RawSeqEntry, ClusterMemberRole)> {
        let raw_id = seq_id.get();
        if !cluster_meta.seq_id_range().contains(&raw_id) {
            return None;
        }
        let entry = self.seq_entry(seq_id)?;
        let role = if raw_id == cluster_meta.first_seq_id {
            ClusterMemberRole::Centroid
        } else {
            let offset = self
                .seq_dir
                .delta_offset(seq_id, cluster_meta.first_seq_id)?;
            ClusterMemberRole::DeltaRecord {
                offset,
                byte_len: entry.local_delta_len,
            }
        };
        Some((entry, role))
    }

    /// O(1) zero-allocation cluster lookup `ClusterId -> &RawClusterMeta`.
    #[inline]
    #[must_use]
    pub fn cluster_meta(&self, cluster_id: ClusterId) -> Option<&'a RawClusterMeta> {
        self.clusters.get(cluster_id.get() as usize)
    }

    /// Returns the contiguous 5-bit AA sub-arena prefix `[0..aa_arena_aligned_bytes)` of Section 3
    /// (`CentroidArena`).
    #[inline]
    #[must_use]
    pub fn centroid_aa_arena(&self) -> &'a [u8] {
        let Some(last) = self.clusters.last() else {
            return &[];
        };
        let Some(aa_raw_end) = (last.centroid_data_offset as usize).checked_add(
            pvault_core::packed::packed_5bit_byte_len(last.centroid_len as usize),
        ) else {
            return &[];
        };
        let aligned_end = align_up(aa_raw_end, CACHE_LINE_ALIGN).min(self.centroid_arena.len());
        &self.centroid_arena[..aligned_end]
    }

    /// Resolves cluster `cluster_id`'s 2-bit packed Shannon entropy bin slice from the
    /// de-interleaved `ent_sub_arena` in Section 3 (`CentroidArena`)
    /// in $O(1)$ time via the 32-cluster stride checkpoint table.
    ///
    /// Singleton clusters (`member_count <= 1`) store `0` entropy bytes on disk and return `Some(&[])`.
    #[inline]
    #[must_use]
    pub fn centroid_entropy_slice(&self, cluster_id: ClusterId) -> Option<&'a [u8]> {
        let c_idx = cluster_id.get() as usize;
        let meta = self.clusters.get(c_idx)?;
        if meta.member_count <= 1 {
            return Some(&[]);
        }
        let last = self.clusters.last()?;
        let aa_raw_end = (last.centroid_data_offset as usize).checked_add(
            pvault_core::packed::packed_5bit_byte_len(last.centroid_len as usize),
        )?;
        let cp_table_start = align_up(aa_raw_end, CACHE_LINE_ALIGN);
        let num_cps = self.clusters.len().div_ceil(ENT_CHECKPOINT_STRIDE);
        let cp_table_bytes = num_cps.checked_mul(core::mem::size_of::<u64>())?;
        let cp_table_end = cp_table_start.checked_add(cp_table_bytes)?;
        let ent_arena_start = align_up(cp_table_end, CACHE_LINE_ALIGN);
        let cp_bytes = self.centroid_arena.get(cp_table_start..cp_table_end)?;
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
        let Some(meta) = self.clusters.get(cluster_id.get() as usize) else {
            return false;
        };
        let len = meta.centroid_len as usize;
        if meta.member_count <= 1 {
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
        let meta = self.clusters.get(cluster_id.get() as usize)?;
        let mut out = Vec::with_capacity(meta.centroid_len as usize);
        self.unpack_centroid_entropy_into(cluster_id, &mut out)
            .then_some(out)
    }

    /// Computes the percentage (`0.0..=100.0`) of centroid columns in `cluster_id` with
    /// `EntropyBin::Conserved` ($H < 0.25\text{ bits}$) in $O(L / 32)$ time via SWAR `POPCNT`
    /// without allocating a `Vec<EntropyBin>`.
    #[inline]
    #[must_use]
    pub fn cluster_conserved_pct(&self, cluster_id: ClusterId) -> Option<f32> {
        let meta = self.clusters.get(cluster_id.get() as usize)?;
        if meta.centroid_len == 0 {
            return Some(0.0);
        }
        if meta.member_count <= 1 {
            return Some(100.0);
        }
        let slice = self.centroid_entropy_slice(cluster_id)?;
        let conserved =
            pvault_core::packed::count_conserved_entropy_2bit(slice, meta.centroid_len as usize);
        Some((100.0 * (conserved as f32)) / f32::from(meta.centroid_len))
    }

    #[inline]
    #[must_use]
    pub const fn biophys_index(&self) -> BiophysIndexView<'a> {
        self.biophys_index
    }

    /// Zero-copy slice view of all `RawSeqBiophys` records in Section 6 (`BiophysIndex`).
    #[inline]
    #[must_use]
    pub const fn seq_biophys(&self) -> &'a [RawSeqBiophys] {
        self.biophys_index.seq_biophys()
    }

    /// Zero-copy slice view of all `RawClusterBiophysZone` records in Section 6 (`BiophysIndex`).
    #[inline]
    #[must_use]
    pub const fn cluster_biophys_zones(&self) -> &'a [RawClusterBiophysZone] {
        self.biophys_index.cluster_zones()
    }
}
