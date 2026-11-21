//! `.pvault` / `.pvpack` / Sidecar Envelope Constants, Policy Enums, Companion Path Helpers & CRC32C Validators
//! (`pvault_storage::format::envelope`).

use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::types::{
    PROVENANCE_BLOCK_BYTES, PROVENANCE_BLOCK_OFFSET, ProvenanceView, RawProvenanceBlock,
    RawSectionDescriptor, SectionKind, SidecarHeader, SidecarKind,
};
#[cfg(any(test, feature = "test-helpers"))]
use pvault_core::types::{PVAULT30_LEGACY_MAGIC, PVSOA20_LEGACY_MAGIC, RawSoaBiophysHeader};

pub const PVPACK_MAGIC: [u8; 8] = *b"PVPACK11";
/// Legacy `PVPACK10` companion envelope magic accepted exclusively under
/// [`BiophysSchemaPolicy::IgnoreMismatchForMerge`] during `merge-3d` `.p3d` quartet migration.
pub const PVPACK10_LEGACY_MAGIC: [u8; 8] = *b"PVPACK10";

/// `RawHeader.flags` bit (`1 << 0`) indicating Section 2 (`SeqDir`) carries a trailing
/// 64-byte-aligned sparse `u32` escape table for `>= 65,535 B` member frames (`INV-SEQ-DIR-LARGE-RECORD-ESCAPE`).
pub const HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS: u64 = 1 << 0;

/// `RawHeader.flags` bit (`1 << 1`) indicating Section 6 (`SoaBiophysIndex`) `has_signal_peptide`
/// bits were populated from curated `UniProt` Swiss-Prot `FT SIGNAL` annotations rather than
/// de novo von Heijne (1986) PSSM predictions (`INV-SP-CURATED-HYDRATION-PARITY`).
pub const VAULT_FLAG_CURATED_SIGNAL_PEPTIDE: u64 = 1 << 1;

/// Alias for [`VAULT_FLAG_CURATED_SIGNAL_PEPTIDE`].
pub const HEADER_FLAG_CURATED_SIGNAL_PEPTIDE: u64 = VAULT_FLAG_CURATED_SIGNAL_PEPTIDE;

/// 64-byte header preceding the sparse `u32` large-delta escape entries at the tail of Section 2
/// when [`HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS`] is set (`INV-SEQ-DIR-LARGE-RECORD-ESCAPE`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawLargeDeltaEscapeHeader {
    pub count: u32,
    pub reserved: [u8; 60],
}

const _: () = assert!(core::mem::size_of::<RawLargeDeltaEscapeHeader>() == 64);

/// Sorted sparse `(non_centroid_idx, exact_byte_len)` entry resolving `0xFFFF` sentinels in
/// `member_delta_lens` (`INV-SEQ-DIR-LARGE-RECORD-ESCAPE`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LargeDeltaEscapeEntry {
    pub non_centroid_idx: u32,
    pub exact_byte_len: u32,
}

const _: () = assert!(core::mem::size_of::<LargeDeltaEscapeEntry>() == 8);
pub const PAGE_ALIGN: usize = 4096;
pub const CACHE_LINE_ALIGN: usize = 64;
pub const HEADER_PAGE_BYTES: usize = 32 * 1024; // 32 KB Section 0
pub const ENT_CHECKPOINT_STRIDE: usize = 32;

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

/// Section 6 (`SoaBiophysIndex`) schema validation policy when opening a `.pvault` or `.p3d.p1d` index.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum BiophysSchemaPolicy {
    /// Strict validation required on all query, CLI `inspect`/`filter`/`search`/`audit`, MCP, and server paths.
    #[default]
    Strict = 0,
    /// Used exclusively when opening an input `.p3d.p1d` inside `merge-3d`: validates Section 0 Header CRC32C,
    /// tail footer CRC32C, `.pvpack` envelope CRC32C, and `Section 6` slice bounds/alignment, while degrading
    /// a stale `Section 6` byte length or header layout cleanly to `BiophysIndexView { soa: None }`.
    IgnoreMismatchForMerge = 1,
}

const _: () = assert!(core::mem::size_of::<BiophysSchemaPolicy>() == 1);

/// Section 0 Fixed Header (`stored in a 32,768-byte 4096B-aligned section`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawHeader {
    pub magic: [u8; 8],
    pub topology_mode: u8,
    pub entity_kind: u8,
    pub pad: [u8; 6],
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

/// Byte prefix length of [`RawFooter`] covered by `footer_crc32c` (`offset_of!(RawFooter, footer_crc32c)`).
pub const RAW_FOOTER_CRC_BYTES: usize = core::mem::offset_of!(RawFooter, footer_crc32c);
const _: () = assert!(RAW_FOOTER_CRC_BYTES == 44);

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
/// `biological_digest` under strict `PVPACK11` rules.
pub fn validate_pvpack_envelope(
    pack_bytes: &[u8],
    expected_header_crc32c: u32,
    expected_payload_crc32c: u32,
    expected_seqs: u64,
    expected_clusters: u64,
    expected_bio_digest: Option<[u8; 32]>,
) -> anyhow::Result<u64> {
    validate_pvpack_envelope_with_policy(
        pack_bytes,
        expected_header_crc32c,
        expected_payload_crc32c,
        expected_seqs,
        expected_clusters,
        expected_bio_digest,
        BiophysSchemaPolicy::Strict,
    )
}

/// Validates a companion cold payload file (`*.pvpack` or `*.p3d.pack`), allowing `PVPACK10`
/// envelopes exclusively when `biophys_policy == BiophysSchemaPolicy::IgnoreMismatchForMerge`
/// (`INV-MERGE3D-SINGLETON-MIGRATION-1`).
pub fn validate_pvpack_envelope_with_policy(
    pack_bytes: &[u8],
    expected_header_crc32c: u32,
    expected_payload_crc32c: u32,
    expected_seqs: u64,
    expected_clusters: u64,
    expected_bio_digest: Option<[u8; 32]>,
    biophys_policy: BiophysSchemaPolicy,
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
    let allow_legacy = matches!(biophys_policy, BiophysSchemaPolicy::IgnoreMismatchForMerge);
    let valid_hdr_magic =
        hdr.magic == PVPACK_MAGIC || (allow_legacy && hdr.magic == PVPACK10_LEGACY_MAGIC);
    if !valid_hdr_magic {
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
    if ftr.magic != hdr.magic {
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

/// Returns all 4 files comprising a `.p3d` Structure Vault quartet:
/// `[<stem>.p3d, <stem>.p3d.pack, <stem>.p3d.p1d, <stem>.p3d.p1d.pvpack]`.
#[must_use]
pub fn p3d_companion_quartet_paths(p3d_path: &std::path::Path) -> [std::path::PathBuf; 4] {
    let p1d = p3d_p1d_companion_path(p3d_path);
    let p1d_pack = pvpack_companion_path(&p1d);
    [
        p3d_path.to_path_buf(),
        p3d_pack_companion_path(p3d_path),
        p1d,
        p1d_pack,
    ]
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

/// Rounds `val` up to the next multiple of `align` (`align` must be a power of two).
#[inline]
#[must_use]
pub const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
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

/// Computes the Section 0 Header CRC32C (covering the entire `RawHeader` with
/// `section_descriptors[0].crc32c` zeroed so the checksum is self-consistent).
#[must_use]
pub fn compute_header_crc32c(header: &RawHeader) -> u32 {
    let mut copy = *header;
    copy.descriptor_mut(SectionKind::Header).crc32c = 0;
    crc32c::crc32c(bytemuck::bytes_of(&copy))
}

/// Test-support helper that shrinks `Section 6 (SoaBiophysIndex)` `byte_len` by `64` bytes on an
/// on-disk `.p3d.p1d` companion while keeping all Section 0/6, `.pvpack`, and `.p3d` `SidecarHeader`
/// CRC32C envelopes self-consistent, simulating a prior-schema `Section 6` for `BiophysSchemaPolicy` tests.
#[cfg(any(test, feature = "test-helpers"))]
#[doc(hidden)]
pub fn simulate_stale_p3d_p1d_section6(p3d_path: &std::path::Path) -> anyhow::Result<()> {
    let p1d_path = p3d_p1d_companion_path(p3d_path);
    let p1d_pack_path = pvpack_companion_path(&p1d_path);

    let mut p1d_bytes = std::fs::read(&p1d_path)?;
    let hdr_len = core::mem::size_of::<RawHeader>();
    let hdr_slice = p1d_bytes
        .get(..hdr_len)
        .ok_or_else(|| anyhow::anyhow!(".p1d file smaller than RawHeader"))?;
    let mut hdr: RawHeader = bytemuck::pod_read_unaligned(hdr_slice);
    let base_len = pvault_core::types::expected_soa_biophys_index_byte_len(
        usize::try_from(hdr.num_seqs)?,
        usize::try_from(hdr.num_multi_clusters)?,
        usize::try_from(hdr.multi_member_seq_end)?,
    ) as u64;
    let sec6 = hdr.descriptor_mut(SectionKind::BiophysIndex);
    anyhow::ensure!(
        sec6.byte_len >= 64 && base_len >= 64,
        "Section 6 too small to shrink"
    );
    sec6.byte_len = base_len.min(sec6.byte_len) - 64;
    let s6_start = usize::try_from(sec6.offset)?;
    let s6_len = usize::try_from(sec6.byte_len)?;
    let s6_end = s6_start
        .checked_add(s6_len)
        .ok_or_else(|| anyhow::anyhow!("Section 6 range overflow"))?;
    let s6_slice = p1d_bytes
        .get(s6_start..s6_end)
        .ok_or_else(|| anyhow::anyhow!("Section 6 exceeds .p1d length"))?;
    sec6.crc32c = crc32c::crc32c(s6_slice);

    let new_hdr_crc = compute_header_crc32c(&hdr);
    hdr.descriptor_mut(SectionKind::Header).crc32c = new_hdr_crc;
    p1d_bytes
        .get_mut(..hdr_len)
        .ok_or_else(|| anyhow::anyhow!(".p1d header slice out of bounds"))?
        .copy_from_slice(bytemuck::bytes_of(&hdr));

    let ftr_start = p1d_bytes
        .len()
        .checked_sub(64)
        .ok_or_else(|| anyhow::anyhow!(".p1d file smaller than RawFooter"))?;
    let mut ftr: RawFooter = bytemuck::pod_read_unaligned(
        p1d_bytes
            .get(ftr_start..)
            .ok_or_else(|| anyhow::anyhow!(".p1d footer out of bounds"))?,
    );
    ftr.header_crc32c = new_hdr_crc;
    p1d_bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&ftr));
    let ftr_crc_end = ftr_start
        .checked_add(44)
        .ok_or_else(|| anyhow::anyhow!(".p1d footer CRC range overflow"))?;
    ftr.footer_crc32c = crc32c::crc32c(
        p1d_bytes
            .get(ftr_start..ftr_crc_end)
            .ok_or_else(|| anyhow::anyhow!(".p1d footer CRC slice out of bounds"))?,
    );
    p1d_bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&ftr));
    std::fs::write(&p1d_path, &p1d_bytes)?;

    let mut pack_bytes = std::fs::read(&p1d_pack_path)?;
    let pack_hdr_slice = pack_bytes
        .get(..64)
        .ok_or_else(|| anyhow::anyhow!(".pvpack smaller than RawPvpackHeader"))?;
    let mut pack_hdr: RawPvpackHeader = bytemuck::pod_read_unaligned(pack_hdr_slice);
    pack_hdr.header_crc32c = new_hdr_crc;
    pack_hdr.pack_header_crc32c = compute_pvpack_header_crc32c(&pack_hdr);
    pack_bytes[..64].copy_from_slice(bytemuck::bytes_of(&pack_hdr));

    let pack_ftr_start = pack_bytes
        .len()
        .checked_sub(64)
        .ok_or_else(|| anyhow::anyhow!(".pvpack smaller than RawPvpackFooter"))?;
    let mut pack_ftr: RawPvpackFooter = bytemuck::pod_read_unaligned(
        pack_bytes
            .get(pack_ftr_start..)
            .ok_or_else(|| anyhow::anyhow!(".pvpack footer out of bounds"))?,
    );
    pack_ftr.header_crc32c = new_hdr_crc;
    pack_ftr.footer_crc32c = compute_pvpack_footer_crc32c(&pack_ftr);
    pack_bytes[pack_ftr_start..].copy_from_slice(bytemuck::bytes_of(&pack_ftr));
    std::fs::write(&p1d_pack_path, &pack_bytes)?;

    let mut p3d_bytes = std::fs::read(p3d_path)?;
    let sidecar_slice = p3d_bytes
        .get(..64)
        .ok_or_else(|| anyhow::anyhow!(".p3d smaller than SidecarHeader"))?;
    let mut sidecar: SidecarHeader = bytemuck::pod_read_unaligned(sidecar_slice);
    sidecar.parent_p1d_crc32c = new_hdr_crc;
    sidecar.header_crc32c = compute_sidecar_header_crc32c(&sidecar);
    p3d_bytes[..64].copy_from_slice(bytemuck::bytes_of(&sidecar));
    std::fs::write(p3d_path, &p3d_bytes)?;
    Ok(())
}

#[cfg(any(test, feature = "test-helpers"))]
#[doc(hidden)]
fn rewrite_pack_to_pvpack10(
    pack_path: &std::path::Path,
    new_header_crc32c: Option<u32>,
) -> anyhow::Result<()> {
    let mut pack_bytes = std::fs::read(pack_path)?;
    let hdr_slice = pack_bytes
        .get(..64)
        .ok_or_else(|| anyhow::anyhow!(".pvpack smaller than RawPvpackHeader"))?;
    let mut pack_hdr: RawPvpackHeader = bytemuck::pod_read_unaligned(hdr_slice);
    pack_hdr.magic = PVPACK10_LEGACY_MAGIC;
    if let Some(hcrc) = new_header_crc32c {
        pack_hdr.header_crc32c = hcrc;
    }
    pack_hdr.pack_header_crc32c = compute_pvpack_header_crc32c(&pack_hdr);
    pack_bytes[..64].copy_from_slice(bytemuck::bytes_of(&pack_hdr));

    let ftr_start = pack_bytes
        .len()
        .checked_sub(64)
        .ok_or_else(|| anyhow::anyhow!(".pvpack smaller than RawPvpackFooter"))?;
    let mut pack_ftr: RawPvpackFooter = bytemuck::pod_read_unaligned(
        pack_bytes
            .get(ftr_start..)
            .ok_or_else(|| anyhow::anyhow!(".pvpack footer out of bounds"))?,
    );
    pack_ftr.magic = PVPACK10_LEGACY_MAGIC;
    if let Some(hcrc) = new_header_crc32c {
        pack_ftr.header_crc32c = hcrc;
    }
    pack_ftr.footer_crc32c = compute_pvpack_footer_crc32c(&pack_ftr);
    pack_bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&pack_ftr));
    std::fs::write(pack_path, &pack_bytes)?;
    Ok(())
}

/// Test-support helper that downgrades a `SplitPvpack` `.pvault` / `.p1d` (+ `.pvpack`) pair in-place
/// to genuine legacy `PVAULT30` + `PVPACK10` + `PVSOA20` with self-consistent CRC32C envelopes,
/// returning the updated Section 0 `header_crc32c`.
#[cfg(any(test, feature = "test-helpers"))]
#[doc(hidden)]
pub fn simulate_legacy_pvault30_vault(pvault_path: &std::path::Path) -> anyhow::Result<u32> {
    let mut bytes = std::fs::read(pvault_path)?;
    let hdr_len = core::mem::size_of::<RawHeader>();
    let hdr_slice = bytes
        .get(..hdr_len)
        .ok_or_else(|| anyhow::anyhow!(".pvault smaller than RawHeader"))?;
    let mut header: RawHeader = bytemuck::pod_read_unaligned(hdr_slice);
    let sec6 = *header.descriptor(SectionKind::BiophysIndex);
    let sec6_off = usize::try_from(sec6.offset)?;
    let soa_hdr_end = sec6_off
        .checked_add(320)
        .ok_or_else(|| anyhow::anyhow!("Section 6 header overflow"))?;
    let soa_slice = bytes
        .get(sec6_off..soa_hdr_end)
        .ok_or_else(|| anyhow::anyhow!("Section 6 header out of bounds"))?;
    let mut soa_hdr: RawSoaBiophysHeader = bytemuck::pod_read_unaligned(soa_slice);
    let legacy_sec6_len = usize::try_from(soa_hdr.intact_n_term_bits_offset)?;
    anyhow::ensure!(legacy_sec6_len >= 320, "invalid legacy Section 6 length");

    soa_hdr.magic = PVSOA20_LEGACY_MAGIC;
    soa_hdr.intact_n_term_bits_offset = 0;
    soa_hdr.intact_c_term_bits_offset = 0;
    soa_hdr.cluster_termini_zones_offset = 0;
    soa_hdr.biophys_algo_fingerprint = 0;
    bytes[sec6_off..soa_hdr_end].copy_from_slice(bytemuck::bytes_of(&soa_hdr));
    let new_sec6_end = sec6_off
        .checked_add(legacy_sec6_len)
        .ok_or_else(|| anyhow::anyhow!("legacy Section 6 end overflow"))?;
    bytes.truncate(new_sec6_end);

    let sec6_crc = crc32c::crc32c(
        bytes
            .get(sec6_off..)
            .ok_or_else(|| anyhow::anyhow!("legacy Section 6 slice out of bounds"))?,
    );
    header.magic = PVAULT30_LEGACY_MAGIC;
    header.entity_kind = 0;
    header.descriptor_mut(SectionKind::BiophysIndex).byte_len = u64::try_from(legacy_sec6_len)?;
    header.descriptor_mut(SectionKind::BiophysIndex).crc32c = sec6_crc;
    let new_hdr_crc = compute_header_crc32c(&header);
    header.descriptor_mut(SectionKind::Header).crc32c = new_hdr_crc;
    bytes[..hdr_len].copy_from_slice(bytemuck::bytes_of(&header));

    let mut footer = RawFooter {
        magic: PVAULT30_LEGACY_MAGIC,
        index_total_bytes: u64::try_from(bytes.len())?,
        num_seqs: header.num_seqs,
        num_clusters: header.num_clusters,
        total_residues: header.total_residues,
        header_crc32c: new_hdr_crc,
        footer_crc32c: 0,
        reserved: [0u8; 16],
    };
    footer.footer_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&footer)[..RAW_FOOTER_CRC_BYTES]);
    bytes.extend_from_slice(bytemuck::bytes_of(&footer));
    std::fs::write(pvault_path, &bytes)?;

    let pack_path = pvpack_companion_path(pvault_path);
    if pack_path.exists() {
        rewrite_pack_to_pvpack10(&pack_path, Some(new_hdr_crc))?;
    }
    Ok(new_hdr_crc)
}

/// Test-support helper that downgrades all 4 files of a `.p3d` quartet (`<stem>.p3d`, `<stem>.p3d.pack`,
/// `<stem>.p3d.p1d`, `<stem>.p3d.p1d.pvpack`) in-place to genuine legacy `PVAULT30` + `PVPACK10` + `PVSOA20`
/// with valid CRC32C envelopes for `merge-3d` zero-redecode migration regression tests.
#[cfg(any(test, feature = "test-helpers"))]
#[doc(hidden)]
pub fn simulate_legacy_pvault30_p3d_quartet(p3d_path: &std::path::Path) -> anyhow::Result<()> {
    let p1d_path = p3d_p1d_companion_path(p3d_path);
    let new_p1d_hdr_crc = simulate_legacy_pvault30_vault(&p1d_path)?;

    let mut p3d_bytes = std::fs::read(p3d_path)?;
    let sidecar_slice = p3d_bytes
        .get(..64)
        .ok_or_else(|| anyhow::anyhow!(".p3d smaller than SidecarHeader"))?;
    let mut sidecar: SidecarHeader = bytemuck::pod_read_unaligned(sidecar_slice);
    sidecar.parent_p1d_crc32c = new_p1d_hdr_crc;
    let new_sidecar_crc = compute_sidecar_header_crc32c(&sidecar);
    sidecar.header_crc32c = new_sidecar_crc;
    p3d_bytes[..64].copy_from_slice(bytemuck::bytes_of(&sidecar));
    std::fs::write(p3d_path, &p3d_bytes)?;

    let p3d_pack = p3d_pack_companion_path(p3d_path);
    rewrite_pack_to_pvpack10(&p3d_pack, None)?;
    Ok(())
}

/// Test-support helper that rewrites `RawSoaBiophysHeader.biophys_algo_fingerprint` in Section 6
/// of an on-disk `.pvault` / `.p3d.p1d` (+ companion `.pvpack`) while keeping Section 6, Section 0,
/// Tail Footer, and `.pvpack` CRC32C envelopes self-consistent, returning the updated Section 0
/// `header_crc32c`. Never call while the file is actively `mmap`'d.
#[cfg(any(test, feature = "test-helpers"))]
#[doc(hidden)]
pub fn rewrite_vault_biophys_algo_fingerprint(
    pvault_path: &std::path::Path,
    fingerprint: u64,
) -> anyhow::Result<u32> {
    let mut bytes = std::fs::read(pvault_path)?;
    let hdr_len = core::mem::size_of::<RawHeader>();
    let hdr_slice = bytes
        .get(..hdr_len)
        .ok_or_else(|| anyhow::anyhow!(".pvault smaller than RawHeader"))?;
    let mut header: RawHeader = bytemuck::pod_read_unaligned(hdr_slice);
    let sec6 = *header.descriptor(SectionKind::BiophysIndex);
    let sec6_off = usize::try_from(sec6.offset)?;
    let sec6_len = usize::try_from(sec6.byte_len)?;
    let sec6_end = sec6_off
        .checked_add(sec6_len)
        .ok_or_else(|| anyhow::anyhow!("Section 6 end overflow"))?;
    let soa_hdr_size = core::mem::size_of::<RawSoaBiophysHeader>();
    let soa_hdr_end = sec6_off
        .checked_add(soa_hdr_size)
        .ok_or_else(|| anyhow::anyhow!("Section 6 header overflow"))?;
    anyhow::ensure!(
        sec6_len >= soa_hdr_size && sec6_end <= bytes.len(),
        "Section 6 out of bounds"
    );
    let mut soa_hdr: RawSoaBiophysHeader =
        bytemuck::pod_read_unaligned(&bytes[sec6_off..soa_hdr_end]);
    soa_hdr.biophys_algo_fingerprint = fingerprint;
    bytes[sec6_off..soa_hdr_end].copy_from_slice(bytemuck::bytes_of(&soa_hdr));

    let sec6_crc = crc32c::crc32c(&bytes[sec6_off..sec6_end]);
    header.descriptor_mut(SectionKind::BiophysIndex).crc32c = sec6_crc;
    let new_hdr_crc = compute_header_crc32c(&header);
    header.descriptor_mut(SectionKind::Header).crc32c = new_hdr_crc;
    bytes[..hdr_len].copy_from_slice(bytemuck::bytes_of(&header));

    let ftr_start = bytes
        .len()
        .checked_sub(64)
        .ok_or_else(|| anyhow::anyhow!(".pvault smaller than RawFooter"))?;
    let mut footer: RawFooter = bytemuck::pod_read_unaligned(&bytes[ftr_start..]);
    footer.header_crc32c = new_hdr_crc;
    footer.footer_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&footer)[..RAW_FOOTER_CRC_BYTES]);
    bytes[ftr_start..].copy_from_slice(bytemuck::bytes_of(&footer));
    std::fs::write(pvault_path, &bytes)?;

    let pack_path = pvpack_companion_path(pvault_path);
    if pack_path.exists() {
        let mut pack_bytes = std::fs::read(&pack_path)?;
        anyhow::ensure!(
            pack_bytes.len() >= 128,
            ".pvpack smaller than header+footer"
        );
        let mut pack_hdr: RawPvpackHeader = bytemuck::pod_read_unaligned(&pack_bytes[..64]);
        pack_hdr.header_crc32c = new_hdr_crc;
        pack_hdr.pack_header_crc32c = compute_pvpack_header_crc32c(&pack_hdr);
        pack_bytes[..64].copy_from_slice(bytemuck::bytes_of(&pack_hdr));

        let pack_ftr_start = pack_bytes.len() - 64;
        let mut pack_ftr: RawPvpackFooter =
            bytemuck::pod_read_unaligned(&pack_bytes[pack_ftr_start..]);
        pack_ftr.header_crc32c = new_hdr_crc;
        pack_ftr.footer_crc32c = compute_pvpack_footer_crc32c(&pack_ftr);
        pack_bytes[pack_ftr_start..].copy_from_slice(bytemuck::bytes_of(&pack_ftr));
        std::fs::write(&pack_path, &pack_bytes)?;
    }
    Ok(new_hdr_crc)
}

/// Test-support helper that rewrites `RawSoaBiophysHeader.biophys_algo_fingerprint` on a `.p3d`'s
/// companion `.p3d.p1d` and updates the `.p3d` `SidecarHeader.parent_p1d_crc32c` consistently.
#[cfg(any(test, feature = "test-helpers"))]
#[doc(hidden)]
pub fn rewrite_p3d_p1d_biophys_algo_fingerprint(
    p3d_path: &std::path::Path,
    fingerprint: u64,
) -> anyhow::Result<()> {
    let p1d_path = p3d_p1d_companion_path(p3d_path);
    let new_p1d_hdr_crc = rewrite_vault_biophys_algo_fingerprint(&p1d_path, fingerprint)?;
    let mut p3d_bytes = std::fs::read(p3d_path)?;
    let sidecar_slice = p3d_bytes
        .get(..64)
        .ok_or_else(|| anyhow::anyhow!(".p3d smaller than SidecarHeader"))?;
    let mut sidecar: SidecarHeader = bytemuck::pod_read_unaligned(sidecar_slice);
    sidecar.parent_p1d_crc32c = new_p1d_hdr_crc;
    sidecar.header_crc32c = compute_sidecar_header_crc32c(&sidecar);
    p3d_bytes[..64].copy_from_slice(bytemuck::bytes_of(&sidecar));
    std::fs::write(p3d_path, &p3d_bytes)?;
    Ok(())
}
