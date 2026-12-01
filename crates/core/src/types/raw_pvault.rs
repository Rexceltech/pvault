//! On-Disk `.pvault` Pod Boundary Structs (`pvault_core::types::raw_pvault`).

use crate::types::ids::{IdentityBucket, SeqId, ShardId};
use crate::types::windows::ByteExtent;
use core::ops::Range;

// Section 3.4 & Section 5: The Pod Boundary Rule (On-Disk Index Structs)
// ============================================================================

/// Identifies one of the 8 canonical sections in a pure-1D `.pvault` container.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SectionKind {
    /// Section 0: Fixed 32 KiB Header & Global rANS CDF Tables.
    Header = 0,
    /// Section 1: Cluster Directory (`[RawClusterMeta]`, 32B/entry).
    ClusterDir = 1,
    /// Section 2: Sequence Directory (`[RawSeqEntry]` + `[ClusterDeltaOffset]`, 6.25B/entry).
    SeqDir = 2,
    /// Section 3: Centroid Arena (5-bit AA + 2-bit Entropy, 7 bits/residue).
    CentroidArena = 3,
    /// Section 4: Hybrid Metadata & Inverted Bitmap Index (`MetadataIndex`).
    MetadataArena = 4,
    /// Section 5: Inverted Context-Free Open Syncmer CSR Index (`SyncmerIndex`).
    SyncmerIndex = 5,
    /// Section 6: Precalculated Member Biophysics (`[RawSeqBiophys]`, 12B/seq) & Cluster Zone Map (`[RawClusterBiophysZone]`, 32B/cluster).
    BiophysIndex = 6,
    /// Section 7: Coalesced Cluster Delta Arena (rANS streams).
    DeltaArena = 7,
}

impl SectionKind {
    pub const COUNT: usize = 8;
    pub const ALL: [Self; 8] = [
        Self::Header,
        Self::ClusterDir,
        Self::SeqDir,
        Self::CentroidArena,
        Self::MetadataArena,
        Self::SyncmerIndex,
        Self::BiophysIndex,
        Self::DeltaArena,
    ];

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Header => "Header",
            Self::ClusterDir => "ClusterDir",
            Self::SeqDir => "SeqDir",
            Self::CentroidArena => "CentroidArena",
            Self::MetadataArena => "MetadataArena",
            Self::SyncmerIndex => "SyncmerIndex",
            Self::BiophysIndex => "BiophysIndex",
            Self::DeltaArena => "DeltaArena",
        }
    }
}

/// 8-byte magic identifier for `SectionKind::SyncmerIndex` (`"PVSYNC10"`).
pub const PVSYNC_MAGIC: [u8; 8] = *b"PVSYNC10";

/// Number of `ClusterId`s grouped into a single `u16` logical shard in `SectionKind::SyncmerIndex`.
pub const SYNCMER_SHARD_CLUSTERS: usize = 65_536;

/// Fixed 64-byte header at the start of `SectionKind::SyncmerIndex`.
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSyncmerIndexHeader {
    pub magic: [u8; 8],
    pub num_clusters: u64,
    pub num_shards: u32,
    pub num_buckets: u32,
    pub shard_meta_offset: u64,
    pub bucket_offsets_offset: u64,
    pub postings_offset: u64,
    pub postings_byte_len: u64,
    /// Reserved 8-byte alignment padding (`0`).
    pub reserved: u64,
}

const _: () = assert!(core::mem::size_of::<RawSyncmerIndexHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawSyncmerIndexHeader>() == 8);

/// 8-byte metadata summary for a `65,536`-cluster logical shard in `SectionKind::SyncmerIndex`.
///
/// Since empty shards are never emitted (`1..=65,536` clusters per shard), `cluster_count_minus_1`
/// stores `(cluster_count - 1) as u16` (`0..=65,535`) so a full `65,536`-cluster shard encodes losslessly in 2 bytes.
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSyncmerShardMeta {
    pub min_centroid_len: u16,
    pub max_centroid_len: u16,
    pub cluster_count_minus_1: u16,
    pub first_seq_id_hi16: u16,
}

impl RawSyncmerShardMeta {
    /// Returns the number of clusters (`1..=65,536`) in this logical shard.
    #[inline]
    #[must_use]
    pub const fn cluster_count(&self) -> u32 {
        (self.cluster_count_minus_1 as u32) + 1
    }
}

const _: () = assert!(core::mem::size_of::<RawSyncmerShardMeta>() == 8);
const _: () = assert!(core::mem::align_of::<RawSyncmerShardMeta>() == 8);

/// Descriptor for a section in the `.pvault` header (24 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSectionDescriptor {
    pub shard_id: u16,
    pub pad: u16,
    pub crc32c: u32,
    pub offset: u64,
    pub byte_len: u64,
}

const _: () = assert!(core::mem::size_of::<RawSectionDescriptor>() == 24);

/// 8-byte ASCII magic signature for `.pvault` (`PVAULT31`, `INV-FORMAT-VER-31`).
pub const PVAULT_MAGIC: [u8; 8] = *b"PVAULT31";

/// Legacy 8-byte `.pvault` magic (`PVAULT30`), accepted **exclusively** by fail-closed
/// `BiophysSchemaPolicy::IgnoreMismatchForMerge` singleton `.p3d.p1d` migration (`INV-MERGE3D-SINGLETON-MIGRATION-1`).
pub const PVAULT30_LEGACY_MAGIC: [u8; 8] = *b"PVAULT30";

/// Closed 1-byte domain discriminator (`#[repr(u8)]`) stored in `Section 0` `RawHeader.entity_kind`
/// declaring whether each `SeqId` represents a full-length protein chain or an excised domain slice (`INV-ENTITY-KIND-1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum VaultEntityKind {
    /// Full-length gene-product or cluster sequence (`sprot`, `uniref30`, `colabfold_envdb`, FASTA).
    #[default]
    FullLengthProtein = 0,
    /// Domain-cropped sequence slice (`pfam_a` Stockholm, `.p3d.p1d` structural chains).
    DomainSlice = 1,
}

impl VaultEntityKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::FullLengthProtein),
            1 => Some(Self::DomainSlice),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullLengthProtein => "full_length_protein",
            Self::DomainSlice => "domain_slice",
        }
    }
}

/// Cohesive 2-bit packed value type encoding biological N- and C-terminus intactness
/// (`bit 0 = intact_n_term`, `bit 1 = intact_c_term`, `INV-TERMINUS-PROVENANCE-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SequenceTermini(u8);

impl SequenceTermini {
    /// Neither biological terminus is known intact (`0b00`, e.g. `(Fragment)` or internal slice).
    pub const NONE: Self = Self(0b00);
    /// Biological N-terminus (`pos 1`) is intact; C-terminus is truncated or unknown (`0b01`).
    pub const INTACT_N: Self = Self(0b01);
    /// Biological C-terminus is intact; N-terminus is truncated (`0b10`).
    pub const INTACT_C: Self = Self(0b10);
    /// Both biological N- and C-termini are intact (`0b11`).
    pub const BOTH_INTACT: Self = Self(0b11);

    /// Constructs [`SequenceTermini`] from `(has_intact_n_term, has_intact_c_term)`.
    #[inline]
    #[must_use]
    pub const fn from_flags(has_intact_n_term: bool, has_intact_c_term: bool) -> Self {
        let mut bits = 0u8;
        if has_intact_n_term {
            bits |= 0b01;
        }
        if has_intact_c_term {
            bits |= 0b10;
        }
        Self(bits)
    }

    /// Constructs [`SequenceTermini`] from raw 2-bit representation (`0b00..=0b11`),
    /// returning `None` if bits `2..=7 != 0`.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        if bits <= 0b11 { Some(Self(bits)) } else { None }
    }

    /// Raw 2-bit mask (`0b00..=0b11`).
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// `true` iff residue `0` (`1`-based pos `1`) is the native biological N-terminus.
    #[inline]
    #[must_use]
    pub const fn has_intact_n_term(self) -> bool {
        (self.0 & 0b01) != 0
    }

    /// `true` iff the final residue is the native biological C-terminus.
    #[inline]
    #[must_use]
    pub const fn has_intact_c_term(self) -> bool {
        (self.0 & 0b10) != 0
    }

    /// `true` iff both biological N- and C-termini are intact (`0b11`).
    #[inline]
    #[must_use]
    pub const fn is_both_intact(self) -> bool {
        self.0 == 0b11
    }

    /// Narrows terminus intactness when slicing `0..orig_len` down to `start_0based..end_0based_excl`.
    #[inline]
    #[must_use]
    pub const fn slice_subrange(
        self,
        start_0based: usize,
        end_0based_excl: usize,
        orig_len: usize,
    ) -> Self {
        Self::from_flags(
            start_0based == 0 && self.has_intact_n_term(),
            end_0based_excl == orig_len && self.has_intact_c_term(),
        )
    }
}

/// Stride (`64` multi-member clusters) for `delta_checkpoints: [u64; num_multi_clusters.div_ceil(64)]`
/// inside Section 1 (`ClusterDir`, `INV-CLUSTER-DIR-HOT-CSR`).
pub const DELTA_CHECKPOINT_STRIDE: usize = 64;

/// Section 1 (`PVAULT30` `ClusterDir`): Cold Per-Cluster Decode Metadata (`16 bytes`, `#[repr(C, align(8))]`, `INV-CLUSTER-DIR-HOT-CSR`).
///
/// Stored as the third 64-byte-aligned planar sub-table in Section 1 across `C = num_multi_clusters`,
/// separated from the hot `cluster_seq_offsets: [u32; C + 1]` and `centroid_lens: [u16; C]` scan arrays.
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawClusterDecodeMeta {
    /// Byte offset of this cluster's 5-bit packed centroid AA record relative to
    /// `Section3::canonical_seq_checkpoints[c / 64]`.
    pub centroid_rel_offset: u32,
    /// Byte offset of this cluster's rANS delta block relative to `Section1::delta_checkpoints[c / 64]`.
    pub delta_rel_offset: u32,
    /// Total contiguous bytes for all member deltas in this cluster.
    pub delta_block_len: u32,
    /// `ShardId` for Section 7 `DeltaArena` (`0` in Monolithic mode).
    pub delta_shard_id: u16,
    /// Reserved alignment padding (must be `0`).
    pub pad: u16,
}

const _: () = assert!(core::mem::size_of::<RawClusterDecodeMeta>() == 16);
const _: () = assert!(core::mem::align_of::<RawClusterDecodeMeta>() == 8);

/// Computes the 64-byte aligned byte length of `cluster_seq_offsets: [u32; C + 1]` in Section 1 (`PVAULT30`).
#[inline]
#[must_use]
pub const fn aligned_cluster_seq_offsets_byte_len(num_multi_clusters: usize) -> usize {
    if num_multi_clusters == 0 {
        0
    } else {
        let bytes = (num_multi_clusters + 1) * core::mem::size_of::<u32>();
        (bytes + 63) & !63
    }
}

/// Computes the 64-byte aligned byte length of `centroid_lens: [u16; C]` in Section 1 (`PVAULT30`).
#[inline]
#[must_use]
pub const fn aligned_cluster_centroid_lens_byte_len(num_multi_clusters: usize) -> usize {
    let bytes = num_multi_clusters * core::mem::size_of::<u16>();
    (bytes + 63) & !63
}

/// Computes the 64-byte aligned byte length of `cluster_decode_meta: [RawClusterDecodeMeta; C]` in Section 1 (`PVAULT30`).
#[inline]
#[must_use]
pub const fn aligned_cluster_decode_meta_byte_len(num_multi_clusters: usize) -> usize {
    let bytes = num_multi_clusters * core::mem::size_of::<RawClusterDecodeMeta>();
    (bytes + 63) & !63
}

/// Computes the 64-byte aligned byte length of `delta_checkpoints: [u64; C.div_ceil(64)]` in Section 1 (`PVAULT30`).
#[inline]
#[must_use]
pub const fn aligned_cluster_delta_checkpoints_byte_len(num_multi_clusters: usize) -> usize {
    let bytes = num_multi_clusters.div_ceil(DELTA_CHECKPOINT_STRIDE) * core::mem::size_of::<u64>();
    (bytes + 63) & !63
}

/// Computes the exact byte length of Section 1 (`ClusterDir`, `PVAULT30` `INV-CLUSTER-DIR-HOT-CSR`):
/// `0 B` when `num_multi_clusters == 0`, otherwise the sum of the four 64-byte-aligned planar sub-tables.
#[inline]
#[must_use]
pub const fn expected_cluster_dir_byte_len(num_multi_clusters: usize) -> usize {
    if num_multi_clusters == 0 {
        0
    } else {
        aligned_cluster_seq_offsets_byte_len(num_multi_clusters)
            + aligned_cluster_centroid_lens_byte_len(num_multi_clusters)
            + aligned_cluster_decode_meta_byte_len(num_multi_clusters)
            + aligned_cluster_delta_checkpoints_byte_len(num_multi_clusters)
    }
}

/// Resolved in-memory Cluster Metadata (32 bytes, synthesized in $O(1)$ from Section 1 `ClusterDir` + Section 3 checkpoints).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawClusterMeta {
    /// Contiguous `SeqId` start; centroid is always `first_seq_id`.
    pub first_seq_id: u32,
    /// Total sequences in cluster (including centroid).
    pub member_count: u32,
    /// Residue count of the centroid.
    pub centroid_len: u16,
    /// `ShardId` for Section 5 Delta Arena (0 in Monolithic mode).
    pub delta_shard_id: u16,
    /// Total contiguous bytes for ALL member deltas in this cluster.
    pub delta_block_len: u32,
    /// Starting byte offset in Section 5 for this cluster's deltas.
    pub delta_block_offset: u64,
    /// Offset into Section 3 (5-bit AA + 5-bit 3Di + 2-bit/col entropy).
    pub centroid_data_offset: u64,
}

const _: () = assert!(core::mem::size_of::<RawClusterMeta>() == 32);
const _: () = assert!(core::mem::align_of::<RawClusterMeta>() == 32);

impl RawClusterMeta {
    #[inline]
    #[must_use]
    pub const fn first_seq_id(&self) -> Option<SeqId> {
        SeqId::new(self.first_seq_id)
    }

    #[inline]
    #[must_use]
    pub const fn delta_shard_id(&self) -> Option<ShardId> {
        ShardId::new(self.delta_shard_id)
    }

    #[inline]
    #[must_use]
    pub const fn centroid_len(&self) -> u16 {
        self.centroid_len
    }

    #[inline]
    #[must_use]
    pub const fn delta_extent(&self) -> Option<ByteExtent> {
        match self.delta_shard_id() {
            Some(shard) => Some(ByteExtent::new(
                shard,
                self.delta_block_offset,
                self.delta_block_len,
            )),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn seq_id_range(&self) -> Range<u32> {
        self.first_seq_id..(self.first_seq_id.saturating_add(self.member_count))
    }
}

/// Number of `RawSeqEntry` records (`16 * 8B = 128B` = 2 CPU cache lines) per `ClusterDeltaOffset`
/// checkpoint in Section 2.
pub const SEQ_CHECKPOINT_STRIDE: usize = 16;

/// Intra-cluster byte offset relative to `RawClusterMeta.delta_block_offset`.
#[repr(transparent)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct ClusterDeltaOffset(pub u32);

impl ClusterDeltaOffset {
    pub const ZERO: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0 as u64
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Escape sentinel (`0xFFFF`) in `Section 2` `member_delta_lens` and `RawSeqEntry.local_delta_len`
/// indicating that the exact `u32` byte length (`>= 65,535 B`) is stored in the trailing sparse
/// escape table (`INV-SEQ-DIR-LARGE-RECORD-ESCAPE`).
pub const LARGE_MEMBER_DELTA_ESCAPE_SENTINEL: u16 = u16::MAX;

/// Closed Algebraic Data Type representing a sequence's storage role inside its owning cluster.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClusterMemberRole {
    /// The cluster medoid/centroid (`seq_id.get() == cluster.first_seq_id`), whose sequence is stored in Section 3.
    Centroid,
    /// A non-centroid member whose `PVPACK11` framed delta record occupies `offset..offset + byte_len` within the cluster's Section 7 delta block.
    DeltaRecord {
        offset: ClusterDeltaOffset,
        byte_len: u32,
    },
}

impl ClusterMemberRole {
    /// Slices this member's framed delta record from the cluster's `block_bytes` (`None` if `Centroid` or out of bounds).
    #[inline]
    #[must_use]
    pub fn slice_from_block(self, block_bytes: &[u8]) -> Option<&[u8]> {
        match self {
            Self::Centroid => None,
            Self::DeltaRecord { offset, byte_len } => {
                let start = offset.as_usize();
                let len = usize::try_from(byte_len).ok()?;
                let end = start.checked_add(len)?;
                block_bytes.get(start..end)
            }
        }
    }
}

/// Computes the 64-byte aligned byte length of the `[u16; num_seqs]` sequence length array in Section 2 (`PVAULT30`).
#[inline]
#[must_use]
pub const fn aligned_seq_lens_byte_len(num_seqs: usize) -> usize {
    let bytes = num_seqs * core::mem::size_of::<u16>();
    (bytes + 63) & !63
}

/// Computes the 64-byte aligned byte length of the `[u16; num_non_centroids]` `member_delta_lens` array in Section 2 (`PVAULT30`).
#[inline]
#[must_use]
pub const fn aligned_member_delta_lens_byte_len(num_non_centroids: usize) -> usize {
    let bytes = num_non_centroids * core::mem::size_of::<u16>();
    (bytes + 63) & !63
}

/// Computes the 64-byte aligned byte length of a single `[u8; num_non_centroids]` planar non-centroid member column
/// (`member_pct_id` or `member_cov`) in Section 2 (`PVAULT30`).
#[inline]
#[must_use]
pub const fn aligned_member_u8_col_byte_len(num_non_centroids: usize) -> usize {
    (num_non_centroids + 63) & !63
}

/// Computes the 64-byte aligned byte length of the `[ClusterDeltaOffset; num_non_centroids.div_ceil(16)]` array in Section 2 (`PVAULT30`).
#[inline]
#[must_use]
pub const fn aligned_seq_checkpoints_byte_len(num_non_centroids: usize) -> usize {
    let bytes = num_non_centroids.div_ceil(SEQ_CHECKPOINT_STRIDE)
        * core::mem::size_of::<ClusterDeltaOffset>();
    (bytes + 63) & !63
}

/// Computes the exact byte length of Section 2 (`PVAULT31` `INV-SEQ-DIR-PLANAR-MEMBERS`:
/// `pad64([u16; num_seqs])` + `pad64([u16; M])` + `pad64([u8; M])` + `pad64([u8; M])` +
/// `pad64([ClusterDeltaOffset; M.div_ceil(16)])`), excluding any trailing large-record escape table.
#[inline]
#[must_use]
pub const fn expected_seq_dir_v2_byte_len(num_seqs: usize, num_non_centroids: usize) -> usize {
    if num_seqs == 0 {
        0
    } else {
        aligned_seq_lens_byte_len(num_seqs)
            + aligned_member_delta_lens_byte_len(num_non_centroids)
            + (2 * aligned_member_u8_col_byte_len(num_non_centroids))
            + aligned_seq_checkpoints_byte_len(num_non_centroids)
    }
}

/// Computes the 64-byte-aligned trailing escape table byte length in Section 2
/// (`0 B` when `escape_count == 0`, else `64 B` header + `pad64(escape_count * 8)`, `INV-SEQ-DIR-LARGE-RECORD-ESCAPE`).
#[inline]
#[must_use]
pub const fn aligned_large_delta_escape_table_byte_len(escape_count: usize) -> usize {
    if escape_count == 0 {
        0
    } else {
        let entries_bytes = escape_count * 8;
        64 + ((entries_bytes + 63) & !63)
    }
}

/// Computes the exact byte length of Section 2 including `escape_count` (`>= 65,535 B`) records.
#[inline]
#[must_use]
pub const fn expected_seq_dir_v2_byte_len_with_escapes(
    num_seqs: usize,
    num_non_centroids: usize,
    escape_count: usize,
) -> usize {
    if num_seqs == 0 {
        0
    } else {
        expected_seq_dir_v2_byte_len(num_seqs, num_non_centroids)
            + aligned_large_delta_escape_table_byte_len(escape_count)
    }
}

/// Resolved in-memory Sequence Directory Entry (6 bytes, `#[repr(C)]`, `align(2)`).
///
/// Synthesized in $O(1)$ from the planar `SeqDirView` arrays (`seq_lens`, `member_delta_lens`,
/// `member_pct_id`, `member_cov`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSeqEntry {
    /// Byte length of this member's rANS record (`0` if cluster centroid).
    pub local_delta_len: u16,
    /// Uncompressed residue count.
    pub seq_len: u16,
    /// Quantized 0..=100 for zero-I/O hhfilter diversity pruning.
    pub pct_id_to_centroid: u8,
    /// Quantized 0..=100 coverage of centroid.
    pub cov_to_centroid: u8,
}

const _: () = assert!(core::mem::size_of::<RawSeqEntry>() == 6);
const _: () = assert!(core::mem::align_of::<RawSeqEntry>() == 2);

impl RawSeqEntry {
    #[inline]
    #[must_use]
    pub const fn seq_len(&self) -> u16 {
        self.seq_len
    }

    #[inline]
    #[must_use]
    pub const fn identity_bucket(&self) -> IdentityBucket {
        IdentityBucket::from_pct_id(self.pct_id_to_centroid)
    }

    /// Identity bucket `0..=3` for `CDF_OP_TRANSITION` and `CDF_RUN_LEN`:
    /// `<60%` -> 0, `60..=79%` -> 1, `80..=94%` -> 2, `>=95%` -> 3.
    #[inline]
    #[must_use]
    pub const fn id_bucket(&self) -> usize {
        self.identity_bucket().as_usize()
    }

    #[inline]
    #[must_use]
    pub const fn pct_id_to_bucket(pct_id: u8) -> usize {
        IdentityBucket::from_pct_id(pct_id).as_usize()
    }
}

/// Canonical stride (`64` clusters) for `canonical_seq_checkpoints: [u64; num_clusters.div_ceil(64)]`
/// inside `CanonicalSeqArena` (`INV-P2-5BIT-SEQ`).
pub const CANONICAL_SEQ_CHECKPOINT_STRIDE: usize = 64;

/// Orthogonal Sidecar Kind (`#[repr(u16)]`) for Phase 2 (`PVAULT20`) modular sidecars (`INV-P2-ENVELOPE`).
#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SidecarKind {
    /// `msa.pmsa`: Cluster MSA topology, entropy, and metadata (`PVMSA20\0`).
    MsaTopology = 1,
    /// `msa.pack`: Coalesced rANS member delta streams (`PVMSAPK2`).
    MsaDeltaPack = 2,
    /// `dom.pdom`: Domain boundaries, Pfam family IDs, normalized loci, `[p10, p50]` family length bounds, and tier bitmaps (`PVDOM23\0`).
    DomainTable = 3,
    /// `desc.pdesc`: Prose-only block-Zstd descriptions (`PVDESC20`).
    ProseDescriptions = 4,
    /// `p3d.join`: Structural 1D <-> 3D join side-table (`PVP3DJN1`).
    P3dJoinTable = 5,
    /// `3d.p3d`: Phase 3 Columnar 3D Structural Sidecar (`PV3DSID2`).
    Structure3d = 6,
}

impl SidecarKind {
    #[inline]
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    #[inline]
    #[must_use]
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::MsaTopology),
            2 => Some(Self::MsaDeltaPack),
            3 => Some(Self::DomainTable),
            4 => Some(Self::ProseDescriptions),
            5 => Some(Self::P3dJoinTable),
            6 => Some(Self::Structure3d),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn expected_magic(self) -> [u8; 8] {
        match self {
            Self::MsaTopology => *b"PVMSA20\0",
            Self::MsaDeltaPack => *b"PVMSAPK2",
            Self::DomainTable => PVDOM_SIDECAR_MAGIC,
            Self::ProseDescriptions => *b"PVDESC20",
            Self::P3dJoinTable => *b"PVP3DJN1",
            Self::Structure3d => *b"PV3DSID2",
        }
    }

    #[inline]
    #[must_use]
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::MsaTopology => "msa.pmsa",
            Self::MsaDeltaPack => "msa.pack",
            Self::DomainTable => "dom.pdom",
            Self::ProseDescriptions => "desc.pdesc",
            Self::P3dJoinTable => "p3d.join",
            Self::Structure3d => "3d.p3d",
        }
    }
}

/// Universal 64-byte (`1 CPU cache line`) envelope header prepended to every Phase 2 sidecar file (`INV-P2-ENVELOPE`).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SidecarHeader {
    /// 8-byte sidecar magic (`PVMSA20\0`, `PVMSAPK2`, `PVDOM23\0`, `PVDESC20`, `PVP3DJN1`).
    pub sidecar_magic: [u8; 8],
    /// Numeric `SidecarKind` (`1..=5`).
    pub sidecar_kind: u16,
    /// Number of internal sub-sections in this sidecar.
    pub section_count: u16,
    /// `RawHeader.header_crc32c` of the parent `core.p1d` container.
    pub parent_p1d_crc32c: u32,
    /// 16-byte dataset UUID matching `RawHeader.dataset_uuid` in `core.p1d`.
    pub parent_dataset_uuid: [u8; 16],
    /// Expected sequence count (`RawHeader.num_seqs as u32`) in `core.p1d`.
    pub expected_num_seqs: u32,
    /// Sidecar feature flags (`0` by default).
    pub flags: u32,
    /// CRC32C of all bytes following this 64-byte `SidecarHeader`.
    pub payload_crc32c: u32,
    /// CRC32C of the first 64 bytes of `SidecarHeader` with `header_crc32c` zeroed.
    pub header_crc32c: u32,
    /// Reserved alignment padding (must be all `0`).
    pub reserved: [u8; 16],
}

const _: () = assert!(core::mem::size_of::<SidecarHeader>() == 64);
const _: () = assert!(core::mem::align_of::<SidecarHeader>() == 64);

/// Saturation sentinel (`15`) in bits `0..3` of `topology_q` indicating `tm_helices >= 15` (`INV-TOPOLOGY-2B-SENTINEL-1`).
pub const TOPOLOGY_TM_SENTINEL: u8 = 0x0F;

/// Saturation sentinel (`7`) in bits `4..6` of `topology_q` indicating `coiled_coils >= 7` (`INV-TOPOLOGY-2B-SENTINEL-1`).
pub const TOPOLOGY_CC_SENTINEL: u8 = 0x07;

/// Saturation sentinel (`255`) for `longest_idr` indicating `longest_idr >= 255` (`INV-TOPOLOGY-2B-SENTINEL-1`).
pub const TOPOLOGY_IDR_SENTINEL: u8 = u8::MAX;

/// Packs `(tm_helices, coiled_coils, has_signal_peptide)` into a single `topology_q: u8` byte with
/// saturation sentinels (`15` for `tm_helices >= 15`, `7` for `coiled_coils >= 7`, bit 7 for `has_signal_peptide`,
/// `INV-TOPOLOGY-2B-SENTINEL-1`).
#[inline]
#[must_use]
pub const fn pack_topology_q(tm_helices: u8, coiled_coils: u8, has_signal_peptide: bool) -> u8 {
    let tm = if tm_helices > TOPOLOGY_TM_SENTINEL {
        TOPOLOGY_TM_SENTINEL
    } else {
        tm_helices
    };
    let cc = if coiled_coils > TOPOLOGY_CC_SENTINEL {
        TOPOLOGY_CC_SENTINEL
    } else {
        coiled_coils
    };
    let sp = if has_signal_peptide { 0x80 } else { 0 };
    tm | (cc << 4) | sp
}

/// Extracts the quantized `tm_helices` bin (`0..=14` exact, `15` = saturation sentinel `>= 15`) from `topology_q`.
#[inline]
#[must_use]
pub const fn unpack_topology_tm(topology_q: u8) -> u8 {
    topology_q & 0x0F
}

/// Extracts the quantized `coiled_coils` bin (`0..=6` exact, `7` = saturation sentinel `>= 7`) from `topology_q`.
#[inline]
#[must_use]
pub const fn unpack_topology_cc(topology_q: u8) -> u8 {
    (topology_q >> 4) & 0x07
}

/// Extracts the `has_signal_peptide` boolean flag (`bit 7`) from `topology_q`.
#[inline]
#[must_use]
pub const fn unpack_topology_sp(topology_q: u8) -> bool {
    (topology_q & 0x80) != 0
}

/// Component-wise minimum across the three independent bit-fields `(tm_helices, coiled_coils, has_signal_peptide)`
/// inside `topology_q` (`INV-TOPOLOGY-ZONE-COMPONENT-MONOTONIC-3`).
#[inline]
#[must_use]
pub const fn topology_component_min(a: u8, b: u8) -> u8 {
    let tm_a = a & 0x0F;
    let tm_b = b & 0x0F;
    let min_tm = if tm_a < tm_b { tm_a } else { tm_b };
    let cc_a = a & 0x70;
    let cc_b = b & 0x70;
    let min_cc = if cc_a < cc_b { cc_a } else { cc_b };
    let min_sp = (a & 0x80) & (b & 0x80);
    min_tm | min_cc | min_sp
}

/// Component-wise maximum across the three independent bit-fields `(tm_helices, coiled_coils, has_signal_peptide)`
/// inside `topology_q` (`INV-TOPOLOGY-ZONE-COMPONENT-MONOTONIC-3`).
#[inline]
#[must_use]
pub const fn topology_component_max(a: u8, b: u8) -> u8 {
    let tm_a = a & 0x0F;
    let tm_b = b & 0x0F;
    let max_tm = if tm_a > tm_b { tm_a } else { tm_b };
    let cc_a = a & 0x70;
    let cc_b = b & 0x70;
    let max_cc = if cc_a > cc_b { cc_a } else { cc_b };
    let max_sp = (a & 0x80) | (b & 0x80);
    max_tm | max_cc | max_sp
}

/// Identifies one of the 16 `1 B/seq` Structure-of-Arrays (`SoA`) biophysical columns in `PVAULT20` (`INV-P2-SOA-SIMD`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BiophysicsColumnId {
    IsoelectricPoint = 0,
    Gravy = 1,
    NetChargePh74 = 2,
    ShannonEntropyBits = 3,
    AliphaticIndex = 4,
    CysCount = 5,
    ProCount = 6,
    TrpTyrCount = 7,
    AromaticPct = 8,
    FractionChargedResidues = 9,
    Uv280Extinction = 10,
    MaxHydropathyWindow19 = 11,
    CysPct = 12,
    Topology = 13,
    LongestIdr = 14,
    MeanResidueMass = 15,
}

impl BiophysicsColumnId {
    pub const COUNT: usize = 16;
    pub const ALL: [Self; 16] = [
        Self::IsoelectricPoint,
        Self::Gravy,
        Self::NetChargePh74,
        Self::ShannonEntropyBits,
        Self::AliphaticIndex,
        Self::CysCount,
        Self::ProCount,
        Self::TrpTyrCount,
        Self::AromaticPct,
        Self::FractionChargedResidues,
        Self::Uv280Extinction,
        Self::MaxHydropathyWindow19,
        Self::CysPct,
        Self::Topology,
        Self::LongestIdr,
        Self::MeanResidueMass,
    ];

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns `true` if the on-disk `[u8; num_seqs]` column stores biased unsigned bytes (`i8 ^ 0x80`)
    /// so unsigned/biased SIMD range comparisons operate directly without runtime sign-flipping.
    #[inline]
    #[must_use]
    pub const fn is_biased_i8(self) -> bool {
        matches!(
            self,
            Self::Gravy | Self::NetChargePh74 | Self::MaxHydropathyWindow19
        )
    }

    #[inline]
    #[must_use]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Returns the inclusive `(min_raw_u8, max_raw_u8)` quantized representation envelope
    /// stored in the planar `SoA` byte column (`i8 ^ 0x80` for signed columns).
    #[inline]
    #[must_use]
    pub const fn valid_raw_u8_domain(self) -> (u8, u8) {
        match self {
            Self::ShannonEntropyBits => (0, 216),
            Self::AliphaticIndex => (0, 195),
            Self::CysPct | Self::AromaticPct | Self::FractionChargedResidues => (0, 200),
            Self::Gravy | Self::NetChargePh74 | Self::MaxHydropathyWindow19 => (1, 255),
            Self::IsoelectricPoint
            | Self::CysCount
            | Self::ProCount
            | Self::TrpTyrCount
            | Self::Uv280Extinction
            | Self::Topology
            | Self::LongestIdr
            | Self::MeanResidueMass => (0, 255),
        }
    }

    /// Returns the tight physical `(min_raw_u8, max_raw_u8)` envelope attainable by any biological
    /// sequence quantized via `RawSeqBiophys::from_residues`:
    /// - `IsoelectricPoint`: bisection over $[0.0, 14.0]$ (`round((pi - 2.0) * 20.0)` $\in 0..=240$).
    /// - `Gravy` & `MaxHydropathyWindow19`: Kyte-Doolittle $[-4.5, +4.5]$ (`round(kd * 25.0)` $\in -113..=113$, biased `15..=241`).
    /// - `NetChargePh74`: clamped `i8` $\in -127..=127$ (biased `1..=255`).
    /// - `ShannonEntropyBits`: $\le$ `log_2(20)` $\approx 4.3219$ (`0..=216`).
    /// - `AliphaticIndex`: $\le 390.0$ (`0..=195`).
    /// - `CysPct`, `AromaticPct`, `FractionChargedResidues`: $0..=100\%$ (`0..=200`).
    #[inline]
    #[must_use]
    pub const fn physical_raw_u8_domain(self) -> (u8, u8) {
        match self {
            Self::IsoelectricPoint => (0, 240),
            Self::Gravy | Self::MaxHydropathyWindow19 => (15, 241),
            Self::NetChargePh74 => (1, 255),
            Self::ShannonEntropyBits => (0, 216),
            Self::AliphaticIndex => (0, 195),
            Self::CysPct | Self::AromaticPct | Self::FractionChargedResidues => (0, 200),
            Self::CysCount
            | Self::ProCount
            | Self::TrpTyrCount
            | Self::Uv280Extinction
            | Self::Topology
            | Self::LongestIdr
            | Self::MeanResidueMass => (0, 255),
        }
    }
}

/// Zero-allocation 16-bit bitmask over [`BiophysicsColumnId`] (`INV-MADVISE-ADT-5`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BiophysColumnMask(u16);

impl BiophysColumnMask {
    pub const EMPTY: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn with(self, col: BiophysicsColumnId) -> Self {
        Self(self.0 | col.bit())
    }

    #[inline]
    pub const fn insert(&mut self, col: BiophysicsColumnId) {
        self.0 |= col.bit();
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, col: BiophysicsColumnId) -> bool {
        (self.0 & col.bit()) != 0
    }

    #[inline]
    #[must_use]
    pub const fn raw_bits(self) -> u16 {
        self.0
    }
}

/// 8-byte magic identifier for the `PVAULT31` `SoA` Biophysics & Terminus Directory (`"PVSOA21\0"`).
pub const PVSOA_BIOPHYS_MAGIC: [u8; 8] = *b"PVSOA21\0";

/// 8-byte magic identifier for the `PVOVF1` Sparse Biophysics Overflow Sub-Arena trailing
/// `RawVaultColumnStats` inside `SectionKind::BiophysIndex` (`"PVOVF1\0\0"`, `INV-OVF-64B-MONOTONIC-1`).
pub const PVOVF_BIOPHYS_MAGIC: [u8; 8] = *b"PVOVF1\0\0";

/// Number of planar overflow sub-tables inside `PVOVF1` (`9`).
pub const BIOPHYS_OVERFLOW_TABLE_COUNT: usize = 9;

/// Closed 9-variant domain enum identifying each sparse planar overflow sub-table in `PVOVF1`
/// (`size_of::<Option<BiophysOverflowTableId>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BiophysOverflowTableId {
    /// Exact Cysteine count (`u16`, emitted when `raw.cys == 255`).
    Cys = 0,
    /// Exact Proline count (`u16`, emitted when `raw.pro == 255`).
    Pro = 1,
    /// Exact Tryptophan + Tyrosine count (`u16`, emitted when `raw.trp_tyr == 255`).
    TrpTyr = 2,
    /// Exact longest `SEG20` IDR run length (`u16`, emitted when `raw.longest_idr == 255`).
    LongestIdr = 3,
    /// Exact specific UV280 extinction `round(a280 * 100)` (`u16`, emitted when `raw.a280_q == 255`).
    A280X100 = 4,
    /// Exact Hessa et al. (2007) $\Delta G_{\text{app}}$ TM helix count (`u8`, emitted when `tm_q == 15`).
    TmHelices = 5,
    /// Exact Lupas `COILS` coiled-coil count (`u8`, emitted when `cc_q == 7`).
    CoiledCoils = 6,
    /// Exact molecular weight in Daltons (`u32`, emitted when `member_mw_deca_da == u16::MAX` or `exact_mw_da >= 655_350`).
    MwDa = 7,
    /// Exact pH 7.4 net electrostatic charge `round(charge * 10)` (`i32`, emitted when `|charge_q| >= 127`).
    ChargeX10 = 8,
}

const _: () = assert!(core::mem::size_of::<BiophysOverflowTableId>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BiophysOverflowTableId>>() == 1);

impl BiophysOverflowTableId {
    pub const COUNT: usize = BIOPHYS_OVERFLOW_TABLE_COUNT;
    pub const ALL: [Self; BIOPHYS_OVERFLOW_TABLE_COUNT] = [
        Self::Cys,
        Self::Pro,
        Self::TrpTyr,
        Self::LongestIdr,
        Self::A280X100,
        Self::TmHelices,
        Self::CoiledCoils,
        Self::MwDa,
        Self::ChargeX10,
    ];

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Size in bytes of a single value element in this overflow sub-table.
    #[inline]
    #[must_use]
    pub const fn val_byte_size(self) -> usize {
        match self {
            Self::Cys | Self::Pro | Self::TrpTyr | Self::LongestIdr | Self::A280X100 => {
                core::mem::size_of::<u16>()
            }
            Self::TmHelices | Self::CoiledCoils => core::mem::size_of::<u8>(),
            Self::MwDa => core::mem::size_of::<u32>(),
            Self::ChargeX10 => core::mem::size_of::<i32>(),
        }
    }
}

/// 64-byte (`1 CPU cache line`) header at the start of the trailing `PVOVF1` sparse biophysics
/// overflow sub-arena inside `SectionKind::BiophysIndex` (`INV-OVF-64B-MONOTONIC-1`).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawBiophysOverflowHeader {
    /// Magic bytes (`PVOVF_BIOPHYS_MAGIC = *b"PVOVF1\0\0"`).
    pub magic: [u8; 8],
    /// Exact entry counts for each of the 9 planar sub-tables in [`BiophysOverflowTableId`] order.
    pub counts: [u32; BIOPHYS_OVERFLOW_TABLE_COUNT],
    /// Reserved alignment padding (must be `0`).
    pub reserved_u32: u32,
    /// Exact 64-byte-aligned total byte length of the `PVOVF1` sub-arena (header + all 9 tables).
    pub total_byte_len: u64,
    /// Reserved trailing padding (must be `0`).
    pub reserved_u64: u64,
}

const _: () = assert!(core::mem::size_of::<RawBiophysOverflowHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawBiophysOverflowHeader>() == 64);

/// Computes the 64-byte aligned byte length of a `PVOVF1` planar array (`0` when `count == 0`).
#[inline]
#[must_use]
pub const fn aligned_overflow_array_byte_len(count: usize, elem_size: usize) -> Option<usize> {
    if count == 0 {
        return Some(0);
    }
    let Some(raw) = count.checked_mul(elem_size) else {
        return None;
    };
    let Some(padded) = raw.checked_add(BIOPHYS_ZONES_ALIGN - 1) else {
        return None;
    };
    Some(padded & !(BIOPHYS_ZONES_ALIGN - 1))
}

/// Computes the exact 64-byte-aligned total byte length of a `PVOVF1` sub-arena (header + all 9
/// planar `(seq_ids, vals)` sub-tables) from `counts`, returning `None` on arithmetic overflow.
#[inline]
#[must_use]
pub const fn expected_biophys_overflow_byte_len(
    counts: &[u32; BIOPHYS_OVERFLOW_TABLE_COUNT],
) -> Option<usize> {
    let mut total = core::mem::size_of::<RawBiophysOverflowHeader>();
    let mut i = 0usize;
    while i < BIOPHYS_OVERFLOW_TABLE_COUNT {
        let n = counts[i] as usize;
        if n > 0 {
            let Some(ids_bytes) = aligned_overflow_array_byte_len(n, core::mem::size_of::<u32>())
            else {
                return None;
            };
            let Some(vals_bytes) =
                aligned_overflow_array_byte_len(n, BiophysOverflowTableId::ALL[i].val_byte_size())
            else {
                return None;
            };
            let Some(next) = total.checked_add(ids_bytes) else {
                return None;
            };
            let Some(next2) = next.checked_add(vals_bytes) else {
                return None;
            };
            total = next2;
        }
        i += 1;
    }
    Some(total)
}

/// Legacy 8-byte magic identifier for `PVAULT30` `SoA` Biophysics Directory (`"PVSOA20\0"`),
/// retained strictly for fail-closed singleton `.p3d.p1d` inspection under `IgnoreMismatchForMerge`.
pub const PVSOA20_LEGACY_MAGIC: [u8; 8] = *b"PVSOA20\0";

/// 8-byte magic identifier for the Normalized Locus Domain/Tier Sidecar (`"PVDOM23\0"`, `INV-PDOM-LOCUS-COALESCE-1`).
pub const PVDOM_SIDECAR_MAGIC: [u8; 8] = *b"PVDOM23\0";

/// Number of `1 B/seq` planar columns in `SoaBiophysView` (`16`).
pub const BIOPHYS_SOA_COLUMN_COUNT: usize = BiophysicsColumnId::COUNT;

/// Cluster termini zone bit (`bit 0`): at least one member in the cluster has `has_intact_n_term == true`.
pub const CLUSTER_TERMINI_ZONE_ANY_N_TRUE: u8 = 1 << 0;
/// Cluster termini zone bit (`bit 1`): at least one member in the cluster has `has_intact_n_term == false`.
pub const CLUSTER_TERMINI_ZONE_ANY_N_FALSE: u8 = 1 << 1;
/// Cluster termini zone bit (`bit 2`): at least one member in the cluster has `has_intact_c_term == true`.
pub const CLUSTER_TERMINI_ZONE_ANY_C_TRUE: u8 = 1 << 2;
/// Cluster termini zone bit (`bit 3`): at least one member in the cluster has `has_intact_c_term == false`.
pub const CLUSTER_TERMINI_ZONE_ANY_C_FALSE: u8 = 1 << 3;
/// Valid 4-bit mask (`0x0F`) for entries in `cluster_termini_zones`.
pub const CLUSTER_TERMINI_ZONE_VALID_MASK: u8 = 0x0F;

/// Converts a single member's [`SequenceTermini`] into its 4-bit `cluster_termini_zones` contribution.
#[inline]
#[must_use]
pub const fn member_termini_zone_bits(termini: SequenceTermini) -> u8 {
    let n_bit = if termini.has_intact_n_term() {
        CLUSTER_TERMINI_ZONE_ANY_N_TRUE
    } else {
        CLUSTER_TERMINI_ZONE_ANY_N_FALSE
    };
    let c_bit = if termini.has_intact_c_term() {
        CLUSTER_TERMINI_ZONE_ANY_C_TRUE
    } else {
        CLUSTER_TERMINI_ZONE_ANY_C_FALSE
    };
    n_bit | c_bit
}

/// 16-byte descriptor for a single `1 B/seq` column inside `SoaBiophysArena` (`INV-P2-SOA-SIMD`).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawBiophysColumnDesc {
    /// Byte offset relative to the start of `SectionKind::BiophysIndex` (64-byte aligned).
    pub offset: u64,
    /// Unpadded sequence byte length (`num_seqs`).
    pub byte_len: u32,
    /// Column ID (`BiophysicsColumnId as u8`).
    pub column_id: u8,
    /// `1` if biased (`i8 ^ 0x80`), `0` if native `u8`.
    pub is_biased_i8: u8,
    /// Reserved (must be `0`).
    pub reserved: u16,
}

const _: () = assert!(core::mem::size_of::<RawBiophysColumnDesc>() == 16);
const _: () = assert!(core::mem::align_of::<RawBiophysColumnDesc>() == 8);

/// Deterministic compile-time 64-bit FNV-1a hash helper for Section 6 predictor provenance stamping.
const fn fnv1a_64_const(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

/// Canonical version-descriptor string enumerating all active Section 6 (`SoaBiophysIndex`)
/// biophysical predictor algorithms and overflow schema (`INV-SECTION6-BIOPHYS-PROVENANCE-1`).
///
/// Any algorithmic change to Hessa TM, MARCOIL-64 MRF-HMM coiled-coil, SEG IDR, von Heijne SP,
/// Kyte-Doolittle hydropathy, Bjellqvist (1993/1994) residue-specific terminal pI, or `PVOVF1`
/// MUST bump the corresponding version token so [`CURRENT_BIOPHYS_ALGO_FINGERPRINT`] invalidates
/// stale on-disk `.pvault` / `.p3d.p1d` files.
pub const CURRENT_BIOPHYS_ALGO_SPEC: &str = "Hessa2007-v1|Marcoil64MrfHmm-v1|SegIdr-v1|VonHeijneSP-v2|KyteDoolittle-v1|BjellqvistPi-v2|Pvovf1-v1";

/// Deterministic non-zero 64-bit FNV-1a provenance fingerprint stamped into
/// [`RawSoaBiophysHeader::biophys_algo_fingerprint`] and verified fail-closed on vault open
/// (`INV-SECTION6-BIOPHYS-PROVENANCE-1`).
pub const CURRENT_BIOPHYS_ALGO_FINGERPRINT: u64 =
    fnv1a_64_const(CURRENT_BIOPHYS_ALGO_SPEC.as_bytes());

const _: () = assert!(CURRENT_BIOPHYS_ALGO_FINGERPRINT != 0);

/// 320-byte (`5 CPU cache lines`) header at the start of `SectionKind::BiophysIndex` in `PVAULT31` (`PVSOA21`).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSoaBiophysHeader {
    pub magic: [u8; 8],
    pub num_seqs: u64,
    pub num_multi_clusters: u64,
    pub zones_offset: u64,
    pub columns: [RawBiophysColumnDesc; BiophysicsColumnId::COUNT],
    /// 64-byte-aligned byte offset to `intact_n_term_bits: [u64; ceil(num_seqs / 64)]`.
    pub intact_n_term_bits_offset: u64,
    /// 64-byte-aligned byte offset to `intact_c_term_bits: [u64; ceil(num_seqs / 64)]`.
    pub intact_c_term_bits_offset: u64,
    /// 64-byte-aligned byte offset to `cluster_termini_zones: [u8; align64(num_multi_clusters)]`.
    pub cluster_termini_zones_offset: u64,
    /// Deterministic non-zero 64-bit algorithm provenance fingerprint ([`CURRENT_BIOPHYS_ALGO_FINGERPRINT`]);
    /// `0` denotes a legacy unstamped Section 6 rejected fail-closed under `BiophysSchemaPolicy::Strict`.
    pub biophys_algo_fingerprint: u64,
}

const _: () = assert!(core::mem::size_of::<RawSoaBiophysHeader>() == 320);
const _: () = assert!(core::mem::align_of::<RawSoaBiophysHeader>() == 64);

/// Pfam Seed / Full tier bitmask flags stored in `dom.pdom` (`PVDOM23`, `INV-P2-PFAM-TIERS`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PfamTier {
    /// Curated `Pfam-A.seed` representative alignment (`bit 0 = 0x01`).
    Seed = 1,
    /// Full `Pfam-A.full` HMM alignment over Swiss-Prot + `UniProtKB` Reference Proteomes (`bit 1 = 0x02`).
    Full = 2,
}

impl PfamTier {
    #[inline]
    #[must_use]
    pub const fn bit(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn matches_mask(self, mask: u8) -> bool {
        (mask & (self as u8)) != 0
    }

    #[inline]
    #[must_use]
    pub fn from_str_ignore_ascii_case(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("seed") || trimmed.eq_ignore_ascii_case("pfam_a_seed") {
            Some(Self::Seed)
        } else if trimmed.eq_ignore_ascii_case("full")
            || trimmed.eq_ignore_ascii_case("pfam_a_full")
        {
            Some(Self::Full)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::Full => "full",
        }
    }
}

const _: () = assert!(core::mem::size_of::<PfamTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PfamTier>>() == 1);

/// Flag bit in [`RawDomSidecarDirectory::flags`] indicating that 64-byte-aligned trailing
/// normalized protein-to-locus-to-sequence CSR arrays are present (`INV-PDOM-LOCUS-COALESCE-1`).
pub const PDOM_FLAG_PROTEIN_CSR: u32 = 1 << 0;

/// Strongly-typed 0-based canonical domain locus ordinal inside `.pdom` (`PVDOM23`,
/// `INV-PDOM-LOCUS-COALESCE-1`), decoupling deduplicated biological domain instances on a parent
/// protein from `1..=2` multi-tier alignment rows (`Seed`, `Full`).
#[repr(transparent)]
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct DomainLocusId(pub u32);

impl DomainLocusId {
    /// Disk sentinel (`u32::MAX`) for sequences without a mapped protein/domain locus.
    pub const UNMAPPED: Self = Self(u32::MAX);

    /// Wraps a raw `u32` locus index, returning `None` if `raw == u32::MAX` (`UNMAPPED`).
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Option<Self> {
        if raw == u32::MAX {
            None
        } else {
            Some(Self(raw))
        }
    }

    /// Raw `u32` locus ordinal (`0..num_loci`, or `u32::MAX` if `UNMAPPED`).
    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns `true` iff this locus identifier equals [`Self::UNMAPPED`].
    #[inline]
    #[must_use]
    pub const fn is_unmapped(self) -> bool {
        self.0 == u32::MAX
    }

    /// Zero-cost `usize` index conversion.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// 16-byte (`4` records per `64 B` cache line) precomputed canonical domain locus record inside
/// `.pdom` (`PVDOM23`, `INV-PDOM-LOCUS-COALESCE-1`, `INV-INGEST-OVER-STARTUP`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawCanonicalDomainLocus {
    /// Pfam `FamilyId` (`0` when unmapped).
    pub family_id: u32,
    /// Highest-priority representative `SeqId` (`Seed` > `Full` > longest span > lowest `(s, e, seq_id)`).
    pub rep_seq_id: u32,
    /// 1-based inclusive start on the parent canonical polypeptide (`0` iff un-ranged `[0, 0]`).
    pub canonical_start_1based: u16,
    /// 1-based inclusive end on the parent canonical polypeptide (`0` iff un-ranged `[0, 0]`).
    pub canonical_end_1based: u16,
    /// Bitwise OR of `tier_mask` across all coalesced member rows in this locus.
    pub combined_tier_mask: u8,
    /// Reserved zero padding (`[0; 3]`).
    pub reserved: [u8; 3],
}

const _: () = assert!(core::mem::size_of::<RawCanonicalDomainLocus>() == 16);
const _: () = assert!(core::mem::align_of::<RawCanonicalDomainLocus>() == 4);

impl RawCanonicalDomainLocus {
    /// Returns the validated 1-based [`crate::types::Span1<crate::types::Canonical>`] (`[start..=end]`),
    /// or `None` for un-ranged `[0, 0]` singleton loci.
    #[inline]
    #[must_use]
    pub const fn canonical_span(&self) -> Option<crate::types::CanonicalSpan1> {
        crate::types::Span1::from_raw_1based(self.canonical_start_1based, self.canonical_end_1based)
    }
}

/// 128-byte (`2 CPU cache lines`) internal directory header inside `dom.pdom` (`PVDOM23`)
/// immediately following [`SidecarHeader`].
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawDomSidecarDirectory {
    pub num_seqs: u32,
    pub flags: u32,
    pub domain_bounds_offset: u64,
    pub family_id_offset: u64,
    pub tier_mask_offset: u64,
    pub seed_bitmap_offset: u64,
    pub full_bitmap_offset: u64,
    pub seed_bitmap_len: u32,
    pub full_bitmap_len: u32,
    pub num_proteins: u32,
    pub num_loci: u32,
    pub seq_to_protein_id_offset: u64,
    pub seq_to_locus_id_offset: u64,
    pub protein_locus_offsets_offset: u64,
    pub loci_offset: u64,
    pub locus_seq_offsets_offset: u64,
    pub locus_seq_ids_offset: u64,
    /// 64-byte-aligned byte offset to `family_len_p10_p50: [[u16; 2]; num_families]` (`PVDOM23`).
    pub family_len_p10_p50_offset: u64,
    /// Dense family count (`0..num_families`) indexing `family_len_p10_p50`.
    pub num_families: u32,
    /// Reserved zero padding (`0`).
    pub reserved: u32,
}

const _: () = assert!(core::mem::size_of::<RawDomSidecarDirectory>() == 128);
const _: () = assert!(core::mem::align_of::<RawDomSidecarDirectory>() == 64);

/// Number of `u8` zone columns (`0..=14`: `IsoelectricPoint` through `LongestIdr`) stored as planar
/// `[u8; align_up(num_multi_clusters, 64)]` min/max arrays in `SectionKind::BiophysIndex` (`INV-ZONE-PLANAR-SOA`).
pub const BIOPHYS_ZONE_U8_COLUMN_COUNT: usize = 15;

/// 64-byte cache-line alignment boundary for planar `SoA` columns and zone arrays inside `SectionKind::BiophysIndex`.
pub const BIOPHYS_ZONES_ALIGN: usize = 64;

/// Computes the 64-byte aligned byte length of a single `[u8; count]` `SoA` biophysics or zone column.
#[inline]
#[must_use]
pub const fn aligned_soa_column_byte_len(count: usize) -> usize {
    (count + (BIOPHYS_ZONES_ALIGN - 1)) & !(BIOPHYS_ZONES_ALIGN - 1)
}

/// Computes the 64-byte aligned byte length of a `[u16; num_multi_clusters]` zone molecular-weight
/// column (`zone_min_mw` or `zone_max_mw`, `INV-ZONE-PLANAR-SOA`).
#[inline]
#[must_use]
pub const fn aligned_zone_mw_byte_len(num_multi_clusters: usize) -> usize {
    let bytes = num_multi_clusters * core::mem::size_of::<u16>();
    (bytes + (BIOPHYS_ZONES_ALIGN - 1)) & !(BIOPHYS_ZONES_ALIGN - 1)
}

/// Computes the 64-byte aligned byte offset where planar multi-member cluster zones begin inside
/// `SectionKind::BiophysIndex` (`RawSoaBiophysHeader` + `15 * pad64(num_seqs)` + `pad64(num_seqs - multi_member_seq_end)`,
/// `INV-SOA-COL13-SINGLETON`).
#[inline]
#[must_use]
pub const fn soa_biophys_zones_offset(num_seqs: usize, multi_member_seq_end: usize) -> usize {
    let num_singletons = num_seqs.saturating_sub(multi_member_seq_end);
    core::mem::size_of::<RawSoaBiophysHeader>()
        + (BIOPHYS_ZONE_U8_COLUMN_COUNT * aligned_soa_column_byte_len(num_seqs))
        + aligned_soa_column_byte_len(num_singletons)
}

/// Computes the exact byte length of the planar multi-member cluster zone tables in `SectionKind::BiophysIndex`
/// (`15` `zone_min_cols` + `15` `zone_max_cols` + `zone_min_mw` + `zone_max_mw` + `cluster_mean_res_mass_q`,
/// `INV-ZONE-PLANAR-SOA`). Returns `0` when `num_multi_clusters == 0`.
#[inline]
#[must_use]
pub const fn soa_biophys_zones_byte_len(num_multi_clusters: usize) -> usize {
    if num_multi_clusters == 0 {
        0
    } else {
        let u8_col_bytes = aligned_soa_column_byte_len(num_multi_clusters);
        let mw_col_bytes = aligned_zone_mw_byte_len(num_multi_clusters);
        ((2 * BIOPHYS_ZONE_U8_COLUMN_COUNT + 1) * u8_col_bytes) + (2 * mw_col_bytes)
    }
}

/// Computes the 64-byte aligned byte length of a `[u64; ceil(num_seqs / 64)]` terminus intactness
/// bit-plane (`0` when `num_seqs == 0`, `INV-TERMINUS-SIMD64-1`).
#[inline]
#[must_use]
pub const fn aligned_soa_bitplane_byte_len(num_seqs: usize) -> usize {
    if num_seqs == 0 {
        0
    } else {
        let num_words = num_seqs.div_ceil(64);
        aligned_soa_column_byte_len(num_words * core::mem::size_of::<u64>())
    }
}

/// Computes the 64-byte aligned byte length of `cluster_termini_zones: [u8; align64(num_multi_clusters)]`
/// (`0` when `num_multi_clusters == 0`, `INV-TERMINUS-SIMD64-1`).
#[inline]
#[must_use]
pub const fn aligned_cluster_termini_zones_byte_len(num_multi_clusters: usize) -> usize {
    if num_multi_clusters == 0 {
        0
    } else {
        aligned_soa_column_byte_len(num_multi_clusters)
    }
}

/// Computes the 64-byte aligned byte offset where `intact_n_term_bits` begins inside `SectionKind::BiophysIndex`.
#[inline]
#[must_use]
pub const fn soa_intact_n_term_bits_offset(
    num_seqs: usize,
    num_multi_clusters: usize,
    multi_member_seq_end: usize,
) -> usize {
    soa_biophys_zones_offset(num_seqs, multi_member_seq_end)
        + soa_biophys_zones_byte_len(num_multi_clusters)
}

/// Computes the 64-byte aligned byte offset where `intact_c_term_bits` begins inside `SectionKind::BiophysIndex`.
#[inline]
#[must_use]
pub const fn soa_intact_c_term_bits_offset(
    num_seqs: usize,
    num_multi_clusters: usize,
    multi_member_seq_end: usize,
) -> usize {
    soa_intact_n_term_bits_offset(num_seqs, num_multi_clusters, multi_member_seq_end)
        + aligned_soa_bitplane_byte_len(num_seqs)
}

/// Computes the 64-byte aligned byte offset where `cluster_termini_zones` begins inside `SectionKind::BiophysIndex`.
#[inline]
#[must_use]
pub const fn soa_cluster_termini_zones_offset(
    num_seqs: usize,
    num_multi_clusters: usize,
    multi_member_seq_end: usize,
) -> usize {
    soa_intact_c_term_bits_offset(num_seqs, num_multi_clusters, multi_member_seq_end)
        + aligned_soa_bitplane_byte_len(num_seqs)
}

/// 64-byte cache-line-aligned on-disk wrapper around [`crate::column_stats::VaultColumnStats`]
/// (`26,240 B = 410 * 64 B`, `INV-EXACT-INGEST-COLUMN-STATS`), persisted at the tail of
/// `SectionKind::BiophysIndex` so `VaultReader::open` and `VaultReader::column_stats` execute a
/// `0 ns` zero-copy `bytemuck::try_from_bytes` cast.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawVaultColumnStats {
    pub stats: crate::column_stats::VaultColumnStats,
    pub reserved: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<RawVaultColumnStats>() == 26_240);
const _: () = assert!(core::mem::size_of::<RawVaultColumnStats>().is_multiple_of(64));
const _: () = assert!(core::mem::align_of::<RawVaultColumnStats>() == 64);

impl Default for RawVaultColumnStats {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl RawVaultColumnStats {
    pub const EMPTY: Self = Self {
        stats: crate::column_stats::VaultColumnStats::EMPTY,
        reserved: [0; 4],
    };

    #[inline]
    #[must_use]
    pub const fn from_stats(stats: crate::column_stats::VaultColumnStats) -> Self {
        Self {
            stats,
            reserved: [0; 4],
        }
    }
}

/// Computes the 64-byte aligned byte offset where [`RawVaultColumnStats`] begins inside
/// `SectionKind::BiophysIndex` (immediately after `cluster_termini_zones`).
#[inline]
#[must_use]
pub const fn soa_biophys_column_stats_offset(
    num_seqs: usize,
    num_multi_clusters: usize,
    multi_member_seq_end: usize,
) -> usize {
    soa_cluster_termini_zones_offset(num_seqs, num_multi_clusters, multi_member_seq_end)
        + aligned_cluster_termini_zones_byte_len(num_multi_clusters)
}

/// Computes the exact byte length of `SectionKind::BiophysIndex` (`PVAULT31` / `PVSOA21`:
/// `INV-ZONE-PLANAR-SOA`, `INV-SOA-COL13-SINGLETON`, `INV-TERMINUS-SIMD64-1`, &
/// `INV-EXACT-INGEST-COLUMN-STATS`).
#[inline]
#[must_use]
pub const fn expected_soa_biophys_index_byte_len(
    num_seqs: usize,
    num_multi_clusters: usize,
    multi_member_seq_end: usize,
) -> usize {
    soa_biophys_column_stats_offset(num_seqs, num_multi_clusters, multi_member_seq_end)
        + core::mem::size_of::<RawVaultColumnStats>()
}

/// Section 6 Prefix: Compact Precalculated Per-Sequence Biophysics Record (14 bytes, `#[repr(C)]`, `align(1)`).
///
/// Stores 14 quantized/counted 1D biophysical and construct topology metrics per sequence in `SeqId` order (`0..num_seqs`).
/// Combined with `RawSeqEntry.seq_len` and `ClusterBiophysZone.mean_res_mass_q`, enables exact
/// $O(1)$ evaluation of all biophysical & topology metrics without rANS delta decompression.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSeqBiophys {
    /// Isoelectric point `round((pi - 2.0) * 20.0)` clamped to `0..=255` (`0.05` pH steps over `2.00..=14.75`).
    pub pi_q: u8,
    /// Kyte-Doolittle GRAVY `round(gravy * 25.0)` clamped to `-127..=127` with sign preservation (`0.04` steps).
    pub gravy_q: i8,
    /// Net electrostatic charge at pH 7.4 `round(charge * 2.0)` clamped to `-127..=127` with sign preservation (`0.5` steps).
    pub charge_q: i8,
    /// 1D Shannon sequence entropy `round(seq_entropy * 50.0)` clamped to `0..=255` with sign preservation (`0.02` bit steps).
    pub entropy_q: u8,
    /// Ikai (1980) Aliphatic Index `round(aliphatic_index * 0.5)` clamped to `0..=255` with sign preservation (`2.0` steps).
    pub ai_q: u8,
    /// Exact Cysteine (`C`) residue count saturating at `255`.
    pub cys: u8,
    /// Exact Proline (`P`) residue count saturating at `255`.
    pub pro: u8,
    /// Exact Tryptophan + Tyrosine (`W + Y`) residue count saturating at `255`.
    pub trp_tyr: u8,
    /// Aromatic residue (`F + W + Y`) percentage `round(aromatic_pct * 2.0)` clamped to `0..=200` with sign preservation (`0.5%` steps).
    pub aromatic_pct_q: u8,
    /// Das-Pappu fraction of charged residues (`D + E + K + R`) `round(fcr * 200.0)` clamped to `0..=200` with sign preservation (`0.005` steps).
    pub fcr_q: u8,
    /// Pace et al. (1995) specific UV280 extinction $A_{280}^{0.1\%}$ `round(a280 * 50.0)` clamped to `0..=255` with sign preservation (`0.02` steps).
    pub a280_q: u8,
    /// Peak 19-residue sliding-window Kyte-Doolittle hydropathy `round(max_hydro_19 * 25.0)` clamped to `-127..=127` with sign preservation (`0.04` steps).
    pub max_hydro_19_q: i8,
    /// Bit-packed construct topology byte (`bits 0..3`: `tm_helices` `0..=14` with `15` sentinel;
    /// `bits 4..6`: `coiled_coils` `0..=6` with `7` sentinel; `bit 7`: `has_signal_peptide`, `INV-TOPOLOGY-2B-SENTINEL-1`).
    pub topology_q: u8,
    /// Longest contiguous Wootton-Federhen `SEG` 20-residue disordered / low-complexity run length
    /// (`0..=254` exact, `255` saturation sentinel `>= 255 aa`, `INV-TOPOLOGY-2B-SENTINEL-1`).
    pub longest_idr: u8,
}

const _: () = assert!(core::mem::size_of::<RawSeqBiophys>() == 14);
const _: () = assert!(core::mem::align_of::<RawSeqBiophys>() == 1);

impl RawSeqBiophys {
    /// Returns the element-wise minimum of `self` and `other` (with component-wise bit-field minimum on `topology_q`).
    #[inline]
    #[must_use]
    pub fn min_elem(self, other: Self) -> Self {
        Self {
            pi_q: self.pi_q.min(other.pi_q),
            gravy_q: self.gravy_q.min(other.gravy_q),
            charge_q: self.charge_q.min(other.charge_q),
            entropy_q: self.entropy_q.min(other.entropy_q),
            ai_q: self.ai_q.min(other.ai_q),
            cys: self.cys.min(other.cys),
            pro: self.pro.min(other.pro),
            trp_tyr: self.trp_tyr.min(other.trp_tyr),
            aromatic_pct_q: self.aromatic_pct_q.min(other.aromatic_pct_q),
            fcr_q: self.fcr_q.min(other.fcr_q),
            a280_q: self.a280_q.min(other.a280_q),
            max_hydro_19_q: self.max_hydro_19_q.min(other.max_hydro_19_q),
            topology_q: topology_component_min(self.topology_q, other.topology_q),
            longest_idr: self.longest_idr.min(other.longest_idr),
        }
    }

    /// Returns the element-wise maximum of `self` and `other` (with component-wise bit-field maximum on `topology_q`).
    #[inline]
    #[must_use]
    pub fn max_elem(self, other: Self) -> Self {
        Self {
            pi_q: self.pi_q.max(other.pi_q),
            gravy_q: self.gravy_q.max(other.gravy_q),
            charge_q: self.charge_q.max(other.charge_q),
            entropy_q: self.entropy_q.max(other.entropy_q),
            ai_q: self.ai_q.max(other.ai_q),
            cys: self.cys.max(other.cys),
            pro: self.pro.max(other.pro),
            trp_tyr: self.trp_tyr.max(other.trp_tyr),
            aromatic_pct_q: self.aromatic_pct_q.max(other.aromatic_pct_q),
            fcr_q: self.fcr_q.max(other.fcr_q),
            a280_q: self.a280_q.max(other.a280_q),
            max_hydro_19_q: self.max_hydro_19_q.max(other.max_hydro_19_q),
            topology_q: topology_component_max(self.topology_q, other.topology_q),
            longest_idr: self.longest_idr.max(other.longest_idr),
        }
    }
}

/// In-memory Cluster `[min, max]` Biophysics Envelope (`INV-ZONE-PLANAR-SOA`).
///
/// Stores the inclusive `[min, max]` envelope across all members of a cluster for all 15 `u8`
/// columns (`0..=14`, biased `u8` for signed columns `Gravy`, `NetChargePh74`, `MaxHydropathyWindow19`,
/// and component-wise bit-field bounds for `Topology`), `min_mw_deca_da` / `max_mw_deca_da`,
/// and `mean_res_mass_q`. Serialized into planar 64-byte-aligned columns in `SectionKind::BiophysIndex`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ClusterBiophysZone {
    /// Per-column minimum across cluster members for `BiophysicsColumnId` `0..=14` (biased `u8` for signed columns).
    pub min_cols: [u8; BIOPHYS_ZONE_U8_COLUMN_COUNT],
    /// Per-column maximum across cluster members for `BiophysicsColumnId` `0..=14` (biased `u8` for signed columns).
    pub max_cols: [u8; BIOPHYS_ZONE_U8_COLUMN_COUNT],
    /// Minimum quantized molecular weight in deca-Daltons (`10 Da` units) across all cluster members.
    pub min_mw_deca_da: u16,
    /// Maximum quantized molecular weight in deca-Daltons (`10 Da` units) across all cluster members.
    pub max_mw_deca_da: u16,
    /// Quantized cluster centroid mean residue mass `round(((centroid_mw - 18.01524) / centroid_len - 57.0) * 1.95)`.
    pub mean_res_mass_q: u8,
}

/// Three-valued interval classification of a [`ClusterBiophysZone`] against a compiled biophysical predicate.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ZoneMatch {
    /// Every member in the cluster (`first_seq_id .. first_seq_id + member_count`) is guaranteed to match.
    AllMatch,
    /// Zero members in the cluster can possibly match.
    NoneMatch,
    /// The cluster's `[min, max]` envelope straddles the predicate boundary; inspect individual members.
    SomeMayMatch,
}

const _: () = assert!(core::mem::size_of::<Option<SectionKind>>() == 1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pfam_tier_two_tier_contract_and_retired_rp_rejection() {
        assert_eq!(PfamTier::Seed.bit(), 0x01);
        assert_eq!(PfamTier::Full.bit(), 0x02);
        assert_eq!(PfamTier::Seed.as_str(), "seed");
        assert_eq!(PfamTier::Full.as_str(), "full");
        assert!(PfamTier::Seed.matches_mask(0x03));
        assert!(PfamTier::Full.matches_mask(0x03));
        assert!(!PfamTier::Full.matches_mask(0x01));

        assert_eq!(
            PfamTier::from_str_ignore_ascii_case("seed"),
            Some(PfamTier::Seed)
        );
        assert_eq!(
            PfamTier::from_str_ignore_ascii_case("PFAM_A_SEED"),
            Some(PfamTier::Seed)
        );
        assert_eq!(
            PfamTier::from_str_ignore_ascii_case("full"),
            Some(PfamTier::Full)
        );
        assert_eq!(
            PfamTier::from_str_ignore_ascii_case("pfam_a_full"),
            Some(PfamTier::Full)
        );
        assert_eq!(PfamTier::from_str_ignore_ascii_case("rp15"), None);
        assert_eq!(PfamTier::from_str_ignore_ascii_case("rp35"), None);
        assert_eq!(PfamTier::from_str_ignore_ascii_case("pfam_a_rp15"), None);
        assert_eq!(PfamTier::from_str_ignore_ascii_case("pfam_a_rp35"), None);
        assert_eq!(PVDOM_SIDECAR_MAGIC, *b"PVDOM23\0");
        assert_eq!(
            SidecarKind::DomainTable.expected_magic(),
            PVDOM_SIDECAR_MAGIC
        );
    }
}
