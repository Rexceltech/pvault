//! On-Disk `.pvault` Pod Boundary Structs (`pvault_core::types::raw_pvault`).

use crate::types::ids::{CentroidPos, IdentityBucket, MemberPos, SeqId, ShardId};
use crate::types::windows::ByteExtent;
use core::ops::Range;

// Section 3.4 & Section 5: The Pod Boundary Rule (On-Disk Index Structs)
// ============================================================================

/// Identifies one of the 7 canonical sections in a pure-1D `.pvault` container.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SectionKind {
    /// Section 0: Fixed 32 KiB Header & Global rANS CDF Tables.
    Header = 0,
    /// Section 1: Cluster Directory (`[RawClusterMeta]`, 32B/entry).
    ClusterDir = 1,
    /// Section 2: Sequence Directory (`[RawSeqEntry]` + `[ClusterDeltaOffset]`, 8.25B/entry).
    SeqDir = 2,
    /// Section 3: Centroid Arena (5-bit AA + 2-bit Entropy, 7 bits/residue).
    CentroidArena = 3,
    /// Section 4: Hybrid Metadata & Inverted Bitmap Index (`MetadataIndex`).
    MetadataArena = 4,
    /// Section 5: Inverted Context-Free Open Syncmer CSR Index (`SyncmerIndex`).
    SyncmerIndex = 5,
    /// Section 6: Coalesced Cluster Delta Arena (rANS streams).
    DeltaArena = 6,
}

impl SectionKind {
    pub const COUNT: usize = 7;
    pub const ALL: [Self; 7] = [
        Self::Header,
        Self::ClusterDir,
        Self::SeqDir,
        Self::CentroidArena,
        Self::MetadataArena,
        Self::SyncmerIndex,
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
    pub reserved: [u8; 8],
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

/// Section 1: Cluster Directory Entry (32 bytes, 2 per 64B CPU cache line).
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
    pub const fn centroid_len(&self) -> CentroidPos {
        CentroidPos(self.centroid_len)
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

/// Closed Algebraic Data Type representing a sequence's storage role inside its owning cluster.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClusterMemberRole {
    /// The cluster medoid/centroid (`seq_id.get() == cluster.first_seq_id`), whose sequence is stored in Section 3.
    Centroid,
    /// A non-centroid member whose rANS delta record occupies `offset..offset + byte_len` within the cluster's Section 5 delta block.
    DeltaRecord {
        offset: ClusterDeltaOffset,
        byte_len: u16,
    },
}

impl ClusterMemberRole {
    /// Slices this member's rANS record from the cluster's `block_bytes` (`None` if `Centroid` or out of bounds).
    #[inline]
    #[must_use]
    pub fn slice_from_block(self, block_bytes: &[u8]) -> Option<&[u8]> {
        match self {
            Self::Centroid => None,
            Self::DeltaRecord { offset, byte_len } => {
                let start = offset.as_usize();
                let end = start.checked_add(usize::from(byte_len))?;
                block_bytes.get(start..end)
            }
        }
    }
}

/// Computes the 4-byte aligned byte length of the `[RawSeqEntry; num_seqs]` prefix in Section 2.
#[inline]
#[must_use]
pub const fn aligned_seq_entries_byte_len(num_seqs: usize) -> usize {
    let entries_bytes = num_seqs * core::mem::size_of::<RawSeqEntry>();
    (entries_bytes + 3) & !3
}

/// Computes the exact byte length of Section 2 (`pad4([RawSeqEntry; num_seqs])` followed by
/// `[ClusterDeltaOffset; num_seqs.div_ceil(16)]`).
#[inline]
#[must_use]
pub const fn expected_seq_dir_byte_len(num_seqs: usize) -> usize {
    let entries_bytes = aligned_seq_entries_byte_len(num_seqs);
    let checkpoints_bytes =
        num_seqs.div_ceil(SEQ_CHECKPOINT_STRIDE) * core::mem::size_of::<ClusterDeltaOffset>();
    entries_bytes + checkpoints_bytes
}

/// Section 2: Compact Sequence Directory Entry (6 bytes, `#[repr(C)]`, `align(2)`).
///
/// Paired with a 1-per-16-sequence `ClusterDeltaOffset` checkpoint array at the tail of Section 2
/// so any sequence's intra-cluster byte offset is resolved in at most 15 `u16` additions (`< 4 ns`).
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
    pub const fn seq_len(&self) -> MemberPos {
        MemberPos(self.seq_len)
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

const _: () = assert!(core::mem::size_of::<Option<SectionKind>>() == 1);
