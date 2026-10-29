//! On-Disk `.pvault` Pod Boundary Structs (`pvault_core::types::raw_pvault`).

use crate::types::ids::{CentroidPos, IdentityBucket, MemberPos, SeqId, ShardId};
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

/// 8-byte magic identifier for `TerminalSignatureSubArena` inside `SectionKind::SyncmerIndex` (`"PVTERM20"`).
pub const PVTERM_MAGIC: [u8; 8] = *b"PVTERM20";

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
    /// 64-byte aligned offset to the `TerminalSignatureSubArena` (`RawTerminalArenaHeader`) inside `SectionKind::SyncmerIndex`.
    pub terminal_arena_offset: u64,
}

const _: () = assert!(core::mem::size_of::<RawSyncmerIndexHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawSyncmerIndexHeader>() == 8);

/// Fixed 64-byte (`1 CPU cache line`) header at the start of `TerminalSignatureSubArena`
/// inside `SectionKind::SyncmerIndex` (`INV-MOTIF-TERMINAL-INDEX-5`).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawTerminalArenaHeader {
    pub magic: [u8; 8],
    pub num_buckets: u32,
    pub flags: u32,
    pub offsets_byte_offset: u64,
    pub postings_byte_offset: u64,
    pub postings_byte_len: u64,
    pub reserved: [u8; 24],
}

const _: () = assert!(core::mem::size_of::<RawTerminalArenaHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawTerminalArenaHeader>() == 8);

/// Bucket key (`0..800`) into the 800-bucket `TerminalSignatureSubArena` (`INV-MOTIF-TERMINAL-INDEX-5`):
/// - `0..400`: exact N-terminal canonical dimer `(aa0, aa1)` (`aa0 * 20 + aa1`)
/// - `400..800`: exact C-terminal canonical dimer `(aa_{L-2}, aa_{L-1})` (`400 + penult * 20 + last`)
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
pub struct TerminalSignatureKey(pub u16);

impl TerminalSignatureKey {
    pub const N_TERM_BUCKETS: usize = 400;
    pub const C_TERM_BUCKETS: usize = 400;
    pub const SPACE: usize = Self::N_TERM_BUCKETS + Self::C_TERM_BUCKETS;

    #[inline]
    #[must_use]
    pub const fn n_term(aa0: u8, aa1: u8) -> Option<Self> {
        if aa0 < 26 && aa1 < 26 {
            let b0 = if aa0 < 20 { aa0 } else { 19 };
            let b1 = if aa1 < 20 { aa1 } else { 19 };
            Some(Self((b0 as u16) * 20 + (b1 as u16)))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn c_term(penult: u8, last: u8) -> Option<Self> {
        if penult < 26 && last < 26 {
            let b0 = if penult < 20 { penult } else { 19 };
            let b1 = if last < 20 { last } else { 19 };
            Some(Self(400 + (b0 as u16) * 20 + (b1 as u16)))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(raw: u16) -> Option<Self> {
        if (raw as usize) < Self::SPACE {
            Some(Self(raw))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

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

/// 16-zone proportional centroid coordinate edit bitmask (`2 bytes`, `#[repr(transparent)]`, `Pod`, `Zeroable`).
///
/// Bit `z` (`0..16`) is `1` if and only if a non-centroid member has at least one substitution,
/// deletion, insertion, or unaligned N/C-terminal overhang touching proportional centroid zone
/// `z = ((col * 16) / centroid_len.max(1)).min(15)` (`INV-MOTIF-EDIT-ZONE-6`).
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
pub struct EditZoneMask(pub u16);

const _: () = assert!(core::mem::size_of::<EditZoneMask>() == 2);
const _: () = assert!(core::mem::align_of::<EditZoneMask>() == 2);

impl EditZoneMask {
    pub const NONE: Self = Self(0);
    pub const UNMODIFIED: Self = Self(0);
    pub const ALL: Self = Self(u16::MAX);

    #[inline]
    #[must_use]
    pub const fn is_unmodified(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Maps a 0-based centroid column `col` in `0..centroid_len` to proportional zone `0..=15`.
    #[inline]
    #[must_use]
    pub const fn zone_for_col(col: usize, centroid_len: usize) -> u8 {
        let denom = if centroid_len == 0 { 1 } else { centroid_len };
        let z = (col * 16) / denom;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "z clamped to <= 15 fits in u8"
        )]
        let z_u8 = (if z > 15 { 15 } else { z }) as u8;
        z_u8
    }

    /// Returns the `EditZoneMask` spanning 0-based inclusive centroid columns `start_col..=end_col_inclusive`.
    #[inline]
    #[must_use]
    pub const fn from_col_span(
        start_col: usize,
        end_col_inclusive: usize,
        centroid_len: usize,
    ) -> Self {
        if start_col > end_col_inclusive || centroid_len == 0 {
            return Self::NONE;
        }
        let z0 = Self::zone_for_col(start_col, centroid_len);
        let z1 = Self::zone_for_col(end_col_inclusive, centroid_len);
        let width = (z1 - z0) + 1;
        let mask = if width >= 16 {
            u16::MAX
        } else {
            ((1u16 << width) - 1) << z0
        };
        Self(mask)
    }

    /// Computes the exact `EditZoneMask` for `(start_pos, ops)` relative to
    /// a centroid of length `centroid_len` (`INV-MOTIF-EDIT-ZONE-6`).
    #[inline]
    #[must_use]
    pub fn from_delta_ops(
        start_pos: CentroidPos,
        ops: &[crate::types::windows::DeltaOp],
        centroid_len: usize,
    ) -> Self {
        use crate::types::windows::DeltaOp;
        if centroid_len == 0 {
            return Self::NONE;
        }
        let mut mask = Self::NONE;
        let mut c_pos = usize::from(start_pos.0);
        if c_pos > 0 {
            mask = mask.union(Self::from_col_span(
                0,
                (c_pos - 1).min(centroid_len - 1),
                centroid_len,
            ));
        }
        for op in ops {
            match op {
                DeltaOp::Match { len } => {
                    c_pos += usize::from(len.get());
                }
                DeltaOp::Substitute { ranks } => {
                    let n = ranks.len();
                    if n > 0 {
                        mask = mask.union(Self::from_col_span(
                            c_pos,
                            (c_pos + n - 1).min(centroid_len - 1),
                            centroid_len,
                        ));
                        c_pos += n;
                    }
                }
                DeltaOp::Delete { len } => {
                    let n = usize::from(len.get());
                    mask = mask.union(Self::from_col_span(
                        c_pos,
                        (c_pos + n - 1).min(centroid_len - 1),
                        centroid_len,
                    ));
                    c_pos += n;
                }
                DeltaOp::Insert { residues } => {
                    if !residues.is_empty() {
                        let left_col = c_pos.saturating_sub(1).min(centroid_len - 1);
                        let right_col = c_pos.min(centroid_len - 1);
                        mask = mask.union(Self::from_col_span(left_col, right_col, centroid_len));
                    }
                }
            }
        }
        if c_pos < centroid_len {
            mask = mask.union(Self::from_col_span(c_pos, centroid_len - 1, centroid_len));
        }
        mask
    }

    /// Computes the exact `EditZoneMask` for a member's [`crate::types::SequenceDelta`] relative to
    /// a centroid of length `centroid_len` (`INV-MOTIF-EDIT-ZONE-6`).
    #[inline]
    #[must_use]
    pub fn from_sequence_delta(
        delta: &crate::types::windows::SequenceDelta,
        centroid_len: usize,
    ) -> Self {
        Self::from_delta_ops(delta.start_pos, &delta.ops, centroid_len)
    }
}

/// Computes the 64-byte aligned byte length of the `[u16; num_seqs]` sequence length array in Section 2 (`PVAULT20`).
#[inline]
#[must_use]
pub const fn aligned_seq_lens_byte_len(num_seqs: usize) -> usize {
    let bytes = num_seqs * core::mem::size_of::<u16>();
    (bytes + 63) & !63
}

/// Computes the 64-byte aligned byte length of the `[RawMemberDeltaEntry; num_non_centroids]` array in Section 2 (`PVAULT20`).
#[inline]
#[must_use]
pub const fn aligned_member_deltas_byte_len(num_non_centroids: usize) -> usize {
    let bytes = num_non_centroids * core::mem::size_of::<RawMemberDeltaEntry>();
    (bytes + 63) & !63
}

/// Computes the 64-byte aligned byte length of the `[ClusterDeltaOffset; num_non_centroids.div_ceil(16)]` array in Section 2 (`PVAULT20`).
#[inline]
#[must_use]
pub const fn aligned_seq_checkpoints_byte_len(num_non_centroids: usize) -> usize {
    let bytes = num_non_centroids.div_ceil(SEQ_CHECKPOINT_STRIDE)
        * core::mem::size_of::<ClusterDeltaOffset>();
    (bytes + 63) & !63
}

/// Computes the 64-byte aligned byte length of the `[EditZoneMask; num_non_centroids]` array in Section 2 (`PVAULT20`).
#[inline]
#[must_use]
pub const fn aligned_member_edit_zones_byte_len(num_non_centroids: usize) -> usize {
    let bytes = num_non_centroids * core::mem::size_of::<EditZoneMask>();
    (bytes + 63) & !63
}

/// Computes the 64-byte aligned byte length of the `[EditZoneMask; num_multi_clusters]` cluster union array in Section 2 (`PVAULT20`).
#[inline]
#[must_use]
pub const fn aligned_cluster_edit_zone_unions_byte_len(num_multi_clusters: usize) -> usize {
    let bytes = num_multi_clusters * core::mem::size_of::<EditZoneMask>();
    (bytes + 63) & !63
}

/// Computes the exact byte length of Section 2 (`PVAULT20`:
/// `pad64([u16; num_seqs])` + `pad64([RawMemberDeltaEntry; num_non_centroids])` +
/// `pad64([ClusterDeltaOffset; num_non_centroids.div_ceil(16)])` +
/// `pad64([EditZoneMask; num_non_centroids])` +
/// `[EditZoneMask; num_multi_clusters]`).
#[inline]
#[must_use]
pub const fn expected_seq_dir_v2_byte_len(
    num_seqs: usize,
    num_non_centroids: usize,
    num_multi_clusters: usize,
) -> usize {
    if num_seqs == 0 {
        0
    } else {
        aligned_seq_lens_byte_len(num_seqs)
            + aligned_member_deltas_byte_len(num_non_centroids)
            + aligned_seq_checkpoints_byte_len(num_non_centroids)
            + aligned_member_edit_zones_byte_len(num_non_centroids)
            + num_multi_clusters * core::mem::size_of::<EditZoneMask>()
    }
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

/// Phase 2 (`PVAULT20`): Compact Non-Centroid Member Delta Directory Entry (`4 bytes`, `#[repr(C)]`, `align(2)`).
///
/// Stored only for non-centroid members in multi-member clusters (`Range A: 0..multi_member_seq_end`),
/// while `seq_len: [u16; num_seqs]` is stored as a contiguous array for all `0..num_seqs` (`INV-P2-SINGLETON-SPLIT`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawMemberDeltaEntry {
    /// Byte length of this member's rANS record (`> 0` for non-centroids).
    pub local_delta_len: u16,
    /// Quantized `0..=100` percentage sequence identity to the cluster centroid.
    pub pct_id_to_centroid: u8,
    /// Quantized `0..=100` coverage of the cluster centroid.
    pub cov_to_centroid: u8,
}

const _: () = assert!(core::mem::size_of::<RawMemberDeltaEntry>() == 4);
const _: () = assert!(core::mem::align_of::<RawMemberDeltaEntry>() == 2);

impl RawMemberDeltaEntry {
    #[inline]
    #[must_use]
    pub const fn from_seq_entry(entry: RawSeqEntry) -> Self {
        Self {
            local_delta_len: entry.local_delta_len,
            pct_id_to_centroid: entry.pct_id_to_centroid,
            cov_to_centroid: entry.cov_to_centroid,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_seq_entry(self, seq_len: u16) -> RawSeqEntry {
        RawSeqEntry {
            local_delta_len: self.local_delta_len,
            seq_len,
            pct_id_to_centroid: self.pct_id_to_centroid,
            cov_to_centroid: self.cov_to_centroid,
        }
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
    /// `dom.pdom`: Domain boundaries, Pfam family IDs, and tier bitmaps (`PVDOM20\0`).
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
            Self::DomainTable => *b"PVDOM20\0",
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
    /// 8-byte sidecar magic (`PVMSA20\0`, `PVMSAPK2`, `PVDOM20\0`, `PVDESC20`, `PVP3DJN1`).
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

/// Identifies one of the 14 `1 B/seq` Structure-of-Arrays (`SoA`) biophysical columns in `PVAULT20` (`INV-P2-SOA-SIMD`).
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
    MeanResidueMass = 13,
}

impl BiophysicsColumnId {
    pub const COUNT: usize = 14;
    pub const ALL: [Self; 14] = [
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

/// 8-byte magic identifier for the Phase 2 `SoA` Biophysics Directory (`"PVSOA20\0"`).
pub const PVSOA_BIOPHYS_MAGIC: [u8; 8] = *b"PVSOA20\0";

/// 8-byte magic identifier for the Phase 2 Domain/Tier Sidecar (`"PVDOM20\0"`).
pub const PVDOM_SIDECAR_MAGIC: [u8; 8] = *b"PVDOM20\0";

/// Number of `1 B/seq` planar columns in `SoaBiophysView` (`14`).
pub const BIOPHYS_SOA_COLUMN_COUNT: usize = BiophysicsColumnId::COUNT;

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

/// 256-byte (`4 CPU cache lines`) header at the start of `SectionKind::BiophysIndex` in `PVAULT20`.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSoaBiophysHeader {
    pub magic: [u8; 8],
    pub num_seqs: u64,
    pub num_multi_clusters: u64,
    pub zones_offset: u64,
    pub columns: [RawBiophysColumnDesc; BiophysicsColumnId::COUNT],
}

const _: () = assert!(core::mem::size_of::<RawSoaBiophysHeader>() == 256);
const _: () = assert!(core::mem::align_of::<RawSoaBiophysHeader>() == 64);

/// Pfam Representative Proteome / Seed tier bitmask flags stored in `dom.pdom` (`INV-P2-PFAM-TIERS`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PfamTier {
    /// Curated `Pfam-A.seed` representative alignment (`bit 0 = 0x01`).
    Seed = 1,
    /// `Pfam-A.rp15` (15% co-membership threshold, `bit 1 = 0x02`).
    Rp15 = 2,
    /// `Pfam-A.rp35` (35% co-membership threshold, `bit 2 = 0x04`).
    Rp35 = 4,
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
        } else if trimmed.eq_ignore_ascii_case("rp15")
            || trimmed.eq_ignore_ascii_case("pfam_a_rp15")
        {
            Some(Self::Rp15)
        } else if trimmed.eq_ignore_ascii_case("rp35")
            || trimmed.eq_ignore_ascii_case("pfam_a_rp35")
        {
            Some(Self::Rp35)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Seed => "seed",
            Self::Rp15 => "rp15",
            Self::Rp35 => "rp35",
        }
    }
}

/// 128-byte (`2 CPU cache lines`) internal directory header inside `dom.pdom` immediately following [`SidecarHeader`].
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawDomSidecarDirectory {
    pub num_seqs: u32,
    pub flags: u32,
    pub domain_bounds_offset: u64,
    pub family_id_offset: u64,
    pub tier_mask_offset: u64,
    pub seed_bitmap_offset: u64,
    pub rp15_bitmap_offset: u64,
    pub rp35_bitmap_offset: u64,
    pub seed_bitmap_len: u32,
    pub rp15_bitmap_len: u32,
    pub rp35_bitmap_len: u32,
    pub reserved: [u32; 15],
}

const _: () = assert!(core::mem::size_of::<RawDomSidecarDirectory>() == 128);
const _: () = assert!(core::mem::align_of::<RawDomSidecarDirectory>() == 64);

/// Computes the 64-byte aligned byte length of a single `[u8; num_seqs]` `SoA` biophysics column.
#[inline]
#[must_use]
pub const fn aligned_soa_column_byte_len(num_seqs: usize) -> usize {
    (num_seqs + (BIOPHYS_ZONES_ALIGN - 1)) & !(BIOPHYS_ZONES_ALIGN - 1)
}

/// Computes the exact byte length of the Phase 2 `SectionKind::BiophysIndex` (`RawSoaBiophysHeader`
/// + `14 * pad64(num_seqs)` + `num_multi_clusters * 32B`).
#[inline]
#[must_use]
pub const fn expected_soa_biophys_index_byte_len(
    num_seqs: usize,
    num_multi_clusters: usize,
) -> usize {
    let col_bytes = aligned_soa_column_byte_len(num_seqs);
    let zones_bytes = num_multi_clusters * core::mem::size_of::<RawClusterBiophysZone>();
    core::mem::size_of::<RawSoaBiophysHeader>()
        + (BiophysicsColumnId::COUNT * col_bytes)
        + zones_bytes
}

/// 64-byte cache-line alignment boundary between `[RawSeqBiophys; num_seqs]` and
/// `[RawClusterBiophysZone; num_clusters]` inside `SectionKind::BiophysIndex`.
pub const BIOPHYS_ZONES_ALIGN: usize = 64;

/// Computes the 64-byte aligned byte offset where `[RawClusterBiophysZone; num_clusters]` starts
/// inside `SectionKind::BiophysIndex`.
#[inline]
#[must_use]
pub const fn aligned_seq_biophys_byte_len(num_seqs: usize) -> usize {
    let entries_bytes = num_seqs * core::mem::size_of::<RawSeqBiophys>();
    (entries_bytes + (BIOPHYS_ZONES_ALIGN - 1)) & !(BIOPHYS_ZONES_ALIGN - 1)
}

/// Computes the exact byte length of Section 6 (`pad64([RawSeqBiophys; num_seqs])` followed by
/// `[RawClusterBiophysZone; num_clusters]`).
#[inline]
#[must_use]
pub const fn expected_biophys_index_byte_len(num_seqs: usize, num_clusters: usize) -> usize {
    let members_padded = aligned_seq_biophys_byte_len(num_seqs);
    let zones_bytes = num_clusters * core::mem::size_of::<RawClusterBiophysZone>();
    members_padded + zones_bytes
}

/// Section 6 Prefix: Compact Precalculated Per-Sequence Biophysics Record (12 bytes, `#[repr(C)]`, `align(1)`).
///
/// Stores 12 quantized/counted 1D biophysical metrics per sequence in `SeqId` order (`0..num_seqs`).
/// Combined with `RawSeqEntry.seq_len` and `RawClusterBiophysZone.mean_res_mass_q`, enables exact
/// $O(1)$ evaluation of all 14 biophysical metrics without rANS delta decompression.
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
}

const _: () = assert!(core::mem::size_of::<RawSeqBiophys>() == 12);
const _: () = assert!(core::mem::align_of::<RawSeqBiophys>() == 1);

impl RawSeqBiophys {
    /// Returns the element-wise minimum of `self` and `other`.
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
        }
    }

    /// Returns the element-wise maximum of `self` and `other`.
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
        }
    }
}

/// Section 6 Tail: Cluster `[min, max]` Biophysics Zone Map Entry (32 bytes, 2 per 64B CPU cache line).
///
/// Stores the exact inclusive `[min, max]` envelope across all members of a cluster for all 14
/// quantized biophysical metrics (`INV-BIOPHYS-POD-LAYOUT`).
#[repr(C, align(4))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawClusterBiophysZone {
    /// Element-wise minimum `RawSeqBiophys` across all members of this cluster.
    pub min: RawSeqBiophys,
    /// Element-wise maximum `RawSeqBiophys` across all members of this cluster.
    pub max: RawSeqBiophys,
    /// Minimum quantized molecular weight in deca-Daltons (`10 Da` units) across all cluster members.
    pub min_mw_deca_da: u16,
    /// Maximum quantized molecular weight in deca-Daltons (`10 Da` units) across all cluster members.
    pub max_mw_deca_da: u16,
    /// Minimum quantized Cysteine percentage (`0.5%` steps, `0..=200`) across all cluster members.
    pub min_cys_pct_q: u8,
    /// Maximum quantized Cysteine percentage (`0.5%` steps, `0..=200`) across all cluster members.
    pub max_cys_pct_q: u8,
    /// Quantized cluster centroid mean residue mass `round(((centroid_mw - 18.01524) / centroid_len - 57.0) * 1.95)`.
    pub mean_res_mass_q: u8,
    /// Reserved alignment padding (must be `0`).
    pub reserved: u8,
}

const _: () = assert!(core::mem::size_of::<RawClusterBiophysZone>() == 32);
const _: () = assert!(core::mem::align_of::<RawClusterBiophysZone>() == 4);

/// Three-valued interval classification of a [`RawClusterBiophysZone`] against a compiled biophysical predicate.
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
