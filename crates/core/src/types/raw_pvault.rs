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
