//! Viewport Windows, Sequence Deltas & Byte Extents (`pvault_core::types::windows`).

use crate::types::alphabet::{Residue, SubRank};
use crate::types::ids::{CentroidPos, Percentage, QueryPos, ShardId};
use core::num::NonZeroU16;
use core::ops::Range;

/// Validated inclusive percentage interval `[min..=max]` where `0 <= min <= max <= 100`
/// (`size_of::<Option<PercentageRange>>() == 2` via `Percentage`'s niche).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct PercentageRange {
    min: Percentage,
    max: Percentage,
}

impl PercentageRange {
    pub const ALL: Self = Self {
        min: Percentage::ZERO,
        max: Percentage::FULL,
    };

    #[inline]
    #[must_use]
    pub const fn new(min: Percentage, max: Percentage) -> Option<Self> {
        if min.get() <= max.get() {
            Some(Self { min, max })
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn min(self) -> Percentage {
        self.min
    }

    #[inline]
    #[must_use]
    pub const fn max(self) -> Percentage {
        self.max
    }

    #[inline]
    #[must_use]
    pub const fn contains_raw(self, val: u8) -> bool {
        val >= self.min.get() && val <= self.max.get()
    }

    #[inline]
    #[must_use]
    pub const fn is_unconstrained(self) -> bool {
        self.min.get() == 0 && self.max.get() == 100
    }
}

impl Default for PercentageRange {
    #[inline]
    fn default() -> Self {
        Self::ALL
    }
}

/// Non-empty horizontal centroid column window `[start..start + count)`
/// (`size_of::<Option<ColumnWindow>>() == 4` via `NonZeroU16`'s niche).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct ColumnWindow {
    pub start: CentroidPos,
    pub count: NonZeroU16,
}

impl ColumnWindow {
    #[inline]
    #[must_use]
    pub const fn new(start: CentroidPos, count: NonZeroU16) -> Self {
        Self { start, count }
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(start: CentroidPos, count: u16) -> Option<Self> {
        match NonZeroU16::new(count) {
            Some(nz) => Some(Self { start, count: nz }),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn clamp_to_centroid(self, centroid_len: usize) -> Range<usize> {
        let s = (self.start.0 as usize).min(centroid_len);
        let e = s
            .saturating_add(self.count.get() as usize)
            .min(centroid_len);
        s..e
    }

    #[inline]
    #[must_use]
    pub const fn end_exclusive(self) -> u16 {
        self.start.0.saturating_add(self.count.get())
    }
}

/// Non-empty vertical MSA viewport window `[offset..offset + limit)`
/// (`size_of::<Option<RowWindow>>() == 8` via `NonZeroU16`'s niche).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct RowWindow {
    pub offset: u32,
    pub limit: NonZeroU16,
}

impl RowWindow {
    pub const DEFAULT_60: Self = Self {
        offset: 0,
        limit: match NonZeroU16::new(60) {
            Some(v) => v,
            None => unreachable!(),
        },
    };

    #[inline]
    #[must_use]
    pub const fn new(offset: u32, limit: NonZeroU16) -> Self {
        Self { offset, limit }
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(offset: u32, limit: u16) -> Option<Self> {
        match NonZeroU16::new(limit) {
            Some(nz) => Some(Self { offset, limit: nz }),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn end_offset(self) -> u32 {
        self.offset.saturating_add(self.limit.get() as u32)
    }
}

impl Default for RowWindow {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT_60
    }
}

/// Algebraic Data Type describing how an engineered construct (`Q`) diverges from a conserved clade column
/// (`size_of::<ConstructDefect>() == 4`, `size_of::<Option<ConstructDefect>>() == 4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConstructDefect {
    /// Construct substituted `actual` at `query_pos` where the clade is conserved for a different residue.
    Substituted {
        query_pos: QueryPos,
        actual: Residue,
    },
    /// Construct deleted (gapped out) the conserved centroid column at `junction_query_pos`
    /// (`QueryPos(u16::MAX)` sentinel only when unattributed).
    Deleted { junction_query_pos: QueryPos },
}

impl ConstructDefect {
    /// Unattributed deletion sentinel (`QueryPos(u16::MAX)`).
    pub const DELETED_UNATTRIBUTED: Self = Self::Deleted {
        junction_query_pos: QueryPos(u16::MAX),
    };
}

/// Ranked `(Residue, count)` entry for sequence logo stacks (`size_of::<Option<LogoResidueCount>>() == 8`
/// via `Residue`'s 230 memory niches).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct LogoResidueCount {
    pub residue: Residue,
    pub count: u32,
}

const _: () = assert!(core::mem::size_of::<Option<PercentageRange>>() == 2);
const _: () = assert!(core::mem::size_of::<Option<ColumnWindow>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<RowWindow>>() == 8);
const _: () = assert!(core::mem::size_of::<ConstructDefect>() == 4);
const _: () = assert!(core::mem::size_of::<Option<ConstructDefect>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<LogoResidueCount>>() == 8);

/// Algebraic Data Type for sequence delta operations relative to a reference (Centroid or Query).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeltaOp {
    Match { len: NonZeroU16 },
    Substitute { ranks: Vec<SubRank> },
    Insert { residues: Vec<Residue> },
    Delete { len: NonZeroU16 },
}

/// Complete delta record transforming a reference sequence into a target sequence.
/// `start_pos` indicates the starting 0-based position on the reference (Centroid);
/// any prefix `0..start_pos` is implicitly deleted (unaligned N-terminal overhang of reference),
/// or can be explicitly represented via `DeltaOp::Delete`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceDelta {
    pub start_pos: CentroidPos,
    pub ops: Vec<DeltaOp>,
}

/// Describes a contiguous byte range in either a monolithic file (`ShardId=0`) or an S3 pack shard.
/// Ordered `(offset, len, shard, pad)` so `size_of::<ByteExtent>() == 16` (4 per 64B cache line)
/// and `size_of::<Option<ByteExtent>>() == 16` via `ShardId(NonMaxU16)`'s niche.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ByteExtent {
    pub offset: u64,
    pub len: u32,
    pub shard: ShardId,
    pub pad: u16,
}

const _: () = assert!(core::mem::size_of::<ByteExtent>() == 16);
const _: () = assert!(core::mem::size_of::<Option<ByteExtent>>() == 16);

impl ByteExtent {
    #[inline]
    #[must_use]
    pub const fn new(shard: ShardId, offset: u64, len: u32) -> Self {
        Self {
            offset,
            len,
            shard,
            pad: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn range(&self) -> Range<u64> {
        self.offset..(self.offset + self.len as u64)
    }
}
