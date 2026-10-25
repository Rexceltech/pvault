//! Orthogonal `.p3d` Structural Vault & Cross-Table Join Types (`pvault_core::types::raw_p3d`).

use crate::types::alphabet::Residue;
use crate::types::ids::{ConfId, MemberPos, SeqId, ShardId, StructureSource};
use crate::types::raw_pvault::SectionKind;
use crate::types::windows::ByteExtent;
use core::num::{NonZeroU16, NonZeroU64};
use core::ops::Range;
use nonmax::NonMaxU32;
use serde::{Deserialize, Serialize};

// Orthogonal 3D Structural Vault (`.p3d`) & Cross-Table Biological Identity Join Types
// ============================================================================

/// Niche-optimized 64-bit content-addressed biological sequence join key (`size_of::<Option<SeqHash64>>() == 8`).
///
/// Computed in a single deterministic streaming pass (`FNV-1a` + `SplitMix64` avalanche) over canonical
/// ungapped `&[Residue]`, folding a raw `0` output to `1` so `NonZeroU64` is always inhabited.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SeqHash64(pub NonZeroU64);

impl SeqHash64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    #[must_use]
    pub const fn from_raw(val: u64) -> Option<Self> {
        match NonZeroU64::new(val) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }

    /// Computes a deterministic 64-bit content-addressed hash over a canonical ungapped `Residue` slice.
    #[inline]
    #[must_use]
    pub const fn compute(residues: &[Residue]) -> Self {
        let mut h = Self::FNV_OFFSET_BASIS ^ (residues.len() as u64);
        let mut i = 0usize;
        while i < residues.len() {
            h ^= residues[i].as_u8() as u64;
            h = h.wrapping_mul(Self::FNV_PRIME);
            i += 1;
        }
        // Final SplitMix64-style bijective avalanche
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        let non_zero = if h == 0 { 1 } else { h };
        match NonZeroU64::new(non_zero) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }
}

/// Validated non-empty residue coordinate span `[start..start + len)` (`size_of::<Option<ResidueSpan>>() == 4`).
///
/// Exploits `NonZeroU16`'s memory niche so zero-length spans are unrepresentable at compile time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ResidueSpan {
    pub start: MemberPos,
    pub len: NonZeroU16,
}

impl ResidueSpan {
    #[inline]
    #[must_use]
    pub const fn new(start: MemberPos, len: NonZeroU16) -> Self {
        Self { start, len }
    }

    #[inline]
    #[must_use]
    pub const fn from_raw(start: u16, len: u16) -> Option<Self> {
        match NonZeroU16::new(len) {
            Some(nz) => Some(Self {
                start: MemberPos(start),
                len: nz,
            }),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn full_sequence(seq_len: u16) -> Option<Self> {
        Self::from_raw(0, seq_len)
    }

    #[inline]
    #[must_use]
    pub const fn end_exclusive(self) -> u16 {
        self.start.0.saturating_add(self.len.get())
    }

    #[inline]
    #[must_use]
    pub const fn start_1based(self) -> u16 {
        self.start.0.saturating_add(1)
    }

    #[inline]
    #[must_use]
    pub const fn end_1based(self) -> u16 {
        self.end_exclusive()
    }

    #[inline]
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        self.start.0 < other.end_exclusive() && other.start.0 < self.end_exclusive()
    }
}

/// Crystallographic or cryo-EM experimental resolution in hundredths of an Angstrom (`1..=65,535`,
/// e.g. `185` = `1.85 Å`), backed by `NonZeroU16` (`size_of::<Option<ExperimentalResolution>>() == 2`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExperimentalResolution(pub NonZeroU16);

impl ExperimentalResolution {
    #[inline]
    #[must_use]
    pub const fn from_hundredths(hundredths: u16) -> Option<Self> {
        match NonZeroU16::new(hundredths) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Resolution in Angstroms scaled by 100 and clamped to 1..=u16::MAX fits in u16"
    )]
    pub fn from_angstroms(ang: f32) -> Option<Self> {
        if !ang.is_finite() || ang <= 0.0 {
            return None;
        }
        let hundredths = (ang * 100.0).round().clamp(1.0, f32::from(u16::MAX)) as u16;
        Self::from_hundredths(hundredths)
    }

    #[inline]
    #[must_use]
    pub const fn hundredths(self) -> u16 {
        self.0.get()
    }

    #[inline]
    #[must_use]
    pub fn angstroms(self) -> f32 {
        f32::from(self.0.get()) * 0.01
    }
}

/// Strongly-typed 0-based chain ordinal inside a `.p3d` Structural Vault (`size_of::<Option<P3dChainId>>() == 4`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct P3dChainId(pub NonMaxU32);

impl P3dChainId {
    #[inline]
    #[must_use]
    pub const fn new(val: u32) -> Option<Self> {
        match NonMaxU32::new(val) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Closed Algebraic Data Type modeling the state hierarchy of a 3D conformation inside `.p3d`
/// without exposing magic `u32::MAX` sentinels in domain code.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConformationStateRole {
    /// Reference conformation (`State 0`, `AnchoredTorsionFrame`) covering `residue_len` residues.
    ReferenceState0 { residue_len: NonZeroU16 },
    /// Sparse conformational variant (`States 1..M`, rANS `ConformationDelta`) relative to `parent_conf_id`.
    DeltaVariant {
        parent_conf_id: ConfId,
        condition_dict_id: u16,
    },
}

/// Identifies one of the 6 canonical sections in an orthogonal `.p3d` Structural Vault.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum P3dSectionKind {
    /// Section 0: Fixed 32 KiB `.p3d` Header & Global rANS Torsion CDF Tables.
    Header = 0,
    /// Section 1: Sorted Chain Join Directory (`[RawP3dChainEntry]`, 32B/entry).
    ChainJoinDir = 1,
    /// Section 2: 3D Conformation Directory (`[RawConformationEntry]`, 32B/entry).
    ConformationDir = 2,
    /// Section 3: 64-byte-aligned 5-bit `State3Di` Structural Alphabet Arena.
    State3DiArena = 3,
    /// Section 4: Hybrid Chain Metadata & Inverted Bitmap Index (`MetadataIndex`).
    ChainMetadataArena = 4,
    /// Section 5: 3D Conformation Frame Arena (`AnchoredTorsionFrame` State 0 + rANS `ConformationDelta`).
    ConformationArena = 5,
}

impl P3dSectionKind {
    pub const COUNT: usize = 6;
    pub const ALL: [Self; 6] = [
        Self::Header,
        Self::ChainJoinDir,
        Self::ConformationDir,
        Self::State3DiArena,
        Self::ChainMetadataArena,
        Self::ConformationArena,
    ];

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Header => "Header",
            Self::ChainJoinDir => "ChainJoinDir",
            Self::ConformationDir => "ConformationDir",
            Self::State3DiArena => "State3DiArena",
            Self::ChainMetadataArena => "ChainMetadataArena",
            Self::ConformationArena => "ConformationArena",
        }
    }
}

/// `.p3d` Section 1: Sorted Chain Join Directory Entry (`32 bytes`, 2 per 64B CPU cache line).
///
/// Sorted deterministically by `(seq_hash64, span_start, span_len)` so content-addressed cross-table
/// joins from `.pvault` to `.p3d` execute in $O(\log N_{\text{chains}})$ binary search with zero heap allocations.
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dChainEntry {
    /// 64-bit content-addressed hash (`SeqHash64`) of the chain's ungapped `Residue` sequence.
    pub seq_hash64: u64,
    /// Contiguous starting `ConfId` in `.p3d` Section 2 (`ConformationDir`); `first_conf_id` is always `State 0`.
    pub first_conf_id: u32,
    /// Number of conformations (`State 0` + `States 1..M`) attached to this chain (`>= 1`).
    pub conf_count: u16,
    /// 0-based starting residue coordinate on the full sequence (`ResidueSpan.start`).
    pub span_start: u16,
    /// Non-zero residue count modeled by this structural chain (`ResidueSpan.len`).
    pub span_len: u16,
    /// Experimental resolution in hundredths of an Angstrom (`0` if predicted / non-crystallographic).
    pub resolution_hundredths: u16,
    /// Number of `State3Di` tokens packed at `state3di_offset` in Section 3 (`State3DiArena`).
    pub state3di_len: u16,
    /// Explicit zero padding for 32-byte alignment.
    pub pad: u16,
    /// Byte offset into `.p3d` Section 3 (`State3DiArena`) for this chain's 5-bit packed `State3Di` slice.
    pub state3di_offset: u64,
}

const _: () = assert!(core::mem::size_of::<Option<SectionKind>>() == 1);
const _: () = assert!(core::mem::size_of::<SeqHash64>() == 8);
const _: () = assert!(core::mem::size_of::<Option<SeqHash64>>() == 8);
const _: () = assert!(core::mem::size_of::<ResidueSpan>() == 4);
const _: () = assert!(core::mem::size_of::<Option<ResidueSpan>>() == 4);
const _: () = assert!(core::mem::size_of::<ExperimentalResolution>() == 2);
const _: () = assert!(core::mem::size_of::<Option<ExperimentalResolution>>() == 2);
const _: () = assert!(core::mem::size_of::<P3dChainId>() == 4);
const _: () = assert!(core::mem::size_of::<Option<P3dChainId>>() == 4);
const _: () = assert!(core::mem::size_of::<ConformationStateRole>() == 8);
const _: () = assert!(core::mem::size_of::<Option<ConformationStateRole>>() == 8);
const _: () = assert!(core::mem::size_of::<Option<P3dSectionKind>>() == 1);
const _: () = assert!(core::mem::size_of::<RawP3dChainEntry>() == 32);
const _: () = assert!(core::mem::align_of::<RawP3dChainEntry>() == 32);

impl RawP3dChainEntry {
    #[inline]
    #[must_use]
    pub const fn seq_hash(&self) -> Option<SeqHash64> {
        SeqHash64::from_raw(self.seq_hash64)
    }

    #[inline]
    #[must_use]
    pub const fn first_conf_id(&self) -> Option<ConfId> {
        ConfId::new(self.first_conf_id)
    }

    #[inline]
    #[must_use]
    pub const fn residue_span(&self) -> Option<ResidueSpan> {
        ResidueSpan::from_raw(self.span_start, self.span_len)
    }

    #[inline]
    #[must_use]
    pub const fn resolution(&self) -> Option<ExperimentalResolution> {
        ExperimentalResolution::from_hundredths(self.resolution_hundredths)
    }

    #[inline]
    #[must_use]
    pub const fn conf_id_range(&self) -> Range<u32> {
        self.first_conf_id..(self.first_conf_id.saturating_add(self.conf_count as u32))
    }
}

/// `.p3d` Section 2: 3D Conformation Directory Entry (32 bytes, 2 per 64B CPU cache line).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawConformationEntry {
    pub seq_id: u32,
    /// `u32::MAX` if State 0 (Anchored `NeRF`), else base `ConfId`.
    pub parent_conf_id: u32,
    pub condition_dict_id: u16,
    /// `0=Expt`, `1=AF3/Boltz2`, `2=ESMFold`.
    pub source_kind: u8,
    pub mean_plddt: u8,
    pub frame_shard_id: u16,
    pub frame_byte_len: u16,
    pub frame_offset: u64,
    /// High 16 bits of 32-bit conformation frame byte length in `reserved[0..2]`, plus reserved padding.
    pub reserved: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<RawConformationEntry>() == 32);
const _: () = assert!(core::mem::align_of::<RawConformationEntry>() == 32);

impl RawConformationEntry {
    #[inline]
    #[must_use]
    pub const fn seq_id(&self) -> Option<SeqId> {
        SeqId::new(self.seq_id)
    }

    #[inline]
    #[must_use]
    pub const fn parent_conf_id(&self) -> Option<ConfId> {
        ConfId::new(self.parent_conf_id)
    }

    #[inline]
    #[must_use]
    pub const fn is_reference_state(&self) -> bool {
        self.parent_conf_id == u32::MAX
    }

    #[inline]
    #[must_use]
    pub const fn source(&self) -> Option<StructureSource> {
        StructureSource::from_u8(self.source_kind)
    }

    #[inline]
    #[must_use]
    pub const fn frame_shard_id(&self) -> Option<ShardId> {
        ShardId::new(self.frame_shard_id)
    }

    /// Splits a 32-bit conformation extent byte length into `(frame_byte_len_lo, reserved_with_hi16)`
    ///, preserving the 32-byte `#[repr(C, align(32))]` `Pod` layout while
    /// supporting giant protein frames (`> 65,535 B`).
    #[inline]
    #[must_use]
    pub const fn encode_frame_byte_len(len: u32) -> (u16, [u8; 8]) {
        let lo = (len & 0xFFFF) as u16;
        let hi = (len >> 16) as u16;
        let hi_bytes = hi.to_le_bytes();
        (lo, [hi_bytes[0], hi_bytes[1], 0, 0, 0, 0, 0, 0])
    }

    /// Reconstructs the 32-bit conformation frame byte length from `frame_byte_len` (low 16 bits)
    /// and `reserved[0..2]` (high 16 bits).
    #[inline]
    #[must_use]
    pub const fn total_frame_byte_len(&self) -> u32 {
        let hi = u16::from_le_bytes([self.reserved[0], self.reserved[1]]) as u32;
        (hi << 16) | (self.frame_byte_len as u32)
    }

    #[inline]
    #[must_use]
    pub const fn frame_extent(&self) -> Option<ByteExtent> {
        match self.frame_shard_id() {
            Some(shard) => Some(ByteExtent::new(
                shard,
                self.frame_offset,
                self.total_frame_byte_len(),
            )),
            None => None,
        }
    }
}
