//! Niche-Optimized Domain Identifiers & Classification Buckets (`pvault_core::types::ids`).

use crate::types::alphabet::Residue;
use nonmax::{NonMaxU8, NonMaxU16, NonMaxU32};
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct SeqId(pub NonMaxU32);

impl SeqId {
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

impl Serialize for SeqId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SeqId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u32::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("SeqId out of range"))
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ClusterId(pub NonMaxU32);

impl ClusterId {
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

impl Serialize for ClusterId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ClusterId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u32::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("ClusterId out of range"))
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ConfId(pub NonMaxU32);

impl ConfId {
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

impl Serialize for ConfId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ConfId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u32::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("ConfId out of range"))
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct ShardId(pub NonMaxU16);

impl ShardId {
    pub const MONOLITHIC: Self = match NonMaxU16::new(0) {
        Some(v) => Self(v),
        None => unreachable!(),
    };

    #[inline]
    #[must_use]
    pub const fn new(val: u16) -> Option<Self> {
        match NonMaxU16::new(val) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }
}

impl Serialize for ShardId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ShardId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u16::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("ShardId out of range"))
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct TaxId(pub NonMaxU32);

impl TaxId {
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

impl Serialize for TaxId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for TaxId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u32::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("TaxId out of range"))
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct FamilyId(pub NonMaxU32);

impl FamilyId {
    pub const MIN: Self = match NonMaxU32::new(0) {
        Some(v) => Self(v),
        None => unreachable!(),
    };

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

impl Serialize for FamilyId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for FamilyId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u32::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("FamilyId out of range"))
    }
}

/// Closed 4-bucket sequence identity classification relative to cluster centroid.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IdentityBucket {
    /// `< 60%` sequence identity
    Low = 0,
    /// `60% ..= 79%` sequence identity
    Medium = 1,
    /// `80% ..= 94%` sequence identity
    High = 2,
    /// `>= 95%` sequence identity
    VeryHigh = 3,
}

impl IdentityBucket {
    pub const COUNT: usize = 4;
    #[inline]
    #[must_use]
    pub const fn from_pct_id(pct_id: u8) -> Self {
        if pct_id < 60 {
            Self::Low
        } else if pct_id < 80 {
            Self::Medium
        } else if pct_id < 95 {
            Self::High
        } else {
            Self::VeryHigh
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Closed 2-bit quantized Shannon entropy bin for a centroid column (`0..=3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EntropyBin {
    /// `H < 0.25` bits (highly conserved)
    Conserved = 0,
    /// `0.25 <= H < 1.0` bits
    Low = 1,
    /// `1.0 <= H < 2.2` bits
    Medium = 2,
    /// `H >= 2.2` bits (hypervariable)
    High = 3,
}

impl EntropyBin {
    #[inline]
    #[must_use]
    pub const fn from_u2(val: u8) -> Self {
        match val & 0x03 {
            0 => Self::Conserved,
            1 => Self::Low,
            2 => Self::Medium,
            _ => Self::High,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Closed 4-state secondary structure classification for 3D torsion context modeling.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecondaryStructure {
    Helix = 0,
    Sheet = 1,
    Loop = 2,
    Turn = 3,
}

impl SecondaryStructure {
    #[inline]
    #[must_use]
    pub const fn from_u2(val: u8) -> Self {
        match val & 0x03 {
            0 => Self::Helix,
            1 => Self::Sheet,
            2 => Self::Loop,
            _ => Self::Turn,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Closed 4-class Ramachandran chemical context (`Gly`, `Pro`, `Pre-Pro`, `General`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RamachandranClass {
    Glycine = 0,
    Proline = 1,
    PreProline = 2,
    General = 3,
}

impl RamachandranClass {
    #[inline]
    #[must_use]
    pub const fn from_u2(val: u8) -> Self {
        match val & 0x03 {
            0 => Self::Glycine,
            1 => Self::Proline,
            2 => Self::PreProline,
            _ => Self::General,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn classify(curr: Residue, next: Option<Residue>) -> Self {
        if matches!(curr, Residue::G) {
            Self::Glycine
        } else if matches!(curr, Residue::P) {
            Self::Proline
        } else if matches!(next, Some(Residue::P)) {
            Self::PreProline
        } else {
            Self::General
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Closed 3D conformation experimental/predictive source classification.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StructureSource {
    Experimental = 0,
    Af3OrBoltz2 = 1,
    EsmFold = 2,
}

impl StructureSource {
    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Experimental),
            1 => Some(Self::Af3OrBoltz2),
            2 => Some(Self::EsmFold),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Closed 5-bucket sequence length classification for `RoaringBitmap` inverted indexing.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LengthBucket {
    /// `< 100` residues
    Tiny = 0,
    /// `100 .. 250` residues
    Short = 1,
    /// `250 .. 500` residues
    Medium = 2,
    /// `500 .. 1000` residues
    Long = 3,
    /// `>= 1000` residues
    Giant = 4,
}

impl LengthBucket {
    pub const COUNT: usize = 5;
    pub const ALL: [Self; 5] = [
        Self::Tiny,
        Self::Short,
        Self::Medium,
        Self::Long,
        Self::Giant,
    ];

    #[inline]
    #[must_use]
    pub const fn from_len(len: u16) -> Self {
        if len < 100 {
            Self::Tiny
        } else if len < 250 {
            Self::Short
        } else if len < 500 {
            Self::Medium
        } else if len < 1000 {
            Self::Long
        } else {
            Self::Giant
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Physical container topology mode (Monolithic `.pvault` hot index + `.pvpack` cold page pack).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TopologyMode {
    #[default]
    Monolithic,
}

impl TopologyMode {
    #[inline]
    #[must_use]
    pub const fn raw_code(self) -> u8 {
        match self {
            Self::Monolithic => 0,
        }
    }
}

#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Serialize, Deserialize)]
pub struct CentroidPos(pub u16);

#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Serialize, Deserialize)]
pub struct QueryPos(pub u16);

#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug, Serialize, Deserialize)]
pub struct MemberPos(pub u16);

/// Bounded integer percentage in `0..=100` backed by `NonMaxU8` (`size_of::<Option<Percentage>>() == 1`).
#[repr(transparent)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Debug)]
pub struct Percentage(NonMaxU8);

impl Serialize for Percentage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Percentage {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u8::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("Percentage must be in 0..=100"))
    }
}

impl Percentage {
    pub const ZERO: Self = match NonMaxU8::new(0) {
        Some(v) => Self(v),
        None => unreachable!(),
    };
    pub const FULL: Self = match NonMaxU8::new(100) {
        Some(v) => Self(v),
        None => unreachable!(),
    };

    #[inline]
    #[must_use]
    pub const fn new(val: u8) -> Option<Self> {
        if val <= 100 {
            match NonMaxU8::new(val) {
                Some(v) => Some(Self(v)),
                None => None,
            }
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn clamped(val: u8) -> Self {
        let c = if val > 100 { 100 } else { val };
        match NonMaxU8::new(c) {
            Some(v) => Self(v),
            None => unreachable!(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0.get()
    }
}

const _: () = assert!(core::mem::size_of::<Option<SeqId>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<ClusterId>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<ConfId>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<ShardId>>() == 2);
const _: () = assert!(core::mem::size_of::<Option<TaxId>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<FamilyId>>() == 4);
const _: () = assert!(core::mem::size_of::<Option<IdentityBucket>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EntropyBin>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SecondaryStructure>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<RamachandranClass>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<StructureSource>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LengthBucket>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Percentage>>() == 1);
