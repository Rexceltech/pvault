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
    pub const ZERO: Self = Self(NonMaxU32::ZERO);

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

/// Closed 3D conformation experimental/predictive dataset origin classification (`INV-P3-SOA-3D`).
///
/// Stored as `1 B/chain` in `.p3d` Section 4 (`Structure3dColumnId::SourceKind`) and in
/// `.p3d` Section 2 (`RawConformationEntry::source_kind`). Discriminant `255` is left uninhabited
/// so `size_of::<Option<StructureSource>>() == 1`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StructureSource {
    /// Experimental structure from the Worldwide Protein Data Bank (`pdb100` / `wwPDB`, `CC0-1.0`).
    WwPdb = 0,
    /// Curated `AlphaFold` Protein Structure Database Swiss-Prot release (`afdb_swissprot`, `CC-BY-4.0`).
    AfdbSwissProt = 1,
    /// `ESMFold` Metagenomic Atlas predicted structure (`esmfold`, `CC-BY-4.0`).
    EsmFold = 2,
    /// `AlphaFold` Protein Structure Database reference proteome (`afdb_proteome`, `CC-BY-4.0`).
    AfdbProteome = 3,
    /// `SCOPe` 40% Astral structural domain classification (`scope40`, `CC-BY-4.0`).
    Scope40 = 4,
    /// `Boltz-1` / `OpenFold` permissive predicted structure (`boltz`, `MIT` / `Apache-2.0`).
    BoltzOpenFold = 5,
    /// `AlphaFold 3` predicted structure (`alphafold3`, `Non-Commercial`).
    AlphaFold3 = 6,
    /// Proprietary or customer-supplied structure (`custom`, `Proprietary`).
    Custom = 254,
}

impl StructureSource {
    /// All canonical `StructureSource` variants in deterministic order.
    pub const ALL: [Self; 8] = [
        Self::WwPdb,
        Self::AfdbSwissProt,
        Self::EsmFold,
        Self::AfdbProteome,
        Self::Scope40,
        Self::BoltzOpenFold,
        Self::AlphaFold3,
        Self::Custom,
    ];

    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::WwPdb),
            1 => Some(Self::AfdbSwissProt),
            2 => Some(Self::EsmFold),
            3 => Some(Self::AfdbProteome),
            4 => Some(Self::Scope40),
            5 => Some(Self::BoltzOpenFold),
            6 => Some(Self::AlphaFold3),
            254 => Some(Self::Custom),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Canonical dataset identifier surfaced on CLI, MCP, REST, and Python SDK DTOs.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WwPdb => "pdb100",
            Self::AfdbSwissProt => "afdb_swissprot",
            Self::EsmFold => "esmfold",
            Self::AfdbProteome => "afdb_proteome",
            Self::Scope40 => "scope40",
            Self::BoltzOpenFold => "boltz",
            Self::AlphaFold3 => "alphafold3",
            Self::Custom => "custom",
        }
    }

    /// Returns `true` if the structure originates from experimental crystallography/cryo-EM/NMR (`WwPdb` or `Scope40`).
    #[inline]
    #[must_use]
    pub const fn is_experimental(self) -> bool {
        matches!(self, Self::WwPdb | Self::Scope40)
    }

    /// Returns `true` if the structure belongs to an `AlphaFold` Protein Structure Database release.
    #[inline]
    #[must_use]
    pub const fn is_afdb(self) -> bool {
        matches!(self, Self::AfdbSwissProt | Self::AfdbProteome)
    }

    /// Default [`crate::types::LicenseKind`] associated with this structural dataset origin.
    #[inline]
    #[must_use]
    pub const fn default_license_kind(self) -> crate::types::LicenseKind {
        match self {
            Self::WwPdb => crate::types::LicenseKind::Cc0PublicDomain,
            Self::AfdbSwissProt | Self::AfdbProteome | Self::Scope40 | Self::EsmFold => {
                crate::types::LicenseKind::CcBy4Attribution
            }
            Self::BoltzOpenFold => crate::types::LicenseKind::PermissiveOpenSource,
            Self::AlphaFold3 => crate::types::LicenseKind::NonCommercialRestricted,
            Self::Custom => crate::types::LicenseKind::ProprietaryCustomer,
        }
    }

    /// Deterministic experimental-first resolution priority rank (`0` = highest priority).
    #[inline]
    #[must_use]
    pub const fn priority_rank(self) -> u8 {
        match self {
            Self::WwPdb => 0,
            Self::Scope40 => 1,
            Self::AfdbSwissProt => 2,
            Self::AfdbProteome => 3,
            Self::AlphaFold3 => 4,
            Self::BoltzOpenFold => 5,
            Self::EsmFold => 6,
            Self::Custom => 7,
        }
    }

    /// Default upstream dataset display name for per-chain `REMARK 800` PDB provenance.
    #[inline]
    #[must_use]
    pub const fn default_source_name(self) -> &'static str {
        match self {
            Self::WwPdb => "Worldwide Protein Data Bank (wwPDB / PDB100)",
            Self::AfdbSwissProt => {
                "AlphaFold Protein Structure Database Swiss-Prot (EMBL-EBI / Google DeepMind)"
            }
            Self::AfdbProteome => {
                "AlphaFold Protein Structure Database Reference Proteomes (EMBL-EBI / Google DeepMind)"
            }
            Self::Scope40 => {
                "SCOPe 2.08 Structural Classification of Proteins (UC Berkeley / LBNL)"
            }
            Self::EsmFold => "ESMFold Metagenomic Atlas (Meta AI)",
            Self::BoltzOpenFold => "Boltz-1 / OpenFold Biomolecular Structure Prediction",
            Self::AlphaFold3 => "AlphaFold 3 Predicted Structure (Google DeepMind)",
            Self::Custom => "Custom 3D Structural Vault",
        }
    }

    /// Default upstream source URL for per-chain `REMARK 800` PDB provenance.
    #[inline]
    #[must_use]
    pub const fn default_source_url(self) -> &'static str {
        match self {
            Self::WwPdb => "https://www.wwpdb.org/",
            Self::AfdbSwissProt | Self::AfdbProteome => "https://alphafold.ebi.ac.uk/",
            Self::Scope40 => "https://scop.berkeley.edu/",
            Self::EsmFold => "https://esmatlas.com/",
            Self::BoltzOpenFold => "https://github.com/jwohlwend/boltz",
            Self::AlphaFold3 => "https://alphafoldserver.com/",
            Self::Custom => "",
        }
    }

    /// Default academic citation for per-chain `REMARK 800` PDB provenance.
    #[inline]
    #[must_use]
    pub const fn default_citation(self) -> &'static str {
        match self {
            Self::WwPdb => "wwPDB Consortium (2019) Nucleic Acids Res. 47:D520-D528",
            Self::AfdbSwissProt | Self::AfdbProteome => {
                "Jumper et al. (2021) Nature 596:583-589; Varadi et al. (2024) NAR 52:D368-D375"
            }
            Self::Scope40 => "Chandonia et al. (2022) Nucleic Acids Res. 50:D553-D559",
            Self::EsmFold => "Lin et al. (2023) Science 379:1123-1130",
            Self::BoltzOpenFold => {
                "Wohlwend et al. (2024) bioRxiv; Ahdritz et al. (2024) Nat. Methods"
            }
            Self::AlphaFold3 => "Abramson et al. (2024) Nature 630:493-500",
            Self::Custom => "",
        }
    }

    /// Canonical upstream release version string for this structural dataset source.
    #[inline]
    #[must_use]
    pub const fn default_release_version(self) -> &'static str {
        match self {
            Self::WwPdb => "pdb100",
            Self::AfdbSwissProt | Self::AfdbProteome => "v4",
            Self::Scope40 => "2.08",
            Self::EsmFold => "2023_02",
            Self::BoltzOpenFold | Self::AlphaFold3 | Self::Custom => "1.0",
        }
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

    /// Inclusive minimum sequence length (`u16`) belonging to this bucket.
    #[inline]
    #[must_use]
    pub const fn min_len(self) -> u16 {
        match self {
            Self::Tiny => 0,
            Self::Short => 100,
            Self::Medium => 250,
            Self::Long => 500,
            Self::Giant => 1000,
        }
    }

    /// Inclusive maximum sequence length (`u16`) belonging to this bucket.
    #[inline]
    #[must_use]
    pub const fn max_len(self) -> u16 {
        match self {
            Self::Tiny => 99,
            Self::Short => 249,
            Self::Medium => 499,
            Self::Long => 999,
            Self::Giant => u16::MAX,
        }
    }
}

/// Inclusive sequence length interval `[min, max]` (`u16`) with the compile-time type invariant `min <= max`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SeqLenInterval {
    min: u16,
    max: u16,
}

impl SeqLenInterval {
    /// Unconstrained `[0, u16::MAX]` sequence length interval.
    pub const FULL: Self = Self {
        min: 0,
        max: u16::MAX,
    };

    /// Constructs a [`SeqLenInterval`] if `min <= max`, returning `None` if contradictory (`min > max`).
    #[inline]
    #[must_use]
    pub const fn try_new(min: u16, max: u16) -> Option<Self> {
        if min <= max {
            Some(Self { min, max })
        } else {
            None
        }
    }

    /// Inclusive lower sequence length bound.
    #[inline]
    #[must_use]
    pub const fn min(self) -> u16 {
        self.min
    }

    /// Inclusive upper sequence length bound.
    #[inline]
    #[must_use]
    pub const fn max(self) -> u16 {
        self.max
    }

    /// Returns `(min, max)` as a tuple for boundary interoperability.
    #[inline]
    #[must_use]
    pub const fn as_tuple(self) -> (u16, u16) {
        (self.min, self.max)
    }

    /// Returns `true` if `len` lies within `[self.min, self.max]`.
    #[inline]
    #[must_use]
    pub const fn contains(self, len: u16) -> bool {
        len >= self.min && len <= self.max
    }

    /// Returns `true` if the interval is unconstrained (`0..=u16::MAX`).
    #[inline]
    #[must_use]
    pub const fn is_full(self) -> bool {
        self.min == 0 && self.max == u16::MAX
    }

    /// Returns `true` if `self.max < u16::MAX`.
    #[inline]
    #[must_use]
    pub const fn has_upper_bound(self) -> bool {
        self.max < u16::MAX
    }

    /// Intersects `self` and `other`, returning `None` if the intersection is empty.
    #[inline]
    #[must_use]
    pub const fn intersect(self, other: Self) -> Option<Self> {
        let lo = if self.min > other.min {
            self.min
        } else {
            other.min
        };
        let hi = if self.max < other.max {
            self.max
        } else {
            other.max
        };
        Self::try_new(lo, hi)
    }

    /// Returns the inclusive `(min_bucket, max_bucket)` [`LengthBucket`] range spanned by this interval.
    #[inline]
    #[must_use]
    pub const fn spanning_length_buckets(self) -> (LengthBucket, LengthBucket) {
        (
            LengthBucket::from_len(self.min),
            LengthBucket::from_len(self.max),
        )
    }

    /// Returns `true` if this interval spans all 5 [`LengthBucket`]s (`Tiny..=Giant`).
    #[inline]
    #[must_use]
    pub const fn covers_all_length_buckets(self) -> bool {
        let (min_b, max_b) = self.spanning_length_buckets();
        min_b.as_usize() == 0 && max_b.as_usize() + 1 == LengthBucket::COUNT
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

/// Closed 6-state `UniProt` Protein Existence (`PE=1..5`) classification (`0` = unannotated/unknown)
/// for Section 4 (`core.p1d`) Tier-0 `RoaringBitmap` indexing (`INV-P3-GENE-PE-INDEX`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ProteinExistence {
    /// `PE` tag absent or unannotated (`0`).
    #[default]
    Unknown = 0,
    /// `PE=1`: Experimental evidence at protein level.
    ProteinLevel = 1,
    /// `PE=2`: Experimental evidence at transcript level.
    TranscriptLevel = 2,
    /// `PE=3`: Protein inferred from homology.
    Homology = 3,
    /// `PE=4`: Protein predicted.
    Predicted = 4,
    /// `PE=5`: Protein uncertain.
    Uncertain = 5,
}

impl ProteinExistence {
    pub const COUNT: usize = 6;
    pub const ALL: [Self; 6] = [
        Self::Unknown,
        Self::ProteinLevel,
        Self::TranscriptLevel,
        Self::Homology,
        Self::Predicted,
        Self::Uncertain,
    ];

    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Unknown),
            1 => Some(Self::ProteinLevel),
            2 => Some(Self::TranscriptLevel),
            3 => Some(Self::Homology),
            4 => Some(Self::Predicted),
            5 => Some(Self::Uncertain),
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
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Extracts `PE=1..5` from a FASTA/`UniProt` description string in $O(|D|)$ time with zero allocations.
    #[inline]
    #[must_use]
    pub fn extract_from_description(description: &str) -> Self {
        let bytes = description.as_bytes();
        let mut eq_idx = 2usize;
        while eq_idx < bytes.len() {
            let Some(rel) = bytes[eq_idx..].iter().position(|&b| b == b'=') else {
                break;
            };
            let pos_eq = eq_idx + rel;
            if bytes[pos_eq - 2..pos_eq] == *b"PE" {
                let tag_start = pos_eq - 2;
                let valid_boundary = tag_start == 0 || bytes[tag_start - 1].is_ascii_whitespace();
                let val_idx = pos_eq + 1;
                if valid_boundary && let Some(&d) = bytes.get(val_idx) {
                    let next_ok = bytes
                        .get(val_idx + 1)
                        .is_none_or(|b| b.is_ascii_whitespace() || *b == b';');
                    if next_ok
                        && let Some(pe) = Self::from_u8(d.wrapping_sub(b'0'))
                        && pe != Self::Unknown
                    {
                        return pe;
                    }
                }
            }
            eq_idx = pos_eq + 1;
        }
        Self::Unknown
    }

    /// Returns `true` when `accession` carries an explicit Swiss-Prot reviewed prefix (`sp|`).
    #[inline]
    #[must_use]
    pub fn is_reviewed_accession(accession: &str) -> bool {
        let trimmed = accession.trim();
        let stripped = trimmed
            .strip_prefix("UniRef100_")
            .or_else(|| trimmed.strip_prefix("UniRef90_"))
            .or_else(|| trimmed.strip_prefix("UniRef50_"))
            .unwrap_or(trimmed);
        stripped.starts_with("sp|")
    }
}

/// Stack-allocated, uppercase-normalized ASCII gene symbol (`1..=16` bytes, zero heap allocation)
/// for Section 4 (`core.p1d`) Tier-0 `GeneIndex` (`INV-P3-GENE-PE-INDEX`).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct GeneSymbol {
    bytes: [u8; Self::MAX_LEN],
    len: core::num::NonZeroU8,
}

impl core::fmt::Debug for GeneSymbol {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "GeneSymbol({:?})", self.as_str())
    }
}

impl core::fmt::Display for GeneSymbol {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl GeneSymbol {
    pub const MAX_LEN: usize = 16;

    /// Parses and normalizes a raw gene token into an uppercase ASCII [`GeneSymbol`].
    #[inline]
    #[must_use]
    pub fn from_ascii_token(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let token = trimmed
            .split(|c: char| c.is_ascii_whitespace() || c == ';' || c == ',' || c == '{')
            .next()
            .unwrap_or("")
            .trim_matches(|c: char| c == '.' || c == '\'' || c == '"');
        if token.is_empty() || token.len() > Self::MAX_LEN {
            return None;
        }
        let mut bytes = [0u8; Self::MAX_LEN];
        let mut has_alpha = false;
        for (i, b) in token.bytes().enumerate() {
            if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'/' || b == b'.') {
                return None;
            }
            if b.is_ascii_alphabetic() {
                has_alpha = true;
            }
            bytes[i] = b.to_ascii_uppercase();
        }
        if !has_alpha {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "token.len() <= Self::MAX_LEN (16)"
        )]
        let len = core::num::NonZeroU8::new(token.len() as u8)?;
        let sym = Self { bytes, len };
        match sym.as_str() {
            "NONE" | "UNKNOWN" | "HYPOTHETICAL" | "PUTATIVE" | "UNCHARACTERIZED" | "FRAGMENT"
            | "ORF" | "NULL" | "NA" => None,
            _ => Some(sym),
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len.get() as usize
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len.get() as usize]
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(self.as_bytes()).unwrap_or("")
    }

    /// Returns `true` when `entry` matches an uncurated 6- or 10-character `UniProt`/`TrEMBL` accession stem
    /// (`[A-Z][0-9][A-Z0-9]{3}[0-9]` or 10-char `[A-Z][0-9]...[0-9]`) or synthetic archive prefix
    /// (`UPI0`, `MGYP`), rather than a curated Swiss-Prot gene/protein mnemonic (`P53`, `EGFR`, `DNAA`).
    #[inline]
    #[must_use]
    pub fn is_uniprot_accession_stem(entry: &str) -> bool {
        let b = entry.as_bytes();
        if (b.len() == 6 || b.len() == 10)
            && b[0].is_ascii_alphabetic()
            && b[1].is_ascii_digit()
            && b[5].is_ascii_digit()
            && b[b.len() - 1].is_ascii_digit()
            && b.iter().all(u8::is_ascii_alphanumeric)
        {
            return true;
        }
        if b.len() >= 4 {
            let p4 = [
                b[0].to_ascii_uppercase(),
                b[1].to_ascii_uppercase(),
                b[2].to_ascii_uppercase(),
                b[3].to_ascii_uppercase(),
            ];
            if &p4 == b"UPI0" || &p4 == b"MGYP" {
                return true;
            }
        }
        false
    }

    #[inline]
    fn from_uniprot_entry_name(entry_name: &str) -> Option<Self> {
        let bytes = entry_name.as_bytes();
        let mut base_end = bytes.len();
        let mut last_pipe = 0usize;
        let mut last_underscore: Option<usize> = None;

        for (i, &b) in bytes.iter().enumerate() {
            if b == b'/' || b == b'.' {
                base_end = i;
                break;
            }
            if b == b'|' {
                last_pipe = i + 1;
                last_underscore = None;
            } else if b == b'_' {
                last_underscore = Some(i);
            }
        }

        let us_pos = last_underscore?;
        let entry_len = us_pos.saturating_sub(last_pipe);
        let sp_len = base_end.saturating_sub(us_pos + 1);
        if entry_len == 0 || entry_len > 5 || sp_len == 0 || sp_len > 5 {
            return None;
        }
        let species = &bytes[us_pos + 1..base_end];
        if !species.iter().all(u8::is_ascii_alphanumeric) {
            return None;
        }
        let entry = &entry_name[last_pipe..us_pos];
        if Self::is_uniprot_accession_stem(entry) {
            return None;
        }
        Self::from_ascii_token(entry)
    }

    /// Deterministically extracts a [`GeneSymbol`] from `(accession, description)` with zero heap allocations:
    /// 1. Explicit `GN=<symbol>` in `description` (Swiss-Prot / `TrEMBL` / AFDB headers).
    /// 2. Explicit `RepID=<entry>_<SPECIES>` in `description` (`UniRef` headers) when `<entry>` is a curated mnemonic (`1..=5` chars, not a raw accession ID).
    /// 3. Curated `<ENTRY>_<SPECIES>` in `accession` (`sp|P04637|P53_HUMAN`, `P53_HUMAN/1-393`).
    #[inline]
    #[must_use]
    pub fn extract_from_header(accession: &str, description: &str) -> Option<Self> {
        let bytes = description.as_bytes();
        let mut rep_fallback: Option<Self> = None;
        let mut eq_idx = 2usize;
        while eq_idx < bytes.len() {
            let Some(rel) = bytes[eq_idx..].iter().position(|&b| b == b'=') else {
                break;
            };
            let pos_eq = eq_idx + rel;
            if bytes[pos_eq - 2..pos_eq] == *b"GN" {
                let tag_start = pos_eq - 2;
                if tag_start == 0 || bytes[tag_start - 1].is_ascii_whitespace() {
                    let start = pos_eq + 1;
                    if let Some(sym) = Self::from_ascii_token(&description[start..]) {
                        return Some(sym);
                    }
                }
            } else if rep_fallback.is_none()
                && pos_eq >= 5
                && bytes[pos_eq - 5..pos_eq] == *b"RepID"
            {
                let tag_start = pos_eq - 5;
                if tag_start == 0 || bytes[tag_start - 1].is_ascii_whitespace() {
                    let start = pos_eq + 1;
                    let tok_len = bytes[start..]
                        .iter()
                        .take_while(|b| !b.is_ascii_whitespace())
                        .count();
                    rep_fallback =
                        Self::from_uniprot_entry_name(&description[start..start + tok_len]);
                }
            }
            eq_idx = pos_eq + 1;
        }

        if let Some(sym) = rep_fallback {
            return Some(sym);
        }

        Self::extract_from_accession_only(accession)
            .or_else(|| Self::extract_from_uniref_cluster_desc(description))
    }

    /// Extracts a curated `<ENTRY>_<SPECIES>` [`GeneSymbol`] from a `ColabFold` / `MMseqs2` `UniRef`
    /// cluster description whose leading token precedes `" Cluster:"` (e.g.
    /// `"TPS11_ARATH Cluster: Probable alpha,alpha-trehalose-phosphate synthase [UDP-forming] 11"`),
    /// rejecting raw 6/10-char `UniProt` accession stems (`"Q0WMH3_ARATH"`, `"A0A9X3EA43_9GAMM"`).
    #[inline]
    #[must_use]
    pub fn extract_from_uniref_cluster_desc(description: &str) -> Option<Self> {
        let trimmed = description.trim_start();
        let bytes = trimmed.as_bytes();
        let first_space = bytes.iter().position(|&b| b == b' ')?;
        if first_space == 0 || !bytes[first_space..].starts_with(b" Cluster:") {
            return None;
        }
        Self::extract_from_accession_only(&trimmed[..first_space])
    }

    /// Extracts a curated `<ENTRY>_<SPECIES>` [`GeneSymbol`] from `accession` alone (`sp|P04637|P53_HUMAN`).
    #[inline]
    #[must_use]
    pub fn extract_from_accession_only(accession: &str) -> Option<Self> {
        let trimmed = accession.trim();
        let stripped = trimmed
            .strip_prefix("UniRef100_")
            .or_else(|| trimmed.strip_prefix("UniRef90_"))
            .or_else(|| trimmed.strip_prefix("UniRef50_"))
            .unwrap_or(trimmed);
        Self::from_uniprot_entry_name(stripped)
    }
}

const _: () = assert!(core::mem::size_of::<Option<ProteinExistence>>() == 1);
const _: () = assert!(core::mem::size_of::<GeneSymbol>() == 17);
const _: () = assert!(core::mem::size_of::<Option<GeneSymbol>>() == 17);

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gene_symbol_extract_from_uniref_cluster_desc() {
        let sym = GeneSymbol::extract_from_header(
            "UniRef100_Q9ZV48",
            "TPS11_ARATH Cluster: Probable alpha,alpha-trehalose-phosphate synthase [UDP-forming] 11",
        );
        assert_eq!(sym.as_ref().map(GeneSymbol::as_str), Some("TPS11"));

        let unreviewed_6 = GeneSymbol::extract_from_header(
            "UniRef100_Q0WMH3",
            "Q0WMH3_ARATH Cluster: 60S ribosomal protein L13a (Fragment)",
        );
        assert_eq!(unreviewed_6, None);

        let unreviewed_10 = GeneSymbol::extract_from_header(
            "UniRef100_A0A9X3EA43",
            "A0A9X3EA43_9GAMM Cluster: Coenzyme PQQ synthesis protein A",
        );
        assert_eq!(unreviewed_10, None);
    }
}
