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

    /// Returns `true` if a serialized DTO `source` string label denotes an experimental structure
    /// (`"pdb100"`, `"wwpdb"`, `"pdb"`, `"scope40"`, `"scop"`, `"experimental"`).
    #[inline]
    #[must_use]
    pub fn is_experimental_label(label: &str) -> bool {
        let s = label.trim();
        s.eq_ignore_ascii_case("pdb100")
            || s.eq_ignore_ascii_case("wwpdb")
            || s.eq_ignore_ascii_case("pdb")
            || s.eq_ignore_ascii_case("scope40")
            || s.eq_ignore_ascii_case("scop")
            || s.eq_ignore_ascii_case("experimental")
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

/// Closed 5-variant curated `UniProt` Protein Existence level (`PE=1..=5`), strictly separating
/// curated annotations (`Some(level)`) from unannotated/absent (`None` / `PE=0`)
/// (`Option<ProteinExistenceLevel>` is 1 byte via niche optimization, `INV-P3D-PE-AUTHORITY-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ProteinExistenceLevel {
    /// `PE=1`: Experimental evidence at protein level.
    Protein = 1,
    /// `PE=2`: Experimental evidence at transcript level.
    Transcript = 2,
    /// `PE=3`: Protein inferred from homology.
    Homology = 3,
    /// `PE=4`: Protein predicted.
    Predicted = 4,
    /// `PE=5`: Protein uncertain.
    Uncertain = 5,
}

const _: () = assert!(core::mem::size_of::<Option<ProteinExistenceLevel>>() == 1);

impl ProteinExistenceLevel {
    /// All 5 curated `UniProt` evidence levels ordered from strongest (`Protein = 1`) to weakest (`Uncertain = 5`).
    pub const ALL: [Self; 5] = [
        Self::Protein,
        Self::Transcript,
        Self::Homology,
        Self::Predicted,
        Self::Uncertain,
    ];

    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::Protein),
            2 => Some(Self::Transcript),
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
    pub const fn to_pe(self) -> ProteinExistence {
        match self {
            Self::Protein => ProteinExistence::ProteinLevel,
            Self::Transcript => ProteinExistence::TranscriptLevel,
            Self::Homology => ProteinExistence::Homology,
            Self::Predicted => ProteinExistence::Predicted,
            Self::Uncertain => ProteinExistence::Uncertain,
        }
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
    pub const fn curated_level(self) -> Option<ProteinExistenceLevel> {
        match self {
            Self::Unknown => None,
            Self::ProteinLevel => Some(ProteinExistenceLevel::Protein),
            Self::TranscriptLevel => Some(ProteinExistenceLevel::Transcript),
            Self::Homology => Some(ProteinExistenceLevel::Homology),
            Self::Predicted => Some(ProteinExistenceLevel::Predicted),
            Self::Uncertain => Some(ProteinExistenceLevel::Uncertain),
        }
    }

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

/// Closed 12-compartment `UniProt` Subcellular Location classification (`INV-P3-EC-LOCATION-INDEX-3`)
/// for Section 4 (`MetadataArena`) Tier-0 `RoaringBitmap` indexing (`location = 'Cytoplasm'`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubcellularLocation {
    /// Secreted (`CC -!- SUBCELLULAR LOCATION: Secreted`).
    Secreted = 0,
    /// Cell membrane / plasma membrane / inner or outer membrane.
    CellMembrane = 1,
    /// Cytoplasm / cytosol.
    Cytoplasm = 2,
    /// Nucleus / nucleolus / nucleoplasm / chromosome.
    Nucleus = 3,
    /// Mitochondrion / mitochondrial matrix or membrane.
    Mitochondrion = 4,
    /// Chloroplast / plastid / thylakoid.
    Chloroplast = 5,
    /// Endoplasmic reticulum / sarcoplasmic reticulum / microsome.
    EndoplasmicReticulum = 6,
    /// Golgi apparatus / trans-Golgi network.
    Golgi = 7,
    /// Periplasm / periplasmic space.
    Periplasm = 8,
    /// Vacuole / lysosome / endosome.
    Vacuole = 9,
    /// Peroxisome / glyoxysome.
    Peroxisome = 10,
    /// Extracellular space / extracellular matrix / cell surface / cell wall.
    Extracellular = 11,
}

impl SubcellularLocation {
    pub const COUNT: usize = 12;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Secreted,
        Self::CellMembrane,
        Self::Cytoplasm,
        Self::Nucleus,
        Self::Mitochondrion,
        Self::Chloroplast,
        Self::EndoplasmicReticulum,
        Self::Golgi,
        Self::Periplasm,
        Self::Vacuole,
        Self::Peroxisome,
        Self::Extracellular,
    ];

    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Secreted),
            1 => Some(Self::CellMembrane),
            2 => Some(Self::Cytoplasm),
            3 => Some(Self::Nucleus),
            4 => Some(Self::Mitochondrion),
            5 => Some(Self::Chloroplast),
            6 => Some(Self::EndoplasmicReticulum),
            7 => Some(Self::Golgi),
            8 => Some(Self::Periplasm),
            9 => Some(Self::Vacuole),
            10 => Some(Self::Peroxisome),
            11 => Some(Self::Extracellular),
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

    #[inline]
    #[must_use]
    pub const fn bit_mask(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Canonical `snake_case` identifier surfaced on CLI, MCP, REST, and Python SDK DTOs.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Secreted => "secreted",
            Self::CellMembrane => "cell_membrane",
            Self::Cytoplasm => "cytoplasm",
            Self::Nucleus => "nucleus",
            Self::Mitochondrion => "mitochondrion",
            Self::Chloroplast => "chloroplast",
            Self::EndoplasmicReticulum => "endoplasmic_reticulum",
            Self::Golgi => "golgi",
            Self::Periplasm => "periplasm",
            Self::Vacuole => "vacuole",
            Self::Peroxisome => "peroxisome",
            Self::Extracellular => "extracellular",
        }
    }

    /// Parses a user/query location token (case-insensitive, spaces/hyphens/underscores normalized).
    #[must_use]
    pub fn from_str_ignore_ascii_case(raw: &str) -> Option<Self> {
        let mut norm = [0u8; 32];
        let mut len = 0usize;
        for b in raw.trim().bytes() {
            let mapped = if b == b' ' || b == b'-' {
                b'_'
            } else {
                b.to_ascii_lowercase()
            };
            if mapped == b'_' && (len == 0 || norm[len - 1] == b'_') {
                continue;
            }
            if len >= norm.len() {
                return None;
            }
            norm[len] = mapped;
            len += 1;
        }
        while len > 0 && norm[len - 1] == b'_' {
            len -= 1;
        }
        match &norm[..len] {
            b"secreted" => Some(Self::Secreted),
            b"cell_membrane"
            | b"plasma_membrane"
            | b"membrane"
            | b"cell_inner_membrane"
            | b"cell_outer_membrane"
            | b"inner_membrane"
            | b"outer_membrane" => Some(Self::CellMembrane),
            b"cytoplasm" | b"cytosol" | b"cytoplasmic" | b"cytoskeleton" => Some(Self::Cytoplasm),
            b"nucleus" | b"nuclear" | b"nucleolus" | b"nucleoplasm" | b"chromosome"
            | b"chromatin" => Some(Self::Nucleus),
            b"mitochondrion" | b"mitochondria" | b"mitochondrial" => Some(Self::Mitochondrion),
            b"chloroplast" | b"plastid" | b"thylakoid" => Some(Self::Chloroplast),
            b"endoplasmic_reticulum" | b"er" | b"sarcoplasmic_reticulum" | b"microsome" => {
                Some(Self::EndoplasmicReticulum)
            }
            b"golgi" | b"golgi_apparatus" | b"golgi_stack" | b"trans_golgi_network" => {
                Some(Self::Golgi)
            }
            b"periplasm" | b"periplasmic_space" | b"periplasmic" => Some(Self::Periplasm),
            b"vacuole" | b"vacuolar" | b"lysosome" | b"lysosome/vacuole" | b"endosome" => {
                Some(Self::Vacuole)
            }
            b"peroxisome" | b"peroxisomal" | b"glyoxysome" => Some(Self::Peroxisome),
            b"extracellular"
            | b"extracellular_space"
            | b"extracellular_matrix"
            | b"cell_surface"
            | b"cell_wall" => Some(Self::Extracellular),
            _ => None,
        }
    }
}

/// Compact 16-bit bitmask of [`SubcellularLocation`] compartments (`0` = unannotated; bits `0..12`).
#[repr(transparent)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct SubcellularLocationSet(u16);

impl SubcellularLocationSet {
    pub const EMPTY: Self = Self(0);
    const VALID_MASK: u16 = (1u16 << SubcellularLocation::COUNT) - 1;

    #[inline]
    #[must_use]
    pub const fn from_raw(bits: u16) -> Self {
        Self(bits & Self::VALID_MASK)
    }

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn insert(&mut self, loc: SubcellularLocation) {
        self.0 |= loc.bit_mask();
    }

    #[inline]
    #[must_use]
    pub const fn with(mut self, loc: SubcellularLocation) -> Self {
        self.insert(loc);
        self
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, loc: SubcellularLocation) -> bool {
        (self.0 & loc.bit_mask()) != 0
    }

    /// Iterates over all set [`SubcellularLocation`] compartments in canonical discriminant order.
    #[inline]
    pub fn iter(self) -> impl Iterator<Item = SubcellularLocation> {
        let bits = self.0;
        SubcellularLocation::ALL
            .into_iter()
            .filter(move |&loc| (bits & loc.bit_mask()) != 0)
    }

    /// Scans a `UniProt` `CC -!- SUBCELLULAR LOCATION:` line (stopping before `Note=` if present)
    /// and sets all matching [`SubcellularLocation`] bits with zero heap allocations.
    pub fn add_from_uniprot_cc_line(&mut self, cc_line: &str) {
        let before_note = cc_line.split("Note=").next().unwrap_or(cc_line);
        for clause in before_note.split(['.', ';', ',', ':']) {
            let without_ev = clause.split('{').next().unwrap_or(clause).trim();
            let clean = without_ev
                .strip_prefix("SUBCELLULAR LOCATION")
                .unwrap_or(without_ev)
                .trim_start_matches(['[', ']', ' ', '-']);
            if clean.is_empty() {
                continue;
            }
            if let Some(loc) = Self::classify_uniprot_location_phrase(clean) {
                self.insert(loc);
            }
        }
    }

    #[inline]
    fn classify_uniprot_location_phrase(phrase: &str) -> Option<SubcellularLocation> {
        if let Some(exact) = SubcellularLocation::from_str_ignore_ascii_case(phrase) {
            return Some(exact);
        }
        let bytes = phrase.as_bytes();
        if contains_ascii_case_insensitive(bytes, b"secreted") {
            Some(SubcellularLocation::Secreted)
        } else if contains_ascii_case_insensitive(bytes, b"periplasm") {
            Some(SubcellularLocation::Periplasm)
        } else if contains_ascii_case_insensitive(bytes, b"mitochondri") {
            Some(SubcellularLocation::Mitochondrion)
        } else if contains_ascii_case_insensitive(bytes, b"chloroplast")
            || contains_ascii_case_insensitive(bytes, b"plastid")
            || contains_ascii_case_insensitive(bytes, b"thylakoid")
        {
            Some(SubcellularLocation::Chloroplast)
        } else if contains_ascii_case_insensitive(bytes, b"endoplasmic reticulum")
            || contains_ascii_case_insensitive(bytes, b"sarcoplasmic reticulum")
            || contains_ascii_case_insensitive(bytes, b"microsome")
        {
            Some(SubcellularLocation::EndoplasmicReticulum)
        } else if contains_ascii_case_insensitive(bytes, b"golgi") {
            Some(SubcellularLocation::Golgi)
        } else if contains_ascii_case_insensitive(bytes, b"peroxisom")
            || contains_ascii_case_insensitive(bytes, b"glyoxysom")
        {
            Some(SubcellularLocation::Peroxisome)
        } else if contains_ascii_case_insensitive(bytes, b"vacuol")
            || contains_ascii_case_insensitive(bytes, b"lysosom")
            || contains_ascii_case_insensitive(bytes, b"endosom")
        {
            Some(SubcellularLocation::Vacuole)
        } else if contains_ascii_case_insensitive(bytes, b"extracellular")
            || contains_ascii_case_insensitive(bytes, b"cell wall")
            || contains_ascii_case_insensitive(bytes, b"cell surface")
        {
            Some(SubcellularLocation::Extracellular)
        } else if contains_ascii_case_insensitive(bytes, b"nucleus")
            || contains_ascii_case_insensitive(bytes, b"nucleolus")
            || contains_ascii_case_insensitive(bytes, b"nucleoplasm")
            || contains_ascii_case_insensitive(bytes, b"chromosom")
        {
            Some(SubcellularLocation::Nucleus)
        } else if contains_ascii_case_insensitive(bytes, b"cytoplasm")
            || contains_ascii_case_insensitive(bytes, b"cytosol")
        {
            Some(SubcellularLocation::Cytoplasm)
        } else if contains_ascii_case_insensitive(bytes, b"membrane") {
            Some(SubcellularLocation::CellMembrane)
        } else {
            None
        }
    }
}

#[inline]
fn contains_ascii_case_insensitive(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return false;
    }
    haystack
        .windows(needle_lower.len())
        .any(|win| win.eq_ignore_ascii_case(needle_lower))
}

/// Stack-allocated ASCII Enzyme Commission (`EC`) number (`1..=16` bytes, e.g. `"2.4.1.15"`,
/// `"3.4.21.-"`, `"1.14.14.1"`, zero heap allocation) for Section 4 (`MetadataArena`) Tier-0
/// `EcIndex` (`INV-P3-EC-LOCATION-INDEX-3`).
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct EcNumber {
    bytes: [u8; Self::MAX_LEN],
    len: core::num::NonZeroU8,
}

impl core::fmt::Debug for EcNumber {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "EcNumber({:?})", self.as_str())
    }
}

impl core::fmt::Display for EcNumber {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl EcNumber {
    pub const MAX_LEN: usize = 16;

    /// Parses and validates a full 4-level EC number (`"2.4.1.15"`, `"3.4.21.-"`, `"1.14.13.n2"`)
    /// into a stack-allocated [`EcNumber`].
    #[inline]
    #[must_use]
    pub fn from_ascii_token(raw: &str) -> Option<Self> {
        let trimmed = raw
            .trim()
            .trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | ';' | ',' | '\'' | '"'));
        let stripped = trimmed
            .strip_prefix("EC=")
            .or_else(|| trimmed.strip_prefix("ec="))
            .or_else(|| trimmed.strip_prefix("EC:"))
            .or_else(|| trimmed.strip_prefix("ec:"))
            .or_else(|| trimmed.strip_prefix("EC "))
            .or_else(|| trimmed.strip_prefix("ec "))
            .unwrap_or(trimmed)
            .trim();
        let token = stripped
            .split(|c: char| c.is_ascii_whitespace() || matches!(c, ';' | ',' | '{' | ')' | ']'))
            .next()
            .unwrap_or("")
            .trim_end_matches('.');
        if token.len() < 7 || token.len() > Self::MAX_LEN {
            return None;
        }
        let b = token.as_bytes();
        // Top-level EC class must be 1..=7 followed by '.'
        if !matches!(b[0], b'1'..=b'7') || b[1] != b'.' {
            return None;
        }
        let mut dot_count = 0u8;
        let mut seg_len = 0usize;
        let mut bytes = [0u8; Self::MAX_LEN];
        for (i, &ch) in b.iter().enumerate() {
            if ch == b'.' {
                if seg_len == 0 {
                    return None;
                }
                dot_count += 1;
                seg_len = 0;
                bytes[i] = b'.';
            } else if ch.is_ascii_digit() || ch == b'-' || ch == b'n' || ch == b'N' {
                seg_len += 1;
                bytes[i] = ch.to_ascii_lowercase();
            } else {
                return None;
            }
        }
        if dot_count != 3 || seg_len == 0 {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "token.len() <= Self::MAX_LEN (16)"
        )]
        let len = core::num::NonZeroU8::new(token.len() as u8)?;
        Some(Self { bytes, len })
    }

    /// Reconstructs an [`EcNumber`] from raw wire bytes (`len` in `1..=16`).
    #[inline]
    #[must_use]
    pub fn from_wire_bytes(raw: &[u8; Self::MAX_LEN], len: u8) -> Option<Self> {
        if len == 0 || usize::from(len) > Self::MAX_LEN {
            return None;
        }
        let s = core::str::from_utf8(&raw[..usize::from(len)]).ok()?;
        Self::from_ascii_token(s)
    }

    /// Normalizes a query EC prefix or wildcard (`"2.4"`, `"2.4."`, `"2.4.*"`, `"2.4.-"`, `"2.4.1.-"`)
    /// into a canonical dot-terminated prefix (e.g. `"2.4."`, `"2.4.1."`) for sorted CSR range scans.
    #[must_use]
    pub fn normalize_prefix_query(raw: &str) -> Option<String> {
        let trimmed = raw
            .trim()
            .trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '\'' | '"'));
        let stripped = trimmed
            .strip_prefix("EC=")
            .or_else(|| trimmed.strip_prefix("ec="))
            .or_else(|| trimmed.strip_prefix("EC "))
            .or_else(|| trimmed.strip_prefix("ec "))
            .unwrap_or(trimmed)
            .trim();
        let mut core = stripped;
        while let Some(next) = core
            .strip_suffix(".*")
            .or_else(|| core.strip_suffix(".%"))
            .or_else(|| core.strip_suffix(".-"))
            .or_else(|| core.strip_suffix('*'))
            .or_else(|| core.strip_suffix('%'))
        {
            core = next;
        }
        let core = core.trim_end_matches('.');
        if core.is_empty() || core.len() > 14 {
            return None;
        }
        let b = core.as_bytes();
        if !matches!(b[0], b'1'..=b'7') {
            return None;
        }
        for &ch in b {
            if !(ch.is_ascii_digit() || ch == b'.' || ch == b'n' || ch == b'N') {
                return None;
            }
        }
        let mut out = core.to_ascii_lowercase();
        out.push('.');
        Some(out)
    }

    /// Extracts `(EC 2.4.1.15)` or `EC=2.4.1.15` from a sequence description line in $O(|D|)$ time
    /// with zero heap allocations.
    #[must_use]
    pub fn extract_from_description(description: &str) -> Option<Self> {
        let bytes = description.as_bytes();
        let mut idx = 0usize;
        while idx + 3 < bytes.len() {
            if (bytes[idx] == b'E' || bytes[idx] == b'e')
                && (bytes[idx + 1] == b'C' || bytes[idx + 1] == b'c')
                && matches!(bytes[idx + 2], b'=' | b' ' | b':')
                && matches!(bytes[idx + 3], b'1'..=b'7')
            {
                let valid_boundary = idx == 0
                    || bytes[idx - 1].is_ascii_whitespace()
                    || matches!(bytes[idx - 1], b'(' | b'[' | b';');
                if valid_boundary && let Some(ec) = Self::from_ascii_token(&description[idx + 3..])
                {
                    return Some(ec);
                }
            }
            idx += 1;
        }
        None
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
    pub const fn raw_bytes(&self) -> &[u8; Self::MAX_LEN] {
        &self.bytes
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

    /// Returns the top-level Enzyme Commission class (`1..=7`, e.g. `3` for hydrolases `3.2.1.17`).
    #[inline]
    #[must_use]
    pub const fn top_level_class(&self) -> u8 {
        self.bytes[0].saturating_sub(b'0')
    }
}

const _: () = assert!(core::mem::size_of::<Option<ProteinExistence>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SubcellularLocation>>() == 1);
const _: () = assert!(core::mem::size_of::<SubcellularLocationSet>() == 2);
const _: () = assert!(core::mem::size_of::<GeneSymbol>() == 17);
const _: () = assert!(core::mem::size_of::<Option<GeneSymbol>>() == 17);
const _: () = assert!(core::mem::size_of::<EcNumber>() == 17);
const _: () = assert!(core::mem::size_of::<Option<EcNumber>>() == 17);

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

    #[test]
    fn test_ec_number_parse_and_extract() {
        let ec = EcNumber::from_ascii_token("EC=2.4.1.15;").expect("valid EC");
        assert_eq!(ec.as_str(), "2.4.1.15");

        let partial = EcNumber::from_ascii_token("3.4.21.-").expect("valid partial EC");
        assert_eq!(partial.as_str(), "3.4.21.-");

        let from_desc = EcNumber::extract_from_description(
            "Probable alpha,alpha-trehalose-phosphate synthase (EC 2.4.1.15) (AtTPS11)",
        )
        .expect("extract EC from description");
        assert_eq!(from_desc.as_str(), "2.4.1.15");

        assert_eq!(
            EcNumber::normalize_prefix_query("2.4.*").as_deref(),
            Some("2.4.")
        );
        assert_eq!(
            EcNumber::normalize_prefix_query("2.4.1.-").as_deref(),
            Some("2.4.1.")
        );
    }

    #[test]
    fn test_subcellular_location_parse_and_cc_line() {
        assert_eq!(
            SubcellularLocation::from_str_ignore_ascii_case("Cell membrane"),
            Some(SubcellularLocation::CellMembrane)
        );
        assert_eq!(
            SubcellularLocation::from_str_ignore_ascii_case("Endoplasmic reticulum"),
            Some(SubcellularLocation::EndoplasmicReticulum)
        );
        let mut set = SubcellularLocationSet::EMPTY;
        set.add_from_uniprot_cc_line(
            "SUBCELLULAR LOCATION: Cytoplasm, cytosol {ECO:0000269|PubMed:123}. Nucleus. Cell membrane; Single-pass type I membrane protein. Note=Translocates to mitochondria.",
        );
        assert!(set.contains(SubcellularLocation::Cytoplasm));
        assert!(set.contains(SubcellularLocation::Nucleus));
        assert!(set.contains(SubcellularLocation::CellMembrane));
        // Note= section is ignored so incidental mentions don't pollute primary compartments
        assert!(!set.contains(SubcellularLocation::Mitochondrion));
    }
}
