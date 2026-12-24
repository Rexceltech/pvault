//! Closed domain ADTs, 13-state graph-disjoint CRF transition constants, and 64-byte-aligned
//! `PVTSHD01` / `PVTSHD02` / `PVTSHD03` / `PVTSHD04` binary shard structs (`pvault_topo_train::types`).

use pvault_core::types::State3Di;
use serde::{Deserialize, Serialize};

/// 8-byte magic header identifying a legacy `PVTSHD01` binary topology training shard (6 3D channels).
pub const PVTSHD_V1_MAGIC: [u8; 8] = *b"PVTSHD01";

/// Format version for legacy `PVTSHD01` binary shards.
pub const PVTSHD_V1_VERSION: u32 = 1;

/// Number of per-residue 3D structure feature channels in `PVTSHD01`
/// (`dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col`).
pub const STRUCT_3D_CHANNELS_V1: usize = 6;

/// 8-byte magic header identifying a legacy `PVTSHD02` binary topology training shard (10 3D channels).
pub const PVTSHD_V2_MAGIC: [u8; 8] = *b"PVTSHD02";

/// Format version for legacy `PVTSHD02` binary shards.
pub const PVTSHD_V2_VERSION: u32 = 2;

/// Number of per-residue 3D structure feature channels in `PVTSHD02`
/// (`dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col,
///   slab_z_abs_norm, slab_z_signed_norm, slab_alpha_conf, slab_beta_conf`).
pub const STRUCT_3D_CHANNELS_V2: usize = 10;

/// 8-byte magic header identifying a `PVTSHD03` (`RM-194` v4) commercial-clean topology training
/// shard (`6` non-slab 3D channels, `lineage_tax6`, `GoldMemProtMd`, `state_3di_plus1`).
pub const PVTSHD_V3_MAGIC: [u8; 8] = *b"PVTSHD03";

/// Format version for `PVTSHD03` binary shards.
pub const PVTSHD_V3_VERSION: u32 = 3;

/// Number of per-residue 3D structure feature channels in `PVTSHD03`
/// (`dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col`; slab `ch 6..9` retired).
pub const STRUCT_3D_CHANNELS_V3: usize = 6;

/// 8-byte magic header identifying a `PVTSHD04` (`RM-197` v5) commercial-clean topology, `LOC10`,
/// and `MemAssoc4` training shard (`6` non-slab 3D channels, `loc10_mask`, `mem_assoc4_mask`,
/// `v5_supervision_flags`).
pub const PVTSHD_V4_MAGIC: [u8; 8] = *b"PVTSHD04";

/// Format version for `PVTSHD04` binary shards.
pub const PVTSHD_V4_VERSION: u32 = 4;

/// Number of per-residue 3D structure feature channels in `PVTSHD04` (`6` non-slab channels).
pub const STRUCT_3D_CHANNELS_V4: usize = 6;

/// Current default magic header (`PVTSHD04`).
pub const PVTSHD_MAGIC: [u8; 8] = PVTSHD_V4_MAGIC;

/// Current default binary shard format version (`4`).
pub const PVTSHD_VERSION: u32 = PVTSHD_V4_VERSION;

/// Mandatory cache-line section alignment (`64` bytes) for zero-copy `mmap` & `np.frombuffer`.
pub const PVTSHD_SECTION_ALIGN: usize = 64;

/// Fixed number of 64B-aligned sections inside every `PVTSHD` shard.
pub const PVTSHD_NUM_SECTIONS: usize = 8;

/// Number of per-residue MSA profile channels (`20 AA freqs + gap_frac + norm_entropy`).
pub const MSA_PROFILE_CHANNELS: usize = 22;

/// Default number of per-residue 3D structure feature channels (`PVTSHD04` = `6`).
pub const STRUCT_3D_CHANNELS: usize = STRUCT_3D_CHANNELS_V4;

/// Closed 1-byte discriminator for supported `PVTSHD` binary shard versions (`V1`..=`V4`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum PvtshdFormatVersion {
    /// Legacy `PVTSHD01` (`version = 1`, `struct3d_channels = 6`).
    V1 = 1,
    /// Legacy `PVTSHD02` (`version = 2`, `struct3d_channels = 10`, with 4 `RM-177` slab channels).
    V2 = 2,
    /// Legacy `PVTSHD03` (`version = 3`, `struct3d_channels = 6`, `lineage_tax6`, `state_3di_plus1`).
    V3 = 3,
    /// Current `PVTSHD04` (`version = 4`, `struct3d_channels = 6`, `loc10_mask`, `mem_assoc4_mask`,
    /// `v5_supervision_flags`).
    #[default]
    V4 = 4,
}

const _: () = assert!(core::mem::size_of::<PvtshdFormatVersion>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvtshdFormatVersion>>() == 1);

impl PvtshdFormatVersion {
    /// Canonical 8-byte file magic for this format version.
    #[inline]
    #[must_use]
    pub const fn magic(self) -> [u8; 8] {
        match self {
            Self::V1 => PVTSHD_V1_MAGIC,
            Self::V2 => PVTSHD_V2_MAGIC,
            Self::V3 => PVTSHD_V3_MAGIC,
            Self::V4 => PVTSHD_V4_MAGIC,
        }
    }

    /// Canonical ASCII magic string serialized into `manifest.json`.
    #[inline]
    #[must_use]
    pub const fn magic_str(self) -> &'static str {
        match self {
            Self::V1 => "PVTSHD01",
            Self::V2 => "PVTSHD02",
            Self::V3 => "PVTSHD03",
            Self::V4 => "PVTSHD04",
        }
    }

    /// Canonical `u32` header version integer.
    #[inline]
    #[must_use]
    pub const fn version_u32(self) -> u32 {
        match self {
            Self::V1 => PVTSHD_V1_VERSION,
            Self::V2 => PVTSHD_V2_VERSION,
            Self::V3 => PVTSHD_V3_VERSION,
            Self::V4 => PVTSHD_V4_VERSION,
        }
    }

    /// Canonical per-residue `struct_3d_f32` channel count (`6` for V1/V3/V4, `10` for V2).
    #[inline]
    #[must_use]
    pub const fn struct3d_channels(self) -> usize {
        match self {
            Self::V1 => STRUCT_3D_CHANNELS_V1,
            Self::V2 => STRUCT_3D_CHANNELS_V2,
            Self::V3 => STRUCT_3D_CHANNELS_V3,
            Self::V4 => STRUCT_3D_CHANNELS_V4,
        }
    }

    /// Returns `true` iff this shard format packs `State3Di-v2` into `col_flags_u8` (`V3` / `V4`).
    #[inline]
    #[must_use]
    pub const fn packs_state_3di(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }

    /// Strictly validates the `(magic, version, struct3d_channels)` cross-field tuple.
    #[inline]
    #[must_use]
    pub const fn from_header_tuple(
        magic: [u8; 8],
        version: u32,
        struct3d_channels: u16,
    ) -> Option<Self> {
        match (magic, version, struct3d_channels) {
            (PVTSHD_V1_MAGIC, PVTSHD_V1_VERSION, 6) => Some(Self::V1),
            (PVTSHD_V2_MAGIC, PVTSHD_V2_VERSION, 10) => Some(Self::V2),
            (PVTSHD_V3_MAGIC, PVTSHD_V3_VERSION, 6) => Some(Self::V3),
            (PVTSHD_V4_MAGIC, PVTSHD_V4_VERSION, 6) => Some(Self::V4),
            _ => None,
        }
    }
}

/// N-terminal column window (`0..70`) over which MSA aggregation restricts strictly to homologs
/// with `SoaBiophysView::has_intact_n_term == true` (`INV-TOPO-MSA-PARITY-1`,
/// `INV-W1C-TOPO-MSA-PARITY-2`, SSOT in `pvault_core::biophysics::pvtopo::types`).
pub const N_TERM_INTACT_WINDOW_AA: usize =
    pvault_core::biophysics::pvtopo::types::PVTOPO_N_TERM_INTACT_WINDOW_AA;

/// Default minimum precursor sequence length admitted into training shards.
pub const DEFAULT_MIN_SEQ_LEN: u16 = 20;

/// Default maximum precursor sequence length admitted into training shards
/// (matching `POOLED_EPISTASIS_MAX_QUERY_LEN`).
pub const DEFAULT_MAX_SEQ_LEN: u16 = 4_096;

/// Default maximum uncompressed byte budget per flushed `PVTSHD01` shard (`256 MiB`).
pub const DEFAULT_MAX_SHARD_BYTES: u64 = 256 * 1024 * 1024;

/// Sentinel value stored in `RawTopoRecord::cluster_id` / `sprot_cluster_id` when unmapped.
pub const UNMAPPED_CLUSTER_ID: u32 = u32::MAX;

/// Sentinel value stored in `RawTopoRecord::afdb_mean_plddt` when AFDB 3D features are absent.
pub const NO_AFDB_PLDDT_SENTINEL: u8 = 255;

/// Unknown/non-canonical amino acid index stored in `aa_u8` (`0..20` = canonical `Residue`).
pub const UNKNOWN_AA_U8: u8 = 20;

/// Number of deterministic `<30%`-ID cluster-stratified cross-validation folds.
pub const NUM_CV_FOLDS: usize = 5;

/// Closed 1-byte primary sorting & membrane-topology class (`0..=7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TopoProteinClass {
    Globular = 0,
    SecSpi = 1,
    SecSpii = 2,
    Tat = 3,
    Mtp = 4,
    Ctp = 5,
    AlphaTm = 6,
    BetaOmp = 7,
}

const _: () = assert!(core::mem::size_of::<TopoProteinClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoProteinClass>>() == 1);

impl TopoProteinClass {
    /// Total number of primary sorting/topology classes.
    pub const COUNT: usize = 8;

    /// All classes in canonical discriminant order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Globular,
        Self::SecSpi,
        Self::SecSpii,
        Self::Tat,
        Self::Mtp,
        Self::Ctp,
        Self::AlphaTm,
        Self::BetaOmp,
    ];

    /// Rarest-first stratification priority rank for 5-fold CV assignment (`0` = rarest).
    #[inline]
    #[must_use]
    pub const fn cv_rarity_rank(self) -> u8 {
        match self {
            Self::Tat => 0,
            Self::SecSpii => 1,
            Self::BetaOmp => 2,
            Self::Ctp => 3,
            Self::Mtp => 4,
            Self::SecSpi => 5,
            Self::AlphaTm => 6,
            Self::Globular => 7,
        }
    }

    /// Canonical `snake_case` / display name recorded in `manifest.json`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Globular => "Globular",
            Self::SecSpi => "Sec/SPI",
            Self::SecSpii => "Sec/SPII",
            Self::Tat => "Tat",
            Self::Mtp => "mTP",
            Self::Ctp => "cTP",
            Self::AlphaTm => "AlphaTM",
            Self::BetaOmp => "BetaOMP",
        }
    }

    /// Decodes a raw discriminant byte into [`Self`].
    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Globular),
            1 => Some(Self::SecSpi),
            2 => Some(Self::SecSpii),
            3 => Some(Self::Tat),
            4 => Some(Self::Mtp),
            5 => Some(Self::Ctp),
            6 => Some(Self::AlphaTm),
            7 => Some(Self::BetaOmp),
            _ => None,
        }
    }
}

/// Closed 1-byte provenance tier for supervision labels (`0..=5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LabelSourceTier {
    /// Strict Swiss-Prot / `UniProtKB` `ECO:0000269` experimental annotation (incl. `PE=1` pure `Globular`).
    Gold269 = 0,
    /// Curated non-rule `UniProtKB` (`ECO:0000305` strictly under `StrictV4`; legacy non-rule under `LegacyV2`).
    SilverNonRule = 1,
    /// Deterministic `RM-177` 3D membrane-slab supervision (`0` records under `PVTSHD03` / `StrictV4`).
    SilverSlab3d = 2,
    /// Reviewed prokaryotic `Sec/SPII` augmented via exact `+1 Cys` `[LVI][ASTVI][GAS]|C` lipobox verification.
    SilverLipoboxMotif = 3,
    /// Reviewed prokaryotic `Tat` augmented via Swiss-Prot `Tat-type signal` + conserved `RR` motif.
    SilverTatSprot = 4,
    /// Commercial-clean `MemProtMD` (`CC-BY-4.0`) Martini MD lipid-bilayer experimental PDB spans.
    GoldMemProtMd = 5,
}

const _: () = assert!(core::mem::size_of::<LabelSourceTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LabelSourceTier>>() == 1);

impl LabelSourceTier {
    /// Total number of label provenance tiers.
    pub const COUNT: usize = 6;

    /// All tiers in canonical discriminant order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Gold269,
        Self::SilverNonRule,
        Self::SilverSlab3d,
        Self::SilverLipoboxMotif,
        Self::SilverTatSprot,
        Self::GoldMemProtMd,
    ];

    /// Canonical string name for `manifest.json`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gold269 => "Gold269",
            Self::SilverNonRule => "SilverNonRule",
            Self::SilverSlab3d => "SilverSlab3d",
            Self::SilverLipoboxMotif => "SilverLipoboxMotif",
            Self::SilverTatSprot => "SilverTatSprot",
            Self::GoldMemProtMd => "GoldMemProtMd",
        }
    }

    /// Decodes a raw discriminant byte into [`Self`].
    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Gold269),
            1 => Some(Self::SilverNonRule),
            2 => Some(Self::SilverSlab3d),
            3 => Some(Self::SilverLipoboxMotif),
            4 => Some(Self::SilverTatSprot),
            5 => Some(Self::GoldMemProtMd),
            _ => None,
        }
    }
}

/// Closed 1-byte biological `tax.pvtax` lineage bucket (`0..=5`, `INV-TOPO-V4-LUPI-TAX6-6`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum LineageTax6 {
    #[default]
    Unknown = 0,
    EukNonPlastid = 1,
    EukPlastid = 2,
    BacGramNeg = 3,
    BacGramPos = 4,
    Arc = 5,
}

const _: () = assert!(core::mem::size_of::<LineageTax6>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LineageTax6>>() == 1);

impl LineageTax6 {
    /// Total number of biological lineage buckets.
    pub const COUNT: usize = 6;

    /// All 6 lineage buckets in canonical discriminant order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Unknown,
        Self::EukNonPlastid,
        Self::EukPlastid,
        Self::BacGramNeg,
        Self::BacGramPos,
        Self::Arc,
    ];

    /// Canonical string name persisted in `manifest.json`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::EukNonPlastid => "Euk_NonPlastid",
            Self::EukPlastid => "Euk_Plastid",
            Self::BacGramNeg => "Bac_GramNeg",
            Self::BacGramPos => "Bac_GramPos",
            Self::Arc => "Arc",
        }
    }

    /// Decodes a raw discriminant byte into [`Self`].
    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Unknown),
            1 => Some(Self::EukNonPlastid),
            2 => Some(Self::EukPlastid),
            3 => Some(Self::BacGramNeg),
            4 => Some(Self::BacGramPos),
            5 => Some(Self::Arc),
            _ => None,
        }
    }

    /// Returns the coarse 4-bucket superkingdom corresponding to this 6-bucket lineage.
    #[inline]
    #[must_use]
    pub const fn coarse_taxonomy(self) -> CoarseTaxonomy {
        match self {
            Self::Unknown => CoarseTaxonomy::Unknown,
            Self::EukNonPlastid | Self::EukPlastid => CoarseTaxonomy::Euk,
            Self::BacGramNeg | Self::BacGramPos => CoarseTaxonomy::Bac,
            Self::Arc => CoarseTaxonomy::Arc,
        }
    }
}

/// Closed commercial-permissive SPDX allowlist (`INV-DATA-LICENSE-ALLOWLIST-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CommercialSpdxLicense {
    CcBy40 = 1,
    Cc010 = 2,
}

const _: () = assert!(core::mem::size_of::<CommercialSpdxLicense>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CommercialSpdxLicense>>() == 1);

impl CommercialSpdxLicense {
    /// Fail-closed parser admitting strictly commercial-clean `CC-BY-4.0` and `CC0-1.0`.
    #[inline]
    #[must_use]
    pub fn parse_allowlisted(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "CC-BY-4.0" => Some(Self::CcBy40),
            "CC0-1.0" => Some(Self::Cc010),
            _ => None,
        }
    }

    /// Canonical SPDX identifier string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CcBy40 => "CC-BY-4.0",
            Self::Cc010 => "CC0-1.0",
        }
    }
}

/// Closed policy controlling `UniProtKB` evidence-tier admission (`INV-TOPO-V4-CLEAN-LABELS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EvidenceAdmissionPolicy {
    /// Strict `RM-194` v4: admits ONLY `ECO:0000269` (`Gold269`) and `ECO:0000305`
    /// (`SilverNonRule`), plus `GoldMemProtMd` and reviewed `SilverLipoboxMotif`/`SilverTatSprot`.
    #[default]
    StrictV4 = 1,
    /// Legacy v1/v2 admission (permits `SimilarityOrLegacy` `ECO:0000250`/unannotated `SilverNonRule`).
    LegacyV2 = 2,
}

const _: () = assert!(core::mem::size_of::<EvidenceAdmissionPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EvidenceAdmissionPolicy>>() == 1);

/// Closed policy controlling `RM-177` 3D membrane-slab (`SilverSlab3d`) label admission.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SilverSlabPolicy {
    /// Strictly disabled for BOTH `AFDB` and `PDB100` (`SilverSlab3d == 0`).
    #[default]
    Disabled = 1,
    /// Legacy `V1`/`V2` `RM-177` 3D membrane-slab admission (`PDB100` + `AFDB`).
    EnabledLegacy = 2,
    /// Commercial-clean `RM-197` v5 policy: `0` `AFDB` slab labels; admits experimental
    /// `CC0-1.0` `PDB100` `BetaOMP` barrels (`VDAC`/`TOM40`/`SAM50`/`TOC75` and bacterial OMPs)
    /// when `UniProtKB` `FT TRANSMEM` is absent or rule-only.
    PdbBetaOmpOnly = 3,
}

const _: () = assert!(core::mem::size_of::<SilverSlabPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SilverSlabPolicy>>() == 1);

/// Closed 1-byte coarse evolutionary superkingdom (`0..=3`), resolved via `tax.pvtax`.
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CoarseTaxonomy {
    #[default]
    Unknown = 0,
    Euk = 1,
    Bac = 2,
    Arc = 3,
}

const _: () = assert!(core::mem::size_of::<CoarseTaxonomy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CoarseTaxonomy>>() == 1);

impl CoarseTaxonomy {
    /// NCBI Taxonomy superkingdom IDs.
    pub const NCBI_BACTERIA: u32 = 2;
    pub const NCBI_ARCHAEA: u32 = 2_157;
    pub const NCBI_EUKARYOTA: u32 = 2_759;

    /// Maps an NCBI superkingdom `TaxId` (`2`, `2157`, `2759`) to [`Self`].
    #[inline]
    #[must_use]
    pub const fn from_superkingdom_id(sk: Option<u32>) -> Self {
        match sk {
            Some(Self::NCBI_EUKARYOTA) => Self::Euk,
            Some(Self::NCBI_BACTERIA) => Self::Bac,
            Some(Self::NCBI_ARCHAEA) => Self::Arc,
            _ => Self::Unknown,
        }
    }

    /// Returns `true` iff `self` is prokaryotic (`Bacteria` or `Archaea`).
    #[inline]
    #[must_use]
    pub const fn is_prokaryote(self) -> bool {
        matches!(self, Self::Bac | Self::Arc)
    }

    /// Canonical string label for `manifest.json`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::Euk => "Euk",
            Self::Bac => "Bac",
            Self::Arc => "Arc",
        }
    }
}

/// Closed 1-byte discriminator for which 3D modality supplied `RM-177` slab supervision.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlabSourceKind {
    #[default]
    None = 0,
    Pdb100 = 1,
    Afdb = 2,
}

const _: () = assert!(core::mem::size_of::<SlabSourceKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SlabSourceKind>>() == 1);

/// Closed 1-byte discriminator for the canonical `<30%`-ID deduplication cluster key source.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ClusterSourceKind {
    #[default]
    SingletonHash = 0,
    UniRef30 = 1,
    Sprot2503 = 2,
}

const _: () = assert!(core::mem::size_of::<ClusterSourceKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ClusterSourceKind>>() == 1);

/// Closed 1-byte policy governing MSA homolog extraction in `pvault-topo-train`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MsaExtractMode {
    /// Decode the protein's primary `uniref30_2601.pvault` cluster directly (fastest; skips
    /// secondary syncmer pooling on shallow/unmapped proteins).
    PrimaryCluster = 0,
    /// Exact production parity: use primary `uniref30_2601.pvault` cluster directly when
    /// `primary_neff >= 100.0`, and fall back to `Pass1Only` syncmer homolog pooling
    /// (excluding quarantined `UniRef30` clusters) when shallow or unmapped.
    #[default]
    PooledPass1 = 1,
}

const _: () = assert!(core::mem::size_of::<MsaExtractMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MsaExtractMode>>() == 1);

/// Per-protein biological feature & modality availability flags stored in `RawTopoRecord::presence_flags`.
pub mod presence_flags {
    pub const HAS_SEC_SPI: u16 = 1 << 0;
    pub const HAS_SEC_SPII: u16 = 1 << 1;
    pub const HAS_TAT: u16 = 1 << 2;
    pub const HAS_MTP: u16 = 1 << 3;
    pub const HAS_CTP: u16 = 1 << 4;
    pub const HAS_ALPHA_TM: u16 = 1 << 5;
    pub const HAS_BETA_OMP: u16 = 1 << 6;
    pub const HAS_ORIENTED_TOPO_DOM: u16 = 1 << 7;
    pub const HAS_EXACT_CLEAVAGE: u16 = 1 << 8;
    pub const HAS_3D_FEATURES: u16 = 1 << 9;
    pub const HAS_MSA_PROFILE: u16 = 1 << 10;
    pub const HAS_PDB_SLAB_LABEL: u16 = 1 << 11;
    pub const HAS_AFDB_SLAB_LABEL: u16 = 1 << 12;
    pub const HAS_INTRAMEM: u16 = 1 << 13;
    /// Set iff `cleavage_pos > 0` AND exact cleavage originates from `FtEvidenceTier::Gold269`
    /// (`ECO:0000269`) experimental evidence.
    pub const HAS_GOLD269_CLEAVAGE: u16 = 1 << 14;
    /// Set iff transmembrane spans originate from commercial-clean `MemProtMD` (`CC-BY-4.0`).
    pub const HAS_MEMPROTMD_LABEL: u16 = 1 << 15;

    /// Ordered `(bit_index, name)` descriptors serialized into `manifest.json`.
    pub const ALL_BITS: [(u8, &str); 16] = [
        (0, "HAS_SEC_SPI"),
        (1, "HAS_SEC_SPII"),
        (2, "HAS_TAT"),
        (3, "HAS_MTP"),
        (4, "HAS_CTP"),
        (5, "HAS_ALPHA_TM"),
        (6, "HAS_BETA_OMP"),
        (7, "HAS_ORIENTED_TOPO_DOM"),
        (8, "HAS_EXACT_CLEAVAGE"),
        (9, "HAS_3D_FEATURES"),
        (10, "HAS_MSA_PROFILE"),
        (11, "HAS_PDB_SLAB_LABEL"),
        (12, "HAS_AFDB_SLAB_LABEL"),
        (13, "HAS_INTRAMEM"),
        (14, "HAS_GOLD269_CLEAVAGE"),
        (15, "HAS_MEMPROTMD_LABEL"),
    ];
}

/// 10-compartment multi-label subcellular localization bitmask (`RawTopoRecord::loc10_mask`,
/// `PVTSHD04`, `INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
pub mod loc10_bits {
    use super::LineageTax6;

    pub const COUNT: usize = 10;

    pub const CYTOPLASM: u16 = 1 << 0;
    pub const NUCLEUS: u16 = 1 << 1;
    pub const EXTRACELLULAR: u16 = 1 << 2;
    pub const CELL_MEMBRANE: u16 = 1 << 3;
    pub const MITOCHONDRION: u16 = 1 << 4;
    pub const PLASTID: u16 = 1 << 5;
    pub const ER: u16 = 1 << 6;
    pub const GOLGI: u16 = 1 << 7;
    pub const LYSOSOME_VACUOLE: u16 = 1 << 8;
    pub const PEROXISOME: u16 = 1 << 9;

    /// Union of all 10 valid compartment bits (`0x03FF`); bits `10..=15` MUST be zero.
    pub const VALID_MASK: u16 = (1 << COUNT) - 1;

    /// Prokaryotic allowable `LOC10` mask (`Cytoplasm | Extracellular | CellMembrane`).
    pub const PROKARYOTE_MASK: u16 = CYTOPLASM | EXTRACELLULAR | CELL_MEMBRANE;

    /// Canonical compartment names in bit order `0..10`.
    pub const NAMES: [&str; COUNT] = [
        "Cytoplasm",
        "Nucleus",
        "Extracellular",
        "CellMembrane",
        "Mitochondrion",
        "Plastid",
        "Er",
        "Golgi",
        "LysosomeVacuole",
        "Peroxisome",
    ];

    /// Ordered `(bit_index, name)` descriptors serialized into `manifest.json`.
    pub const ALL_BITS: [(u8, &str); COUNT] = [
        (0, "Cytoplasm"),
        (1, "Nucleus"),
        (2, "Extracellular"),
        (3, "CellMembrane"),
        (4, "Mitochondrion"),
        (5, "Plastid"),
        (6, "Er"),
        (7, "Golgi"),
        (8, "LysosomeVacuole"),
        (9, "Peroxisome"),
    ];

    /// Exact `6 × 10` `LOC10_TAX_MASK` (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
    #[inline]
    #[must_use]
    pub const fn tax_mask(lineage: LineageTax6) -> u16 {
        match lineage {
            LineageTax6::Unknown | LineageTax6::EukPlastid => VALID_MASK,
            LineageTax6::EukNonPlastid => VALID_MASK & !PLASTID,
            LineageTax6::BacGramNeg | LineageTax6::BacGramPos | LineageTax6::Arc => PROKARYOTE_MASK,
        }
    }
}

/// 4-class multi-label `DeepLoc` 2.1 membrane-association bitmask (`RawTopoRecord::mem_assoc4_mask`,
/// `PVTSHD04`, `INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
pub mod mem_assoc4_bits {
    pub const COUNT: usize = 4;

    pub const SOLUBLE: u8 = 1 << 0;
    pub const TRANSMEMBRANE: u8 = 1 << 1;
    pub const PERIPHERAL: u8 = 1 << 2;
    pub const LIPID_ANCHORED: u8 = 1 << 3;

    /// Union of all 4 valid membrane-association bits (`0x0F`); bits `4..=7` MUST be zero.
    pub const VALID_MASK: u8 = (1 << COUNT) - 1;

    /// Canonical names in bit order `0..4`.
    pub const NAMES: [&str; COUNT] = ["Soluble", "Transmembrane", "Peripheral", "LipidAnchored"];

    /// Ordered `(bit_index, name)` descriptors serialized into `manifest.json`.
    pub const ALL_BITS: [(u8, &str); COUNT] = [
        (0, "Soluble"),
        (1, "Transmembrane"),
        (2, "Peripheral"),
        (3, "LipidAnchored"),
    ];
}

/// `PVTSHD04` supervision provenance & task-masking flags (`RawTopoRecord::v5_supervision_flags`).
pub mod v5_supervision_flags {
    /// Bit 0 (`0x01`): protein carries supervised CRF topology/sorting masks (`label_mask_u16`).
    pub const HAS_TOPOLOGY_CRF_LABEL: u8 = 1 << 0;
    /// Bit 1 (`0x02`): protein carries `ECO:0000269` `LOC10` multi-label supervision (`loc10_mask`).
    pub const HAS_LOC10_LABEL: u8 = 1 << 1;
    /// Bit 2 (`0x04`): protein carries `DeepLoc` 2.1 `MemAssoc4` supervision (`mem_assoc4_mask`).
    pub const HAS_MEM_ASSOC4_LABEL: u8 = 1 << 2;
    /// Bit 3 (`0x08`): protein is a partial-label gold `SP+TM` record (`0..cs` gold `Sec/SPI`,
    /// `cs..L` masked `ANY_MATURE`, `0` `ECO:0000255` TM boundaries).
    pub const IS_PARTIAL_GOLD_SP_TM: u8 = 1 << 3;
    /// Bit 4 (`0x10`): protein is a hard-negative cytosolic solenoid (`HEAT`/`ARM`/`ANK`/`TPR`/
    /// `WD40`) or long (`> 1,000 aa`) cytosolic chain (`Globular` CRF).
    pub const IS_HARD_NEG_SOLENOID: u8 = 1 << 4;

    /// Union of all 5 valid `v5_supervision_flags` bits (`0x1F`); bits `5..=7` MUST be zero.
    pub const VALID_MASK: u8 = 0x1F;

    /// Ordered `(bit_index, name)` descriptors serialized into `manifest.json`.
    pub const ALL_BITS: [(u8, &str); 5] = [
        (0, "HAS_TOPOLOGY_CRF_LABEL"),
        (1, "HAS_LOC10_LABEL"),
        (2, "HAS_MEM_ASSOC4_LABEL"),
        (3, "IS_PARTIAL_GOLD_SP_TM"),
        (4, "IS_HARD_NEG_SOLENOID"),
    ];
}

/// Per-column availability flag bits & `State3Di-v2` target packing stored in Section 5 (`col_flags_u8`).
pub mod col_flags {
    use super::State3Di;

    /// Bit 0: set iff `|E(c)| >= 2` positively weighted rows contribute to column `c` (`INV-TOPO-MSA-PARITY-1`).
    pub const HAS_MSA_COL: u8 = 1 << 0;
    /// Bit 1: set iff full-length AFDB 3D features populate column `c` (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`).
    pub const HAS_3D_COL: u8 = 1 << 1;
    /// Bit shift for `state_3di_plus1` in `PVTSHD03` (`bits 2..=6`, 5-bit field `0..=20`).
    pub const STATE_3DI_SHIFT: u8 = 2;
    /// 5-bit mask for `state_3di_plus1` after shifting right by [`STATE_3DI_SHIFT`].
    pub const STATE_3DI_VALUE_MASK: u8 = 0x1F;
    /// Maximum legal `state_3di_plus1` value (`20` = `State3Di::S19`; `0` = absent/unknown).
    pub const MAX_STATE_3DI_PLUS1: u8 = 20;
    /// Bit 7: reserved `0` in `PVTSHD03` (fail-closed if set).
    pub const RESERVED_BIT7_MASK: u8 = 1 << 7;

    /// Packs `(has_msa, has_3d, state_3di)` into one `PVTSHD03` `col_flags_u8` byte.
    /// Encodes `state_3di_plus1 = 0` whenever `!has_3d` or `state_3di == State3Di::Unknown`,
    /// and `1..=20` for `State3Di::S0..=S19`.
    #[inline]
    #[must_use]
    pub const fn pack_v3(has_msa: bool, has_3d: bool, state_3di: Option<State3Di>) -> u8 {
        let mut f = 0u8;
        if has_msa {
            f |= HAS_MSA_COL;
        }
        if has_3d {
            f |= HAS_3D_COL;
            if let Some(s) = state_3di {
                let raw = s.as_u8();
                if raw < 20 {
                    f |= (raw + 1) << STATE_3DI_SHIFT;
                }
            }
        }
        f
    }

    /// Extracts `state_3di_plus1` (`0..=31`) from a `col_flags_u8` byte.
    #[inline]
    #[must_use]
    pub const fn unpack_state_3di_plus1(flag: u8) -> u8 {
        (flag >> STATE_3DI_SHIFT) & STATE_3DI_VALUE_MASK
    }

    /// Validates a `PVTSHD03` `col_flags_u8` byte fail-closed: bit 7 MUST be `0`,
    /// `state_3di_plus1` MUST be `<= 20`, and non-zero `state_3di_plus1` requires `HAS_3D_COL`.
    #[inline]
    #[must_use]
    pub const fn is_valid_v3(flag: u8) -> bool {
        if (flag & RESERVED_BIT7_MASK) != 0 {
            return false;
        }
        let s3di = unpack_state_3di_plus1(flag);
        if s3di > MAX_STATE_3DI_PLUS1 {
            return false;
        }
        if s3di != 0 && (flag & HAS_3D_COL) == 0 {
            return false;
        }
        true
    }
}

/// Canonical 13-state graph-disjoint Linear-Chain CRF state space & transition grammar
/// (`INV-TOPO-CRF-SATISFIABLE-1`).
///
/// The $\alpha$-TM subgraph (`Inside`, `Outside`, `AlphaTmInToOut`, `AlphaTmOutToIn`) and the
/// $\beta$-OMP subgraph (`OmpPeriplasm`, `OmpOutside`, `BetaOmpInToOut`, `BetaOmpOutToIn`) share
/// **zero** directed edges, making chimeric $\alpha/\beta$ membrane paths mathematically
/// impossible in both the partition function $Z(\mathbf{x})$ and Viterbi decoding.
pub mod crf_state {
    /// Total number of biological CRF states.
    pub const NUM_STATES: usize = 13;

    pub const INSIDE_IDX: usize = 0;
    pub const OUTSIDE_IDX: usize = 1;
    pub const OMP_PERIPLASM_IDX: usize = 2;
    pub const OMP_OUTSIDE_IDX: usize = 3;
    pub const SEC_SPI_IDX: usize = 4;
    pub const SEC_SPII_IDX: usize = 5;
    pub const TAT_IDX: usize = 6;
    pub const MTP_IDX: usize = 7;
    pub const CTP_IDX: usize = 8;
    pub const ALPHA_TM_IN_TO_OUT_IDX: usize = 9;
    pub const ALPHA_TM_OUT_TO_IN_IDX: usize = 10;
    pub const BETA_OMP_IN_TO_OUT_IDX: usize = 11;
    pub const BETA_OMP_OUT_TO_IN_IDX: usize = 12;

    pub const INSIDE: u16 = 1 << INSIDE_IDX;
    pub const OUTSIDE: u16 = 1 << OUTSIDE_IDX;
    pub const OMP_PERIPLASM: u16 = 1 << OMP_PERIPLASM_IDX;
    pub const OMP_OUTSIDE: u16 = 1 << OMP_OUTSIDE_IDX;
    pub const SEC_SPI: u16 = 1 << SEC_SPI_IDX;
    pub const SEC_SPII: u16 = 1 << SEC_SPII_IDX;
    pub const TAT: u16 = 1 << TAT_IDX;
    pub const MTP: u16 = 1 << MTP_IDX;
    pub const CTP: u16 = 1 << CTP_IDX;
    pub const ALPHA_TM_IN_TO_OUT: u16 = 1 << ALPHA_TM_IN_TO_OUT_IDX;
    pub const ALPHA_TM_OUT_TO_IN: u16 = 1 << ALPHA_TM_OUT_TO_IN_IDX;
    pub const BETA_OMP_IN_TO_OUT: u16 = 1 << BETA_OMP_IN_TO_OUT_IDX;
    pub const BETA_OMP_OUT_TO_IN: u16 = 1 << BETA_OMP_OUT_TO_IN_IDX;

    /// Union of all 13 valid state bits (`0x1FFF`); bits `13..=15` MUST be `0`.
    pub const ALL_VALID_MASK: u16 = (1 << NUM_STATES) - 1;

    /// Union of all $\alpha$-TM loop states (`Inside | Outside`).
    pub const ALPHA_LOOP_MASK: u16 = INSIDE | OUTSIDE;
    /// Union of both $\alpha$-TM traversal directions.
    pub const ALPHA_TM_MASK: u16 = ALPHA_TM_IN_TO_OUT | ALPHA_TM_OUT_TO_IN;
    /// Partial-label wildcard over the entire $\alpha$-TM subgraph.
    pub const ALPHA_WILDCARD_MASK: u16 = ALPHA_LOOP_MASK | ALPHA_TM_MASK;

    /// Union of all $\beta$-OMP loop states (`OmpPeriplasm | OmpOutside`).
    pub const OMP_LOOP_MASK: u16 = OMP_PERIPLASM | OMP_OUTSIDE;
    /// Union of both $\beta$-OMP traversal directions.
    pub const BETA_OMP_MASK: u16 = BETA_OMP_IN_TO_OUT | BETA_OMP_OUT_TO_IN;
    /// Partial-label wildcard over the entire $\beta$-OMP subgraph.
    pub const OMP_WILDCARD_MASK: u16 = OMP_LOOP_MASK | BETA_OMP_MASK;

    /// Legal start states at residue `t = 0` (all 13 states; sorting states are strictly N-term anchored).
    pub const LEGAL_START_MASK: u16 = ALL_VALID_MASK;

    /// Legal end states at residue `t = L - 1` (all 8 non-sorting states).
    pub const LEGAL_END_MASK: u16 = ALPHA_WILDCARD_MASK | OMP_WILDCARD_MASK;

    /// Ordered state names exported into `manifest.json`.
    pub const STATE_NAMES: [&str; NUM_STATES] = [
        "Inside",
        "Outside",
        "OmpPeriplasm",
        "OmpOutside",
        "SecSpi",
        "SecSpii",
        "Tat",
        "Mtp",
        "Ctp",
        "AlphaTmInToOut",
        "AlphaTmOutToIn",
        "BetaOmpInToOut",
        "BetaOmpOutToIn",
    ];

    /// Outgoing legal transition bitmask `NEXT_STATES[u]` for each state `u in 0..13`.
    pub const NEXT_STATES: [u16; NUM_STATES] = [
        // 0: Inside -> Inside | AlphaTmInToOut
        INSIDE | ALPHA_TM_IN_TO_OUT,
        // 1: Outside -> Outside | AlphaTmOutToIn
        OUTSIDE | ALPHA_TM_OUT_TO_IN,
        // 2: OmpPeriplasm -> OmpPeriplasm | BetaOmpInToOut
        OMP_PERIPLASM | BETA_OMP_IN_TO_OUT,
        // 3: OmpOutside -> OmpOutside | BetaOmpOutToIn
        OMP_OUTSIDE | BETA_OMP_OUT_TO_IN,
        // 4: SecSpi -> SecSpi | Outside | OmpPeriplasm | AlphaTmOutToIn | BetaOmpInToOut
        SEC_SPI | OUTSIDE | OMP_PERIPLASM | ALPHA_TM_OUT_TO_IN | BETA_OMP_IN_TO_OUT,
        // 5: SecSpii -> SecSpii | Outside
        SEC_SPII | OUTSIDE,
        // 6: Tat -> Tat | Outside
        TAT | OUTSIDE,
        // 7: Mtp -> Mtp | Inside | Outside | AlphaTmInToOut | AlphaTmOutToIn (bipartite IMS/matrix)
        MTP | INSIDE | OUTSIDE | ALPHA_TM_IN_TO_OUT | ALPHA_TM_OUT_TO_IN,
        // 8: Ctp -> Ctp | Inside | Outside | AlphaTmInToOut | AlphaTmOutToIn (bipartite thylakoid/stroma)
        CTP | INSIDE | OUTSIDE | ALPHA_TM_IN_TO_OUT | ALPHA_TM_OUT_TO_IN,
        // 9: AlphaTmInToOut -> AlphaTmInToOut | Outside
        ALPHA_TM_IN_TO_OUT | OUTSIDE,
        // 10: AlphaTmOutToIn -> AlphaTmOutToIn | Inside
        ALPHA_TM_OUT_TO_IN | INSIDE,
        // 11: BetaOmpInToOut -> BetaOmpInToOut | OmpOutside
        BETA_OMP_IN_TO_OUT | OMP_OUTSIDE,
        // 12: BetaOmpOutToIn -> BetaOmpOutToIn | OmpPeriplasm
        BETA_OMP_OUT_TO_IN | OMP_PERIPLASM,
    ];
}

/// 24-byte section descriptor inside [`RawTopoShardHeader`].
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawTopoShardSectionDesc {
    /// 64-byte-aligned byte offset from start of shard file.
    pub offset: u64,
    /// Exact unpadded byte length of the section payload.
    pub byte_len: u64,
    /// CRC32C checksum over `bytes[offset .. offset + byte_len]`.
    pub crc32c: u32,
    /// Element byte width (`1`, `2`, `4`, or `64`).
    pub elem_size: u32,
}

const _: () = assert!(core::mem::size_of::<RawTopoShardSectionDesc>() == 24);
const _: () = assert!(core::mem::offset_of!(RawTopoShardSectionDesc, offset) == 0);
const _: () = assert!(core::mem::offset_of!(RawTopoShardSectionDesc, byte_len) == 8);
const _: () = assert!(core::mem::offset_of!(RawTopoShardSectionDesc, crc32c) == 16);
const _: () = assert!(core::mem::offset_of!(RawTopoShardSectionDesc, elem_size) == 20);

/// 256-byte (`4 × 64 B`) cache-line-aligned header at byte offset `0` of every `PVTSHD01` shard.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawTopoShardHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub shard_index: u32,
    pub num_records: u32,
    pub flags: u32,
    pub total_residues: u64,
    pub msa_channels: u16,
    pub struct3d_channels: u16,
    pub num_sections: u32,
    pub reserved: [u8; 20],
    /// CRC32C computed over bytes `[0..60]` followed by `[64..256]`.
    pub header_crc32c: u32,
    pub sections: [RawTopoShardSectionDesc; PVTSHD_NUM_SECTIONS],
}

const _: () = assert!(core::mem::size_of::<RawTopoShardHeader>() == 256);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, magic) == 0);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, version) == 8);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, shard_index) == 12);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, num_records) == 16);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, flags) == 20);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, total_residues) == 24);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, msa_channels) == 32);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, struct3d_channels) == 34);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, num_sections) == 36);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, reserved) == 40);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, header_crc32c) == 60);
const _: () = assert!(core::mem::offset_of!(RawTopoShardHeader, sections) == 64);

impl RawTopoShardHeader {
    /// Computes the canonical CRC32C over bytes `[0..60]` and `[64..256]` (excluding `header_crc32c`).
    #[must_use]
    pub fn compute_header_crc32c(&self) -> u32 {
        let raw = bytemuck::bytes_of(self);
        let crc = crc32c::crc32c(&raw[..60]);
        crc32c::crc32c_append(crc, &raw[64..256])
    }
}

/// 64-byte (`1 × 64 B` cache line) per-protein metadata record stored in `PVTSHD01` Section 0.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawTopoRecord {
    /// Starting 0-based residue offset in Sections 3..=7.
    pub res_offset: u64,
    /// Canonical `pvault_core::types::SeqHash64` of the full unprocessed precursor sequence.
    pub seq_hash64: u64,
    /// `uniref30_2601` `ClusterId` (`u32::MAX` if unmapped).
    pub cluster_id: u32,
    /// `sprot2503` `ClusterId` (`u32::MAX` if unmapped).
    pub sprot_cluster_id: u32,
    /// NCBI `TaxId` (`0` if unknown).
    pub tax_id: u32,
    /// Total valid positive-weight rows in the protein's MSA matrix (`>= 1`).
    pub msa_depth: u32,
    /// Ekeberg (2013) `80%`-ID effective depth (`>= 1.0`, finite).
    pub n_eff: f32,
    /// Winning `RM-177` 3D slab orientation score (dimensionless, `0.0` if no 3D slab applied, finite).
    pub slab_orientation_score: f32,
    /// Precursor sequence length `L` (`min_seq_len..=max_seq_len`).
    pub seq_len: u16,
    /// Exact 1-based last residue of N-terminal SP/TP (`0` if absent or unknown `1..?`).
    pub cleavage_pos: u16,
    /// Bitmask of [`presence_flags`].
    pub presence_flags: u16,
    /// Number of labeled $\alpha$-TM helices or $\beta$-OMP strands.
    pub tm_span_count: u16,
    /// Discriminant of [`TopoProteinClass`].
    pub primary_class: u8,
    /// Discriminant of [`LabelSourceTier`].
    pub label_tier: u8,
    /// Discriminant of [`CoarseTaxonomy`].
    pub coarse_tax: u8,
    /// Deterministic 5-fold `<30%`-ID cluster-stratified CV fold (`0..5`).
    pub cv_fold: u8,
    /// Mean AFDB `pLDDT` (`0..=100`, or `255` when no full-length AFDB 3D features exist).
    pub afdb_mean_plddt: u8,
    /// Discriminant of [`SlabSourceKind`].
    pub slab_source: u8,
    /// Discriminant of [`ClusterSourceKind`].
    pub cluster_source: u8,
    /// Discriminant of [`LineageTax6`] (`0..=5`; offset `55`).
    pub lineage_tax6: u8,
    /// `PVTSHD04` 10-compartment multi-label bitmask (`bits 0..10`; bits `10..15` zero; offset `56..58`).
    pub loc10_mask: u16,
    /// `PVTSHD04` 4-class `DeepLoc` 2.1 membrane-association bitmask (`bits 0..4`; bits `4..7` zero; offset `58`).
    pub mem_assoc4_mask: u8,
    /// `PVTSHD04` supervision & task-masking flags ([`v5_supervision_flags`]; offset `59`).
    pub v5_supervision_flags: u8,
    /// Zeroed reserved padding (offsets `60..64`; MUST be all zero in `PVTSHD04`).
    pub reserved_v4: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<RawTopoRecord>() == 64);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, res_offset) == 0);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, seq_hash64) == 8);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, cluster_id) == 16);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, sprot_cluster_id) == 20);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, tax_id) == 24);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, msa_depth) == 28);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, n_eff) == 32);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, slab_orientation_score) == 36);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, seq_len) == 40);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, cleavage_pos) == 42);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, presence_flags) == 44);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, tm_span_count) == 46);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, primary_class) == 48);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, label_tier) == 49);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, coarse_tax) == 50);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, cv_fold) == 51);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, afdb_mean_plddt) == 52);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, slab_source) == 53);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, cluster_source) == 54);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, lineage_tax6) == 55);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, loc10_mask) == 56);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, mem_assoc4_mask) == 58);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, v5_supervision_flags) == 59);
const _: () = assert!(core::mem::offset_of!(RawTopoRecord, reserved_v4) == 60);

/// Canonical cluster key used for `<30%`-ID cross-validation grouping (`INV-TOPO-CLUSTER-CV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CanonicalClusterKey {
    UniRef30(u32),
    Sprot2503(u32),
    Singleton(u64),
}

impl CanonicalClusterKey {
    /// Returns the matching 1-byte [`ClusterSourceKind`] discriminant.
    #[inline]
    #[must_use]
    pub const fn source_kind(self) -> ClusterSourceKind {
        match self {
            Self::UniRef30(_) => ClusterSourceKind::UniRef30,
            Self::Sprot2503(_) => ClusterSourceKind::Sprot2503,
            Self::Singleton(_) => ClusterSourceKind::SingletonHash,
        }
    }
}

/// Rounds `len` up to the next multiple of [`PVTSHD_SECTION_ALIGN`] (`64`).
const _: () = assert!(PVTSHD_SECTION_ALIGN == 64);

pub use pvault_core::wire::align_up_64;
