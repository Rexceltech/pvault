//! Exact Intact-Mass Proteoform Matcher, ESI `m/z` Ladder, Native-MS Holo Stoichiometry (`E30`),
//! and Deterministic Multi-Protease Digest, Blind-Spot Auditor & Variant-Panel Diff (`E31`)
//! (`pvault_core::biophysics::mass_spec`, `INV-MS-PROTEOFORM-1..3`, `INV-MS-DIGEST-1..2`).
//!
//! Pure-Rust, `wasm32-unknown-unknown`-clean analytical mass spectrometry engine built directly
//! atop the AME2020 / IUPAC 2021 / CODATA atomic weight SSOT in [`super::exact_mass`].

mod digest;
mod proteoform;
#[cfg(test)]
mod tests;

pub use self::digest::{
    BlindSpotSpanDto, DiagnosticPeptideRefDto, DigestPeptideDto, MAX_BLIND_SPOT_SPANS,
    MAX_DIAGNOSTIC_GROUPS_PER_VARIANT, MAX_RETURNED_PEPTIDES, ProteaseRecommendationDto,
    ProteolyticDigestReportDto, TargetSiteBlindSpotDto, VariantDiagnosticPeptideDiffDto,
    VariantDiagnosticPeptideGroupDto, VariantPanelDigestInput, compute_proteolytic_digest,
    compute_proteolytic_digest_with_isolation,
};
pub use self::proteoform::{
    EsiChargeLadderDto, EsiPeakDto, MAX_PROTEOFORM_MATCHES, MAX_PROTEOFORM_MATCHES_MCP_INLINE,
    NativeMsComplexRowDto, ProteoformMatchDto, ProteoformMatchParams, ProteoformModEntryDto,
    compute_esi_charge_ladder, compute_native_ms_stoichiometry, match_observed_intact_mass,
};

use super::exact_mass::{
    ATOMIC_AVG_C_DA, ATOMIC_AVG_H_DA, ATOMIC_AVG_N_DA, ATOMIC_AVG_O_DA, ATOMIC_AVG_P_DA,
    ATOMIC_AVG_S_DA, ATOMIC_AVG_SE_DA, ATOMIC_MONO_C_DA, ATOMIC_MONO_H_DA, ATOMIC_MONO_N_DA,
    ATOMIC_MONO_O_DA, ATOMIC_MONO_P_DA, ATOMIC_MONO_S_DA, ATOMIC_MONO_SE_DA, ElementalFormula,
    ExactMassSummaryDto, PROTON_MASS_DA, residue_dehydrated_atoms, round_mass_da_4dp,
};
use crate::types::{CofactorCode, Residue};
use serde::{Deserialize, Serialize};
use std::fmt::{self, Write as _};

/// Maximum sequence length accepted by mass-spectrometry analysis (`16,384 aa`).
pub const MAX_MS_SEQUENCE_LEN: usize = 16_384;
/// Maximum finite Dalton tolerance (`1,000.0 Da`, prevents unbounded candidate expansion).
pub const MAX_MS_TOLERANCE_DA: f64 = 1_000.0;
/// Maximum finite ppm tolerance (`50,000.0 ppm = 5%`, prevents `>= 1e6` degeneracy).
pub const MAX_MS_TOLERANCE_PPM: f64 = 50_000.0;
/// Default intact-mass matching tolerance under [`MassBasis::Average`] (`±1.5 Da`).
pub const DEFAULT_AVERAGE_TOLERANCE_DA: f64 = 1.5;
/// Default intact-mass matching tolerance under [`MassBasis::Monoisotopic`] (`±20.0 ppm`).
pub const DEFAULT_MONOI_TOLERANCE_PPM: f64 = 20.0;
/// Maximum oligomer copy count modeled in the native-MS stoichiometry table (`1..=12`).
pub const MAX_MS_OLIGOMER_COPIES: u8 = 12;
/// Maximum cofactor binding entries per request.
pub const MAX_MS_COFACTOR_SPECS: usize = 32;
/// Maximum copies of a single cofactor per monomer (`1..=16`).
pub const MAX_MS_COFACTOR_COPIES_PER_MONOMER: u8 = 16;
/// Maximum missed cleavages supported by the proteolytic digest engine (`0..=2`).
pub const MAX_MS_MISSED_CLEAVAGES: u8 = 2;
/// Maximum detectable LC-MS peptide upper length bound (`200 aa`).
pub const MAX_MS_DETECTABLE_WINDOW_AA: u16 = 200;
/// Default minimum detectable bottom-up LC-MS peptide length (`5 aa`).
pub const DEFAULT_DETECTABLE_MIN_AA: u16 = 5;
/// Default maximum detectable bottom-up LC-MS peptide length (`40 aa`).
pub const DEFAULT_DETECTABLE_MAX_AA: u16 = 40;
/// Maximum target site positions audited for blind spots per request.
pub const MAX_MS_TARGET_POSITIONS: usize = 256;
/// Maximum variant specs evaluated per panel diff request (`128`, matching batch leaderboard).
pub const MAX_MS_VARIANTS: usize = crate::epistasis::MAX_CONSTRUCT_BATCH_SIZE;
/// N-terminal window length (`40 aa`) scanned for Geoghegan et al. (1999) poly-His gluconoylation.
pub const N_TERM_HIS_TAG_WINDOW_AA: usize = 40;

// AME2020 / IUPAC 2021 metal atomic weights (compile-time SSOT for native-MS cofactors).
const ATOMIC_MONO_MG_DA: f64 = 23.985_041_697;
const ATOMIC_AVG_MG_DA: f64 = 24.305;
const ATOMIC_MONO_CA_DA: f64 = 39.962_590_863;
const ATOMIC_AVG_CA_DA: f64 = 40.078;
const ATOMIC_MONO_FE_DA: f64 = 55.934_936_33;
const ATOMIC_AVG_FE_DA: f64 = 55.845;
const ATOMIC_MONO_ZN_DA: f64 = 63.929_142_01;
const ATOMIC_AVG_ZN_DA: f64 = 65.38;

/// Closed 1-byte neutral mass calculation basis (`size_of::<Option<MassBasis>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MassBasis {
    #[default]
    Average = 1,
    Monoisotopic = 2,
}

const _: () = assert!(core::mem::size_of::<MassBasis>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MassBasis>>() == 1);

impl MassBasis {
    /// Parses a case-insensitive mass basis token (`"average"` / `"avg"` or `"monoisotopic"` / `"mono"`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "average" | "avg" => Some(Self::Average),
            "monoisotopic" | "mono" => Some(Self::Monoisotopic),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Average => "average",
            Self::Monoisotopic => "monoisotopic",
        }
    }
}

/// Closed 1-byte biological sequence frame discriminator (`size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MassSpecSequenceFrame {
    #[default]
    Expressed = 1,
    Mature = 2,
}

const _: () = assert!(core::mem::size_of::<MassSpecSequenceFrame>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MassSpecSequenceFrame>>() == 1);

/// Closed 1-byte intact-mass proteoform modification tag (`size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ProteoformModKind {
    Unmodified = 1,
    Met1Excision = 2,
    HisTagGluconoylation = 3,
    HisTagPhosphogluconoylation = 4,
    NTermAcetylation = 5,
    NTermPyroGluFromQ = 6,
    NTermPyroGluFromE = 7,
    CTermLysClip = 8,
    DisulfideOxidation = 9,
    MetOxidation = 10,
    AsnGlnDeamidation = 11,
    NTermProteolyticClip = 12,
    CTermProteolyticClip = 13,
}

const _: () = assert!(core::mem::size_of::<ProteoformModKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ProteoformModKind>>() == 1);

impl ProteoformModKind {
    /// Short deterministic code token used to construct canonical proteoform `variant_code`s.
    #[inline]
    #[must_use]
    pub const fn short_code(self) -> &'static str {
        match self {
            Self::Unmodified => "INTACT",
            Self::Met1Excision => "-Met1",
            Self::HisTagGluconoylation => "+Gluconoyl",
            Self::HisTagPhosphogluconoylation => "+Phosphogluconoyl",
            Self::NTermAcetylation => "+Ac",
            Self::NTermPyroGluFromQ => "pyroQ",
            Self::NTermPyroGluFromE => "pyroE",
            Self::CTermLysClip => "-LysC",
            Self::DisulfideOxidation => "-SS",
            Self::MetOxidation => "+Ox",
            Self::AsnGlnDeamidation => "+Deam",
            Self::NTermProteolyticClip => "N-clip",
            Self::CTermProteolyticClip => "C-clip",
        }
    }
}

/// Closed 1-byte canonical native-MS cofactor catalog (`size_of::<Option<_>>() == 1`).
///
/// Neutral monoisotopic and IUPAC average masses are computed at compile time directly from
/// AME2020 / IUPAC 2021 atomic weight constants (`INV-MS-PROTEOFORM-1`, `INV-MS-PROTEOFORM-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NativeMsCofactorKind {
    Zn = 1,
    Mg = 2,
    Ca = 3,
    Fe2S2 = 4,
    Fe4S4 = 5,
    HemeB = 6,
    Nad = 7,
    Fad = 8,
    Fmn = 9,
    Atp = 10,
    Gdp = 11,
}

const _: () = assert!(core::mem::size_of::<NativeMsCofactorKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<NativeMsCofactorKind>>() == 1);

const fn organic_cofactor_mono_da(
    carbon: u32,
    hydrogen: u32,
    nitrogen: u32,
    oxygen: u32,
    phosphorus: u32,
    iron: u32,
) -> f64 {
    (carbon as f64) * ATOMIC_MONO_C_DA
        + (hydrogen as f64) * ATOMIC_MONO_H_DA
        + (nitrogen as f64) * ATOMIC_MONO_N_DA
        + (oxygen as f64) * ATOMIC_MONO_O_DA
        + (phosphorus as f64) * ATOMIC_MONO_P_DA
        + (iron as f64) * ATOMIC_MONO_FE_DA
}

const fn organic_cofactor_avg_da(
    carbon: u32,
    hydrogen: u32,
    nitrogen: u32,
    oxygen: u32,
    phosphorus: u32,
    iron: u32,
) -> f64 {
    (carbon as f64) * ATOMIC_AVG_C_DA
        + (hydrogen as f64) * ATOMIC_AVG_H_DA
        + (nitrogen as f64) * ATOMIC_AVG_N_DA
        + (oxygen as f64) * ATOMIC_AVG_O_DA
        + (phosphorus as f64) * ATOMIC_AVG_P_DA
        + (iron as f64) * ATOMIC_AVG_FE_DA
}

impl NativeMsCofactorKind {
    /// All 11 canonical native-MS cofactors in discriminant order.
    pub const ALL: [Self; 11] = [
        Self::Zn,
        Self::Mg,
        Self::Ca,
        Self::Fe2S2,
        Self::Fe4S4,
        Self::HemeB,
        Self::Nad,
        Self::Fad,
        Self::Fmn,
        Self::Atp,
        Self::Gdp,
    ];

    /// Parses a wwPDB CCD code or common display label into a [`NativeMsCofactorKind`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "ZN" | "ZN2+" | "ZINC" => Some(Self::Zn),
            "MG" | "MG2+" | "MAGNESIUM" => Some(Self::Mg),
            "CA" | "CA2+" | "CALCIUM" => Some(Self::Ca),
            "FES" | "FE2S2" | "2FE-2S" | "[2FE-2S]" => Some(Self::Fe2S2),
            "SF4" | "F4S" | "FE4S4" | "4FE-4S" | "[4FE-4S]" => Some(Self::Fe4S4),
            "HEM" | "HEB" | "HEME" | "HEME_B" | "HEMEB" | "HEME B" => Some(Self::HemeB),
            "NAD" | "NAD+" | "NAI" => Some(Self::Nad),
            "FAD" => Some(Self::Fad),
            "FMN" => Some(Self::Fmn),
            "ATP" => Some(Self::Atp),
            "GDP" => Some(Self::Gdp),
            _ => None,
        }
    }

    /// Maps a `.p3d` `PV3DCOF2` [`CofactorCode`] into a canonical [`NativeMsCofactorKind`].
    #[inline]
    #[must_use]
    pub fn from_cofactor_code(code: CofactorCode) -> Option<Self> {
        Self::parse(code.as_str())
    }

    /// Canonical display label for native-MS stoichiometry tables.
    #[inline]
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Zn => "Zn2+",
            Self::Mg => "Mg2+",
            Self::Ca => "Ca2+",
            Self::Fe2S2 => "Fe2S2",
            Self::Fe4S4 => "Fe4S4",
            Self::HemeB => "Heme B",
            Self::Nad => "NAD+",
            Self::Fad => "FAD",
            Self::Fmn => "FMN",
            Self::Atp => "ATP",
            Self::Gdp => "GDP",
        }
    }

    /// Exact neutral monoisotopic cofactor mass in Daltons (AME2020 / IUPAC 2021).
    #[inline]
    #[must_use]
    pub const fn monoisotopic_mass_da(self) -> f64 {
        match self {
            Self::Zn => ATOMIC_MONO_ZN_DA,
            Self::Mg => ATOMIC_MONO_MG_DA,
            Self::Ca => ATOMIC_MONO_CA_DA,
            Self::Fe2S2 => 2.0 * ATOMIC_MONO_FE_DA + 2.0 * ATOMIC_MONO_S_DA,
            Self::Fe4S4 => 4.0 * ATOMIC_MONO_FE_DA + 4.0 * ATOMIC_MONO_S_DA,
            // Heme B (protoporphyrin IX Fe): C34H32FeN4O4
            Self::HemeB => organic_cofactor_mono_da(34, 32, 4, 4, 0, 1),
            // NAD+ neutral zwitterion: C21H27N7O14P2
            Self::Nad => organic_cofactor_mono_da(21, 27, 7, 14, 2, 0),
            // FAD: C27H33N9O15P2
            Self::Fad => organic_cofactor_mono_da(27, 33, 9, 15, 2, 0),
            // FMN: C17H21N4O9P
            Self::Fmn => organic_cofactor_mono_da(17, 21, 4, 9, 1, 0),
            // ATP: C10H16N5O13P3
            Self::Atp => organic_cofactor_mono_da(10, 16, 5, 13, 3, 0),
            // GDP: C10H15N5O11P2
            Self::Gdp => organic_cofactor_mono_da(10, 15, 5, 11, 2, 0),
        }
    }

    /// Exact neutral standard average cofactor mass in Daltons (IUPAC).
    #[inline]
    #[must_use]
    pub const fn average_mass_da(self) -> f64 {
        match self {
            Self::Zn => ATOMIC_AVG_ZN_DA,
            Self::Mg => ATOMIC_AVG_MG_DA,
            Self::Ca => ATOMIC_AVG_CA_DA,
            Self::Fe2S2 => 2.0 * ATOMIC_AVG_FE_DA + 2.0 * ATOMIC_AVG_S_DA,
            Self::Fe4S4 => 4.0 * ATOMIC_AVG_FE_DA + 4.0 * ATOMIC_AVG_S_DA,
            Self::HemeB => organic_cofactor_avg_da(34, 32, 4, 4, 0, 1),
            Self::Nad => organic_cofactor_avg_da(21, 27, 7, 14, 2, 0),
            Self::Fad => organic_cofactor_avg_da(27, 33, 9, 15, 2, 0),
            Self::Fmn => organic_cofactor_avg_da(17, 21, 4, 9, 1, 0),
            Self::Atp => organic_cofactor_avg_da(10, 16, 5, 13, 3, 0),
            Self::Gdp => organic_cofactor_avg_da(10, 15, 5, 11, 2, 0),
        }
    }
}

/// Closed 1-byte canonical analytical LC-MS proteolytic enzyme / chemical cleavage selector
/// (`size_of == 1`, `Option == 1`, distinct from terminal cassette `ProteaseKind`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DigestProteaseKind {
    Trypsin = 1,
    LysC = 2,
    Chymotrypsin = 3,
    GluC = 4,
    AspN = 5,
    ArgC = 6,
    CnBr = 7,
}

const _: () = assert!(core::mem::size_of::<DigestProteaseKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DigestProteaseKind>>() == 1);

impl DigestProteaseKind {
    /// All 7 canonical proteases in deterministic discriminant order.
    pub const ALL: [Self; 7] = [
        Self::Trypsin,
        Self::LysC,
        Self::Chymotrypsin,
        Self::GluC,
        Self::AspN,
        Self::ArgC,
        Self::CnBr,
    ];

    /// Parses canonical wire tokens and standard CLI/user aliases (`lysc`, `lys_c`, `lys-c`, etc.).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "trypsin" => Some(Self::Trypsin),
            "lys_c" | "lysc" | "lys-c" => Some(Self::LysC),
            "chymotrypsin" => Some(Self::Chymotrypsin),
            "glu_c" | "gluc" | "glu-c" | "v8" => Some(Self::GluC),
            "asp_n" | "aspn" | "asp-n" => Some(Self::AspN),
            "arg_c" | "argc" | "arg-c" => Some(Self::ArgC),
            "cn_br" | "cnbr" | "cn-br" | "cyanogen_bromide" => Some(Self::CnBr),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Trypsin => "trypsin",
            Self::LysC => "lys_c",
            Self::Chymotrypsin => "chymotrypsin",
            Self::GluC => "glu_c",
            Self::AspN => "asp_n",
            Self::ArgC => "arg_c",
            Self::CnBr => "cn_br",
        }
    }
}

/// Closed 1-byte LC-MS blind-spot classification (`size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BlindSpotReason {
    TooShort = 1,
    TooLong = 2,
}

const _: () = assert!(core::mem::size_of::<BlindSpotReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<BlindSpotReason>>() == 1);

/// Closed 1-byte LC-MS diagnostic peptide resolution classification ordered best-to-worst
/// (`size_of::<Option<_>>() == 1`, `INV-MS-DIGEST-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum VariantMsResolutionClass {
    Resolvable = 1,
    NearIsobaricDeamidationOverlap = 2,
    NearIsobaricQVsK = 3,
    IsobaricExact = 4,
}

const _: () = assert!(core::mem::size_of::<VariantMsResolutionClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VariantMsResolutionClass>>() == 1);

/// Stack-allocated (`28 B`) neutral elemental formula supporting phosphorus (`P`) alongside
/// `C, H, N, O, S, Se` for intact-mass proteoforms including $\alpha$-N-6-phosphogluconoylation
/// (`+C6H11O9P`, `INV-MS-PROTEOFORM-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ProteoformFormula {
    pub c: u32,
    pub h: u32,
    pub n: u32,
    pub o: u32,
    pub p: u32,
    pub s: u32,
    pub se: u32,
}

const _: () = assert!(core::mem::size_of::<ProteoformFormula>() == 28);

impl From<ElementalFormula> for ProteoformFormula {
    #[inline]
    fn from(f: ElementalFormula) -> Self {
        Self {
            c: f.c,
            h: f.h,
            n: f.n,
            o: f.o,
            p: 0,
            s: f.s,
            se: f.se,
        }
    }
}

impl ProteoformFormula {
    /// Exact neutral monoisotopic mass in IEEE-754 `f64` Daltons (AME2020 / IUPAC 2021).
    #[inline]
    #[must_use]
    pub fn monoisotopic_mass_da(self) -> f64 {
        f64::from(self.c) * ATOMIC_MONO_C_DA
            + f64::from(self.h) * ATOMIC_MONO_H_DA
            + f64::from(self.n) * ATOMIC_MONO_N_DA
            + f64::from(self.o) * ATOMIC_MONO_O_DA
            + f64::from(self.p) * ATOMIC_MONO_P_DA
            + f64::from(self.s) * ATOMIC_MONO_S_DA
            + f64::from(self.se) * ATOMIC_MONO_SE_DA
    }

    /// Exact neutral standard average mass in IEEE-754 `f64` Daltons (IUPAC / `ExPASy`).
    #[inline]
    #[must_use]
    pub fn average_mass_da(self) -> f64 {
        f64::from(self.c) * ATOMIC_AVG_C_DA
            + f64::from(self.h) * ATOMIC_AVG_H_DA
            + f64::from(self.n) * ATOMIC_AVG_N_DA
            + f64::from(self.o) * ATOMIC_AVG_O_DA
            + f64::from(self.p) * ATOMIC_AVG_P_DA
            + f64::from(self.s) * ATOMIC_AVG_S_DA
            + f64::from(self.se) * ATOMIC_AVG_SE_DA
    }

    /// Evaluates neutral mass in Daltons under `basis`.
    #[inline]
    #[must_use]
    pub fn mass_da(self, basis: MassBasis) -> f64 {
        match basis {
            MassBasis::Average => self.average_mass_da(),
            MassBasis::Monoisotopic => self.monoisotopic_mass_da(),
        }
    }

    /// Formats canonical Hill (1900) notation (`C`, `H`, then `N`, `O`, `P`, `S`, `Se`
    /// alphabetically), omitting zero counts and omitting the numeral `1`.
    #[must_use]
    pub fn to_hill_string(self) -> String {
        let mut out = String::with_capacity(36);
        for (sym, count) in [
            ("C", self.c),
            ("H", self.h),
            ("N", self.n),
            ("O", self.o),
            ("P", self.p),
            ("S", self.s),
            ("Se", self.se),
        ] {
            if count > 0 {
                out.push_str(sym);
                if count > 1 {
                    let _ = write!(out, "{count}");
                }
            }
        }
        out
    }
}

/// Bound cofactor stoichiometry specification per monomer for native-MS complex mass calculation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NativeMsCofactorBindingSpec {
    pub kind: NativeMsCofactorKind,
    #[serde(default = "default_cofactor_copies")]
    pub copies_per_monomer: u8,
}

const fn default_cofactor_copies() -> u8 {
    1
}

const fn default_true() -> bool {
    true
}

const fn default_detectable_min_aa() -> u16 {
    DEFAULT_DETECTABLE_MIN_AA
}

const fn default_detectable_max_aa() -> u16 {
    DEFAULT_DETECTABLE_MAX_AA
}

/// Cohesive standalone request ADT for `E30` + `E31` LC-MS & proteolytic digest analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MassSpecAnalysisRequest {
    pub sequence: String,
    #[serde(default)]
    pub observed_mass_da: Option<f64>,
    #[serde(default)]
    pub mass_basis: MassBasis,
    #[serde(default)]
    pub tolerance_da: Option<f64>,
    #[serde(default)]
    pub tolerance_ppm: Option<f64>,
    #[serde(default)]
    pub max_disulfides: Option<u16>,
    #[serde(default)]
    pub has_his_tag: Option<bool>,
    #[serde(default = "default_true")]
    pub allow_met1_excision: bool,
    #[serde(default)]
    pub oligomer_copies: Option<u8>,
    #[serde(default)]
    pub cofactors: Vec<NativeMsCofactorBindingSpec>,
    #[serde(default)]
    pub digest_protease: Option<DigestProteaseKind>,
    #[serde(default)]
    pub missed_cleavages: u8,
    #[serde(default = "default_true")]
    pub carbamidomethyl_cys: bool,
    #[serde(default = "default_detectable_min_aa")]
    pub detectable_min_aa: u16,
    #[serde(default = "default_detectable_max_aa")]
    pub detectable_max_aa: u16,
    #[serde(default)]
    pub target_positions_1based: Vec<u16>,
    #[serde(default)]
    pub variants: Vec<String>,
}

impl Default for MassSpecAnalysisRequest {
    fn default() -> Self {
        Self {
            sequence: String::new(),
            observed_mass_da: None,
            mass_basis: MassBasis::Average,
            tolerance_da: None,
            tolerance_ppm: None,
            max_disulfides: None,
            has_his_tag: None,
            allow_met1_excision: true,
            oligomer_copies: None,
            cofactors: Vec::new(),
            digest_protease: None,
            missed_cleavages: 0,
            carbamidomethyl_cys: true,
            detectable_min_aa: DEFAULT_DETECTABLE_MIN_AA,
            detectable_max_aa: DEFAULT_DETECTABLE_MAX_AA,
            target_positions_1based: Vec::new(),
            variants: Vec::new(),
        }
    }
}

/// Unified `E30` + `E31` mass-spectrometry analysis response DTO shared across CLI, REST, SDK,
/// MCP, and WASM/Web Workbench.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MassSpecAnalysisDto {
    pub seq_len: usize,
    pub exact_mass: ExactMassSummaryDto,
    pub mass_basis: MassBasis,
    pub has_his_tag_detected: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub proteoform_matches: Vec<ProteoformMatchDto>,
    pub esi_ladder: EsiChargeLadderDto,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_ms_stoichiometry: Vec<NativeMsComplexRowDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<ProteolyticDigestReportDto>,
}

/// Fail-closed validation error returned by mass-spectrometry entry points.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MassSpecError {
    EmptySequence,
    SequenceTooLong {
        len: usize,
        max: usize,
    },
    InvalidResidue {
        ch: char,
        position_1based: usize,
    },
    AmbiguousResidue {
        ch: char,
        position_1based: usize,
    },
    InvalidObservedMass(String),
    InvalidTolerance(String),
    InvalidMaxDisulfides {
        requested: u16,
        max_possible: u16,
    },
    InvalidOligomerCopies(u8),
    TooManyCofactors {
        count: usize,
        max: usize,
    },
    InvalidCofactorCopies {
        kind: NativeMsCofactorKind,
        copies: u8,
    },
    InvalidMissedCleavages(u8),
    InvalidDetectableWindow {
        min_aa: u16,
        max_aa: u16,
    },
    TooManyTargetPositions {
        count: usize,
        max: usize,
    },
    InvalidTargetPosition {
        pos_1based: u16,
        seq_len: usize,
    },
    TooManyVariants {
        count: usize,
        max: usize,
    },
    InvalidVariant {
        index: usize,
        message: String,
    },
    FormulaOverflow,
}

impl fmt::Display for MassSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySequence => {
                f.write_str("sequence must contain at least 1 unambiguous amino acid residue")
            }
            Self::SequenceTooLong { len, max } => {
                write!(f, "sequence length ({len} aa) exceeds maximum ({max} aa)")
            }
            Self::InvalidResidue {
                ch,
                position_1based,
            } => write!(
                f,
                "invalid amino acid character '{ch}' at 1-based position {position_1based}"
            ),
            Self::AmbiguousResidue {
                ch,
                position_1based,
            } => write!(
                f,
                "ambiguous amino acid '{ch}' at 1-based position {position_1based}; exact mass-spec requires unambiguous IUPAC residues (A-Y, U, O)"
            ),
            Self::InvalidObservedMass(msg) | Self::InvalidTolerance(msg) => f.write_str(msg),
            Self::InvalidMaxDisulfides {
                requested,
                max_possible,
            } => write!(
                f,
                "max_disulfides ({requested}) exceeds cys_count / 2 ({max_possible})"
            ),
            Self::InvalidOligomerCopies(n) => write!(
                f,
                "oligomer_copies ({n}) must be in 1..={MAX_MS_OLIGOMER_COPIES}"
            ),
            Self::TooManyCofactors { count, max } => {
                write!(f, "cofactors count ({count}) exceeds maximum ({max})")
            }
            Self::InvalidCofactorCopies { kind, copies } => write!(
                f,
                "cofactor '{}' copies_per_monomer ({copies}) must be in 1..={MAX_MS_COFACTOR_COPIES_PER_MONOMER}",
                kind.display_label()
            ),
            Self::InvalidMissedCleavages(mc) => write!(
                f,
                "missed_cleavages ({mc}) must be in 0..={MAX_MS_MISSED_CLEAVAGES}"
            ),
            Self::InvalidDetectableWindow { min_aa, max_aa } => write!(
                f,
                "invalid detectable window [{min_aa}, {max_aa}]; require 1 <= detectable_min_aa <= detectable_max_aa <= {MAX_MS_DETECTABLE_WINDOW_AA}"
            ),
            Self::TooManyTargetPositions { count, max } => {
                write!(
                    f,
                    "target_positions_1based count ({count}) exceeds maximum ({max})"
                )
            }
            Self::InvalidTargetPosition {
                pos_1based,
                seq_len,
            } => write!(
                f,
                "target position {pos_1based} is out of bounds for sequence length {seq_len} (expected 1..={seq_len})"
            ),
            Self::TooManyVariants { count, max } => {
                write!(f, "variants count ({count}) exceeds maximum ({max})")
            }
            Self::InvalidVariant { index, message } => {
                write!(f, "variant[{}]: {message}", index + 1)
            }
            Self::FormulaOverflow => f.write_str("elemental stoichiometry integer overflow"),
        }
    }
}

impl std::error::Error for MassSpecError {}

/// Parses a single-chain IUPAC sequence (optionally stripping a single leading FASTA header line
/// `>...` and whitespace) strictly into unambiguous [`Residue`] values (`A..=Y`, `U`, `O`).
/// Fails closed on empty sequences, length `> MAX_MS_SEQUENCE_LEN`, non-AA characters, or
/// ambiguous residues (`B/Z/J/X`) (`INV-MS-PROTEOFORM-1`).
pub fn parse_unambiguous_ms_sequence(raw: &str) -> Result<Vec<Residue>, MassSpecError> {
    let trimmed = crate::epistasis::trim_bom_and_whitespace(raw);
    if trimmed.is_empty() {
        return Err(MassSpecError::EmptySequence);
    }
    let mut out = Vec::with_capacity(trimmed.len().min(MAX_MS_SEQUENCE_LEN));
    let mut header_seen = false;
    for (line_idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if l.starts_with('>') {
            if line_idx == 0 && !header_seen {
                header_seen = true;
                continue;
            }
            return Err(MassSpecError::InvalidResidue {
                ch: '>',
                position_1based: out.len() + 1,
            });
        }
        for b in l.bytes() {
            if b.is_ascii_whitespace() {
                continue;
            }
            let pos = out.len() + 1;
            let Some(res) = Residue::from_ascii(b) else {
                return Err(MassSpecError::InvalidResidue {
                    ch: char::from(b),
                    position_1based: pos,
                });
            };
            if residue_dehydrated_atoms(res).is_none() {
                return Err(MassSpecError::AmbiguousResidue {
                    ch: char::from(b.to_ascii_uppercase()),
                    position_1based: pos,
                });
            }
            if out.len() >= MAX_MS_SEQUENCE_LEN {
                return Err(MassSpecError::SequenceTooLong {
                    len: out.len() + 1,
                    max: MAX_MS_SEQUENCE_LEN,
                });
            }
            out.push(res);
        }
    }
    if out.is_empty() {
        return Err(MassSpecError::EmptySequence);
    }
    Ok(out)
}

/// Detects an N-terminal poly-His tag (`H{4,}` starting within `0..40.min(L)`) strictly per
/// Geoghegan et al. (1999) for $\alpha$-N-6-(phospho)gluconoylation gating (`INV-MS-PROTEOFORM-2`).
#[must_use]
pub fn detect_n_terminal_his_tag(residues: &[Residue]) -> bool {
    let limit = residues.len().min(N_TERM_HIS_TAG_WINDOW_AA);
    let mut run = 0usize;
    for &r in &residues[..limit] {
        if r == Residue::H {
            run += 1;
            if run >= 4 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

/// Cohesive parameter bundle for Stage-0 fail-fast scalar validation (`INV-MS-AUDIT-FRAME-AND-ZERO-OVERHEAD-3`).
#[derive(Copy, Clone, Debug)]
pub struct MassSpecScalarValidation<'a> {
    pub observed_mass_da: Option<f64>,
    pub tolerance_da: Option<f64>,
    pub tolerance_ppm: Option<f64>,
    pub oligomer_copies: Option<u8>,
    pub cofactors: &'a [NativeMsCofactorBindingSpec],
    pub missed_cleavages: u8,
    pub detectable_min_aa: u16,
    pub detectable_max_aa: u16,
}

/// Validates scalar and collection fields that do not depend on sequence length, suitable for
/// Stage-0 fail-fast ingress checks (`INV-MS-AUDIT-FRAME-AND-ZERO-OVERHEAD-3`).
pub fn validate_mass_spec_scalars(v: MassSpecScalarValidation<'_>) -> Result<(), MassSpecError> {
    if let Some(obs) = v.observed_mass_da
        && (!obs.is_finite() || obs <= 0.0)
    {
        return Err(MassSpecError::InvalidObservedMass(format!(
            "observed_mass_da must be finite and > 0 (got {obs})"
        )));
    }
    if v.tolerance_da.is_some() && v.tolerance_ppm.is_some() {
        return Err(MassSpecError::InvalidTolerance(
            "specify either tolerance_da or tolerance_ppm, not both".to_owned(),
        ));
    }
    if let Some(tol) = v.tolerance_da
        && (!tol.is_finite() || tol <= 0.0 || tol > MAX_MS_TOLERANCE_DA)
    {
        return Err(MassSpecError::InvalidTolerance(format!(
            "tolerance_da must be finite in (0, {MAX_MS_TOLERANCE_DA}] (got {tol})"
        )));
    }
    if let Some(ppm) = v.tolerance_ppm
        && (!ppm.is_finite() || ppm <= 0.0 || ppm > MAX_MS_TOLERANCE_PPM)
    {
        return Err(MassSpecError::InvalidTolerance(format!(
            "tolerance_ppm must be finite in (0, {MAX_MS_TOLERANCE_PPM}] (got {ppm})"
        )));
    }
    if let Some(copies) = v.oligomer_copies
        && (copies == 0 || copies > MAX_MS_OLIGOMER_COPIES)
    {
        return Err(MassSpecError::InvalidOligomerCopies(copies));
    }
    if v.cofactors.len() > MAX_MS_COFACTOR_SPECS {
        return Err(MassSpecError::TooManyCofactors {
            count: v.cofactors.len(),
            max: MAX_MS_COFACTOR_SPECS,
        });
    }
    for spec in v.cofactors {
        if spec.copies_per_monomer == 0
            || spec.copies_per_monomer > MAX_MS_COFACTOR_COPIES_PER_MONOMER
        {
            return Err(MassSpecError::InvalidCofactorCopies {
                kind: spec.kind,
                copies: spec.copies_per_monomer,
            });
        }
    }
    if v.missed_cleavages > MAX_MS_MISSED_CLEAVAGES {
        return Err(MassSpecError::InvalidMissedCleavages(v.missed_cleavages));
    }
    if v.detectable_min_aa == 0
        || v.detectable_min_aa > v.detectable_max_aa
        || v.detectable_max_aa > MAX_MS_DETECTABLE_WINDOW_AA
    {
        return Err(MassSpecError::InvalidDetectableWindow {
            min_aa: v.detectable_min_aa,
            max_aa: v.detectable_max_aa,
        });
    }
    Ok(())
}

/// Computes positive-ion `[M + zH]^(z+)` mass-to-charge ratio (`m/z`) using CODATA proton mass
/// (`INV-MS-PROTEOFORM-3`).
#[inline]
#[must_use]
pub fn positive_ion_mz(neutral_mass_da: f64, charge_z: u16) -> f64 {
    let z = f64::from(charge_z.max(1));
    round_mass_da_4dp(neutral_mass_da / z + PROTON_MASS_DA)
}

/// Resolves effective absolute tolerance in Daltons for `observed_mass_da` under `mass_basis`.
pub(crate) fn resolve_tolerance_da(
    observed_mass_da: f64,
    mass_basis: MassBasis,
    tolerance_da: Option<f64>,
    tolerance_ppm: Option<f64>,
) -> f64 {
    if let Some(da) = tolerance_da {
        da
    } else if let Some(ppm) = tolerance_ppm {
        observed_mass_da * ppm * 1e-6
    } else {
        match mass_basis {
            MassBasis::Average => DEFAULT_AVERAGE_TOLERANCE_DA,
            MassBasis::Monoisotopic => observed_mass_da * DEFAULT_MONOI_TOLERANCE_PPM * 1e-6,
        }
    }
}

/// Validates and runs unified `E30` + `E31` mass-spectrometry analysis on a [`MassSpecAnalysisRequest`].
pub fn analyze_mass_spec(
    req: &MassSpecAnalysisRequest,
) -> Result<MassSpecAnalysisDto, MassSpecError> {
    validate_mass_spec_scalars(MassSpecScalarValidation {
        observed_mass_da: req.observed_mass_da,
        tolerance_da: req.tolerance_da,
        tolerance_ppm: req.tolerance_ppm,
        oligomer_copies: req.oligomer_copies,
        cofactors: &req.cofactors,
        missed_cleavages: req.missed_cleavages,
        detectable_min_aa: req.detectable_min_aa,
        detectable_max_aa: req.detectable_max_aa,
    })?;
    let residues = parse_unambiguous_ms_sequence(&req.sequence)?;
    analyze_mass_spec_residues(&residues, req)
}

fn validate_sequence_and_targets(
    residues: &[Residue],
    req: &MassSpecAnalysisRequest,
) -> Result<(super::AaComposition, ElementalFormula), MassSpecError> {
    if residues.is_empty() {
        return Err(MassSpecError::EmptySequence);
    }
    if residues.len() > MAX_MS_SEQUENCE_LEN {
        return Err(MassSpecError::SequenceTooLong {
            len: residues.len(),
            max: MAX_MS_SEQUENCE_LEN,
        });
    }
    if req.target_positions_1based.len() > MAX_MS_TARGET_POSITIONS {
        return Err(MassSpecError::TooManyTargetPositions {
            count: req.target_positions_1based.len(),
            max: MAX_MS_TARGET_POSITIONS,
        });
    }
    for &pos in &req.target_positions_1based {
        if pos == 0 || usize::from(pos) > residues.len() {
            return Err(MassSpecError::InvalidTargetPosition {
                pos_1based: pos,
                seq_len: residues.len(),
            });
        }
    }
    if req.variants.len() > MAX_MS_VARIANTS {
        return Err(MassSpecError::TooManyVariants {
            count: req.variants.len(),
            max: MAX_MS_VARIANTS,
        });
    }
    let comp = super::AaComposition::from_residues(residues);
    let formula = ElementalFormula::from_composition(&comp).ok_or_else(|| {
        for (idx, &r) in residues.iter().enumerate() {
            if residue_dehydrated_atoms(r).is_none() {
                return MassSpecError::AmbiguousResidue {
                    ch: char::from(r.to_ascii_upper()),
                    position_1based: idx + 1,
                };
            }
        }
        MassSpecError::FormulaOverflow
    })?;
    let max_possible_ss = comp.counts[Residue::C.as_usize()] / 2;
    if let Some(requested_ss) = req.max_disulfides
        && requested_ss > max_possible_ss
    {
        return Err(MassSpecError::InvalidMaxDisulfides {
            requested: requested_ss,
            max_possible: max_possible_ss,
        });
    }
    Ok((comp, formula))
}

/// Runs unified `E30` + `E31` mass-spectrometry analysis directly on pre-validated unambiguous
/// [`Residue`] slices (reused by `pvault-audit` and benchmarks without redundant string parsing).
pub fn analyze_mass_spec_residues(
    residues: &[Residue],
    req: &MassSpecAnalysisRequest,
) -> Result<MassSpecAnalysisDto, MassSpecError> {
    analyze_mass_spec_residues_with_native_disulfides(residues, req, 0)
}

/// Runs unified `E30` + `E31` mass-spectrometry analysis with an explicit audit-verified
/// intra-chain structural disulfide bond count (`native_disulfide_bonds`, clamped to `cys_count / 2`)
/// applied strictly to `native_ms_stoichiometry` (`-2H` = `-2.01565 Da` mono / `-2.01588 Da` avg
/// per bond via [`ElementalFormula::with_disulfide_bonds`]), keeping `exact_mass` and `esi_ladder`
/// strictly reduced (`INV-W15A-REDUCED-TIER1-PHYSICS-1`, `INV-P3D-MMCIF-SSBOND-1`).
pub fn analyze_mass_spec_residues_with_native_disulfides(
    residues: &[Residue],
    req: &MassSpecAnalysisRequest,
    native_disulfide_bonds: u16,
) -> Result<MassSpecAnalysisDto, MassSpecError> {
    validate_mass_spec_scalars(MassSpecScalarValidation {
        observed_mass_da: req.observed_mass_da,
        tolerance_da: req.tolerance_da,
        tolerance_ppm: req.tolerance_ppm,
        oligomer_copies: req.oligomer_copies,
        cofactors: &req.cofactors,
        missed_cleavages: req.missed_cleavages,
        detectable_min_aa: req.detectable_min_aa,
        detectable_max_aa: req.detectable_max_aa,
    })?;
    let (comp, formula) = validate_sequence_and_targets(residues, req)?;
    let cys_count = comp.counts[Residue::C.as_usize()];
    let max_possible_ss = cys_count / 2;
    let has_his_tag = req
        .has_his_tag
        .unwrap_or_else(|| detect_n_terminal_his_tag(residues));

    let proteoform_matches = if let Some(obs) = req.observed_mass_da {
        let tol_da = resolve_tolerance_da(obs, req.mass_basis, req.tolerance_da, req.tolerance_ppm);
        match_observed_intact_mass(
            residues,
            ProteoformMatchParams {
                observed_mass_da: obs,
                mass_basis: req.mass_basis,
                tolerance_da: tol_da,
                max_disulfides: req.max_disulfides.unwrap_or(max_possible_ss),
                has_his_tag,
                allow_met1_excision: req.allow_met1_excision,
            },
        )?
    } else {
        Vec::new()
    };

    let neutral_mass_da = match req.mass_basis {
        MassBasis::Average => formula.average_mass_da(),
        MassBasis::Monoisotopic => formula.monoisotopic_mass_da(),
    };
    let esi_ladder = compute_esi_charge_ladder(neutral_mass_da, &comp);
    let clamped_native_ss = native_disulfide_bonds.min(max_possible_ss);
    let native_monomer_formula = if clamped_native_ss > 0 {
        formula
            .with_disulfide_bonds(clamped_native_ss, cys_count)
            .unwrap_or(formula)
    } else {
        formula
    };
    let native_ms_stoichiometry = compute_native_ms_stoichiometry(
        native_monomer_formula,
        req.oligomer_copies.unwrap_or(1),
        &req.cofactors,
    );

    let digest = if let Some(protease) = req.digest_protease {
        Some(compute_proteolytic_digest(
            residues,
            &VariantPanelDigestInput {
                protease,
                missed_cleavages: req.missed_cleavages,
                carbamidomethyl_cys: req.carbamidomethyl_cys,
                detectable_min_aa: req.detectable_min_aa,
                detectable_max_aa: req.detectable_max_aa,
                target_positions_1based: &req.target_positions_1based,
                variants: &req.variants,
            },
        )?)
    } else {
        None
    };

    Ok(MassSpecAnalysisDto {
        seq_len: residues.len(),
        exact_mass: formula.to_summary_dto(),
        mass_basis: req.mass_basis,
        has_his_tag_detected: has_his_tag,
        proteoform_matches,
        esi_ladder,
        native_ms_stoichiometry,
        digest,
    })
}
