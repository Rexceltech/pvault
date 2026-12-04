//! Wet-Lab Construct Cleavage, Isoelectric Buffer Crash, Inter-Domain Linker,
//! and Terminal Cap Boundary Evaluators (`pvault_core::biophysics::developability`).

use super::{
    AaComposition, BlockedProteaseSiteDto, DetectedTerminalTagDto, ExpressionLeaderKind,
    ExtremeCTagPolicy, LocalizedSignalPeptide, NDegronAuditDto, TagTerminus, TerminalTagKind,
    evaluate_n_degron_audit, localize_tag_aware_signal_peptide,
};
use crate::types::{ConstructPos1, ConstructSpan1};
use serde::{Deserialize, Serialize};

/// Minimum mature core length (`12 aa`) required before stripping terminal affinity tags or signal peptides.
pub const MIN_MATURE_CORE_LEN: usize = 12;

/// Closed 5-tier severity for construct audit diagnostics (`Option<ConstructDiagnosticSeverity>` is 1 byte,
/// `INV-AUDIT-5TIER-SEVERITY-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConstructDiagnosticSeverity {
    /// Applicable wet-lab, structural, or evolutionary check that was bypassed because its precondition was not met (`"skipped"`).
    Skipped = 1,
    /// Verified wet-lab, structural, or evolutionary check that passed cleanly (`"pass"`).
    Pass = 2,
    /// Non-blocking biophysical telemetry, buffer hygiene, template availability, or optional upgrade (`"info"`).
    Info = 3,
    /// Actionable wet-lab expression, CMC stability, or folding risk (`"warning"`).
    Warning = 4,
    /// Syntactic or biological blocker contradicting design intent (`"error"`).
    Error = 5,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructDiagnosticSeverity>>() == 1);

impl ConstructDiagnosticSeverity {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Skipped => "skipped",
            Self::Pass => "pass",
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Closed 4-tier overall pre-flight status for a construct audit (`Option<ConstructPreFlightStatus>` is 1 byte,
/// `AUDIT-KI-13`, `INV-KI13-HONEST-4STATE-STATUS-1`).
///
/// Strict precedence order: `Error > Warning > Unverified > NoIssuesFound`.
/// Defaults to `Unverified` so empty/0-chain reports fail closed rather than claiming verification.
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConstructPreFlightStatus {
    /// Zero errors, zero warnings, backed by verified homology or 3D template coverage (`"no_issues_found"`).
    NoIssuesFound = 1,
    /// Zero errors, zero warnings, lacking both homology and 3D template coverage (`"unverified"`).
    #[default]
    Unverified = 2,
    /// At least one warning and zero errors (`"warning"`).
    Warning = 3,
    /// At least one error (`"error"`).
    Error = 4,
}

const _: () = assert!(core::mem::size_of::<ConstructPreFlightStatus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ConstructPreFlightStatus>>() == 1);

impl ConstructPreFlightStatus {
    /// Computes the 4-state pre-flight status from error/warning counts and whether homology or
    /// 3D template coverage verified the chain/report (`INV-KI13-HONEST-4STATE-STATUS-1`).
    #[inline]
    #[must_use]
    pub const fn from_counts_and_verification(
        error_count: usize,
        warning_count: usize,
        is_verified: bool,
    ) -> Self {
        if error_count > 0 {
            Self::Error
        } else if warning_count > 0 {
            Self::Warning
        } else if is_verified {
            Self::NoIssuesFound
        } else {
            Self::Unverified
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoIssuesFound => "no_issues_found",
            Self::Unverified => "unverified",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Closed 3-variant expression compartment / design intent (`Option<ConstructCompartmentIntent>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConstructCompartmentIntent {
    /// Reducing cytoplasm (e.g., *E. coli* BL21, cytosolic soluble expression).
    #[default]
    Cytosolic = 1,
    /// Oxidizing secretory or periplasmic pathway (e.g., HEK293, CHO, insect, periplasm).
    Secreted = 2,
    /// Detergent, micelle, or nanodisc membrane protein expression.
    Membrane = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructCompartmentIntent>>() == 1);

impl ConstructCompartmentIntent {
    #[inline]
    #[must_use]
    pub fn parse_str(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s)
                if s.eq_ignore_ascii_case("secreted")
                    || s.eq_ignore_ascii_case("extracellular")
                    || s.eq_ignore_ascii_case("periplasmic") =>
            {
                Self::Secreted
            }
            Some(s)
                if s.eq_ignore_ascii_case("membrane")
                    || s.eq_ignore_ascii_case("transmembrane")
                    || s.eq_ignore_ascii_case("detergent") =>
            {
                Self::Membrane
            }
            _ => Self::Cytosolic,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cytosolic => "cytosolic",
            Self::Secreted => "secreted",
            Self::Membrane => "membrane",
        }
    }
}

/// Closed 1-byte target expression host for orthogonal 2D construct auditing (`RM-144`).
///
/// Niche-optimized (`size_of::<ExpressionHost>() == 1`, `size_of::<Option<ExpressionHost>>() == 1`).
/// Pairs orthogonally with [`ConstructCompartmentIntent`] via [`ExpressionHost::resolve_effective`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ExpressionHost {
    /// Automatically resolves host from compartment intent (`Cytosolic -> EColi`,
    /// `Secreted -> Mammalian`, `Membrane -> Unspecified`).
    #[default]
    Auto = 0,
    /// Prokaryotic *E. coli* expression (reducing cytoplasm or oxidizing DsbA/DsbC periplasm;
    /// no eukaryotic ER OST N-glycosylation).
    EColi = 1,
    /// Mammalian expression (e.g., HEK293, CHO).
    Mammalian = 2,
    /// Insect baculovirus expression (e.g., Sf9, High Five).
    Insect = 3,
    /// Yeast expression (e.g., *Pichia pastoris*, *Saccharomyces cerevisiae*).
    Yeast = 4,
}

const _: () = assert!(core::mem::size_of::<ExpressionHost>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExpressionHost>>() == 1);

/// Concrete resolved expression host derived deterministically from
/// `(ExpressionHost, ConstructCompartmentIntent)` (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EffectiveExpressionHost {
    EColi = 1,
    Mammalian = 2,
    Insect = 3,
    Yeast = 4,
    /// Neutral membrane host when `host == ExpressionHost::Auto` under `Membrane` intent.
    Unspecified = 5,
}

const _: () = assert!(core::mem::size_of::<EffectiveExpressionHost>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EffectiveExpressionHost>>() == 1);

impl ExpressionHost {
    /// Canonical lowercase `snake_case` wire token.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::EColi => "e_coli",
            Self::Mammalian => "mammalian",
            Self::Insect => "insect",
            Self::Yeast => "yeast",
        }
    }

    /// Human-readable host display label for diagnostic prose and UI summaries.
    #[inline]
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::EColi => "E. coli",
            Self::Mammalian => "Mammalian",
            Self::Insect => "Insect",
            Self::Yeast => "Yeast",
        }
    }

    /// Strict fail-closed parser mapping `None`/blank to [`Self::Auto`] and accepting exact
    /// ASCII case-insensitive wire tokens (`auto`, `e_coli`, `mammalian`, `insect`, `yeast`).
    ///
    /// # Errors
    /// Returns a descriptive error enumerating all 5 valid tokens when `raw` is non-empty and
    /// does not match a canonical wire token.
    pub fn parse_strict(raw: Option<&str>) -> Result<Self, String> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Auto);
        };
        if trimmed.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else if trimmed.eq_ignore_ascii_case("e_coli") {
            Ok(Self::EColi)
        } else if trimmed.eq_ignore_ascii_case("mammalian") {
            Ok(Self::Mammalian)
        } else if trimmed.eq_ignore_ascii_case("insect") {
            Ok(Self::Insect)
        } else if trimmed.eq_ignore_ascii_case("yeast") {
            Ok(Self::Yeast)
        } else {
            Err(format!(
                "Invalid host '{trimmed}'; expected 'auto', 'e_coli', 'mammalian', 'insect', or 'yeast'"
            ))
        }
    }

    /// Deterministically resolves the effective expression host given `intent`:
    /// - `Auto + Cytosolic -> EColi`
    /// - `Auto + Secreted -> Mammalian`
    /// - `Auto + Membrane -> Unspecified`
    /// - Explicit host -> exact host regardless of compartment intent.
    #[inline]
    #[must_use]
    pub const fn resolve_effective(
        self,
        intent: ConstructCompartmentIntent,
    ) -> EffectiveExpressionHost {
        match self {
            Self::Auto => match intent {
                ConstructCompartmentIntent::Cytosolic => EffectiveExpressionHost::EColi,
                ConstructCompartmentIntent::Secreted => EffectiveExpressionHost::Mammalian,
                ConstructCompartmentIntent::Membrane => EffectiveExpressionHost::Unspecified,
            },
            Self::EColi => EffectiveExpressionHost::EColi,
            Self::Mammalian => EffectiveExpressionHost::Mammalian,
            Self::Insect => EffectiveExpressionHost::Insect,
            Self::Yeast => EffectiveExpressionHost::Yeast,
        }
    }
}

impl EffectiveExpressionHost {
    /// Returns `true` iff the effective host is prokaryotic *E. coli*.
    #[inline]
    #[must_use]
    pub const fn is_ecoli(self) -> bool {
        matches!(self, Self::EColi)
    }

    /// Returns `true` iff the effective host is an explicit eukaryotic system
    /// (`Mammalian`, `Insect`, or `Yeast`).
    #[inline]
    #[must_use]
    pub const fn is_eukaryotic(self) -> bool {
        matches!(self, Self::Mammalian | Self::Insect | Self::Yeast)
    }

    /// Returns `true` iff no specific host was resolved (`Auto + Membrane`).
    #[inline]
    #[must_use]
    pub const fn is_unspecified(self) -> bool {
        matches!(self, Self::Unspecified)
    }

    /// Returns `true` iff eukaryotic ER/Golgi OST N-glycosylation applies
    /// (every host except prokaryotic *E. coli*).
    #[inline]
    #[must_use]
    pub const fn has_eukaryotic_er_ost(self) -> bool {
        !self.is_ecoli()
    }

    /// Returns `true` iff the Hebditch et al. (2017) *E. coli* cell-free `Protein-Sol` model
    /// is within its applicability domain (`Cytosolic × EColi`).
    #[inline]
    #[must_use]
    pub const fn runs_ecoli_protein_sol(self, intent: ConstructCompartmentIntent) -> bool {
        matches!(
            (self, intent),
            (Self::EColi, ConstructCompartmentIntent::Cytosolic)
        )
    }

    /// Canonical lowercase `snake_case` wire token (`"auto"` for `Unspecified`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EColi => "e_coli",
            Self::Mammalian => "mammalian",
            Self::Insect => "insect",
            Self::Yeast => "yeast",
            Self::Unspecified => "auto",
        }
    }

    /// Human-readable display label for diagnostic prose.
    #[inline]
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::EColi => "E. coli",
            Self::Mammalian => "Mammalian",
            Self::Insect => "Insect",
            Self::Yeast => "Yeast",
            Self::Unspecified => "Unspecified",
        }
    }
}

/// Closed 9-variant category for construct audit diagnostic rows (`Option<ConstructDiagnosticCategory>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConstructDiagnosticCategory {
    InputValidation = 1,
    CleavageAndTermini = 2,
    TopologyAndIntent = 3,
    BufferAndIsoelectric = 4,
    ChemicalLiability = 5,
    SurfaceAndDisulfide = 6,
    EvolutionaryEpistasis = 7,
    MultimerCoEvolution = 8,
    StructuralNovelty = 9,
}

const _: () = assert!(core::mem::size_of::<Option<ConstructDiagnosticCategory>>() == 1);

impl ConstructDiagnosticCategory {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputValidation => "input_validation",
            Self::CleavageAndTermini => "cleavage_and_termini",
            Self::TopologyAndIntent => "topology_and_intent",
            Self::BufferAndIsoelectric => "buffer_and_isoelectric",
            Self::ChemicalLiability => "chemical_liability",
            Self::SurfaceAndDisulfide => "surface_and_disulfide",
            Self::EvolutionaryEpistasis => "evolutionary_epistasis",
            Self::MultimerCoEvolution => "multimer_co_evolution",
            Self::StructuralNovelty => "structural_novelty",
        }
    }
}

/// Closed 1-byte classifier of engineered tag protease family for [`CleavageMechanism`]
/// (`RW-1`, `RW-8`, `size_of::<Option<EngineeredProteaseKind>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EngineeredProteaseKind {
    Tev = 1,
    Hrv3c = 2,
    Thrombin = 3,
    FactorXa = 4,
    Enterokinase = 5,
    Welqut = 6,
    Ulp1Sumo = 7,
    SortaseA = 8,
    Other = 9,
}

const _: () = assert!(core::mem::size_of::<EngineeredProteaseKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EngineeredProteaseKind>>() == 1);

impl EngineeredProteaseKind {
    /// Classifies a canonical protease display label (including chained labels such as
    /// `"Ulp1 (SUMO GG↓X) -> TEV (ENLYFQ↓X)"`, returning the terminal active protease).
    #[must_use]
    pub fn from_protease_label(label: &str) -> Self {
        let terminal = label.rsplit("->").next().unwrap_or(label).trim();
        let lower = terminal.to_ascii_lowercase();
        if lower.starts_with("tev") {
            Self::Tev
        } else if lower.starts_with("hrv-3c") || lower.starts_with("hrv3c") {
            Self::Hrv3c
        } else if lower.starts_with("thrombin") {
            Self::Thrombin
        } else if lower.starts_with("factor xa") {
            Self::FactorXa
        } else if lower.starts_with("enterokinase") {
            Self::Enterokinase
        } else if lower.starts_with("welqut") {
            Self::Welqut
        } else if lower.starts_with("ulp1") || lower.starts_with("senp") || lower.contains("sumo") {
            Self::Ulp1Sumo
        } else if lower.starts_with("sortase") {
            Self::SortaseA
        } else {
            Self::Other
        }
    }
}

/// Closed authoritative N-terminal cleavage origin produced in Stage 1 and consumed exhaustively
/// in Stage 4 diagnostics (`RW-1`, `RW-8`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CleavageMechanism {
    /// No N-terminal cleavage event (uncleaved native or uninitiated construct).
    #[default]
    None,
    /// Host secretory Signal Peptidase I cleavage.
    EndogenousSignalPeptidase,
    /// Engineered recombinant tag protease (`p1_prime_blocked == true` indicates `P1' == Pro`
    /// steric blockade with `cleavage_pos == None` and covalently retained tag).
    EngineeredTagProtease {
        protease: EngineeredProteaseKind,
        p1_prime_blocked: bool,
    },
}

const _: () = assert!(core::mem::size_of::<CleavageMechanism>() <= 4);

impl CleavageMechanism {
    /// Returns `true` iff no N-terminal cleavage or blocked engineered protease occurred.
    #[inline]
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }
}

/// Pre-cleavage (tagged/expressed) vs. post-cleavage (mature) biophysical and N-degron dual audit.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CleavageMatureProfileDto {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub detected_tags: Vec<DetectedTerminalTagDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_protease_sites: Vec<BlockedProteaseSiteDto>,
    /// Active N-terminal cleavage protease label (e.g., `"TEV (ENLYFQ↓X)"`, `"Signal peptidase I"`,
    /// `"Kex2 / Ste13 (trans-Golgi)"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_protease_site: Option<String>,
    /// Active C-terminal cleavage protease label without ad-hoc `"C-term "` prefix
    /// (e.g., `"TEV (ENLYFQ↓X)"`, `"Sortase A (LPXT↓G)"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_protease_site: Option<String>,
    /// Closed authoritative N-terminal cleavage mechanism (`RW-1`, `RW-8`).
    #[serde(default, skip_serializing_if = "CleavageMechanism::is_none")]
    pub n_cleavage_mechanism: CleavageMechanism,
    /// Detected canonical recombinant expression secretion leader (`gp67`, melittin, `IgK`,
    /// `pelB`, `OmpA`, or yeast `MFα` prepro), if present (`None` for native/HMM SPs or
    /// leaderless constructs, `P1-1`). Internal Stage-1-to-Stage-4 Rust metadata (omitted from
    /// wire JSON to keep `/api/v1/openapi.json` strictly under its `< 96 KiB` budget).
    #[serde(skip)]
    pub canonical_leader: Option<ExpressionLeaderKind>,
    /// Site-specific N-terminal protease detected on a bare tag-only expression cassette whose
    /// downstream sequence is `< MIN_MATURE_CORE_LEN` (`12 aa`, `P1-9`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bare_cassette_protease_site: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_span: Option<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_core_span: Option<ConstructSpan1>,
    pub expressed_len: u16,
    /// Reduced (all-free-thiol) average molecular weight (Da) of the expressed polypeptide,
    /// matching `exact_mass.expressed.average_da` within `<= 0.01 Da`.
    pub expressed_mw_da: f32,
    /// Reduced (all-free-thiol, `0` masked Cys) isoelectric point of the expressed polypeptide.
    pub expressed_pi: f32,
    /// Reduced (all-free-thiol, `0` masked Cys) net charge at pH 7.4 of the expressed polypeptide.
    pub expressed_charge_ph74: f32,
    /// Reduced (all-free-thiol, `0` disulfides) molar extinction coefficient at 280 nm (M^-1 cm^-1)
    /// of the expressed polypeptide.
    pub expressed_a280_molar: u32,
    pub mature_len: u16,
    /// Active-compartment average molecular weight (Da) of the mature polypeptide
    /// (reduced under `Cytosolic`; oxidized `-2.01588 Da`/disulfide under `Secreted`/`Membrane`).
    pub mature_mw_da: f32,
    pub mature_pi: f32,
    pub mature_charge_ph74: f32,
    /// Molar extinction coefficient at 280 nm (M^-1 cm^-1) for the mature polypeptide in the
    /// active compartment redox state (reduced under `Cytosolic`; oxidized cystine-adjusted under
    /// `Secreted`/`Membrane`).
    pub mature_a280_molar: u32,
    /// Reduced (all-free-thiol) molar extinction coefficient at 280 nm (M^-1 cm^-1) for the mature
    /// polypeptide, populated whenever it differs from oxidized `mature_a280_molar` (`intent !=
    /// Cytosolic` with `>= 2` mature Cys; `None` when identical).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_a280_molar_reduced: Option<u32>,
    pub neo_n_terminus: char,
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub nt_pyroglutamate_risk: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_n_degron: Option<NDegronAuditDto>,
    /// Compact N-degron summary token (e.g. `"M->A:stable"`) emitted when `mature_n_degron` is
    /// stable and omitted under `Standard` detail projection (`INV-AUDIT-WIRE-NORM-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_degron_summary: Option<String>,
}

impl CleavageMatureProfileDto {
    /// Returns `true` iff either an N-terminal or C-terminal active protease cleavage site is set.
    #[inline]
    #[must_use]
    pub const fn has_any_protease_site(&self) -> bool {
        self.n_protease_site.is_some() || self.c_protease_site.is_some()
    }

    /// Formats a human-readable combined display string (`"<N>"`, `"C-term <C>"`, or
    /// `"<N> + C-term <C>"`) strictly for CLI/remediation prose (`INV-AUDIT-PROTEASE-TERM-SPLIT-3`).
    #[must_use]
    pub fn display_protease_sites(&self) -> Option<String> {
        let n = self
            .n_protease_site
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let c = self
            .c_protease_site
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match (n, c) {
            (Some(n_lbl), Some(c_lbl)) => Some(format!("{n_lbl} + C-term {c_lbl}")),
            (Some(n_lbl), None) => Some(n_lbl.to_owned()),
            (None, Some(c_lbl)) => Some(format!("C-term {c_lbl}")),
            (None, None) => None,
        }
    }

    /// Returns `true` iff this chain has zero detected terminal tags, protease cleavage cuts,
    /// blocked protease sites, pyroglutamate risks, or destabilizing N-degron outcomes.
    #[inline]
    #[must_use]
    pub fn is_untagged_and_stable(&self) -> bool {
        self.detected_tags.is_empty()
            && self.blocked_protease_sites.is_empty()
            && !self.has_any_protease_site()
            && self.n_cleavage_mechanism.is_none()
            && self.canonical_leader.is_none()
            && self.bare_cassette_protease_site.is_none()
            && self.cleavage_pos.is_none()
            && self.c_cleavage_pos.is_none()
            && !self.nt_pyroglutamate_risk
            && !self
                .mature_n_degron
                .as_ref()
                .is_some_and(NDegronAuditDto::is_direct_destabilizing)
    }

    /// Collapses a non-destabilizing `mature_n_degron` subtree into `n_degron_summary` (`~20 B`)
    /// for normalized `Standard` wire output while preserving destabilizing N-degron details intact.
    pub fn compact_stable_n_degron(&mut self) {
        self.compact_stable_n_degron_for_host(EffectiveExpressionHost::Unspecified);
    }

    /// Host-conditioned `Standard` wire compaction (`INV-HOST-SCI-3`): collapses
    /// `mature_n_degron` into a host-scoped `n_degron_summary` token whenever the exposed
    /// N-terminus is non-destabilizing in `host` (so eukaryotic-only degrons compact cleanly to
    /// `"<exposed>:stable"` under `EColi` without leaking `"destabilizing_euk"`).
    pub fn compact_stable_n_degron_for_host(&mut self, host: EffectiveExpressionHost) {
        if let Some(ref nd) = self.mature_n_degron
            && !nd.is_direct_destabilizing_for_host(host)
        {
            self.n_degron_summary = Some(nd.compact_summary_token_for_host(host));
            self.mature_n_degron = None;
        }
    }

    /// Returns the canonical display label (e.g., `"MBP"`, `"SUMO"`, `"GST"`) of the first
    /// attached solubility-enhancing fusion tag in `detected_tags`, or `None` when absent.
    #[inline]
    #[must_use]
    pub fn attached_solubility_enhancer(&self) -> Option<&'static str> {
        self.detected_tags
            .iter()
            .find(|t| t.kind.is_solubility_enhancer())
            .map(|t| t.kind.display_label())
    }
}

mod isoelectric_buffer;
mod liabilities_linkers;
mod nglyc_ost;
mod protein_sol;
mod terminal_caps;

pub use self::isoelectric_buffer::*;
pub use self::liabilities_linkers::*;
pub use self::nglyc_ost::*;
pub use self::protein_sol::*;
pub use self::terminal_caps::*;

/// Closed redox policy governing Pace et al. (1995) $\varepsilon_{280}$ cystine disulfide
/// contribution in [`evaluate_cleavage_and_mature_profile_with_options`] (`INV-TRUST-REDOX-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CleavageDisulfideRedoxPolicy {
    /// Unmodeled 1D fallback: reducing (`0` disulfides) under `Cytosolic`, oxidized
    /// (`floor(cys_count / 2)`) under `Secreted`/`Membrane`.
    #[default]
    DefaultByIntent,
    /// Authoritative 3D-verified untruncated span-reconciled disulfide pair counts for the
    /// expressed and mature spans (eliminating phantom `+125 * pairs` extinction on 0-disulfide
    /// secreted constructs such as GFP–GFP while preserving `> 16`-SS proteins).
    Proven3d {
        expressed_pairs: u16,
        mature_pairs: u16,
    },
}

/// Standard average mass loss (`2 * H_avg = 2.01588 Da`) per oxidized intra-chain disulfide bond
/// (`2 Cys-SH -> Cys-S-S-Cys + 2H`), matching [`super::exact_mass::ATOMIC_AVG_H_DA`].
pub const DISULFIDE_BOND_AVG_MASS_LOSS_DA: f64 = 2.0 * super::exact_mass::ATOMIC_AVG_H_DA;

/// Resolves the active intra-chain disulfide bond count (`n_ss`) governing both Pace et al. (1995)
/// $\varepsilon_{280}$ and oxidized polypeptide molecular weight under `(intent, proven_disulfide_pairs)`.
#[inline]
#[must_use]
pub const fn active_disulfide_bond_count(
    comp: &AaComposition,
    intent: ConstructCompartmentIntent,
    proven_disulfide_pairs: Option<u16>,
) -> u16 {
    if matches!(intent, ConstructCompartmentIntent::Cytosolic) {
        return 0;
    }
    let max_pairs = comp.cys_count() / 2;
    match proven_disulfide_pairs {
        Some(pairs) if pairs < max_pairs => pairs,
        Some(_) | None => max_pairs,
    }
}

/// Computes polypeptide average molecular weight (Da) under `(intent, proven_disulfide_pairs)`,
/// deducting `2.01588 Da * n_ss` whenever oxidized intra-chain disulfides are active so
/// `CleavageMatureProfileDto` MW and $\varepsilon_{280}$ share one consistent redox state.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded polypeptide average molecular weight fits finite IEEE-754 f32 before 2dp rounding"
)]
pub fn compute_molecular_weight_da_with_disulfides(
    comp: &AaComposition,
    intent: ConstructCompartmentIntent,
    proven_disulfide_pairs: Option<u16>,
) -> f32 {
    let reduced_mw = f64::from(comp.molecular_weight_da());
    if reduced_mw <= 0.0 {
        return 0.0;
    }
    let n_ss = active_disulfide_bond_count(comp, intent, proven_disulfide_pairs);
    let mw = (reduced_mw - f64::from(n_ss) * DISULFIDE_BOND_AVG_MASS_LOSS_DA).max(0.0);
    mw as f32
}

/// Computes Pace et al. (1995) molar extinction coefficient $\varepsilon_{280}$ under
/// `(intent, proven_disulfide_pairs)` (`INV-TRUST-REDOX-1`).
#[inline]
#[must_use]
pub const fn compute_molar_extinction_280_with_disulfides(
    comp: &AaComposition,
    intent: ConstructCompartmentIntent,
    proven_disulfide_pairs: Option<u16>,
) -> u32 {
    let n_ss = active_disulfide_bond_count(comp, intent, proven_disulfide_pairs);
    comp.extinction_coeff_280_with_disulfides(n_ss)
}

/// Returns `Some(reduced_a280)` iff `active_a280` differs from reduced `A280` (i.e., oxidizing
/// compartment with `>= 1` active disulfide bond), keeping wire JSON zero-overhead when
/// reduced == oxidized (`INV-TRUST-REDOX-1`).
#[inline]
#[must_use]
pub fn compute_optional_reduced_molar_extinction_280(
    comp: &AaComposition,
    intent: ConstructCompartmentIntent,
) -> Option<u32> {
    compute_optional_reduced_molar_extinction_280_with_disulfides(comp, intent, None)
}

/// Returns `Some(reduced_a280)` iff `intent != Cytosolic` and active $\varepsilon_{280}$ under
/// `proven_disulfide_pairs` differs from reduced $\varepsilon_{280}$ (`INV-TRUST-REDOX-1`).
#[inline]
#[must_use]
pub const fn compute_optional_reduced_molar_extinction_280_with_disulfides(
    comp: &AaComposition,
    intent: ConstructCompartmentIntent,
    proven_disulfide_pairs: Option<u16>,
) -> Option<u32> {
    let active = compute_molar_extinction_280_with_disulfides(comp, intent, proven_disulfide_pairs);
    let reduced = comp.extinction_coeff_280_reduced();
    if active == reduced {
        None
    } else {
        Some(reduced)
    }
}

#[inline]
pub(super) fn round_2dp(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

/// Evaluates the expressed construct (`1..=expressed_len`), the physically produced mature
/// polypeptide (`mature_span`), and the tag-free biological target
/// insert (`target_core_span`, `MIN_MATURE_CORE_LEN = 12`).
#[must_use]
pub fn evaluate_cleavage_and_mature_profile(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
) -> CleavageMatureProfileDto {
    evaluate_cleavage_and_mature_profile_with_sp(
        polypeptide,
        intent,
        super::SignalPeptideOverride::Predicted,
    )
}

/// Evaluates [`CleavageMatureProfileDto`] honoring an explicit [`super::SignalPeptideOverride`]
/// (`INV-SP-CURATED-HYDRATION-PARITY`) with zero non-titratable cysteines masked.
#[must_use]
pub fn evaluate_cleavage_and_mature_profile_with_sp(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    sp_override: super::SignalPeptideOverride,
) -> CleavageMatureProfileDto {
    evaluate_cleavage_and_mature_profile_with_sp_and_masked_cys(polypeptide, intent, sp_override, 0)
}

/// Closed cleavage status of a detected N-terminal large fusion tag (`RW-1`,
/// `INV-HRV3C-NONCANONICAL-P1P2-BLOCK-5`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LargeFusionCleavageStatus {
    /// Active site-specific protease cut at `LargeFusionTagHit::scissile_cut`.
    #[default]
    Cleavable,
    /// Sterically blocked or impaired cleavage site (`P1' == Pro` such as SUMO `GG|P` / TEV
    /// `ENLYFQ|P` / HRV-3C `LEVLFQ|P`, or non-canonical HRV-3C `LEVLFQ|XP` with `X != G` and
    /// `P2' == Pro` such as `LEVLFQ|AP`): tag remains covalently attached (`mature_start`
    /// unchanged) and emits `BLOCKED_PROTEASE_CLEAVAGE_SITE`.
    BlockedProtease {
        motif_span: ConstructSpan1,
        p1_prime: crate::types::Residue,
    },
}

/// Verified `.pdom`- or built-in-backed N-terminal large solubility fusion tag (`SUMO`, `MBP`, or
/// `GST`) paired with its canonical downstream site-specific protease cleavage status
/// (`INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`, `RW-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LargeFusionTagHit {
    /// Closed tag kind (e.g., `TerminalTagKind::Sumo`, `TerminalTagKind::Mbp`, `TerminalTagKind::Gst`).
    pub kind: TerminalTagKind,
    /// Expressed-construct 1-based span of the fusion domain (`1..=end`).
    pub tag_span: ConstructSpan1,
    /// Canonical protease display label (e.g., `"Ulp1 (SUMO GG↓X)"`, `"TEV (ENLYFQ↓X)"`).
    pub protease_label: &'static str,
    /// `0`-based scissile bond index (`residues[..scissile_cut]` is cleaved off when `Cleavable`).
    pub scissile_cut: usize,
    /// `0`-based exclusive end of the recognition motif (including `P1'`/`P2'` scars such as `G`/`S`/`GP`/`GS`).
    pub motif_recognition_end: usize,
    /// Explicit cleavable vs. `P1' == Pro` sterically blocked status (`RW-1`).
    pub cleavage_status: LargeFusionCleavageStatus,
}

impl LargeFusionTagHit {
    /// Returns `true` iff this fusion tag's protease site is sterically blocked by `P1' == Pro`.
    #[inline]
    #[must_use]
    pub const fn is_blocked(self) -> bool {
        matches!(
            self.cleavage_status,
            LargeFusionCleavageStatus::BlockedProtease { .. }
        )
    }
}

/// Clamp/retraction policy applied strictly to **predicted** (`SignalPeptideOverride::Predicted`)
/// von Heijne signal peptides so domain/disulfide boundaries (`INV-W1B-SP-CLAMP-1`) propagate
/// uniformly across cleavage, buffer, and terminal boundary-cap evaluation without fabricating
/// [`super::SignalPeptideProvenance::Curated`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PredictedSpClampPolicy {
    /// No domain/disulfide clamp active; use the raw predicted SP cleavage position.
    #[default]
    Unclamped,
    /// Cap predicted SP cleavage end at `<= max_end` (`>= 15` aa).
    MaxCleavageEnd(core::num::NonZeroU16),
    /// Predicted SP was retracted (`max_end < 15`) because an annotated domain or 3D disulfide
    /// bridge starts at/near the N-terminus.
    Retracted,
}

impl PredictedSpClampPolicy {
    /// Applies this policy to a raw predicted SP cleavage end (`0` = absent) when
    /// `sp_override == SignalPeptideOverride::Predicted`. Curated overrides pass through untouched.
    #[inline]
    #[must_use]
    pub const fn apply_to_cleavage_end(
        self,
        sp_override: super::SignalPeptideOverride,
        raw_cleavage_end: u16,
    ) -> Option<u16> {
        if raw_cleavage_end == 0 {
            return None;
        }
        if !matches!(sp_override, super::SignalPeptideOverride::Predicted) {
            return Some(raw_cleavage_end);
        }
        match self {
            Self::Unclamped => Some(raw_cleavage_end),
            Self::MaxCleavageEnd(max_end) => {
                let capped = if raw_cleavage_end <= max_end.get() {
                    raw_cleavage_end
                } else {
                    max_end.get()
                };
                if capped > 0 { Some(capped) } else { None }
            }
            Self::Retracted => None,
        }
    }

    /// Rebases this policy into a shifted `core_slice` coordinate frame starting at `core_s0`
    /// (`0`-based), mirroring `rebase_sp_override_for_core` in `terminal_caps.rs`.
    #[inline]
    #[must_use]
    pub const fn rebase_for_core_start(self, core_s0: usize, sp_already_stripped: bool) -> Self {
        if sp_already_stripped {
            return Self::Retracted;
        }
        if core_s0 == 0 {
            return self;
        }
        match self {
            Self::Unclamped => Self::Unclamped,
            Self::Retracted => Self::Retracted,
            Self::MaxCleavageEnd(max_end) => {
                let rem = (max_end.get() as usize).saturating_sub(core_s0);
                if rem < 15 {
                    Self::Retracted
                } else {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "rem <= max_end.get() <= u16::MAX"
                    )]
                    let rem_u16 = rem as u16;
                    match core::num::NonZeroU16::new(rem_u16) {
                        Some(nz) => Self::MaxCleavageEnd(nz),
                        None => Self::Retracted,
                    }
                }
            }
        }
    }
}

/// Cohesive options descriptor for [`evaluate_cleavage_and_mature_profile_with_options`]
/// (`INV-SP-CURATED-HYDRATION-PARITY`, `INV-PI-BINARY-CYS-MASK-1`, `INV-D3-LARGE-FUSION-TAG-AND-CTAG-GUARD-5`,
/// `INV-W1B-SP-CLAMP-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CleavageEvalOptions {
    pub sp_override: super::SignalPeptideOverride,
    pub predicted_sp_clamp: PredictedSpClampPolicy,
    pub non_titratable_cys_masked: u16,
    pub disulfide_redox: CleavageDisulfideRedoxPolicy,
    pub c_tag_policy: ExtremeCTagPolicy,
    pub large_n_fusion_tag: Option<LargeFusionTagHit>,
}

impl Default for CleavageEvalOptions {
    #[inline]
    fn default() -> Self {
        Self {
            sp_override: super::SignalPeptideOverride::Predicted,
            predicted_sp_clamp: PredictedSpClampPolicy::Unclamped,
            non_titratable_cys_masked: 0,
            disulfide_redox: CleavageDisulfideRedoxPolicy::DefaultByIntent,
            c_tag_policy: ExtremeCTagPolicy::Detect,
            large_n_fusion_tag: None,
        }
    }
}

impl CleavageEvalOptions {
    /// Adapts chain-level [`CleavageEvalOptions`] cleanly to a cropped subslice `crop_s0..crop_e0`
    /// of the raw construct (`raw_len`), preserving `SuppressExactWildType` strictly when the
    /// cropped slice retains the native C-terminus (`crop_e0 == raw_len`), preserving
    /// `predicted_sp_clamp` on C-terminal-only crops (`crop_s0 == 0`), and rebasing or clearing
    /// `large_n_fusion_tag` relative to `crop_s0`.
    #[inline]
    #[must_use]
    pub fn for_cropped_slice(
        self,
        crop_s0: usize,
        crop_e0: usize,
        raw_len: usize,
        cropped_non_titratable_cys_masked: u16,
    ) -> Self {
        let c_tag_policy = if self.c_tag_policy == ExtremeCTagPolicy::SuppressExactWildType
            && crop_e0 == raw_len
        {
            ExtremeCTagPolicy::SuppressExactWildType
        } else {
            ExtremeCTagPolicy::Detect
        };
        let cropped_len = crop_e0.saturating_sub(crop_s0);
        let shift = u16::try_from(crop_s0).unwrap_or(u16::MAX);
        let cropped_len_u16 = u16::try_from(cropped_len).unwrap_or(u16::MAX);
        let large_n_fusion_tag = self.large_n_fusion_tag.and_then(|hit| {
            let rebased_status = match hit.cleavage_status {
                LargeFusionCleavageStatus::Cleavable => (crop_s0 < hit.scissile_cut
                    && hit.scissile_cut < crop_e0)
                    .then_some(LargeFusionCleavageStatus::Cleavable)?,
                LargeFusionCleavageStatus::BlockedProtease {
                    motif_span,
                    p1_prime,
                } => {
                    let ms0 = usize::from(motif_span.start_1based().saturating_sub(1));
                    let required_end = hit
                        .motif_recognition_end
                        .max(usize::from(motif_span.end_1based()).saturating_add(1));
                    if crop_s0 > ms0 || required_end > crop_e0 {
                        return None;
                    }
                    let rebased_ms1 = motif_span.start_1based().saturating_sub(shift);
                    let rebased_me1 = motif_span.end_1based().saturating_sub(shift);
                    let rebased_motif = ConstructSpan1::from_raw_1based(rebased_ms1, rebased_me1)?;
                    LargeFusionCleavageStatus::BlockedProtease {
                        motif_span: rebased_motif,
                        p1_prime,
                    }
                }
            };
            let rebased_s1 = hit.tag_span.start_1based().saturating_sub(shift).max(1);
            let rebased_e1 = hit
                .tag_span
                .end_1based()
                .saturating_sub(shift)
                .min(cropped_len_u16)
                .max(rebased_s1);
            let tag_span =
                ConstructSpan1::from_raw_1based(rebased_s1, rebased_e1).unwrap_or(hit.tag_span);
            Some(LargeFusionTagHit {
                kind: hit.kind,
                tag_span,
                protease_label: hit.protease_label,
                scissile_cut: hit.scissile_cut.saturating_sub(crop_s0),
                motif_recognition_end: hit
                    .motif_recognition_end
                    .saturating_sub(crop_s0)
                    .min(cropped_len),
                cleavage_status: rebased_status,
            })
        });
        Self {
            sp_override: self.sp_override,
            predicted_sp_clamp: self.predicted_sp_clamp,
            non_titratable_cys_masked: cropped_non_titratable_cys_masked,
            disulfide_redox: self.disulfide_redox,
            c_tag_policy,
            large_n_fusion_tag,
        }
    }
}

/// Evaluates [`CleavageMatureProfileDto`] honoring an explicit [`super::SignalPeptideOverride`]
/// and excluding `non_titratable_cys_masked` verified disulfide-bonded or metal-coordinated
/// cysteines strictly from Bjellqvist pI and pH 7.40 charge calculations while preserving full
/// molecular weight and $A_{280}$ extinction (`INV-PI-BINARY-CYS-MASK-1`).
#[inline]
#[must_use]
pub fn evaluate_cleavage_and_mature_profile_with_sp_and_masked_cys(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    sp_override: super::SignalPeptideOverride,
    non_titratable_cys_masked: u16,
) -> CleavageMatureProfileDto {
    evaluate_cleavage_and_mature_profile_with_options(
        polypeptide,
        intent,
        CleavageEvalOptions {
            sp_override,
            predicted_sp_clamp: PredictedSpClampPolicy::Unclamped,
            non_titratable_cys_masked,
            disulfide_redox: CleavageDisulfideRedoxPolicy::DefaultByIntent,
            c_tag_policy: ExtremeCTagPolicy::Detect,
            large_n_fusion_tag: None,
        },
    )
}

struct ResolvedCleavageBounds {
    detected_tags: Vec<DetectedTerminalTagDto>,
    blocked_protease_sites: Vec<BlockedProteaseSiteDto>,
    n_protease_site: Option<String>,
    c_protease_site: Option<String>,
    n_cleavage_mechanism: CleavageMechanism,
    canonical_leader: Option<ExpressionLeaderKind>,
    bare_cassette_protease_site: Option<String>,
    cleavage_pos_1based: Option<u16>,
    c_cleavage_pos_1based: Option<u16>,
    mature_start: usize,
    mature_end: usize,
    core_s0: usize,
    core_e0: usize,
}

fn insert_localized_sp_tag(
    detected_tags: &mut Vec<DetectedTerminalTagDto>,
    secreted_localized_sp: LocalizedSignalPeptide,
) -> Option<u16> {
    match secreted_localized_sp {
        LocalizedSignalPeptide::NativeLeading { span } => {
            if !detected_tags
                .iter()
                .any(|t| t.kind == TerminalTagKind::SignalPeptide)
            {
                // Keep downstream affinity tags (e.g. `SignalPeptide -> HisTag -> TEV -> Target`)
                // strictly non-overlapping with the leading SignalPeptide span in N-to-C order.
                detected_tags
                    .retain(|t| t.terminus != TagTerminus::NTerm || !t.span.overlaps(span));
                detected_tags.insert(
                    0,
                    DetectedTerminalTagDto {
                        kind: TerminalTagKind::SignalPeptide,
                        terminus: TagTerminus::NTerm,
                        span,
                    },
                );
            }
            Some(span.end_1based())
        }
        LocalizedSignalPeptide::MisorderedBehindTag { sp_span, .. } => {
            // Insert non-overlapping SP strictly after leading N-terminal affinity tags without
            // claiming Signal Peptidase I cleavage (`INV-SEAM-4`).
            if !detected_tags
                .iter()
                .any(|t| t.kind == TerminalTagKind::SignalPeptide)
            {
                let insert_idx = detected_tags
                    .iter()
                    .take_while(|t| t.terminus == TagTerminus::NTerm)
                    .count();
                detected_tags.insert(
                    insert_idx,
                    DetectedTerminalTagDto {
                        kind: TerminalTagKind::SignalPeptide,
                        terminus: TagTerminus::NTerm,
                        span: sp_span,
                    },
                );
            }
            None
        }
        LocalizedSignalPeptide::Absent => None,
    }
}

fn insert_n_term_large_fusion_tag_if_absent(
    detected_tags: &mut Vec<DetectedTerminalTagDto>,
    hit: LargeFusionTagHit,
) {
    if !detected_tags
        .iter()
        .any(|t| t.terminus == TagTerminus::NTerm && t.kind == hit.kind)
    {
        let insert_idx = detected_tags
            .iter()
            .take_while(|t| t.terminus == TagTerminus::NTerm)
            .count();
        detected_tags.insert(
            insert_idx,
            DetectedTerminalTagDto {
                kind: hit.kind,
                terminus: TagTerminus::NTerm,
                span: hit.tag_span,
            },
        );
    }
}

fn collect_blocked_protease_sites(
    n_protease: super::cassette::ProteaseSiteStatus,
    c_protease: super::cassette::ProteaseSiteStatus,
    blocked_large_n_fusion: Option<(&'static str, ConstructSpan1, crate::types::Residue)>,
    cleavage_pos_1based: Option<u16>,
) -> Vec<BlockedProteaseSiteDto> {
    let mut blocked_protease_sites = Vec::new();
    if let Some((label, motif_span, p1_prime)) = n_protease.blocked() {
        let superseded = cleavage_pos_1based
            .is_some_and(|cut| usize::from(cut) > usize::from(motif_span.end_1based()));
        if !superseded {
            blocked_protease_sites.push(BlockedProteaseSiteDto {
                label: label.to_owned(),
                terminus: TagTerminus::NTerm,
                motif_span,
                p1_prime,
            });
        }
    }
    if let Some((label, motif_span, p1_prime)) = blocked_large_n_fusion {
        let superseded = cleavage_pos_1based
            .is_some_and(|cut| usize::from(cut) > usize::from(motif_span.end_1based()));
        if !superseded
            && !blocked_protease_sites
                .iter()
                .any(|s| s.terminus == TagTerminus::NTerm && s.motif_span == motif_span)
        {
            blocked_protease_sites.push(BlockedProteaseSiteDto {
                label: label.to_owned(),
                terminus: TagTerminus::NTerm,
                motif_span,
                p1_prime,
            });
        }
    }
    if let Some((label, motif_span, p1_prime)) = c_protease.blocked() {
        blocked_protease_sites.push(BlockedProteaseSiteDto {
            label: label.to_owned(),
            terminus: TagTerminus::CTerm,
            motif_span,
            p1_prime,
        });
    }
    blocked_protease_sites
}

struct NTermCleavageState {
    mature_start: usize,
    cleavage_pos_1based: Option<u16>,
    n_prot_label: Option<&'static str>,
    n_cleavage_mechanism: CleavageMechanism,
    large_n_core_end: usize,
    blocked_large_n_fusion: Option<(&'static str, ConstructSpan1, crate::types::Residue)>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "seq_len is clamped to <= u16::MAX so all cleavage indices fit u16"
)]
fn apply_large_n_fusion_to_bounds(
    seq_len: usize,
    large_n_fusion_tag: Option<LargeFusionTagHit>,
    detected_tags: &mut Vec<DetectedTerminalTagDto>,
    state: &mut NTermCleavageState,
) {
    let Some(hit) = large_n_fusion_tag else {
        return;
    };
    if hit.scissile_cut == 0 || seq_len.saturating_sub(hit.scissile_cut) < MIN_MATURE_CORE_LEN {
        return;
    }
    insert_n_term_large_fusion_tag_if_absent(detected_tags, hit);
    match hit.cleavage_status {
        LargeFusionCleavageStatus::Cleavable => {
            if hit.scissile_cut >= state.mature_start {
                state.mature_start = hit.scissile_cut;
                state.cleavage_pos_1based = Some(hit.scissile_cut as u16);
                state.n_prot_label = Some(hit.protease_label);
                state.n_cleavage_mechanism = CleavageMechanism::EngineeredTagProtease {
                    protease: EngineeredProteaseKind::from_protease_label(hit.protease_label),
                    p1_prime_blocked: false,
                };
            }
            state.large_n_core_end = hit.motif_recognition_end.min(seq_len);
        }
        LargeFusionCleavageStatus::BlockedProtease {
            motif_span,
            p1_prime,
        } => {
            state.blocked_large_n_fusion = Some((hit.protease_label, motif_span, p1_prime));
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "seq_len is clamped to <= u16::MAX so all cleavage indices fit u16"
)]
fn initial_n_term_cleavage_state(
    n_protease: super::cassette::ProteaseSiteStatus,
    native_secreted_sp: Option<u16>,
    canonical_leader: Option<ExpressionLeaderKind>,
) -> NTermCleavageState {
    let sp_mechanism_label = canonical_leader.map_or(
        "Signal peptidase I",
        ExpressionLeaderKind::cleavage_mechanism_label,
    );
    let (mature_start, cleavage_pos_1based, n_prot_label, n_cleavage_mechanism) =
        match (n_protease.cleavable(), native_secreted_sp) {
            (Some(np), sp_opt) if sp_opt.is_none_or(|sp| np.scissile_cut >= usize::from(sp)) => (
                np.scissile_cut,
                Some(np.scissile_cut as u16),
                Some(np.label),
                CleavageMechanism::EngineeredTagProtease {
                    protease: EngineeredProteaseKind::from_protease_label(np.label),
                    p1_prime_blocked: false,
                },
            ),
            (_, Some(sp_end)) => (
                usize::from(sp_end),
                Some(sp_end),
                Some(sp_mechanism_label),
                CleavageMechanism::EndogenousSignalPeptidase,
            ),
            _ => (0usize, None, None, CleavageMechanism::None),
        };
    NTermCleavageState {
        mature_start,
        cleavage_pos_1based,
        n_prot_label,
        n_cleavage_mechanism,
        large_n_core_end: 0,
        blocked_large_n_fusion: None,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "seq_len is clamped to <= u16::MAX so all cleavage indices fit u16"
)]
fn resolve_cleavage_and_core_bounds(
    seq_len: usize,
    cassette: super::cassette::TerminalCassetteScan,
    secreted_localized_sp: LocalizedSignalPeptide,
    large_n_fusion_tag: Option<LargeFusionTagHit>,
) -> ResolvedCleavageBounds {
    let mut detected_tags = cassette.detected_tags;
    let native_secreted_sp = insert_localized_sp_tag(&mut detected_tags, secreted_localized_sp);
    let canonical_leader = cassette.canonical_leader;
    let mut n_state =
        initial_n_term_cleavage_state(cassette.n_protease, native_secreted_sp, canonical_leader);
    apply_large_n_fusion_to_bounds(
        seq_len,
        large_n_fusion_tag,
        &mut detected_tags,
        &mut n_state,
    );

    let (mature_end, c_cleavage_pos_1based, c_prot_label) = if let Some(cp) =
        cassette.c_protease.cleavable()
        && cp.scissile_cut >= n_state.mature_start + MIN_MATURE_CORE_LEN
        && cp.scissile_cut < seq_len
    {
        (
            cp.scissile_cut,
            Some(cp.scissile_cut as u16),
            Some(cp.label),
        )
    } else {
        (seq_len, None, None)
    };
    let blocked_protease_sites = collect_blocked_protease_sites(
        cassette.n_protease,
        cassette.c_protease,
        n_state.blocked_large_n_fusion,
        n_state.cleavage_pos_1based,
    );
    if n_state.n_cleavage_mechanism.is_none()
        && let Some(first_n_blocked) = blocked_protease_sites
            .iter()
            .find(|s| s.terminus == TagTerminus::NTerm)
    {
        n_state.n_cleavage_mechanism = CleavageMechanism::EngineeredTagProtease {
            protease: EngineeredProteaseKind::from_protease_label(&first_n_blocked.label),
            p1_prime_blocked: true,
        };
    }

    let n_protease_site = n_state.n_prot_label.map(str::to_owned);
    let c_protease_site = c_prot_label.map(str::to_owned);
    let bare_cassette_protease_site = if n_protease_site.is_none() && c_protease_site.is_none() {
        cassette.bare_cassette_protease_site.map(str::to_owned)
    } else {
        None
    };
    let mut core_s0 = cassette
        .n_synthetic_end
        .max(n_state.mature_start)
        .max(n_state.large_n_core_end);
    let mut core_e0 = cassette.c_synthetic_start.min(mature_end);
    let min_core = MIN_MATURE_CORE_LEN.min(mature_end.saturating_sub(n_state.mature_start));
    if core_e0.saturating_sub(core_s0) < min_core {
        core_s0 = n_state.mature_start;
        core_e0 = mature_end;
    }

    ResolvedCleavageBounds {
        detected_tags,
        blocked_protease_sites,
        n_protease_site,
        c_protease_site,
        n_cleavage_mechanism: n_state.n_cleavage_mechanism,
        canonical_leader,
        bare_cassette_protease_site,
        cleavage_pos_1based: n_state.cleavage_pos_1based,
        c_cleavage_pos_1based,
        mature_start: n_state.mature_start,
        mature_end,
        core_s0,
        core_e0,
    }
}

/// Canonical single-source-of-truth cleavage and mature biophysical profile evaluator honoring
/// [`CleavageEvalOptions`] (signal-peptide override, Bjellqvist non-titratable Cys masking,
/// exact-wild-type `C-tag` guard, and `.pdom`-verified N-terminal large fusion tag cleavage).
#[must_use]
struct SliceBiophysSnapshot {
    len: u16,
    mw_da: f32,
    pi: f32,
    charge_ph74: f32,
    a280_molar: u32,
    a280_molar_reduced: Option<u32>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Slice length is clamped to <= u16::MAX and bounded polypeptide net charge fits finite IEEE-754 f32"
)]
fn evaluate_slice_biophys_snapshot(
    slice: &[crate::types::Residue],
    intent: ConstructCompartmentIntent,
    masked_cys: u16,
    proven_ss: Option<u16>,
) -> SliceBiophysSnapshot {
    let comp = AaComposition::from_residues(slice);
    let (titratable, _) = comp.without_titratable_cys(masked_cys);
    SliceBiophysSnapshot {
        len: slice.len() as u16,
        mw_da: round_2dp(compute_molecular_weight_da_with_disulfides(
            &comp, intent, proven_ss,
        )),
        pi: round_2dp(titratable.isoelectric_point()),
        charge_ph74: round_2dp(titratable.net_charge_at_ph_f64(7.40) as f32),
        a280_molar: compute_molar_extinction_280_with_disulfides(&comp, intent, proven_ss),
        a280_molar_reduced: compute_optional_reduced_molar_extinction_280_with_disulfides(
            &comp, intent, proven_ss,
        ),
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Sequence span indices are clamped to <= u16::MAX"
)]
pub fn evaluate_cleavage_and_mature_profile_with_options(
    polypeptide: crate::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    options: CleavageEvalOptions,
) -> CleavageMatureProfileDto {
    let residues = polypeptide.residues();
    let seq_len = residues.len().min(usize::from(u16::MAX));
    if seq_len == 0 {
        return CleavageMatureProfileDto {
            neo_n_terminus: '-',
            mature_n_degron: Some(evaluate_n_degron_audit(&[])),
            ..CleavageMatureProfileDto::default()
        };
    }

    let slice = &residues[..seq_len];
    let clamped_poly = polypeptide
        .subslice(0..seq_len)
        .unwrap_or_else(|| crate::types::PolypeptideSlice::cropped(slice));
    let (localized_sp, cassette) = localize_tag_aware_signal_peptide(
        clamped_poly,
        options.sp_override,
        options.predicted_sp_clamp,
        options.c_tag_policy,
    );
    let secreted_localized_sp = if matches!(
        intent,
        ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
    ) && localized_sp
        .cleavage_end()
        .is_some_and(|sp| seq_len.saturating_sub(usize::from(sp)) >= MIN_MATURE_CORE_LEN)
    {
        localized_sp
    } else {
        LocalizedSignalPeptide::Absent
    };
    let effective_large_n_fusion = options.large_n_fusion_tag.or_else(|| {
        super::fusion_tags::detect_blocked_builtin_fusion_site(clamped_poly, options.sp_override)
    });
    let bounds = resolve_cleavage_and_core_bounds(
        seq_len,
        cassette,
        secreted_localized_sp,
        effective_large_n_fusion,
    );

    let mature_slice = &slice[bounds.mature_start..bounds.mature_end];
    let neo_n = mature_slice.first().map_or('-', |r| r.to_char());
    let was_n_cleaved = bounds.cleavage_pos_1based.is_some();
    let nt_pyroglutamate_risk = (was_n_cleaved && matches!(neo_n, 'Q' | 'E'))
        || (!was_n_cleaved && polypeptide.termini().has_intact_n_term() && neo_n == 'Q');

    let (_, mature_proven_ss) = options.disulfide_redox.proven_pair_counts();
    // INV-CORE-EXPRESSED-REDUCED-6: expressed_* metrics strictly report the reduced
    // (all-free-thiol, 0 disulfides, 0 masked Cys) nascent polypeptide state, matching
    // `exact_mass.expressed.average_da` within <= 0.01 Da across all compartments/templates.
    // Oxidized disulfide adjustments and non-titratable Cys masking apply strictly to `mature_*`.
    let exp =
        evaluate_slice_biophys_snapshot(slice, ConstructCompartmentIntent::Cytosolic, 0, Some(0));
    let mat = evaluate_slice_biophys_snapshot(
        mature_slice,
        intent,
        options.non_titratable_cys_masked,
        mature_proven_ss,
    );

    CleavageMatureProfileDto {
        detected_tags: bounds.detected_tags,
        blocked_protease_sites: bounds.blocked_protease_sites,
        n_protease_site: bounds.n_protease_site,
        c_protease_site: bounds.c_protease_site,
        n_cleavage_mechanism: bounds.n_cleavage_mechanism,
        canonical_leader: bounds.canonical_leader,
        bare_cassette_protease_site: bounds.bare_cassette_protease_site,
        cleavage_pos: bounds.cleavage_pos_1based.and_then(ConstructPos1::new),
        c_cleavage_pos: bounds.c_cleavage_pos_1based.and_then(ConstructPos1::new),
        mature_span: ConstructSpan1::from_raw_1based(
            (bounds.mature_start + 1) as u16,
            bounds.mature_end as u16,
        ),
        target_core_span: ConstructSpan1::from_raw_1based(
            (bounds.core_s0 + 1) as u16,
            bounds.core_e0 as u16,
        ),
        expressed_len: exp.len,
        expressed_mw_da: exp.mw_da,
        expressed_pi: exp.pi,
        expressed_charge_ph74: exp.charge_ph74,
        expressed_a280_molar: exp.a280_molar,
        mature_len: mat.len,
        mature_mw_da: mat.mw_da,
        mature_pi: mat.pi,
        mature_charge_ph74: mat.charge_ph74,
        mature_a280_molar: mat.a280_molar,
        mature_a280_molar_reduced: mat.a280_molar_reduced,
        neo_n_terminus: neo_n,
        nt_pyroglutamate_risk,
        mature_n_degron: Some(evaluate_n_degron_audit(mature_slice)),
        n_degron_summary: None,
    }
}

impl CleavageMatureProfileDto {
    /// Reconciles `mature_mw_da`, `mature_a280_molar`, and `mature_a280_molar_reduced` against an
    /// authoritative span-reconciled 3D disulfide pair count inside `mature_span` so excised
    /// tag/signal-peptide disulfides never inflate mature $\varepsilon_{280}$ or distort oxidized
    /// molecular weight (`INV-TRUST-REDOX-1`).
    pub fn reconcile_proven_3d_mature_a280(
        &mut self,
        mature_residues: &[crate::types::Residue],
        intent: ConstructCompartmentIntent,
        mature_pairs: u16,
    ) {
        let mature_comp = AaComposition::from_residues(mature_residues);
        self.mature_mw_da = round_2dp(compute_molecular_weight_da_with_disulfides(
            &mature_comp,
            intent,
            Some(mature_pairs),
        ));
        self.mature_a280_molar =
            compute_molar_extinction_280_with_disulfides(&mature_comp, intent, Some(mature_pairs));
        self.mature_a280_molar_reduced =
            compute_optional_reduced_molar_extinction_280_with_disulfides(
                &mature_comp,
                intent,
                Some(mature_pairs),
            );
    }
}

impl CleavageDisulfideRedoxPolicy {
    #[inline]
    const fn proven_pair_counts(self) -> (Option<u16>, Option<u16>) {
        match self {
            Self::DefaultByIntent => (None, None),
            Self::Proven3d {
                expressed_pairs,
                mature_pairs,
            } => (Some(expressed_pairs), Some(mature_pairs)),
        }
    }
}

#[cfg(test)]
mod tests;
