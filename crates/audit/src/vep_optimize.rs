//! Single-Pass `PVVEP08` Potts-Guided Multi-Mutant Construct Optimization Service
//! (`pvault_audit::vep_optimize`, `RM-179`, `INV-PVVEP-OPTIMIZE-4SURFACE-1`).
//!
//! Reuses Wave 2's single-pass [`VepLandscapeDriver::compute_landscape`] and [`FunctionalSiteLocks`]
//! together with Wave 1's pure-safe-Rust [`optimize_constructs`] Potts + Hopfield optimizer, adding
//! fail-closed epistemic/template-mismatch/apo-metal safety locking, user `lock_sites` /
//! `allowed_aas` constraint merging, and hoisted 1D/3D biophysical developability cross-checks.

use crate::chain_eval::motifs::scan_mature_nglyc_sequon_spans;
use crate::chain_eval::pvtopo::{
    PvTopoWtSpModalities, VaultPvTopoSpContext, detect_wt_sp_end_with_pvtopo_in_vault,
    detect_wt_sp_end_with_pvtopo_modalities, extract_standalone_afdb_3d_features,
};
use crate::dto::MsaSourceKind;
use crate::projection::AtomConstructProjection;
use crate::structural_model::Domain3dModality;
use crate::vep_landscape::{
    FunctionalLockReason, FunctionalLockSpanDto, HoloCofactorLockSource,
    VEP_SCORE_UNIT_CALIBRATED_NATS, VepDriverContext, VepLandscapeDriver, VepLandscapeRegime,
    VepLandscapeRequest, VepLandscapeResult, VepTargetInput, push_rle_functional_lock_site,
};
use pvault_3d::hse::{
    CysRedoxState, HseSapInput, PerResidue3dQuality, SAP_8A_PATCH_THRESHOLD, SurfaceSapProfile,
    compute_surface_sap_profile,
};
use pvault_core::biophysics::pvvep::{
    CANONICAL_AA_MASK, FunctionalLockBits, MAX_VEP_SEQ_LEN, MutationBudget, NUM_AA_CHANNELS,
    OptimizeConfig, OptimizeStrategy, OptimizedConstruct, SiteConstraint, optimize_constructs,
};
use pvault_core::biophysics::{
    AaComposition, BLACK_MOULD_SHIFTED_HYDROPHOBICITY, ConstructCompartmentIntent, ExpressionHost,
    PROTEIN_SOL_LOW_THRESHOLD, is_in_ph74_isoelectric_zone, is_sap_hydrophobic_patch_center,
    signal_peptide_cleavage_pos,
};
use pvault_core::epistasis::{
    ResidueBurialClass, build_tm_helix_mask, clean_zero_f32, project_seq_mask_to_atoms,
};
use pvault_core::types::{ConstructSpan1, PolypeptideSlice, Residue, StructureSource};
#[cfg(test)]
use pvault_query::service::MappedPvTopoModel;
use pvault_query::service::StagedStructureResolver;
use pvault_storage::backend::VaultStorage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::num::{NonZeroU16, NonZeroUsize};

/// Hard upper bound on multi-mutant Hamming budget across CLI, REST, and MCP (`1..=12`).
pub const MAX_OPTIMIZE_MUTATIONS: u16 = 12;

/// Hard upper bound on `top_k` proposed constructs across CLI and REST (`1..=50`).
pub const MAX_OPTIMIZE_TOP_K: usize = 50;

/// Default lower mutation budget (`1`).
pub const DEFAULT_OPTIMIZE_MIN_MUTATIONS: u16 = 1;

/// Default upper mutation budget (`3`).
pub const DEFAULT_OPTIMIZE_MAX_MUTATIONS: u16 = 3;

/// Default number of diverse top-ranked constructs (`10`).
pub const DEFAULT_OPTIMIZE_TOP_K: usize = 10;

/// Default minimum pairwise Hamming distance between returned constructs (`1`).
pub const DEFAULT_OPTIMIZE_MIN_HAMMING: u16 = 1;

/// Default deterministic PRNG seed (`42`).
pub const DEFAULT_OPTIMIZE_SEED: u64 = 42;

/// Canonical optimization objective statement clarifying that candidates strictly maximize pure
/// calibrated `PVVEP08` `total_delta_e` (nats) while developability metrics are zero-weight
/// diagnostic telemetry (`INV-OPT-TOWER-UNITS-4`).
pub const OPTIMIZE_OBJECTIVE_PURE_PVVEP08_NATS: &str = "maximize_pvvep08_total_delta_e_nats; developability is diagnostic telemetry (zero penalty weight)";

/// Canonical optimization objective statement when opt-in hard developability constraints are
/// enforced (`DevelopabilityConstraintPolicy::EnforceHardConstraints`).
pub const OPTIMIZE_OBJECTIVE_CONSTRAINED_PVVEP08_NATS: &str = "maximize_pvvep08_total_delta_e_nats; hard developability constraints enforced (no free Cys, no discordant_msa_3d single edits, no pI 6.9-7.9 precipitation shift, no SAP-8A >= 0.50 surface hydrophobic patch gain)";

const DEFAULT_BEAM_WIDTH: usize = 16;
const DEFAULT_MCMC_CHAINS: usize = 4;
const DEFAULT_MCMC_STEPS: usize = 600;
const DEFAULT_HYBRID_MCMC_STEPS: usize = 400;
const DEFAULT_MCMC_TEMP_START: f32 = 1.0;
const DEFAULT_HYBRID_TEMP_START: f32 = 0.8;
const DEFAULT_MCMC_TEMP_END: f32 = 0.05;

// =============================================================================
// Public Domain ADTs & Wire DTOs
// =============================================================================

/// Closed 1-byte optimization search strategy selector (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum OptimizeStrategyKind {
    Beam = 1,
    Mcmc = 2,
    #[default]
    BeamThenMcmc = 3,
}

const _: () = assert!(core::mem::size_of::<OptimizeStrategyKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<OptimizeStrategyKind>>() == 1);

impl OptimizeStrategyKind {
    /// Parses a wire strategy token (`beam`, `mcmc`, `beam_then_mcmc`, `beam-then-mcmc`).
    pub fn parse_wire(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "beam" | "beam_search" | "beam-search" => Ok(Self::Beam),
            "mcmc" | "gibbs" | "gibbs_mcmc" | "gibbs-mcmc" => Ok(Self::Mcmc),
            "beam_then_mcmc" | "beam-then-mcmc" | "hybrid" => Ok(Self::BeamThenMcmc),
            other => anyhow::bail!(
                "Unsupported optimization strategy '{other}'; expected one of 'beam', 'mcmc', or 'beam_then_mcmc'"
            ),
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Beam => "beam",
            Self::Mcmc => "mcmc",
            Self::BeamThenMcmc => "beam_then_mcmc",
        }
    }

    #[must_use]
    pub const fn to_core_strategy(self, seed: u64) -> OptimizeStrategy {
        let beam_width = NonZeroUsize::MIN.saturating_add(DEFAULT_BEAM_WIDTH - 1);
        let num_chains = NonZeroUsize::MIN.saturating_add(DEFAULT_MCMC_CHAINS - 1);
        let mcmc_steps = NonZeroUsize::MIN.saturating_add(DEFAULT_MCMC_STEPS - 1);
        let hybrid_steps = NonZeroUsize::MIN.saturating_add(DEFAULT_HYBRID_MCMC_STEPS - 1);
        match self {
            Self::Beam => OptimizeStrategy::BeamSearch { beam_width },
            Self::Mcmc => OptimizeStrategy::GibbsMcmc {
                num_chains,
                steps_per_chain: mcmc_steps,
                temp_start: DEFAULT_MCMC_TEMP_START,
                temp_end: DEFAULT_MCMC_TEMP_END,
                seed,
            },
            Self::BeamThenMcmc => OptimizeStrategy::BeamThenMcmc {
                beam_width,
                num_chains,
                steps_per_chain: hybrid_steps,
                temp_start: DEFAULT_HYBRID_TEMP_START,
                temp_end: DEFAULT_MCMC_TEMP_END,
                seed,
            },
        }
    }
}

/// Closed 1-byte policy governing automatic functional & apo-metal residue locking.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FunctionalLockPolicy {
    /// Lock catalytic active sites, holo `PV3DCOF2` metal/cofactor contacts, intrachain
    /// disulfides, `PV3DASM2`/inline oligomeric interfaces, and apo-metal `cofactor_blind` sites.
    #[default]
    AutoLockFunctional = 1,
    /// Apply only epistemic/3D-safety locks plus explicit user `lock_sites`.
    UserOnly = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FunctionalLockPolicy>>() == 1);

impl FunctionalLockPolicy {
    #[inline]
    #[must_use]
    pub const fn from_bool(auto_lock: bool) -> Self {
        if auto_lock {
            Self::AutoLockFunctional
        } else {
            Self::UserOnly
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_auto_lock(self) -> bool {
        matches!(self, Self::AutoLockFunctional)
    }
}

/// Closed 1-byte policy governing fast 1D/3D biophysical developability cross-checks.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DevelopabilityCheckMode {
    #[default]
    Enabled = 1,
    Skipped = 2,
}

const _: () = assert!(core::mem::size_of::<Option<DevelopabilityCheckMode>>() == 1);

impl DevelopabilityCheckMode {
    #[inline]
    #[must_use]
    pub const fn from_bool(enabled: bool) -> Self {
        if enabled {
            Self::Enabled
        } else {
            Self::Skipped
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Closed 1-byte policy governing opt-in hard developability constraint enforcement
/// (`size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DevelopabilityConstraintPolicy {
    /// Default: maximize pure `PVVEP08` `total_delta_e` (nats) and report developability as
    /// zero-weight diagnostic telemetry.
    #[default]
    TelemetryOnly = 1,
    /// Strictly reject candidate edits/constructs that introduce free unpaired Cys, contain any
    /// `DiscordantMsa3d` single edit, shift mutant `pI` into (or fail to move away from 7.4
    /// within) the physiological `6.9..=7.9` isoelectric precipitation zone, or create/worsen a
    /// canonical Chennamsetty (2009) `SAP-8Å >= 0.50` globular hydrophobic aggregation patch under
    /// soluble (`Cytosolic | Secreted`) intent (`INV-W2B-SAP8A-CANONICAL-7`).
    EnforceHardConstraints = 2,
}

const _: () = assert!(core::mem::size_of::<DevelopabilityConstraintPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DevelopabilityConstraintPolicy>>() == 1);

impl DevelopabilityConstraintPolicy {
    #[inline]
    #[must_use]
    pub const fn from_bool(enforce: bool) -> Self {
        if enforce {
            Self::EnforceHardConstraints
        } else {
            Self::TelemetryOnly
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_enforced(self) -> bool {
        matches!(self, Self::EnforceHardConstraints)
    }
}

/// Closed 1-byte category of a newly introduced biophysical sequence liability (`mutant \ wt`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum IntroducedLiabilityKind {
    FreeCys = 1,
    NGlycosylation = 2,
    Deamidation = 3,
    AspIsomerization = 4,
    ProteaseSite = 5,
}

const _: () = assert!(core::mem::size_of::<IntroducedLiabilityKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<IntroducedLiabilityKind>>() == 1);

/// One canonical single-site substitution in an optimized multi-mutant construct.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct OptimizeMutationDto {
    pub notation: String,
    pub pos_1based: u16,
    pub wt_aa: String,
    pub mut_aa: String,
}

/// One newly introduced biophysical liability motif (`mutant \ wt`) in 1-based coordinates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct IntroducedMotifLiabilityDto {
    pub kind: IntroducedLiabilityKind,
    pub label: String,
    pub pos_1based: u16,
    pub span_end_1based: u16,
}

/// Fast 1D/3D biophysical developability delta relative to wild-type for one proposed construct.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructDevelopabilityDeltaDto {
    pub pi_wt: f32,
    pub pi_mutant: f32,
    pub pi_delta: f32,
    pub net_charge_ph74_wt: f32,
    pub net_charge_ph74_mutant: f32,
    pub net_charge_ph74_delta: f32,
    pub gravy_wt: f32,
    pub gravy_mutant: f32,
    pub gravy_delta: f32,
    pub solubility_wt: f32,
    pub solubility_mutant: f32,
    pub solubility_delta: f32,
    pub introduced_free_cys_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub introduced_free_cys_positions: Vec<u16>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub introduced_liabilities: Vec<IntroducedMotifLiabilityDto>,
    pub has_3d_surface: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposed_mutations_count: Option<u16>,
    /// Count of mutated sites in the Hamelryck (2005) semi-buried boundary shell (`6 <= hse_up <= 12`,
    /// excluding buried/disulfide/metal-coordinated cysteines; `INV-F3-SURFACE-BURIAL-COHERENCE-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_mutations_count: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buried_mutations_count: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposed_hydrophobic_gain_count: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mutated_site_wt_sap_8a: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_note: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub developability_warnings: Vec<String>,
}

/// One ranked multi-mutant candidate returned by [`PvvepOptimizeService::optimize`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct OptimizedConstructCandidateDto {
    pub rank: u16,
    pub mutations: Vec<OptimizeMutationDto>,
    pub mutation_summary: String,
    pub hamming_from_wt: u16,
    pub total_delta_e: f32,
    pub additive_delta_e: f32,
    pub epistatic_delta_e: f32,
    /// Pass-1 unattenuated `EvoTowerV6` total ΔE in calibrated physical nats (`None` when Evo
    /// tower is inactive or uncovered at mutated sites; `INV-OPT-TOWER-UNITS-4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evo_delta_e: Option<f32>,
    /// Pass-1 unattenuated `Struct3dTowerV4` total ΔE in calibrated physical nats (`None` when 3D
    /// tower is inactive, all mutated sites are unmodeled, or any site is `template_mismatch`;
    /// clamped `<= 0.0` on `cofactor_blind` sites; `INV-OPT-TOWER-UNITS-4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub struct3d_delta_e: Option<f32>,
    pub mutated_sequence: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub developability: Option<ConstructDevelopabilityDeltaDto>,
}

/// Complete response payload for `RM-179` Potts-guided construct optimization across all 4 surfaces.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructOptimizeResponseDto {
    pub target_label: String,
    pub wt_seq: String,
    pub seq_len: usize,
    pub regime: VepLandscapeRegime,
    pub score_unit: String,
    /// Explicit optimization objective & diagnostic telemetry contract (`INV-OPT-TOWER-UNITS-4`).
    pub objective: String,
    /// 1-based closed residue span on which developability metrics were computed
    /// (`(sp_end + 1)..=seq_len` when a cleaved SP is detected under `Secreted` intent,
    /// `1..=seq_len` when full-length developability is active, `None` when skipped;
    /// `INV-OPT-MATURE-DEV-COORDS-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub developability_span: Option<ConstructSpan1>,
    pub sigma_fused_nats: f32,
    pub neff: f32,
    /// Scoring MSA Ekeberg `Neff` actually consumed by `PVVEP08` `EvoTower` (`None` under 3D-only;
    /// matches `evaluate_construct` on the same target, `INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_neff: Option<f32>,
    /// Estimator basis for `msa_neff` (`"raw_sample_ekeberg_pool"` when populated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_neff_basis: Option<pvault_core::types::NeffBasisKind>,
    /// Number of aligned rows in the `<= 2,048`-row MSA pool actually consumed by `PVVEP08` `EvoTower`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_pool_rows: Option<u32>,
    /// Single-cluster Ekeberg `Neff` of the matched vault cluster prior to multi-cluster pooling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_neff: Option<f32>,
    /// Estimator basis for `cluster_neff` (`"horvitz_thompson_cluster"` when populated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_neff_basis: Option<pvault_core::types::NeffBasisKind>,
    /// Provenance of the evolutionary MSA used for `PVVEP08` scoring.
    pub msa_source: MsaSourceKind,
    pub vep_model_label: String,
    pub strategy: OptimizeStrategyKind,
    pub min_mutations: u16,
    pub max_mutations: u16,
    pub seed: u64,
    pub auto_lock_functional: bool,
    pub total_locked_sites: usize,
    pub mutable_sites_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub functional_locks: Vec<FunctionalLockSpanDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock_coverage_note: Option<String>,
    pub candidates: Vec<OptimizedConstructCandidateDto>,
}

/// Cohesive request bundle for [`PvvepOptimizeService::optimize`].
#[derive(Copy, Clone)]
pub struct PvvepOptimizeRequest<'a> {
    pub target: VepTargetInput<'a>,
    pub min_mutations: u16,
    pub max_mutations: u16,
    pub lock_policy: FunctionalLockPolicy,
    pub lock_sites: Option<&'a str>,
    pub allowed_aas: Option<&'a str>,
    pub strategy: OptimizeStrategyKind,
    pub top_k: usize,
    pub min_pairwise_hamming: u16,
    pub seed: u64,
    pub developability_mode: DevelopabilityCheckMode,
    pub developability_constraints: DevelopabilityConstraintPolicy,
    pub intent: ConstructCompartmentIntent,
    pub host: Option<ExpressionHost>,
    pub staged_resolver: Option<&'a dyn StagedStructureResolver>,
}

impl<'a> PvvepOptimizeRequest<'a> {
    /// Builds a request populated with tuned `RM-179` defaults (`1..=3` mutations,
    /// `AutoLockFunctional`, `BeamThenMcmc`, `top_k = 10`, `min_pairwise_hamming = 1`, `seed = 42`,
    /// `DevelopabilityCheckMode::Enabled`, `DevelopabilityConstraintPolicy::TelemetryOnly`, `Cytosolic`).
    #[must_use]
    pub const fn with_defaults(target: VepTargetInput<'a>) -> Self {
        Self {
            target,
            min_mutations: DEFAULT_OPTIMIZE_MIN_MUTATIONS,
            max_mutations: DEFAULT_OPTIMIZE_MAX_MUTATIONS,
            lock_policy: FunctionalLockPolicy::AutoLockFunctional,
            lock_sites: None,
            allowed_aas: None,
            strategy: OptimizeStrategyKind::BeamThenMcmc,
            top_k: DEFAULT_OPTIMIZE_TOP_K,
            min_pairwise_hamming: DEFAULT_OPTIMIZE_MIN_HAMMING,
            seed: DEFAULT_OPTIMIZE_SEED,
            developability_mode: DevelopabilityCheckMode::Enabled,
            developability_constraints: DevelopabilityConstraintPolicy::TelemetryOnly,
            intent: ConstructCompartmentIntent::Cytosolic,
            host: None,
            staged_resolver: None,
        }
    }
}

// =============================================================================
// Constraint Parsing & Validation Helpers
// =============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ParsedSpan1 {
    start_1: u16,
    end_1: u16,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ParsedAllowedAaRule {
    span: ParsedSpan1,
    mask: u32,
}

#[derive(Clone, Debug)]
struct ValidatedOptimizeRequest {
    min_mutations: NonZeroU16,
    max_mutations: NonZeroU16,
    top_k: NonZeroUsize,
    min_pairwise_hamming: u16,
    lock_spans: Vec<ParsedSpan1>,
    allowed_rules: Vec<ParsedAllowedAaRule>,
}

fn parse_pos_or_span_1based(token: &str, field: &str) -> anyhow::Result<ParsedSpan1> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Invalid {field}: empty position token");
    }
    if let Some((a, b)) = trimmed.split_once('-') {
        let start_1: u16 = a
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid {field} span start '{a}' in '{trimmed}'"))?;
        let end_1: u16 = b
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid {field} span end '{b}' in '{trimmed}'"))?;
        if start_1 == 0 || end_1 == 0 || start_1 > end_1 {
            anyhow::bail!(
                "Invalid {field} span '{trimmed}': expected 1-based inclusive start..=end with 1 <= start <= end"
            );
        }
        return Ok(ParsedSpan1 { start_1, end_1 });
    }
    let pos_1: u16 = trimmed.parse().map_err(|_| {
        anyhow::anyhow!(
            "Invalid {field} position '{trimmed}': expected 1-based integer or 'start-end'"
        )
    })?;
    if pos_1 == 0 {
        anyhow::bail!("Invalid {field} position '0': coordinates are 1-based");
    }
    Ok(ParsedSpan1 {
        start_1: pos_1,
        end_1: pos_1,
    })
}

fn parse_lock_sites_spans(raw: Option<&str>) -> anyhow::Result<Vec<ParsedSpan1>> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut spans = Vec::new();
    for tok in text.split([',', ';', ' ', '\t', '\n', '\r']) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        spans.push(parse_pos_or_span_1based(t, "lock_sites")?);
    }
    if spans.is_empty() {
        anyhow::bail!("lock_sites contained no valid 1-based positions");
    }
    Ok(spans)
}

fn parse_allowed_aa_mask(rhs: &str, rule_token: &str) -> anyhow::Result<u32> {
    let trimmed = rhs.trim();
    if trimmed.is_empty() {
        anyhow::bail!(
            "Invalid allowed_aas rule '{rule_token}': amino-acid set after '=' must not be empty"
        );
    }
    let mut mask = 0u32;
    for ch in trimmed.chars() {
        if ch == ',' || ch == '/' || ch.is_ascii_whitespace() {
            continue;
        }
        if !ch.is_ascii() {
            anyhow::bail!(
                "Invalid allowed_aas rule '{rule_token}': non-ASCII amino-acid character '{ch}'"
            );
        }
        let Some(res) = Residue::from_ascii(ch as u8) else {
            anyhow::bail!(
                "Invalid allowed_aas rule '{rule_token}': unrecognized amino-acid '{ch}'"
            );
        };
        if !res.is_canonical() {
            anyhow::bail!(
                "Invalid allowed_aas rule '{rule_token}': non-canonical amino-acid '{ch}'; only the 20 standard amino acids ACDEFGHIKLMNPQRSTVWY are allowed"
            );
        }
        mask |= 1u32 << res.as_u8();
    }
    if mask == 0 {
        anyhow::bail!(
            "Invalid allowed_aas rule '{rule_token}': amino-acid set after '=' contained zero canonical amino acids"
        );
    }
    Ok(mask)
}

fn parse_allowed_aas_rules(raw: Option<&str>) -> anyhow::Result<Vec<ParsedAllowedAaRule>> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut rules = Vec::new();
    for entry in text.split([';', '\n', '\r']) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Allow whitespace-separated `42=V,I,L 67-70=A,S` rules too.
        for tok in trimmed.split_whitespace() {
            let Some((lhs, rhs)) = tok.split_once('=') else {
                anyhow::bail!(
                    "Invalid allowed_aas rule '{tok}': expected '<pos_or_span>=<AA[,AA...]>' (e.g. '42=V,I,L')"
                );
            };
            let span = parse_pos_or_span_1based(lhs, "allowed_aas")?;
            let mask = parse_allowed_aa_mask(rhs, tok)?;
            rules.push(ParsedAllowedAaRule { span, mask });
        }
    }
    if rules.is_empty() {
        anyhow::bail!("allowed_aas contained no valid rules");
    }
    Ok(rules)
}

fn validate_request_pre_landscape(
    req: &PvvepOptimizeRequest<'_>,
) -> anyhow::Result<ValidatedOptimizeRequest> {
    let min_mutations = NonZeroU16::new(req.min_mutations)
        .ok_or_else(|| anyhow::anyhow!("min_mutations must be >= 1"))?;
    let max_mutations = NonZeroU16::new(req.max_mutations)
        .ok_or_else(|| anyhow::anyhow!("max_mutations must be >= 1"))?;
    if req.min_mutations > req.max_mutations {
        anyhow::bail!(
            "Invalid mutation budget: min_mutations ({}) exceeds max_mutations ({})",
            req.min_mutations,
            req.max_mutations
        );
    }
    if req.max_mutations > MAX_OPTIMIZE_MUTATIONS {
        anyhow::bail!(
            "max_mutations ({}) exceeds ceiling MAX_OPTIMIZE_MUTATIONS ({MAX_OPTIMIZE_MUTATIONS})",
            req.max_mutations
        );
    }
    let top_k =
        NonZeroUsize::new(req.top_k).ok_or_else(|| anyhow::anyhow!("top_k must be >= 1"))?;
    if req.top_k > MAX_OPTIMIZE_TOP_K {
        anyhow::bail!(
            "top_k ({}) exceeds ceiling MAX_OPTIMIZE_TOP_K ({MAX_OPTIMIZE_TOP_K})",
            req.top_k
        );
    }
    if req.min_pairwise_hamming > req.max_mutations {
        anyhow::bail!(
            "min_pairwise_hamming ({}) cannot exceed max_mutations ({})",
            req.min_pairwise_hamming,
            req.max_mutations
        );
    }
    let lock_spans = parse_lock_sites_spans(req.lock_sites)?;
    let allowed_rules = parse_allowed_aas_rules(req.allowed_aas)?;
    Ok(ValidatedOptimizeRequest {
        min_mutations,
        max_mutations,
        top_k,
        min_pairwise_hamming: req.min_pairwise_hamming,
        lock_spans,
        allowed_rules,
    })
}

// =============================================================================
// Epistemic, Functional & User Site-Constraint Assembly
// =============================================================================

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SiteLockOrigin {
    Mutable = 0,
    NonCanonicalWt = 1,
    Unscoreable = 2,
    TemplateMismatch3d = 3,
    FunctionalAutoLock = 4,
    ApoMetalCofactorBlind = 5,
    SignalPeptideAutoLock = 6,
    UnalignedSegmentAutoLock = 7,
    LowPlddtTailAutoLock = 8,
    UserLockSite = 9,
}

impl SiteLockOrigin {
    #[inline]
    const fn label(self) -> &'static str {
        match self {
            Self::Mutable => "mutable",
            Self::NonCanonicalWt => "non-canonical wild-type residue",
            Self::Unscoreable => "unscoreable residue (neither 3D nor MSA coverage)",
            Self::TemplateMismatch3d => "3D homolog template-mismatch residue",
            Self::FunctionalAutoLock => {
                "auto-locked functional site (catalytic, cofactor/metal, disulfide, or oligomer interface)"
            }
            Self::ApoMetalCofactorBlind => "apo-metal / cofactor-blind ligand site",
            Self::SignalPeptideAutoLock => "auto-locked secretory signal peptide",
            Self::UnalignedSegmentAutoLock => "auto-locked unaligned segment (beta_evo == 0)",
            Self::LowPlddtTailAutoLock => "auto-locked low-pLDDT (< 50) disordered terminal tail",
            Self::UserLockSite => "user lock_sites",
        }
    }
}

/// Minimum calibrated predicted pLDDT (`70..=100`, excluding `UNANNOTATED_PLDDT_SENTINEL = 255`)
/// required to confirm a predicted structure has a folded core before locking low-pLDDT tails.
const FOLDED_CORE_MIN_PLDDT: u8 = 70;
const MAX_CALIBRATED_PLDDT: u8 = 100;
const LOW_PLDDT_DISORDERED_CUTOFF: u8 = 50;

/// Minimum mutation budget (`>= 4`) at which the default `min_pairwise_hamming == 1` is raised
/// to a diversity floor of `2` differing substitutions (`INV-B4`).
const DIVERSITY_FLOOR_MIN_BUDGET: u16 = 4;

#[inline]
const fn reason_bit(reason: FunctionalLockReason) -> u16 {
    1u16 << ((reason as u8) - 1)
}

fn expand_reason_bits(bits: u16) -> Vec<FunctionalLockReason> {
    const ALL_REASONS: [FunctionalLockReason; 9] = [
        FunctionalLockReason::CatalyticActiveSite,
        FunctionalLockReason::CofactorMetalContact,
        FunctionalLockReason::IntrachainDisulfide,
        FunctionalLockReason::OligomerInterface,
        FunctionalLockReason::SignalPeptide,
        FunctionalLockReason::UnalignedSegment,
        FunctionalLockReason::LowPlddtDisorderedTail,
        FunctionalLockReason::UserLocked,
        FunctionalLockReason::SafetyLocked,
    ];
    let mut out = Vec::new();
    for r in ALL_REASONS {
        if (bits & reason_bit(r)) != 0 {
            out.push(r);
        }
    }
    out
}

struct AssembledSiteConstraints {
    constraints: Vec<SiteConstraint>,
    mutable_sites_count: usize,
    forced_sites_count: usize,
    total_locked_sites: usize,
    functional_locks: Vec<FunctionalLockSpanDto>,
}

#[derive(Copy, Clone, Debug)]
struct AutoLockContext {
    lock_policy: FunctionalLockPolicy,
    detected_sp_end1: Option<u16>,
    developability_constraints: DevelopabilityConstraintPolicy,
    mature_start0: usize,
}

fn apply_safety_and_functional_locks(
    landscape: &VepLandscapeResult,
    lock_policy: FunctionalLockPolicy,
    constraints: &mut [SiteConstraint],
    origins: &mut [SiteLockOrigin],
    reason_masks: &mut [u16],
) {
    for i in 0..landscape.wt_aa.len() {
        if lock_policy.is_auto_lock() {
            let bio_mask = landscape
                .functional_locks
                .per_residue_mask
                .get(i)
                .copied()
                .unwrap_or(0)
                & FunctionalLockBits::KNOWN_MASK;
            if bio_mask != 0 {
                reason_masks[i] |= u16::from(bio_mask);
            }
        }
        if usize::from(landscape.wt_aa[i]) >= NUM_AA_CHANNELS {
            constraints[i] = SiteConstraint::Locked;
            origins[i] = SiteLockOrigin::NonCanonicalWt;
            reason_masks[i] |= reason_bit(FunctionalLockReason::SafetyLocked);
            continue;
        }
        if !landscape.site_can_score.get(i).copied().unwrap_or(false) {
            constraints[i] = SiteConstraint::Locked;
            origins[i] = SiteLockOrigin::Unscoreable;
            reason_masks[i] |= reason_bit(FunctionalLockReason::SafetyLocked);
            continue;
        }
        let alpha_3d = landscape.fused.alpha_3d.get(i).copied().unwrap_or(0.0);
        let beta_evo = landscape.fused.beta_evo.get(i).copied().unwrap_or(0.0);
        if alpha_3d > 0.0
            && landscape
                .site_template_mismatch
                .get(i)
                .copied()
                .unwrap_or(false)
        {
            constraints[i] = SiteConstraint::Locked;
            origins[i] = SiteLockOrigin::TemplateMismatch3d;
            reason_masks[i] |= reason_bit(FunctionalLockReason::SafetyLocked);
            continue;
        }
        if lock_policy.is_auto_lock() && matches!(constraints[i], SiteConstraint::Locked) {
            origins[i] = SiteLockOrigin::FunctionalAutoLock;
            continue;
        }
        let is_cofactor_blind = landscape
            .site_cofactor_blind
            .get(i)
            .copied()
            .unwrap_or(false);
        if is_cofactor_blind && (lock_policy.is_auto_lock() || (alpha_3d > 0.0 && beta_evo == 0.0))
        {
            constraints[i] = SiteConstraint::Locked;
            origins[i] = SiteLockOrigin::ApoMetalCofactorBlind;
            reason_masks[i] |= reason_bit(FunctionalLockReason::SafetyLocked);
        }
    }
}

/// Detects a cleaved N-terminal Sec/SPI signal peptide (`1..=sp_end`) regardless of
/// `ConstructCompartmentIntent` (`INV-6`), so `auto_lock_functional` never mutates a native signal
/// peptide even under default `Cytosolic` intent.
fn detect_optimizer_sp_cleavage_end<S: VaultStorage>(
    ctx: &VepDriverContext<'_, S>,
    landscape: &VepLandscapeResult,
    _intent: ConstructCompartmentIntent,
) -> Option<u16> {
    if landscape.window_start_1 != 1 {
        return None;
    }
    let wt_residues = &landscape.wt_residues;
    let topo_model = ctx
        .service
        .and_then(pvault_query::service::VaultService::topo_model);
    let end1 = if let Some(model) = topo_model {
        if let Some(svc) = ctx.service {
            let vault_ctx = VaultPvTopoSpContext {
                reader: svc.reader().as_ref(),
                structure_vault: ctx.p3d_reader.as_deref(),
                tax_view: ctx.tax_reader.as_deref(),
                primary_cluster_id: landscape.primary_cluster_id,
                exact_seq_id: landscape.pinned_seq_id,
                universe_mask: svc.universe_mask(),
                primary_3d: landscape.resolved_p3d.as_deref(),
            };
            detect_wt_sp_end_with_pvtopo_in_vault(model, wt_residues, &vault_ctx)?
        } else {
            let afdb_3d = extract_standalone_afdb_3d_features(
                ctx.p3d_reader.as_deref(),
                landscape.resolved_p3d.as_deref(),
                wt_residues,
            );
            let modalities = PvTopoWtSpModalities {
                msa: None,
                afdb_3d: afdb_3d.as_ref(),
                lineage_tax6: pvault_core::biophysics::pvtopo::LineageTax6::Unknown,
            };
            detect_wt_sp_end_with_pvtopo_modalities(model, wt_residues, &modalities)?
        }
    } else {
        signal_peptide_cleavage_pos(PolypeptideSlice::full_length(wt_residues))?
    };
    (usize::from(end1) < wt_residues.len()).then_some(end1)
}

#[cfg(test)]
fn detect_optimizer_sp_cleavage_end_with_modalities(
    wt_residues: &[Residue],
    _intent: ConstructCompartmentIntent,
    topo_model: Option<&MappedPvTopoModel>,
    modalities: &PvTopoWtSpModalities<'_>,
) -> Option<u16> {
    let end1 = if let Some(model) = topo_model {
        detect_wt_sp_end_with_pvtopo_modalities(model, wt_residues, modalities)?
    } else {
        signal_peptide_cleavage_pos(PolypeptideSlice::full_length(wt_residues))?
    };
    (usize::from(end1) < wt_residues.len()).then_some(end1)
}

fn collect_low_plddt_disordered_tail_mask(landscape: &VepLandscapeResult) -> Option<Vec<bool>> {
    let p3d = landscape.resolved_p3d.as_deref()?;
    let PerResidue3dQuality::PredictedPlddt(plddt) = p3d.quality_track() else {
        return None;
    };
    let seq_len = landscape.wt_residues.len();
    let ref_to_atom = if landscape.ref_to_atom.len() == seq_len {
        landscape.ref_to_atom.as_slice()
    } else {
        return None;
    };
    let has_folded_core = ref_to_atom
        .iter()
        .flatten()
        .filter_map(|&atom_idx| plddt.get(atom_idx).copied())
        .any(|q| (FOLDED_CORE_MIN_PLDDT..=MAX_CALIBRATED_PLDDT).contains(&q));
    if !has_folded_core {
        return None;
    }
    let classify = |pos0: usize| -> Option<bool> {
        match ref_to_atom.get(pos0).copied().flatten() {
            None => None,
            Some(atom_idx) => {
                let q = plddt.get(atom_idx).copied()?;
                if q > MAX_CALIBRATED_PLDDT {
                    Some(false)
                } else {
                    Some(q < LOW_PLDDT_DISORDERED_CUTOFF)
                }
            }
        }
    };

    let mut tail_mask = vec![false; seq_len];
    let mut n_last_low_end: Option<usize> = None;
    for pos in 0..seq_len {
        match classify(pos) {
            Some(true) => n_last_low_end = Some(pos + 1),
            None if n_last_low_end.is_none() => {}
            None | Some(false) => break,
        }
    }
    if let Some(end) = n_last_low_end {
        for slot in tail_mask.iter_mut().take(end) {
            *slot = true;
        }
    }

    let mut c_first_low_start: Option<usize> = None;
    for pos in (0..seq_len).rev() {
        match classify(pos) {
            Some(true) => c_first_low_start = Some(pos),
            None if c_first_low_start.is_none() => {}
            None | Some(false) => break,
        }
    }
    if let Some(start) = c_first_low_start {
        for slot in tail_mask.iter_mut().skip(start) {
            *slot = true;
        }
    }
    (n_last_low_end.is_some() || c_first_low_start.is_some()).then_some(tail_mask)
}

fn apply_sp_unaligned_and_disordered_auto_locks(
    landscape: &VepLandscapeResult,
    auto_ctx: AutoLockContext,
    constraints: &mut [SiteConstraint],
    origins: &mut [SiteLockOrigin],
    reason_masks: &mut [u16],
) {
    if !auto_ctx.lock_policy.is_auto_lock() {
        return;
    }
    if let Some(sp_end1) = auto_ctx.detected_sp_end1 {
        let sp_end = usize::from(sp_end1).min(constraints.len());
        for i in 0..sp_end {
            constraints[i] = SiteConstraint::Locked;
            if origins[i] == SiteLockOrigin::Mutable {
                origins[i] = SiteLockOrigin::SignalPeptideAutoLock;
            }
            reason_masks[i] |= reason_bit(FunctionalLockReason::SignalPeptide);
        }
    }

    let has_msa_covered = landscape.fused.beta_evo.iter().any(|&b| b > 0.0);
    if has_msa_covered {
        for (i, &b) in landscape.fused.beta_evo.iter().enumerate() {
            if i < constraints.len() && b == 0.0 {
                constraints[i] = SiteConstraint::Locked;
                if origins[i] == SiteLockOrigin::Mutable {
                    origins[i] = SiteLockOrigin::UnalignedSegmentAutoLock;
                }
                reason_masks[i] |= reason_bit(FunctionalLockReason::UnalignedSegment);
            }
        }
    }

    if let Some(tail_mask) = collect_low_plddt_disordered_tail_mask(landscape) {
        for (i, &is_tail) in tail_mask.iter().enumerate() {
            if is_tail && i < constraints.len() {
                constraints[i] = SiteConstraint::Locked;
                if origins[i] == SiteLockOrigin::Mutable {
                    origins[i] = SiteLockOrigin::LowPlddtTailAutoLock;
                }
                reason_masks[i] |= reason_bit(FunctionalLockReason::LowPlddtDisorderedTail);
            }
        }
    }
}

fn apply_user_site_constraints(
    validated: &ValidatedOptimizeRequest,
    wt_aa: &[u8],
    constraints: &mut [SiteConstraint],
    origins: &mut [SiteLockOrigin],
    reason_masks: &mut [u16],
) -> anyhow::Result<()> {
    let seq_len = wt_aa.len();
    for span in &validated.lock_spans {
        if usize::from(span.end_1) > seq_len {
            anyhow::bail!(
                "lock_sites position {} exceeds target sequence length {seq_len}",
                span.end_1
            );
        }
        for pos1 in span.start_1..=span.end_1 {
            let idx = usize::from(pos1 - 1);
            constraints[idx] = SiteConstraint::Locked;
            if origins[idx] == SiteLockOrigin::Mutable {
                origins[idx] = SiteLockOrigin::UserLockSite;
            }
            reason_masks[idx] |= reason_bit(FunctionalLockReason::UserLocked);
        }
    }

    for rule in &validated.allowed_rules {
        if usize::from(rule.span.end_1) > seq_len {
            anyhow::bail!(
                "allowed_aas position {} exceeds target sequence length {seq_len}",
                rule.span.end_1
            );
        }
        for pos1 in rule.span.start_1..=rule.span.end_1 {
            let idx = usize::from(pos1 - 1);
            if origins[idx] != SiteLockOrigin::Mutable {
                anyhow::bail!(
                    "allowed_aas at position {pos1} conflicts with locked site ({}); pass --no-auto-lock-functional or remove the lock if overriding intentionally",
                    origins[idx].label()
                );
            }
            constraints[idx] = SiteConstraint::AllowedMask(rule.mask);
            let wt = wt_aa[idx];
            if usize::from(wt) < NUM_AA_CHANNELS
                && ((rule.mask & CANONICAL_AA_MASK) & !(1u32 << wt)) == 0
            {
                origins[idx] = SiteLockOrigin::UserLockSite;
                reason_masks[idx] |= reason_bit(FunctionalLockReason::UserLocked);
            }
        }
    }
    Ok(())
}

fn count_mutable_and_forced_sites(wt_aa: &[u8], constraints: &[SiteConstraint]) -> (usize, usize) {
    let mut mutable_sites_count = 0usize;
    let mut forced_sites_count = 0usize;
    for (i, &c) in constraints.iter().enumerate() {
        let wt = wt_aa[i];
        if usize::from(wt) >= NUM_AA_CHANNELS {
            continue;
        }
        let allowed_mask = match c {
            SiteConstraint::Locked => 0u32,
            SiteConstraint::AnyCanonical => CANONICAL_AA_MASK,
            SiteConstraint::AllowedMask(m) => m & CANONICAL_AA_MASK,
        };
        let non_wt_mask = allowed_mask & !(1u32 << wt);
        if non_wt_mask != 0 {
            mutable_sites_count += 1;
            if (allowed_mask & (1u32 << wt)) == 0 {
                forced_sites_count += 1;
            }
        }
    }
    (mutable_sites_count, forced_sites_count)
}

fn assemble_functional_lock_entries(
    landscape: &VepLandscapeResult,
    lock_policy: FunctionalLockPolicy,
    reason_masks: &[u16],
) -> Vec<FunctionalLockSpanDto> {
    let mut out = Vec::new();
    for (i, &rbits) in reason_masks.iter().enumerate() {
        if rbits == 0 {
            continue;
        }
        let Ok(pos_1based) = u16::try_from(i.saturating_add(1)) else {
            break;
        };
        let wt_aa = landscape
            .wt_residues
            .get(i)
            .copied()
            .map_or('X', Residue::to_char);
        let bio_mask = if lock_policy.is_auto_lock() {
            landscape
                .functional_locks
                .per_residue_mask
                .get(i)
                .copied()
                .unwrap_or(0)
                & FunctionalLockBits::KNOWN_MASK
        } else {
            0
        };
        push_rle_functional_lock_site(
            &mut out,
            pos_1based,
            wt_aa,
            bio_mask,
            expand_reason_bits(rbits),
        );
    }
    out
}

fn apply_developability_constraints_pre_search(
    landscape: &VepLandscapeResult,
    auto_ctx: AutoLockContext,
    sap_surface: Option<&WtSurface3dBaseline>,
    constraints: &mut [SiteConstraint],
    reason_masks: &mut [u16],
) -> anyhow::Result<()> {
    if !auto_ctx.developability_constraints.is_enforced() {
        return Ok(());
    }
    let cys_u8 = Residue::C.as_u8();
    let cys_bit = 1u32 << cys_u8;
    let check_discordant = landscape.regime == VepLandscapeRegime::Dual3dEvo;
    for i in 0..constraints.len() {
        let orig_mask = match constraints[i] {
            SiteConstraint::Locked => continue,
            SiteConstraint::AnyCanonical => CANONICAL_AA_MASK,
            SiteConstraint::AllowedMask(m) => m & CANONICAL_AA_MASK,
        };
        let wt = landscape.wt_aa[i];
        if usize::from(wt) >= NUM_AA_CHANNELS {
            continue;
        }
        let wt_bit = 1u32 << wt;
        let wt_permitted = (orig_mask & wt_bit) != 0;
        let mut new_mask = orig_mask;
        // (a) Strictly disallow introducing a new free unpaired Cys in the developability span.
        if i >= auto_ctx.mature_start0 && wt != cys_u8 {
            new_mask &= !cys_bit;
        }
        // (b) Strictly disallow `DiscordantMsa3d` single edits under `Dual3dEvo` AND $O(1)$ prune
        // globular surface/boundary hydrophobic patch-center gains on existing `SAP-8Å >= 0.50`
        // patches under soluble intents (`INV-W2B-SAP8A-CANONICAL-7`, `INV-SAP-MAX-PATCH-PARITY-1`).
        if check_discordant || sap_surface.is_some() {
            for alt in 0..NUM_AA_CHANNELS {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "alt is strictly in 0..NUM_AA_CHANNELS (0..20)"
                )]
                let alt_u8 = alt as u8;
                if alt_u8 == wt || (new_mask & (1u32 << alt)) == 0 {
                    continue;
                }
                let blocked_discordant = check_discordant
                    && landscape.classify_single_edit_for_constraints(i, alt_u8)
                        == Some(pvault_core::epistasis::MutationalEffectClass::DiscordantMsa3d);
                let blocked_wt_sap_patch = sap_surface.is_some_and(|surf| {
                    classify_site_hydrophobic_gain_edit(surf, i, wt, alt_u8).is_some_and(|gain| {
                        gain.is_patch_center_mut && gain.wt_sap >= SAP_8A_PATCH_THRESHOLD
                    })
                });
                if blocked_discordant || blocked_wt_sap_patch {
                    new_mask &= !(1u32 << alt);
                }
            }
        }
        if !wt_permitted && new_mask == 0 {
            anyhow::bail!(
                "allowed_aas at position {} conflicts with enforce_developability_constraints (all permitted non-WT substitutions introduce free Cys, are discordant_msa_3d, or worsen a SAP-8Å >= 0.50 surface hydrophobic patch)",
                i + 1
            );
        }
        if wt_permitted && (new_mask & !wt_bit) == 0 {
            constraints[i] = SiteConstraint::Locked;
            reason_masks[i] |= reason_bit(FunctionalLockReason::SafetyLocked);
        } else if new_mask != orig_mask {
            constraints[i] = SiteConstraint::AllowedMask(new_mask);
        }
    }
    Ok(())
}

fn build_site_constraints(
    landscape: &VepLandscapeResult,
    validated: &ValidatedOptimizeRequest,
    auto_ctx: AutoLockContext,
    sap_surface: Option<&WtSurface3dBaseline>,
) -> anyhow::Result<AssembledSiteConstraints> {
    let seq_len = landscape.wt_aa.len();
    if seq_len == 0 || seq_len > MAX_VEP_SEQ_LEN {
        anyhow::bail!(
            "Target sequence length ({seq_len}) must be in 1..={MAX_VEP_SEQ_LEN} for Potts construct optimization"
        );
    }
    let mut constraints = if auto_ctx.lock_policy.is_auto_lock() {
        landscape
            .functional_locks
            .to_site_constraints(&landscape.wt_aa)
    } else {
        SiteConstraint::default_for_wt(&landscape.wt_aa)
    };
    let mut origins = vec![SiteLockOrigin::Mutable; seq_len];
    let mut reason_masks = vec![0u16; seq_len];

    apply_safety_and_functional_locks(
        landscape,
        auto_ctx.lock_policy,
        &mut constraints,
        &mut origins,
        &mut reason_masks,
    );
    apply_sp_unaligned_and_disordered_auto_locks(
        landscape,
        auto_ctx,
        &mut constraints,
        &mut origins,
        &mut reason_masks,
    );
    apply_user_site_constraints(
        validated,
        &landscape.wt_aa,
        &mut constraints,
        &mut origins,
        &mut reason_masks,
    )?;
    apply_developability_constraints_pre_search(
        landscape,
        auto_ctx,
        sap_surface,
        &mut constraints,
        &mut reason_masks,
    )?;
    let (mutable_sites_count, forced_sites_count) =
        count_mutable_and_forced_sites(&landscape.wt_aa, &constraints);
    let total_locked_sites = seq_len.saturating_sub(mutable_sites_count);
    let functional_locks =
        assemble_functional_lock_entries(landscape, auto_ctx.lock_policy, &reason_masks);
    Ok(AssembledSiteConstraints {
        constraints,
        mutable_sites_count,
        forced_sites_count,
        total_locked_sites,
        functional_locks,
    })
}

fn format_active_lock_summary(functional_locks: &[FunctionalLockSpanDto]) -> Option<String> {
    let mut user_locked = 0usize;
    let mut safety_locked = 0usize;
    let mut bio_locked = 0usize;
    for entry in functional_locks {
        let count = entry.residue_count();
        if entry.reasons.contains(&FunctionalLockReason::UserLocked) {
            user_locked += count;
        }
        if entry.reasons.contains(&FunctionalLockReason::SafetyLocked) {
            safety_locked += count;
        }
        if entry.reasons.iter().any(|r| {
            matches!(
                r,
                FunctionalLockReason::CatalyticActiveSite
                    | FunctionalLockReason::CofactorMetalContact
                    | FunctionalLockReason::IntrachainDisulfide
                    | FunctionalLockReason::OligomerInterface
                    | FunctionalLockReason::SignalPeptide
            )
        }) {
            bio_locked += count;
        }
    }
    if user_locked == 0 && safety_locked == 0 && bio_locked == 0 {
        return None;
    }
    let mut parts: Vec<String> = Vec::with_capacity(3);
    if bio_locked > 0 {
        parts.push(format!("{bio_locked} functional/SP"));
    }
    if safety_locked > 0 {
        parts.push(format!("{safety_locked} safety_locked"));
    }
    if user_locked > 0 {
        parts.push(format!("{user_locked} user_locked"));
    }
    Some(format!("Active locks: {}.", parts.join(", ")))
}

fn build_lock_coverage_note(
    landscape: &VepLandscapeResult,
    lock_policy: FunctionalLockPolicy,
    functional_locks: &[FunctionalLockSpanDto],
) -> Option<String> {
    let user_locked: usize = functional_locks
        .iter()
        .filter(|e| e.reasons.contains(&FunctionalLockReason::UserLocked))
        .map(FunctionalLockSpanDto::residue_count)
        .sum();
    let safety_locked: usize = functional_locks
        .iter()
        .filter(|e| e.reasons.contains(&FunctionalLockReason::SafetyLocked))
        .map(FunctionalLockSpanDto::residue_count)
        .sum();
    if !lock_policy.is_auto_lock() {
        if user_locked == 0 && safety_locked == 0 {
            return None;
        }
        return Some(format!(
            "Auto functional locking disabled; active locks: {user_locked} user_locked, {safety_locked} safety_locked."
        ));
    }
    let cof_bit = FunctionalLockBits::COFACTOR_METAL_CONTACT.bits();
    let has_cofactor_lock = landscape.holo_lock_source != HoloCofactorLockSource::None
        || landscape
            .functional_locks
            .per_residue_mask
            .iter()
            .any(|&b| (b & cof_bit) != 0)
        || functional_locks.iter().any(|e| {
            e.reasons
                .contains(&FunctionalLockReason::CofactorMetalContact)
        });
    let active_summary = format_active_lock_summary(functional_locks);
    let Some(p3d) = landscape.resolved_p3d.as_deref() else {
        let mut msg = "No 3D structure was available for holo cofactor/active-site locking (evo_only); pass explicit lock_sites for known catalytic or ligand-binding residues.".to_owned();
        if let Some(summary) = active_summary {
            msg.push(' ');
            msg.push_str(&summary);
        }
        return Some(msg);
    };
    let is_experimental = p3d
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    if is_experimental && has_cofactor_lock {
        return None;
    }
    let mut msg = if is_experimental {
        "No experimental 3D holo cofactor/active-site locks were detected on the resolved experimental structure (apo/unliganded template); pass explicit lock_sites for known catalytic or ligand-binding residues.".to_owned()
    } else if landscape.holo_lock_source == HoloCofactorLockSource::ClusterSiblingExperimentalPdbs {
        "Predicted primary 3D template; cluster-verified experimental holo PDB cofactor contacts were auto-locked.".to_owned()
    } else {
        "No experimental 3D holo cofactor/active-site locks were available (predicted structure only); pass explicit lock_sites for known catalytic or ligand-binding residues.".to_owned()
    };
    if let Some(summary) = active_summary {
        msg.push(' ');
        msg.push_str(&summary);
    }
    Some(msg)
}

// =============================================================================
// Hoisted 1D + 3D Biophysical Developability Cross-Check
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct LiabilityKey {
    kind: IntroducedLiabilityKind,
    label: &'static str,
    pos_1based: u16,
    span_end_1based: u16,
}

struct WtSurface3dBaseline {
    ref_to_atom: Vec<Option<usize>>,
    /// Per-atom finite C-alpha coordinate validity (`true` iff `effective_atoms[a].ca[0].is_finite()`),
    /// ensuring excised or non-finite template coordinates are counted as unmodeled, never exposed.
    atom_ca_finite: Vec<bool>,
    /// WT residues projected onto the 3D atom frame (`[atoms_len]`), reused for lazy post-search
    /// canonical Chennamsetty (2009) `SAP-8Å` patch-gain re-evaluation (`INV-W2B-SAP8A-CANONICAL-7`).
    wt_atom_residues: Vec<Residue>,
    /// Optional excised-SP backbone coordinates (only allocated when `mature_start0 > 0`); when
    /// `None`, lazy mutant `SAP-8Å` re-evaluation borrows `&p3d.atoms0` directly with zero clone.
    excised_atoms_owned: Option<Vec<pvault_3d::nerf::BackboneResidueAtoms>>,
    membrane_tm_atom_mask: Option<Vec<bool>>,
    excised_sp_atom_mask: Option<Vec<bool>>,
    profile: SurfaceSapProfile,
    /// Calibrated per-atom predicted pLDDT (`0..=100`, `255` sentinel), present strictly when
    /// `p3d.quality_track()` is [`PerResidue3dQuality::PredictedPlddt`] (`INV-B4`).
    predicted_plddt: Option<Vec<u8>>,
    /// 0-based start of mature polypeptide (`sp_end` under `Secreted` with cleaved SP, else `0`).
    mature_start0: usize,
    /// 0-based end of detected Sec/SPI signal peptide regardless of `intent` (`0` when absent;
    /// `INV-6`: mutated SP sites are never counted as `"exposed"` surface residues).
    detected_sp_end0: usize,
}

struct DevelopabilityBaseline {
    mature_start0: usize,
    developability_span: Option<ConstructSpan1>,
    pi_wt: f32,
    net_charge_ph74_wt: f32,
    gravy_wt: f32,
    solubility_wt: f32,
    wt_liabilities: BTreeSet<LiabilityKey>,
    surface_3d: Option<WtSurface3dBaseline>,
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
}

fn push_span_key(
    out: &mut BTreeSet<LiabilityKey>,
    kind: IntroducedLiabilityKind,
    label: &'static str,
    start0: usize,
    len: usize,
    pos_offset0: usize,
) {
    let abs_start0 = start0.saturating_add(pos_offset0);
    if let (Ok(p1), Ok(e1)) = (
        u16::try_from(abs_start0.saturating_add(1)),
        u16::try_from(abs_start0.saturating_add(len)),
    ) {
        out.insert(LiabilityKey {
            kind,
            label,
            pos_1based: p1,
            span_end_1based: e1,
        });
    }
}

fn scan_dipeptide_and_protease_liabilities(
    residues: &[Residue],
    pos_offset0: usize,
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
    out: &mut BTreeSet<LiabilityKey>,
) {
    let allow_nglyc = intent != ConstructCompartmentIntent::Cytosolic
        && !matches!(host, Some(ExpressionHost::EColi));
    if allow_nglyc {
        let offset_u16 = u16::try_from(pos_offset0).unwrap_or(u16::MAX);
        for sp in scan_mature_nglyc_sequon_spans(residues, None, None) {
            if let Some(shifted) = sp.checked_shift(offset_u16) {
                out.insert(LiabilityKey {
                    kind: IntroducedLiabilityKind::NGlycosylation,
                    label: "N-glycosylation (NxS/T)",
                    pos_1based: shifted.start_1based(),
                    span_end_1based: shifted.end_1based(),
                });
            }
        }
    }

    for (i, w) in residues.windows(2).enumerate() {
        match (w[0], w[1]) {
            (Residue::N, Residue::G) => {
                push_span_key(
                    out,
                    IntroducedLiabilityKind::Deamidation,
                    "Deamidation (NG)",
                    i,
                    2,
                    pos_offset0,
                );
            }
            (Residue::N, Residue::S) => {
                push_span_key(
                    out,
                    IntroducedLiabilityKind::Deamidation,
                    "Deamidation (NS)",
                    i,
                    2,
                    pos_offset0,
                );
            }
            (Residue::D, Residue::G) => {
                push_span_key(
                    out,
                    IntroducedLiabilityKind::AspIsomerization,
                    "Asp isomerization (DG)",
                    i,
                    2,
                    pos_offset0,
                );
            }
            (Residue::D, Residue::S) => {
                push_span_key(
                    out,
                    IntroducedLiabilityKind::AspIsomerization,
                    "Asp isomerization (DS)",
                    i,
                    2,
                    pos_offset0,
                );
            }
            _ => {}
        }
    }

    scan_protease_liabilities(residues, pos_offset0, intent, host, out);
}

fn scan_protease_liabilities(
    residues: &[Residue],
    pos_offset0: usize,
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
    out: &mut BTreeSet<LiabilityKey>,
) {
    scan_short_protease_liabilities(residues, pos_offset0, intent, host, out);
    scan_long_protease_liabilities(residues, pos_offset0, out);
}

fn scan_short_protease_liabilities(
    residues: &[Residue],
    pos_offset0: usize,
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
    out: &mut BTreeSet<LiabilityKey>,
) {
    // Factor Xa: I-[DE]-G-R (4 aa)
    for (i, w) in residues.windows(4).enumerate() {
        if w[0] == Residue::I
            && matches!(w[1], Residue::D | Residue::E)
            && w[2] == Residue::G
            && w[3] == Residue::R
        {
            push_span_key(
                out,
                IntroducedLiabilityKind::ProteaseSite,
                "Factor Xa (I[DE]GR)",
                i,
                4,
                pos_offset0,
            );
        }
    }
    // Enterokinase: DDDDK (5 aa); Caspase-3/7: DEVD-[GASC] (5 aa); Secreted Furin: R-x-[RK]-R-{P}
    let allow_furin = intent == ConstructCompartmentIntent::Secreted
        && !matches!(host, Some(ExpressionHost::EColi));
    for (i, w) in residues.windows(5).enumerate() {
        if w == [Residue::D, Residue::D, Residue::D, Residue::D, Residue::K] {
            push_span_key(
                out,
                IntroducedLiabilityKind::ProteaseSite,
                "Enterokinase (DDDDK)",
                i,
                5,
                pos_offset0,
            );
        }
        if w[0] == Residue::D
            && w[1] == Residue::E
            && w[2] == Residue::V
            && w[3] == Residue::D
            && matches!(w[4], Residue::G | Residue::A | Residue::S | Residue::C)
        {
            push_span_key(
                out,
                IntroducedLiabilityKind::ProteaseSite,
                "Caspase-3/7 (DEVD[GASC])",
                i,
                5,
                pos_offset0,
            );
        }
        if allow_furin
            && w[0] == Residue::R
            && matches!(w[2], Residue::R | Residue::K)
            && w[3] == Residue::R
            && w[4] != Residue::P
        {
            // Canonical 4-residue recognition core `[pos, pos + 3]` matching
            // `chain_eval/motifs.rs::push_dedup_furin_linker_motif`.
            push_span_key(
                out,
                IntroducedLiabilityKind::ProteaseSite,
                "Furin/PCSK (Rx[RK]R)",
                i,
                4,
                pos_offset0,
            );
        }
    }
}

fn scan_long_protease_liabilities(
    residues: &[Residue],
    pos_offset0: usize,
    out: &mut BTreeSet<LiabilityKey>,
) {
    // Thrombin: LVPRGS (6 aa)
    for (i, w) in residues.windows(6).enumerate() {
        if w == [
            Residue::L,
            Residue::V,
            Residue::P,
            Residue::R,
            Residue::G,
            Residue::S,
        ] {
            push_span_key(
                out,
                IntroducedLiabilityKind::ProteaseSite,
                "Thrombin (LVPRGS)",
                i,
                6,
                pos_offset0,
            );
        }
    }
    // TEV: E-x-[LIVM]-Y-x-Q-[GAS] (7 aa)
    for (i, w) in residues.windows(7).enumerate() {
        if w[0] == Residue::E
            && matches!(w[2], Residue::L | Residue::I | Residue::V | Residue::M)
            && w[3] == Residue::Y
            && w[5] == Residue::Q
            && matches!(w[6], Residue::G | Residue::A | Residue::S)
        {
            push_span_key(
                out,
                IntroducedLiabilityKind::ProteaseSite,
                "TEV (Ex[LIVM]YxQ[GAS])",
                i,
                7,
                pos_offset0,
            );
        }
    }
    // HRV-3C / PreScission: LEVLFQGP (8 aa)
    for (i, w) in residues.windows(8).enumerate() {
        if w == [
            Residue::L,
            Residue::E,
            Residue::V,
            Residue::L,
            Residue::F,
            Residue::Q,
            Residue::G,
            Residue::P,
        ] {
            push_span_key(
                out,
                IntroducedLiabilityKind::ProteaseSite,
                "HRV-3C (LEVLFQGP)",
                i,
                8,
                pos_offset0,
            );
        }
    }
}

fn build_wt_surface_3d_baseline(
    landscape: &VepLandscapeResult,
    intent: ConstructCompartmentIntent,
    mature_start0: usize,
    detected_sp_end0: usize,
) -> Option<WtSurface3dBaseline> {
    let p3d = landscape.resolved_p3d.as_deref()?;
    let active_3d = p3d.active_3d_residues();
    let atoms_len = p3d.atoms0.len();
    if atoms_len == 0 || active_3d.len() < atoms_len {
        return None;
    }

    let ref_to_atom = if landscape.ref_to_atom.len() == landscape.wt_residues.len() {
        landscape.ref_to_atom.clone()
    } else {
        let proj = AtomConstructProjection::<pvault_core::types::Construct>::build(
            p3d,
            &landscape.wt_residues,
        );
        (0..landscape.wt_residues.len())
            .map(|pos0| proj.construct_to_atom_usize(pos0))
            .collect()
    };
    if !ref_to_atom.iter().any(Option::is_some) {
        return None;
    }

    // Project target WT residues onto the 3D atom frame while keeping `native_residues` as template
    // residues so authentic template rotamers apply strictly where WT matches the template.
    let mut wt_atom_residues = active_3d[..atoms_len].to_vec();
    for (pos0, &atom_opt) in ref_to_atom.iter().enumerate() {
        if let Some(atom_idx) = atom_opt
            && atom_idx < atoms_len
            && let Some(&wt_res) = landscape.wt_residues.get(pos0)
        {
            wt_atom_residues[atom_idx] = wt_res;
        }
    }

    let membrane_tm_atom_mask = if intent == ConstructCompartmentIntent::Membrane {
        let ref_tm = build_tm_helix_mask(&landscape.wt_residues);
        project_seq_mask_to_atoms(ref_tm.as_deref(), &ref_to_atom, atoms_len)
    } else {
        None
    };

    // INV-OPT-MATURE-DEV-COORDS-3: excise cleaved signal-peptide atoms `0..mature_start0` from
    // `HseSapInput` (both `excised_atom_mask` for Shrake-Rupley SASA / SAP / quality masks and
    // non-finite coordinates so `accumulate_hse_and_coord_8a_unmapped` never counts cleaved SP
    // atoms toward mature `hse_up`) on full-length AFDB templates.
    let excised_sp_atom_mask = if mature_start0 > 0 {
        let mut sp_seq_mask = vec![false; landscape.wt_residues.len()];
        let sp_lim = mature_start0.min(sp_seq_mask.len());
        sp_seq_mask[..sp_lim].fill(true);
        project_seq_mask_to_atoms(Some(&sp_seq_mask), &ref_to_atom, atoms_len)
    } else {
        None
    };
    let excised_atoms_owned = excised_sp_atom_mask.as_deref().map(|mask| {
        let mut cloned = p3d.atoms0.clone();
        let nan_atom = pvault_3d::nerf::BackboneResidueAtoms {
            n: [f32::NAN; 3],
            ca: [f32::NAN; 3],
            c: [f32::NAN; 3],
            o: [f32::NAN; 3],
            cb: [f32::NAN; 3],
        };
        for (slot, &is_excised) in cloned.iter_mut().zip(mask.iter()) {
            if is_excised {
                *slot = nan_atom;
            }
        }
        cloned
    });
    let effective_atoms = excised_atoms_owned.as_deref().unwrap_or(&p3d.atoms0);

    let mut input = HseSapInput::new(effective_atoms);
    input.residues = Some(&wt_atom_residues);
    input.native_residues = Some(&active_3d[..atoms_len]);
    input.quality_track = p3d.quality_track();
    input.quaternary_interface_mask = landscape.quaternary_interface_mask.as_deref();
    input.membrane_tm_atom_mask = membrane_tm_atom_mask.as_deref();
    input.excised_atom_mask = excised_sp_atom_mask.as_deref();
    input.polymer_gap_runs = &p3d.resolved_3d.ensemble.state0.gap_runs;
    input.chi_frame = Domain3dModality::trusted_chi_frame_for_template(p3d);

    let profile = compute_surface_sap_profile(&input);
    if profile.hse_up.len() != atoms_len {
        return None;
    }
    let predicted_plddt = match p3d.quality_track() {
        PerResidue3dQuality::PredictedPlddt(q) => Some(q.to_vec()),
        PerResidue3dQuality::ExperimentalHalfBFactor(_) | PerResidue3dQuality::Unannotated => None,
    };
    let atom_ca_finite: Vec<bool> = effective_atoms
        .iter()
        .map(|a| a.ca[0].is_finite() && a.ca[1].is_finite() && a.ca[2].is_finite())
        .collect();
    Some(WtSurface3dBaseline {
        ref_to_atom,
        atom_ca_finite,
        wt_atom_residues,
        excised_atoms_owned,
        membrane_tm_atom_mask,
        excised_sp_atom_mask,
        profile,
        predicted_plddt,
        mature_start0,
        detected_sp_end0,
    })
}

fn build_developability_baseline(
    landscape: &VepLandscapeResult,
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
    detected_sp_end1: Option<u16>,
) -> DevelopabilityBaseline {
    let seq_len = landscape.wt_residues.len();
    let detected_sp_end0 = detected_sp_end1
        .map(usize::from)
        .filter(|&end| end > 0 && end < seq_len)
        .unwrap_or(0);
    let mature_start0 = if intent == ConstructCompartmentIntent::Secreted {
        detected_sp_end0
    } else {
        0
    };
    let developability_span = u16::try_from(mature_start0.saturating_add(1))
        .ok()
        .zip(u16::try_from(seq_len).ok())
        .and_then(|(s1, e1)| ConstructSpan1::from_raw_1based(s1, e1));

    let wt_mature = &landscape.wt_residues[mature_start0..];
    let wt_comp = AaComposition::from_residues(wt_mature);
    let mut wt_liabilities = BTreeSet::new();
    scan_dipeptide_and_protease_liabilities(
        wt_mature,
        mature_start0,
        intent,
        host,
        &mut wt_liabilities,
    );
    let surface_3d =
        build_wt_surface_3d_baseline(landscape, intent, mature_start0, detected_sp_end0);
    DevelopabilityBaseline {
        mature_start0,
        developability_span,
        pi_wt: clean_finite_f32(wt_comp.isoelectric_point()),
        net_charge_ph74_wt: clean_finite_f32(wt_comp.net_charge_ph74()),
        gravy_wt: clean_finite_f32(wt_comp.gravy()),
        solubility_wt: clean_finite_f32(wt_comp.protein_sol_scaled_solubility()),
        wt_liabilities,
        surface_3d,
        intent,
        host,
    }
}

struct Surface3dMutationSummary {
    exposed_mutations_count: u16,
    boundary_mutations_count: u16,
    buried_mutations_count: u16,
    exposed_hydrophobic_gain_count: u16,
    max_mutated_site_wt_sap_8a: f32,
    surface_note: String,
}

/// Classifies a folded mapped WT residue for developability surface burial in strict coherence with
/// `evaluate_construct`'s `SurfaceSapProfile.cys_states` and Hamelryck (2005)
/// [`ResidueBurialClass`] (`INV-F3-SURFACE-BURIAL-COHERENCE-1`).
#[inline]
fn classify_folded_site_burial(
    profile: &SurfaceSapProfile,
    atom_idx: usize,
    hse_up: u8,
) -> ResidueBurialClass {
    if matches!(
        profile.cys_states.get(atom_idx).copied().flatten(),
        Some(
            CysRedoxState::BuriedFreeThiol
                | CysRedoxState::DisulfideBridged
                | CysRedoxState::MetalCoordinated
        )
    ) {
        return ResidueBurialClass::Core;
    }
    ResidueBurialClass::from_hse_up(u16::from(hse_up))
}

#[derive(Copy, Clone)]
struct Surface3dNoteCounts {
    exposed: u16,
    boundary: u16,
    buried: u16,
    disordered: u16,
    unmapped: u16,
    signal_peptide: u16,
    exposed_hydrophobic_gain: u16,
    max_sap: f32,
    any_folded_mapped: bool,
    total_mature_muts: usize,
}

fn format_candidate_surface_3d_note(c: Surface3dNoteCounts) -> String {
    let mut note = String::new();
    if c.any_folded_mapped {
        if c.boundary > 0 {
            let _ = write!(
                note,
                "{} exposed, {} boundary, {} buried (max WT SAP-8A={:.2})",
                c.exposed, c.boundary, c.buried, c.max_sap
            );
        } else {
            let _ = write!(
                note,
                "{} exposed, {} buried (max WT SAP-8A={:.2})",
                c.exposed, c.buried, c.max_sap
            );
        }
        if c.disordered > 0 {
            let _ = write!(note, ", {} disordered (pLDDT<50)", c.disordered);
        }
        if c.unmapped > 0 {
            let _ = write!(note, ", {} unmodeled", c.unmapped);
        }
        if c.signal_peptide > 0 {
            let _ = write!(note, ", {} signal_peptide", c.signal_peptide);
        }
        if c.exposed_hydrophobic_gain > 0 {
            let _ = write!(
                note,
                "; +{} globular exposed hydrophobic gain",
                c.exposed_hydrophobic_gain
            );
        }
    } else if c.disordered > 0 || c.signal_peptide > 0 {
        let mut first = true;
        if c.disordered > 0 {
            let _ = write!(note, "{} disordered (pLDDT<50)", c.disordered);
            first = false;
        }
        if c.signal_peptide > 0 {
            if !first {
                note.push_str(", ");
            }
            let _ = write!(note, "{} signal_peptide", c.signal_peptide);
            first = false;
        }
        if c.unmapped > 0 {
            if !first {
                note.push_str(", ");
            }
            let _ = write!(note, "{} unmodeled", c.unmapped);
        }
    } else {
        let _ = write!(
            note,
            "0/{} mutated sites mapped onto 3D backbone",
            c.total_mature_muts
        );
    }
    note
}

#[derive(Copy, Clone, Debug)]
struct HydrophobicGainSiteHit {
    atom_idx: usize,
    wt_sap: f32,
    is_patch_center_mut: bool,
}

/// Classifies whether substituting `(pos0, wt -> mut_aa)` is a globular `Surface | Boundary`
/// hydrophobic gain (`BLACK_MOULD_SHIFTED_HYDROPHOBICITY[mut_aa] > 0.0 && > h_wt`) on the WT 3D
/// surface baseline (`INV-W2B-SAP8A-CANONICAL-7`, `INV-SAP-MAX-PATCH-PARITY-1`).
fn classify_site_hydrophobic_gain_edit(
    surface: &WtSurface3dBaseline,
    pos0: usize,
    wt: u8,
    mut_aa: u8,
) -> Option<HydrophobicGainSiteHit> {
    if pos0 < surface.mature_start0 || pos0 < surface.detected_sp_end0 {
        return None;
    }
    let atom_idx = surface.ref_to_atom.get(pos0).copied().flatten()?;
    if !surface
        .atom_ca_finite
        .get(atom_idx)
        .copied()
        .unwrap_or(false)
    {
        return None;
    }
    let &hse_up = surface.profile.hse_up.get(atom_idx)?;
    let is_low_plddt = surface
        .predicted_plddt
        .as_ref()
        .and_then(|q| q.get(atom_idx).copied())
        .is_some_and(|q| q < LOW_PLDDT_DISORDERED_CUTOFF);
    if is_low_plddt {
        return None;
    }
    let is_globular = surface
        .profile
        .sap_globular_flags
        .get(atom_idx)
        .copied()
        .unwrap_or(false);
    if !is_globular {
        return None;
    }
    let burial = classify_folded_site_burial(&surface.profile, atom_idx, hse_up);
    if !matches!(
        burial,
        ResidueBurialClass::Surface | ResidueBurialClass::Boundary
    ) {
        return None;
    }
    if usize::from(wt) >= NUM_AA_CHANNELS || usize::from(mut_aa) >= NUM_AA_CHANNELS {
        return None;
    }
    let h_wt = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[usize::from(wt)];
    let h_mut = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[usize::from(mut_aa)];
    if !(h_mut > 0.0 && h_mut > h_wt) {
        return None;
    }
    let wt_sap = surface
        .profile
        .sap_scores
        .get(atom_idx)
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let is_patch_center_mut = Residue::from_u8(mut_aa).is_some_and(is_sap_hydrophobic_patch_center);
    Some(HydrophobicGainSiteHit {
        atom_idx,
        wt_sap,
        is_patch_center_mut,
    })
}

fn mutated_profile_introduces_sap8a_patch(
    surface: &WtSurface3dBaseline,
    mut_atom_residues: &[Residue],
    mut_profile: &SurfaceSapProfile,
    gain_atoms: &[usize],
) -> bool {
    // (a) Reject if any mutated hydrophobic-gain site is a canonical patch center with SAP-8Å >= 0.50.
    for &atom_k in gain_atoms {
        let mut_res = mut_atom_residues[atom_k];
        let mut_sap = mut_profile
            .sap_scores
            .get(atom_k)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        if is_sap_hydrophobic_patch_center(mut_res) && mut_sap >= SAP_8A_PATCH_THRESHOLD {
            return true;
        }
    }
    // (b) Reject if any globular canonical patch center newly crosses SAP-8Å < 0.50 -> >= 0.50.
    for (j, &mut_res) in mut_atom_residues.iter().enumerate() {
        let is_glob = surface
            .profile
            .sap_globular_flags
            .get(j)
            .copied()
            .unwrap_or(false)
            && mut_profile
                .sap_globular_flags
                .get(j)
                .copied()
                .unwrap_or(false);
        if !is_glob || !is_sap_hydrophobic_patch_center(mut_res) {
            continue;
        }
        let wt_sap = surface
            .profile
            .sap_scores
            .get(j)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let mut_sap = mut_profile
            .sap_scores
            .get(j)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        if wt_sap < SAP_8A_PATCH_THRESHOLD && mut_sap >= SAP_8A_PATCH_THRESHOLD {
            return true;
        }
    }
    false
}

fn candidate_passes_sap8a_patch_constraint(
    landscape: &VepLandscapeResult,
    baseline: &DevelopabilityBaseline,
    cand: &OptimizedConstruct,
    mut_atom_residues_scratch: &mut Vec<Residue>,
) -> bool {
    if !matches!(
        baseline.intent,
        ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Secreted
    ) {
        return true;
    }
    let Some(surface) = baseline.surface_3d.as_ref() else {
        return true;
    };
    let mut gain_atoms = [0usize; 16];
    let mut gain_count = 0usize;
    for m in &cand.mutations {
        let Some(hit) =
            classify_site_hydrophobic_gain_edit(surface, usize::from(m.pos), m.wt, m.mut_aa)
        else {
            continue;
        };
        if hit.is_patch_center_mut && hit.wt_sap >= SAP_8A_PATCH_THRESHOLD {
            return false;
        }
        if gain_count < gain_atoms.len() {
            gain_atoms[gain_count] = hit.atom_idx;
            gain_count += 1;
        }
    }
    if gain_count == 0 {
        return true;
    }
    let Some(p3d) = landscape.resolved_p3d.as_deref() else {
        return true;
    };
    let active_3d = p3d.active_3d_residues();
    let atoms_len = surface.wt_atom_residues.len();
    if atoms_len == 0 || active_3d.len() < atoms_len {
        return true;
    }
    mut_atom_residues_scratch.clear();
    mut_atom_residues_scratch.extend_from_slice(&surface.wt_atom_residues);
    for m in &cand.mutations {
        if let Some(atom_idx) = surface
            .ref_to_atom
            .get(usize::from(m.pos))
            .copied()
            .flatten()
            && atom_idx < atoms_len
            && let Some(mut_res) = Residue::from_u8(m.mut_aa)
        {
            mut_atom_residues_scratch[atom_idx] = mut_res;
        }
    }
    let effective_atoms = surface
        .excised_atoms_owned
        .as_deref()
        .unwrap_or(&p3d.atoms0);
    let mut input = HseSapInput::new(effective_atoms);
    input.residues = Some(mut_atom_residues_scratch.as_slice());
    input.native_residues = Some(&active_3d[..atoms_len]);
    input.quality_track = p3d.quality_track();
    input.quaternary_interface_mask = landscape.quaternary_interface_mask.as_deref();
    input.membrane_tm_atom_mask = surface.membrane_tm_atom_mask.as_deref();
    input.excised_atom_mask = surface.excised_sp_atom_mask.as_deref();
    input.polymer_gap_runs = &p3d.resolved_3d.ensemble.state0.gap_runs;
    input.chi_frame = Domain3dModality::trusted_chi_frame_for_template(p3d);

    let mut_profile = compute_surface_sap_profile(&input);
    !mutated_profile_introduces_sap8a_patch(
        surface,
        mut_atom_residues_scratch,
        &mut_profile,
        &gain_atoms[..gain_count],
    )
}

fn observe_candidate_surface_3d_site(
    surface: &WtSurface3dBaseline,
    m: pvault_core::biophysics::pvvep::SiteMutation,
    counts: &mut Surface3dNoteCounts,
) {
    let pos0 = usize::from(m.pos);
    if pos0 < surface.mature_start0 {
        return;
    }
    counts.total_mature_muts += 1;
    // INV-6: Detected cleaved signal-peptide positions are never counted as `"exposed"`
    // globular surface residues even under Cytosolic intent with `--no-auto-lock-functional`.
    if pos0 < surface.detected_sp_end0 {
        counts.signal_peptide = counts.signal_peptide.saturating_add(1);
        return;
    }
    let Some(atom_idx) = surface.ref_to_atom.get(pos0).copied().flatten() else {
        counts.unmapped = counts.unmapped.saturating_add(1);
        return;
    };
    if !surface
        .atom_ca_finite
        .get(atom_idx)
        .copied()
        .unwrap_or(false)
    {
        counts.unmapped = counts.unmapped.saturating_add(1);
        return;
    }
    let Some(&hse_up) = surface.profile.hse_up.get(atom_idx) else {
        counts.unmapped = counts.unmapped.saturating_add(1);
        return;
    };
    let is_low_plddt_disordered = surface
        .predicted_plddt
        .as_ref()
        .and_then(|q| q.get(atom_idx).copied())
        .is_some_and(|q| q < LOW_PLDDT_DISORDERED_CUTOFF);
    if is_low_plddt_disordered {
        counts.disordered = counts.disordered.saturating_add(1);
        return;
    }
    counts.any_folded_mapped = true;
    let site_sap = surface
        .profile
        .sap_scores
        .get(atom_idx)
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    if site_sap > counts.max_sap {
        counts.max_sap = site_sap;
    }
    let burial = classify_folded_site_burial(&surface.profile, atom_idx, hse_up);
    let is_globular = surface
        .profile
        .sap_globular_flags
        .get(atom_idx)
        .copied()
        .unwrap_or(false);
    let is_hydrophobic_gain = is_globular
        && usize::from(m.wt) < NUM_AA_CHANNELS
        && usize::from(m.mut_aa) < NUM_AA_CHANNELS
        && {
            let h_wt = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[usize::from(m.wt)];
            let h_mut = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[usize::from(m.mut_aa)];
            h_mut > 0.0 && h_mut > h_wt
        };
    match burial {
        ResidueBurialClass::Surface => {
            counts.exposed = counts.exposed.saturating_add(1);
            if is_hydrophobic_gain {
                counts.exposed_hydrophobic_gain = counts.exposed_hydrophobic_gain.saturating_add(1);
            }
        }
        ResidueBurialClass::Boundary => {
            counts.boundary = counts.boundary.saturating_add(1);
            if is_hydrophobic_gain && site_sap >= SAP_8A_PATCH_THRESHOLD {
                counts.exposed_hydrophobic_gain = counts.exposed_hydrophobic_gain.saturating_add(1);
            }
        }
        ResidueBurialClass::Core => {
            counts.buried = counts.buried.saturating_add(1);
        }
    }
}

fn evaluate_candidate_surface_3d(
    surface: &WtSurface3dBaseline,
    cand: &OptimizedConstruct,
) -> Surface3dMutationSummary {
    let mut counts = Surface3dNoteCounts {
        exposed: 0,
        boundary: 0,
        buried: 0,
        disordered: 0,
        unmapped: 0,
        signal_peptide: 0,
        exposed_hydrophobic_gain: 0,
        max_sap: 0.0_f32,
        any_folded_mapped: false,
        total_mature_muts: 0,
    };
    for &m in &cand.mutations {
        observe_candidate_surface_3d_site(surface, m, &mut counts);
    }
    let note = format_candidate_surface_3d_note(counts);
    Surface3dMutationSummary {
        exposed_mutations_count: counts.exposed,
        boundary_mutations_count: counts.boundary,
        buried_mutations_count: counts.buried,
        exposed_hydrophobic_gain_count: counts.exposed_hydrophobic_gain,
        max_mutated_site_wt_sap_8a: clean_finite_f32(counts.max_sap),
        surface_note: note,
    }
}

fn build_developability_warnings(
    baseline: &DevelopabilityBaseline,
    pi_mutant: f32,
    solubility_delta: f32,
    exposed_hydrophobic_gain_count: Option<u16>,
) -> Vec<String> {
    let mut warnings = Vec::new();
    if let Some(gain) = exposed_hydrophobic_gain_count
        && gain > 0
        && matches!(
            baseline.intent,
            ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Secreted
        )
    {
        let intent_label = match baseline.intent {
            ConstructCompartmentIntent::Cytosolic => "cytosolic",
            ConstructCompartmentIntent::Secreted => "secreted",
            ConstructCompartmentIntent::Membrane => "membrane",
        };
        warnings.push(format!(
            "+{gain} globular exposed hydrophobic gain under {intent_label} intent (aggregation risk)"
        ));
    }
    if is_in_ph74_isoelectric_zone(pi_mutant) {
        if is_in_ph74_isoelectric_zone(baseline.pi_wt) {
            warnings.push(format!(
                "Mutant pI ({pi_mutant:.2}) remains inside physiological pH 7.4 ± 0.5 isoelectric precipitation zone"
            ));
        } else {
            warnings.push(format!(
                "Mutant pI ({pi_mutant:.2}) enters physiological pH 7.4 ± 0.5 isoelectric precipitation zone"
            ));
        }
    }
    if baseline.solubility_wt.is_finite()
        && baseline.solubility_wt < PROTEIN_SOL_LOW_THRESHOLD
        && solubility_delta < 0.0
    {
        warnings.push(format!(
            "Negative solubility delta ({solubility_delta:+.3}) on already low-solubility target (WT={:.3} < {:.2})",
            baseline.solubility_wt, PROTEIN_SOL_LOW_THRESHOLD
        ));
    }
    warnings
}

fn apply_mutations_to_scratch_and_collect_cys(
    cand: &OptimizedConstruct,
    mature_start0: usize,
    scratch: &mut [Residue],
) -> (Vec<u16>, Vec<IntroducedMotifLiabilityDto>) {
    let mut introduced_free_cys_positions = Vec::new();
    let mut introduced_liabilities = Vec::new();
    for m in &cand.mutations {
        let pos0 = usize::from(m.pos);
        if let Some(mut_res) = Residue::from_u8(m.mut_aa) {
            if let Some(slot) = scratch.get_mut(pos0) {
                *slot = mut_res;
            }
            if pos0 >= mature_start0 && mut_res == Residue::C && m.wt != Residue::C.as_u8() {
                let pos1 = m.pos.saturating_add(1);
                introduced_free_cys_positions.push(pos1);
                introduced_liabilities.push(IntroducedMotifLiabilityDto {
                    kind: IntroducedLiabilityKind::FreeCys,
                    label: "Introduced free Cys".to_owned(),
                    pos_1based: pos1,
                    span_end_1based: pos1,
                });
            }
        }
    }
    (introduced_free_cys_positions, introduced_liabilities)
}

fn evaluate_candidate_developability(
    baseline: &DevelopabilityBaseline,
    cand: &OptimizedConstruct,
    scratch: &mut [Residue],
    mut_liabilities_buf: &mut BTreeSet<LiabilityKey>,
) -> ConstructDevelopabilityDeltaDto {
    let (introduced_free_cys_positions, mut introduced_liabilities) =
        apply_mutations_to_scratch_and_collect_cys(cand, baseline.mature_start0, scratch);

    let mature_scratch = &scratch[baseline.mature_start0..];
    let mut_comp = AaComposition::from_residues(mature_scratch);
    let pi_mutant = clean_finite_f32(mut_comp.isoelectric_point());
    let net_charge_ph74_mutant = clean_finite_f32(mut_comp.net_charge_ph74());
    let gravy_mutant = clean_finite_f32(mut_comp.gravy());
    let solubility_mutant = clean_finite_f32(mut_comp.protein_sol_scaled_solubility());

    mut_liabilities_buf.clear();
    scan_dipeptide_and_protease_liabilities(
        mature_scratch,
        baseline.mature_start0,
        baseline.intent,
        baseline.host,
        mut_liabilities_buf,
    );
    for key in mut_liabilities_buf.difference(&baseline.wt_liabilities) {
        introduced_liabilities.push(IntroducedMotifLiabilityDto {
            kind: key.kind,
            label: key.label.to_owned(),
            pos_1based: key.pos_1based,
            span_end_1based: key.span_end_1based,
        });
    }
    introduced_liabilities.sort_by_key(|l| (l.pos_1based, l.kind as u8, l.span_end_1based));

    // Revert scratch back to WT in O(|mutations|).
    for m in &cand.mutations {
        let pos0 = usize::from(m.pos);
        if let (Some(wt_res), Some(slot)) = (Residue::from_u8(m.wt), scratch.get_mut(pos0)) {
            *slot = wt_res;
        }
    }

    let introduced_free_cys_count =
        u16::try_from(introduced_free_cys_positions.len()).unwrap_or(u16::MAX);
    let (
        has_3d_surface,
        exposed_mutations_count,
        boundary_mutations_count,
        buried_mutations_count,
        exposed_hydrophobic_gain_count,
        max_mutated_site_wt_sap_8a,
        surface_note,
    ) = if let Some(ref s3d) = baseline.surface_3d {
        let s = evaluate_candidate_surface_3d(s3d, cand);
        (
            true,
            Some(s.exposed_mutations_count),
            Some(s.boundary_mutations_count),
            Some(s.buried_mutations_count),
            Some(s.exposed_hydrophobic_gain_count),
            Some(s.max_mutated_site_wt_sap_8a),
            Some(s.surface_note),
        )
    } else {
        (false, None, None, None, None, None, None)
    };

    let solubility_delta = clean_finite_f32(solubility_mutant - baseline.solubility_wt);
    let developability_warnings = build_developability_warnings(
        baseline,
        pi_mutant,
        solubility_delta,
        exposed_hydrophobic_gain_count,
    );

    ConstructDevelopabilityDeltaDto {
        pi_wt: baseline.pi_wt,
        pi_mutant,
        pi_delta: clean_finite_f32(pi_mutant - baseline.pi_wt),
        net_charge_ph74_wt: baseline.net_charge_ph74_wt,
        net_charge_ph74_mutant,
        net_charge_ph74_delta: clean_finite_f32(
            net_charge_ph74_mutant - baseline.net_charge_ph74_wt,
        ),
        gravy_wt: baseline.gravy_wt,
        gravy_mutant,
        gravy_delta: clean_finite_f32(gravy_mutant - baseline.gravy_wt),
        solubility_wt: baseline.solubility_wt,
        solubility_mutant,
        solubility_delta,
        introduced_free_cys_count,
        introduced_free_cys_positions,
        introduced_liabilities,
        has_3d_surface,
        exposed_mutations_count,
        boundary_mutations_count,
        buried_mutations_count,
        exposed_hydrophobic_gain_count,
        max_mutated_site_wt_sap_8a,
        surface_note,
        developability_warnings,
    }
}

// =============================================================================
// Public Service Driver
// =============================================================================

/// Reusable single-pass `PVVEP08` Potts-guided construct optimization service (`RM-179`).
pub struct PvvepOptimizeService;

fn resolve_effective_mutation_budget(
    seq_len: usize,
    validated: &ValidatedOptimizeRequest,
    assembled: &AssembledSiteConstraints,
) -> anyhow::Result<(MutationBudget, u16)> {
    let min_m = usize::from(validated.min_mutations.get());
    let max_m = usize::from(validated.max_mutations.get());
    if min_m > assembled.mutable_sites_count {
        anyhow::bail!(
            "Unsatisfiable mutation budget: min_mutations ({min_m}) exceeds mutable_sites_count ({}) after locking {} of {seq_len} residues",
            assembled.mutable_sites_count,
            assembled.total_locked_sites,
        );
    }
    if assembled.forced_sites_count > max_m {
        anyhow::bail!(
            "Unsatisfiable allowed_aas: {} forced-mutation sites (WT excluded) exceed max_mutations ({max_m})",
            assembled.forced_sites_count
        );
    }
    let mutable_u16 = u16::try_from(assembled.mutable_sites_count).unwrap_or(u16::MAX);
    let eff_max_u16 = validated.max_mutations.get().min(mutable_u16);
    let eff_max = NonZeroU16::new(eff_max_u16)
        .ok_or_else(|| anyhow::anyhow!("Effective max_mutations must be >= 1"))?;
    let budget = MutationBudget::new(validated.min_mutations, eff_max)
        .map_err(|e| anyhow::anyhow!("Invalid mutation budget: {e}"))?;
    Ok((budget, eff_max_u16))
}

impl PvvepOptimizeService {
    /// Resolves 3D + pooled MSA + `PVVEP08` landscape + [`FunctionalSiteLocks`] in one single pass
    /// via [`VepLandscapeDriver::compute_landscape`], merges functional/safety/user constraints,
    /// runs deterministic Potts-guided multi-mutant optimization, and optionally evaluates fast
    /// hoisted 1D/3D biophysical developability deltas on the proposed top-K constructs.
    pub fn optimize<S: VaultStorage>(
        ctx: &VepDriverContext<'_, S>,
        req: &PvvepOptimizeRequest<'_>,
    ) -> anyhow::Result<ConstructOptimizeResponseDto> {
        let validated = validate_request_pre_landscape(req)?;
        let landscape = VepLandscapeDriver::compute_landscape(
            ctx,
            &VepLandscapeRequest {
                target: req.target,
                window: None,
                top_k_stabilizing: 0,
                top_k_couplings: 0,
                intent: req.intent,
                host: req.host,
                staged_resolver: req.staged_resolver,
            },
        )?;
        let detected_sp_end1 = detect_optimizer_sp_cleavage_end(ctx, &landscape, req.intent);
        Self::optimize_from_landscape(&landscape, req, &validated, detected_sp_end1)
    }

    fn optimize_from_landscape(
        landscape: &VepLandscapeResult,
        req: &PvvepOptimizeRequest<'_>,
        validated: &ValidatedOptimizeRequest,
        detected_sp_end1: Option<u16>,
    ) -> anyhow::Result<ConstructOptimizeResponseDto> {
        let seq_len = landscape.wt_residues.len();
        let mature_start0 = if req.intent == ConstructCompartmentIntent::Secreted {
            detected_sp_end1
                .map(usize::from)
                .filter(|&end| end > 0 && end < seq_len)
                .unwrap_or(0)
        } else {
            0
        };
        let auto_ctx = AutoLockContext {
            lock_policy: req.lock_policy,
            detected_sp_end1,
            developability_constraints: req.developability_constraints,
            mature_start0,
        };
        let need_baseline =
            req.developability_mode.is_enabled() || req.developability_constraints.is_enforced();
        let baseline = need_baseline.then(|| {
            build_developability_baseline(landscape, req.intent, req.host, detected_sp_end1)
        });
        let sap_surface_for_constraints = if req.developability_constraints.is_enforced()
            && matches!(
                req.intent,
                ConstructCompartmentIntent::Cytosolic | ConstructCompartmentIntent::Secreted
            ) {
            baseline.as_ref().and_then(|b| b.surface_3d.as_ref())
        } else {
            None
        };
        let assembled =
            build_site_constraints(landscape, validated, auto_ctx, sap_surface_for_constraints)?;
        let (budget, eff_max_u16) =
            resolve_effective_mutation_budget(landscape.wt_aa.len(), validated, &assembled)?;

        let raw_candidates = run_optimize_with_diversity_floor(&DiversityOptimizeSpec {
            landscape,
            site_constraints: &assembled.constraints,
            budget,
            top_k: validated.top_k,
            requested_min_hamming: validated.min_pairwise_hamming,
            strategy: req.strategy.to_core_strategy(req.seed),
            constraint_filter: req
                .developability_constraints
                .is_enforced()
                .then_some(baseline.as_ref())
                .flatten(),
        })?;

        let telemetry_baseline = req
            .developability_mode
            .is_enabled()
            .then_some(baseline.as_ref())
            .flatten();
        let developability_span = telemetry_baseline.and_then(|b| b.developability_span);
        let candidates = assemble_candidate_dtos(landscape, &raw_candidates, telemetry_baseline);

        let wt_seq: String = landscape.wt_residues.iter().map(|r| r.to_char()).collect();
        let lock_coverage_note =
            build_lock_coverage_note(landscape, req.lock_policy, &assembled.functional_locks);
        let objective = if req.developability_constraints.is_enforced() {
            OPTIMIZE_OBJECTIVE_CONSTRAINED_PVVEP08_NATS
        } else {
            OPTIMIZE_OBJECTIVE_PURE_PVVEP08_NATS
        };
        Ok(ConstructOptimizeResponseDto {
            target_label: landscape.target_label.clone(),
            wt_seq,
            seq_len: landscape.wt_residues.len(),
            regime: landscape.regime,
            score_unit: VEP_SCORE_UNIT_CALIBRATED_NATS.to_owned(),
            objective: objective.to_owned(),
            developability_span,
            sigma_fused_nats: f64_to_clean_f32(landscape.fused.sigma_fused_nats()),
            neff: clean_finite_f32(landscape.neff),
            msa_neff: landscape.msa_neff.map(clean_finite_f32),
            msa_neff_basis: landscape
                .msa_neff
                .map(|_| pvault_core::types::NeffBasisKind::RawSampleEkebergPool),
            msa_pool_rows: landscape.msa_pool_rows,
            cluster_neff: landscape.cluster_neff.map(clean_finite_f32),
            cluster_neff_basis: landscape
                .cluster_neff
                .map(|_| pvault_core::types::NeffBasisKind::HorvitzThompsonCluster),
            msa_source: landscape.msa_source,
            vep_model_label: landscape.vep_model_label.clone(),
            strategy: req.strategy,
            min_mutations: validated.min_mutations.get(),
            max_mutations: eff_max_u16,
            seed: req.seed,
            auto_lock_functional: req.lock_policy.is_auto_lock(),
            total_locked_sites: assembled.total_locked_sites,
            mutable_sites_count: assembled.mutable_sites_count,
            functional_locks: assembled.functional_locks,
            lock_coverage_note,
            candidates,
        })
    }
}

/// Physiological pH 7.4 center used by `EnforceHardConstraints` to verify whether a mutant whose
/// WT already lies inside `[6.90, 7.90]` strictly moves away from pH 7.4 toward escape (`INV-8`).
const PH74_ISOELECTRIC_CENTER: f32 = 7.4;

#[inline]
fn candidate_passes_pi_constraint(pi_wt: f32, pi_mutant: f32) -> bool {
    if !pi_mutant.is_finite() {
        return false;
    }
    if !is_in_ph74_isoelectric_zone(pi_mutant) {
        return true;
    }
    if !is_in_ph74_isoelectric_zone(pi_wt) {
        return false;
    }
    (pi_mutant - PH74_ISOELECTRIC_CENTER).abs() > (pi_wt - PH74_ISOELECTRIC_CENTER).abs()
}

struct ConstraintEvalScratch {
    seq_residues: Vec<Residue>,
    atom_residues: Vec<Residue>,
}

fn candidate_passes_hard_constraints(
    landscape: &VepLandscapeResult,
    baseline: &DevelopabilityBaseline,
    cand: &OptimizedConstruct,
    scratch: &mut ConstraintEvalScratch,
) -> bool {
    let cys_u8 = Residue::C.as_u8();
    let check_discordant = landscape.regime == VepLandscapeRegime::Dual3dEvo;
    // Gate 1 & 2 (O(|m|)): Free Cys + DiscordantMsa3d.
    for m in &cand.mutations {
        let pos0 = usize::from(m.pos);
        if pos0 >= baseline.mature_start0 && m.mut_aa == cys_u8 && m.wt != cys_u8 {
            return false;
        }
        if check_discordant
            && landscape.classify_single_edit_for_constraints(pos0, m.mut_aa)
                == Some(pvault_core::epistasis::MutationalEffectClass::DiscordantMsa3d)
        {
            return false;
        }
    }
    // Gate 3 (O(L) arithmetic): physiological pH 7.4 ± 0.5 isoelectric zone.
    for m in &cand.mutations {
        let pos0 = usize::from(m.pos);
        if let (Some(mut_res), Some(slot)) = (
            Residue::from_u8(m.mut_aa),
            scratch.seq_residues.get_mut(pos0),
        ) {
            *slot = mut_res;
        }
    }
    let pi_mutant = clean_finite_f32(
        AaComposition::from_residues(&scratch.seq_residues[baseline.mature_start0..])
            .isoelectric_point(),
    );
    for m in &cand.mutations {
        let pos0 = usize::from(m.pos);
        if let (Some(wt_res), Some(slot)) =
            (Residue::from_u8(m.wt), scratch.seq_residues.get_mut(pos0))
        {
            *slot = wt_res;
        }
    }
    if !candidate_passes_pi_constraint(baseline.pi_wt, pi_mutant) {
        return false;
    }
    // Gate 4 & 5 (O(1) WT patch-center check -> lazy canonical Chennamsetty 2009 SAP-8Å >= 0.50).
    candidate_passes_sap8a_patch_constraint(landscape, baseline, cand, &mut scratch.atom_residues)
}

struct DiversityOptimizeSpec<'a> {
    landscape: &'a VepLandscapeResult,
    site_constraints: &'a [SiteConstraint],
    budget: MutationBudget,
    top_k: NonZeroUsize,
    requested_min_hamming: u16,
    strategy: OptimizeStrategy,
    constraint_filter: Option<&'a DevelopabilityBaseline>,
}

fn filter_candidates_if_constrained(
    landscape: &VepLandscapeResult,
    constraint_filter: Option<&DevelopabilityBaseline>,
    raw: Vec<OptimizedConstruct>,
    target_limit: usize,
    existing: &[OptimizedConstruct],
    scratch: &mut ConstraintEvalScratch,
) -> Vec<OptimizedConstruct> {
    let Some(baseline) = constraint_filter else {
        return raw;
    };
    let mut kept = Vec::with_capacity(target_limit.min(raw.len()));
    for cand in raw {
        if kept.len() >= target_limit {
            break;
        }
        if existing.iter().any(|prev| prev.mutations == cand.mutations) {
            continue;
        }
        if candidate_passes_hard_constraints(landscape, baseline, &cand, scratch) {
            kept.push(cand);
        }
    }
    kept
}

fn assemble_candidate_dtos(
    landscape: &VepLandscapeResult,
    raw_candidates: &[OptimizedConstruct],
    baseline: Option<&DevelopabilityBaseline>,
) -> Vec<OptimizedConstructCandidateDto> {
    let mut scratch = landscape.wt_residues.clone();
    let mut mut_liabilities_buf = BTreeSet::new();
    let mut mut_pairs_buf: Vec<(usize, u8)> = Vec::new();
    let mut candidates = Vec::with_capacity(raw_candidates.len());

    for (idx, cand) in raw_candidates.iter().enumerate() {
        let mutations = format_mutations(cand);
        let mutation_summary = mutations
            .iter()
            .map(|m| m.notation.as_str())
            .collect::<Vec<_>>()
            .join(":");
        let mutated_sequence = build_mutated_sequence(&landscape.wt_residues, cand);
        let developability = baseline.map(|b| {
            evaluate_candidate_developability(b, cand, &mut scratch, &mut mut_liabilities_buf)
        });
        mut_pairs_buf.clear();
        mut_pairs_buf.extend(
            cand.mutations
                .iter()
                .map(|m| (usize::from(m.pos), m.mut_aa)),
        );
        let (evo_delta_e, struct3d_delta_e) = landscape.score_candidate_tower_nats(&mut_pairs_buf);
        let rank = u16::try_from(idx.saturating_add(1)).unwrap_or(u16::MAX);
        candidates.push(OptimizedConstructCandidateDto {
            rank,
            mutations,
            mutation_summary,
            hamming_from_wt: cand.hamming_from_wt,
            total_delta_e: f64_to_clean_f32(cand.total_delta_e),
            additive_delta_e: f64_to_clean_f32(cand.additive_delta_e),
            epistatic_delta_e: f64_to_clean_f32(cand.epistatic_delta_e),
            evo_delta_e,
            struct3d_delta_e,
            mutated_sequence,
            developability,
        });
    }
    candidates
}

fn run_optimize_with_diversity_floor(
    spec: &DiversityOptimizeSpec<'_>,
) -> anyhow::Result<Vec<OptimizedConstruct>> {
    let eff_max = spec.budget.max_mutations.get();
    let base_hamming = spec.requested_min_hamming.min(eff_max);
    let preferred_hamming =
        if eff_max >= DIVERSITY_FLOOR_MIN_BUDGET && spec.requested_min_hamming == 1 {
            2u16.min(eff_max)
        } else {
            base_hamming
        };
    let search_top_k = if spec.constraint_filter.is_some() {
        let oversampled = spec
            .top_k
            .get()
            .saturating_mul(4)
            .clamp(spec.top_k.get(), MAX_OPTIMIZE_TOP_K.saturating_mul(4));
        NonZeroUsize::new(oversampled).unwrap_or(spec.top_k)
    } else {
        spec.top_k
    };
    let primary_config = OptimizeConfig {
        site_constraints: spec.site_constraints.to_vec(),
        budget: spec.budget,
        top_k: search_top_k,
        min_pairwise_hamming: preferred_hamming,
        strategy: spec.strategy,
    };
    let mut scratch = ConstraintEvalScratch {
        seq_residues: if spec.constraint_filter.is_some() {
            spec.landscape.wt_residues.clone()
        } else {
            Vec::new()
        },
        atom_residues: Vec::new(),
    };
    let primary_raw = optimize_constructs(
        &spec.landscape.fused,
        &spec.landscape.wt_aa,
        &primary_config,
    )
    .map_err(|e| anyhow::anyhow!("PVVEP08 construct optimization failed: {e}"))?;
    let mut selected = filter_candidates_if_constrained(
        spec.landscape,
        spec.constraint_filter,
        primary_raw,
        spec.top_k.get(),
        &[],
        &mut scratch,
    );

    // INV-8 Single-Solve Diversity-Floor Guard: only run the `base_hamming` fallback solve when
    // post-filter surviving candidates are strictly `< requested_top_k`.
    if preferred_hamming > base_hamming && selected.len() < spec.top_k.get() {
        let fallback_cap = search_top_k
            .get()
            .saturating_add(selected.len())
            .min(MAX_OPTIMIZE_TOP_K.saturating_mul(4));
        let fallback_top_k = NonZeroUsize::new(fallback_cap).unwrap_or(search_top_k);
        let fallback_config = OptimizeConfig {
            site_constraints: spec.site_constraints.to_vec(),
            budget: spec.budget,
            top_k: fallback_top_k,
            min_pairwise_hamming: base_hamming,
            strategy: spec.strategy,
        };
        let fallback_raw = optimize_constructs(
            &spec.landscape.fused,
            &spec.landscape.wt_aa,
            &fallback_config,
        )
        .map_err(|e| anyhow::anyhow!("PVVEP08 construct optimization failed: {e}"))?;
        let remaining = spec.top_k.get().saturating_sub(selected.len());
        let fallback = filter_candidates_if_constrained(
            spec.landscape,
            spec.constraint_filter,
            fallback_raw,
            remaining,
            &selected,
            &mut scratch,
        );
        for cand in fallback {
            if selected.len() >= spec.top_k.get() {
                break;
            }
            if !selected.iter().any(|kept| kept.mutations == cand.mutations) {
                selected.push(cand);
            }
        }
        selected.sort_by(|a, b| {
            b.total_delta_e
                .total_cmp(&a.total_delta_e)
                .then_with(|| a.mutations.cmp(&b.mutations))
        });
    }
    selected.truncate(spec.top_k.get());
    Ok(selected)
}

fn format_mutations(cand: &OptimizedConstruct) -> Vec<OptimizeMutationDto> {
    cand.mutations
        .iter()
        .map(|m| {
            let pos_1based = m.pos.saturating_add(1);
            let wt_ch = Residue::from_u8(m.wt).map_or('X', Residue::to_char);
            let mut_ch = Residue::from_u8(m.mut_aa).map_or('X', Residue::to_char);
            OptimizeMutationDto {
                notation: format!("{wt_ch}{pos_1based}{mut_ch}"),
                pos_1based,
                wt_aa: wt_ch.to_string(),
                mut_aa: mut_ch.to_string(),
            }
        })
        .collect()
}

fn build_mutated_sequence(wt_residues: &[Residue], cand: &OptimizedConstruct) -> String {
    let mut seq: Vec<u8> = wt_residues.iter().map(|r| r.to_ascii_upper()).collect();
    for m in &cand.mutations {
        let pos0 = usize::from(m.pos);
        if let (Some(slot), Some(mut_res)) = (seq.get_mut(pos0), Residue::from_u8(m.mut_aa)) {
            *slot = mut_res.to_ascii_upper();
        }
    }
    String::from_utf8(seq).unwrap_or_default()
}

#[inline]
fn clean_finite_f32(v: f32) -> f32 {
    if v.is_finite() {
        clean_zero_f32(v)
    } else {
        0.0
    }
}

#[inline]
fn f64_to_clean_f32(v: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "finite Potts ΔE values in calibrated physical nats fit cleanly in f32"
    )]
    let out = v as f32;
    clean_finite_f32(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vep_landscape::{FunctionalLockReason, FunctionalSiteLocks, GnmDynamicsSummary};
    use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
    use pvault_core::biophysics::pvvep::{
        DualGraphTensors, IndelRegisterPolicy, Pvvep07ProteinInput, Pvvep07TowerOutput,
        Pvvep08FusionConfig, Pvvep08FusionMode, PvvepEnsembleMode, PvvepStruct3dInput,
        PvvepStructureModality, SyntheticPvvep08Spec, build_synthetic_pvvep08_buf,
        fuse_pvvep08_towers,
    };
    use pvault_core::epistasis::Pvvep08IndelPhysMode;
    use pvault_core::types::{SequenceTermini, StructureSource};
    use pvault_query::service::MappedPvvepModel;
    use pvault_query::service::discovery::PrecomputedCluster3d;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::p3d::{
        EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D,
    };
    use std::sync::Arc;

    fn load_synthetic_model(dir: &std::path::Path) -> Arc<MappedPvvepModel> {
        let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
            s3d_hidden_dim: 16,
            evo_hidden_dim: 16,
            s3d_num_layers: 1,
            evo_num_layers: 1,
            evo_hopfield_rank: 2,
            ..SyntheticPvvep08Spec::default()
        });
        let path = dir.join("test_rm179.pvvep");
        std::fs::write(&path, buf.as_bytes()).expect("write synthetic pvvep08");
        Arc::new(MappedPvvepModel::open(&path).expect("open synthetic pvvep08"))
    }

    fn helical_pdb_text(seq: &str, chain: char) -> String {
        let mut out = String::from("EXPDTA    X-RAY DIFFRACTION\n");
        let mut serial = 1usize;
        for (i, ch) in seq.chars().enumerate() {
            let res3 = match ch {
                'C' => "CYS",
                'D' => "ASP",
                'E' => "GLU",
                'F' => "PHE",
                'G' => "GLY",
                'H' => "HIS",
                'I' => "ILE",
                'K' => "LYS",
                'L' => "LEU",
                'M' => "MET",
                'N' => "ASN",
                'P' => "PRO",
                'Q' => "GLN",
                'R' => "ARG",
                'S' => "SER",
                'T' => "THR",
                'V' => "VAL",
                'W' => "TRP",
                'Y' => "TYR",
                _ => "ALA",
            };
            let idx_f = i as f64;
            let angle = idx_f * (100.0_f64.to_radians());
            let r = 2.3_f64;
            let z = idx_f * 1.5_f64;
            let cx = r * angle.cos();
            let cy = r * angle.sin();
            let coords = [
                ("N  ", cx - 0.8, cy - 0.4, z - 0.5),
                ("CA ", cx, cy, z),
                ("C  ", cx + 0.8, cy + 0.4, z + 0.5),
                ("O  ", cx + 1.4, cy + 1.0, z + 0.6),
            ];
            let res_seq = i + 1;
            for (aname, x, y, zz) in coords {
                let _ = writeln!(
                    out,
                    "ATOM  {serial:>5}  {aname} {res3} {chain}{res_seq:>4}    {x:>8.3}{y:>8.3}{zz:>8.3}  1.00 20.00           C"
                );
                serial += 1;
            }
        }
        out.push_str("END\n");
        out
    }

    fn build_synthetic_fused_landscape(
        wt_aa: &[u8],
        h_i: Vec<[f32; NUM_AA_CHANNELS]>,
    ) -> pvault_core::biophysics::pvvep::Pvvep08FusedOutput {
        let l = wt_aa.len();
        let s3d = Pvvep07TowerOutput {
            seq_len: l,
            k_neighbors: 0,
            h_i,
            j_ij: Vec::new(),
            hopfield: None,
            indel_hmm_logits: vec![[0.0; 4]; l],
            ins_aa_logits: vec![[0.0; NUM_AA_CHANNELS]; l],
            graph: DualGraphTensors {
                seq_len: l,
                k_neighbors: 0,
                nbr_idx: Vec::new(),
                edge_mask: Vec::new(),
                has_3d_edge: Vec::new(),
                rev_edge_slot: Vec::new(),
                apc_mi_val: Vec::new(),
            },
        };
        let coords = vec![0.0_f32; l * 12];
        let cmask = vec![true; l];
        let p_in = Pvvep07ProteinInput {
            seq_len: l,
            crop_start: 0,
            orig_len: l,
            struct_3d: Some(PvvepStruct3dInput {
                coord_n_ca_c_o: &coords,
                coord_mask: &cmask,
                dssp_3di_u8: None,
                hse_up_down: None,
                plddt: None,
                modality: PvvepStructureModality::Experimental,
                resolution_hundredths: 200,
            }),
            struct_3d_extra: None,
            evo_msa: None,
            regime_override: None,
        };
        let fcfg = Pvvep08FusionConfig {
            ensemble_mode: PvvepEnsembleMode::MeanPottsParameters,
            fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
            indel_phys_mode: Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
            indel_reg_policy: IndelRegisterPolicy::default(),
            rms_eps: 1.0e-6,
            rms_min_scale: 1.0e-3,
            fusion_indel_phys3d_alpha: 1.0,
            s3d_potts_temp: 1.0,
            evo_potts_temp: 1.0,
        };
        let mut fused =
            fuse_pvvep08_towers(Some(s3d), None, wt_aa, &p_in, fcfg).expect("fuse_pvvep08_towers");
        fused.alpha_3d = vec![1.0_f32; l];
        fused.beta_evo = vec![0.0_f32; l];
        fused.cached_wt_aa.clear();
        fused
    }

    fn build_synthetic_landscape(
        seq: &str,
        locked_reasons: &[(u16, FunctionalLockReason)],
        unscoreable: &[usize],
        template_mismatch: &[usize],
        cofactor_blind: &[usize],
        p3d: Option<Arc<PrecomputedCluster3d>>,
        ref_to_atom: Vec<Option<usize>>,
    ) -> VepLandscapeResult {
        let wt_residues: Vec<Residue> = seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical residue"))
            .collect();
        let wt_aa: Vec<u8> = wt_residues.iter().map(|r| r.as_u8()).collect();
        let l = wt_aa.len();
        let mut h_i = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        // Give EVERY site (including locked sites!) a huge positive single-mutant score so that
        // any missing lock guard would immediately pick the locked site!
        for (i, row) in h_i.iter_mut().enumerate() {
            let wt = usize::from(wt_aa[i]);
            let is_guarded = locked_reasons
                .iter()
                .any(|(p1, _)| usize::from(*p1 - 1) == i)
                || unscoreable.contains(&i)
                || template_mismatch.contains(&i)
                || cofactor_blind.contains(&i);
            for (a, slot) in row.iter_mut().enumerate() {
                if a != wt {
                    *slot = if is_guarded {
                        50.0_f32
                    } else {
                        ((a as f32) * 0.15) - ((i as f32) * 0.02)
                    };
                }
            }
        }
        let fused = build_synthetic_fused_landscape(&wt_aa, h_i);

        let mut per_residue_mask = vec![0u8; l];
        for &(pos1, reason) in locked_reasons {
            let idx = usize::from(pos1 - 1);
            let bits = reason.bit().bits();
            per_residue_mask[idx] |= bits;
        }
        let mut locked_sites = Vec::new();
        for (idx, &bits) in per_residue_mask.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let pos1 = u16::try_from(idx + 1).expect("pos1 u16");
            push_rle_functional_lock_site(
                &mut locked_sites,
                pos1,
                wt_residues[idx].to_char(),
                bits,
                FunctionalLockReason::reasons_from_mask(bits),
            );
        }

        let mut site_can_score = vec![true; l];
        for &i in unscoreable {
            site_can_score[i] = false;
        }
        let mut site_template_mismatch = vec![false; l];
        for &i in template_mismatch {
            site_template_mismatch[i] = true;
        }
        let mut site_cofactor_blind = vec![false; l];
        for &i in cofactor_blind {
            site_cofactor_blind[i] = true;
        }

        VepLandscapeResult {
            target_label: "synthetic_target".to_owned(),
            wt_residues,
            wt_aa,
            window_start_1: 1,
            full_seq_len: u32::try_from(l).expect("seq_len fits u32"),
            regime: VepLandscapeRegime::Struct3dOnly,
            neff: 0.0,
            msa_neff: None,
            msa_pool_rows: None,
            cluster_neff: None,
            msa_source: crate::dto::MsaSourceKind::None,
            vep_model_label: "synthetic_v8".to_owned(),
            fused: Box::new(fused),
            gnm: GnmDynamicsSummary::default(),
            functional_locks: FunctionalSiteLocks {
                per_residue_mask,
                locked_sites,
            },
            holo_lock_source: HoloCofactorLockSource::None,
            top_stabilizing: Vec::new(),
            top_couplings: Vec::new(),
            resolved_p3d: p3d,
            ref_to_atom,
            site_can_score,
            site_template_mismatch,
            site_cofactor_blind,
            quaternary_interface_mask: None,
            primary_cluster_id: None,
            pinned_seq_id: None,
            struct3d_col_covered: vec![true; l],
            msa_col_covered: Vec::new(),
        }
    }

    #[test]
    fn test_auto_lock_and_safety_masks_prevent_mutating_protected_sites() {
        let seq = "ACDEFGHIKLMNPQRSTVWY";
        let landscape = build_synthetic_landscape(
            seq,
            &[
                (1, FunctionalLockReason::CatalyticActiveSite),
                (2, FunctionalLockReason::CofactorMetalContact),
                (3, FunctionalLockReason::IntrachainDisulfide),
                (4, FunctionalLockReason::OligomerInterface),
            ],
            &[4], // 1-based pos 5 unscoreable
            &[5], // 1-based pos 6 template_mismatch
            &[6], // 1-based pos 7 apo-metal cofactor_blind
            None,
            vec![None; seq.len()],
        );
        let protected_pos1: BTreeSet<u16> = [1, 2, 3, 4, 5, 6, 7].into_iter().collect();

        for strategy in [
            OptimizeStrategyKind::Beam,
            OptimizeStrategyKind::Mcmc,
            OptimizeStrategyKind::BeamThenMcmc,
        ] {
            let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
            req.strategy = strategy;
            req.min_mutations = 1;
            req.max_mutations = 3;
            req.top_k = 5;
            req.seed = 42;
            let validated = validate_request_pre_landscape(&req).expect("validate");
            let resp =
                PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &validated, None)
                    .expect("optimize");
            assert!(!resp.candidates.is_empty());
            assert_eq!(resp.total_locked_sites, 7);
            assert_eq!(resp.mutable_sites_count, 13);
            for cand in &resp.candidates {
                assert!(
                    (cand.additive_delta_e + cand.epistatic_delta_e - cand.total_delta_e).abs()
                        < 1e-4,
                    "additive + epistatic must equal total_delta_e in calibrated nats"
                );
                for m in &cand.mutations {
                    assert!(
                        !protected_pos1.contains(&m.pos_1based),
                        "strategy {strategy:?} mutated protected site {}",
                        m.pos_1based
                    );
                }
                let dev = cand.developability.as_ref().expect("developability");
                assert!(!dev.has_3d_surface, "no 3D structure must abstain");
                assert!(dev.exposed_mutations_count.is_none());
                assert!(dev.surface_note.is_none());
            }
        }

        // allowed_aas targeting a locked site must fail closed with lock reason.
        let mut conflict_req =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
        conflict_req.allowed_aas = Some("1=V,I");
        let val = validate_request_pre_landscape(&conflict_req).expect("syntax valid");
        let err =
            PvvepOptimizeService::optimize_from_landscape(&landscape, &conflict_req, &val, None)
                .expect_err("allowed_aas on locked site must fail closed");
        assert!(err.to_string().contains("position 1"));
    }

    #[test]
    fn test_budget_satisfiability_wt_only_allowed_and_effective_max_clamping() {
        let seq = "ACDEFGHIKL";
        let landscape = build_synthetic_landscape(seq, &[], &[], &[], &[], None, vec![None; 10]);

        // Lock 1-7 and restrict 8 to WT ('I') -> only 2 mutable sites (9, 10).
        let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
        req.lock_sites = Some("1-7");
        req.allowed_aas = Some("8=I");
        req.min_mutations = 1;
        req.max_mutations = 3; // exceeds mutable_sites_count (2), should clamp to 2!
        let val = validate_request_pre_landscape(&req).expect("validate");
        let resp = PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val, None)
            .expect("clamped max_mutations=2 should succeed");
        assert_eq!(resp.mutable_sites_count, 2);
        assert_eq!(resp.total_locked_sites, 8);
        assert_eq!(
            resp.functional_locks
                .iter()
                .map(FunctionalLockSpanDto::residue_count)
                .sum::<usize>(),
            resp.total_locked_sites
        );
        assert_eq!(resp.functional_locks.len(), 1);
        assert_eq!(resp.functional_locks[0].start, 1);
        assert_eq!(resp.functional_locks[0].end, 8);
        assert!(resp.functional_locks[0].wt_aa.is_none());
        assert_eq!(resp.max_mutations, 2);
        assert!(resp.candidates.iter().all(|c| c.hamming_from_wt <= 2));

        // min_mutations > mutable_sites_count -> fail closed.
        let mut fail_min = req;
        fail_min.min_mutations = 3;
        fail_min.max_mutations = 3;
        let val_min = validate_request_pre_landscape(&fail_min).expect("validate");
        assert!(
            PvvepOptimizeService::optimize_from_landscape(&landscape, &fail_min, &val_min, None)
                .is_err()
        );

        // forced_sites_count (3 sites excluding WT) > max_mutations (2) -> fail closed.
        let mut fail_forced =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
        fail_forced.allowed_aas = Some("1=V;2=V;3=V");
        fail_forced.min_mutations = 1;
        fail_forced.max_mutations = 2;
        let val_forced = validate_request_pre_landscape(&fail_forced).expect("validate");
        let err = PvvepOptimizeService::optimize_from_landscape(
            &landscape,
            &fail_forced,
            &val_forced,
            None,
        )
        .expect_err("forced_sites > max_mutations must fail closed");
        assert!(err.to_string().contains("forced-mutation"));
    }

    #[test]
    fn test_developability_motifs_compartment_host_gating_and_furin_diff() {
        // WT already has a Furin site at 1..=4 (RARR + A) so mutant\wt diff must still detect
        // a newly introduced Furin site at 13..=16 (RAKR + A)!
        let wt_seq = "RARRAAAAAAAARAKAAAAANAAAA";
        let landscape =
            build_synthetic_landscape(wt_seq, &[], &[], &[], &[], None, vec![None; wt_seq.len()]);
        // Force pos 16 (A->R => R-A-K-R-A at 13..=16) and pos 23 (A->S => N-A-S-A at 21..=23)
        // and pos 8 (A->C => free Cys).
        let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(wt_seq));
        req.allowed_aas = Some("8=C;16=R;23=S");
        req.min_mutations = 3;
        req.max_mutations = 3;
        req.top_k = 1;
        req.strategy = OptimizeStrategyKind::Beam;

        // 1. Secreted + Mammalian -> both N-glyc (21..=23) and new Furin (13..=16) + FreeCys (8)
        req.intent = ConstructCompartmentIntent::Secreted;
        req.host = Some(ExpressionHost::Mammalian);
        let val = validate_request_pre_landscape(&req).expect("val");
        let resp_mam = PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val, None)
            .expect("opt");
        let dev_mam = resp_mam.candidates[0].developability.as_ref().expect("dev");
        assert_eq!(dev_mam.introduced_free_cys_count, 1);
        assert_eq!(dev_mam.introduced_free_cys_positions, vec![8]);
        assert!(dev_mam.introduced_liabilities.iter().any(|l| {
            l.kind == IntroducedLiabilityKind::NGlycosylation
                && l.pos_1based == 21
                && l.span_end_1based == 23
        }));
        assert!(dev_mam.introduced_liabilities.iter().any(|l| {
            l.kind == IntroducedLiabilityKind::ProteaseSite
                && l.label.contains("Furin")
                && l.pos_1based == 13
                && l.span_end_1based == 16
        }));
        // Pre-existing WT Furin at 1..=4 must NOT be reported as introduced!
        assert!(
            !dev_mam
                .introduced_liabilities
                .iter()
                .any(|l| l.pos_1based == 1)
        );

        // 2. Secreted + E. coli -> BOTH N-glyc AND Furin suppressed!
        req.host = Some(ExpressionHost::EColi);
        let resp_ecoli =
            PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val, None)
                .expect("opt");
        let dev_ecoli = resp_ecoli.candidates[0]
            .developability
            .as_ref()
            .expect("dev");
        assert!(
            !dev_ecoli
                .introduced_liabilities
                .iter()
                .any(|l| l.kind == IntroducedLiabilityKind::NGlycosylation)
        );
        assert!(
            !dev_ecoli
                .introduced_liabilities
                .iter()
                .any(|l| l.label.contains("Furin"))
        );

        // 3. Cytosolic + Mammalian -> BOTH N-glyc AND Furin suppressed!
        req.intent = ConstructCompartmentIntent::Cytosolic;
        req.host = Some(ExpressionHost::Mammalian);
        let resp_cyto = PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val, None)
            .expect("opt");
        let dev_cyto = resp_cyto.candidates[0]
            .developability
            .as_ref()
            .expect("dev");
        assert!(!dev_cyto.introduced_liabilities.iter().any(|l| l.kind
            == IntroducedLiabilityKind::NGlycosylation
            || l.label.contains("Furin")));
    }

    #[test]
    fn test_single_pass_standalone_pdb_determinism_and_3d_surface_projection() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = load_synthetic_model(dir.path());
        let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        let pdb = helical_pdb_text(seq, 'A');
        let ctx = VepDriverContext::<LocalMmapStorage>::standalone(model.as_ref(), None);
        let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::InlineStructure {
            text: &pdb,
            chain: Some("A"),
        });
        req.min_mutations = 1;
        req.max_mutations = 3;
        req.top_k = 4;
        req.seed = 42;

        let r1 = PvvepOptimizeService::optimize(&ctx, &req).expect("opt 1");
        let r2 = PvvepOptimizeService::optimize(&ctx, &req).expect("opt 2");
        assert_eq!(
            r1, r2,
            "same seed must yield deterministic identical output"
        );
        assert_eq!(r1.score_unit, VEP_SCORE_UNIT_CALIBRATED_NATS);
        assert_eq!(r1.regime, VepLandscapeRegime::Struct3dOnly);
        assert!(!r1.candidates.is_empty());
        for cand in &r1.candidates {
            assert_eq!(cand.mutated_sequence.len(), seq.len());
            assert_eq!(cand.mutations.len(), usize::from(cand.hamming_from_wt));
            let dev = cand.developability.as_ref().expect("developability");
            assert!(dev.has_3d_surface);
            assert!(dev.surface_note.is_some());
        }
    }

    fn build_synthetic_surface_p3d_with_core_plddt(
        atoms_len: usize,
        core_plddt: u8,
    ) -> Arc<PrecomputedCluster3d> {
        let mut atoms0 = Vec::with_capacity(atoms_len);
        for i in 0..atoms_len {
            let fi = i as f32;
            let theta = fi * 1.1;
            let r = 4.5 + (i % 3) as f32 * 0.5;
            let ca = [r * theta.cos(), r * theta.sin(), (i as f32) * 0.45];
            atoms0.push(BackboneResidueAtoms {
                n: [ca[0] - 0.8, ca[1] - 0.4, ca[2] - 0.4],
                ca,
                c: [ca[0] + 0.8, ca[1] + 0.4, ca[2] + 0.4],
                o: [ca[0] + 1.2, ca[1] + 0.9, ca[2] + 0.5],
                cb: [ca[0] + 0.4, ca[1] - 0.9, ca[2] + 0.2],
            });
        }
        let template_res = vec![Residue::A; atoms_len];
        let mut plddt = vec![core_plddt; atoms_len];
        for q in &mut plddt[18..atoms_len] {
            *q = 35; // disordered low-pLDDT tail -> sap_globular_flags[atom] == false
        }
        let mut state0 =
            AnchoredTorsionFrame::from_cartesian_with_gaps(&template_res, &atoms0, None, &[])
                .expect("state0");
        state0.quality_q = plddt;
        let resolved_3d = ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::InlineStructure,
            structure_source: Some(StructureSource::AfdbSwissProt),
            license: None,
            chain_residues: template_res.clone(),
            ensemble: StoredEnsemble3D {
                state0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: None,
            full_chain_len: Some(u16::try_from(atoms_len).expect("atoms_len fits u16")),
            termini: SequenceTermini::default(),
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(80),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("AF_TEST".to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
            ligand_contacts: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        };
        Arc::new(PrecomputedCluster3d::new(template_res, resolved_3d, atoms0))
    }

    fn build_synthetic_surface_p3d(atoms_len: usize) -> Arc<PrecomputedCluster3d> {
        build_synthetic_surface_p3d_with_core_plddt(atoms_len, 92)
    }

    fn single_mut_candidate(pos0: u16, wt: Residue, mut_aa: Residue) -> OptimizedConstruct {
        OptimizedConstruct {
            mutations: vec![pvault_core::biophysics::pvvep::SiteMutation {
                pos: pos0,
                wt: wt.as_u8(),
                mut_aa: mut_aa.as_u8(),
            }],
            total_delta_e: 1.0,
            additive_delta_e: 1.0,
            epistatic_delta_e: 0.0,
            hamming_from_wt: 1,
        }
    }

    #[test]
    fn test_3d_surface_low_plddt_and_homolog_projection_monotonicity() {
        let atoms_len = 24usize;
        let p3d = build_synthetic_surface_p3d(atoms_len);
        // Construct length 28: 0..4 unmapped (None), 4..28 -> atoms 0..24
        let wt_seq = "DDDDKKKKKKKKKKKKKKKKKKKKKKKK";
        let mut ref_to_atom = vec![None; 4];
        ref_to_atom.extend((0..atoms_len).map(Some));
        let landscape =
            build_synthetic_landscape(wt_seq, &[], &[], &[], &[], Some(p3d), ref_to_atom);
        let baseline = build_developability_baseline(
            &landscape,
            ConstructCompartmentIntent::Cytosolic,
            None,
            None,
        );
        let s3d = baseline.surface_3d.as_ref().expect("3d baseline");
        assert!(!s3d.profile.sap_globular_flags[20]);

        // Mutating pos0=24 (mapped to low-pLDDT atom 20) from K -> W must NOT increment exposed_hydrophobic_gain_count!
        let sum_low =
            evaluate_candidate_surface_3d(s3d, &single_mut_candidate(24, Residue::K, Residue::W));
        assert_eq!(sum_low.exposed_hydrophobic_gain_count, 0);

        // Mutating unmapped pos0=0 must report unmapped in surface_note and 0 exposed/buried.
        let sum_unmapped =
            evaluate_candidate_surface_3d(s3d, &single_mut_candidate(0, Residue::D, Residue::W));
        assert_eq!(sum_unmapped.exposed_mutations_count, 0);
        assert_eq!(sum_unmapped.buried_mutations_count, 0);
        assert!(sum_unmapped.surface_note.contains("0/1"));

        // Monotonicity on a globular exposed atom: K -> W (+1 gain), K -> D (0 gain).
        if let Some(glob_atom) = (0..18).find(|&a| {
            s3d.profile.sap_globular_flags[a]
                && ResidueBurialClass::from_hse_up(u16::from(s3d.profile.hse_up[a]))
                    == ResidueBurialClass::Surface
        }) {
            let pos0 = u16::try_from(glob_atom + 4).expect("pos0 fits u16");
            assert_eq!(
                evaluate_candidate_surface_3d(
                    s3d,
                    &single_mut_candidate(pos0, Residue::K, Residue::W)
                )
                .exposed_hydrophobic_gain_count,
                1
            );
            assert_eq!(
                evaluate_candidate_surface_3d(
                    s3d,
                    &single_mut_candidate(pos0, Residue::K, Residue::D)
                )
                .exposed_hydrophobic_gain_count,
                0
            );
        }
    }

    #[test]
    fn lane_b_gxsxg_uncorroborated_does_not_auto_lock_catalytic_active_site() {
        // K+ channel cytosolic tail with incidental `GVSGG` (`G-x-S-x-G`) must NOT auto-lock.
        let seq: Vec<Residue> = "MDEQSTGNEQSTGVSGGKLMNPQSTVWYACDEFGHIKLMN"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let locks = crate::vep_landscape::extract_functional_site_locks(&seq, None, None, None);
        assert!(
            locks.locked_sites.is_empty(),
            "uncorroborated 5-mer GVSGG must not auto-lock catalytic_active_site: {:?}",
            locks.locked_sites
        );
    }

    #[test]
    fn lane_b_optimizer_sp_unaligned_low_plddt_locks_and_orphan_guards() {
        // 1. Secreted SP auto-lock under AutoLockFunctional (ON for Secreted, OFF for NoAutoLock / Cytosolic).
        //    Canonical lysozyme SP (1..=18 `MRSLLILVLCFLPLAALG`) + mature core.
        let sp_seq = "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAA";
        let sp_land =
            build_synthetic_landscape(sp_seq, &[], &[], &[], &[], None, vec![None; sp_seq.len()]);
        let mut req_sec =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(sp_seq));
        req_sec.intent = ConstructCompartmentIntent::Secreted;
        req_sec.max_mutations = 2;
        let val_sec = validate_request_pre_landscape(&req_sec).expect("val");
        let sp_end_sec = detect_optimizer_sp_cleavage_end_with_modalities(
            &sp_land.wt_residues,
            req_sec.intent,
            None,
            &PvTopoWtSpModalities::default(),
        );
        let resp_sec =
            PvvepOptimizeService::optimize_from_landscape(&sp_land, &req_sec, &val_sec, sp_end_sec)
                .expect("sec opt");
        assert!(
            resp_sec.functional_locks.iter().any(|l| {
                l.contains_pos1(1) && l.reasons.contains(&FunctionalLockReason::SignalPeptide)
            }),
            "Secreted intent must auto-lock SP prefix under auto_lock_functional"
        );
        assert_eq!(
            resp_sec
                .functional_locks
                .iter()
                .map(FunctionalLockSpanDto::residue_count)
                .sum::<usize>(),
            resp_sec.total_locked_sites
        );
        for cand in &resp_sec.candidates {
            assert!(
                cand.mutations.iter().all(|m| m.pos_1based > 18),
                "Secreted auto-lock must protect SP 1..=18: {:?}",
                cand.mutations
            );
        }

        // Override with UserOnly -> SP sites become mutable, while mature developability span
        // still tracks the cleaved secreted polypeptide (`19..=50`).
        req_sec.lock_policy = FunctionalLockPolicy::UserOnly;
        let resp_no_lock =
            PvvepOptimizeService::optimize_from_landscape(&sp_land, &req_sec, &val_sec, sp_end_sec)
                .expect("no-lock opt");
        assert!(
            !resp_no_lock
                .functional_locks
                .iter()
                .any(|l| l.reasons.contains(&FunctionalLockReason::SignalPeptide))
        );
        assert!(resp_no_lock.lock_coverage_note.is_none());

        // 2. Unaligned tail (`beta_evo == 0.0`) locks ONLY when MSA-covered sites exist elsewhere;
        //    orphan / `3d_only` (`all beta_evo == 0.0`) must NOT lock 100% of sites.
        let seq20 = "ACDEFGHIKLMNPQRSTVWY";
        let mut partial_evo =
            build_synthetic_landscape(seq20, &[], &[], &[], &[], None, vec![None; 20]);
        for slot in partial_evo.fused.beta_evo.iter_mut().take(14) {
            *slot = 1.0;
        }
        // Positions 15..=20 have beta_evo == 0.0 -> must lock as UnalignedSegment.
        let req20 = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq20));
        let val20 = validate_request_pre_landscape(&req20).expect("val20");
        let resp_unaligned =
            PvvepOptimizeService::optimize_from_landscape(&partial_evo, &req20, &val20, None)
                .expect("unaligned opt");
        assert_eq!(resp_unaligned.total_locked_sites, 6);
        assert_eq!(resp_unaligned.functional_locks.len(), 1);
        assert_eq!(resp_unaligned.functional_locks[0].start, 15);
        assert_eq!(resp_unaligned.functional_locks[0].end, 20);
        assert!(resp_unaligned.functional_locks[0].wt_aa.is_none());
        assert!(resp_unaligned.functional_locks.iter().all(|l| {
            l.start >= 15 && l.reasons.contains(&FunctionalLockReason::UnalignedSegment)
        }));
        assert!(resp_unaligned.lock_coverage_note.is_some());

        // Pure 3d_only (`all beta_evo == 0.0`): 0 UnalignedSegment locks!
        let orphan_land =
            build_synthetic_landscape(seq20, &[], &[], &[], &[], None, vec![None; 20]);
        let resp_orphan =
            PvvepOptimizeService::optimize_from_landscape(&orphan_land, &req20, &val20, None)
                .expect("orphan opt");
        assert_eq!(resp_orphan.total_locked_sites, 0);
        assert!(resp_orphan.functional_locks.is_empty());
    }

    #[test]
    fn lane_b_optimizer_low_plddt_tail_sentinel_and_internal_gap_guards() {
        // 1. Low-pLDDT (< 50) terminal tail locks strictly when calibrated folded core (70..=100)
        //    exists; UNANNOTATED_PLDDT_SENTINEL (255) must NOT count as folded!
        let p3d = build_synthetic_surface_p3d(24);
        let wt24 = "KKKKKKKKKKKKKKKKKKKKKKKK";
        let ref_to_atom: Vec<Option<usize>> = (0..24).map(Some).collect();
        let land_plddt =
            build_synthetic_landscape(wt24, &[], &[], &[], &[], Some(p3d), ref_to_atom.clone());
        let req24 = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(wt24));
        let val24 = validate_request_pre_landscape(&req24).expect("val24");
        let resp_plddt =
            PvvepOptimizeService::optimize_from_landscape(&land_plddt, &req24, &val24, None)
                .expect("plddt opt");
        // Atoms 18..24 have pLDDT=35 in build_synthetic_surface_p3d -> C-terminal tail 19..=24 locked!
        assert_eq!(resp_plddt.total_locked_sites, 6);
        assert_eq!(resp_plddt.functional_locks.len(), 1);
        assert_eq!(resp_plddt.functional_locks[0].start, 19);
        assert_eq!(resp_plddt.functional_locks[0].end, 24);
        assert!(resp_plddt.functional_locks[0].wt_aa.is_none());
        assert!(resp_plddt.functional_locks.iter().all(|l| {
            l.start >= 19
                && l.reasons
                    .contains(&FunctionalLockReason::LowPlddtDisorderedTail)
        }));
        assert!(
            resp_plddt
                .lock_coverage_note
                .as_deref()
                .is_some_and(|n| n.contains("predicted structure only"))
        );

        // Sentinel-255 guard: all 255 + low-pLDDT tail without calibrated 70..=100 core -> 0 tail locks.
        let p3d_unannot = build_synthetic_surface_p3d_with_core_plddt(24, 255);
        let land_unannot =
            build_synthetic_landscape(wt24, &[], &[], &[], &[], Some(p3d_unannot), ref_to_atom);
        let resp_unannot =
            PvvepOptimizeService::optimize_from_landscape(&land_unannot, &req24, &val24, None)
                .expect("unannot opt");
        assert_eq!(
            resp_unannot.total_locked_sites, 0,
            "UNANNOTATED_PLDDT_SENTINEL (255) must not trigger low-pLDDT tail auto-locking"
        );

        // 4. Internal unmapped gap guard & partial-template mapped-core guard (`INV-B4` R1 fix):
        //    Layout: [0..2 unmapped overhang][2..5 low-pLDDT atoms 18..21][5..8 internal unmapped gap][8..14 folded atoms 0..6]
        //    Only overhang (0..2) + low-pLDDT N-tail (2..5) lock; internal unmapped gap (5..8) MUST stay mutable!
        let p3d_gap = build_synthetic_surface_p3d(24);
        let wt14 = "KKKKKKKKKKKKKK";
        let gap_map = vec![
            None,
            None,
            Some(18),
            Some(19),
            Some(20),
            None,
            None,
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
        ];
        let land_gap = build_synthetic_landscape(wt14, &[], &[], &[], &[], Some(p3d_gap), gap_map);
        let mask_gap =
            collect_low_plddt_disordered_tail_mask(&land_gap).expect("N-tail mask present");
        assert_eq!(
            mask_gap,
            vec![
                true, true, true, true, true, false, false, false, false, false, false, false,
                false, false
            ],
            "only leading overhang + low-pLDDT N-tail may lock; internal unmapped gap must remain mutable"
        );

        // Partial template where mapped atoms are ONLY low-pLDDT (18..21) and remaining query is
        // unmapped (folded template atoms 0..18 are NOT mapped onto query) -> must return None (no 100% lockout).
        let p3d_partial = build_synthetic_surface_p3d(24);
        let partial_map = vec![
            Some(18),
            Some(19),
            Some(20),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ];
        let land_partial =
            build_synthetic_landscape(wt14, &[], &[], &[], &[], Some(p3d_partial), partial_map);
        assert!(
            collect_low_plddt_disordered_tail_mask(&land_partial).is_none(),
            "partial template with no mapped folded core must never lock 100% of construct"
        );
    }

    #[test]
    fn lane_b_optimizer_diversity_floor_warnings_and_user_lock_transparency() {
        let seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
        let landscape =
            build_synthetic_landscape(seq, &[], &[], &[], &[], None, vec![None; seq.len()]);

        // 1. Diversity floor at max_mutations >= 4 with default min_pairwise_hamming == 1:
        //    all returned top-K candidates must have pairwise Hamming >= 2 and monotonic total_delta_e.
        let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
        req.min_mutations = 4;
        req.max_mutations = 5;
        req.top_k = 5;
        req.lock_sites = Some("1-2");
        req.allowed_aas = Some("3=D"); // WT-only allowed_aas -> must appear in functional_locks as UserLocked!
        let val = validate_request_pre_landscape(&req).expect("val");
        let resp = PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val, None)
            .expect("opt");
        assert_eq!(resp.total_locked_sites, 3);
        assert_eq!(resp.functional_locks.len(), 1);
        assert_eq!(resp.functional_locks[0].start, 1);
        assert_eq!(resp.functional_locks[0].end, 3);
        assert!(resp.functional_locks.iter().all(|l| {
            l.start >= 1 && l.end <= 3 && l.reasons.contains(&FunctionalLockReason::UserLocked)
        }));
        assert_eq!(resp.candidates.len(), 5);
        for w in resp.candidates.windows(2) {
            assert!(
                w[0].total_delta_e >= w[1].total_delta_e,
                "candidate ranks must be monotonically non-increasing in pure total_delta_e"
            );
        }
        for i in 0..resp.candidates.len() {
            for j in (i + 1)..resp.candidates.len() {
                let muts_i: BTreeSet<(u16, &str)> = resp.candidates[i]
                    .mutations
                    .iter()
                    .map(|m| (m.pos_1based, m.mut_aa.as_str()))
                    .collect();
                let muts_j: BTreeSet<(u16, &str)> = resp.candidates[j]
                    .mutations
                    .iter()
                    .map(|m| (m.pos_1based, m.mut_aa.as_str()))
                    .collect();
                let sym_diff = muts_i.symmetric_difference(&muts_j).count();
                assert!(
                    sym_diff >= 2,
                    "max_mutations >= 4 must enforce pairwise Hamming >= 2: {:?} vs {:?}",
                    resp.candidates[i].mutation_summary,
                    resp.candidates[j].mutation_summary
                );
            }
        }

        // 2. Developability warnings: exposed hydrophobic gain warns on Cytosolic/Secreted, NOT Membrane;
        //    pI in 7.4 ± 0.5 warns; negative solubility_delta on low-solubility WT (< 0.35) warns.
        let low_sol_wt =
            "MRRFFWWYYLLIIHHCCNNQQPPTTSSGGAAVMRRFFWWYYLLIIHHCCNNQQPPTTSSGGAAV".repeat(8);
        let low_land = build_synthetic_landscape(
            &low_sol_wt,
            &[],
            &[],
            &[],
            &[],
            None,
            vec![None; low_sol_wt.len()],
        );
        let base_cyto = build_developability_baseline(
            &low_land,
            ConstructCompartmentIntent::Cytosolic,
            None,
            None,
        );
        assert!(
            base_cyto.solubility_wt < PROTEIN_SOL_LOW_THRESHOLD,
            "expected low-solubility WT (< {PROTEIN_SOL_LOW_THRESHOLD}), got {}",
            base_cyto.solubility_wt
        );
        let base_mem = build_developability_baseline(
            &low_land,
            ConstructCompartmentIntent::Membrane,
            None,
            None,
        );
        let w_cyto = build_developability_warnings(&base_cyto, 7.35, -0.02, Some(2));
        assert!(
            w_cyto
                .iter()
                .any(|w| w.contains("exposed hydrophobic gain"))
        );
        assert!(
            w_cyto
                .iter()
                .any(|w| w.contains("isoelectric precipitation zone"))
        );
        assert!(
            w_cyto
                .iter()
                .any(|w| w.contains("Negative solubility delta"))
        );
        let w_mem = build_developability_warnings(&base_mem, 5.5, 0.01, Some(2));
        assert!(
            w_mem.is_empty(),
            "Membrane intent with safe pI and positive solubility delta must not emit exposed hydrophobic warning: {w_mem:?}"
        );
    }

    fn build_synthetic_tower_output(
        l: usize,
        h_i: Vec<[f32; NUM_AA_CHANNELS]>,
    ) -> Pvvep07TowerOutput {
        Pvvep07TowerOutput {
            seq_len: l,
            k_neighbors: 0,
            h_i,
            j_ij: Vec::new(),
            hopfield: None,
            indel_hmm_logits: vec![[0.0; 4]; l],
            ins_aa_logits: vec![[0.0; NUM_AA_CHANNELS]; l],
            graph: DualGraphTensors {
                seq_len: l,
                k_neighbors: 0,
                nbr_idx: Vec::new(),
                edge_mask: Vec::new(),
                has_3d_edge: Vec::new(),
                rev_edge_slot: Vec::new(),
                apc_mi_val: Vec::new(),
            },
        }
    }

    fn build_synthetic_dual_or_single_tower_landscape(
        seq: &str,
        include_3d: bool,
        include_evo: bool,
        s3d_h_i: Vec<[f32; NUM_AA_CHANNELS]>,
        evo_h_i: Vec<[f32; NUM_AA_CHANNELS]>,
    ) -> VepLandscapeResult {
        let wt_residues: Vec<Residue> = seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical residue"))
            .collect();
        let wt_aa: Vec<u8> = wt_residues.iter().map(|r| r.as_u8()).collect();
        let l = wt_aa.len();
        let coords = vec![0.0_f32; l * 12];
        let cmask = vec![true; l];
        let evo_has_col = vec![true; l];
        let s3d_in = PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &cmask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: None,
            modality: PvvepStructureModality::Experimental,
            resolution_hundredths: 200,
        };
        let evo_in = pvault_core::biophysics::pvvep::Pvvep07EvoMsaInput {
            shell_profiles_u8: [None; 5],
            shell_log1p_neff: [0.0; 5],
            tier_neff: 100.0,
            tier_scalars: None,
            has_msa_col: &evo_has_col,
            tkf91_indel_f16: None,
            evo_clade_jump_u8: None,
            evo_clade_depth_u8: None,
            boltz_loo_b4_f16: None,
            boltz_loo_b16_f16: None,
            e_ind_wtfree_f16: None,
            apc_mi: None,
            gauss_dca: None,
            gauss_dca_j_pairs: None,
            has_gauss_dca: false,
            prod_gemme_delta_e: None,
        };
        let p_in = Pvvep07ProteinInput {
            seq_len: l,
            crop_start: 0,
            orig_len: l,
            struct_3d: include_3d.then_some(s3d_in),
            struct_3d_extra: None,
            evo_msa: include_evo.then_some(evo_in),
            regime_override: None,
        };
        let fcfg = Pvvep08FusionConfig {
            ensemble_mode: PvvepEnsembleMode::MeanPottsParameters,
            fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
            indel_phys_mode: Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
            indel_reg_policy: IndelRegisterPolicy::default(),
            rms_eps: 1.0e-6,
            rms_min_scale: 1.0e-3,
            fusion_indel_phys3d_alpha: 1.0,
            s3d_potts_temp: 1.0,
            evo_potts_temp: 1.0,
        };
        let mut fused = fuse_pvvep08_towers(
            include_3d.then(|| build_synthetic_tower_output(l, s3d_h_i)),
            include_evo.then(|| build_synthetic_tower_output(l, evo_h_i)),
            &wt_aa,
            &p_in,
            fcfg,
        )
        .expect("fuse_pvvep08_towers");
        let w = if include_3d && include_evo { 0.5 } else { 1.0 };
        fused.alpha_3d = vec![if include_3d { w } else { 0.0 }; l];
        fused.beta_evo = vec![if include_evo { w } else { 0.0 }; l];
        fused.cached_wt_aa.clear();

        let mut base = build_synthetic_landscape(seq, &[], &[], &[], &[], None, vec![None; l]);
        base.target_label = "dual_tower_test".to_owned();
        base.regime = match (include_3d, include_evo) {
            (true, true) => VepLandscapeRegime::Dual3dEvo,
            (true, false) => VepLandscapeRegime::Struct3dOnly,
            (false, true) => VepLandscapeRegime::EvoOnly,
            (false, false) => unreachable!(),
        };
        base.neff = if include_evo { 100.0 } else { 0.0 };
        base.fused = Box::new(fused);
        base.struct3d_col_covered = if include_3d {
            vec![true; l]
        } else {
            Vec::new()
        };
        base.msa_col_covered = if include_evo {
            vec![true; l]
        } else {
            Vec::new()
        };
        base
    }

    #[test]
    fn lane_d_q8iwf2_sp_locking_and_vault_msa_pvtopo_plumbing() {
        use pvault_core::types::TopologyMode;
        use pvault_storage::reader::VaultReader;
        use pvault_storage::writer::VaultWriter;

        // Real Q8IWF2 (ERFAD / FOXRED2_HUMAN) 60-aa N-terminus with cleaved SP 1..=26 (A-L-S | V).
        let q8_seq = "MGLSAAAPLWGPPGLLLAIALHPALSVPPRRDYCVLGAGPAGLQMAYFLQRAGRDYAVFE";
        let q8_res: Vec<Residue> = q8_seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();

        // 1. Verify vault-backed PVTOPO SP context extracts real 22-ch Ekeberg MSA features from
        //    the target cluster (not 1D single-seq) and stays consistent with `modalities` helper.
        let dir = tempfile::tempdir().expect("tempdir");
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID Q8Fam\n#=GF AC PF99002.1\n\
             Q8IWF2/1-60 {q8_seq}\n\
             Q8_ORTH1/1-60 MGLSAAAPLWGPPGLLLAIALHPALSVPPRRDYCVIGAGPAGLQVAYFLQRAGRDYAVFD\n\
             Q8_ORTH2/1-60 MGLSAAAPLWGPPGLLLAIALHPALSVPPRRDYSVVGAGPAGLQLAYFLQRAGREYATFA\n//\n"
        );
        let vpath = dir.path().join("q8.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        pvault_test_utils::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
            writer.add_cluster(c)
        })
        .expect("parse sto");
        writer.finish(&vpath).expect("finish vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vpath).expect("open")).expect("reader"),
        );
        let sid = reader
            .metadata()
            .lookup_accession("Q8IWF2/1-60")
            .expect("lookup Q8IWF2");
        let cid = reader.index_view().cluster_id_for_seq(sid);
        let msa_feats = pvault_query::service::extract_pvtopo_msa_features(
            reader.as_ref(),
            &q8_res,
            cid,
            Some(sid),
            pvault_query::service::PvTopoPrecomputedHits::Unsearched,
            None,
        );
        assert!(
            msa_feats.has_any_msa_col(),
            "3-member vault cluster must populate 22-ch Ekeberg MSA columns for PVTOPO01"
        );
        let topo_buf =
            pvault_core::biophysics::pvtopo::build_synthetic_pvtopo05_buf(1, 32, 1, &[1], [1.0; 4])
                .expect("synthetic pvtopo");
        let topo_path = dir.path().join("tiny.pvtopo");
        std::fs::write(&topo_path, topo_buf.as_bytes()).expect("write topo");
        let topo_model = MappedPvTopoModel::open(&topo_path).expect("open topo");
        let vault_ctx = VaultPvTopoSpContext {
            reader: reader.as_ref(),
            structure_vault: None,
            tax_view: None,
            primary_cluster_id: cid,
            exact_seq_id: Some(sid),
            universe_mask: None,
            primary_3d: None,
        };
        let via_vault = detect_wt_sp_end_with_pvtopo_in_vault(&topo_model, &q8_res, &vault_ctx);
        let via_modalities = detect_wt_sp_end_with_pvtopo_modalities(
            &topo_model,
            &q8_res,
            &PvTopoWtSpModalities {
                msa: Some(&msa_feats),
                afdb_3d: None,
                lineage_tax6: pvault_core::biophysics::pvtopo::LineageTax6::Unknown,
            },
        );
        assert_eq!(
            via_vault, via_modalities,
            "vault SP detector must match explicit MSA-backed modality call identically"
        );
    }

    #[test]
    fn lane_d_q8iwf2_secreted_auto_locks_full_sp_1_to_26() {
        // Real Q8IWF2 (ERFAD / FOXRED2_HUMAN) 60-aa N-terminus with cleaved SP 1..=26 (A-L-S | V).
        let q8_seq = "MGLSAAAPLWGPPGLLLAIALHPALSVPPRRDYCVLGAGPAGLQMAYFLQRAGRDYAVFE";
        // When MSA-backed PVTOPO01 resolves Q8IWF2 SP 1..=26, `optimize_construct(intent=Secreted)`
        // MUST lock ALL residues 1..=26 with `FunctionalLockReason::SignalPeptide` and NEVER
        // mutate inside 1..=26 (even when SP sites carry huge synthetic stabilizing rewards!).
        let mut q8_land =
            build_synthetic_landscape(q8_seq, &[], &[], &[], &[], None, vec![None; q8_seq.len()]);
        if let Some(s3d) = q8_land.fused.struct3d.as_mut() {
            for pos0 in 0..26 {
                let wt_idx = usize::from(q8_land.wt_aa[pos0]);
                for (a, slot) in s3d.h_i[pos0].iter_mut().enumerate().take(NUM_AA_CHANNELS) {
                    if a != wt_idx {
                        *slot = 80.0;
                    }
                }
            }
        }
        let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(q8_seq));
        req.intent = ConstructCompartmentIntent::Secreted;
        req.min_mutations = 1;
        req.max_mutations = 2;
        req.top_k = 5;
        let val = validate_request_pre_landscape(&req).expect("validate");
        let resp = PvvepOptimizeService::optimize_from_landscape(&q8_land, &req, &val, Some(26))
            .expect("optimize Q8IWF2");
        for pos1 in 1..=26u16 {
            assert!(
                resp.functional_locks.iter().any(|l| {
                    l.contains_pos1(pos1)
                        && l.reasons.contains(&FunctionalLockReason::SignalPeptide)
                }),
                "Q8IWF2 SP position {pos1} must be auto-locked as SignalPeptide"
            );
        }
        assert!(!resp.candidates.is_empty());
        for cand in &resp.candidates {
            assert!(
                cand.mutations.iter().all(|m| m.pos_1based > 26),
                "optimize_construct(intent=Secreted) must never mutate inside Q8IWF2 SP 1..=26: {:?}",
                cand.mutations
            );
        }
    }

    #[test]
    fn lane_d_secreted_mature_developability_and_3d_sp_excision_invariance() {
        // Real Q8IWF2 60-aa N-terminus: hydrophobic SP 1..=26 vs charged mature 27..=60.
        let q8_seq = "MGLSAAAPLWGPPGLLLAIALHPALSVPPRRDYCVLGAGPAGLQMAYFLQRAGRDYAVFE";
        let q8_res: Vec<Residue> = q8_seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let full_comp = AaComposition::from_residues(&q8_res);
        let mature_comp = AaComposition::from_residues(&q8_res[26..]);
        assert!(
            (full_comp.gravy() - mature_comp.gravy()).abs() > 0.2,
            "fixture SP must materially shift GRAVY between preprotein and mature chain"
        );

        let land =
            build_synthetic_landscape(q8_seq, &[], &[], &[], &[], None, vec![None; q8_seq.len()]);

        // 1. Secreted intent with cleaved SP 1..=26 computes developability on mature 27..=60,
        //    reports developability_span = 27..=60, and preserves 1-based full-length liability coords.
        let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(q8_seq));
        req.intent = ConstructCompartmentIntent::Secreted;
        req.host = Some(ExpressionHost::Mammalian);
        // Force pos 40 (G->N? Wait: pos 40 in q8_seq is 'P', pos 39 is 'G', pos 41 is 'A' ->
        // force pos 40 to 'N' and pos 41 to 'G' => introduces Deamidation (NG) at 40..=41!).
        req.allowed_aas = Some("40=N;41=G");
        req.min_mutations = 2;
        req.max_mutations = 2;
        req.top_k = 1;
        req.strategy = OptimizeStrategyKind::Beam;
        let val = validate_request_pre_landscape(&req).expect("val");
        let resp = PvvepOptimizeService::optimize_from_landscape(&land, &req, &val, Some(26))
            .expect("opt secreted");
        assert_eq!(
            resp.developability_span,
            ConstructSpan1::from_raw_1based(27, 60)
        );
        let dev = resp.candidates[0].developability.as_ref().expect("dev");
        assert!(
            (dev.pi_wt - clean_finite_f32(mature_comp.isoelectric_point())).abs() < 1e-4,
            "pi_wt ({}) must match mature 27..=60 ({})",
            dev.pi_wt,
            mature_comp.isoelectric_point()
        );
        assert!(
            (dev.gravy_wt - clean_finite_f32(mature_comp.gravy())).abs() < 1e-4,
            "gravy_wt ({}) must match mature 27..=60 ({})",
            dev.gravy_wt,
            mature_comp.gravy()
        );
        assert!(
            (dev.solubility_wt - clean_finite_f32(mature_comp.protein_sol_scaled_solubility()))
                .abs()
                < 1e-4
        );
        assert!(
            (dev.net_charge_ph74_wt - clean_finite_f32(mature_comp.net_charge_ph74())).abs() < 1e-4
        );
        assert!(
            dev.introduced_liabilities.iter().any(|l| {
                l.kind == IntroducedLiabilityKind::Deamidation
                    && l.pos_1based == 40
                    && l.span_end_1based == 41
            }),
            "mature liability span must stay in full-length 1-based coords [40..=41]: {:?}",
            dev.introduced_liabilities
        );

        // 2. Under UserOnly (auto_lock=false), mutating inside the cleaved SP (pos 10 -> C) must
        //    NOT increment mature FreeCys count or alter mature pI/GRAVY/solubility.
        let mut req_sp_mut =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(q8_seq));
        req_sp_mut.intent = ConstructCompartmentIntent::Secreted;
        req_sp_mut.lock_policy = FunctionalLockPolicy::UserOnly;
        req_sp_mut.allowed_aas = Some("10=C");
        req_sp_mut.min_mutations = 1;
        req_sp_mut.max_mutations = 1;
        req_sp_mut.top_k = 1;
        req_sp_mut.strategy = OptimizeStrategyKind::Beam;
        let val_sp_mut = validate_request_pre_landscape(&req_sp_mut).expect("val");
        let resp_sp_mut = PvvepOptimizeService::optimize_from_landscape(
            &land,
            &req_sp_mut,
            &val_sp_mut,
            Some(26),
        )
        .expect("opt sp mut");
        let dev_sp_mut = resp_sp_mut.candidates[0]
            .developability
            .as_ref()
            .expect("dev");
        assert_eq!(dev_sp_mut.introduced_free_cys_count, 0);
        assert_eq!(dev_sp_mut.pi_delta, 0.0);
        assert_eq!(dev_sp_mut.gravy_delta, 0.0);
        assert_eq!(dev_sp_mut.solubility_delta, 0.0);
    }

    fn build_q8_p3d_with_sp_offset(
        q8_res: &[Residue],
        sp_x_shift: f32,
    ) -> Arc<PrecomputedCluster3d> {
        let mut atoms0 = Vec::with_capacity(60);
        for i in 0..60 {
            let (x, y, z) = if i < 26 {
                // Place hydrophobic SP atoms either far away (+120 Å) or packed against atom 30!
                let t = i as f32;
                (sp_x_shift + (t % 5.0) * 1.8, (t / 5.0) * 1.8, 30.0 * 1.5)
            } else {
                let angle = (i as f32) * (100.0_f32.to_radians());
                (2.3 * angle.cos(), 2.3 * angle.sin(), (i as f32) * 1.5)
            };
            atoms0.push(BackboneResidueAtoms {
                n: [x - 0.8, y - 0.4, z - 0.5],
                ca: [x, y, z],
                c: [x + 0.8, y + 0.4, z + 0.5],
                o: [x + 1.4, y + 1.0, z + 0.6],
                cb: [x + 0.3, y - 0.9, z + 0.2],
            });
        }
        let mut state0 = AnchoredTorsionFrame::from_cartesian_with_gaps(q8_res, &atoms0, None, &[])
            .expect("state0");
        state0.quality_q = vec![88u8; 60];
        let resolved_3d = ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::InlineStructure,
            structure_source: Some(StructureSource::AfdbSwissProt),
            license: None,
            chain_residues: q8_res.to_vec(),
            ensemble: StoredEnsemble3D {
                state0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: None,
            full_chain_len: Some(60),
            termini: SequenceTermini::default(),
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(85),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some("AF-Q8IWF2-F1".to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
            ligand_contacts: Vec::new(),
            disulfide_pairs: Vec::new(),
            interchain_disulfide_positions: Vec::new(),
        };
        Arc::new(PrecomputedCluster3d::new(
            q8_res.to_vec(),
            resolved_3d,
            atoms0,
        ))
    }

    #[test]
    fn lane_d_secreted_mature_3d_sp_excision_invariance() {
        let q8_seq = "MGLSAAAPLWGPPGLLLAIALHPALSVPPRRDYCVLGAGPAGLQMAYFLQRAGRDYAVFE";
        let q8_res: Vec<Residue> = q8_seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        // Mature 3D surface invariance (`HseSapInput::excised_atom_mask`):
        // Moving cleaved SP atoms (0..26) next to mature residue 30 must NOT alter mature
        // `hse_up[26..]` or `sap_scores[26..]` when `mature_start0 = 26`, whereas under
        // `mature_start0 = 0` (uncleaved) it changes mature atom 30's neighborhood!
        let ref_to_atom: Vec<Option<usize>> = (0..60).map(Some).collect();
        let land_far = build_synthetic_landscape(
            q8_seq,
            &[],
            &[],
            &[],
            &[],
            Some(build_q8_p3d_with_sp_offset(&q8_res, 120.0)),
            ref_to_atom.clone(),
        );
        let land_near = build_synthetic_landscape(
            q8_seq,
            &[],
            &[],
            &[],
            &[],
            Some(build_q8_p3d_with_sp_offset(&q8_res, 3.2)),
            ref_to_atom,
        );
        let s3d_far_mature =
            build_wt_surface_3d_baseline(&land_far, ConstructCompartmentIntent::Secreted, 26, 26)
                .expect("s3d far mature");
        let s3d_near_mature =
            build_wt_surface_3d_baseline(&land_near, ConstructCompartmentIntent::Secreted, 26, 26)
                .expect("s3d near mature");
        assert_eq!(
            s3d_far_mature.profile.hse_up[26..],
            s3d_near_mature.profile.hse_up[26..],
            "cleaved SP atoms must be excised from HseSapInput so mature hse_up is invariant"
        );
        assert_eq!(
            s3d_far_mature.profile.sap_scores[26..],
            s3d_near_mature.profile.sap_scores[26..],
            "cleaved SP atoms must be excised from HseSapInput so mature SAP is invariant"
        );
        // Negative control: without SP excision (mature_start0 = 0), nearby SP atoms DO shift HSE!
        let s3d_far_full =
            build_wt_surface_3d_baseline(&land_far, ConstructCompartmentIntent::Cytosolic, 0, 0)
                .expect("s3d far full");
        let s3d_near_full =
            build_wt_surface_3d_baseline(&land_near, ConstructCompartmentIntent::Cytosolic, 0, 0)
                .expect("s3d near full");
        assert_ne!(
            s3d_far_full.profile.hse_up[26..],
            s3d_near_full.profile.hse_up[26..],
            "control check: un-excised nearby SP atoms must shift hse_up"
        );
    }

    #[test]
    fn lane_d_dual_tower_visibility_objective_and_epistemic_guards() {
        let seq = "ACDEFGHIKLMNPQRSTVWY";
        let l = seq.len();
        let wt_aa: Vec<u8> = seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa").as_u8())
            .collect();
        let mut s3d_h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        let mut evo_h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        for i in 0..l {
            for a in 0..NUM_AA_CHANNELS {
                if a != usize::from(wt_aa[i]) {
                    s3d_h[i][a] = 1.2 + (a as f32) * 0.05;
                    evo_h[i][a] = 0.4 + (a as f32) * 0.03;
                }
            }
        }

        // 1. Dual3dEvo: both evo_delta_e and struct3d_delta_e populated in calibrated nats;
        //    total_delta_e is 100% invariant to DevelopabilityCheckMode (zero penalty weights).
        let dual_land = build_synthetic_dual_or_single_tower_landscape(
            seq,
            true,
            true,
            s3d_h.clone(),
            evo_h.clone(),
        );
        let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
        req.min_mutations = 1;
        req.max_mutations = 2;
        req.top_k = 3;
        req.strategy = OptimizeStrategyKind::Beam;
        let val = validate_request_pre_landscape(&req).expect("val");
        let resp_dev = PvvepOptimizeService::optimize_from_landscape(&dual_land, &req, &val, None)
            .expect("dual opt");
        assert_eq!(resp_dev.objective, OPTIMIZE_OBJECTIVE_PURE_PVVEP08_NATS);
        assert_eq!(
            resp_dev.developability_span,
            ConstructSpan1::from_raw_1based(1, 20)
        );

        let mut req_no_dev = req;
        req_no_dev.developability_mode = DevelopabilityCheckMode::Skipped;
        let resp_no_dev =
            PvvepOptimizeService::optimize_from_landscape(&dual_land, &req_no_dev, &val, None)
                .expect("dual opt no dev");
        assert!(resp_no_dev.developability_span.is_none());
        assert_eq!(resp_dev.candidates.len(), resp_no_dev.candidates.len());
        for (c_dev, c_no) in resp_dev
            .candidates
            .iter()
            .zip(resp_no_dev.candidates.iter())
        {
            assert_eq!(
                c_dev.total_delta_e, c_no.total_delta_e,
                "developability must carry zero weight in total_delta_e"
            );
            let evo = c_dev
                .evo_delta_e
                .expect("Dual3dEvo must expose evo_delta_e");
            let s3d = c_dev
                .struct3d_delta_e
                .expect("Dual3dEvo must expose struct3d_delta_e");
            assert!(evo.is_finite() && evo > 0.0);
            assert!(s3d.is_finite() && s3d > evo);
        }

        // 2. Single-tower regimes: Struct3dOnly omits evo_delta_e; EvoOnly omits struct3d_delta_e.
        let s3d_only = build_synthetic_dual_or_single_tower_landscape(
            seq,
            true,
            false,
            s3d_h.clone(),
            Vec::new(),
        );
        let resp_3d = PvvepOptimizeService::optimize_from_landscape(&s3d_only, &req, &val, None)
            .expect("3d only");
        assert!(resp_3d.candidates[0].evo_delta_e.is_none());
        assert!(resp_3d.candidates[0].struct3d_delta_e.is_some());

        let evo_only = build_synthetic_dual_or_single_tower_landscape(
            seq,
            false,
            true,
            Vec::new(),
            evo_h.clone(),
        );
        let resp_evo = PvvepOptimizeService::optimize_from_landscape(&evo_only, &req, &val, None)
            .expect("evo only");
        assert!(resp_evo.candidates[0].evo_delta_e.is_some());
        assert!(resp_evo.candidates[0].struct3d_delta_e.is_none());
    }

    #[test]
    fn lane_d_tower_scoring_epistemic_guards_template_mismatch_and_cofactor_blind() {
        let seq = "ACDEFGHIKLMNPQRSTVWY";
        let l = seq.len();
        let wt_aa: Vec<u8> = seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa").as_u8())
            .collect();
        let mut s3d_h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        let mut evo_h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        for i in 0..l {
            for a in 0..NUM_AA_CHANNELS {
                if a != usize::from(wt_aa[i]) {
                    s3d_h[i][a] = 1.2 + (a as f32) * 0.05;
                    evo_h[i][a] = 0.4 + (a as f32) * 0.03;
                }
            }
        }
        let mut guarded =
            build_synthetic_dual_or_single_tower_landscape(seq, true, true, s3d_h, evo_h);
        guarded.site_template_mismatch[0] = true;
        guarded.site_cofactor_blind[1] = true;
        let alt0 = (wt_aa[0] + 1) % 20;
        let (evo_mm, s3d_mm) = guarded.score_candidate_tower_nats(&[(0, alt0)]);
        assert!(evo_mm.is_some());
        assert!(
            s3d_mm.is_none(),
            "template_mismatch must abstain struct3d_delta_e"
        );
        let alt1 = (wt_aa[1] + 1) % 20;
        let (evo_cb, s3d_cb) = guarded.score_candidate_tower_nats(&[(1, alt1)]);
        assert!(evo_cb.is_some());
        assert_eq!(
            s3d_cb,
            Some(0.0),
            "cofactor_blind must clamp positive struct3d_delta_e to 0.0"
        );
    }

    #[test]
    fn lane_f_buried_cys_and_boundary_classifier_coherence() {
        // Direct unit test for `INV-F3-SURFACE-BURIAL-COHERENCE-1`:
        // - atom 0: Buried free Cys (hse_up = 10, BuriedFreeThiol) -> Core (0 exposed, 0 boundary, 0 hydro gain)
        // - atom 1: Low-SAP Boundary (hse_up = 9, sap = 0.10 < 0.50) -> Boundary (0 exposed, 1 boundary, 0 hydro gain)
        // - atom 2: High-SAP Boundary (hse_up = 9, sap = 0.72 >= 0.50) -> Boundary (1 boundary, 1 hydro gain on K->W)
        // - atom 3: Globular Surface (hse_up = 3 <= 5, sap = 0.10) -> Surface (1 exposed, 1 hydro gain on K->W, 0 on K->D)
        let wt_res = [Residue::C, Residue::K, Residue::K, Residue::K];
        let profile = SurfaceSapProfile {
            sap_scores: vec![0.10, 0.10, 0.72, 0.10],
            sap_globular_flags: vec![true, true, true, true],
            hse_up: vec![10, 9, 9, 3],
            cys_states: vec![Some(CysRedoxState::BuriedFreeThiol), None, None, None],
        };
        let baseline = WtSurface3dBaseline {
            profile,
            predicted_plddt: Some(vec![95, 95, 95, 95]),
            atom_ca_finite: vec![true, true, true, true],
            wt_atom_residues: wt_res.to_vec(),
            excised_atoms_owned: None,
            membrane_tm_atom_mask: None,
            excised_sp_atom_mask: None,
            ref_to_atom: vec![Some(0), Some(1), Some(2), Some(3)],
            mature_start0: 0,
            detected_sp_end0: 0,
        };
        let mk_cand = |pos0: u16, wt: Residue, mut_aa: Residue| OptimizedConstruct {
            mutations: vec![pvault_core::biophysics::pvvep::SiteMutation {
                pos: pos0,
                wt: wt.as_u8(),
                mut_aa: mut_aa.as_u8(),
            }],
            hamming_from_wt: 1,
            total_delta_e: 0.5,
            additive_delta_e: 0.5,
            epistatic_delta_e: 0.0,
        };

        // 1. Buried free Cys (like C298 on A0A1H8T0G2): classified strictly as Buried!
        let cys_sum = evaluate_candidate_surface_3d(&baseline, &mk_cand(0, wt_res[0], Residue::W));
        assert_eq!(cys_sum.buried_mutations_count, 1);
        assert_eq!(cys_sum.boundary_mutations_count, 0);
        assert_eq!(cys_sum.exposed_mutations_count, 0);
        assert_eq!(cys_sum.exposed_hydrophobic_gain_count, 0);

        // 2. Low-SAP Boundary (hse_up = 9, sap = 0.10): Boundary count = 1, zero false warning!
        let low_bnd = evaluate_candidate_surface_3d(&baseline, &mk_cand(1, wt_res[1], Residue::W));
        assert_eq!(low_bnd.boundary_mutations_count, 1);
        assert_eq!(low_bnd.exposed_mutations_count, 0);
        assert_eq!(low_bnd.buried_mutations_count, 0);
        assert_eq!(low_bnd.exposed_hydrophobic_gain_count, 0);

        // 3. High-SAP Boundary (hse_up = 9, sap = 0.72): Boundary count = 1 AND hydro gain = 1!
        let high_bnd = evaluate_candidate_surface_3d(&baseline, &mk_cand(2, wt_res[2], Residue::W));
        assert_eq!(high_bnd.boundary_mutations_count, 1);
        assert_eq!(high_bnd.exposed_mutations_count, 0);
        assert_eq!(high_bnd.exposed_hydrophobic_gain_count, 1);

        // 4. Globular Surface (hse_up = 3): Exposed = 1, K->W gains +1, K->D gains 0.
        let surf_w = evaluate_candidate_surface_3d(&baseline, &mk_cand(3, wt_res[3], Residue::W));
        assert_eq!(surf_w.exposed_mutations_count, 1);
        assert_eq!(surf_w.boundary_mutations_count, 0);
        assert_eq!(surf_w.exposed_hydrophobic_gain_count, 1);
        let surf_d = evaluate_candidate_surface_3d(&baseline, &mk_cand(3, wt_res[3], Residue::D));
        assert_eq!(surf_d.exposed_mutations_count, 1);
        assert_eq!(surf_d.exposed_hydrophobic_gain_count, 0);
    }

    fn build_coupled_jij_fused_output(
        wt_aa: &[u8],
    ) -> pvault_core::biophysics::pvvep::Pvvep08FusedOutput {
        use pvault_core::biophysics::pvvep::{
            DualGraphTensors, IndelRegisterPolicy, Pvvep07ProteinInput, Pvvep07TowerOutput,
            Pvvep08FusionConfig, Pvvep08FusionMode, Pvvep08IndelPhysMode, PvvepEnsembleMode,
            PvvepStruct3dInput, PvvepStructureModality, fuse_pvvep08_towers,
        };

        let l = wt_aa.len();
        let mut h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        let v_idx = usize::from(Residue::V.as_u8());
        h[2][v_idx] = 0.6;
        h[8][v_idx] = 0.6;
        h[14][v_idx] = 0.6;

        let mut nbr_idx = vec![0u32; l];
        let mut edge_mask = vec![false; l];
        let mut has_3d_edge = vec![false; l];
        let mut rev_edge_slot = vec![-1i16; l];
        let mut j_ij = vec![0.0_f32; l * 400];
        for (src, dst) in [(2usize, 8u32), (8usize, 2u32)] {
            nbr_idx[src] = dst;
            edge_mask[src] = true;
            has_3d_edge[src] = true;
            rev_edge_slot[src] = 0;
            j_ij[src * 400 + v_idx * 20 + v_idx] = 1.5;
        }
        let s3d = Pvvep07TowerOutput {
            seq_len: l,
            k_neighbors: 1,
            h_i: h,
            j_ij,
            hopfield: None,
            indel_hmm_logits: vec![[0.0; 4]; l],
            ins_aa_logits: vec![[0.0; NUM_AA_CHANNELS]; l],
            graph: DualGraphTensors {
                seq_len: l,
                k_neighbors: 1,
                nbr_idx,
                edge_mask,
                has_3d_edge,
                rev_edge_slot,
                apc_mi_val: vec![0.0_f32; l],
            },
        };
        let coords = vec![0.0_f32; l * 12];
        let cmask = vec![true; l];
        let p_in = Pvvep07ProteinInput {
            seq_len: l,
            crop_start: 0,
            orig_len: l,
            struct_3d: Some(PvvepStruct3dInput {
                coord_n_ca_c_o: &coords,
                coord_mask: &cmask,
                dssp_3di_u8: None,
                hse_up_down: None,
                plddt: None,
                modality: PvvepStructureModality::Experimental,
                resolution_hundredths: 200,
            }),
            struct_3d_extra: None,
            evo_msa: None,
            regime_override: None,
        };
        let fcfg = Pvvep08FusionConfig {
            ensemble_mode: PvvepEnsembleMode::MeanPottsParameters,
            fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
            indel_phys_mode: Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
            indel_reg_policy: IndelRegisterPolicy::default(),
            rms_eps: 1.0e-6,
            rms_min_scale: 1.0e-3,
            fusion_indel_phys3d_alpha: 1.0,
            s3d_potts_temp: 1.0,
            evo_potts_temp: 1.0,
        };
        let mut fused =
            fuse_pvvep08_towers(Some(s3d), None, wt_aa, &p_in, fcfg).expect("fuse with J_ij");
        fused.alpha_3d = vec![1.0_f32; l];
        fused.beta_evo = vec![0.0_f32; l];
        fused.cached_wt_aa.clear();
        fused
    }

    fn build_coupled_jij_synthetic_landscape(seq: &str) -> VepLandscapeResult {
        let l = seq.len();
        let wt_res: Vec<Residue> = seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("aa"))
            .collect();
        let wt_aa: Vec<u8> = wt_res.iter().map(|r| r.as_u8()).collect();
        let fused = build_coupled_jij_fused_output(&wt_aa);
        VepLandscapeResult {
            target_label: "jij_test".to_owned(),
            wt_residues: wt_res,
            wt_aa,
            window_start_1: 1,
            full_seq_len: u32::try_from(l).expect("u32"),
            regime: VepLandscapeRegime::Struct3dOnly,
            neff: 0.0,
            msa_neff: None,
            msa_pool_rows: None,
            cluster_neff: None,
            msa_source: MsaSourceKind::None,
            vep_model_label: "synthetic_v8".to_owned(),
            fused: Box::new(fused),
            gnm: GnmDynamicsSummary::default(),
            functional_locks: FunctionalSiteLocks {
                per_residue_mask: vec![0; l],
                locked_sites: Vec::new(),
            },
            holo_lock_source: HoloCofactorLockSource::None,
            top_stabilizing: Vec::new(),
            top_couplings: Vec::new(),
            resolved_p3d: None,
            ref_to_atom: vec![None; l],
            quaternary_interface_mask: None,
            primary_cluster_id: None,
            pinned_seq_id: None,
            struct3d_col_covered: vec![true; l],
            msa_col_covered: Vec::new(),
            site_can_score: vec![true; l],
            site_template_mismatch: vec![false; l],
            site_cofactor_blind: vec![false; l],
        }
    }

    #[test]
    fn lane_f_epistatic_delta_e_nonzero_on_coupled_sparse_jij_and_zero_uncoupled() {
        let seq = "ACDEFGHIKLMNPQRSTVWY";
        let land = build_coupled_jij_synthetic_landscape(seq);
        let mut req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
        req.min_mutations = 2;
        req.max_mutations = 2;
        req.top_k = 5;
        req.strategy = OptimizeStrategyKind::Beam;
        req.developability_mode = DevelopabilityCheckMode::Skipped;
        let val = validate_request_pre_landscape(&req).expect("val");
        let resp = PvvepOptimizeService::optimize_from_landscape(&land, &req, &val, None)
            .expect("optimize");

        // Top-ranked double mutant MUST pick the coupled pair (pos 3 + pos 9, 1-based) with
        // strictly non-zero epistatic_delta_e!
        let top = &resp.candidates[0];
        assert!(
            top.epistatic_delta_e > 0.5,
            "coupled J_ij pair must emit strictly positive epistatic_delta_e, got {}",
            top.epistatic_delta_e
        );
        assert!(
            ((top.additive_delta_e + top.epistatic_delta_e) - top.total_delta_e).abs() < 1e-4,
            "total_delta_e must equal additive + epistatic"
        );
        // Any uncoupled pair (involving pos 15, 1-based) must have epistatic_delta_e == 0.0.
        let uncoupled = resp
            .candidates
            .iter()
            .find(|c| c.mutations.iter().any(|m| m.pos_1based == 15))
            .expect("uncoupled candidate in top_k");
        assert!(
            uncoupled.epistatic_delta_e.abs() < 1e-6,
            "uncoupled pair must emit epistatic_delta_e == 0.0, got {}",
            uncoupled.epistatic_delta_e
        );
    }

    #[test]
    fn opt_eval_parity_cytosolic_sp_auto_lock_and_surface_note_accounting() {
        // Canonical HEWL Sec/SPI signal peptide (1..=18 `MRSLLILVLCFLPLAALG`) + mature core.
        let sp_seq = "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAA";
        let sp_land =
            build_synthetic_landscape(sp_seq, &[], &[], &[], &[], None, vec![None; sp_seq.len()]);
        // 1. Default `Cytosolic` intent MUST still detect & auto-lock Sec/SPI SP 1..=18 under
        //    `auto_lock_functional = true` (`INV-6`).
        let mut req_cyto =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(sp_seq));
        req_cyto.intent = ConstructCompartmentIntent::Cytosolic;
        req_cyto.max_mutations = 2;
        let val_cyto = validate_request_pre_landscape(&req_cyto).expect("val");
        let sp_end = detect_optimizer_sp_cleavage_end_with_modalities(
            &sp_land.wt_residues,
            req_cyto.intent,
            None,
            &PvTopoWtSpModalities::default(),
        );
        assert!(
            sp_end.is_some_and(|e| e >= 15),
            "Cytosolic intent must detect Sec/SPI signal peptide, got {sp_end:?}"
        );
        let sp_end_val = sp_end.expect("sp end");
        let resp_cyto =
            PvvepOptimizeService::optimize_from_landscape(&sp_land, &req_cyto, &val_cyto, sp_end)
                .expect("cyto opt");
        assert!(
            resp_cyto.functional_locks.iter().any(|l| {
                l.contains_pos1(1) && l.reasons.contains(&FunctionalLockReason::SignalPeptide)
            }),
            "Cytosolic intent must auto-lock SP prefix with FunctionalLockReason::SignalPeptide"
        );
        for cand in &resp_cyto.candidates {
            assert!(
                cand.mutations.iter().all(|m| m.pos_1based > sp_end_val),
                "Cytosolic auto-lock must protect SP 1..={sp_end_val}: {:?}",
                cand.mutations
            );
        }

        // 2. Under `evaluate_candidate_surface_3d`, mutating a detected SP position OR a non-finite
        //    atom MUST NEVER be counted as `exposed` (`INV-6`).
        let baseline = WtSurface3dBaseline {
            profile: SurfaceSapProfile {
                sap_scores: vec![0.10; 24],
                sap_globular_flags: vec![true; 24],
                hse_up: vec![2; 24], // all would look Surface if not guarded
                cys_states: vec![None; 24],
            },
            predicted_plddt: Some(vec![95; 24]),
            atom_ca_finite: (0..24).map(|i| i != 20).collect(),
            wt_atom_residues: vec![Residue::S; 24],
            excised_atoms_owned: None,
            membrane_tm_atom_mask: None,
            excised_sp_atom_mask: None,
            ref_to_atom: (0..24).map(Some).collect(),
            mature_start0: 0,
            detected_sp_end0: 18,
        };
        // Mutation inside SP (pos0=2 -> pos1=3) -> counted as `signal_peptide`, 0 exposed!
        let sp_sum = evaluate_candidate_surface_3d(
            &baseline,
            &single_mut_candidate(2, Residue::S, Residue::W),
        );
        assert_eq!(sp_sum.exposed_mutations_count, 0);
        assert_eq!(sp_sum.boundary_mutations_count, 0);
        assert_eq!(sp_sum.buried_mutations_count, 0);
        assert_eq!(sp_sum.exposed_hydrophobic_gain_count, 0);
        assert!(
            sp_sum.surface_note.contains("signal_peptide"),
            "SP mutation surface_note must report signal_peptide: {}",
            sp_sum.surface_note
        );
        // Mutation at non-finite atom (pos0=20) -> counted as unmapped, 0 exposed!
        let nan_sum = evaluate_candidate_surface_3d(
            &baseline,
            &single_mut_candidate(20, Residue::K, Residue::W),
        );
        assert_eq!(nan_sum.exposed_mutations_count, 0);
        assert_eq!(nan_sum.exposed_hydrophobic_gain_count, 0);
        assert!(nan_sum.surface_note.contains("0/1"));
    }

    #[test]
    fn opt_eval_parity_lock_coverage_note_experimental_user_and_safety_locks() {
        let wt24 = "KKKKKKKKKKKKKKKKKKKKKKKK";
        let ref_to_atom: Vec<Option<usize>> = (0..24).map(Some).collect();

        // 1. Experimental holo PDB (with CofactorMetalContact lock) -> note is None (never says
        //    "predicted structure only").
        let mut p3d_exp = build_synthetic_surface_p3d(24);
        Arc::get_mut(&mut p3d_exp)
            .expect("unique arc")
            .resolved_3d
            .structure_source = Some(pvault_core::types::StructureSource::WwPdb);
        let land_exp = build_synthetic_landscape(
            wt24,
            &[],
            &[],
            &[],
            &[],
            Some(p3d_exp.clone()),
            ref_to_atom.clone(),
        );
        let holo_locks = vec![FunctionalLockSpanDto {
            start: 5,
            end: 5,
            mask: FunctionalLockBits::COFACTOR_METAL_CONTACT.bits(),
            reasons: vec![FunctionalLockReason::CofactorMetalContact],
            wt_aa: Some('K'),
        }];
        assert!(
            build_lock_coverage_note(
                &land_exp,
                FunctionalLockPolicy::AutoLockFunctional,
                &holo_locks,
            )
            .is_none(),
            "experimental holo PDB with cofactor locks must emit None"
        );

        // 2. Experimental apo PDB (no holo cofactor locks) with active UserLocked + SafetyLocked
        //    must NEVER claim "predicted structure only" and MUST reflect active user/safety locks.
        let user_and_safety_locks = vec![
            FunctionalLockSpanDto {
                start: 3,
                end: 3,
                mask: 0,
                reasons: vec![FunctionalLockReason::UserLocked],
                wt_aa: Some('K'),
            },
            FunctionalLockSpanDto {
                start: 4,
                end: 4,
                mask: 0,
                reasons: vec![FunctionalLockReason::SafetyLocked],
                wt_aa: Some('K'),
            },
        ];
        let apo_note = build_lock_coverage_note(
            &land_exp,
            FunctionalLockPolicy::AutoLockFunctional,
            &user_and_safety_locks,
        )
        .expect("apo experimental PDB note");
        assert!(
            !apo_note.contains("predicted structure only"),
            "experimental PDB must never say predicted structure only: {apo_note}"
        );
        assert!(
            apo_note.contains("apo/unliganded")
                && apo_note.contains("user_locked")
                && apo_note.contains("safety_locked"),
            "apo experimental note must cite experimental apo + user/safety locks: {apo_note}"
        );

        // 3. Predicted AFDB with active UserLocked still discloses predicted-structure caveat AND
        //    user_locked coverage.
        let p3d_pred = build_synthetic_surface_p3d(24);
        let land_pred =
            build_synthetic_landscape(wt24, &[], &[], &[], &[], Some(p3d_pred), ref_to_atom);
        let pred_note = build_lock_coverage_note(
            &land_pred,
            FunctionalLockPolicy::AutoLockFunctional,
            &user_and_safety_locks,
        )
        .expect("predicted AFDB note");
        assert!(
            pred_note.contains("predicted structure only") && pred_note.contains("user_locked"),
            "predicted AFDB note must cite predicted structure + user_locked: {pred_note}"
        );
    }

    #[test]
    fn opt_eval_parity_enforce_developability_constraints_cys_discordant_pi_and_forced_conflict() {
        // 1. Pre-search free Cys + DiscordantMsa3d pruning + pI precipitation filter.
        //    Build a Dual3dEvo landscape where:
        //    - site 0 -> 'C' has huge +5.0 nats (would win unconstrained, introduces free Cys)
        //    - site 1 -> 'V' has evo = -2.0 nats, struct3d = +2.5 nats, fused = +3.0 nats
        //      (DiscordantMsa3d! would win unconstrained)
        //    - site 2 -> 'E' has evo = +1.0 nats, struct3d = +1.0 nats, fused = +1.0 nats (clean)
        let seq = "DDDDDDDDDDAAAAAAAAAAAA"; // acidic WT (pI ~ 3.2, far outside 6.9..=7.9)
        let l = seq.len();
        let mut s3d_h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        let mut evo_h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        let cys_idx = usize::from(Residue::C.as_u8());
        let val_idx = usize::from(Residue::V.as_u8());
        let glu_idx = usize::from(Residue::E.as_u8());
        // Site 0 -> C: huge positive both towers (introduces free Cys).
        s3d_h[0][cys_idx] = 5.0;
        evo_h[0][cys_idx] = 5.0;
        // Site 1 -> V: DiscordantMsa3d (evo = -2.0 < -LN_2, struct3d = +2.5 >= +1.0).
        s3d_h[1][val_idx] = 2.5;
        evo_h[1][val_idx] = -2.0;
        // Site 2 -> E: clean consensus favored.
        s3d_h[2][glu_idx] = 1.0;
        evo_h[2][glu_idx] = 1.0;

        let mut land =
            build_synthetic_dual_or_single_tower_landscape(seq, true, true, s3d_h, evo_h);
        land.fused.fused_single_de_nats[0][cys_idx] = 5.0;
        land.fused.fused_single_de_nats[1][val_idx] = 3.0;
        land.fused.fused_single_de_nats[2][glu_idx] = 1.0;

        // Default (`TelemetryOnly`): picks D1C (+5.0) and D2V (+3.0).
        let mut req_default =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
        req_default.min_mutations = 1;
        req_default.max_mutations = 1;
        req_default.top_k = 3;
        req_default.strategy = OptimizeStrategyKind::Beam;
        let val_def = validate_request_pre_landscape(&req_default).expect("val");
        let resp_def =
            PvvepOptimizeService::optimize_from_landscape(&land, &req_default, &val_def, None)
                .expect("default opt");
        assert_eq!(resp_def.objective, OPTIMIZE_OBJECTIVE_PURE_PVVEP08_NATS);
        assert_eq!(resp_def.candidates[0].mutation_summary, "D1C");

        // Constrained (`EnforceHardConstraints`): rejects D1C (free Cys) and D2V (DiscordantMsa3d)!
        let mut req_hard = req_default;
        req_hard.developability_constraints =
            DevelopabilityConstraintPolicy::EnforceHardConstraints;
        let val_hard = validate_request_pre_landscape(&req_hard).expect("val hard");
        let resp_hard =
            PvvepOptimizeService::optimize_from_landscape(&land, &req_hard, &val_hard, None)
                .expect("hard opt");
        assert_eq!(
            resp_hard.objective,
            OPTIMIZE_OBJECTIVE_CONSTRAINED_PVVEP08_NATS
        );
        assert!(!resp_hard.candidates.is_empty());
        assert_eq!(resp_hard.candidates[0].mutation_summary, "D3E");
        for cand in &resp_hard.candidates {
            assert!(
                cand.mutations.iter().all(|m| m.mut_aa != "C"),
                "EnforceHardConstraints must reject introduced free Cys: {:?}",
                cand.mutations
            );
            assert!(
                cand.mutation_summary != "D2V",
                "EnforceHardConstraints must reject DiscordantMsa3d single edit D2V"
            );
            if let Some(ref dev) = cand.developability {
                assert_eq!(dev.introduced_free_cys_count, 0);
            }
        }

        // 2. Fail-closed conflict when forced `allowed_aas` excludes WT and only permits C (free Cys).
        let mut req_conflict = req_hard;
        req_conflict.allowed_aas = Some("1=C");
        let val_conflict = validate_request_pre_landscape(&req_conflict).expect("val conflict");
        let err = PvvepOptimizeService::optimize_from_landscape(
            &land,
            &req_conflict,
            &val_conflict,
            None,
        )
        .expect_err(
            "forced allowed_aas=1=C must fail closed under enforce_developability_constraints",
        );
        assert!(
            err.to_string()
                .contains("enforce_developability_constraints"),
            "expected explicit conflict error, got: {err}"
        );
    }

    #[test]
    fn opt_eval_parity_pi_precipitation_constraint_rules() {
        assert!(candidate_passes_pi_constraint(5.8, 6.2));
        assert!(!candidate_passes_pi_constraint(5.8, 7.2));
        assert!(!candidate_passes_pi_constraint(5.8, 6.9));
        assert!(!candidate_passes_pi_constraint(5.8, 7.9));
        assert!(candidate_passes_pi_constraint(7.3, 6.5));
        assert!(candidate_passes_pi_constraint(7.3, 7.1));
        assert!(!candidate_passes_pi_constraint(7.3, 7.35));
        assert!(!candidate_passes_pi_constraint(7.3, 7.3));
        assert!(!candidate_passes_pi_constraint(5.8, f32::NAN));
    }

    #[test]
    fn opt_eval_parity_afdb_low_plddt_zero_c3d_server_optimizer_parity() {
        use pvault_core::epistasis::{
            EffectClassStructuralGuards, FitnessSource, MutationalEffectClass,
            MutationalEffectClassInput,
        };

        // Site 0: AFDB low-pLDDT (<= 40.0) modeled in coordinates (`ref_to_atom[0] = Some(0)`)
        //         but with zero 3D reliability weight (`c_3d[0] = 0.0`, `m_evo[0] = 1.0`).
        // Verify identical classification across Server (`MutationalEffectClass::classify` with
        // unmodeled 3D gap) and Optimizer (`VepLandscapeResult::classify_single_edit_for_constraints`).
        let seq = "ACDEFGHIKLMNPQRSTVWY";
        let l = seq.len();
        let mut s3d_h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        let mut evo_h = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
        // Three test mutations at AFDB low-pLDDT site 0 (WT = 'A' = 0):
        // - D (2): positive (+1.2 nats) -> MsaFavoredUnmodeled3d
        // - E (3): neutral  (+0.1 nats) -> Unmodeled3d
        // - F (4): deleterious (-1.5 nats) -> MsaDisfavoredUnmodeled3d
        // Give s3d_h wild values (+3.0 / -3.0) to prove c_3d == 0.0 strictly gates out 3D!
        for &(alt, evo_v, s3d_v) in &[(2usize, 1.2_f32, -3.0_f32), (3, 0.1, 3.0), (4, -1.5, 3.0)] {
            evo_h[0][alt] = evo_v;
            s3d_h[0][alt] = s3d_v;
        }
        let mut land =
            build_synthetic_dual_or_single_tower_landscape(seq, true, true, s3d_h, evo_h);
        land.fused.c_3d[0] = 0.0;
        land.fused.alpha_3d[0] = 0.0;
        land.ref_to_atom[0] = Some(0);
        for &(alt, evo_v) in &[(2usize, 1.2_f64), (3, 0.1), (4, -1.5)] {
            land.fused.fused_single_de_nats[0][alt] = evo_v;
        }

        for (alt, evo_v, expected) in [
            (2u8, 1.2_f32, MutationalEffectClass::MsaFavoredUnmodeled3d),
            (3u8, 0.1_f32, MutationalEffectClass::Unmodeled3d),
            (
                4u8,
                -1.5_f32,
                MutationalEffectClass::MsaDisfavoredUnmodeled3d,
            ),
        ] {
            let opt_cls = land.classify_single_edit_for_constraints(0, alt);
            let srv_cls = MutationalEffectClass::classify(MutationalEffectClassInput {
                composite_score: evo_v,
                msa_total_delta_e: Some(evo_v),
                struct3d_delta_e: None,
                fitness_source: FitnessSource::PvvepDual3dEvo,
                guards: EffectClassStructuralGuards::EMPTY.with_unmodeled_3d_gap(),
            });
            assert_eq!(
                opt_cls,
                Some(expected),
                "optimizer class mismatch for alt={alt}"
            );
            assert_eq!(srv_cls, expected, "server class mismatch for alt={alt}");
        }
    }

    #[test]
    fn w2b_enforce_developability_constraints_canonical_sap8a_patch_center_and_membrane_exemption()
    {
        // Build a 24-aa helical surface backbone where residues 0..18 have folded pLDDT=92:
        // - Site 5 (WT='K', polar) sits directly adjacent in 3D space (< 8 Å) to exposed F/V
        //   residues on a neutral Gly background (`H_BM(G) = 0.0`), so mutating site 5 -> 'W'
        //   pushes canonical Chennamsetty (2009) SAP-8Å cleanly across >= 0.50 centered on 'W'
        //   (`INV-W2B-SAP8A-CANONICAL-7`).
        // - Site 12 (WT='D', polar, surrounded by polar/Gly) mutated -> 'E' keeps SAP-8Å < 0.50.
        let p3d = build_synthetic_surface_p3d(24);
        let wt_seq = "GGFVVKVVFGGGDGGGGEGGGGGG";
        let l = wt_seq.len();
        let ref_to_atom: Vec<Option<usize>> = (0..l).map(Some).collect();
        let mut land =
            build_synthetic_landscape(wt_seq, &[], &[], &[], &[], Some(p3d), ref_to_atom);

        // Give site 5 -> 'W' (idx 18) a huge +8.0 nats score so it ALWAYS wins unconstrained,
        // and give site 12 -> 'E' (idx 3) a solid +3.0 nats clean score.
        let w_idx = usize::from(Residue::W.as_u8());
        let e_idx = usize::from(Residue::E.as_u8());
        let p_idx = usize::from(Residue::P.as_u8());
        land.fused.fused_single_de_nats[5][w_idx] = 8.0;
        land.fused.fused_single_de_nats[12][e_idx] = 3.0;
        if let Some(s3d) = land.fused.struct3d.as_mut() {
            s3d.h_i[5][w_idx] = 8.0;
            s3d.h_i[12][e_idx] = 3.0;
        }

        // 1. Default TelemetryOnly (enforce_developability_constraints = false): K6W wins!
        let mut req_tel =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(wt_seq));
        req_tel.min_mutations = 1;
        req_tel.max_mutations = 1;
        req_tel.top_k = 5;
        req_tel.strategy = OptimizeStrategyKind::Beam;
        req_tel.intent = ConstructCompartmentIntent::Cytosolic;
        req_tel.developability_constraints = DevelopabilityConstraintPolicy::TelemetryOnly;
        let val_tel = validate_request_pre_landscape(&req_tel).expect("val tel");
        let resp_tel =
            PvvepOptimizeService::optimize_from_landscape(&land, &req_tel, &val_tel, None)
                .expect("tel opt");
        assert_eq!(resp_tel.candidates[0].mutation_summary, "K6W");

        // 2. Opt-in EnforceHardConstraints under Cytosolic intent: MUST reject K6W (SAP-8Å >= 0.50
        //    hydrophobic patch creation) and select clean polar substitution!
        let mut req_enf = req_tel;
        req_enf.developability_constraints = DevelopabilityConstraintPolicy::EnforceHardConstraints;
        let val_enf = validate_request_pre_landscape(&req_enf).expect("val enf");
        let resp_enf =
            PvvepOptimizeService::optimize_from_landscape(&land, &req_enf, &val_enf, None)
                .expect("enf opt");
        assert_eq!(
            resp_enf.objective,
            OPTIMIZE_OBJECTIVE_CONSTRAINED_PVVEP08_NATS
        );
        assert!(
            resp_enf
                .candidates
                .iter()
                .all(|c| c.mutation_summary != "K6W"),
            "EnforceHardConstraints under Cytosolic intent must reject K6W SAP-8Å >= 0.50 patch: {:?}",
            resp_enf
                .candidates
                .iter()
                .map(|c| &c.mutation_summary)
                .collect::<Vec<_>>()
        );

        // 3. Membrane intent exemption: K6W is permitted under Membrane intent (lipid-facing surface).
        let mut req_mem = req_enf;
        req_mem.intent = ConstructCompartmentIntent::Membrane;
        let val_mem = validate_request_pre_landscape(&req_mem).expect("val mem");
        let resp_mem =
            PvvepOptimizeService::optimize_from_landscape(&land, &req_mem, &val_mem, None)
                .expect("mem opt");
        assert_eq!(
            resp_mem.candidates[0].mutation_summary, "K6W",
            "Membrane intent must exempt surface hydrophobic substitutions from soluble SAP-8Å rejection"
        );

        // 4. INV-SAP-MAX-PATCH-PARITY-1: Non-patch-center Pro substitution on a polar patch
        //    where all {F,I,W,Y,L,V,M,C} centers remain < 0.50 must NOT be falsely rejected!
        let polar_wt = "KKKKKKKKKKKKDKKKKEKKKKKK";
        let p3d_polar = build_synthetic_surface_p3d(24);
        let mut polar_land = build_synthetic_landscape(
            polar_wt,
            &[],
            &[],
            &[],
            &[],
            Some(p3d_polar),
            (0..24).map(Some).collect(),
        );
        polar_land.fused.fused_single_de_nats[12][p_idx] = 6.0;
        if let Some(s3d) = polar_land.fused.struct3d.as_mut() {
            s3d.h_i[12][p_idx] = 6.0;
        }
        let mut req_pro =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(polar_wt));
        req_pro.min_mutations = 1;
        req_pro.max_mutations = 1;
        req_pro.top_k = 3;
        req_pro.strategy = OptimizeStrategyKind::Beam;
        req_pro.allowed_aas = Some("13=P");
        req_pro.developability_constraints = DevelopabilityConstraintPolicy::EnforceHardConstraints;
        let val_pro = validate_request_pre_landscape(&req_pro).expect("val pro");
        let resp_pro =
            PvvepOptimizeService::optimize_from_landscape(&polar_land, &req_pro, &val_pro, None)
                .expect("pro opt");
        assert_eq!(resp_pro.candidates[0].mutation_summary, "D13P");
    }
}
