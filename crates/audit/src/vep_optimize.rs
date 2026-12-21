//! Single-Pass `PVVEP08` Potts-Guided Multi-Mutant Construct Optimization Service
//! (`pvault_audit::vep_optimize`, `RM-179`, `INV-PVVEP-OPTIMIZE-4SURFACE-1`).
//!
//! Reuses Wave 2's single-pass [`VepLandscapeDriver::compute_landscape`] and [`FunctionalSiteLocks`]
//! together with Wave 1's pure-safe-Rust [`optimize_constructs`] Potts + Hopfield optimizer, adding
//! fail-closed epistemic/template-mismatch/apo-metal safety locking, user `lock_sites` /
//! `allowed_aas` constraint merging, and hoisted 1D/3D biophysical developability cross-checks.

use crate::chain_eval::motifs::scan_mature_nglyc_sequon_spans;
use crate::projection::AtomConstructProjection;
use crate::structural_model::Domain3dModality;
use crate::vep_landscape::{
    FunctionalSiteLockEntryDto, VEP_SCORE_UNIT_CALIBRATED_NATS, VepDriverContext,
    VepLandscapeDriver, VepLandscapeRegime, VepLandscapeRequest, VepLandscapeResult,
    VepTargetInput,
};
use pvault_3d::hse::{
    HseSapInput, SURFACE_LIABILITY_HSE_UP_MAX, SurfaceSapProfile, compute_surface_sap_profile,
};
use pvault_core::biophysics::pvvep::{
    CANONICAL_AA_MASK, MAX_VEP_SEQ_LEN, MutationBudget, NUM_AA_CHANNELS, OptimizeConfig,
    OptimizeStrategy, OptimizedConstruct, SiteConstraint, optimize_constructs,
};
use pvault_core::biophysics::{
    AaComposition, BLACK_MOULD_SHIFTED_HYDROPHOBICITY, ConstructCompartmentIntent, ExpressionHost,
};
use pvault_core::epistasis::{build_tm_helix_mask, clean_zero_f32, project_seq_mask_to_atoms};
use pvault_core::types::Residue;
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buried_mutations_count: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposed_hydrophobic_gain_count: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mutated_site_wt_sap_8a: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_note: Option<String>,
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
    pub sigma_fused_nats: f32,
    pub neff: f32,
    pub vep_model_label: String,
    pub strategy: OptimizeStrategyKind,
    pub min_mutations: u16,
    pub max_mutations: u16,
    pub seed: u64,
    pub auto_lock_functional: bool,
    pub total_locked_sites: usize,
    pub mutable_sites_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub functional_locks: Vec<FunctionalSiteLockEntryDto>,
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
    pub intent: ConstructCompartmentIntent,
    pub host: Option<ExpressionHost>,
    pub staged_resolver: Option<&'a dyn StagedStructureResolver>,
}

impl<'a> PvvepOptimizeRequest<'a> {
    /// Builds a request populated with tuned `RM-179` defaults (`1..=3` mutations,
    /// `AutoLockFunctional`, `BeamThenMcmc`, `top_k = 10`, `min_pairwise_hamming = 1`, `seed = 42`,
    /// `DevelopabilityCheckMode::Enabled`, `Cytosolic`).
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
    UserLockSite = 6,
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
            Self::UserLockSite => "user lock_sites",
        }
    }
}

struct AssembledSiteConstraints {
    constraints: Vec<SiteConstraint>,
    mutable_sites_count: usize,
    forced_sites_count: usize,
    total_locked_sites: usize,
}

fn apply_safety_and_functional_locks(
    landscape: &VepLandscapeResult,
    lock_policy: FunctionalLockPolicy,
    constraints: &mut [SiteConstraint],
    origins: &mut [SiteLockOrigin],
) {
    for i in 0..landscape.wt_aa.len() {
        if usize::from(landscape.wt_aa[i]) >= NUM_AA_CHANNELS {
            constraints[i] = SiteConstraint::Locked;
            origins[i] = SiteLockOrigin::NonCanonicalWt;
            continue;
        }
        if !landscape.site_can_score.get(i).copied().unwrap_or(false) {
            constraints[i] = SiteConstraint::Locked;
            origins[i] = SiteLockOrigin::Unscoreable;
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
        }
    }
}

fn apply_user_site_constraints(
    validated: &ValidatedOptimizeRequest,
    seq_len: usize,
    constraints: &mut [SiteConstraint],
    origins: &mut [SiteLockOrigin],
) -> anyhow::Result<()> {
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

fn build_site_constraints(
    landscape: &VepLandscapeResult,
    validated: &ValidatedOptimizeRequest,
    lock_policy: FunctionalLockPolicy,
) -> anyhow::Result<AssembledSiteConstraints> {
    let seq_len = landscape.wt_aa.len();
    if seq_len == 0 || seq_len > MAX_VEP_SEQ_LEN {
        anyhow::bail!(
            "Target sequence length ({seq_len}) must be in 1..={MAX_VEP_SEQ_LEN} for Potts construct optimization"
        );
    }
    let mut constraints = if lock_policy.is_auto_lock() {
        landscape
            .functional_locks
            .to_site_constraints(&landscape.wt_aa)
    } else {
        SiteConstraint::default_for_wt(&landscape.wt_aa)
    };
    let mut origins = vec![SiteLockOrigin::Mutable; seq_len];

    apply_safety_and_functional_locks(landscape, lock_policy, &mut constraints, &mut origins);
    apply_user_site_constraints(validated, seq_len, &mut constraints, &mut origins)?;
    let (mutable_sites_count, forced_sites_count) =
        count_mutable_and_forced_sites(&landscape.wt_aa, &constraints);
    let total_locked_sites = seq_len.saturating_sub(mutable_sites_count);
    Ok(AssembledSiteConstraints {
        constraints,
        mutable_sites_count,
        forced_sites_count,
        total_locked_sites,
    })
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
    profile: SurfaceSapProfile,
}

struct DevelopabilityBaseline {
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
) {
    if let (Ok(p1), Ok(e1)) = (
        u16::try_from(start0.saturating_add(1)),
        u16::try_from(start0.saturating_add(len)),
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
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
    out: &mut BTreeSet<LiabilityKey>,
) {
    let allow_nglyc = intent != ConstructCompartmentIntent::Cytosolic
        && !matches!(host, Some(ExpressionHost::EColi));
    if allow_nglyc {
        for sp in scan_mature_nglyc_sequon_spans(residues, None, None) {
            out.insert(LiabilityKey {
                kind: IntroducedLiabilityKind::NGlycosylation,
                label: "N-glycosylation (NxS/T)",
                pos_1based: sp.start_1based(),
                span_end_1based: sp.end_1based(),
            });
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
                );
            }
            (Residue::N, Residue::S) => {
                push_span_key(
                    out,
                    IntroducedLiabilityKind::Deamidation,
                    "Deamidation (NS)",
                    i,
                    2,
                );
            }
            (Residue::D, Residue::G) => {
                push_span_key(
                    out,
                    IntroducedLiabilityKind::AspIsomerization,
                    "Asp isomerization (DG)",
                    i,
                    2,
                );
            }
            (Residue::D, Residue::S) => {
                push_span_key(
                    out,
                    IntroducedLiabilityKind::AspIsomerization,
                    "Asp isomerization (DS)",
                    i,
                    2,
                );
            }
            _ => {}
        }
    }

    scan_protease_liabilities(residues, intent, host, out);
}

fn scan_protease_liabilities(
    residues: &[Residue],
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
    out: &mut BTreeSet<LiabilityKey>,
) {
    scan_short_protease_liabilities(residues, intent, host, out);
    scan_long_protease_liabilities(residues, out);
}

fn scan_short_protease_liabilities(
    residues: &[Residue],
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
            );
        }
    }
}

fn scan_long_protease_liabilities(residues: &[Residue], out: &mut BTreeSet<LiabilityKey>) {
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
            );
        }
    }
}

fn build_wt_surface_3d_baseline(
    landscape: &VepLandscapeResult,
    intent: ConstructCompartmentIntent,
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

    let mut input = HseSapInput::new(&p3d.atoms0);
    input.residues = Some(&wt_atom_residues);
    input.native_residues = Some(&active_3d[..atoms_len]);
    input.quality_track = p3d.quality_track();
    input.quaternary_interface_mask = landscape.quaternary_interface_mask.as_deref();
    input.membrane_tm_atom_mask = membrane_tm_atom_mask.as_deref();
    input.polymer_gap_runs = &p3d.resolved_3d.ensemble.state0.gap_runs;
    input.chi_frame = Domain3dModality::trusted_chi_frame_for_template(p3d);

    let profile = compute_surface_sap_profile(&input);
    if profile.hse_up.len() != atoms_len {
        return None;
    }
    Some(WtSurface3dBaseline {
        ref_to_atom,
        profile,
    })
}

fn build_developability_baseline(
    landscape: &VepLandscapeResult,
    intent: ConstructCompartmentIntent,
    host: Option<ExpressionHost>,
) -> DevelopabilityBaseline {
    let wt_comp = AaComposition::from_residues(&landscape.wt_residues);
    let mut wt_liabilities = BTreeSet::new();
    scan_dipeptide_and_protease_liabilities(
        &landscape.wt_residues,
        intent,
        host,
        &mut wt_liabilities,
    );
    let surface_3d = build_wt_surface_3d_baseline(landscape, intent);
    DevelopabilityBaseline {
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
    buried_mutations_count: u16,
    exposed_hydrophobic_gain_count: u16,
    max_mutated_site_wt_sap_8a: f32,
    surface_note: String,
}

fn evaluate_candidate_surface_3d(
    surface: &WtSurface3dBaseline,
    cand: &OptimizedConstruct,
) -> Surface3dMutationSummary {
    let mut exposed = 0u16;
    let mut buried = 0u16;
    let mut unmapped = 0u16;
    let mut exposed_hydrophobic_gain = 0u16;
    let mut max_sap = 0.0_f32;
    let mut any_mapped = false;

    for m in &cand.mutations {
        let pos0 = usize::from(m.pos);
        let Some(atom_idx) = surface.ref_to_atom.get(pos0).copied().flatten() else {
            unmapped = unmapped.saturating_add(1);
            continue;
        };
        let Some(&hse_up) = surface.profile.hse_up.get(atom_idx) else {
            unmapped = unmapped.saturating_add(1);
            continue;
        };
        any_mapped = true;
        if let Some(&sap) = surface.profile.sap_scores.get(atom_idx)
            && sap.is_finite()
            && sap > max_sap
        {
            max_sap = sap;
        }
        if hse_up <= SURFACE_LIABILITY_HSE_UP_MAX {
            exposed = exposed.saturating_add(1);
            let is_globular = surface
                .profile
                .sap_globular_flags
                .get(atom_idx)
                .copied()
                .unwrap_or(false);
            if is_globular
                && usize::from(m.wt) < NUM_AA_CHANNELS
                && usize::from(m.mut_aa) < NUM_AA_CHANNELS
            {
                let h_wt = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[usize::from(m.wt)];
                let h_mut = BLACK_MOULD_SHIFTED_HYDROPHOBICITY[usize::from(m.mut_aa)];
                if h_mut > 0.0 && h_mut > h_wt {
                    exposed_hydrophobic_gain = exposed_hydrophobic_gain.saturating_add(1);
                }
            }
        } else {
            buried = buried.saturating_add(1);
        }
    }

    let mut note = String::new();
    let total = cand.mutations.len();
    if any_mapped {
        let _ = write!(
            note,
            "{exposed} exposed, {buried} buried (max WT SAP-8A={max_sap:.2})"
        );
        if unmapped > 0 {
            let _ = write!(note, ", {unmapped} unmodeled");
        }
        if exposed_hydrophobic_gain > 0 {
            let _ = write!(
                note,
                "; +{exposed_hydrophobic_gain} globular exposed hydrophobic gain"
            );
        }
    } else {
        let _ = write!(note, "0/{total} mutated sites mapped onto 3D backbone");
    }

    Surface3dMutationSummary {
        exposed_mutations_count: exposed,
        buried_mutations_count: buried,
        exposed_hydrophobic_gain_count: exposed_hydrophobic_gain,
        max_mutated_site_wt_sap_8a: clean_finite_f32(max_sap),
        surface_note: note,
    }
}

fn evaluate_candidate_developability(
    baseline: &DevelopabilityBaseline,
    cand: &OptimizedConstruct,
    scratch: &mut [Residue],
    mut_liabilities_buf: &mut BTreeSet<LiabilityKey>,
) -> ConstructDevelopabilityDeltaDto {
    let mut introduced_free_cys_positions = Vec::new();
    let mut introduced_liabilities = Vec::new();
    for m in &cand.mutations {
        let pos0 = usize::from(m.pos);
        if let Some(mut_res) = Residue::from_u8(m.mut_aa) {
            if let Some(slot) = scratch.get_mut(pos0) {
                *slot = mut_res;
            }
            if mut_res == Residue::C && m.wt != Residue::C.as_u8() {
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

    let mut_comp = AaComposition::from_residues(scratch);
    let pi_mutant = clean_finite_f32(mut_comp.isoelectric_point());
    let net_charge_ph74_mutant = clean_finite_f32(mut_comp.net_charge_ph74());
    let gravy_mutant = clean_finite_f32(mut_comp.gravy());
    let solubility_mutant = clean_finite_f32(mut_comp.protein_sol_scaled_solubility());

    mut_liabilities_buf.clear();
    scan_dipeptide_and_protease_liabilities(
        scratch,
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
        buried_mutations_count,
        exposed_hydrophobic_gain_count,
        max_mutated_site_wt_sap_8a,
        surface_note,
    ) = if let Some(ref s3d) = baseline.surface_3d {
        let s = evaluate_candidate_surface_3d(s3d, cand);
        (
            true,
            Some(s.exposed_mutations_count),
            Some(s.buried_mutations_count),
            Some(s.exposed_hydrophobic_gain_count),
            Some(s.max_mutated_site_wt_sap_8a),
            Some(s.surface_note),
        )
    } else {
        (false, None, None, None, None, None)
    };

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
        solubility_delta: clean_finite_f32(solubility_mutant - baseline.solubility_wt),
        introduced_free_cys_count,
        introduced_free_cys_positions,
        introduced_liabilities,
        has_3d_surface,
        exposed_mutations_count,
        buried_mutations_count,
        exposed_hydrophobic_gain_count,
        max_mutated_site_wt_sap_8a,
        surface_note,
    }
}

// =============================================================================
// Public Service Driver
// =============================================================================

/// Reusable single-pass `PVVEP08` Potts-guided construct optimization service (`RM-179`).
pub struct PvvepOptimizeService;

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
        Self::optimize_from_landscape(&landscape, req, &validated)
    }

    fn optimize_from_landscape(
        landscape: &VepLandscapeResult,
        req: &PvvepOptimizeRequest<'_>,
        validated: &ValidatedOptimizeRequest,
    ) -> anyhow::Result<ConstructOptimizeResponseDto> {
        let assembled = build_site_constraints(landscape, validated, req.lock_policy)?;
        let min_m = usize::from(validated.min_mutations.get());
        let max_m = usize::from(validated.max_mutations.get());
        if min_m > assembled.mutable_sites_count {
            anyhow::bail!(
                "Unsatisfiable mutation budget: min_mutations ({min_m}) exceeds mutable_sites_count ({}) after locking {} of {} residues",
                assembled.mutable_sites_count,
                assembled.total_locked_sites,
                landscape.wt_aa.len()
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
        let eff_min_hamming = validated.min_pairwise_hamming.min(eff_max_u16);
        let budget = MutationBudget::new(validated.min_mutations, eff_max)
            .map_err(|e| anyhow::anyhow!("Invalid mutation budget: {e}"))?;

        let config = OptimizeConfig {
            site_constraints: assembled.constraints,
            budget,
            top_k: validated.top_k,
            min_pairwise_hamming: eff_min_hamming,
            strategy: req.strategy.to_core_strategy(req.seed),
        };
        let raw_candidates = optimize_constructs(&landscape.fused, &landscape.wt_aa, &config)
            .map_err(|e| anyhow::anyhow!("PVVEP08 construct optimization failed: {e}"))?;

        let wt_seq: String = landscape.wt_residues.iter().map(|r| r.to_char()).collect();
        let baseline = req
            .developability_mode
            .is_enabled()
            .then(|| build_developability_baseline(landscape, req.intent, req.host));
        let mut scratch = landscape.wt_residues.clone();
        let mut mut_liabilities_buf = BTreeSet::new();

        let mut candidates = Vec::with_capacity(raw_candidates.len());
        for (idx, cand) in raw_candidates.iter().enumerate() {
            let mutations = format_mutations(cand);
            let mutation_summary = mutations
                .iter()
                .map(|m| m.notation.as_str())
                .collect::<Vec<_>>()
                .join(":");
            let mutated_sequence = build_mutated_sequence(&landscape.wt_residues, cand);
            let developability = baseline.as_ref().map(|b| {
                evaluate_candidate_developability(b, cand, &mut scratch, &mut mut_liabilities_buf)
            });
            let rank = u16::try_from(idx.saturating_add(1)).unwrap_or(u16::MAX);
            candidates.push(OptimizedConstructCandidateDto {
                rank,
                mutations,
                mutation_summary,
                hamming_from_wt: cand.hamming_from_wt,
                total_delta_e: f64_to_clean_f32(cand.total_delta_e),
                additive_delta_e: f64_to_clean_f32(cand.additive_delta_e),
                epistatic_delta_e: f64_to_clean_f32(cand.epistatic_delta_e),
                mutated_sequence,
                developability,
            });
        }

        Ok(ConstructOptimizeResponseDto {
            target_label: landscape.target_label.clone(),
            wt_seq,
            seq_len: landscape.wt_residues.len(),
            regime: landscape.regime,
            score_unit: VEP_SCORE_UNIT_CALIBRATED_NATS.to_owned(),
            sigma_fused_nats: f64_to_clean_f32(landscape.fused.sigma_fused_nats()),
            neff: clean_finite_f32(landscape.neff),
            vep_model_label: landscape.vep_model_label.clone(),
            strategy: req.strategy,
            min_mutations: validated.min_mutations.get(),
            max_mutations: eff_max_u16,
            seed: req.seed,
            auto_lock_functional: req.lock_policy.is_auto_lock(),
            total_locked_sites: assembled.total_locked_sites,
            mutable_sites_count: assembled.mutable_sites_count,
            functional_locks: landscape.functional_locks.locked_sites.clone(),
            candidates,
        })
    }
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
        let mut locked_sites = Vec::new();
        for &(pos1, reason) in locked_reasons {
            let idx = usize::from(pos1 - 1);
            let bits = reason.bit().bits();
            per_residue_mask[idx] |= bits;
            locked_sites.push(FunctionalSiteLockEntryDto {
                pos_1based: pos1,
                wt_aa: wt_residues[idx].to_char().to_string(),
                mask: per_residue_mask[idx],
                reasons: FunctionalLockReason::reasons_from_mask(per_residue_mask[idx]),
            });
        }
        locked_sites.sort_by_key(|e| e.pos_1based);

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
            vep_model_label: "synthetic_v8".to_owned(),
            fused: Box::new(fused),
            gnm: GnmDynamicsSummary::default(),
            functional_locks: FunctionalSiteLocks {
                per_residue_mask,
                locked_sites,
            },
            top_stabilizing: Vec::new(),
            top_couplings: Vec::new(),
            resolved_p3d: p3d,
            ref_to_atom,
            site_can_score,
            site_template_mismatch,
            site_cofactor_blind,
            quaternary_interface_mask: None,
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
            let resp = PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &validated)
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
        let err = PvvepOptimizeService::optimize_from_landscape(&landscape, &conflict_req, &val)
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
        let resp = PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val)
            .expect("clamped max_mutations=2 should succeed");
        assert_eq!(resp.mutable_sites_count, 2);
        assert_eq!(resp.total_locked_sites, 8);
        assert_eq!(resp.max_mutations, 2);
        assert!(resp.candidates.iter().all(|c| c.hamming_from_wt <= 2));

        // min_mutations > mutable_sites_count -> fail closed.
        let mut fail_min = req;
        fail_min.min_mutations = 3;
        fail_min.max_mutations = 3;
        let val_min = validate_request_pre_landscape(&fail_min).expect("validate");
        assert!(
            PvvepOptimizeService::optimize_from_landscape(&landscape, &fail_min, &val_min).is_err()
        );

        // forced_sites_count (3 sites excluding WT) > max_mutations (2) -> fail closed.
        let mut fail_forced =
            PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(seq));
        fail_forced.allowed_aas = Some("1=V;2=V;3=V");
        fail_forced.min_mutations = 1;
        fail_forced.max_mutations = 2;
        let val_forced = validate_request_pre_landscape(&fail_forced).expect("validate");
        let err =
            PvvepOptimizeService::optimize_from_landscape(&landscape, &fail_forced, &val_forced)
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
        let resp_mam =
            PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val).expect("opt");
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
            PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val).expect("opt");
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
        let resp_cyto =
            PvvepOptimizeService::optimize_from_landscape(&landscape, &req, &val).expect("opt");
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

    fn build_synthetic_surface_p3d(atoms_len: usize) -> Arc<PrecomputedCluster3d> {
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
        let mut plddt = vec![92u8; atoms_len];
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
        };
        Arc::new(PrecomputedCluster3d::new(template_res, resolved_3d, atoms0))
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
        let baseline =
            build_developability_baseline(&landscape, ConstructCompartmentIntent::Cytosolic, None);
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
                && s3d.profile.hse_up[a] <= SURFACE_LIABILITY_HSE_UP_MAX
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
}
