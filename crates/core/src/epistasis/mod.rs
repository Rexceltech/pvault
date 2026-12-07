//! Pure-Rust Zero-Shot Epistatic DMS, 3D Contact-Gated & APC-Corrected Co-Evolution,
//! and `PVEP` Binary Wire Codec (`pvault_core::epistasis`).
//!
//! Enforces:
//! - `INV-EPISTASIS-1024-CONTACT-APC-1`: 1,024-row (`[u64; 16]`) bitmasks with 3D $C_\alpha - C_\alpha \le 12.0\text{ \AA}$
//!   contact gating (`EpistasisGatingMode::Contact3dGated`) or column-pair APC background subtraction
//!   (`EpistasisGatingMode::ApcBackgroundCorrected`).
//! - `INV-MUTATED-SITES-RANKED-512`: Evaluates up to `512` mutated positions per construct, ranking by
//!   descending $|\Delta E_{\text{indep}}|$ when $> 512$.
//! - `INV-WIRE-PVEP-SPARSE-1`: Naturally aligned descending-alignment binary wire format (`PVEP`, version `7`, `56 B` header).

/// Binary wire magic for [`HoistedClusterEpistasisTable`] (`"PVEP"`, `INV-WIRE-PVEP-SPARSE-1`).
pub const WIRE_MAGIC_EPISTASIS: [u8; 4] = *b"PVEP";

/// Binary wire format version (`7`) for `PVEP` payloads (`INV-WIRE-PVEP-SPARSE-1`).
pub const WIRE_VERSION_EPISTASIS: u8 = 7;

/// Fixed byte length of the `PVEP` v7 binary wire header (`56 bytes`, naturally 8-byte aligned).
pub const PVEP_HEADER_BYTES: usize = 56;

/// Header flag bit (`0x01`) indicating presence of the `c_len * 20 * 4 B` `dms_delta_e_epistatic`
/// section immediately following `dms_delta_e` in a `PVEP` v6 payload.
pub const PVEP_FLAG_HAS_EPISTATIC_DMS: u8 = 0x01;

/// Header flag bit (`0x02`) indicating presence of the `4 B` `potts_pseudocount_lambda` (`f32`)
/// and `n_potts_cols * 2 B` `potts_active_cols` (`[u16]`) sections in a `PVEP` v6 payload.
pub const PVEP_FLAG_HAS_POTTS_ACTIVE_COLS: u8 = 0x02;

/// Canonical gap sentinel byte (`20`) used across flat row-major MSA buffers
/// (`0..20` = canonical `Residue`, `20` = gap or normalized non-canonical residue).
pub const FLAT_MSA_GAP_BYTE: u8 = 20;

/// Closed 3-variant provenance ADT identifying the scoring modality backing a construct fitness,
/// batch leaderboard, or windowed DMS evaluation (`1 byte`, non-zero niche,
/// `INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FitnessSource {
    /// Evolutionary MSA log-odds / GEMME / Potts only (3D template or `.pvmpnn` weights absent or skipped).
    #[serde(rename = "msa_only")]
    MsaOnly = 1,
    /// Pure 3D `ProteinMPNN` Dutton (2024) single-mutant log-odds (shallow/orphan construct where MSA abstained).
    #[serde(rename = "mpnn_3d_only")]
    Mpnn3dOnly = 2,
    /// Scale-equalized MSA + 3D `ProteinMPNN` ensemble (Notin et al. 2023 equal-weight z-score equivalent).
    #[serde(rename = "msa_plus_mpnn_3d")]
    MsaPlusMpnn3d = 3,
}

const _: () = assert!(core::mem::size_of::<FitnessSource>() == 1);
const _: () = assert!(core::mem::size_of::<Option<FitnessSource>>() == 1);

impl FitnessSource {
    /// Returns the canonical lowercase `snake_case` wire label for this fitness source.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MsaOnly => "msa_only",
            Self::Mpnn3dOnly => "mpnn_3d_only",
            Self::MsaPlusMpnn3d => "msa_plus_mpnn_3d",
        }
    }

    /// Closed lattice join for multi-domain construct aggregation (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`):
    /// - `all MsaOnly -> MsaOnly`
    /// - `all Mpnn3dOnly -> Mpnn3dOnly`
    /// - any `MsaPlusMpnn3d` or mixed `{MsaOnly, Mpnn3dOnly}` -> `MsaPlusMpnn3d`.
    #[inline]
    #[must_use]
    pub const fn join_domain_sources(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(Self::MsaOnly), Some(Self::MsaOnly)) => Some(Self::MsaOnly),
            (Some(Self::Mpnn3dOnly), Some(Self::Mpnn3dOnly)) => Some(Self::Mpnn3dOnly),
            (Some(_), Some(_)) => Some(Self::MsaPlusMpnn3d),
        }
    }
}

/// Closed, niche-optimized mutational fitness model provenance (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EpistaticFitnessModel {
    /// Site-independent Ekeberg-reweighted BLOSUM62-Dirichlet log-odds (`delta_e_epistatic == 0.0`).
    #[default]
    IndependentDirichlet = 1,
    /// Clean-room GEMME $T_{\text{JET}}$ + global minimum-evolutionary-distance epistasis (Laine et al. 2019).
    GemmeTraceAndMinDist = 2,
}

const _: () = assert!(core::mem::size_of::<EpistaticFitnessModel>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EpistaticFitnessModel>>() == 1);

impl EpistaticFitnessModel {
    /// Decodes a `PVEP` v6 wire discriminant byte (`1..=2`) fail-closed.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::IndependentDirichlet),
            2 => Some(Self::GemmeTraceAndMinDist),
            _ => None,
        }
    }

    /// Returns the canonical lowercase `snake_case` wire name for this fitness model.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IndependentDirichlet => "independent_dirichlet",
            Self::GemmeTraceAndMinDist => "gemme_trace_and_min_dist",
        }
    }
}

/// Minimum effective MSA depth (`effective_neff >= 64.0`, Hopf et al. 2017 *Nature Biotechnology* 35:128-135)
/// required before pairwise epistatic couplings $J_{ij}$ are active (`INV-EPISTASIS-NEFF64-GATE-1`).
pub const MIN_EPISTASIS_PAIRWISE_NEFF: f32 = 64.0;

/// Minimum positive APC-corrected Mutual Information (`mi_apc_bits >= 0.05`) required for a column pair
/// to enter `apc_coupled_pairs` under [`EpistasisGatingMode::ApcBackgroundCorrected`] (Dunn et al. 2008).
pub const MIN_APC_COUPLED_PAIR_BITS: f32 = 0.05;

/// Maximum number of cluster member rows sampled into a [`HoistedClusterEpistasisTable`] (`INV-EPISTASIS-1024-CONTACT-APC-1`).
pub const MAX_EPISTASIS_SAMPLED_ROWS: usize = 1024;

/// Number of `u64` words per [`SampledRowBitmask`] (`1024 / 64 = 16`).
pub const SAMPLED_ROW_BITMASK_WORDS: usize = MAX_EPISTASIS_SAMPLED_ROWS / 64;

/// Non-gap column bitmask slot index inside `[SampledRowBitmask; 21]` (`0..20` = canonical amino acids).
pub const NON_GAP_BITMASK_SLOT: usize = 20;

/// Sparse `PVEP` v2 slot index carrying packed empirical per-column MSA insertion counts
/// (`words[0] = (ins_open_rows as u64) | ((ins_total_residues as u64) << 32)`, `INV-S3A-3`).
pub const PVEP_INS_COUNTS_SLOT: u8 = 21;

/// Returns the canonical `0..20` amino-acid table index for standard residues (`A..Y`),
/// or `None` for non-canonical / ambiguous codes (`B, Z, J, U, O, X`) so callers abstain
/// cleanly instead of aliasing onto Tyrosine (`Y = 19`) (`INV-S3A-2`).
#[inline]
#[must_use]
pub const fn canonical_aa_index(res: crate::types::Residue) -> Option<usize> {
    let idx = res.as_usize();
    if idx < 20 { Some(idx) } else { None }
}

/// Maximum number of mutated positions evaluated for pairwise epistasis in a single construct (`INV-MUTATED-SITES-RANKED-512`).
pub const MAX_CONSTRUCT_MUTATED_SITES: usize = 512;

/// Default 3D $C_\alpha - C_\alpha$ spatial contact cutoff in Ångströms for [`EpistasisGatingMode::Contact3dGated`].
pub const DEFAULT_EPISTASIS_CONTACT_CUTOFF_A: f32 = 12.0;

/// Minimum sequence separation $|i - j| \ge 3$ for 3D contact-gated epistasis.
pub const MIN_EPISTASIS_SEQ_SEP: usize = 3;

/// Maximum number of candidate construct sequences evaluated in a single hoisted batch call (`RM-43`).
pub const MAX_CONSTRUCT_BATCH_SIZE: usize = 128;

/// Maximum candidate construct amino-acid length (`RM-43`, `INV-WAVE5-16CHAIN-16K-AUDIT-1`).
pub const MAX_CONSTRUCT_SEQ_LEN: usize = 16_384;

/// Maximum column span width $W = \text{col\_end} - \text{col\_start} + 1$ for windowed saturation mutagenesis (`RM-43`).
pub const MAX_DMS_WINDOW_COLS: u16 = 64;

/// Default inline top-$K$ cap for stabilizing single and double DMS mutants (`RM-43`).
pub const DEFAULT_DMS_TOP_K: usize = 16;

/// Smooth coverage damping pseudocount ($\kappa = 10.0$) applied to raw non-gap Mutual Information
/// $w_{ij} = N_{ij} / (N_{ij} + \kappa)$ prior to Dunn et al. (2008) Average Product Correction (`RM-51`).
pub const MI_COVERAGE_DAMPING_KAPPA: f64 = 10.0;

/// Symmetric Bayesian Dirichlet total pseudocount concentration ($\lambda = 1.0$) for
/// pairwise epistatic construct fitness scoring (`RM-52`).
pub const EPISTASIS_DIRICHLET_LAMBDA: f32 = 1.0;

/// Bayesian marginal-support damping pseudocount ($\kappa_{\text{supp}} = 2.0$) applied to
/// $w_{\text{supp}} = c_{\min} / (c_{\min} + \kappa_{\text{supp}})$ in pairwise epistasis (`INV-W3A-1`).
pub const EPISTASIS_MARGINAL_SUPPORT_KAPPA: f32 = 2.0;

/// Smooth $C^0$-continuity scale ($\tau_{\text{pmi}} = 0.5$ bits) ramping positive double-mutant
/// co-enrichment $r_{\text{mut}} = \text{PMI}(a',b') / (\text{PMI}(a',b') + \tau_{\text{pmi}})$ across
/// $\text{PMI}(a',b') = 0^+$ (`INV-W3A-1`).
pub const EPISTASIS_PMI_CONTINUITY_TAU: f32 = 0.5;

/// Minimum aligned pairwise identity (`90.0%`, matching `MIN_PARENT_FITNESS_IDENTITY_PCT`)
/// required for Mode 1 parent-anchored variant panel ranking (`INV-W3A-3`).
pub const MIN_BATCH_PARENT_IDENTITY_PCT: f32 = 90.0;

/// Minimum aligned clade homology identity (`30.0%`, `UniRef30` / Rost 1999 twilight-zone floor)
/// required to classify a batch candidate as aligned rather than an unaligned outlier (`INV-W3A-3`).
pub const MIN_BATCH_CLADE_HOMOLOGY_PCT: f32 = 30.0;

/// Minimum aligned identity to the cluster centroid (`15.0%`, matching `CladeConservationStatus::MIN_ALIGNED_IDENTITY_PCT`)
/// required for an explicit parent or `aligned_centroid_envelope` to pass clade validity (`INV-W3A-3`).
pub const MIN_BATCH_PARENT_CLADE_BRIDGE_PCT: f32 = 15.0;

mod batch_eval;
mod batch_frame;
mod contacts_csr;
mod dms_scan;
mod evaluator;
mod gemme;
pub mod indel_3d;
mod indel_hmm;
pub mod mpnn_ensemble;
mod msa_mi;
pub mod mutation_spec;
mod parent_projection;
mod parsers;
mod potts;
mod pvep_wire;
pub mod site_context;
mod types;

pub use self::batch_eval::*;
pub use self::batch_frame::{
    strip_non_homologous_terminal_cassette, strip_non_homologous_terminal_cassette_detailed,
};
pub use self::contacts_csr::*;
pub use self::evaluator::*;
pub use self::gemme::*;
pub use self::indel_3d::{
    INDEL_3D_CLOSURE_BITS_PER_A, INDEL_3D_DEL_CAVITY_BITS, INDEL_3D_DEL_MPNN_INFO_WEIGHT,
    INDEL_3D_INS_CHARGE_BURIAL_BITS, INDEL_3D_INS_HELIX_BREAKER_BITS_PER_KCAL,
    INDEL_3D_INS_SHEET_PRO_BITS, INDEL_3D_INS_STERIC_BITS, INDEL_3D_SS_DEL_EXTEND_FACTOR,
    INDEL_3D_SS_INS_EXTEND_FACTOR, INDEL_BOLTZMANN_BETA_BITS, Indel3dAtomSite, Indel3dBundle,
    Indel3dContext, IndelSsClass, LOG2_20_BITS, MAX_BOLTZMANN_REGISTERS,
    PACE_SCHOLTZ_HELIX_PROPENSITY_KCAL, TRANS_PEPTIDE_CA_CONTOUR_A, ZAMYATNIN_RESIDUE_VOLUMES_A3,
    indel_3d_fusion_weight, score_analytical_indel_edit_bits,
};
pub use self::indel_hmm::{
    ColumnIndelProfile, ColumnInsertionCounts, FlatMsaInsertionInput, HMM_OCC_CONCENTRATION,
    HMM_OCC_PRIOR_MATCH, HMM_PRIOR_DD, HMM_PRIOR_DM, HMM_PRIOR_II, HMM_PRIOR_IM, HMM_PRIOR_MD,
    HMM_PRIOR_MI, HMM_PRIOR_MM, HMM_TRANS_DIRICHLET_BETA,
    hoist_column_indel_profiles_from_flat_msa,
};
pub use self::mpnn_ensemble::{
    ADAPTIVE_FUSION_LONG_COIL_MIN_LEN, ADAPTIVE_FUSION_NEFF_HALF_SAT,
    ADAPTIVE_FUSION_ROST_TWILIGHT_ID, AsymmetricFusionTerms, BatchMpnnContext,
    CompartmentRedoxRegime, EpistasisSiteSafetyContext, MIN_MPNN_3D_COVERAGE_FRAC,
    MIN_MPNN_ENSEMBLE_SHARED_PAIRS, MIN_MPNN_ENSEMBLE_STD, MIN_MPNN_ENSEMBLE_WEIGHT_SUM,
    MPNN_3D_COIL_EXTEND_BITS, MPNN_3D_CORE_DEL_EXTEND_BITS, MPNN_3D_GAP_OPEN_BITS,
    MPNN_3D_UNANCHORED_CORE_SITE_BITS, Mpnn3dOnlyOptions, Mpnn3dSingleConstructResult,
    MpnnComplexConditioningMode, MpnnConditioningProvenance, MpnnEnsembleScale,
    MpnnMembranePriorMode, MpnnScaleInput, MsaFusionContext, MsaMpnnConstructInput,
    OXIDIZING_DMS_REDOX_CYS_NOTE, OptionalUnitQ8, SiteFusionBaseline, SiteFusionReliability,
    SiteMembraneContext, SiteStructuralConfidence, WtDeltaMpnnAblationScores, WtDeltaMpnnInput,
    adaptive_mpnn_weight, adaptive_mpnn_weight_with_conservation,
    apply_msa_plus_mpnn_to_construct_fitness, build_tm_helix_mask, estimate_table_gemme_w_epi,
    evaluate_mpnn_3d_only_batch, evaluate_mpnn_3d_only_batch_with_3d_options,
    evaluate_mpnn_3d_only_batch_with_options, evaluate_mpnn_3d_only_construct,
    evaluate_mpnn_3d_only_construct_with_options, mpnn_nats_to_bits, project_seq_mask_to_atoms,
    project_table_patch_conservation_to_atoms, scan_windowed_dms_mpnn_3d_only,
    scan_windowed_dms_mpnn_3d_only_with_extra_locks, scan_windowed_dms_mpnn_3d_only_with_safety,
};
pub use self::msa_mi::*;
pub use self::mutation_spec::{
    ExplicitParentEditAlignment, MAX_MUTATION_LABEL_BYTES, MaterializedMutationBatch,
    MutationEditOp, MutationSpecError, ParsedMutationSpec, RebasedExplicitCandWindow,
    apply_mutation_edits, materialize_mutation_specs, materialize_mutation_specs_with_edits,
    parse_mutation_spec,
};
pub use self::parent_projection::*;
pub use self::parsers::*;
pub use self::potts::*;
pub use self::pvep_wire::*;
pub use self::site_context::{
    BatchEvalResult, BatchLeaderboardMeta, BatchMpnn3dStatus, BatchMultiMutantMode,
    BatchOutlierKind, BatchVariantStatus, ConstructMutationEvent, MAX_SITE_CTX_SITES,
    PerResidue3dSiteTrack, Residue3dSiteEntry, ResidueBurialClass, ResidueDsspClass, Site1dFlags,
    SiteLigandPrefix, SmallAsciiTag, format_bounded_site_context,
};
pub use self::types::*;

/// Canonical deterministic comparator over `(severity_rank, shannon_entropy_bits, in_cofactor_contact)`
/// shared by viewport violation sorting and audit conservation defect prioritization.
///
/// Normalizes non-finite Shannon entropies (`NaN`, `±Inf`) to `f32::INFINITY` before `total_cmp`
/// so strict weak ordering holds across all floating-point inputs, ordering lower severity rank
/// first, then lower entropy (more conserved), then cofactor-contact sites ahead of non-contact sites.
#[inline]
#[must_use]
pub fn cmp_violation_priority_key<S: Copy + Ord>(
    a: (S, f32, bool),
    b: (S, f32, bool),
) -> core::cmp::Ordering {
    let norm_h = |h: f32| if h.is_finite() { h } else { f32::INFINITY };
    a.0.cmp(&b.0)
        .then_with(|| norm_h(a.1).total_cmp(&norm_h(b.1)))
        .then_with(|| (!a.2).cmp(&(!b.2)))
}

#[cfg(test)]
mod proptest_batch_frame;
#[cfg(test)]
mod proptest_dms_oracle;
#[cfg(test)]
mod proptest_indel_and_wire;
#[cfg(test)]
mod proptest_mutation_spec;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_variant_epistasis;

#[cfg(test)]
mod violation_priority_tests {
    use super::cmp_violation_priority_key;
    use core::cmp::Ordering;

    #[test]
    fn cmp_violation_priority_key_orders_severity_entropy_nan_and_cofactor() {
        // Lower severity rank comes first.
        assert_eq!(
            cmp_violation_priority_key((0u8, 2.0, false), (1u8, 0.0, true)),
            Ordering::Less
        );
        // Lower finite entropy comes first within same severity.
        assert_eq!(
            cmp_violation_priority_key((1u8, 0.1, false), (1u8, 0.5, true)),
            Ordering::Less
        );
        // NaN and ±Inf normalize to f32::INFINITY (after finite entropies, equal to each other).
        assert_eq!(
            cmp_violation_priority_key((1u8, 4.0, false), (1u8, f32::NAN, true)),
            Ordering::Less
        );
        assert_eq!(
            cmp_violation_priority_key((1u8, f32::NAN, true), (1u8, f32::NEG_INFINITY, false)),
            Ordering::Less
        );
        assert_eq!(
            cmp_violation_priority_key((1u8, f32::NAN, false), (1u8, f32::INFINITY, false)),
            Ordering::Equal
        );
        // Cofactor contact sites sort before non-contact sites at equal severity & entropy.
        assert_eq!(
            cmp_violation_priority_key((1u8, 0.2, true), (1u8, 0.2, false)),
            Ordering::Less
        );
    }
}
