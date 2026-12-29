//! Homology Search, Prosite Scan, & Metadata Facet Filtering (`pvault_query::reader::search`).

pub(crate) mod dp_refine;
mod evalue_policy;
mod prefilter;

#[cfg(test)]
mod tests;

pub use super::motif_and_facet_search::{ClusterFacetFilter, PrositeMemberHit, PrositeScanMode};
pub use crate::reader::lookup::{
    ColumnConstraint, DomainBrick, LookupQuery, ProteinDomainArchitecture, SequenceLookupRecord,
    evaluate_column_constraint, project_delta_columns,
};
pub(crate) use dp_refine::{
    LocalSeedClusterMeta, PoolingPass1PrefilterMode, PoolingPass1SearchSpec, PssmEnrichmentScope,
    PssmMemberEnrichConfig, build_member_enriched_query_pssm, run_pooling_pass1_search,
};

use crate::prosite::PrositePattern;
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::{
    AlignerScratch, CentroidAlignment, CompositionBiasMode, EValueThreshold, HomologSearchPassMode,
    KarlinAltschulStats, LocalSwPass1Profile, ScoringMode, StripedLocalSwPssmI16,
    TargetCompBiasMode, compute_local_composition_bias, homolog_centroid_len_bounds,
};
use pvault_core::simd::{MAX_I16_SCORE_ONLY_DP_LEN, StripedLocalSwProfileI32};
use pvault_core::types::{
    CentroidColSpan1, ClusterId, ConstructSpan1, EntropyBin, RawClusterMeta, Residue, SeqId,
    SequenceDelta, Span1, VaultEntityKind,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;
use roaring::RoaringBitmap;
use std::sync::OnceLock;

pub(super) const SHORTLIST_CAP_SINGLE_PASS: usize = 256;
pub(super) const SHORTLIST_CAP_TWO_PASS: usize = 4_096;
pub(super) const SHORTLIST_CAP_SPARSE_QUERY: usize = 8_192;
pub(super) const GIANT_QUERY_DP_LEN_THRESHOLD: usize = 2_048;
pub(super) const ULTRA_GIANT_QUERY_DP_LEN_THRESHOLD: usize = 4_096;
pub(super) const SHORTLIST_CAP_GIANT_PASS1: usize = 512;
pub(super) const SHORTLIST_CAP_GIANT_SPARSE_PASS2: usize = 1_024;
pub(super) const SHORTLIST_CAP_ULTRA_GIANT_PASS1: usize = 256;
pub(super) const SHORTLIST_CAP_ULTRA_GIANT_SPARSE_PASS2: usize = 512;

/// Closed length-tier ADT bounding Pass-1 and Pass-2 DP shortlist budgets on giant (`> 2,048 aa`)
/// queries while preserving `<= 2,048 aa` sensitivity unchanged (`INV-GIANT-QUERY-CAP-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GiantQueryBudgetTier {
    StandardLe2048 = 0,
    Long2049To4096 = 1,
    UltraLongGt4096 = 2,
}

impl GiantQueryBudgetTier {
    #[inline]
    #[must_use]
    pub const fn from_query_len(query_len: usize) -> Self {
        if query_len <= GIANT_QUERY_DP_LEN_THRESHOLD {
            Self::StandardLe2048
        } else if query_len <= ULTRA_GIANT_QUERY_DP_LEN_THRESHOLD {
            Self::Long2049To4096
        } else {
            Self::UltraLongGt4096
        }
    }

    #[inline]
    #[must_use]
    pub const fn pass1_cap(self, pass_mode: HomologSearchPassMode) -> usize {
        match pass_mode {
            HomologSearchPassMode::SinglePassFast => SHORTLIST_CAP_SINGLE_PASS,
            HomologSearchPassMode::TwoPassAdaptive
            | HomologSearchPassMode::TwoPassForced
            | HomologSearchPassMode::ThreePassIterative => match self {
                Self::StandardLe2048 => SHORTLIST_CAP_TWO_PASS,
                Self::Long2049To4096 => SHORTLIST_CAP_GIANT_PASS1,
                Self::UltraLongGt4096 => SHORTLIST_CAP_ULTRA_GIANT_PASS1,
            },
        }
    }

    #[inline]
    #[must_use]
    pub const fn pass2_sparse_cap(self, pass_mode: HomologSearchPassMode) -> usize {
        let base = self.pass1_cap(pass_mode);
        let sparse = match self {
            Self::StandardLe2048 => SHORTLIST_CAP_SPARSE_QUERY,
            Self::Long2049To4096 => SHORTLIST_CAP_GIANT_SPARSE_PASS2,
            Self::UltraLongGt4096 => SHORTLIST_CAP_ULTRA_GIANT_SPARSE_PASS2,
        };
        if base > sparse { base } else { sparse }
    }

    #[inline]
    #[must_use]
    pub const fn orphan_fallback_top_k(self) -> usize {
        match self {
            Self::StandardLe2048 => 1_024,
            Self::Long2049To4096 => 256,
            Self::UltraLongGt4096 => 128,
        }
    }
}
pub(super) const SPARSE_PASS1_HIT_THRESHOLD: usize = 128;
pub(super) const MAX_PASS1_PROFILE_POOL: usize = 512;
pub(super) const MAX_PASS1_PROFILE_SEEDS: usize = 64;
pub(super) const MAX_PASS2_SYNCMER_SEEDS: usize = 32;
pub(super) const MAX_PASS2_COHORT_SIZE: usize = 8;
pub(super) const MAX_PASS2_COHORT_BUCKETS: usize = 256;
pub(super) const MAX_PASS2_STAGE1_CANDIDATES: usize = 131_072;
pub(super) const PASS2_TWILIGHT_MIN_PCT_ID: u8 = 10;
pub(super) const PASS2_TWILIGHT_MIN_QUERY_COV: u8 = 40;
pub(super) const PASS2_TWILIGHT_MIN_COV: u8 = 50;
pub(super) const PASS2_DEEP_TWILIGHT_MAX_E_VALUE: f64 = 1.0e-3;
pub(super) const PASS2_TWILIGHT_MAX_E_VALUE: f64 = 1.0e-1;
pub(super) const PASS2_SHORT_QUERY_MAX_E_VALUE: f64 = 10.0;
pub(super) const MULTIDOMAIN_UNIT_MAX_E_VALUE: f64 = 1.0e-3;
pub(super) const MAX_REPEATS_PER_CLUSTER: usize = 8;
pub(super) const MAX_UNCOVERED_DOMAIN_SPANS: usize = 4;
pub(super) const MIN_UNCOVERED_DOMAIN_LEN: usize = 40;

/// Canonical PSI-BLAST / `MMseqs2` profile inclusion E-value ceiling (`1e-3`, Altschul et al.
/// 1997; Steinegger & Söding 2017; Mirdita et al. 2022) strictly enforced on Pass-3 and
/// Post-A2 follow-up seed centroids to prevent iterative profile drift (`INV-PASS3-ANTI-DRIFT-2`).
pub(super) const PASS3_PROFILE_INCLUSION_MAX_E_VALUE: f64 = 1.0e-3;

/// Canonical `AlphaFold2` / `ColabFold` folding-saturation diversity threshold (`Meff_80 >= 100`,
/// Morcos et al. 2011; Ekeberg et al. 2013; Jumper et al. 2021; Mirdita et al. 2022) below which
/// conditional iterative Pass 3 activates (`INV-PASS3-CONDITIONAL-MEFF-1`).
pub(super) const PASS3_SATURATION_MEFF80_THRESHOLD: f32 = 100.0;

/// Short-domain query length boundary (`<= 120 aa`) where open-syncmer (`k = 7`) sparsity permits
/// a secondary shallow-short Pass-3 trigger when unique qualified clusters `< 400` and
/// `centroid_meff_80 < 150.0` (`INV-PASS3-CONDITIONAL-MEFF-1`).
pub(super) const PASS3_SHORT_QUERY_MAX_LEN: usize = 120;

/// Maximum unique `E <= 1e-3` cluster count for the shallow-short (`L <= 120 aa`) Pass-3 trigger,
/// cleanly skipping deeply saturated short families (`1UBQ`, `1APS`, `2CRE_A`).
pub(super) const PASS3_SHORT_QUERY_SHALLOW_CLUSTERS: usize = 400;

/// Elevated `centroid_meff_80` ceiling (`150.0`) paired with [`PASS3_SHORT_QUERY_SHALLOW_CLUSTERS`]
/// strictly on short (`L <= 120 aa`) queries.
pub(super) const PASS3_SHORT_QUERY_MEFF80_THRESHOLD: f32 = 150.0;

/// Maximum strided cluster centroids projected into the flat L2-resident Ekeberg `Meff_80` matrix
/// during conditional Pass-3 saturation checking (`<= 64 KiB`, zero `.pvpack` I/O).
pub(super) const PASS3_MEFF_SAMPLE_CAP: usize = 256;

/// Maximum strided query columns projected into the flat L2-resident Ekeberg `Meff_80` matrix
/// (`<= 256 * 256 = 64 KiB` even on `4,096 aa` giant queries).
pub(super) const PASS3_MEFF_MAX_COLS: usize = 256;

/// Under recall-maximizing [`HomologSearchPassMode::TwoPassForced`] (`colabfold` `uniref.a3m`,
/// `pair.a3m` Stage 1, `pvault search --pass-mode two_pass`), Pass 3 executes whenever unique
/// `E`-qualified cluster depth is `< 512`, OR total member count across the top `512` qualified
/// clusters is `< 10_000`, OR qualified cluster count is `< 2_048` and Pass 2 introduced at least
/// `10%` newly qualified unique clusters (canonical PSI-BLAST non-converged frontier criterion,
/// Altschul et al. 1997), while skipping already-saturated/converged giant families at `0 ms`.
pub(super) const PASS3_FORCED_SATURATION_CLUSTERS: usize = 512;
pub(super) const PASS3_FORCED_SATURATION_MEMBERS: u32 = 10_000;
pub(super) const PASS3_FORCED_MAX_CLUSTERS: usize = 2_048;

/// Returns `true` iff `hit` satisfies the fail-closed canonical Pass-3 profile inclusion gate
/// (`finite`, `>= 0.0`, `<= max_e_value`; `INV-PASS3-ANTI-DRIFT-2`).
#[inline]
#[must_use]
pub(super) fn is_pass3_profile_qualified(hit: &TransitiveClusterHit, max_e_value: f64) -> bool {
    hit.e_value.is_finite()
        && hit.e_value >= 0.0
        && max_e_value.is_finite()
        && max_e_value >= 0.0
        && hit.e_value <= max_e_value
}

/// Returns `true` iff two 1-based inclusive query spans `[s_a, e_a]` and `[s_b, e_b]`
/// overlap by more than `max_slack_aa` residues or `>= 20%` of the shorter span.
#[inline]
#[must_use]
pub(crate) fn spans_1based_overlap(a: (u16, u16), b: (u16, u16), max_slack_aa: usize) -> bool {
    let (s_a, e_a) = (usize::from(a.0), usize::from(a.1));
    let (s_b, e_b) = (usize::from(b.0), usize::from(b.1));
    if e_a == 0 || e_b == 0 || e_a < s_a || e_b < s_b {
        return false;
    }
    let ov_start = s_a.max(s_b);
    let ov_end = e_a.min(e_b);
    if ov_end < ov_start {
        return false;
    }
    let ov = ov_end - ov_start + 1;
    let min_len = (e_a - s_a + 1).min(e_b - s_b + 1);
    ov > max_slack_aa || ov * 5 >= min_len
}

#[inline]
#[must_use]
pub fn spans1_overlap<S>(a: Span1<S>, b: Span1<S>, max_slack_aa: usize) -> bool {
    spans_1based_overlap(
        (a.start_1based(), a.end_1based()),
        (b.start_1based(), b.end_1based()),
        max_slack_aa,
    )
}

/// Returns `true` iff an unindexed/short-query centroid scan is bounded within `gate` clusters
/// (either `view.num_clusters() <= gate` or `candidate_seqs` narrows matching distinct clusters to
/// `<= gate`) in $O(\min(K, \text{gate}) \cdot \log N)$ without scanning `CentroidArena`
/// (`INV-SEARCH-BOUNDED-SCAN-1`).
#[must_use]
pub fn is_bounded_cluster_scan_scope(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    candidate_seqs: Option<&RoaringBitmap>,
    gate: usize,
) -> bool {
    !matches!(
        dp_refine::classify_cluster_scan_scope(view, candidate_seqs, gate),
        dp_refine::NarrowedClusterScan::UnboundedLargeVault
    )
}

#[inline]
#[must_use]
pub(crate) fn select_strided_indices_pub(len: usize, quota: usize) -> Vec<usize> {
    select_strided_indices(len, quota)
}

#[inline]
pub(super) fn select_strided_indices(len: usize, quota: usize) -> Vec<usize> {
    let q = quota.min(len);
    if q == 0 {
        return Vec::new();
    }
    if q == len {
        return (0..len).collect();
    }
    if q == 1 {
        return vec![0];
    }
    let mut out = Vec::with_capacity(q);
    let m_minus_1 = (len - 1) as u64;
    let q_minus_1 = (q - 1) as u64;
    let mut last_idx: Option<usize> = None;
    for i in 0..q {
        let raw_idx = usize::try_from(((i as u64) * m_minus_1) / q_minus_1).unwrap_or(len - 1);
        let idx = last_idx.map_or(raw_idx, |prev| raw_idx.max(prev + 1));
        if idx >= len {
            break;
        }
        out.push(idx);
        last_idx = Some(idx);
    }
    out
}

/// Summary of a transitive homolog search match against a cluster centroid + its projected members.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitiveClusterHit {
    pub cluster_id: ClusterId,
    pub centroid_seq_id: SeqId,
    pub alignment_score: i32,
    pub bit_score: f32,
    pub e_value: f64,
    pub pct_id_to_query: u8,
    pub pct_id_aligned: u8,
    pub core_pct_id: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    pub query_span: ConstructSpan1,
    pub centroid_span: CentroidColSpan1,
    pub centroid_len: u16,
    pub member_count: u32,
    pub aln_len: u32,
    pub matches_1d: u16,
    pub mismatches_1d: u16,
    pub gap_opens: u16,
    pub cigar: String,
    pub query_to_centroid: SequenceDelta,
}

/// Pre-aligned homologous centroid seed (`(residues, query_to_centroid_delta, pct_id_aligned, member_count)`)
/// extracted from Section 3 `CentroidArena` for cross-vault Pass 2 profile transfer (`INV-CF-CROSS-VAULT-PROFILE-1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedCentroidEntry {
    pub residues: Vec<Residue>,
    pub query_to_centroid: SequenceDelta,
    pub pct_id_aligned: u8,
    pub member_count: u32,
}

/// Maximum Karlin-Altschul E-value (`1e-2`) permitted for any widened multi-domain host hit
/// (`centroid_len > native_max_centroid_len`) across Pass 1b, Pass 2, Pass 3, and A2
/// (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
pub const EXCISED_HOST_MAX_E_VALUE: f64 = 1e-2;

/// Statistically verified twilight Karlin-Altschul E-value ceiling (`1e-3`, canonical `PSI-BLAST`
/// / `MMseqs2` / `ColabFold` profile inclusion threshold: Altschul et al. 1997; Steinegger &
/// Söding 2017; Mirdita et al. 2022) below which excised-domain host containment relaxes the
/// length-linear `0.45 bits/col` density floor down to [`MIN_HOST_TWILIGHT_BITS_PER_COL_CENTI`]
/// (`0.25 bits/col`) so genuine distant homologs on `L >= 100 aa` excised domains are not
/// exponentially suppressed while marginal `1e-3 < E <= 1e-2` host hits still require `>= 0.45 bits/col`.
pub const EXCISED_HOST_VERIFIED_TWILIGHT_MAX_E_VALUE: f64 = 1e-3;

/// Minimum Karlin-Altschul bit density (`25` = `0.25 bits/col`, BLOSUM30 information-content floor,
/// Altschul 1991) required for verified-twilight (`E <= 1e-5`) widened multi-domain host hits to
/// block compositionally flat low-complexity sponges on long domains.
pub const MIN_HOST_TWILIGHT_BITS_PER_COL_CENTI: u8 = 25;

/// Worst-case widened-host DP cell budget for disjoint Pass-1b host containment, bounding latency
/// smoothly on long (`300..2,047 aa`) sparse/orphan queries while preserving full recall on
/// `<= 200 aa` excised domains (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
pub(super) const WIDENED_HOST_PASS1_CELL_BUDGET: u64 = 1_600_000_000;

/// Worst-case widened-host DP cell budget for sparse Pass-2b/3b host profile refinement.
pub(super) const WIDENED_HOST_PASS2_SPARSE_CELL_BUDGET: u64 = 3_200_000_000;

/// Computes the monotonic DP-cell-budgeted shortlist cap for widened multi-domain host passes
/// (`active_host_containment.is_some() && max_centroid_len > native_max_centroid_len`).
/// Cohesive `Copy` parameter bundle for [`widened_host_shortlist_cap`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct HostShortlistBudget {
    pub query_len: usize,
    pub native_max_centroid_len: u16,
    pub max_host_len: u16,
    pub cell_budget: u64,
    pub min_cap: usize,
    pub native_cap: usize,
}

#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Clamped to <= native_cap (<= 8_192), strictly fitting in usize on all 32/64-bit targets"
)]
pub(super) const fn widened_host_shortlist_cap(budget: HostShortlistBudget) -> usize {
    if budget.query_len == 0 || budget.native_cap <= budget.min_cap {
        return budget.native_cap;
    }
    let avg_host_len = u64::midpoint(
        budget.native_max_centroid_len as u64,
        budget.max_host_len as u64,
    );
    let lane_factor: u64 = if budget.query_len > MAX_I16_SCORE_ONLY_DP_LEN {
        2
    } else {
        1
    };
    let cells_per_cand = (budget.query_len as u64)
        .saturating_mul(if avg_host_len > 0 { avg_host_len } else { 1 })
        .saturating_mul(lane_factor);
    let denom = if cells_per_cand > 0 {
        cells_per_cand
    } else {
        1
    };
    let budget_cap = budget.cell_budget / denom;
    let clamped_u64 = if budget_cap < (budget.min_cap as u64) {
        budget.min_cap as u64
    } else if budget_cap > (budget.native_cap as u64) {
        budget.native_cap as u64
    } else {
        budget_cap
    };
    clamped_u64 as usize
}

/// Vault entity-kind scope eligible for adaptive excised-domain multi-domain host containment
/// (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExcisedHostVaultScope {
    /// Restricts adaptive host expansion strictly to [`VaultEntityKind::FullLengthProtein`] vaults
    /// (`uniref30`, `sprot`, `colabfold_envdb`), keeping `pfam_a` (`DomainSlice`) at `0 ns` overhead.
    FullLengthProteinOnly,
    /// Permits adaptive host expansion across both `FullLengthProtein` and `DomainSlice` vaults.
    AnyVaultEntityKind,
}

const _: () = assert!(core::mem::size_of::<ExcisedHostVaultScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExcisedHostVaultScope>>() == 1);

impl ExcisedHostVaultScope {
    #[inline]
    #[must_use]
    pub const fn allows(self, kind: VaultEntityKind) -> bool {
        match self {
            Self::FullLengthProteinOnly => matches!(kind, VaultEntityKind::FullLengthProtein),
            Self::AnyVaultEntityKind => true,
        }
    }
}

/// Configuration for adaptive excised-domain multi-domain host containment inside
/// `pvault-query::reader::search` (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExcisedHostContainmentConfig {
    /// Vault entity kinds eligible for Pass-1b host expansion.
    pub vault_scope: ExcisedHostVaultScope,
    /// Upper centroid length ceiling for multi-domain hosts (`<= 4_096`).
    pub max_host_len: u16,
    /// Native Pass-1 cluster count below which disjoint Pass-1b host expansion triggers.
    pub trigger_min_clusters: u16,
    /// Native Pass-1 summed `member_count` below which disjoint Pass-1b host expansion triggers.
    pub trigger_min_members: u32,
    /// Minimum query coverage (`%`) required on widened host hits (`centroid_len > native_max`).
    pub min_host_query_cov: u8,
    /// Minimum Karlin-Altschul bit density in hundredths of bits per aligned column (`45` = `0.45`).
    pub min_host_bits_per_col_centi: u8,
    /// Query-length ceiling (`<= 256 aa` on `COLABFOLD_DEFAULT`, `0` on `DISCOVERY_AND_AUDIT_DEFAULT`)
    /// below which recall-maximizing `TwoPassForced | ThreePassIterative` unconditionally runs
    /// disjoint Phase-B multi-domain host containment after Phase A completes
    /// (`INV-SEARCH-MODULAR-HOST-CONTAINMENT-2`; Bashton & Chothia 2007; Ekman et al. 2005).
    pub modular_domain_unconditional_max_len: u16,
}

impl ExcisedHostContainmentConfig {
    /// Canonical preset for `ColabFold` unpaired MSA & multimer pairing (`uniref30`, `envdb`).
    pub const COLABFOLD_DEFAULT: Self = Self {
        vault_scope: ExcisedHostVaultScope::FullLengthProteinOnly,
        max_host_len: 4_096,
        trigger_min_clusters: 64,
        trigger_min_members: 4_000,
        min_host_query_cov: 50,
        min_host_bits_per_col_centi: 45,
        modular_domain_unconditional_max_len: 256,
    };

    /// Canonical preset for 4-surface homolog discovery (CLI, MCP, REST/Web, SDK) & Construct Audit.
    pub const DISCOVERY_AND_AUDIT_DEFAULT: Self = Self {
        vault_scope: ExcisedHostVaultScope::FullLengthProteinOnly,
        max_host_len: 4_096,
        trigger_min_clusters: 16,
        trigger_min_members: 256,
        min_host_query_cov: 50,
        min_host_bits_per_col_centi: 45,
        modular_domain_unconditional_max_len: 0,
    };

    #[inline]
    #[must_use]
    pub const fn is_eligible_for_query(
        self,
        query_len: usize,
        entity_kind: VaultEntityKind,
    ) -> bool {
        query_len > 0
            && homolog_centroid_len_bounds(query_len).1 < self.max_host_len
            && self.vault_scope.allows(entity_kind)
    }

    #[inline]
    #[must_use]
    pub fn hits_are_sparse(self, hits: &[TransitiveClusterHit]) -> bool {
        if hits.len() < usize::from(self.trigger_min_clusters) {
            return true;
        }
        let total_members: usize = hits
            .iter()
            .fold(0usize, |acc, h| acc.saturating_add(h.member_count as usize));
        total_members < (self.trigger_min_members as usize)
    }
}

/// Closed policy controlling Stage-0/1 centroid length bounds and adaptive excised-domain host
/// containment (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CentroidLengthPolicy {
    /// Enforces exact `homolog_centroid_len_bounds(query_len)` (`[40%..200%]`), zero host expansion.
    StrictNativeBounds,
    /// Runs native `2 * L` Pass 1 first (`0 ns` overhead when sufficient), widening disjointly to
    /// `(native_max + 1)..=max_host_len` before Pass 2 when sparse on eligible excised queries.
    AdaptiveExcisedHostContainment(ExcisedHostContainmentConfig),
    /// Explicit `(min_len, max_len)` bounds (post-filter-gated callers & tests).
    ExplicitBounds { min_len: u16, max_len: u16 },
}

/// Parameters controlling statistical & entropy-weighted homology search.
#[derive(Clone, Debug)]
pub struct HomologSearchParams<'a> {
    pub min_pct_id: u8,
    pub min_cov: u8,
    pub max_e_value: Option<EValueThreshold>,
    pub comp_bias: CompositionBiasMode,
    pub scoring_mode: ScoringMode,
    pub pass_mode: HomologSearchPassMode,
    pub candidate_seqs: Option<&'a RoaringBitmap>,
    pub external_seed_centroids: &'a [SeedCentroidEntry],
    /// Centroid length bounds and adaptive excised-domain multi-domain host containment policy
    /// (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
    pub centroid_len_policy: CentroidLengthPolicy,
}

impl<'a> HomologSearchParams<'a> {
    /// Canonical MSA-parity homolog search preset unifying 4-surface discovery (CLI, MCP, REST,
    /// `VaultService`) and `ColabFold` (`INV-E59-SEARCH-SSOT-1`).
    ///
    /// Uses `TwoPassForced`, `ExcisedHostContainmentConfig::COLABFOLD_DEFAULT`,
    /// `CompositionBiasMode::LocalSlidingWindow20`, and `ScoringMode::StandardBlosum62`.
    #[inline]
    #[must_use]
    pub const fn msa_parity_default() -> Self {
        Self {
            min_pct_id: 20,
            min_cov: 0,
            max_e_value: None,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            scoring_mode: ScoringMode::StandardBlosum62,
            pass_mode: HomologSearchPassMode::TwoPassForced,
            candidate_seqs: None,
            external_seed_centroids: &[],
            centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
                ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
            ),
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_min_pct_id(mut self, min_pct_id: u8) -> Self {
        self.min_pct_id = if min_pct_id > 100 { 100 } else { min_pct_id };
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_min_cov(mut self, min_cov: u8) -> Self {
        self.min_cov = if min_cov > 100 { 100 } else { min_cov };
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_max_e_value(mut self, max_e_value: Option<EValueThreshold>) -> Self {
        self.max_e_value = max_e_value;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_pass_mode(mut self, pass_mode: HomologSearchPassMode) -> Self {
        self.pass_mode = pass_mode;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_comp_bias(mut self, comp_bias: CompositionBiasMode) -> Self {
        self.comp_bias = comp_bias;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_candidate_seqs(mut self, candidate_seqs: Option<&'a RoaringBitmap>) -> Self {
        self.candidate_seqs = candidate_seqs;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_external_seed_centroids(
        mut self,
        external_seed_centroids: &'a [SeedCentroidEntry],
    ) -> Self {
        self.external_seed_centroids = external_seed_centroids;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_centroid_len_policy(
        mut self,
        centroid_len_policy: CentroidLengthPolicy,
    ) -> Self {
        self.centroid_len_policy = centroid_len_policy;
        self
    }

    /// Returns sanitized initial `(min_centroid_len, max_centroid_len)` bounds for `query_len`.
    #[inline]
    #[must_use]
    pub const fn resolved_centroid_len_bounds(&self, query_len: usize) -> (u16, u16) {
        match self.centroid_len_policy {
            CentroidLengthPolicy::ExplicitBounds { min_len, max_len } => {
                let lo = if min_len < 1 { 1 } else { min_len };
                let hi = if max_len < lo { lo } else { max_len };
                (lo, hi)
            }
            CentroidLengthPolicy::StrictNativeBounds
            | CentroidLengthPolicy::AdaptiveExcisedHostContainment(_) => {
                homolog_centroid_len_bounds(query_len)
            }
        }
    }
}

/// Returns `true` iff `[s0..e0)` has at least `clamp(span_len / 4, 1, 16)` columns with depth
/// strictly below `target`.
#[inline]
#[must_use]
pub(crate) fn span_has_column_deficit(
    col_depth: &[u32],
    s0: usize,
    e0: usize,
    target: u32,
) -> bool {
    let q_len = col_depth.len();
    let s = s0.min(q_len);
    let e = e0.min(q_len);
    let span_len = e.saturating_sub(s);
    if span_len == 0 {
        return false;
    }
    let min_deficit = (span_len / 4).clamp(1, 16);
    let mut deficit = 0usize;
    for &d in &col_depth[s..e] {
        if d < target {
            deficit += 1;
            if deficit >= min_deficit {
                return true;
            }
        }
    }
    false
}

/// Computes exact per-column cluster-unit depths over `spans` via an $O(N + L)$ difference array.
fn compute_span_col_depths(query_len: usize, spans: &[(usize, usize)]) -> Vec<u32> {
    let mut diff = vec![0i64; query_len + 1];
    for &(s0, e0) in spans {
        if s0 < e0 {
            diff[s0] += 1;
            diff[e0] -= 1;
        }
    }
    let mut depth = vec![0u32; query_len];
    let mut acc = 0i64;
    for col in 0..query_len {
        acc += diff[col];
        depth[col] = u32::try_from(acc.max(0)).unwrap_or(u32::MAX);
    }
    depth
}

/// Computes the next strictly monotonic waterfill target level across unkept spans.
fn next_span_waterfill_level(
    spans: &[(usize, usize)],
    kept: &[bool],
    col_depth: &[u32],
    level: u32,
    step: u32,
    effective_diff: u32,
) -> Option<u32> {
    if level >= effective_diff {
        return None;
    }
    let mut next_min = u32::MAX;
    for (idx, &(s0, e0)) in spans.iter().enumerate() {
        if kept[idx] || s0 >= e0 {
            continue;
        }
        for &d in &col_depth[s0..e0] {
            next_min = next_min.min(d);
        }
    }
    if next_min >= effective_diff {
        return None;
    }
    Some(
        next_min
            .saturating_add(step)
            .max(level.saturating_add(step))
            .min(effective_diff),
    )
}

/// Generic cluster-unit (`weight = 1`, exact `MMseqs2 filterresult --diff 1000`) progressive
/// per-column water-filling truncation preserving up to `locked_prefix_len` leading exact-member
/// anchors while seeding column depth from them (`INV-CF-PERCOL-DIFF-BALANCER-1`,
/// `INV-E59-SEARCH-SSOT-1`, `INV-SEARCH-CLUSTER-DIFF-7`).
///
/// Uses an $O(N + L)$ difference-array pre-pass that reduces directly to `items.truncate(max_items)`
/// whenever the leading `max_items` already cover every column to `min(effective_diff, total_depth)`,
/// and tracks live coverable column deficit per waterfill level for early exit.
pub fn select_column_balanced_by_span<T, F>(
    query_len: usize,
    items: &mut Vec<T>,
    max_items: usize,
    locked_prefix_len: usize,
    span_of: F,
) where
    F: Fn(&T) -> ConstructSpan1,
{
    if items.len() <= max_items {
        return;
    }
    if query_len == 0 || max_items == 0 {
        items.truncate(max_items);
        return;
    }
    let effective_diff =
        dp_refine::MMSEQS_SEARCH_DIFF.min(u32::try_from(max_items).unwrap_or(u32::MAX));
    let spans: Vec<(usize, usize)> = items
        .iter()
        .map(|item| {
            let span = span_of(item);
            (
                usize::from(span.start_1based() - 1).min(query_len),
                usize::from(span.end_1based()).min(query_len),
            )
        })
        .collect();
    let total_col_depth = compute_span_col_depths(query_len, &spans);
    let prefix_col_depth = compute_span_col_depths(query_len, &spans[..max_items]);
    if prefix_col_depth
        .iter()
        .zip(&total_col_depth)
        .all(|(&p, &t)| p >= effective_diff.min(t))
    {
        items.truncate(max_items);
        return;
    }

    let mut col_depth = vec![0u32; query_len];
    let mut kept = vec![false; items.len()];
    let mut kept_count = 0usize;
    let locked = locked_prefix_len.min(max_items).min(items.len());
    for idx in 0..locked {
        kept[idx] = true;
        kept_count += 1;
        let (s0, e0) = spans[idx];
        for slot in &mut col_depth[s0..e0] {
            *slot = slot.saturating_add(1);
        }
    }

    let step = (effective_diff / 32).max(1);
    let mut level = next_span_waterfill_level(&spans, &kept, &col_depth, 0, step, effective_diff)
        .unwrap_or(effective_diff);

    while kept_count < max_items {
        let mut remaining_coverable = col_depth
            .iter()
            .zip(&total_col_depth)
            .filter(|&(&d, &tot)| d < level && d < tot)
            .count();
        for idx in locked..items.len() {
            if kept_count >= max_items || remaining_coverable == 0 {
                break;
            }
            if kept[idx] {
                continue;
            }
            let (s0, e0) = spans[idx];
            if span_has_column_deficit(&col_depth, s0, e0, level) {
                kept[idx] = true;
                kept_count += 1;
                for col in s0..e0 {
                    let cap = level.min(total_col_depth[col]);
                    let was_deficit = col_depth[col] < cap;
                    col_depth[col] = col_depth[col].saturating_add(1);
                    if was_deficit && col_depth[col] >= cap {
                        remaining_coverable = remaining_coverable.saturating_sub(1);
                    }
                }
            }
        }
        let Some(next_level) =
            next_span_waterfill_level(&spans, &kept, &col_depth, level, step, effective_diff)
        else {
            break;
        };
        level = next_level;
    }

    for flag in kept.iter_mut().skip(locked) {
        if kept_count >= max_items {
            break;
        }
        if !*flag {
            *flag = true;
            kept_count += 1;
        }
    }
    let mut keep_iter = kept.into_iter();
    items.retain(|_| keep_iter.next().unwrap_or(false));
}

/// Retains up to `max_clusters` matched clusters using canonical cluster-unit per-column `--diff`
/// (`MMSEQS_SEARCH_DIFF = 1_000`) progressive water-filling so lower-scoring standalone
/// minor-domain clusters are preserved when a giant superfamily exceeds `max_clusters`
/// (`INV-CF-PERCOL-DIFF-BALANCER-1`, `INV-E59-SEARCH-SSOT-1`, `INV-SEARCH-CLUSTER-DIFF-7`).
pub fn select_column_balanced_clusters(
    query_len: usize,
    matched_clusters: &mut Vec<TransitiveClusterHit>,
    max_clusters: usize,
) {
    select_column_balanced_by_span(query_len, matched_clusters, max_clusters, 0, |hit| {
        hit.query_span
    });
}

impl Default for HomologSearchParams<'_> {
    fn default() -> Self {
        Self {
            min_pct_id: 20,
            min_cov: 0,
            max_e_value: None,
            comp_bias: CompositionBiasMode::Disabled,
            scoring_mode: ScoringMode::StandardBlosum62,
            pass_mode: HomologSearchPassMode::SinglePassFast,
            candidate_seqs: None,
            external_seed_centroids: &[],
            centroid_len_policy: CentroidLengthPolicy::StrictNativeBounds,
        }
    }
}

/// Zero-cost packed Stage 0 Syncmer cluster candidate vote (`(cluster_id << 8) | votes`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PackedClusterVote(u64);

impl PackedClusterVote {
    /// Packs `cluster_id` in the upper 32 bits (`bits 8..40`) and `votes` in the low 8 bits (`bits 0..8`).
    #[inline]
    #[must_use]
    pub const fn pack(cluster_id: u32, votes: u8) -> Self {
        Self(((cluster_id as u64) << 8) | (votes as u64))
    }

    /// Extracts the 32-bit `cluster_id` (`bits 8..40`).
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "upper bits hold u32 ClusterId"
    )]
    pub const fn cluster_id(self) -> u32 {
        (self.0 >> 8) as u32
    }

    /// Extracts the 8-bit `votes` weight (`bits 0..8`).
    #[inline]
    #[must_use]
    pub const fn votes(self) -> u8 {
        (self.0 & 0xFF) as u8
    }
}

/// Coalesced Stage 0 Syncmer cluster candidate with accumulated vote count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage0ClusterCandidate {
    pub cluster_id: u32,
    pub votes: u8,
}

pub trait VaultSearchExt<S: VaultStorage> {
    fn scan_centroids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap;

    fn scan_centroid_seq_ids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap;

    fn scan_cluster_members_prosite(
        &self,
        cluster_id: ClusterId,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Vec<PrositeMemberHit>>;

    fn search_homologous_clusters(
        &self,
        query: &[Residue],
        min_pct_id: u8,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit>;

    fn search_homologous_clusters_with_params(
        &self,
        query: &[Residue],
        params: &HomologSearchParams<'_>,
    ) -> Vec<TransitiveClusterHit>;

    fn search_audit_homologous_clusters(
        &self,
        query: &[Residue],
        explicit_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit>;

    /// Executes [`Self::search_audit_homologous_clusters`] and additionally returns whether every
    /// emitted hit originated strictly from full-query Pass-1 BLOSUM62 `LocalSlidingWindow20` local
    /// SW without Pass-2/3/A2 fallbacks, explicit-cluster semi-global fallbacks, or sub-window
    /// multidomain additions (`INV-LANE7-STAGE1-REUSE-1`).
    fn search_audit_homologous_clusters_with_provenance(
        &self,
        query: &[Residue],
        explicit_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (Vec<TransitiveClusterHit>, bool) {
        (
            self.search_audit_homologous_clusters(query, explicit_cid, pass_mode, candidate_seqs),
            false,
        )
    }

    fn extract_seed_centroids(
        &self,
        query: &[Residue],
        hits: &[TransitiveClusterHit],
        max_seeds: usize,
    ) -> Vec<SeedCentroidEntry>;

    fn filter_cluster_members(
        &self,
        cluster_id: ClusterId,
        filter: &ClusterFacetFilter<'_>,
    ) -> anyhow::Result<RoaringBitmap>;
}

/// Borrowed execution context for two-stage homology search across `CentroidArena`.
pub(super) struct HomologSearchContext<'a, S: VaultStorage> {
    pub(super) reader: &'a VaultReader<S>,
    pub(super) query: &'a [Residue],
    pub(super) full_query_len: usize,
    pub(super) full_query_len_u16: u16,
    pub(super) params: &'a HomologSearchParams<'a>,
    pub(super) min_centroid_len: u16,
    pub(super) max_centroid_len: u16,
    pub(super) native_max_centroid_len: u16,
    pub(super) active_host_containment: Option<ExcisedHostContainmentConfig>,
    pub(super) enforce_len_bounds_on_small_vault: bool,
    pub(super) db_total_residues: u64,
    pub(super) db_num_seqs: u64,
    pub(super) query_comp_bias: Vec<i8>,
    pub(super) query_striped_local_sw_i16: OnceLock<Option<StripedLocalSwPssmI16>>,
    pub(super) query_striped_local_sw_i32: OnceLock<Option<StripedLocalSwProfileI32>>,
}

impl<'a, S: VaultStorage> HomologSearchContext<'a, S> {
    pub(super) fn new(
        reader: &'a VaultReader<S>,
        query: &'a [Residue],
        params: &'a HomologSearchParams<'a>,
    ) -> Self {
        let bounds = params.resolved_centroid_len_bounds(query.len());
        Self::new_with_bounds_and_full_len(reader, query, params, bounds, query.len())
    }

    pub(super) fn new_with_bounds_and_full_len(
        reader: &'a VaultReader<S>,
        query: &'a [Residue],
        params: &'a HomologSearchParams<'a>,
        centroid_len_bounds: (u16, u16),
        full_query_len: usize,
    ) -> Self {
        let view = reader.index_view();
        let (min_centroid_len, max_centroid_len) = centroid_len_bounds;
        let full_len = full_query_len.max(query.len());
        let full_query_len_u16 = u16::try_from(full_len).unwrap_or(u16::MAX);
        let search_space = view.centroid_search_space().clamped_for_ka();
        let db_num_seqs = search_space.num_clusters;
        let db_total_residues = search_space.total_residues;
        let mut query_comp_bias = Vec::new();
        if matches!(params.comp_bias, CompositionBiasMode::LocalSlidingWindow20) {
            // `compute_local_composition_bias` applies the canonical Hauser et al. (2016)
            // +1 half-bit deadzone uniformly across Pass-1, Pass-2/3, target bias, and hhsearch_db (`HA-10`).
            compute_local_composition_bias(query, &mut query_comp_bias);
        }
        Self {
            reader,
            query,
            full_query_len: full_len,
            full_query_len_u16,
            params,
            min_centroid_len,
            max_centroid_len,
            native_max_centroid_len: max_centroid_len,
            active_host_containment: None,
            enforce_len_bounds_on_small_vault: !matches!(
                params.centroid_len_policy,
                CentroidLengthPolicy::StrictNativeBounds
            ),
            db_total_residues,
            db_num_seqs,
            query_comp_bias,
            query_striped_local_sw_i16: OnceLock::new(),
            query_striped_local_sw_i32: OnceLock::new(),
        }
    }

    /// Activates adaptive excised-domain host containment over `[min_len..=max_len]` while
    /// retaining `native_max_centroid_len` as the boundary above which the host containment
    /// quality and E-value gates apply (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`).
    #[inline]
    pub(super) fn set_host_containment_window(
        &mut self,
        min_len: u16,
        max_len: u16,
        cfg: ExcisedHostContainmentConfig,
    ) {
        self.min_centroid_len = min_len;
        self.max_centroid_len = max_len;
        self.active_host_containment = Some(cfg);
    }

    #[inline]
    pub(super) const fn is_widened_host_centroid(&self, centroid_len: u16) -> bool {
        self.active_host_containment.is_some() && centroid_len > self.native_max_centroid_len
    }

    #[inline]
    pub(super) fn effective_host_max_ev(&self) -> f64 {
        evalue_policy::Pass2EValuePolicy::effective_host_cap_for(self.params.max_e_value)
    }

    /// Returns the effective Pass-3 / Post-A2 profile inclusion E-value ceiling
    /// (`INV-PASS3-ANTI-DRIFT-2`):
    /// - Under `TwoPassForced | ThreePassIterative`: smooth, strictly monotonic log-linear taper
    ///   from `EXCISED_HOST_MAX_E_VALUE` (`1e-2`) at `L <= 65` down to
    ///   `PASS3_PROFILE_INCLUSION_MAX_E_VALUE` (`1e-3`) at `L >= 100`, clamped by
    ///   `user_max_e_value` (continuous across Phase A native Pass 3 and Phase B host Pass 3b with
    ///   zero `1e-1` profile drift).
    /// - Under `TwoPassAdaptive | SinglePassFast`: fixed `min(1e-3, user_max_e_value)`.
    #[inline]
    pub(super) fn effective_pass3_max_e_value(&self) -> f64 {
        let base_cap = match self.params.pass_mode {
            HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative => {
                evalue_policy::short_query_log_linear_ev_cap_between(
                    self.full_query_len,
                    evalue_policy::ORPHAN_ALIGNED_PCT_SHOULDER_LEN,
                    EXCISED_HOST_MAX_E_VALUE,
                    PASS3_PROFILE_INCLUSION_MAX_E_VALUE,
                )
            }
            HomologSearchPassMode::SinglePassFast | HomologSearchPassMode::TwoPassAdaptive => {
                PASS3_PROFILE_INCLUSION_MAX_E_VALUE
            }
        };
        self.params
            .max_e_value
            .map_or(base_cap, |u| u.get().min(base_cap))
    }

    /// Enforces the uniform host-containment quality & E-value gate on any widened host hit
    /// (`centroid_len > native_max_centroid_len`) across Pass 1b, Pass 2, Pass 3, and A2
    /// (`INV-SEARCH-EXCISED-HOST-CONTAINMENT-1`, `INV-SEARCH-MODULAR-HOST-CONTAINMENT-2`).
    #[inline]
    pub(super) fn passes_host_containment_gate(
        &self,
        centroid_len: u16,
        full_cov_query: u8,
        aligned_query_cols: usize,
        ka: KarlinAltschulStats,
    ) -> bool {
        let Some(cfg) = self.active_host_containment else {
            return true;
        };
        if centroid_len <= self.native_max_centroid_len {
            return true;
        }
        if aligned_query_cols == 0 {
            return false;
        }
        let cols_u32 = u32::try_from(aligned_query_cols).unwrap_or(u32::MAX);
        let bit_score = f64::from(ka.bit_score);
        if full_cov_query < cfg.min_host_query_cov
            || !bit_score.is_finite()
            || !ka.e_value.is_finite()
            || ka.e_value < 0.0
        {
            return false;
        }
        let max_ev = self.effective_host_max_ev();
        if ka.e_value > max_ev {
            return false;
        }
        let bits_x100 = bit_score * 100.0;
        let twilight_density_req =
            f64::from(MIN_HOST_TWILIGHT_BITS_PER_COL_CENTI) * f64::from(cols_u32);
        if matches!(
            self.params.pass_mode,
            HomologSearchPassMode::TwoPassForced | HomologSearchPassMode::ThreePassIterative
        ) {
            return bits_x100 >= twilight_density_req;
        }
        let high_density_req = f64::from(cfg.min_host_bits_per_col_centi) * f64::from(cols_u32);
        if bits_x100 >= high_density_req {
            return true;
        }
        let twilight_max_ev = max_ev.min(EXCISED_HOST_VERIFIED_TWILIGHT_MAX_E_VALUE);
        ka.e_value <= twilight_max_ev && bits_x100 >= twilight_density_req
    }

    /// Returns a lazily hoisted Pass-1 Local Smith–Waterman striped profile (`16`-lane `i16` for
    /// `<= MAX_I16_SCORE_ONLY_DP_LEN`, cross-ISA `i32` for `> MAX_I16_SCORE_ONLY_DP_LEN`,
    /// `INV-SIMD-DP-I32-LONG-1`), shared immutably across all Pass-1 Rayon worker threads.
    #[inline]
    pub(super) fn hoisted_query_local_sw_pass1(&self) -> Option<LocalSwPass1Profile<'_>> {
        if self.query.len() <= MAX_I16_SCORE_ONLY_DP_LEN {
            self.query_striped_local_sw_i16
                .get_or_init(|| {
                    let bias = self.precomputed_comp_bias().unwrap_or(&[]);
                    StripedLocalSwPssmI16::try_new_uniform_blosum62(self.query, bias)
                })
                .as_ref()
                .map(LocalSwPass1Profile::I16)
        } else {
            self.query_striped_local_sw_i32
                .get_or_init(|| {
                    let bias = self.precomputed_comp_bias().unwrap_or(&[]);
                    StripedLocalSwProfileI32::try_new_uniform_blosum62(self.query, bias, -11, -1)
                })
                .as_ref()
                .map(LocalSwPass1Profile::I32)
        }
    }

    #[inline]
    pub(super) fn precomputed_comp_bias(&self) -> Option<&[i8]> {
        matches!(
            self.params.comp_bias,
            CompositionBiasMode::LocalSlidingWindow20
        )
        .then_some(self.query_comp_bias.as_slice())
    }

    #[inline]
    pub(super) fn full_cov_query_for(&self, aln: &CentroidAlignment, aligned_cols: usize) -> u8 {
        if self.query.len() == self.full_query_len {
            aln.cov_query
        } else {
            u8::try_from(((aligned_cols * 100) / self.full_query_len.max(1)).min(100))
                .unwrap_or(100)
        }
    }

    #[inline]
    fn evalue_policy(&self) -> evalue_policy::Pass2EValuePolicy {
        evalue_policy::Pass2EValuePolicy {
            full_query_len: self.full_query_len,
            full_query_len_u16: self.full_query_len_u16,
            min_pct_id: self.params.min_pct_id,
            pass_mode: self.params.pass_mode,
            user_max_e_value: self.params.max_e_value,
            widened_host_max_e_value: self
                .active_host_containment
                .map(|_| self.effective_host_max_ev()),
            native_max_centroid_len: self.native_max_centroid_len,
            db_total_residues: self.db_total_residues,
            db_num_seqs: self.db_num_seqs,
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    pub(super) fn unpack_target_residues(
        &self,
        meta: &RawClusterMeta,
        scratch: &mut AlignerScratch,
    ) -> bool {
        let arena = self.reader.index_view().centroid_arena();
        let len = meta.centroid_len as usize;
        let off = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len);
        let Some(slice) = arena.get(off..off + aa_bytes) else {
            return false;
        };
        unpack_residues_5bit_into(slice, len, &mut scratch.target_aa)
    }

    #[inline]
    pub(super) fn unpack_centroid_entropy(
        &self,
        _c_idx: usize,
        _len: usize,
    ) -> Option<Vec<EntropyBin>> {
        let ScoringMode::StandardBlosum62 = self.params.scoring_mode;
        None
    }

    #[inline]
    pub(super) const fn pass2_min_pct_id(&self) -> u8 {
        if self.params.min_pct_id >= 15 {
            if self.params.min_pct_id < PASS2_TWILIGHT_MIN_PCT_ID {
                self.params.min_pct_id
            } else {
                PASS2_TWILIGHT_MIN_PCT_ID
            }
        } else {
            self.params.min_pct_id
        }
    }

    #[inline]
    pub(super) const fn target_comp_bias_mode(&self) -> TargetCompBiasMode {
        TargetCompBiasMode::from_query_comp_bias(self.params.comp_bias)
    }

    #[inline]
    pub(super) const fn is_in_widened_host_pass(&self) -> bool {
        self.active_host_containment.is_some()
            && self.max_centroid_len > self.native_max_centroid_len
    }

    #[inline]
    pub(super) const fn budget_tier(&self) -> GiantQueryBudgetTier {
        GiantQueryBudgetTier::from_query_len(self.query.len())
    }

    #[inline]
    pub(super) const fn shortlist_cap(&self) -> usize {
        let native_cap = self.budget_tier().pass1_cap(self.params.pass_mode);
        if self.is_in_widened_host_pass() {
            widened_host_shortlist_cap(HostShortlistBudget {
                query_len: self.query.len(),
                native_max_centroid_len: self.native_max_centroid_len,
                max_host_len: self.max_centroid_len,
                cell_budget: WIDENED_HOST_PASS1_CELL_BUDGET,
                min_cap: SHORTLIST_CAP_SINGLE_PASS,
                native_cap,
            })
        } else {
            native_cap
        }
    }

    #[inline]
    pub(super) const fn pass2_sparse_shortlist_cap(&self) -> usize {
        let native_cap = self.budget_tier().pass2_sparse_cap(self.params.pass_mode);
        if self.is_in_widened_host_pass() {
            let min_cap = if SHORTLIST_CAP_SINGLE_PASS > 512 {
                SHORTLIST_CAP_SINGLE_PASS
            } else {
                512
            };
            widened_host_shortlist_cap(HostShortlistBudget {
                query_len: self.query.len(),
                native_max_centroid_len: self.native_max_centroid_len,
                max_host_len: self.max_centroid_len,
                cell_budget: WIDENED_HOST_PASS2_SPARSE_CELL_BUDGET,
                min_cap,
                native_cap,
            })
        } else {
            native_cap
        }
    }
}

impl<S: VaultStorage> VaultSearchExt<S> for VaultReader<S> {
    /// Scans all cluster centroids in the pinned `CentroidArena` using a compiled bit-parallel
    /// `PrositePattern` (`rayon` data-parallel, zero I/O), expanding matching centroids to their cluster members.
    fn scan_centroids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        super::motif_and_facet_search::scan_centroids_prosite(self, pattern, candidate_seqs)
    }

    /// Scans all cluster centroids in the pinned `CentroidArena` using a compiled bit-parallel
    /// `PrositePattern`, returning only matching centroid `SeqId`s (`first_seq_id`).
    fn scan_centroid_seq_ids_prosite(
        &self,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        super::motif_and_facet_search::scan_centroid_seq_ids_prosite(self, pattern, candidate_seqs)
    }

    /// Deep member-level PROSITE/ELM motif scanner:
    /// Lazily fetches the Section 5 cluster delta block only when non-centroid members are present.
    fn scan_cluster_members_prosite(
        &self,
        cluster_id: ClusterId,
        pattern: &PrositePattern,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> anyhow::Result<Vec<PrositeMemberHit>> {
        super::motif_and_facet_search::scan_cluster_members_prosite(
            self,
            cluster_id,
            pattern,
            candidate_seqs,
        )
    }

    /// Aligns `query` in parallel across all (or filtered) centroids in the pinned `CentroidArena`
    /// using the two-stage `QueryKmerScorer` + 64-bit SWAR thresholded affine-gap DP pipeline.
    fn search_homologous_clusters(
        &self,
        query: &[Residue],
        min_pct_id: u8,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit> {
        self.search_homologous_clusters_with_params(
            query,
            &HomologSearchParams {
                min_pct_id,
                min_cov: 0,
                max_e_value: None,
                comp_bias: CompositionBiasMode::Disabled,
                scoring_mode: ScoringMode::StandardBlosum62,
                pass_mode: HomologSearchPassMode::SinglePassFast,
                candidate_seqs,
                external_seed_centroids: &[],
                centroid_len_policy: CentroidLengthPolicy::StrictNativeBounds,
            },
        )
    }

    /// Statistical & entropy-weighted homology search across all (or filtered) centroids.
    fn search_homologous_clusters_with_params(
        &self,
        query: &[Residue],
        params: &HomologSearchParams<'_>,
    ) -> Vec<TransitiveClusterHit> {
        let effective_bounds = params.resolved_centroid_len_bounds(query.len());
        let mut hits = dp_refine::run_window_homolog_search(
            self,
            query,
            params,
            effective_bounds,
            query.len(),
            dp_refine::OrphanFallbackPolicy::Enabled,
        );
        let enforce_sub_bounds = !matches!(
            params.centroid_len_policy,
            CentroidLengthPolicy::StrictNativeBounds
        );
        dp_refine::finalize_multidomain_homolog_hits(
            Some(self),
            query,
            params,
            effective_bounds,
            dp_refine::HitRankingOrder::Standard,
            &mut hits,
            |sub_q, bounds| {
                let sub_params = HomologSearchParams {
                    external_seed_centroids: &[],
                    centroid_len_policy: if enforce_sub_bounds {
                        CentroidLengthPolicy::ExplicitBounds {
                            min_len: bounds.0,
                            max_len: bounds.1,
                        }
                    } else {
                        CentroidLengthPolicy::StrictNativeBounds
                    },
                    ..*params
                };
                dp_refine::run_window_homolog_search(
                    self,
                    sub_q,
                    &sub_params,
                    bounds,
                    query.len(),
                    dp_refine::OrphanFallbackPolicy::Disabled,
                )
            },
        );
        hits
    }

    fn search_audit_homologous_clusters(
        &self,
        query: &[Residue],
        explicit_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> Vec<TransitiveClusterHit> {
        self.search_audit_homologous_clusters_with_provenance(
            query,
            explicit_cid,
            pass_mode,
            candidate_seqs,
        )
        .0
    }

    fn search_audit_homologous_clusters_with_provenance(
        &self,
        query: &[Residue],
        explicit_cid: Option<ClusterId>,
        pass_mode: HomologSearchPassMode,
        candidate_seqs: Option<&RoaringBitmap>,
    ) -> (Vec<TransitiveClusterHit>, bool) {
        let params = HomologSearchParams {
            min_pct_id: 20,
            min_cov: 0,
            max_e_value: None,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            scoring_mode: ScoringMode::StandardBlosum62,
            pass_mode,
            candidate_seqs,
            external_seed_centroids: &[],
            centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
                ExcisedHostContainmentConfig::DISCOVERY_AND_AUDIT_DEFAULT,
            ),
        };
        if let Some(cid) = explicit_cid {
            let ctx = HomologSearchContext::new(self, query, &params);
            let hits = self
                .index_view()
                .cluster_meta(cid)
                .and_then(|meta| ctx.build_explicit_cluster_hit(cid.get() as usize, &meta))
                .into_iter()
                .collect();
            return (hits, false);
        }
        let default_bounds = homolog_centroid_len_bounds(query.len());
        let (mut hits, is_pure_pass1_window) = dp_refine::run_audit_window_search_with_provenance(
            self,
            query,
            &params,
            default_bounds,
            query.len(),
            dp_refine::OrphanFallbackPolicy::Enabled,
        );
        let modified_by_sub_search = dp_refine::finalize_multidomain_homolog_hits_with_provenance(
            Some(self),
            query,
            &params,
            default_bounds,
            dp_refine::HitRankingOrder::AuditBidirectional,
            &mut hits,
            |sub_q, bounds| {
                let sub_params = HomologSearchParams {
                    centroid_len_policy: CentroidLengthPolicy::ExplicitBounds {
                        min_len: bounds.0,
                        max_len: bounds.1,
                    },
                    ..params
                };
                dp_refine::run_audit_window_search(
                    self,
                    sub_q,
                    &sub_params,
                    bounds,
                    query.len(),
                    dp_refine::OrphanFallbackPolicy::Disabled,
                )
            },
        );
        (hits, is_pure_pass1_window && !modified_by_sub_search)
    }

    /// Extracts up to `max_seeds` strided seed centroids from `hits` aligned to `query`
    /// for cross-vault profile-to-sequence search (`Mirdita et al., 2022`).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit centroid_data_offset maps into 64-bit slice"
    )]
    fn extract_seed_centroids(
        &self,
        query: &[Residue],
        hits: &[TransitiveClusterHit],
        max_seeds: usize,
    ) -> Vec<SeedCentroidEntry> {
        if hits.is_empty() || query.len() < 5 || max_seeds == 0 {
            return Vec::new();
        }
        let view = self.index_view();
        let arena = view.centroid_arena();
        let pool_len = hits.len().min(MAX_PASS1_PROFILE_POOL);
        let seed_indices = select_strided_indices(pool_len, max_seeds.min(MAX_PASS1_PROFILE_SEEDS));
        let mut seed_centroids = Vec::with_capacity(seed_indices.len());
        for idx in seed_indices {
            let hit = &hits[idx];
            let Some(meta) = view.cluster_meta(hit.cluster_id) else {
                continue;
            };
            let len = meta.centroid_len as usize;
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len);
            let Some(slice) = arena.get(off..off + aa_bytes) else {
                continue;
            };
            let mut centroid_aa = Vec::with_capacity(len);
            if !unpack_residues_5bit_into(slice, len, &mut centroid_aa) {
                continue;
            }
            seed_centroids.push(SeedCentroidEntry {
                residues: centroid_aa,
                query_to_centroid: hit.query_to_centroid.clone(),
                pct_id_aligned: hit.pct_id_aligned,
                member_count: hit.member_count,
            });
        }
        seed_centroids
    }

    /// Live Facet Filter (`< 1 ms`), including negative taxonomy exclusion (`exclude_tax_ids`).
    fn filter_cluster_members(
        &self,
        cluster_id: ClusterId,
        filter: &ClusterFacetFilter<'_>,
    ) -> anyhow::Result<RoaringBitmap> {
        super::motif_and_facet_search::filter_cluster_members(self, cluster_id, filter)
    }
}
