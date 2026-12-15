//! Clean-Room GEMME ($T_{\text{JET}}$ & Global Epistatic Minimum-Evolutionary-Distance)
//! Mutational Fitness Engine (`pvault_core::epistasis::gemme`).
//!
//! Strictly clean-room Rust implementation of:
//! - Engelen, S., Trojan, L. A., Sacquin-Mora, S., Lavery, R., & Carbone, A. (2009).
//!   *Joint Evolutionary Trees: A Large-Scale Method To Predict Protein Interfaces Based
//!   on Sequence Sampling.* `PLoS` Comput. Biol. 5(1):e1000267.
//! - Li, T., Fan, K., Wang, J., & Wang, W. (2003).
//!   *Reduction of protein sequence complexity by residue grouping (`LW-I-7`).*
//!   Protein Eng. 16(5):323–330.
//! - Laine, E., Karami, Y., & Carbone, A. (2019).
//!   *GEMME: A Simple and Fast Global Epistatic Model Predicting Mutational Effects.*
//!   Mol. Biol. Evol. 36(11):2604–2619 (Eqs. 1–8).
//!
//! Enforces:
//! - `INV-GEMME-ALLSUBTREE-TJET-8`: Progressive coverage (`80% -> 70% -> 60% -> 50% -> 25%` +
//!   multi-domain fallback), 4-bin Engelen (2009) identity stratification (`20–39%`, `40–59%`,
//!   `60–79%`, `80–98%`), up to `12` L1-resident `<= 33`-leaf UPGMA trees (`< 6 KiB` working set),
//!   gap-breaks-consensus bottom-up `[u8; 65]` propagation, and branchless `u128` internal-subtree
//!   + branching-node discrete-level top-down cut.
//! - `INV-GEMME-CANONICAL-EQ2-8-9`: Laine (2019) Eqs. 2–8 exact formulation with
//!   trace-squared evolutionary distance `D_evol = sum T_JET^2 * I[s_c != q_c]`, length-homogeneous PR 4B
//!   monotone right-censored `d_eff` ($\tau = 0.05 \cdot S_{\text{total}}, \alpha = 0.50$),
//!   20-AA `PE_Epi`, canonical Li–Wang–Wang (2003) `LW-I-7` Laplace-smoothed `PE_Ind` (Eq. 5), and
//!   canonical Eq. 8 independent `[0, 1]` mid-rank normalization combined linearly (`0.40 / 0.60`),
//!   WT-rank-centered and projected onto uniform protein-wide bit scale `log2(N_max)`.
//! - `INV-GEMME-VIRAL-ACTIVATION-10`: Decoupled activation `effective_neff >= 4.0 || n_unique >= 16`.
//! - `INV-GEMME-STREAMING-20K-11`: Bounded `O(20 * L)` single-pass [`GemmeStreamingStats`]
//!   accumulator scaling up to `20,000` rows with explicit [`GemmeSelfCopyPolicy`].
//! - `INV-GEMME-DEFF-MONOTONE-6` & `INV-GEMME-DEFF-CONTINUOUS-7`: IEEE-754 `f32` monotone,
//!   1-Lipschitz $C^0$-continuous right-censored L-estimator `d_eff(d1, d2)`.

use super::msa_mi::SampledRowBitmask;
use super::{FLAT_MSA_GAP_BYTE, MAX_EPISTASIS_SAMPLED_ROWS, canonical_aa_index};
use crate::simd::count_pairwise_mismatches_and_shared;
use crate::types::Residue;

/// Minimum sampled MSA rows required before GEMME $T_{\text{JET}}$ + minimum-distance epistasis activates.
pub const MIN_GEMME_SAMPLED_ROWS: usize = 8;

/// Minimum effective MSA depth ($N_{\text{eff}}$) required for depth-based GEMME activation
/// (`INV-GEMME-VIRAL-ACTIVATION-10`).
pub const MIN_GEMME_EFFECTIVE_NEFF: f32 = 4.0;

/// Minimum unique non-query homologs overriding Ekeberg-80% $N_{\text{eff}}$ collapse on
/// ultra-conserved viral clades (`INV-GEMME-VIRAL-ACTIVATION-10`).
pub const MIN_GEMME_UNIQUE_HOMOLOGS_OVERRIDE: usize = 16;

/// Maximum number of stratified Joint Evolutionary Trees averaged for $T_{\text{JET}}$
/// (`INV-GEMME-ALLSUBTREE-TJET-8`).
pub const MAX_GEMME_SUBTREES: usize = 12;

/// Maximum non-query homolog leaves per sub-tree (`1` query + `32` homologs = `33` leaves).
pub const MAX_GEMME_SUBTREE_NON_QUERY: usize = 32;

/// Maximum rows streamed through [`GemmeStreamingStats`] (`INV-GEMME-STREAMING-20K-11`).
pub const MAX_GEMME_STREAMING_ROWS: usize = 20_000;

/// Number of classes in the Li–Wang–Wang (2003) / Laine et al. (2019) `LW-I-7` reduced alphabet.
pub const LW7_CLASS_COUNT: usize = 7;

/// Maximum total leaves per sub-tree (`query + MAX_GEMME_SUBTREE_NON_QUERY = 33`).
const MAX_SUBTREE_LEAVES: usize = 1 + MAX_GEMME_SUBTREE_NON_QUERY;

/// Maximum total UPGMA nodes per sub-tree (`2 * MAX_SUBTREE_LEAVES - 1 = 65 <= 128`).
const MAX_SUBTREE_NODES: usize = 2 * MAX_SUBTREE_LEAVES - 1;

/// Consensus sentinel denoting a gapped leaf or heterogeneous internal UPGMA node.
const CONS_MIXED: u8 = 255;

/// Progressive query-coverage thresholds (`%`) swept until `>= 100` unique homologs qualify.
const PROGRESSIVE_COV_THRESHOLDS_PCT: [usize; 5] = [80, 70, 60, 50, 25];

/// Target unique homolog pool size for progressive coverage filtering (`INV-GEMME-ALLSUBTREE-TJET-8`).
const PROGRESSIVE_COV_TARGET_UNIQUE: usize = 100;

/// Canonical Laine et al. (2019) Eq. 8 linear epistatic mixing weight ($\alpha = 0.60$).
const GEMME_EQ8_EPI_WEIGHT: f32 = 0.60;

/// Canonical Laine et al. (2019) Eq. 8 linear independent mixing weight ($1 - \alpha = 0.40$).
const GEMME_EQ8_INDEP_WEIGHT: f32 = 0.40;

/// Relative dead-zone gap tolerance $\tau_{\text{rel}} = 0.05$ for the length-homogeneous
/// right-censored 2nd-minimum GEMME distance regularizer (`INV-GEMME-DEFF-MONOTONE-6`).
const GEMME_SECOND_MIN_OUTLIER_GAP: f32 = 0.05;

/// Convex shrinkage weight `alpha = 0.50` applied to excess second-minimum distance
/// `max(0, d2_tilde - d1 - tau)` in [`effective_gemme_min_dist_with_params`].
const GEMME_SECOND_MIN_SHRINKAGE_ALPHA: f32 = 0.50;

/// Minimum qualifying rows passing the coverage filter required before `PE_Epi` activates.
const MIN_GEMME_GLOBAL_COV_ROWS: usize = 4;

/// Equal-height tie tolerance for UPGMA dendrogram level grouping (`INV-GEMME-ALLSUBTREE-TJET-8`).
const UPGMA_HEIGHT_TIE_EPS: f32 = 1e-7;

/// Canonical Li–Wang–Wang (2003) / Laine et al. (2019) `LW-I-7` reduced alphabet lookup table
/// indexed by canonical [`Residue`] (`0..20`):
/// - `0`: Aromatic `{F, W, Y, H}`
/// - `1`: Aliphatic hydrophobic `{I, L, M, V}`
/// - `2`: Small neutral/hydroxyl `{C, A, S, T}`
/// - `3`: Glycine `{G}`
/// - `4`: Proline `{P}`
/// - `5`: Polar/acidic `{N, Q, D, E}`
/// - `6`: Basic `{R, K}`
const LW7_CLASS_LUT: [u8; 20] = [
    2, // A (0) -> CAST
    2, // C (1) -> CAST
    5, // D (2) -> NQDE
    5, // E (3) -> NQDE
    0, // F (4) -> FWYH
    3, // G (5) -> G
    0, // H (6) -> FWYH
    1, // I (7) -> ILMV
    6, // K (8) -> RK
    1, // L (9) -> ILMV
    1, // M (10) -> ILMV
    5, // N (11) -> NQDE
    4, // P (12) -> P
    5, // Q (13) -> NQDE
    6, // R (14) -> RK
    2, // S (15) -> CAST
    2, // T (16) -> CAST
    1, // V (17) -> ILMV
    0, // W (18) -> FWYH
    0, // Y (19) -> FWYH
];

/// Returns the `LW-I-7` reduced alphabet class (`0..7`) for canonical amino-acid index `aa_idx < 20`.
#[inline]
#[must_use]
pub const fn lw7_class_for_aa(aa_idx: usize) -> Option<usize> {
    if aa_idx < 20 {
        Some(LW7_CLASS_LUT[aa_idx] as usize)
    } else {
        None
    }
}

/// Closed, niche-optimized evolutionary distance scope for GEMME $D_{\text{evol}}$ epistasis
/// (`1 byte`, non-zero niche; Laine et al. 2019 *MBE* 36:2604).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GemmeDistanceScope {
    /// Evaluate trace-squared evolutionary distance over mutually aligned non-gap active columns
    /// with empirical-Bayes missing-span shrinkage (`gamma = 0.25`, `d0 = 0.50`) scaled into
    /// `D_evol` units (`sum T_JET^2`). Reduces identically to `FullQuery` on
    /// 100%-covered rows while rescuing partial-domain homologs on multi-domain vault pools.
    #[default]
    AlignedDomainColumns = 1,
    /// Canonical Laine et al. (2019) Eq. 3 full-query `D_evol(q, s) = sum_c T_JET(c)^2 * I[s_c != q_c]`
    /// counting gaps as mismatches.
    FullQuery = 2,
}

const _: () = assert!(core::mem::size_of::<GemmeDistanceScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<GemmeDistanceScope>>() == 1);

/// Closed, niche-optimized query self-copy handling policy for [`GemmeStreamingStats`]
/// (`1 byte`, non-zero niche; `INV-GEMME-STREAMING-20K-11`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GemmeSelfCopyPolicy {
    /// Input stream may include the query/anchor as a row (e.g., row 0 of a raw `flat_msa`):
    /// skip at most one row matching `q_norm` across all `c_len` normalized columns.
    #[default]
    SkipAtMostOneExactFullRow = 1,
    /// Caller already excluded the query/anchor row (e.g., `.a2m` records `1..`, pre-stripped
    /// `homolog_msa`, or Mode B single-cluster streaming skipping `ClusterMemberRole::Centroid`):
    /// retain every pushed row verbatim without stripping duplicate homologs.
    AlreadyExcludedByCaller = 2,
}

const _: () = assert!(core::mem::size_of::<GemmeSelfCopyPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<GemmeSelfCopyPolicy>>() == 1);

/// Output of clean-room GEMME hoisting (`t_jet` conservation + decomposed & combined bit-scale landscapes).
#[derive(Clone, Debug, PartialEq)]
pub struct GemmeEpistasisResult {
    /// Per-column Joint Evolutionary Trace conservation $T_{\text{JET}}(i) \in [0.0, 1.0]$.
    pub t_jet: Vec<f32>,
    /// Per-column rank-normalized GEMME independent mutational effect
    /// `w_ind * log2(N_max) * (R_Ind(i, a) - R_Ind_WT)` (`0.0` at WT; Laine et al. 2019 Eq. 8).
    pub dms_delta_e_indep: Vec<[f32; 20]>,
    /// Per-column rank-normalized GEMME global epistatic effect
    /// `w_epi * log2(N_max) * (R_Epi(i, a) - R_Epi_WT)` (`<= 0.0`, `0.0` at WT; Laine et al. 2019 Eq. 8).
    pub dms_delta_e_epistatic: Vec<[f32; 20]>,
    /// Per-column combined GEMME Eq. 8 effect $\Delta E_{\text{total}}(i, a) = \Delta E_{\text{indep}} + \Delta E_{\text{epi}}$.
    pub dms_delta_e_combined: Vec<[f32; 20]>,
    /// Strictly WT-free leave-one-column-out zero-mean-gauged epistatic potential
    /// (`INV-V30-WTFREE-GEMME`; `[0.0; 20]` when `!has_epi` or column inactive).
    pub e_epi_wtfree: Vec<[f32; 20]>,
    /// Strictly WT-free homolog-only un-ratioed zero-mean-gauged independent potential
    /// (`INV-V30-WTFREE-GEMME`; `[0.0; 20]` when column inactive).
    pub e_ind_wtfree: Vec<[f32; 20]>,
    /// Strictly WT-free (when `wt_gamma0 == 0.0`) Multi-$\beta$ Boltzmann-LOO potential at
    /// $\beta = 4.0$, zero-mean-gauged and clamped to `[-20.0, 20.0]` (`INV-V40-SHARD-V4-2`).
    pub boltz_loo_b4: Vec<[f32; 20]>,
    /// Strictly WT-free (when `wt_gamma0 == 0.0`) Multi-$\beta$ Boltzmann-LOO potential at
    /// $\beta = 16.0$, zero-mean-gauged and clamped to `[-20.0, 20.0]` (`INV-V40-SHARD-V4-2`).
    pub boltz_loo_b16: Vec<[f32; 20]>,
}

/// Low-temperature inverse-distance scale $\beta = 4.0$ for Multi-$\beta$ Boltzmann-LOO.
pub const BOLTZMANN_LOO_BETA_LOW: f64 = 4.0;

/// High-temperature (local-neighborhood) inverse-distance scale $\beta = 16.0$ for Multi-$\beta$ Boltzmann-LOO.
pub const BOLTZMANN_LOO_BETA_HIGH: f64 = 16.0;

/// Positive partition-function floor (`1e-6`) inside `ln(Z_LOO + 1e-6)`.
pub const BOLTZMANN_LOO_Z_EPS: f64 = 1e-6;

/// Symmetric `f16`-safe clamp bound (`[-20.0, 20.0]`) applied to zero-mean Boltzmann-LOO potentials.
pub const BOLTZMANN_LOO_PHI_CLAMP: f32 = 20.0;

/// Cohesive parameter struct for strictly homolog-only Multi-$\beta$ Boltzmann-LOO + $E_{\text{ind}}$
/// computation (`INV-V40-SHARD-V4-2`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BoltzmannLooParams {
    /// Distance normalization scope (`AlignedDomainColumns` or `FullQuery`).
    pub distance_scope: GemmeDistanceScope,
    /// Optional inference-only Bayesian WT survival weight (`>= 0.0`; strictly `0.0` during shard extraction).
    pub wt_gamma0: f32,
}

impl Default for BoltzmannLooParams {
    #[inline]
    fn default() -> Self {
        Self {
            distance_scope: GemmeDistanceScope::AlignedDomainColumns,
            wt_gamma0: 0.0,
        }
    }
}

/// Output of strictly homolog-only Multi-$\beta$ Boltzmann-LOO + $E_{\text{ind}}$ extraction
/// (`INV-V40-SHARD-V4-2`).
#[derive(Clone, Debug, PartialEq)]
pub struct BoltzmannLooResult {
    /// Homolog-only conservation trace $T_{\text{hom}}(c) \in [0.0, 1.0]$ (strictly independent of query).
    pub t_hom: Vec<f32>,
    /// Zero-mean centered $\phi^{\text{LOO}}(i, a; \beta = 4.0)$ clamped to `[-20.0, 20.0]`.
    pub phi_b4: Vec<[f32; 20]>,
    /// Zero-mean centered $\phi^{\text{LOO}}(i, a; \beta = 16.0)$ clamped to `[-20.0, 20.0]`.
    pub phi_b16: Vec<[f32; 20]>,
    /// Strictly WT-free LOO minimum-distance epistatic potential (zero-mean gauged).
    pub e_epi_wtfree: Vec<[f32; 20]>,
    /// Strictly WT-free homolog-only independent potential (zero-mean gauged).
    pub e_ind_wtfree: Vec<[f32; 20]>,
    /// Count of qualifying homolog rows participating in $D_{\text{evol}}^{(-i)}$.
    pub n_qualifying_rows: usize,
}

/// Fixed-point quantum scale ($2^{44}$) for associative leave-one-column-out `T_JET^2` sums
/// (`u16::MAX * 2^44 < 2^60 < u64::MAX`), guaranteeing bit-exact `q[c]` invariance with zero
/// floating-point cancellation or non-associativity drift (`INV-V30-WTFREE-GEMME`).
const LOO_T2_FIXED_SCALE: f64 = (1u64 << 44) as f64;
const LOO_T2_FIXED_INV_SCALE: f64 = 1.0 / LOO_T2_FIXED_SCALE;

/// Bounded `O(20 * L)` single-pass streaming accumulator for canonical Laine et al. (2019) Eqs. 2–8
/// `PE_Ind` (exact 20-AA Laplace-smoothed log-odds, `INV-T1-7`) and `PE_Epi` (20-AA $D_{\text{evol}}$)
/// plus strictly WT-free LOO and Multi-$\beta$ Boltzmann-LOO accumulators (`INV-V30-WTFREE-GEMME`,
/// `INV-V40-SHARD-V4-2`) up to [`MAX_GEMME_STREAMING_ROWS`] (`20,000`) rows (`INV-GEMME-STREAMING-20K-11`).
#[derive(Clone, Debug)]
pub struct GemmeStreamingStats {
    c_len: usize,
    q_norm: Vec<u8>,
    t_jet: Vec<f32>,
    t_jet_sq: Vec<f32>,
    t_jet_sq_q: Vec<u64>,
    active_cols: Vec<u16>,
    sum_active_t_jet_sq: f64,
    sum_active_t_jet_sq_q: u64,
    min_overlap: usize,
    min_aligned_non_gap: usize,
    distance_scope: GemmeDistanceScope,
    self_copy_policy: GemmeSelfCopyPolicy,
    skipped_one_self: bool,
    n_qualifying_rows: usize,
    /// Query-seeded `LW-I-7` reduced-alphabet counts per column (`INV-GEMME-CANONICAL-EQ2-8-9`).
    lw7_counts: Vec<[u32; LW7_CLASS_COUNT]>,
    col_non_gap: Vec<u32>,
    min_dist_1: Vec<[f32; 20]>,
    min_dist_2: Vec<[f32; 20]>,
    /// Unseeded homolog-only `LW-I-7` reduced-alphabet counts (strictly excludes query seed `q_norm[c]`).
    lw7_counts_hom: Vec<[u32; LW7_CLASS_COUNT]>,
    /// Unseeded homolog-only leave-one-column-out minimum evolutionary distance per `(c, aa)`.
    min_dist_1_loo: Vec<[f32; 20]>,
    /// Unseeded homolog-only leave-one-column-out 2nd-minimum evolutionary distance per `(c, aa)`.
    min_dist_2_loo: Vec<[f32; 20]>,
    /// Optional strictly `q_i`-independent per-column $d_{95}^{(-i)}$ normalizer for Boltzmann-LOO.
    boltz_d95_col: Option<Vec<f64>>,
    /// Homolog-only weighted Boltzmann partition function `Z_i^{LOO}(a; beta=4.0)`.
    boltz_z_b4: Vec<[f64; 20]>,
    /// Homolog-only weighted Boltzmann partition function `Z_i^{LOO}(a; beta=16.0)`.
    boltz_z_b16: Vec<[f64; 20]>,
}

/// Canonical unique homolog entry sorted by intrinsic query-divergence order (`INV-GEMME-PERMUTATION-INVARIANT-3`).
#[derive(Copy, Clone, Debug)]
struct CanonicalHomologKey {
    /// Index into `homolog_msa` (`row_idx * c_len .. (row_idx + 1) * c_len`).
    row_idx: usize,
    /// Quantized Hamming mismatch ratio to query (`round(p * 1_000_000)`).
    dist_q: u32,
    /// Mutually aligned non-gap column count against `q_norm`.
    shared_q: u32,
    /// Mismatch count over `shared_q` columns against `q_norm`.
    mismatches_q: u32,
    /// FNV-1a 64-bit hash over covered columns of the normalized `L`-byte row slice.
    row_hash: u64,
}

/// Normalized, overlap-filtered, self-copy-deduplicated MSA workspace for `T_JET` tree construction.
struct PreparedGemmeMsa {
    c_len: usize,
    q_norm: Vec<u8>,
    /// Contiguous row-major normalized homolog matrix (`n_homologs * c_len`), excluding at most one exact copy of `q_norm`.
    homolog_msa: Vec<u8>,
    n_homologs: usize,
    /// Count of query columns covered by at least one non-gap homolog.
    covered_q_cols: usize,
    /// Per-column non-gap occupancy strictly over `homolog_msa` (`0.0..=1.0`).
    col_non_gap_occ: Vec<f32>,
    /// Canonically sorted unique homolog indices into `homolog_msa`.
    unique_homologs: Vec<CanonicalHomologKey>,
}

/// Equal-height group descriptor in [`CompactUpgmaTree`].
#[derive(Copy, Clone, Debug, Default)]
struct HeightGroup {
    start: u8,
    end: u8,
}

/// Compact L1-resident (`< 6 KiB`) deterministic UPGMA tree (`<= 33` leaves, `<= 65` nodes).
struct CompactUpgmaTree {
    m: usize,
    n_nodes: usize,
    root: usize,
    root_height: f32,
    majority_node_mask: u128,
    left: [u8; MAX_SUBTREE_NODES],
    right: [u8; MAX_SUBTREE_NODES],
    internal_desc: [u8; MAX_GEMME_SUBTREE_NON_QUERY],
    height_groups: [HeightGroup; MAX_GEMME_SUBTREE_NON_QUERY],
    n_groups: usize,
}

/// Output of canonical Laine et al. (2019) Eq. 8 rank-normalized projection.
struct Eq8Landscapes {
    indep: Vec<[f32; 20]>,
    epistatic: Vec<[f32; 20]>,
    combined: Vec<[f32; 20]>,
}

/// Sentinel denoting a column outside a partial-domain homolog's aligned span under
/// [`GemmeDistanceScope::AlignedDomainColumns`] (unobserved flanking domain, not an internal gap).
const CONS_UNOBSERVED: u8 = 254;

/// Minimum trace weight floor applied strictly in Eq. 8 when multiplying `PE_Ind` / `PE_Epi`
/// on covered hypervariable columns (`occ > 0`, `t_jet == 0`), matching Engelen (2009) leaf-level
/// trace (`1 / 33`) so variable sites preserve intra-column substitution rank order without
/// distorting `T_JET(c)^2` weights in `D_evol`.
const GEMME_EQ8_TRACE_FLOOR: f32 = 1.0 / (MAX_SUBTREE_LEAVES as f32);

/// Canonical Laine et al. (2019) *Mol. Biol. Evol.* 36:2604 Eq. 8 independent `[0, 1]`
/// ascending mid-rank normalization over all `M = 20 * |active_cols|` entries using a single
/// flat 1D scratch buffer (`O(M log M)`, exact `f32::total_cmp` tie-group averaging, zero
/// jagged allocations).
///
/// Returns `(ranks, wt_rank)` where each entry lies in `[0.0, 1.0]` and `wt_rank` is the exact
/// mid-rank of `0.0` (guaranteed present because every active column emits `0.0` at `a == q_aa`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "normalized mid-rank in [0.0, 1.0] fits cleanly in f32"
)]
fn rank_normalize_eq8_unit_interval(raw: &[f32]) -> (Vec<f32>, f32) {
    let m = raw.len();
    if m == 0 {
        return (Vec::new(), 0.5);
    }
    if m == 1 {
        return (vec![0.5], 0.5);
    }
    let mut pairs: Vec<(f32, u32)> = Vec::with_capacity(m);
    for (idx, &val) in raw.iter().enumerate() {
        let canon = if val.is_finite() && val != 0.0 {
            val
        } else {
            0.0f32
        };
        pairs.push((canon, u32::try_from(idx).unwrap_or(u32::MAX)));
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let denom = (m - 1) as f64;
    let mut ranks = vec![0.5f32; m];
    let mut wt_rank = 0.5f32;
    let mut start = 0usize;
    while start < m {
        let val = pairs[start].0;
        let mut end = start + 1;
        while end < m && pairs[end].0.total_cmp(&val) == core::cmp::Ordering::Equal {
            end += 1;
        }
        let avg_rank = f64::midpoint(start as f64, (end - 1) as f64);
        let norm_rank = (avg_rank / denom) as f32;
        if val == 0.0 {
            wt_rank = norm_rank;
        }
        for &(_, orig_idx) in &pairs[start..end] {
            ranks[orig_idx as usize] = norm_rank;
        }
        start = end;
    }
    (ranks, wt_rank)
}

impl GemmeStreamingStats {
    /// Constructs a [`Self`] from precomputed `q_norm` and `t_jet`, tracking all covered finite
    /// query columns (`q_norm[c] < 20 && col_non_gap_occ[c] > 0.0 && t_jet[c].is_finite()`) in
    /// `active_cols` while weighting `t_jet_sq[c]` and `sum_active_t_jet_sq` strictly by raw
    /// clamped `t_jet[c].clamp(0.0, 1.0)^2` (so hypervariable `t_jet == 0.0` sites carry `0.0`
    /// weight in `D_evol` and all-hypervariable alignments abstain cleanly as `None`).
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "c_len <= u16::MAX and t2 in [0.0, 1.0] scaled by 2^44 fits losslessly in u64"
    )]
    fn from_t_jet(
        q_norm: Vec<u8>,
        col_non_gap_occ: &[f32],
        t_jet: Vec<f32>,
        distance_scope: GemmeDistanceScope,
        self_copy_policy: GemmeSelfCopyPolicy,
    ) -> Option<Self> {
        let c_len = q_norm.len();
        if c_len < 2
            || c_len > usize::from(u16::MAX)
            || t_jet.len() != c_len
            || col_non_gap_occ.len() != c_len
        {
            return None;
        }
        let mut t_jet_sq = vec![0.0f32; c_len];
        let mut t_jet_sq_q = vec![0u64; c_len];
        let mut active_cols = Vec::with_capacity(c_len);
        let mut sum_active_t_jet_sq = 0.0f64;
        let mut sum_active_t_jet_sq_q = 0u64;
        for c in 0..c_len {
            let t = t_jet[c];
            if q_norm[c] < FLAT_MSA_GAP_BYTE && col_non_gap_occ[c] > 0.0 && t.is_finite() {
                let t_raw = t.clamp(0.0, 1.0);
                let t2 = t_raw * t_raw;
                let t2_q = (f64::from(t2) * LOO_T2_FIXED_SCALE).round() as u64;
                t_jet_sq[c] = t2;
                t_jet_sq_q[c] = t2_q;
                active_cols.push(c as u16);
                sum_active_t_jet_sq += f64::from(t2);
                sum_active_t_jet_sq_q = sum_active_t_jet_sq_q.saturating_add(t2_q);
            }
        }
        if active_cols.is_empty() || !sum_active_t_jet_sq.is_finite() || sum_active_t_jet_sq <= 1e-6
        {
            return None;
        }

        let q_non_gap = q_norm.iter().filter(|&&b| b < FLAT_MSA_GAP_BYTE).count();
        let n_active = active_cols.len();
        let min_overlap = (q_non_gap / 4).clamp(1, 15);
        let min_aligned_non_gap = match distance_scope {
            GemmeDistanceScope::AlignedDomainColumns => (n_active / 5)
                .clamp(15, 30)
                .min(n_active.div_ceil(2))
                .max(1),
            GemmeDistanceScope::FullQuery => n_active.div_ceil(4).max(1),
        };

        let mut lw7_counts = vec![[0u32; LW7_CLASS_COUNT]; c_len];
        let mut col_non_gap = vec![0u32; c_len];
        let mut min_dist_1 = vec![[f32::INFINITY; 20]; c_len];
        let mut min_dist_2 = vec![[f32::INFINITY; 20]; c_len];
        // Unseeded homolog-only LOO accumulators (`INV-V30-WTFREE-GEMME`): never pre-seeded with `q_norm[c]`.
        let lw7_counts_hom = vec![[0u32; LW7_CLASS_COUNT]; c_len];
        let min_dist_1_loo = vec![[f32::INFINITY; 20]; c_len];
        let min_dist_2_loo = vec![[f32::INFINITY; 20]; c_len];
        let boltz_z_b4 = vec![[0.0f64; 20]; c_len];
        let boltz_z_b16 = vec![[0.0f64; 20]; c_len];
        for &c_u16 in &active_cols {
            let c = usize::from(c_u16);
            let q_aa = usize::from(q_norm[c]);
            lw7_counts[c][usize::from(LW7_CLASS_LUT[q_aa])] = 1;
            col_non_gap[c] = 1;
            min_dist_1[c][q_aa] = 0.0;
            min_dist_2[c][q_aa] = 0.0;
        }

        Some(Self {
            c_len,
            q_norm,
            t_jet,
            t_jet_sq,
            t_jet_sq_q,
            active_cols,
            sum_active_t_jet_sq,
            sum_active_t_jet_sq_q,
            min_overlap,
            min_aligned_non_gap,
            distance_scope,
            self_copy_policy,
            skipped_one_self: false,
            n_qualifying_rows: 0,
            lw7_counts,
            col_non_gap,
            min_dist_1,
            min_dist_2,
            lw7_counts_hom,
            min_dist_1_loo,
            min_dist_2_loo,
            boltz_d95_col: None,
            boltz_z_b4,
            boltz_z_b16,
        })
    }

    /// Attaches a strictly $q_i$-independent per-column $d_{95}^{(-i)}$ normalizer (`len == c_len`)
    /// for Multi-$\beta$ Boltzmann-LOO accumulation (`INV-V40-SHARD-V4-2`).
    #[must_use]
    pub fn with_boltz_d95_per_col(mut self, d95_per_col: Vec<f64>) -> Self {
        if d95_per_col.len() == self.c_len {
            self.boltz_d95_col = Some(d95_per_col);
        }
        self
    }

    /// Returns the precomputed per-column $T_{\text{JET}}(c) \in [0.0, 1.0]$ slice.
    #[inline]
    #[must_use]
    pub fn t_jet(&self) -> &[f32] {
        &self.t_jet
    }

    /// Returns the number of covered active columns (`q_c < 20 && occ_c > 0 && T_JET(c).is_finite()`).
    #[inline]
    #[must_use]
    pub fn active_col_count(&self) -> usize {
        self.active_cols.len()
    }

    /// Streams one canonical/raw aligned row (`len() == c_len`) with uniform weight `1.0` into
    /// `LW-I-7` column counts, 20-AA `(min_dist_1, min_dist_2)`, and Multi-$\beta$ Boltzmann-LOO
    /// accumulators in a single $O(L)$ pass.
    #[inline]
    pub fn push_row(&mut self, raw_row: &[u8]) {
        self.push_weighted_row(raw_row, 1.0);
    }

    /// Streams one canonical/raw aligned row (`len() == c_len`) with explicit sequence weight
    /// `row_weight` (e.g. homolog-only Ekeberg weight) into `LW-I-7` column counts, 20-AA
    /// `(min_dist_1, min_dist_2)`, and Multi-$\beta$ Boltzmann-LOO accumulators in a single $O(L)$ pass.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "D_evol in [0, sum_active_t_jet_sq] is bounded and finite in IEEE-754 f32"
    )]
    pub fn push_weighted_row(&mut self, raw_row: &[u8], row_weight: f64) {
        if raw_row.len() != self.c_len {
            return;
        }
        if self.self_copy_policy == GemmeSelfCopyPolicy::SkipAtMostOneExactFullRow
            && !self.skipped_one_self
            && raw_row
                .iter()
                .zip(self.q_norm.iter())
                .all(|(&b, &q)| normalize_aa_byte(b) == q)
        {
            self.skipped_one_self = true;
            return;
        }

        let mut row_non_gap = 0usize;
        let mut aligned_t2 = 0.0f64;
        let mut matched_t2 = 0.0f64;
        let mut aligned_t2_q = 0u64;
        let mut matched_t2_q = 0u64;
        for &c_u16 in &self.active_cols {
            let c = usize::from(c_u16);
            let b = normalize_aa_byte(raw_row[c]);
            if b < FLAT_MSA_GAP_BYTE {
                let t2 = f64::from(self.t_jet_sq[c]);
                let t2_q = self.t_jet_sq_q[c];
                row_non_gap += 1;
                aligned_t2 += t2;
                aligned_t2_q = aligned_t2_q.saturating_add(t2_q);
                if b == self.q_norm[c] {
                    matched_t2 += t2;
                    matched_t2_q = matched_t2_q.saturating_add(t2_q);
                }
            }
        }
        if row_non_gap < self.min_overlap {
            return;
        }

        for &c_u16 in &self.active_cols {
            let c = usize::from(c_u16);
            let b = normalize_aa_byte(raw_row[c]);
            if b < FLAT_MSA_GAP_BYTE {
                let cls = usize::from(LW7_CLASS_LUT[usize::from(b)]);
                self.lw7_counts[c][cls] = self.lw7_counts[c][cls].saturating_add(1);
                self.lw7_counts_hom[c][cls] = self.lw7_counts_hom[c][cls].saturating_add(1);
                self.col_non_gap[c] = self.col_non_gap[c].saturating_add(1);
            }
        }

        if row_non_gap < self.min_aligned_non_gap {
            return;
        }
        let (d_s_f64, aligned_loo_params) = match self.distance_scope {
            GemmeDistanceScope::FullQuery => {
                ((self.sum_active_t_jet_sq - matched_t2).max(0.0), None)
            }
            GemmeDistanceScope::AlignedDomainColumns => {
                if !aligned_t2.is_finite() || aligned_t2 <= 1e-6 {
                    return;
                }
                let missing_t2 = (self.sum_active_t_jet_sq - aligned_t2).max(0.0);
                let mismatched_t2 = (aligned_t2 - matched_t2).max(0.0);
                let prior_w = 0.25 * missing_t2;
                let p_adj = (mismatched_t2 + prior_w * 0.50) / (aligned_t2 + prior_w);
                let d = (p_adj * self.sum_active_t_jet_sq).clamp(0.0, self.sum_active_t_jet_sq);
                let row_scale = self.sum_active_t_jet_sq / (aligned_t2 + prior_w);
                (d, Some((prior_w, row_scale)))
            }
        };
        if !d_s_f64.is_finite() {
            return;
        }
        self.n_qualifying_rows += 1;
        let d_s = d_s_f64 as f32;
        let full_mismatch_q = self.sum_active_t_jet_sq_q.saturating_sub(matched_t2_q);
        let aligned_mismatch_q = aligned_t2_q.saturating_sub(matched_t2_q);
        let safe_w = if row_weight.is_finite() && row_weight > 0.0 {
            row_weight
        } else {
            0.0
        };
        self.update_min_dists_for_row(
            raw_row,
            d_s,
            full_mismatch_q,
            aligned_mismatch_q,
            aligned_loo_params,
            safe_w,
        );
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "d_s_loo_f64 is clamped to [0, sum_active_t_jet_sq] and fits finitely in f32"
    )]
    fn update_min_dists_for_row(
        &mut self,
        raw_row: &[u8],
        d_s: f32,
        full_mismatch_q: u64,
        aligned_mismatch_q: u64,
        aligned_loo_params: Option<(f64, f64)>,
        row_weight: f64,
    ) {
        let fallback_d_norm = self.sum_active_t_jet_sq.max(1e-6);
        for &c_u16 in &self.active_cols {
            let c = usize::from(c_u16);
            let s_aa = usize::from(normalize_aa_byte(raw_row[c]));
            if s_aa < 20 {
                if d_s < self.min_dist_1[c][s_aa] {
                    self.min_dist_2[c][s_aa] = self.min_dist_1[c][s_aa];
                    self.min_dist_1[c][s_aa] = d_s;
                } else if d_s < self.min_dist_2[c][s_aa] {
                    self.min_dist_2[c][s_aa] = d_s;
                }

                // Leave-one-column-out distance (`INV-V30-WTFREE-GEMME`): subtract exact
                // `I[s[c] != q[c]] * t_c^2` in associative fixed-point before scaling.
                let sub_q = if s_aa == usize::from(self.q_norm[c]) {
                    0
                } else {
                    self.t_jet_sq_q[c]
                };
                let d_s_loo_f64 = match aligned_loo_params {
                    None => {
                        let num_full_loo =
                            (full_mismatch_q.saturating_sub(sub_q) as f64) * LOO_T2_FIXED_INV_SCALE;
                        num_full_loo.clamp(0.0, self.sum_active_t_jet_sq)
                    }
                    Some((prior_w, row_scale)) => {
                        let num_aligned_loo = (aligned_mismatch_q.saturating_sub(sub_q) as f64)
                            * LOO_T2_FIXED_INV_SCALE;
                        ((num_aligned_loo + 0.50 * prior_w) * row_scale)
                            .clamp(0.0, self.sum_active_t_jet_sq)
                    }
                };
                let d_s_loo = d_s_loo_f64 as f32;
                if d_s_loo.is_finite() {
                    if d_s_loo < self.min_dist_1_loo[c][s_aa] {
                        self.min_dist_2_loo[c][s_aa] = self.min_dist_1_loo[c][s_aa];
                        self.min_dist_1_loo[c][s_aa] = d_s_loo;
                    } else if d_s_loo < self.min_dist_2_loo[c][s_aa] {
                        self.min_dist_2_loo[c][s_aa] = d_s_loo;
                    }
                    if row_weight > 0.0 {
                        let d_norm = self
                            .boltz_d95_col
                            .as_ref()
                            .and_then(|v| v.get(c).copied())
                            .filter(|v| v.is_finite())
                            .unwrap_or(fallback_d_norm)
                            .max(1e-6);
                        let u_loo = d_s_loo_f64 / d_norm;
                        self.boltz_z_b4[c][s_aa] +=
                            row_weight * (-BOLTZMANN_LOO_BETA_LOW * u_loo).exp();
                        self.boltz_z_b16[c][s_aa] +=
                            row_weight * (-BOLTZMANN_LOO_BETA_HIGH * u_loo).exp();
                    }
                }
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Boltzmann-LOO potentials are centered and clamped to [-20.0, 20.0] before cast to f32"
    )]
    fn finalize_boltz_loo_column(
        &self,
        c: usize,
        t_c: f32,
        q_aa: usize,
        has_boltz: bool,
        wt_gamma0: f64,
    ) -> ([f32; 20], [f32; 20]) {
        if !has_boltz {
            return ([0.0f32; 20], [0.0f32; 20]);
        }
        let center_beta = |z_row: &[f64; 20], beta: f64| -> [f32; 20] {
            let scale = f64::from(t_c) / beta;
            let mut raw = [0.0f64; 20];
            let mut sum = 0.0f64;
            for (a, raw_slot) in raw.iter_mut().enumerate() {
                let mut z = z_row[a];
                if wt_gamma0 > 0.0 && a == q_aa {
                    z += wt_gamma0;
                }
                let val = scale * (z.max(0.0) + BOLTZMANN_LOO_Z_EPS).ln();
                *raw_slot = val;
                sum += val;
            }
            let mean = sum / 20.0;
            let mut out = [0.0f32; 20];
            for (a, slot) in out.iter_mut().enumerate() {
                let centered = (raw[a] - mean) as f32;
                if centered.is_finite() {
                    *slot = centered.clamp(-BOLTZMANN_LOO_PHI_CLAMP, BOLTZMANN_LOO_PHI_CLAMP);
                }
            }
            out
        };
        (
            center_beta(&self.boltz_z_b4[c], BOLTZMANN_LOO_BETA_LOW),
            center_beta(&self.boltz_z_b16[c], BOLTZMANN_LOO_BETA_HIGH),
        )
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "centered WT-free potentials and log2 counts fit finitely in f32"
    )]
    fn finalize_wtfree_column(
        &self,
        c: usize,
        t_c: f32,
        has_epi: bool,
        d_ceil: f32,
        tau: f32,
        log2_max_ng: f32,
    ) -> ([f32; 20], [f32; 20]) {
        let mut epi_out = [0.0f32; 20];
        if has_epi {
            let d1_loo_row = &self.min_dist_1_loo[c];
            let d2_loo_row = &self.min_dist_2_loo[c];
            let mut u_epi = [0.0f32; 20];
            let mut sum_epi = 0.0f64;
            for a in 0..20 {
                let d1_loo = d1_loo_row[a];
                let val = if d1_loo.is_finite() {
                    let d_eff_loo =
                        effective_gemme_min_dist_with_params(d1_loo, d2_loo_row[a], d_ceil, tau);
                    -t_c * (d_eff_loo / d_ceil).min(1.0) * log2_max_ng
                } else {
                    -t_c * log2_max_ng
                };
                u_epi[a] = val;
                sum_epi += f64::from(val);
            }
            let mean_epi = (sum_epi / 20.0) as f32;
            for a in 0..20 {
                let centered = u_epi[a] - mean_epi;
                if centered.is_finite() {
                    epi_out[a] = centered;
                }
            }
        }

        let lw7_hom = &self.lw7_counts_hom[c];
        let mut u_ind = [0.0f32; 20];
        let mut sum_ind = 0.0f64;
        for a in 0..20 {
            let cls_a = usize::from(LW7_CLASS_LUT[a]);
            let log_lw7 = (f64::from(lw7_hom[cls_a]) + 1.0).log2() as f32;
            let val = t_c * log_lw7;
            u_ind[a] = val;
            sum_ind += f64::from(val);
        }
        let mean_ind = (sum_ind / 20.0) as f32;
        let mut ind_out = [0.0f32; 20];
        for a in 0..20 {
            let centered = u_ind[a] - mean_ind;
            if centered.is_finite() {
                ind_out[a] = centered;
            }
        }
        (epi_out, ind_out)
    }

    fn compute_canonical_eff_dist(&self, d_ceil: f32, tau: f32) -> (Vec<[f32; 20]>, f32) {
        let mut eff_dist = vec![[f32::INFINITY; 20]; self.c_len];
        let mut d_max = 0.0f32;
        for &c_u16 in &self.active_cols {
            let c = usize::from(c_u16);
            let q_aa = usize::from(self.q_norm[c]);
            let eff_row = &mut eff_dist[c];
            let d1_row = &self.min_dist_1[c];
            let d2_row = &self.min_dist_2[c];
            for (a, eff_slot) in eff_row.iter_mut().enumerate() {
                if a == q_aa {
                    *eff_slot = 0.0;
                    continue;
                }
                let d1 = d1_row[a];
                if !d1.is_finite() {
                    continue;
                }
                let d_eff = effective_gemme_min_dist_with_params(d1, d2_row[a], d_ceil, tau);
                *eff_slot = d_eff;
                if d_eff > d_max {
                    d_max = d_eff;
                }
            }
        }
        (eff_dist, d_max)
    }

    fn finalize_eq8_landscapes(
        &self,
        raw_ind: &[f32],
        raw_epi: &[f32],
        has_epi: bool,
        log2_max_ng: f32,
    ) -> Eq8Landscapes {
        // Canonical Laine et al. (2019) Eq. 8 independent [0, 1] mid-rank normalization, centered
        // at exact WT rank and projected onto uniform protein-wide bit scale `S = log2(N_max)`.
        let (w_indep, w_epi) = if has_epi {
            (GEMME_EQ8_INDEP_WEIGHT, GEMME_EQ8_EPI_WEIGHT)
        } else {
            (1.0, 0.0)
        };
        let (rank_ind, r_ind_wt) = rank_normalize_eq8_unit_interval(raw_ind);
        let (rank_epi, r_epi_wt) = if has_epi {
            rank_normalize_eq8_unit_interval(raw_epi)
        } else {
            (Vec::new(), 0.5)
        };
        let scale_ind = w_indep * log2_max_ng;
        let scale_epi = w_epi * log2_max_ng;

        let mut dms_delta_e_indep = vec![[0.0f32; 20]; self.c_len];
        let mut dms_delta_e_epistatic = vec![[0.0f32; 20]; self.c_len];
        let mut dms_delta_e_combined = vec![[0.0f32; 20]; self.c_len];
        for (slot_col, &c_u16) in self.active_cols.iter().enumerate() {
            let c = usize::from(c_u16);
            let q_aa = usize::from(self.q_norm[c]);
            let base = slot_col * 20;
            for a in 0..20 {
                if a == q_aa {
                    continue;
                }
                let idx = base + a;
                let indep = scale_ind * (rank_ind[idx] - r_ind_wt);
                let epi = if has_epi {
                    (scale_epi * (rank_epi[idx] - r_epi_wt)).min(0.0)
                } else {
                    0.0
                };
                let indep_clean = if indep == 0.0 { 0.0 } else { indep };
                let epi_clean = if epi == 0.0 { 0.0 } else { epi };
                let total = indep_clean + epi_clean;
                if indep_clean.is_finite() && epi_clean.is_finite() && total.is_finite() {
                    dms_delta_e_indep[c][a] = indep_clean;
                    dms_delta_e_epistatic[c][a] = epi_clean;
                    dms_delta_e_combined[c][a] = if total == 0.0 { 0.0 } else { total };
                }
            }
        }
        Eq8Landscapes {
            indep: dms_delta_e_indep,
            epistatic: dms_delta_e_epistatic,
            combined: dms_delta_e_combined,
        }
    }

    /// Finalizes accumulated `LW-I-7` counts, `(min_dist_1, min_dist_2)`, and Multi-$\beta$
    /// Boltzmann-LOO (at strictly WT-free `wt_gamma0 == 0.0`) into a canonical
    /// Laine et al. (2019) Eqs. 2–8 [`GemmeEpistasisResult`] on base-2 bit scale.
    #[inline]
    #[must_use]
    pub fn finish(self) -> Option<GemmeEpistasisResult> {
        self.finish_with_boltz_gamma0(0.0)
    }

    /// Finalizes accumulated `LW-I-7` counts, `(min_dist_1, min_dist_2)`, and Multi-$\beta$
    /// Boltzmann-LOO with optional inference-only Bayesian WT survival weight `boltz_wt_gamma0 >= 0.0`
    /// (`0.0` strictly during shard extraction; `INV-V40-SHARD-V4-2`).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log2_max_ng in [1, 32], pe_ind in [-32, +32], and sum_active_t_jet_sq <= u16::MAX fit losslessly/finitely in f32"
    )]
    pub fn finish_with_boltz_gamma0(self, boltz_wt_gamma0: f32) -> Option<GemmeEpistasisResult> {
        let max_col_ng = self
            .active_cols
            .iter()
            .map(|&c| self.col_non_gap[usize::from(c)])
            .max()
            .unwrap_or(0);
        if max_col_ng < 2 {
            return None;
        }
        let gamma0_f64 = if boltz_wt_gamma0.is_finite() && boltz_wt_gamma0 > 0.0 {
            f64::from(boltz_wt_gamma0)
        } else {
            0.0
        };
        let log2_max_ng = f64::from(max_col_ng).log2() as f32;
        let has_epi = self.n_qualifying_rows >= MIN_GEMME_GLOBAL_COV_ROWS;
        let has_boltz = self.n_qualifying_rows >= 2;
        let d_ceil = (self.sum_active_t_jet_sq as f32).max(1e-6);
        let tau = GEMME_SECOND_MIN_OUTLIER_GAP * d_ceil;
        let (eff_dist, d_max) = if has_epi {
            self.compute_canonical_eff_dist(d_ceil, tau)
        } else {
            (Vec::new(), 0.0f32)
        };
        let d_max_safe = if d_max > 1e-6 { d_max } else { d_ceil };

        let m_entries = self.active_cols.len() * 20;
        let mut raw_ind = vec![0.0f32; m_entries];
        let mut raw_epi = if has_epi {
            vec![0.0f32; m_entries]
        } else {
            Vec::new()
        };
        let mut e_epi_wtfree = vec![[0.0f32; 20]; self.c_len];
        let mut e_ind_wtfree = vec![[0.0f32; 20]; self.c_len];
        let mut boltz_loo_b4 = vec![[0.0f32; 20]; self.c_len];
        let mut boltz_loo_b16 = vec![[0.0f32; 20]; self.c_len];

        for (slot_col, &c_u16) in self.active_cols.iter().enumerate() {
            let c = usize::from(c_u16);
            let q_aa = usize::from(self.q_norm[c]);
            let q_cls = usize::from(LW7_CLASS_LUT[q_aa]);
            let t_c = self.t_jet[c].clamp(0.0, 1.0).max(GEMME_EQ8_TRACE_FLOOR);
            let lw7_row = &self.lw7_counts[c];
            let wt_lw7_laplace = f64::from(lw7_row[q_cls]) + 1.0;
            let base = slot_col * 20;
            for a in 0..20 {
                if a == q_aa {
                    continue;
                }
                let cls_a = usize::from(LW7_CLASS_LUT[a]);
                let pe_ind = if cls_a == q_cls {
                    0.0f32
                } else {
                    let mut_lw7_laplace = f64::from(lw7_row[cls_a]) + 1.0;
                    (mut_lw7_laplace / wt_lw7_laplace).log2() as f32
                };
                let ind_raw = t_c * pe_ind;
                if ind_raw.is_finite() {
                    raw_ind[base + a] = ind_raw;
                }
                if has_epi {
                    let d_eff = eff_dist[c][a];
                    let pe_epi = if d_eff.is_finite() {
                        -(d_eff / d_max_safe).min(1.0) * log2_max_ng
                    } else {
                        -log2_max_ng
                    };
                    let epi_raw = t_c * pe_epi;
                    if epi_raw.is_finite() {
                        raw_epi[base + a] = epi_raw;
                    }
                }
            }

            // Strictly WT-free LOO epistatic & homolog-only independent potentials (`INV-V30-WTFREE-GEMME`).
            let (wtfree_epi, wtfree_ind) =
                self.finalize_wtfree_column(c, t_c, has_epi, d_ceil, tau, log2_max_ng);
            e_epi_wtfree[c] = wtfree_epi;
            e_ind_wtfree[c] = wtfree_ind;

            // Multi-beta Boltzmann-LOO potentials (`INV-V40-SHARD-V4-2`).
            let (phi_b4, phi_b16) =
                self.finalize_boltz_loo_column(c, t_c, q_aa, has_boltz, gamma0_f64);
            boltz_loo_b4[c] = phi_b4;
            boltz_loo_b16[c] = phi_b16;
        }

        let Eq8Landscapes {
            indep: dms_delta_e_indep,
            epistatic: dms_delta_e_epistatic,
            combined: dms_delta_e_combined,
        } = self.finalize_eq8_landscapes(&raw_ind, &raw_epi, has_epi, log2_max_ng);

        Some(GemmeEpistasisResult {
            t_jet: self.t_jet,
            dms_delta_e_indep,
            dms_delta_e_epistatic,
            dms_delta_e_combined,
            e_epi_wtfree,
            e_ind_wtfree,
            boltz_loo_b4,
            boltz_loo_b16,
        })
    }
}

/// Computes strictly homolog-only per-column conservation trace $T_{\text{hom}}(c) \in [0.0, 1.0]$
/// (`(1 - H(c)/log2(20)) * clamp(occ(c)/0.5, 0, 1)`, zero when `col_ng == 0`) with zero dependence
/// on query/anchor Row 0 (`INV-V40-SHARD-V4-2`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Conservation trace in [0.0, 1.0] fits cleanly in f32"
)]
pub fn compute_homolog_conservation_trace(
    homolog_msa: &[u8],
    n_homologs: usize,
    c_len: usize,
) -> Vec<f32> {
    if c_len == 0 || n_homologs == 0 || n_homologs.checked_mul(c_len) != Some(homolog_msa.len()) {
        return vec![0.0f32; c_len];
    }
    let mut counts = vec![[0u32; 20]; c_len];
    let mut col_ng = vec![0u32; c_len];
    for r in 0..n_homologs {
        let row = &homolog_msa[r * c_len..(r + 1) * c_len];
        for (c, &raw_b) in row.iter().enumerate() {
            let b = normalize_aa_byte(raw_b);
            if b < FLAT_MSA_GAP_BYTE {
                counts[c][usize::from(b)] += 1;
                col_ng[c] += 1;
            }
        }
    }
    let inv_log2_20 = 1.0 / 20.0f64.log2();
    let inv_m = 1.0 / (n_homologs as f64);
    let mut t_hom = vec![0.0f32; c_len];
    for c in 0..c_len {
        let ng = col_ng[c];
        if ng == 0 {
            continue;
        }
        let occ = (f64::from(ng) * inv_m).clamp(0.0, 1.0);
        let inv_ng = 1.0 / f64::from(ng);
        let mut h = 0.0f64;
        for &cnt in &counts[c] {
            if cnt > 0 {
                let p = f64::from(cnt) * inv_ng;
                h -= p * p.log2();
            }
        }
        let cons = (1.0 - h * inv_log2_20).clamp(0.0, 1.0);
        let occ_factor = (occ / 0.5).clamp(0.0, 1.0);
        t_hom[c] = (cons * occ_factor).clamp(0.0, 1.0) as f32;
    }
    t_hom
}

/// Compact per-qualifying-row associative fixed-point distance record for exact column-wise
/// $d_{95}^{(-i)}$ computation (`O(Q)` memory, `<= 20 KiB` at `Q <= 512`).
struct QualifyingLooRowMeta {
    row_idx: usize,
    full_mismatch_q: u64,
    aligned_mismatch_q: u64,
    aligned_params: Option<(f64, f64)>,
}

/// Computes exact, strictly $q_i$-independent per-column 95th-percentile LOO evolutionary distance
/// $d_{95}^{(-i)}$ over qualifying homolog rows (`INV-V40-SHARD-V4-2`).
fn compute_exact_loo_d95_per_col(
    stats: &GemmeStreamingStats,
    homolog_msa: &[u8],
    n_homologs: usize,
) -> (Vec<f64>, usize) {
    let c_len = stats.c_len;
    let fallback = stats.sum_active_t_jet_sq.max(1e-6);
    let mut qual_rows: Vec<QualifyingLooRowMeta> = Vec::with_capacity(n_homologs);

    for r in 0..n_homologs {
        let raw_row = &homolog_msa[r * c_len..(r + 1) * c_len];
        let mut row_non_gap = 0usize;
        let mut aligned_t2 = 0.0f64;
        let mut aligned_t2_q = 0u64;
        let mut matched_t2_q = 0u64;
        for &c_u16 in &stats.active_cols {
            let c = usize::from(c_u16);
            let b = normalize_aa_byte(raw_row[c]);
            if b < FLAT_MSA_GAP_BYTE {
                let t2 = f64::from(stats.t_jet_sq[c]);
                let t2_q = stats.t_jet_sq_q[c];
                row_non_gap += 1;
                aligned_t2 += t2;
                aligned_t2_q = aligned_t2_q.saturating_add(t2_q);
                if b == stats.q_norm[c] {
                    matched_t2_q = matched_t2_q.saturating_add(t2_q);
                }
            }
        }
        if row_non_gap < stats.min_overlap || row_non_gap < stats.min_aligned_non_gap {
            continue;
        }
        let aligned_params = match stats.distance_scope {
            GemmeDistanceScope::FullQuery => None,
            GemmeDistanceScope::AlignedDomainColumns => {
                if !aligned_t2.is_finite() || aligned_t2 <= 1e-6 {
                    continue;
                }
                let missing_t2 = (stats.sum_active_t_jet_sq - aligned_t2).max(0.0);
                let prior_w = 0.25 * missing_t2;
                let row_scale = stats.sum_active_t_jet_sq / (aligned_t2 + prior_w);
                if !row_scale.is_finite() {
                    continue;
                }
                Some((prior_w, row_scale))
            }
        };
        qual_rows.push(QualifyingLooRowMeta {
            row_idx: r,
            full_mismatch_q: stats.sum_active_t_jet_sq_q.saturating_sub(matched_t2_q),
            aligned_mismatch_q: aligned_t2_q.saturating_sub(matched_t2_q),
            aligned_params,
        });
    }

    let n_qual = qual_rows.len();
    let mut d95_per_col = vec![fallback; c_len];
    if n_qual < 2 {
        return (d95_per_col, n_qual);
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0.95 * (n_qual - 1) is strictly in [0, n_qual - 1]"
    )]
    let k95 = ((0.95 * ((n_qual - 1) as f64)).floor() as usize).min(n_qual - 1);
    let mut col_dists = vec![0.0f64; n_qual];

    for &c_u16 in &stats.active_cols {
        let c = usize::from(c_u16);
        let q_c = stats.q_norm[c];
        let t2_q_c = stats.t_jet_sq_q[c];
        for (dst, qr) in col_dists.iter_mut().zip(qual_rows.iter()) {
            let s_b = normalize_aa_byte(homolog_msa[qr.row_idx * c_len + c]);
            *dst = match qr.aligned_params {
                None => {
                    let sub_q = if s_b == q_c { 0 } else { t2_q_c };
                    ((qr.full_mismatch_q.saturating_sub(sub_q) as f64) * LOO_T2_FIXED_INV_SCALE)
                        .clamp(0.0, stats.sum_active_t_jet_sq)
                }
                Some((prior_w, row_scale)) => {
                    let sub_q = if s_b < FLAT_MSA_GAP_BYTE && s_b != q_c {
                        t2_q_c
                    } else {
                        0
                    };
                    let num_aligned_loo = (qr.aligned_mismatch_q.saturating_sub(sub_q) as f64)
                        * LOO_T2_FIXED_INV_SCALE;
                    ((num_aligned_loo + 0.50 * prior_w) * row_scale)
                        .clamp(0.0, stats.sum_active_t_jet_sq)
                }
            };
        }
        let (_, nth, _) = col_dists.select_nth_unstable_by(k95, f64::total_cmp);
        d95_per_col[c] = (*nth).max(1e-6);
    }

    (d95_per_col, n_qual)
}

/// Computes strictly homolog-only Multi-$\beta$ Boltzmann-LOO ($\beta \in \{4.0, 16.0\}$) and
/// homolog-only $E_{\text{ind}}$ using homolog-only conservation trace $T_{\text{hom}}$, exact
/// per-column $d_{95}^{(-i)}$, and associative $2^{44}$ fixed-point $d_s^{(-i)}$
/// (`INV-V40-SHARD-V4-2`).
///
/// `homolog_msa` MUST strictly exclude Row 0 (`len == n_homologs * anchor_residues.len()`), and
/// `homolog_weights` MUST be computed strictly over `homolog_msa` (`len == n_homologs`).
/// When `params.wt_gamma0 == 0.0`, guarantees bit-exact `max |Δ| == 0.0` under arbitrary
/// single-site mutation of `anchor_residues[i]`.
#[must_use]
pub fn compute_boltzmann_loo_from_homologs(
    anchor_residues: &[Residue],
    homolog_msa: &[u8],
    homolog_weights: &[f32],
    n_homologs: usize,
    params: BoltzmannLooParams,
) -> Option<BoltzmannLooResult> {
    let c_len = anchor_residues.len();
    if c_len < 2
        || c_len > usize::from(u16::MAX)
        || n_homologs < 2
        || n_homologs.checked_mul(c_len) != Some(homolog_msa.len())
        || homolog_weights.len() != n_homologs
    {
        return None;
    }

    let mut q_norm = Vec::with_capacity(c_len);
    for &res in anchor_residues {
        if let Some(idx) = canonical_aa_index(res) {
            q_norm.push(u8::try_from(idx).unwrap_or(FLAT_MSA_GAP_BYTE));
        } else {
            q_norm.push(FLAT_MSA_GAP_BYTE);
        }
    }

    let mut col_ng = vec![0u32; c_len];
    for r in 0..n_homologs {
        let row = &homolog_msa[r * c_len..(r + 1) * c_len];
        for (c, &b) in row.iter().enumerate() {
            if normalize_aa_byte(b) < FLAT_MSA_GAP_BYTE {
                col_ng[c] += 1;
            }
        }
    }
    let inv_m = 1.0 / (n_homologs as f32);
    let col_occ: Vec<f32> = col_ng
        .iter()
        .map(|&cnt| ((cnt as f32) * inv_m).clamp(0.0, 1.0))
        .collect();
    let t_hom = compute_homolog_conservation_trace(homolog_msa, n_homologs, c_len);

    // If all covered columns are hypervariable (`sum t_hom^2 <= 1e-6`), fall back to uniform 1.0
    // on covered active columns so Boltzmann-LOO remains well-conditioned.
    let sum_t2: f64 = (0..c_len)
        .filter(|&c| q_norm[c] < FLAT_MSA_GAP_BYTE && col_occ[c] > 0.0)
        .map(|c| {
            let t = f64::from(t_hom[c].clamp(0.0, 1.0));
            t * t
        })
        .sum();
    let t_for_stats = if sum_t2 > 1e-6 {
        t_hom.clone()
    } else {
        (0..c_len)
            .map(|c| {
                if q_norm[c] < FLAT_MSA_GAP_BYTE && col_occ[c] > 0.0 {
                    1.0f32
                } else {
                    0.0f32
                }
            })
            .collect()
    };

    let stats = GemmeStreamingStats::from_t_jet(
        q_norm,
        &col_occ,
        t_for_stats,
        params.distance_scope,
        GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
    )?;
    let (d95_per_col, n_qualifying_rows) =
        compute_exact_loo_d95_per_col(&stats, homolog_msa, n_homologs);
    let mut stats = stats.with_boltz_d95_per_col(d95_per_col);
    for (r, &w_f32) in homolog_weights.iter().enumerate().take(n_homologs) {
        stats.push_weighted_row(&homolog_msa[r * c_len..(r + 1) * c_len], f64::from(w_f32));
    }
    let res = stats.finish_with_boltz_gamma0(params.wt_gamma0)?;
    Some(BoltzmannLooResult {
        t_hom,
        phi_b4: res.boltz_loo_b4,
        phi_b16: res.boltz_loo_b16,
        e_epi_wtfree: res.e_epi_wtfree,
        e_ind_wtfree: res.e_ind_wtfree,
        n_qualifying_rows,
    })
}

/// Evaluates whether GEMME activation preconditions hold before preparing the normalized MSA
/// (`INV-GEMME-VIRAL-ACTIVATION-10`).
#[inline]
fn passes_pre_prepare_activation_gate(c_len: usize, n_rows: usize, effective_neff: f32) -> bool {
    c_len >= 2
        && u16::try_from(c_len).is_ok()
        && n_rows >= MIN_GEMME_SAMPLED_ROWS
        && effective_neff.is_finite()
        && (effective_neff >= MIN_GEMME_EFFECTIVE_NEFF
            || n_rows >= MIN_GEMME_UNIQUE_HOMOLOGS_OVERRIDE)
}

/// Evaluates the exact post-deduplication GEMME activation gate (`INV-GEMME-VIRAL-ACTIVATION-10`):
/// activates iff `effective_neff >= 4.0 || n_unique_non_query_homologs >= 16` (with `>= 2` unique
/// homologs always required).
#[inline]
fn passes_post_dedup_activation_gate(effective_neff: f32, n_unique_homologs: usize) -> bool {
    n_unique_homologs >= 2
        && (effective_neff >= MIN_GEMME_EFFECTIVE_NEFF
            || n_unique_homologs >= MIN_GEMME_UNIQUE_HOMOLOGS_OVERRIDE)
}

/// Builds canonical Engelen (2009) all-subtree $T_{\text{JET}}$ from a bounded `pool_flat_msa`
/// (`<= 4,096` rows) and returns an initialized [`GemmeStreamingStats`] ready to stream up to
/// [`MAX_GEMME_STREAMING_ROWS`] (`20,000`) rows (`INV-GEMME-STREAMING-20K-11`).
///
/// Returns `None` when activation preconditions (`INV-GEMME-VIRAL-ACTIVATION-10`) or shape
/// invariants fail.
#[must_use]
pub fn prepare_gemme_streaming_stats(
    centroid_residues: &[Residue],
    pool_flat_msa: &[u8],
    pool_n_rows: usize,
    effective_neff: f32,
    distance_scope: GemmeDistanceScope,
    self_copy_policy: GemmeSelfCopyPolicy,
) -> Option<GemmeStreamingStats> {
    let c_len = centroid_residues.len();
    if !passes_pre_prepare_activation_gate(c_len, pool_n_rows, effective_neff)
        || pool_n_rows.checked_mul(c_len) != Some(pool_flat_msa.len())
    {
        return None;
    }
    let msa = prepare_normalized_gemme_msa(centroid_residues, pool_flat_msa, pool_n_rows)?;
    if !passes_post_dedup_activation_gate(effective_neff, msa.unique_homologs.len()) {
        return None;
    }
    let t_jet = compute_joint_evolutionary_trace(&msa, distance_scope);
    GemmeStreamingStats::from_t_jet(
        msa.q_norm,
        &msa.col_non_gap_occ,
        t_jet,
        distance_scope,
        self_copy_policy,
    )
}

/// Computes canonical clean-room GEMME ($T_{\text{JET}}$ + `LW-I-7` $\Delta E_{\text{indep}}$ +
/// 20-AA $D_{\text{evol}}$ $\Delta E_{\text{epi}}$) from a row-major `n_rows × L` flat MSA matrix
/// using [`GemmeDistanceScope::AlignedDomainColumns`].
#[must_use]
pub fn compute_gemme_epistasis_from_flat_msa(
    centroid_residues: &[Residue],
    flat_msa: &[u8],
    n_rows: usize,
    effective_neff: f32,
) -> Option<GemmeEpistasisResult> {
    compute_gemme_epistasis_from_flat_msa_with_scope(
        centroid_residues,
        flat_msa,
        n_rows,
        effective_neff,
        GemmeDistanceScope::AlignedDomainColumns,
    )
}

/// Computes canonical clean-room GEMME with an explicit [`GemmeDistanceScope`] controlling whether
/// evolutionary distance $D_{\text{evol}}(q, s)$ normalizes over mutually aligned domain columns
/// or full query.
#[must_use]
pub fn compute_gemme_epistasis_from_flat_msa_with_scope(
    centroid_residues: &[Residue],
    flat_msa: &[u8],
    n_rows: usize,
    effective_neff: f32,
    distance_scope: GemmeDistanceScope,
) -> Option<GemmeEpistasisResult> {
    let c_len = centroid_residues.len();
    if !passes_pre_prepare_activation_gate(c_len, n_rows, effective_neff)
        || n_rows.checked_mul(c_len) != Some(flat_msa.len())
    {
        return None;
    }
    let msa = prepare_normalized_gemme_msa(centroid_residues, flat_msa, n_rows)?;
    if !passes_post_dedup_activation_gate(effective_neff, msa.unique_homologs.len()) {
        return None;
    }
    let t_jet = compute_joint_evolutionary_trace(&msa, distance_scope);
    let mut stats = GemmeStreamingStats::from_t_jet(
        msa.q_norm,
        &msa.col_non_gap_occ,
        t_jet,
        distance_scope,
        GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
    )?;
    for r in 0..msa.n_homologs {
        stats.push_row(&msa.homolog_msa[r * c_len..(r + 1) * c_len]);
    }
    stats.finish()
}

/// Computes canonical clean-room GEMME by unpacking `col_residue_masks` into a canonical row-major
/// `flat_msa` (`O(N * L)` via `trailing_zeros`) and delegating to [`compute_gemme_epistasis_from_flat_msa`].
#[must_use]
pub fn compute_gemme_epistasis_from_bitmasks(
    centroid_residues: &[Residue],
    col_residue_masks: &[[SampledRowBitmask; 21]],
    sampled_rows: usize,
    effective_neff: f32,
) -> Option<GemmeEpistasisResult> {
    let c_len = centroid_residues.len();
    let n_rows = sampled_rows.min(MAX_EPISTASIS_SAMPLED_ROWS);
    if !passes_pre_prepare_activation_gate(c_len, n_rows, effective_neff)
        || col_residue_masks.len() != c_len
    {
        return None;
    }

    let total_cells = n_rows.checked_mul(c_len)?;
    let mut flat_msa = vec![FLAT_MSA_GAP_BYTE; total_cells];
    let words_needed = n_rows.div_ceil(64);
    for (col_idx, masks) in col_residue_masks.iter().enumerate() {
        for (aa_idx, mask) in masks[..20].iter().enumerate() {
            let aa_u8 = u8::try_from(aa_idx).unwrap_or(FLAT_MSA_GAP_BYTE);
            for (word_idx, &raw_word) in mask.0[..words_needed].iter().enumerate() {
                let mut w = raw_word;
                let row_base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    let row = row_base + bit;
                    if row < n_rows {
                        flat_msa[row * c_len + col_idx] = aa_u8;
                    }
                    w &= w - 1;
                }
            }
        }
    }

    compute_gemme_epistasis_from_flat_msa(centroid_residues, &flat_msa, n_rows, effective_neff)
}

#[inline]
fn normalize_aa_byte(b: u8) -> u8 {
    if b < FLAT_MSA_GAP_BYTE {
        b
    } else {
        FLAT_MSA_GAP_BYTE
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Quantized p-distance in [0.0, 1.0] scaled by 1e6 fits exactly in u32 (0..=1_000_000)"
)]
fn quantize_p_dist(mismatches: u32, shared: u32) -> u32 {
    if shared == 0 {
        1_000_000
    } else {
        let p = (f64::from(mismatches) / f64::from(shared)).clamp(0.0, 1.0);
        (p * 1_000_000.0).round() as u32
    }
}

fn prepare_normalized_gemme_msa(
    centroid_residues: &[Residue],
    flat_msa: &[u8],
    n_rows: usize,
) -> Option<PreparedGemmeMsa> {
    let c_len = centroid_residues.len();
    let mut q_norm = Vec::with_capacity(c_len);
    let mut q_non_gap = 0usize;
    for &res in centroid_residues {
        if let Some(idx) = canonical_aa_index(res) {
            q_norm.push(u8::try_from(idx).unwrap_or(FLAT_MSA_GAP_BYTE));
            q_non_gap += 1;
        } else {
            q_norm.push(FLAT_MSA_GAP_BYTE);
        }
    }
    if q_non_gap == 0 {
        return None;
    }

    let min_overlap = (q_non_gap / 4).clamp(1, 15);
    let mut homolog_msa = Vec::with_capacity(flat_msa.len());
    let mut scratch_row = vec![FLAT_MSA_GAP_BYTE; c_len];
    let mut skipped_one_self = false;
    let mut raw_keys: Vec<CanonicalHomologKey> = Vec::with_capacity(n_rows);
    let mut col_non_gap_counts = vec![0u32; c_len];

    for r in 0..n_rows {
        let src = &flat_msa[r * c_len..(r + 1) * c_len];
        for (dst, &b) in scratch_row.iter_mut().zip(src.iter()) {
            *dst = normalize_aa_byte(b);
        }
        let (mismatches, shared) =
            count_pairwise_mismatches_and_shared(&q_norm, &scratch_row, FLAT_MSA_GAP_BYTE);
        if (shared as usize) < min_overlap {
            continue;
        }
        // Permutation-invariant single self-copy removal (`INV-GEMME-PERMUTATION-INVARIANT-3`):
        // omit at most one exact normalized copy of `q_norm` regardless of input row order.
        if !skipped_one_self && mismatches == 0 && scratch_row == q_norm {
            skipped_one_self = true;
            continue;
        }

        let homolog_idx = raw_keys.len();
        for (cnt, &b) in col_non_gap_counts.iter_mut().zip(scratch_row.iter()) {
            *cnt += u32::from(b < FLAT_MSA_GAP_BYTE);
        }
        let dist_q = quantize_p_dist(mismatches, shared);
        homolog_msa.extend_from_slice(&scratch_row);
        raw_keys.push(CanonicalHomologKey {
            row_idx: homolog_idx,
            dist_q,
            shared_q: shared,
            mismatches_q: mismatches,
            row_hash: 0,
        });
    }

    let n_homologs = raw_keys.len();
    if n_homologs < 2 {
        return None;
    }

    let covered_q_cols = q_norm
        .iter()
        .zip(col_non_gap_counts.iter())
        .filter(|&(&q, &cnt)| q < FLAT_MSA_GAP_BYTE && cnt > 0)
        .count();
    if covered_q_cols == 0 {
        return None;
    }

    let inv_n = 1.0 / (n_homologs as f32);
    let col_non_gap_occ: Vec<f32> = col_non_gap_counts
        .iter()
        .map(|&cnt| ((cnt as f32) * inv_n).clamp(0.0, 1.0))
        .collect();
    let unique_homologs =
        canonicalize_and_dedup_homolog_keys(raw_keys, &homolog_msa, &col_non_gap_counts, c_len);
    if unique_homologs.is_empty() {
        return None;
    }

    Some(PreparedGemmeMsa {
        c_len,
        q_norm,
        homolog_msa,
        n_homologs,
        covered_q_cols,
        col_non_gap_occ,
        unique_homologs,
    })
}

fn canonicalize_and_dedup_homolog_keys(
    mut raw_keys: Vec<CanonicalHomologKey>,
    homolog_msa: &[u8],
    col_non_gap_counts: &[u32],
    c_len: usize,
) -> Vec<CanonicalHomologKey> {
    // Hash strictly over covered columns (`col_non_gap_counts[c] > 0`) so adding or removing
    // zero-homolog terminal tags/overhangs is bit-for-bit invariant across tie-breaking & sub-trees.
    let covered_cols: Vec<usize> = col_non_gap_counts
        .iter()
        .enumerate()
        .filter_map(|(c, &cnt)| (cnt > 0).then_some(c))
        .collect();
    for key in &mut raw_keys {
        let row = &homolog_msa[key.row_idx * c_len..(key.row_idx + 1) * c_len];
        let mut hash = crate::hash::Fnv1a64::new();
        for &c in &covered_cols {
            hash.update_byte(row[c]);
        }
        key.row_hash = hash.finish();
    }

    raw_keys.sort_unstable_by(|a, b| {
        a.dist_q
            .cmp(&b.dist_q)
            .then_with(|| a.row_hash.cmp(&b.row_hash))
            .then_with(|| {
                let slice_a = &homolog_msa[a.row_idx * c_len..(a.row_idx + 1) * c_len];
                let slice_b = &homolog_msa[b.row_idx * c_len..(b.row_idx + 1) * c_len];
                slice_a.cmp(slice_b)
            })
    });

    let mut unique_homologs: Vec<CanonicalHomologKey> = Vec::with_capacity(raw_keys.len());
    for key in raw_keys {
        let is_dup = unique_homologs.last().is_some_and(|prev| {
            prev.dist_q == key.dist_q
                && prev.row_hash == key.row_hash
                && homolog_msa[prev.row_idx * c_len..(prev.row_idx + 1) * c_len]
                    == homolog_msa[key.row_idx * c_len..(key.row_idx + 1) * c_len]
        });
        if !is_dup {
            unique_homologs.push(key);
        }
    }
    unique_homologs
}

/// Progressive coverage (`80% -> 70% -> 60% -> 50% -> 25%` + multi-domain `< 25%` fallback)
/// and identity filtering (`< 98%` preferred, falling back to `< 100%` and all unique rows)
/// for Engelen (2009) `T_JET` (`INV-GEMME-ALLSUBTREE-TJET-8`).
fn select_progressive_tjet_candidates(
    msa: &PreparedGemmeMsa,
    distance_scope: GemmeDistanceScope,
) -> Vec<CanonicalHomologKey> {
    let min_fallback_floor = match distance_scope {
        GemmeDistanceScope::AlignedDomainColumns => PROGRESSIVE_COV_TARGET_UNIQUE,
        GemmeDistanceScope::FullQuery => 2,
    };
    let collect_with_id_gate = |id_gate: fn(&CanonicalHomologKey) -> bool| {
        let mut best: Vec<CanonicalHomologKey> = Vec::new();
        for &cov_pct in &PROGRESSIVE_COV_THRESHOLDS_PCT {
            best.clear();
            let min_shared_100 = msa.covered_q_cols.saturating_mul(cov_pct);
            for &key in &msa.unique_homologs {
                if id_gate(&key) && (key.shared_q as usize).saturating_mul(100) >= min_shared_100 {
                    best.push(key);
                }
            }
            if best.len() >= PROGRESSIVE_COV_TARGET_UNIQUE {
                return best;
            }
        }
        // Multi-domain partial-coverage fallback: retain all `min_overlap`-admitted homologs
        // matching `id_gate` when fewer than `min_fallback_floor` sequences reached 25% of
        // `covered_q_cols` (e.g., 34-aa WW-domain hits on 504-aa YAP1 or 100-aa RING hits on BRCA1).
        if best.len() < min_fallback_floor {
            best.clear();
            for &key in &msa.unique_homologs {
                if id_gate(&key) {
                    best.push(key);
                }
            }
        }
        best
    };

    let min_preferred = msa
        .unique_homologs
        .len()
        .clamp(2, MIN_GEMME_UNIQUE_HOMOLOGS_OVERRIDE);
    let lt_98 =
        collect_with_id_gate(|k| k.mismatches_q.saturating_mul(100) > k.shared_q.saturating_mul(2));
    if lt_98.len() >= min_preferred {
        return lt_98;
    }
    let lt_100 = collect_with_id_gate(|k| k.mismatches_q > 0);
    if lt_100.len() >= 2 {
        return lt_100;
    }
    msa.unique_homologs.clone()
}

/// Partitions `candidates` into the 4 canonical Engelen (2009) identity bins:
/// `0: 20–39%`, `1: 40–59%`, `2: 60–79%`, `3: 80–98%` (with `< 20%` backfilled into Bin 0 when
/// needed and `>= 98%` fallback rows placed in Bin 3).
fn stratify_into_engelen_bins(candidates: &[CanonicalHomologKey]) -> [Vec<(usize, usize)>; 4] {
    let mut bins: [Vec<(usize, usize)>; 4] = Default::default();
    let mut below_20: Vec<(usize, usize)> = Vec::new();
    for (canon_idx, key) in candidates.iter().enumerate() {
        let entry = (key.row_idx, 1 + canon_idx);
        let id_q = 1_000_000u32.saturating_sub(key.dist_q);
        if id_q < 200_000 {
            below_20.push(entry);
        } else if id_q < 400_000 {
            bins[0].push(entry);
        } else if id_q < 600_000 {
            bins[1].push(entry);
        } else if id_q < 800_000 {
            bins[2].push(entry);
        } else {
            bins[3].push(entry);
        }
    }
    let core_total: usize = bins.iter().map(Vec::len).sum();
    if core_total < MIN_GEMME_UNIQUE_HOMOLOGS_OVERRIDE || bins[0].is_empty() {
        bins[0].extend(below_20);
        bins[0].sort_unstable_by_key(|&(_, rank)| rank);
    }
    bins
}

/// Computes water-filled per-bin quotas summing to `<= MAX_GEMME_SUBTREE_NON_QUERY` (`32`).
fn compute_bin_quotas(bins: &[Vec<(usize, usize)>; 4]) -> [usize; 4] {
    let mut quotas = [0usize; 4];
    let mut remaining = MAX_GEMME_SUBTREE_NON_QUERY;
    loop {
        let active_bins = (0..4).filter(|&b| quotas[b] < bins[b].len()).count();
        if active_bins == 0 || remaining == 0 {
            break;
        }
        let share = (remaining / active_bins).max(1);
        let mut progress = 0usize;
        for b in 0..4 {
            if remaining == 0 {
                break;
            }
            let avail = bins[b].len().saturating_sub(quotas[b]);
            let take = avail.min(share).min(remaining);
            quotas[b] += take;
            remaining -= take;
            progress += take;
        }
        if progress == 0 {
            break;
        }
    }
    quotas
}

/// Draws `quotas[b]` strictly distinct, permutation-invariant homologs per identity bin for `tree_k`.
fn fill_subtree_homologs_for_tree(
    bins: &[Vec<(usize, usize)>; 4],
    quotas: &[usize; 4],
    tree_k: usize,
    n_trees: usize,
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    for b in 0..4 {
        let q = quotas[b];
        let bin = &bins[b];
        let n = bin.len();
        if q == 0 || n == 0 {
            continue;
        }
        if n >= q.saturating_mul(n_trees) {
            let total_slots = q * n_trees;
            for s in 0..q {
                let slot = s * n_trees + tree_k;
                let idx = (slot * n) / total_slots;
                out.push(bin[idx]);
            }
        } else {
            let start = (tree_k * n) / n_trees;
            for s in 0..q {
                let idx = (start + (s * n) / q) % n;
                out.push(bin[idx]);
            }
        }
    }
}

/// Computes canonical Engelen (2009) all-subtree $T_{\text{JET}}(i) \in [0.0, 1.0]$ across up to
/// [`MAX_GEMME_SUBTREES`] (`12`) 4-bin-stratified Joint Evolutionary Trees (`INV-GEMME-ALLSUBTREE-TJET-8`).
fn compute_joint_evolutionary_trace(
    msa: &PreparedGemmeMsa,
    distance_scope: GemmeDistanceScope,
) -> Vec<f32> {
    let candidates = select_progressive_tjet_candidates(msa, distance_scope);
    if candidates.is_empty() {
        return vec![0.0f32; msa.c_len];
    }
    let bins = stratify_into_engelen_bins(&candidates);
    let pool_n: usize = bins.iter().map(Vec::len).sum();
    if pool_n == 0 {
        return vec![0.0f32; msa.c_len];
    }
    let quotas = compute_bin_quotas(&bins);
    let n_trees = if pool_n <= MAX_GEMME_SUBTREE_NON_QUERY {
        1
    } else {
        (pool_n / 16).clamp(2, MAX_GEMME_SUBTREES)
    };

    let mut dist_buf = [0.0f32; MAX_SUBTREE_LEAVES * MAX_SUBTREE_LEAVES];
    let mut trace_sum = vec![0.0f32; msa.c_len];
    let mut subtree_homologs: Vec<(usize, usize)> = Vec::with_capacity(MAX_GEMME_SUBTREE_NON_QUERY);
    let mut trees_built = 0u32;

    for tree_k in 0..n_trees {
        fill_subtree_homologs_for_tree(&bins, &quotas, tree_k, n_trees, &mut subtree_homologs);
        if subtree_homologs.is_empty() {
            continue;
        }
        let tree = build_compact_upgma_tree(msa, &subtree_homologs, &mut dist_buf);
        accumulate_all_subtree_trace(
            msa,
            &subtree_homologs,
            &tree,
            distance_scope,
            &mut trace_sum,
        );
        trees_built += 1;
    }

    let mut t_jet = vec![0.0f32; msa.c_len];
    if trees_built == 0 {
        return t_jet;
    }
    let inv_trees = 1.0 / (trees_built as f32);
    for c in 0..msa.c_len {
        if msa.q_norm[c] >= FLAT_MSA_GAP_BYTE || msa.col_non_gap_occ[c] <= 0.0 {
            continue;
        }
        t_jet[c] = (trace_sum[c] * inv_trees).clamp(0.0, 1.0);
    }
    t_jet
}

fn fill_subtree_pairwise_distances(
    msa: &PreparedGemmeMsa,
    subtree_homologs: &[(usize, usize)],
    m: usize,
    dist_buf: &mut [f32; MAX_SUBTREE_LEAVES * MAX_SUBTREE_LEAVES],
) {
    let c_len = msa.c_len;
    let leaf_slice = |leaf_idx: usize| -> &[u8] {
        if leaf_idx == 0 {
            &msa.q_norm
        } else {
            let row_idx = subtree_homologs[leaf_idx - 1].0;
            &msa.homolog_msa[row_idx * c_len..(row_idx + 1) * c_len]
        }
    };
    for i in 0..m {
        dist_buf[i * m + i] = 0.0;
        let row_i = leaf_slice(i);
        for j in (i + 1)..m {
            let (mismatches, shared) =
                count_pairwise_mismatches_and_shared(row_i, leaf_slice(j), FLAT_MSA_GAP_BYTE);
            let d = if shared == 0 {
                1.0f32
            } else {
                ((mismatches as f32) / (shared as f32)).clamp(0.0, 1.0)
            };
            dist_buf[i * m + j] = d;
            dist_buf[j * m + i] = d;
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Quantized UPGMA distances in [0.0, 1.0] scaled by 1e6 fit losslessly in u32"
)]
fn find_best_upgma_merge_pair(
    dist_buf: &[f32; MAX_SUBTREE_LEAVES * MAX_SUBTREE_LEAVES],
    active_nodes: &[u8; MAX_SUBTREE_LEAVES],
    min_canon_rank: &[usize; MAX_SUBTREE_NODES],
    active_len: usize,
    m: usize,
) -> (usize, usize) {
    let mut best_a = 0usize;
    let mut best_b = 1usize;
    let mut best_key = (u32::MAX, usize::MAX, usize::MAX);
    for a in 0..active_len {
        let rank_u = min_canon_rank[usize::from(active_nodes[a])];
        for b in (a + 1)..active_len {
            let d_ab = dist_buf[a * m + b].clamp(0.0, 1.0);
            let d_q = (f64::from(d_ab) * 1_000_000.0).round() as u32;
            let rank_v = min_canon_rank[usize::from(active_nodes[b])];
            let (lo_r, hi_r) = if rank_u <= rank_v {
                (rank_u, rank_v)
            } else {
                (rank_v, rank_u)
            };
            let key = (d_q, lo_r, hi_r);
            if key < best_key {
                best_key = key;
                best_a = a;
                best_b = b;
            }
        }
    }
    (best_a, best_b)
}

/// Builds a compact L1-resident (`< 6 KiB`) deterministic UPGMA tree over `m <= 33` leaves
/// (`leaf 0` = query) using in-place `33 × 33` active-slot compaction.
#[expect(
    clippy::cast_possible_truncation,
    reason = "m <= 33 and n_nodes <= 65 fit losslessly in u8/f32"
)]
fn build_compact_upgma_tree(
    msa: &PreparedGemmeMsa,
    subtree_homologs: &[(usize, usize)],
    dist_buf: &mut [f32; MAX_SUBTREE_LEAVES * MAX_SUBTREE_LEAVES],
) -> CompactUpgmaTree {
    let m = 1 + subtree_homologs.len();
    fill_subtree_pairwise_distances(msa, subtree_homologs, m, dist_buf);

    let mut active_nodes = [0u8; MAX_SUBTREE_LEAVES];
    let mut active_len = m;
    let mut cluster_size = [0u32; MAX_SUBTREE_NODES];
    let mut min_canon_rank = [usize::MAX; MAX_SUBTREE_NODES];
    let mut left = [0u8; MAX_SUBTREE_NODES];
    let mut right = [0u8; MAX_SUBTREE_NODES];
    let mut merge_height = [0.0f32; MAX_SUBTREE_NODES];

    for i in 0..m {
        active_nodes[i] = i as u8;
        cluster_size[i] = 1;
        min_canon_rank[i] = if i == 0 { 0 } else { subtree_homologs[i - 1].1 };
    }

    let mut next_node = m;
    while active_len > 1 {
        let (best_a, best_b) =
            find_best_upgma_merge_pair(dist_buf, &active_nodes, &min_canon_rank, active_len, m);
        let u = usize::from(active_nodes[best_a]);
        let v = usize::from(active_nodes[best_b]);
        let w = next_node;
        next_node += 1;

        let raw_h = (0.5 * dist_buf[best_a * m + best_b]).clamp(0.0, 0.5);
        merge_height[w] = raw_h.max(merge_height[u]).max(merge_height[v]);
        left[w] = u as u8;
        right[w] = v as u8;
        let sz_u = cluster_size[u];
        let sz_v = cluster_size[v];
        let sz_w = sz_u + sz_v;
        cluster_size[w] = sz_w;
        min_canon_rank[w] = min_canon_rank[u].min(min_canon_rank[v]);

        let inv_w = 1.0 / (sz_w as f32);
        let w_u = (sz_u as f32) * inv_w;
        let w_v = (sz_v as f32) * inv_w;
        for k in 0..active_len {
            if k == best_a || k == best_b {
                continue;
            }
            let d_wk =
                (w_u * dist_buf[best_a * m + k] + w_v * dist_buf[best_b * m + k]).clamp(0.0, 1.0);
            dist_buf[best_a * m + k] = d_wk;
            dist_buf[k * m + best_a] = d_wk;
        }
        dist_buf[best_a * m + best_a] = 0.0;
        active_nodes[best_a] = w as u8;

        // Compact active slot `best_b` by swapping with `last = active_len - 1`.
        let last = active_len - 1;
        if best_b != last {
            active_nodes[best_b] = active_nodes[last];
            for k in 0..last {
                if k == best_b {
                    continue;
                }
                let d_lk = dist_buf[last * m + k];
                dist_buf[best_b * m + k] = d_lk;
                dist_buf[k * m + best_b] = d_lk;
            }
            dist_buf[best_b * m + best_b] = 0.0;
        }
        active_len = last;
    }

    finalize_upgma_height_groups(m, next_node, left, right, &cluster_size, &merge_height)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Node count <= 65 and internal node count <= 32 fit losslessly in u8"
)]
fn finalize_upgma_height_groups(
    m: usize,
    n_nodes: usize,
    left: [u8; MAX_SUBTREE_NODES],
    right: [u8; MAX_SUBTREE_NODES],
    cluster_size: &[u32; MAX_SUBTREE_NODES],
    merge_height: &[f32; MAX_SUBTREE_NODES],
) -> CompactUpgmaTree {
    let n_internal = n_nodes.saturating_sub(m);
    let mut internal_desc = [0u8; MAX_GEMME_SUBTREE_NON_QUERY];
    let mut majority_node_mask = 0u128;
    let m_u32 = m as u32;
    for (i, slot) in internal_desc.iter_mut().take(n_internal).enumerate() {
        let u = m + i;
        *slot = u as u8;
        if cluster_size[u].saturating_mul(2) > m_u32 {
            majority_node_mask |= 1u128 << u;
        }
    }
    // Sort by (descending merge_height, descending node_id): UPGMA parent IDs strictly exceed
    // child IDs, guaranteeing parent-before-child ordering across equal-height ties.
    internal_desc[..n_internal].sort_unstable_by(|&a, &b| {
        merge_height[usize::from(b)]
            .total_cmp(&merge_height[usize::from(a)])
            .then_with(|| b.cmp(&a))
    });

    let mut height_groups = [HeightGroup::default(); MAX_GEMME_SUBTREE_NON_QUERY];
    let mut n_groups = 0usize;
    let mut idx = 0usize;
    while idx < n_internal {
        let base_h = merge_height[usize::from(internal_desc[idx])];
        let mut end = idx + 1;
        while end < n_internal
            && (base_h - merge_height[usize::from(internal_desc[end])]).abs()
                <= UPGMA_HEIGHT_TIE_EPS
        {
            end += 1;
        }
        height_groups[n_groups] = HeightGroup {
            start: idx as u8,
            end: end as u8,
        };
        n_groups += 1;
        idx = end;
    }

    let root = n_nodes.saturating_sub(1);
    CompactUpgmaTree {
        m,
        n_nodes,
        root,
        root_height: merge_height[root],
        majority_node_mask,
        left,
        right,
        internal_desc,
        height_groups,
        n_groups,
    }
}

/// Evaluates top-down branchless `u128` Engelen (2009) / Laine (2019) Eq. 1 active-partition-count
/// trace `1 - (k - 1) / (m - 1) = (m - k) / (m - 1)` for a single column given its bottom-up
/// `internal_conserved_mask`, where `k = active_mask.count_ones()` (`2 <= k <= m - 1`) is the
/// active cluster count at the first conserved internal cut and `m = tree.m` (`<= 33`) is leaf
/// cardinality.
#[inline]
fn evaluate_tree_column_trace(tree: &CompactUpgmaTree, internal_conserved_mask: u128) -> f32 {
    let root_bit = 1u128 << tree.root;
    if (internal_conserved_mask & root_bit) != 0 {
        return 1.0;
    }
    if internal_conserved_mask == 0 || tree.m < 2 || tree.n_groups < 2 || tree.root_height <= 1e-6 {
        return 0.0;
    }
    let m_minus_1 = u8::try_from(tree.m - 1).unwrap_or(u8::MAX);
    let denom = f32::from(m_minus_1);
    let mut active_mask = root_bit;
    for group in &tree.height_groups[..tree.n_groups.saturating_sub(1)] {
        let s = usize::from(group.start);
        let e = usize::from(group.end);
        for &u_u8 in &tree.internal_desc[s..e] {
            let u = usize::from(u_u8);
            active_mask =
                (active_mask & !(1u128 << u)) | (1u128 << tree.left[u]) | (1u128 << tree.right[u]);
        }
        let conserved_active = active_mask & internal_conserved_mask;
        if conserved_active.count_ones() >= 2 || (conserved_active & tree.majority_node_mask) != 0 {
            let m_u32 = u32::try_from(tree.m).unwrap_or(u32::MAX);
            let remaining = m_u32.saturating_sub(active_mask.count_ones());
            let num = f32::from(u8::try_from(remaining).unwrap_or(0));
            return (num / denom).clamp(0.0, 1.0);
        }
    }
    0.0
}

/// Evaluates bottom-up gap-breaks-consensus and top-down branchless `u128` Engelen (2009) /
/// Laine (2019) Eq. 1 active-partition-count trace `(m - k) / (m - 1)` across all covered query
/// columns.
///
/// Under [`GemmeDistanceScope::FullQuery`], every gap breaks consensus (`CONS_MIXED = 255`).
/// Under [`GemmeDistanceScope::AlignedDomainColumns`], internal gaps inside a homolog's aligned
/// span `[first_non_gap..=last_non_gap]` break consensus while unaligned flanking domains
/// (`CONS_UNOBSERVED = 254`) abstain cleanly so partial-domain hits on multi-domain queries
/// (e.g. YAP1 WW or BRCA1 RING) preserve true domain conservation.
fn accumulate_all_subtree_trace(
    msa: &PreparedGemmeMsa,
    subtree_homologs: &[(usize, usize)],
    tree: &CompactUpgmaTree,
    distance_scope: GemmeDistanceScope,
    trace_sum: &mut [f32],
) {
    let c_len = msa.c_len;
    let m = tree.m;
    let mut cons = [CONS_MIXED; MAX_SUBTREE_NODES];
    let mut obs_cnt = [0u8; MAX_SUBTREE_NODES];

    let mut leaf_spans = [(0usize, 0usize); MAX_GEMME_SUBTREE_NON_QUERY];
    if distance_scope == GemmeDistanceScope::AlignedDomainColumns {
        for (i, &(row_idx, _)) in subtree_homologs.iter().enumerate() {
            let row = &msa.homolog_msa[row_idx * c_len..(row_idx + 1) * c_len];
            let first = row
                .iter()
                .position(|&b| b < FLAT_MSA_GAP_BYTE)
                .unwrap_or(c_len);
            let last = row
                .iter()
                .rposition(|&b| b < FLAT_MSA_GAP_BYTE)
                .unwrap_or(0);
            leaf_spans[i] = (first, last);
        }
    }

    for (c, sum_slot) in trace_sum.iter_mut().enumerate().take(c_len) {
        let q_aa = msa.q_norm[c];
        if q_aa >= FLAT_MSA_GAP_BYTE || msa.col_non_gap_occ[c] <= 0.0 {
            continue;
        }
        cons[0] = q_aa;
        obs_cnt[0] = 1;
        for (i, &(row_idx, _)) in subtree_homologs.iter().enumerate() {
            let aa = msa.homolog_msa[row_idx * c_len + c];
            if aa < FLAT_MSA_GAP_BYTE {
                cons[1 + i] = aa;
                obs_cnt[1 + i] = 1;
            } else if distance_scope == GemmeDistanceScope::AlignedDomainColumns {
                let (first, last) = leaf_spans[i];
                if c < first || c > last {
                    cons[1 + i] = CONS_UNOBSERVED;
                    obs_cnt[1 + i] = 0;
                } else {
                    cons[1 + i] = CONS_MIXED;
                    obs_cnt[1 + i] = 1;
                }
            } else {
                cons[1 + i] = CONS_MIXED;
                obs_cnt[1 + i] = 1;
            }
        }

        let mut internal_conserved_mask = 0u128;
        for u in m..tree.n_nodes {
            let l = usize::from(tree.left[u]);
            let r = usize::from(tree.right[u]);
            let cl = cons[l];
            let cr = cons[r];
            let oc = obs_cnt[l].saturating_add(obs_cnt[r]);
            obs_cnt[u] = oc;
            let merged = if cl == CONS_UNOBSERVED {
                cr
            } else if cr == CONS_UNOBSERVED || (cl < FLAT_MSA_GAP_BYTE && cl == cr) {
                cl
            } else {
                CONS_MIXED
            };
            cons[u] = merged;
            if merged < FLAT_MSA_GAP_BYTE && oc >= 2 {
                internal_conserved_mask |= 1u128 << u;
            }
        }

        *sum_slot += evaluate_tree_column_trace(tree, internal_conserved_mask);
    }
}

/// Evaluates the continuous, IEEE-754-monotone right-censored L-estimator `d_eff(d1, d2; d_ceil, tau)`
/// over the first two evolutionary distance order statistics (`INV-GEMME-DEFF-MONOTONE-6`,
/// `INV-GEMME-DEFF-CONTINUOUS-7`).
///
/// For finite `d1 >= 0`, `d2` in `[d1, +inf]` (with `d2 = +inf` denoting a singleton observation),
/// ceiling `d_ceil >= 0`, and dead-zone tolerance `tau >= 0`:
/// - `d_upper = max(d1, d_ceil)`
/// - `d2_tilde = clamp(d2, d1, d_upper)` (or `d_upper` when `d2` is non-finite)
/// - `d_eff = clamp(max(d1, (1 - alpha) * d1 + alpha * (d2_tilde - tau)), d1, d2_tilde)`
///
/// Expressing the affine branch as `(1 - alpha) * d1 + alpha * (d2_tilde - tau)` avoids subtraction
/// cancellation in `d1`, preserving exact non-decreasing monotonicity in both arguments under
/// IEEE-754 `f32` rounding and exact degree-1 homogeneity when `tau = 0.05 * d_ceil`.
#[inline]
#[must_use]
pub fn effective_gemme_min_dist_with_params(d1: f32, d2: f32, d_ceil: f32, tau: f32) -> f32 {
    if !d1.is_finite() {
        return d1;
    }
    let d1_clean = if d1 <= 0.0 { 0.0 } else { d1 };
    let ceil_clean = if d_ceil.is_finite() && d_ceil > 0.0 {
        d_ceil
    } else {
        0.0
    };
    let tau_clean = if tau.is_finite() && tau > 0.0 {
        tau
    } else {
        0.0
    };
    let d_upper = d1_clean.max(ceil_clean);
    let d2_tilde = if d2.is_finite() {
        d2.clamp(d1_clean, d_upper)
    } else {
        d_upper
    };
    let one_minus_alpha = 1.0 - GEMME_SECOND_MIN_SHRINKAGE_ALPHA;
    let shrunk =
        one_minus_alpha * d1_clean + GEMME_SECOND_MIN_SHRINKAGE_ALPHA * (d2_tilde - tau_clean);
    d1_clean.max(shrunk).clamp(d1_clean, d2_tilde)
}

/// Unit-scale (`d_ceil = 1.0`, `tau = 0.05`) right-censored L-estimator `d_eff(d1, d2)`
/// (`INV-GEMME-DEFF-MONOTONE-6`, `INV-GEMME-DEFF-CONTINUOUS-7`).
#[inline]
#[cfg(test)]
fn effective_gemme_min_dist(d1: f32, d2: f32) -> f32 {
    effective_gemme_min_dist_with_params(d1, d2, 1.0, GEMME_SECOND_MIN_OUTLIER_GAP)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_monotonicity_grid() -> Vec<f32> {
        let mut vals = Vec::with_capacity(140);
        for i in 0..=100u16 {
            vals.push(f32::from(i) * 0.01);
        }
        for &extra in &[
            0.0001_f32,
            0.001,
            0.0199,
            0.02,
            0.0201,
            0.0499,
            0.05,
            0.0501,
            0.0699,
            0.07,
            0.0701,
            0.5999,
            0.60,
            0.6001,
            0.9499,
            0.95,
            0.9501,
            0.9999,
            1.0_f32.next_up(),
            1.25,
            2.0,
        ] {
            vals.push(extra);
        }
        vals.sort_by(f32::total_cmp);
        vals.dedup();
        vals
    }

    #[test]
    fn lw7_reduced_alphabet_is_exact_disjoint_partition() {
        let mut counts = [0usize; LW7_CLASS_COUNT];
        for aa in 0..20 {
            let cls = lw7_class_for_aa(aa).expect("canonical AA maps to LW-I-7");
            counts[cls] += 1;
        }
        assert!(lw7_class_for_aa(20).is_none());
        // FWYH(4), ILMV(4), CAST(4), G(1), P(1), NQDE(4), RK(2)
        assert_eq!(counts, [4, 4, 4, 1, 1, 4, 2]);
        assert_eq!(
            lw7_class_for_aa(Residue::I.as_usize()),
            lw7_class_for_aa(Residue::V.as_usize())
        );
        assert_eq!(
            lw7_class_for_aa(Residue::D.as_usize()),
            lw7_class_for_aa(Residue::E.as_usize())
        );
        assert_eq!(
            lw7_class_for_aa(Residue::K.as_usize()),
            lw7_class_for_aa(Residue::R.as_usize())
        );
        assert_ne!(
            lw7_class_for_aa(Residue::G.as_usize()),
            lw7_class_for_aa(Residue::P.as_usize())
        );
    }

    #[test]
    fn effective_gemme_min_dist_dense_grid_and_ulp_monotonicity() {
        let grid = build_monotonicity_grid();
        for (i, &d1) in grid.iter().enumerate() {
            let d_inf = effective_gemme_min_dist(d1, f32::INFINITY);
            assert!(
                d_inf.is_finite(),
                "singleton d_eff must be finite for d1={d1}"
            );
            assert!(
                d_inf >= d1 && d_inf <= d1.max(1.0),
                "singleton d_eff={d_inf} out of [{d1}, {}]",
                d1.max(1.0)
            );
            let mut prev_d2_val = d1;
            for &d2 in &grid[i..] {
                let val = effective_gemme_min_dist(d1, d2);
                assert!(val.is_finite(), "d_eff must be finite for ({d1}, {d2})");
                assert!(
                    val >= d1 && val <= d1.max(1.0),
                    "d_eff({d1}, {d2})={val} outside [{d1}, {}]",
                    d1.max(1.0)
                );
                assert!(
                    val >= prev_d2_val,
                    "non-monotone in d2 at d1={d1}, d2={d2}: {val} < {prev_d2_val}"
                );
                assert!(
                    val <= d_inf,
                    "homolog addition increased d_eff: d_eff({d1}, {d2})={val} > d_eff({d1}, inf)={d_inf}"
                );
                prev_d2_val = val;

                // ULP-level monotonicity in both coordinates
                let d1_up = d1.next_up();
                if d1_up <= d2 {
                    let v_d1_up = effective_gemme_min_dist(d1_up, d2);
                    assert!(
                        v_d1_up >= val,
                        "ULP regression in d1 at ({d1}, {d2}): {v_d1_up} < {val}"
                    );
                }
                let d2_up = d2.next_up();
                let v_d2_up = effective_gemme_min_dist(d1, d2_up);
                assert!(
                    v_d2_up >= val,
                    "ULP regression in d2 at ({d1}, {d2}): {v_d2_up} < {val}"
                );
            }
        }

        // Fixed d2, increasing d1 <= d2 (including d2 = +inf)
        let mut d2_candidates = grid.clone();
        d2_candidates.push(f32::INFINITY);
        for &d2 in &d2_candidates {
            let mut prev = 0.0_f32;
            for &d1 in &grid {
                if d1 > d2 {
                    break;
                }
                let val = effective_gemme_min_dist(d1, d2);
                assert!(
                    val >= prev,
                    "non-monotone in d1 at fixed d2={d2}: d1={d1} gave {val} < {prev}"
                );
                prev = val;
            }
        }
    }

    #[test]
    fn effective_gemme_min_dist_degree1_scale_homogeneity_and_short_domain_singleton() {
        // Verify exact degree-1 scale homogeneity across short domains (S = 3.5 < 5.0),
        // standard proteins (S = 100.0 -> tau = 5.0), and multidomain proteins (S = 800.0).
        let grid = build_monotonicity_grid();
        for &s_total in &[3.5_f32, 12.0, 100.0, 800.0] {
            let tau = GEMME_SECOND_MIN_OUTLIER_GAP * s_total;
            // Short-domain singleton regularization must NEVER collapse to d1
            let d_sing =
                effective_gemme_min_dist_with_params(0.02 * s_total, f32::INFINITY, s_total, tau);
            assert!(
                d_sing > 0.40 * s_total,
                "singleton regularization collapsed at S={s_total}: got {d_sing}"
            );
            for (i, &u1) in grid.iter().enumerate() {
                if u1 > 1.0 {
                    break;
                }
                let d1 = u1 * s_total;
                let base_inf = effective_gemme_min_dist(u1, f32::INFINITY);
                let scaled_inf =
                    effective_gemme_min_dist_with_params(d1, f32::INFINITY, s_total, tau);
                assert!(
                    (scaled_inf / s_total - base_inf).abs() < 1e-5,
                    "scale homogeneity broken for singleton u1={u1}, S={s_total}"
                );
                let mut prev = d1;
                for &u2 in &grid[i..] {
                    if u2 > 1.0 {
                        break;
                    }
                    let d2 = u2 * s_total;
                    let base = effective_gemme_min_dist(u1, u2);
                    let scaled = effective_gemme_min_dist_with_params(d1, d2, s_total, tau);
                    assert!(
                        scaled >= prev && scaled <= scaled_inf,
                        "monotonicity violated at S={s_total}, d1={d1}, d2={d2}"
                    );
                    assert!(
                        (scaled / s_total - base).abs() < 1e-5,
                        "degree-1 homogeneity violated at S={s_total}, ({u1}, {u2}): {} vs {}",
                        scaled / s_total,
                        base
                    );
                    prev = scaled;
                }
            }
        }
    }

    #[test]
    fn effective_gemme_min_dist_continuity_and_lipschitz_bound() {
        let delta = 1e-4_f32;
        let eps = 1e-5_f32;
        for &d1 in &[0.0_f32, 0.02, 0.15, 0.50, 0.90, 0.98] {
            let mut prev = effective_gemme_min_dist(d1, d1);
            let mut step = 1u32;
            loop {
                let d2 = d1 + f32::from(u16::try_from(step).expect("step fits u16")) * delta;
                let cur = effective_gemme_min_dist(d1, d2);
                let jump = cur - prev;
                assert!(
                    jump >= 0.0 && jump <= GEMME_SECOND_MIN_SHRINKAGE_ALPHA * delta + eps,
                    "discontinuity or Lipschitz violation in d2 at d1={d1}, d2={d2}: jump={jump}"
                );
                prev = cur;
                if d2 >= 1.05 {
                    break;
                }
                step += 1;
            }
            assert_eq!(
                effective_gemme_min_dist(d1, 1.0).to_bits(),
                effective_gemme_min_dist(d1, f32::INFINITY).to_bits(),
                "d_eff must saturate continuously at d2 = 1.0 for d1={d1}"
            );
        }

        for &d2 in &[0.05_f32, 0.10, 0.60, 1.0, f32::INFINITY] {
            let upper = if d2.is_finite() { d2 } else { 1.05 };
            let mut prev = effective_gemme_min_dist(0.0, d2);
            let mut step = 1u32;
            loop {
                let d1 = f32::from(u16::try_from(step).expect("step fits u16")) * delta;
                if d1 > upper {
                    break;
                }
                let cur = effective_gemme_min_dist(d1, d2);
                let jump = cur - prev;
                assert!(
                    jump >= 0.0 && jump <= delta + eps,
                    "discontinuity or 1-Lipschitz violation in d1 at d1={d1}, d2={d2}: jump={jump}"
                );
                prev = cur;
                step += 1;
            }
        }
    }

    #[test]
    fn effective_gemme_min_dist_diagonal_singleton_and_defensive_bounds() {
        for &d in &[0.0_f32, 0.01, 0.02, 0.05, 0.25, 0.60, 1.0, 1.75, f32::MAX] {
            let diag = effective_gemme_min_dist(d, d);
            assert_eq!(
                diag.to_bits(),
                d.to_bits(),
                "exact diagonal identity violated for d={d}: got {diag}"
            );
        }

        let d_corr = effective_gemme_min_dist(0.02, 0.05);
        let d_supp = effective_gemme_min_dist(0.02, 0.60);
        let d_sing = effective_gemme_min_dist(0.02, f32::INFINITY);
        assert_eq!(d_corr.to_bits(), 0.02_f32.to_bits());
        assert!(
            d_sing >= d_supp && d_supp > d_corr,
            "expected singleton ({d_sing}) >= supported ({d_supp}) > corroborated ({d_corr})"
        );

        assert_eq!(
            effective_gemme_min_dist(-0.0, 0.0).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            effective_gemme_min_dist(-0.5, -0.2).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            effective_gemme_min_dist(0.4, 0.1).to_bits(),
            0.4_f32.to_bits()
        );
        assert_eq!(
            effective_gemme_min_dist(0.2, f32::NAN).to_bits(),
            effective_gemme_min_dist(0.2, f32::INFINITY).to_bits()
        );
        assert_eq!(
            effective_gemme_min_dist(0.2, f32::NEG_INFINITY).to_bits(),
            effective_gemme_min_dist(0.2, f32::INFINITY).to_bits()
        );
        assert!(!effective_gemme_min_dist(f32::INFINITY, f32::INFINITY).is_finite());
        assert!(effective_gemme_min_dist(f32::NAN, 0.5).is_nan());
    }

    #[test]
    fn all_subtree_tjet_caterpillar_outgroup_and_hypervariable_anti_inflation() {
        // Construct a 12-leaf tree directly via MSA:
        // - col 0: 100% universally conserved `A` -> T_JET == 1.0
        // - col 1: two tight conserved subfamilies merging at root -> l = 2
        // - col 2: 11-leaf conserved caterpillar + 1 divergent outgroup leaf -> l = 3
        // - col 3: 11-leaf conserved caterpillar + 1 gapped outgroup leaf -> l = 3 (identical to col 2)
        // - col 4: hypervariable across 10 ingroup leaves + 2-leaf conserved outgroup pair + peeled singleton
        //          -> must NOT inflate via singleton leaves (T_JET <= 0.25)
        // - col 5: 100% variable across every pair -> T_JET == 0.0
        let c_len = 24usize;
        let centroid: Vec<Residue> = (0..c_len).map(|i| Residue::ALL[i % 20]).collect();
        let base: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();

        // Build 12 sequences (query + 11 homologs) with clear tree topology:
        // Ingroup (10 seqs: query + 9 close/mid homologs) vs tight 2-seq distant outgroup pair.
        let mut flat = Vec::new();
        // Query (leaf 0)
        let mut q = base.clone();
        q[0] = 0;
        q[1] = 0;
        q[2] = 0;
        q[3] = 0;
        q[4] = 0;
        q[5] = 0;
        let centroid: Vec<Residue> = q.iter().map(|&b| Residue::ALL[usize::from(b)]).collect();
        flat.extend_from_slice(&q);

        // 8 close ingroup homologs (differ gradually in cols 6..14 to form caterpillar)
        for i in 1..=8usize {
            let mut r = q.clone();
            for k in 0..i {
                r[6 + k] = (q[6 + k] + 1) % 20;
            }
            r[4] = u8::try_from(i % 19 + 1).expect("fits u8");
            r[5] = u8::try_from((i * 3) % 19 + 1).expect("fits u8");
            flat.extend_from_slice(&r);
        }
        // 1 peeled-off mid-distant ingroup singleton (col 2/3 still A, col 4/5 distinct)
        {
            let mut r = q.clone();
            for k in 6..17 {
                r[k] = (q[k] + 2) % 20;
            }
            r[4] = 17;
            r[5] = 18;
            flat.extend_from_slice(&r);
        }
        // 2 tight distant outgroup leaves (very close to each other: differ at only 1 col,
        // both far from ingroup across cols 6..23; share col 1 = 1 and col 4 = 19!)
        for o in 0..2usize {
            let mut r = q.clone();
            for k in 6..24 {
                r[k] = (q[k] + 7) % 20;
            }
            if o == 1 {
                r[23] = (r[23] + 1) % 20;
                // Only 1 outgroup leaf diverges at col 2 and is gapped at col 3 -> 11/12 conserved caterpillar!
                r[2] = 5;
                r[3] = FLAT_MSA_GAP_BYTE;
                r[5] = 15;
            } else {
                r[5] = 14;
            }
            r[1] = 1;
            r[4] = 19;
            flat.extend_from_slice(&r);
        }

        let n_rows = flat.len() / c_len;
        let msa = prepare_normalized_gemme_msa(&centroid, &flat, n_rows).expect("prepared msa");
        let t_jet = compute_joint_evolutionary_trace(&msa, GemmeDistanceScope::FullQuery);

        assert!(
            (t_jet[0] - 1.0).abs() < 1e-6,
            "100% universally conserved col 0 must be 1.0, got {}",
            t_jet[0]
        );
        assert!(
            t_jet[1] > 0.50 && t_jet[1] < 1.0,
            "deep two-subfamily split col 1 must be in (0.5, 1.0), got {}",
            t_jet[1]
        );
        assert!(
            t_jet[2] > 0.0 && t_jet[2] < 1.0,
            "conserved caterpillar + 1 divergent leaf col 2 must NOT collapse to 0.0, got {}",
            t_jet[2]
        );
        assert_eq!(
            t_jet[2].to_bits(),
            t_jet[3].to_bits(),
            "caterpillar + 1 divergent leaf ({}) and + 1 gapped leaf ({}) must score identically",
            t_jet[2],
            t_jet[3]
        );
        assert!(
            t_jet[4] <= 0.25 && t_jet[4] < t_jet[1],
            "hypervariable ingroup + 2-leaf conserved outgroup pair col 4 must NOT inflate via peeled singleton: got {} (col 1 = {})",
            t_jet[4],
            t_jet[1]
        );
        assert_eq!(
            t_jet[5].to_bits(),
            0.0_f32.to_bits(),
            "100% unconserved col 5 must be 0.0, got {}",
            t_jet[5]
        );
    }

    #[test]
    fn viral_clade_activates_at_neff_1_while_sparse_clade_abstains() {
        let c_len = 50usize;
        let centroid: Vec<Residue> = (0..c_len).map(|i| Residue::ALL[i % 20]).collect();
        let base: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();

        // 32 distinct ultra-conserved viral homologs at 94-98% ID (1..3 mutations each -> Ekeberg-80% Neff == 1.0)
        let mut flat = Vec::with_capacity(33 * c_len);
        flat.extend_from_slice(&base);
        for i in 0..32usize {
            let mut row = base.clone();
            let p1 = 10 + (i % 30);
            row[p1] = (row[p1] + 1 + u8::try_from(i % 3).expect("fits")) % 20;
            if i >= 16 {
                let p2 = 15 + (i % 25);
                row[p2] = (row[p2] + 2) % 20;
            }
            flat.extend_from_slice(&row);
        }
        // Ekeberg-80% Neff == 1.0, but 32 >= 16 unique homologs -> GEMME activates cleanly!
        let res = compute_gemme_epistasis_from_flat_msa(&centroid, &flat, 33, 1.0)
            .expect("viral clade with 32 unique homologs at Neff=1.0 must activate GEMME");
        assert!((res.t_jet[0] - 1.0).abs() < 1e-6);
        assert!(res.dms_delta_e_combined[0][1] < -1.0);

        // Truly sparse clade (10 unique homologs < 16 at Neff=1.0) must still abstain cleanly!
        let sparse_rows = 11usize;
        assert!(
            compute_gemme_epistasis_from_flat_msa(
                &centroid,
                &flat[..sparse_rows * c_len],
                sparse_rows,
                1.0
            )
            .is_none(),
            "sparse clade (< 16 unique homologs, Neff < 4.0) must abstain"
        );
    }

    #[test]
    fn streaming_stats_matches_flat_msa_bit_identically_under_both_self_copy_policies() {
        let c_len = 24usize;
        let centroid: Vec<Residue> = (0..c_len).map(|i| Residue::ALL[i % 20]).collect();
        let base: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();

        let mut flat = Vec::new();
        flat.extend_from_slice(&base); // row 0: query
        flat.extend_from_slice(&base); // row 1: genuine duplicate homolog identical to query
        for i in 0..24usize {
            let mut row = base.clone();
            row[2] = (base[2] + 1 + u8::try_from(i % 5).expect("fits")) % 20;
            row[4 + (i % 10)] = (base[4 + (i % 10)] + 2 + u8::try_from(i % 4).expect("fits")) % 20;
            flat.extend_from_slice(&row);
        }
        let n_rows = flat.len() / c_len;

        for scope in [
            GemmeDistanceScope::AlignedDomainColumns,
            GemmeDistanceScope::FullQuery,
        ] {
            let direct = compute_gemme_epistasis_from_flat_msa_with_scope(
                &centroid, &flat, n_rows, 20.0, scope,
            )
            .expect("direct gemme");

            // Policy 1: feed all rows including row 0 with SkipAtMostOneExactFullRow
            let mut stats_skip = prepare_gemme_streaming_stats(
                &centroid,
                &flat,
                n_rows,
                20.0,
                scope,
                GemmeSelfCopyPolicy::SkipAtMostOneExactFullRow,
            )
            .expect("streaming skip");
            for r in 0..n_rows {
                stats_skip.push_row(&flat[r * c_len..(r + 1) * c_len]);
            }
            let res_skip = stats_skip.finish().expect("finish skip");

            // Policy 2: caller skips row 0, feeds rows 1.. (including duplicate row 1!) with AlreadyExcludedByCaller
            let mut stats_excl = prepare_gemme_streaming_stats(
                &centroid,
                &flat,
                n_rows,
                20.0,
                scope,
                GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
            )
            .expect("streaming excl");
            for r in 1..n_rows {
                stats_excl.push_row(&flat[r * c_len..(r + 1) * c_len]);
            }
            let res_excl = stats_excl.finish().expect("finish excl");

            assert_eq!(direct, res_skip);
            assert_eq!(direct, res_excl);
        }
    }

    #[test]
    fn gap_breaks_consensus_inside_20_to_98_bin_and_multidomain_fallback_activates() {
        // Part 1: Gapped clade at ~65% ID breaks root consensus at col 0 (< 1.0) while col 1 == 1.0.
        let c_len = 24usize;
        let centroid: Vec<Residue> = (0..c_len).map(|i| Residue::ALL[i % 20]).collect();
        let base: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();
        let mut flat = Vec::new();
        flat.extend_from_slice(&base);
        for i in 0..16usize {
            let mut row = base.clone();
            if i < 10 {
                // Non-gapped clade (~80% ID): shared clade signature at cols 4..6 + per-seq diversity
                row[4] = (base[4] + 1) % 20;
                row[5] = (base[5] + 1) % 20;
                row[6 + (i % 4)] =
                    (base[6 + (i % 4)] + 1 + u8::try_from(i / 4).expect("fits")) % 20;
            } else {
                // Separate gapped clade (~62% ID): distinct clade signature at cols 10..18 + internal gap at col 2
                row[2] = FLAT_MSA_GAP_BYTE;
                for k in 10..18 {
                    row[k] = (base[k] + 5) % 20;
                }
                row[18 + (i % 4)] =
                    (base[18 + (i % 4)] + 1 + u8::try_from(i - 10).expect("fits")) % 20;
            }
            flat.extend_from_slice(&row);
        }
        let res = compute_gemme_epistasis_from_flat_msa(&centroid, &flat, 17, 12.0)
            .expect("GEMME activates");
        assert!(
            res.t_jet[2] > 0.0 && res.t_jet[2] < 1.0,
            "internal gapped 65%-ID clade must break root consensus at col 2: got {}",
            res.t_jet[2]
        );
        assert!(
            (res.t_jet[1] - 1.0).abs() < 1e-6,
            "universally occupied conserved col 1 must be 1.0, got {}",
            res.t_jet[1]
        );

        // Part 2: Multi-domain partial-coverage fallback (< 25% of covered_q_cols, above min_overlap=15)
        let long_len = 100usize;
        let long_cent: Vec<Residue> = (0..long_len).map(|i| Residue::ALL[i % 20]).collect();
        let long_base: Vec<u8> = long_cent.iter().map(|r| r.as_u8()).collect();
        let mut md_flat = Vec::new();
        md_flat.extend_from_slice(&long_base);
        // 5 domain slices × 4 homologs each = 20 homologs, each covering 20/100 = 20% < 25%
        for dom in 0..5usize {
            let start = dom * 20;
            for j in 0..4usize {
                let mut row = vec![FLAT_MSA_GAP_BYTE; long_len];
                row[start..start + 20].copy_from_slice(&long_base[start..start + 20]);
                row[start + 5 + j] =
                    (long_base[start + 5 + j] + 1 + u8::try_from(j).expect("fits")) % 20;
                md_flat.extend_from_slice(&row);
            }
        }
        let md_res = compute_gemme_epistasis_from_flat_msa(&long_cent, &md_flat, 21, 12.0).expect(
            "multi-domain <25% coverage fallback must activate GEMME instead of abstaining",
        );
        assert!(
            md_res.t_jet.iter().any(|&t| t > 0.0),
            "multi-domain fallback must yield non-zero T_JET"
        );
    }

    #[test]
    fn streaming_parity_with_uncovered_overhangs_and_short_partial_rows() {
        // Query length = 80 (`q_non_gap = 80 -> min_overlap = 15`), but only 20 columns [20..40)
        // are covered by homologs (`n_active = 20`, where `n_active / 4 = 5 != 15`).
        // Inject short partial rows covering only 10 residues (`5 <= 10 < 15`) and verify exact
        // `0.0 ULP` bit-for-bit parity between direct flat-MSA and streaming `push_row`.
        let c_len = 80usize;
        let centroid: Vec<Residue> = (0..c_len).map(|i| Residue::ALL[i % 20]).collect();
        let base: Vec<u8> = centroid.iter().map(|r| r.as_u8()).collect();

        let mut flat = Vec::new();
        flat.extend_from_slice(&base); // row 0: query
        for i in 0..20usize {
            let mut row = vec![FLAT_MSA_GAP_BYTE; c_len];
            row[20..40].copy_from_slice(&base[20..40]);
            let mut_col = 22 + (i % 16);
            row[mut_col] = (base[mut_col] + 1 + u8::try_from(i % 4).expect("fits")) % 20;
            flat.extend_from_slice(&row);
        }
        // Short partial fragments (`row_non_gap = 10 < min_overlap = 15`) carrying distinct residues
        for i in 0..6usize {
            let mut frag = vec![FLAT_MSA_GAP_BYTE; c_len];
            frag[20..30].copy_from_slice(&base[20..30]);
            frag[21] = (base[21] + 9 + u8::try_from(i % 3).expect("fits")) % 20;
            flat.extend_from_slice(&frag);
        }
        let n_rows = flat.len() / c_len;

        for scope in [
            GemmeDistanceScope::AlignedDomainColumns,
            GemmeDistanceScope::FullQuery,
        ] {
            let direct = compute_gemme_epistasis_from_flat_msa_with_scope(
                &centroid, &flat, n_rows, 20.0, scope,
            )
            .expect("direct gemme");
            let mut stats = prepare_gemme_streaming_stats(
                &centroid,
                &flat,
                n_rows,
                20.0,
                scope,
                GemmeSelfCopyPolicy::SkipAtMostOneExactFullRow,
            )
            .expect("streaming stats");
            for r in 0..n_rows {
                stats.push_row(&flat[r * c_len..(r + 1) * c_len]);
            }
            let streamed = stats.finish().expect("finish streamed");
            assert_eq!(
                direct, streamed,
                "streaming must match direct flat-MSA bit-identically on uncovered overhang MSA ({scope:?})"
            );
        }
    }

    #[test]
    fn tjet_sister_subfamily_monotonicity_and_zero_intra_height_non_collapse() {
        // Build two 8-leaf trees directly via `finalize_upgma_height_groups`:
        // 1. `tight_tree`: two identical 4-leaf sister subfamilies (all intra-subfamily merges
        //    at height 0.0, root merge at height 0.5 -> n_groups == 2).
        // 2. `noisy_tree`: two 4-leaf sister subfamilies with distinct positive intra-subfamily
        //    merge heights (0.35, 0.25, 0.15, 0.10, 0.08, 0.05 -> n_groups == 7).
        // Both must score identical `(m - 2) / (m - 1) = 6 / 7` on a root-split sister clade
        // column, strictly below root-conserved `1.0` and strictly above deeper splits & `0.0`.
        let m = 8usize;
        let n_nodes = 15usize;
        let mut left = [0u8; MAX_SUBTREE_NODES];
        let mut right = [0u8; MAX_SUBTREE_NODES];
        let mut cluster_size = [1u32; MAX_SUBTREE_NODES];
        // Pair merges: 8=(0,1), 9=(2,3), 10=(4,5), 11=(6,7)
        // Subfamily merges: 12=(8,9), 13=(10,11); Root: 14=(12,13)
        let merges = [
            (8usize, 0u8, 1u8, 2u32),
            (9, 2, 3, 2),
            (10, 4, 5, 2),
            (11, 6, 7, 2),
            (12, 8, 9, 4),
            (13, 10, 11, 4),
            (14, 12, 13, 8),
        ];
        for (u, l, r, sz) in merges {
            left[u] = l;
            right[u] = r;
            cluster_size[u] = sz;
        }
        let mut tight_h = [0.0f32; MAX_SUBTREE_NODES];
        tight_h[14] = 0.50;
        let tight_tree =
            finalize_upgma_height_groups(m, n_nodes, left, right, &cluster_size, &tight_h);
        assert_eq!(tight_tree.n_groups, 2);

        let mut noisy_h = [0.0f32; MAX_SUBTREE_NODES];
        noisy_h[8] = 0.05;
        noisy_h[9] = 0.08;
        noisy_h[10] = 0.10;
        noisy_h[11] = 0.15;
        noisy_h[12] = 0.25;
        noisy_h[13] = 0.35;
        noisy_h[14] = 0.50;
        let noisy_tree =
            finalize_upgma_height_groups(m, n_nodes, left, right, &cluster_size, &noisy_h);
        assert_eq!(noisy_tree.n_groups, 7);

        let root_mask = 1u128 << 14;
        let sister_mask = (1u128 << 12) | (1u128 << 13);
        let deeper_mask = (1u128 << 10) | (1u128 << 11) | (1u128 << 12);
        let deepest_mask = (1u128 << 8) | (1u128 << 9);

        let t_root = evaluate_tree_column_trace(&tight_tree, root_mask);
        let t_sister_tight = evaluate_tree_column_trace(&tight_tree, sister_mask);
        let t_sister_noisy = evaluate_tree_column_trace(&noisy_tree, sister_mask);
        let t_deeper = evaluate_tree_column_trace(&noisy_tree, deeper_mask);
        let t_deepest = evaluate_tree_column_trace(&noisy_tree, deepest_mask);
        let t_none = evaluate_tree_column_trace(&noisy_tree, 0);

        let expected_sister = 6.0_f32 / 7.0_f32;
        assert_eq!(t_root.to_bits(), 1.0_f32.to_bits());
        assert!(
            (t_sister_tight - expected_sister).abs() < 1e-6,
            "identical sister subfamilies must score (m-2)/(m-1)={expected_sister}, got {t_sister_tight}"
        );
        assert_eq!(
            t_sister_tight.to_bits(),
            t_sister_noisy.to_bits(),
            "tight identical sister subfamilies ({t_sister_tight}) must match noisy sister subfamilies ({t_sister_noisy})"
        );
        assert!(
            t_root > t_sister_noisy
                && t_sister_noisy > t_deeper
                && t_deeper > t_deepest
                && t_deepest > t_none
                && t_none == 0.0,
            "strict monotonicity broken: root={t_root}, sister={t_sister_noisy}, deeper={t_deeper}, deepest={t_deepest}, none={t_none}"
        );
    }

    #[test]
    fn gemme_all_hypervariable_alignment_abstains_cleanly() {
        let q_norm = vec![0u8; 8];
        let col_occ = vec![1.0f32; 8];
        let zero_t_jet = vec![0.0f32; 8];
        for scope in [
            GemmeDistanceScope::AlignedDomainColumns,
            GemmeDistanceScope::FullQuery,
        ] {
            assert!(
                GemmeStreamingStats::from_t_jet(
                    q_norm.clone(),
                    &col_occ,
                    zero_t_jet.clone(),
                    scope,
                    GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
                )
                .is_none(),
                "all-hypervariable (t_jet == 0) alignment must abstain cleanly ({scope:?})"
            );
        }
    }

    #[test]
    fn gemme_hypervariable_column_zero_d_evol_weight_with_eq8_floor_preserved() {
        // 6 columns: cols 0..4 conserved (t_jet = 1.0), col 5 hypervariable (t_jet = 0.0).
        // Mutating residues strictly inside col 5 across all homologs must leave D_evol and
        // therefore `dms_delta_e_epistatic` on cols 0..4 bit-identical, while col 5 itself still
        // emits ordered finite Eq. 8 scores scaled by `GEMME_EQ8_TRACE_FLOOR`.
        let q_norm = vec![0u8, 1, 2, 3, 4, 0];
        let col_occ = vec![1.0f32; 6];
        let t_jet = vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 0.0];

        let run_with_col5 = |col5_vals: &[u8]| -> GemmeEpistasisResult {
            let mut stats = GemmeStreamingStats::from_t_jet(
                q_norm.clone(),
                &col_occ,
                t_jet.clone(),
                GemmeDistanceScope::FullQuery,
                GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
            )
            .expect("stats");
            for (i, &c5) in col5_vals.iter().enumerate() {
                let mut row = q_norm.clone();
                // Introduce controlled mutations in cols 0..4 so D_evol > 0 and varies across rows.
                row[i % 4] = (row[i % 4] + 1 + u8::try_from(i % 3).expect("fits")) % 20;
                if i >= 4 {
                    row[4] = (row[4] + 2) % 20;
                }
                row[5] = c5;
                stats.push_row(&row);
            }
            stats.finish().expect("finish")
        };

        // Case A: col 5 always matches WT (0). Case B: col 5 has heavy mismatches (8=K, 12=P, ...).
        let res_match = run_with_col5(&[0, 0, 0, 0, 0, 0, 0, 0]);
        let res_var = run_with_col5(&[8, 8, 8, 8, 12, 12, 5, 5]);

        for c in 0..5 {
            assert_eq!(
                res_match.dms_delta_e_epistatic[c], res_var.dms_delta_e_epistatic[c],
                "hypervariable col 5 must contribute 0.0 weight to D_evol on conserved col {c}"
            );
        }
        // On col 5 in `res_var`: class RK (K=8, count=4) > class P (P=12, count=2) > unobserved F=4 (count=0).
        let e_k = res_var.dms_delta_e_indep[5][8];
        let e_p = res_var.dms_delta_e_indep[5][12];
        let e_f = res_var.dms_delta_e_indep[5][4];
        assert!(
            e_k.is_finite() && e_p.is_finite() && e_f.is_finite() && e_k > e_p && e_p > e_f,
            "hypervariable col 5 must retain ordered Eq. 8 scores via GEMME_EQ8_TRACE_FLOOR: K={e_k}, P={e_p}, F={e_f}"
        );
    }

    #[test]
    fn gemme_pe_ind_lw7_canonical_and_eq8_rank_normalization_properties() {
        // 4 columns with t_jet = 1.0, query = [A, A, A, A] (LW7 class 2 = CAST).
        // Feed 6 rows: on col 0, 5 rows are A (WT class count = 1 + 5 = 6), 1 row is G (singleton
        // LW7 class 3 = G, count = 1), and 0 rows are P (unobserved LW7 class 4 = P, count = 0).
        // On col 1, all 6 homologs are L (ILMV class count = 6 vs WT CAST count = 1 -> positive PE_Ind).
        let q_norm = vec![0u8; 4];
        let col_occ = vec![1.0f32; 4];
        let t_jet = vec![1.0f32; 4];
        let mut stats = GemmeStreamingStats::from_t_jet(
            q_norm.clone(),
            &col_occ,
            t_jet,
            GemmeDistanceScope::FullQuery,
            GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
        )
        .expect("stats");
        for i in 0..6usize {
            let mut row = q_norm.clone();
            if i == 0 {
                row[0] = Residue::G.as_u8();
            }
            row[1] = Residue::L.as_u8();
            stats.push_row(&row);
        }
        let res = stats.finish().expect("finish");
        let e_singleton = res.dms_delta_e_indep[0][Residue::G.as_usize()];
        let e_unobserved = res.dms_delta_e_indep[0][Residue::P.as_usize()];
        let e_intra_cast = res.dms_delta_e_indep[0][Residue::S.as_usize()];
        let e_intra_cast_epi = res.dms_delta_e_epistatic[0][Residue::S.as_usize()];
        let e_beneficial_l = res.dms_delta_e_indep[1][Residue::L.as_usize()];

        // Canonical Laine et al. (2019) Eq. 5 pure LW-I-7 + Eq. 8 rank normalization:
        // 1. Singleton G strictly outranks unobserved P on independent axis.
        assert!(
            e_singleton > e_unobserved && e_unobserved < 0.0,
            "singleton G ({e_singleton}) must strictly outrank unobserved P ({e_unobserved}) < 0"
        );
        // 2. Intra-CAST substitution A -> S shares LW-I-7 class with WT A (`PE_Ind == 0.0`),
        //    so independent rank delta is exact 0.0 while 20-AA epistatic axis penalizes unobserved S < 0.
        assert_eq!(
            e_intra_cast.to_bits(),
            0.0f32.to_bits(),
            "canonical pure LW-I-7 must yield exact 0.0 PE_Ind for intra-CAST A->S, got {e_intra_cast}"
        );
        assert!(
            e_intra_cast_epi < -0.5,
            "20-AA PE_Epi must still strictly penalize unobserved intra-CAST A->S, got {e_intra_cast_epi}"
        );
        // 3. Beneficial consensus mutation col 1 A -> L (`n_LW7(ILMV) = 6 > n_LW7(CAST) = 1`) is > 0.
        assert!(
            e_beneficial_l > 0.0,
            "majority-homolog col 1 A->L must yield positive rank-centered PE_Ind, got {e_beneficial_l}"
        );

        // 4. Direct unit-interval rank normalizer checks: all-tied -> 0.5 everywhere, exact scale
        //    invariance under arbitrary positive multiplier c > 0, and exact 1.0000 Pearson
        //    proportionality between centered-scaled Eq. 8 and raw `[0, 1]` Eq. 8.
        let (tied_r, tied_wt) = rank_normalize_eq8_unit_interval(&[0.0; 20]);
        assert!((tied_wt - 0.5).abs() < 1e-6);
        assert!(tied_r.iter().all(|&v| (v - 0.5).abs() < 1e-6));

        let raw_a = vec![-3.0, -1.0, -1.0, 0.0, 0.0, 2.5];
        let raw_a_scaled: Vec<f32> = raw_a.iter().map(|&x| x * 7.25).collect();
        let (ra, wta) = rank_normalize_eq8_unit_interval(&raw_a);
        let (ras, wtas) = rank_normalize_eq8_unit_interval(&raw_a_scaled);
        assert_eq!(
            ra, ras,
            "Eq. 8 rank normalization must be strictly scale-invariant"
        );
        assert_eq!(wta, wtas);
        // Expected ascending 0..5 mid-ranks divided by 5:
        // idx 0 (-3.0): 0/5 = 0.0; idx 1,2 (-1.0): 1.5/5 = 0.3; idx 3,4 (0.0): 3.5/5 = 0.7; idx 5 (2.5): 5/5 = 1.0
        assert!((ra[0] - 0.0).abs() < 1e-6);
        assert!((ra[1] - 0.3).abs() < 1e-6 && (ra[2] - 0.3).abs() < 1e-6);
        assert!((wta - 0.7).abs() < 1e-6);
        assert!((ra[5] - 1.0).abs() < 1e-6);
    }

    fn build_wtfree_invariance_fixture() -> (Vec<u8>, Vec<f32>, Vec<Vec<u8>>) {
        let l = 16usize;
        let base_q: Vec<u8> = (0..l).map(|i| u8::try_from(i % 20).expect("aa")).collect();
        let t_jet: Vec<f32> = (0..l)
            .map(|i| {
                if i == 15 {
                    0.0
                } else {
                    (0.17 + 0.053 * (i as f32)).min(1.0)
                }
            })
            .collect();
        let mut homologs: Vec<Vec<u8>> = Vec::new();
        for r in 0..10usize {
            let mut row = base_q.clone();
            if r == 0 {
                row[5] = 11;
            } else {
                for c in 0..l {
                    if (r + c) % 5 == 0 {
                        row[c] = u8::try_from((usize::from(base_q[c]) + r + 1) % 20).expect("aa");
                    }
                }
                if r == 2 {
                    row[0] = FLAT_MSA_GAP_BYTE;
                    row[1] = FLAT_MSA_GAP_BYTE;
                    row[14] = FLAT_MSA_GAP_BYTE;
                } else if r == 5 {
                    row[12] = FLAT_MSA_GAP_BYTE;
                    row[13] = FLAT_MSA_GAP_BYTE;
                    row[5] = FLAT_MSA_GAP_BYTE;
                } else if r == 8 {
                    row[2] = FLAT_MSA_GAP_BYTE;
                    row[3] = FLAT_MSA_GAP_BYTE;
                }
            }
            homologs.push(row);
        }
        (base_q, t_jet, homologs)
    }

    fn assert_row_bit_identical(actual: &[f32; 20], expected: &[f32; 20], label: &str) {
        let max_diff = actual
            .iter()
            .zip(expected.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_diff, 0.0, "{label}: max |Δ|={max_diff}");
        for a in 0..20 {
            assert_eq!(actual[a].to_bits(), expected[a].to_bits(), "{label} a={a}");
        }
    }

    #[test]
    fn gemme_wtfree_loo_bit_exact_q_invariance_both_scopes_with_gaps() {
        let (base_q, t_jet, homologs) = build_wtfree_invariance_fixture();
        let l = base_q.len();
        let col_occ = vec![1.0f32; l];
        for scope in [
            GemmeDistanceScope::FullQuery,
            GemmeDistanceScope::AlignedDomainColumns,
        ] {
            for &c_test in &[0usize, 5, 11, 15] {
                let mut ref_epi: Option<[f32; 20]> = None;
                let mut ref_ind: Option<[f32; 20]> = None;
                for q_aa in 0u8..20u8 {
                    let mut q_mut = base_q.clone();
                    q_mut[c_test] = q_aa;
                    let mut stats = GemmeStreamingStats::from_t_jet(
                        q_mut,
                        &col_occ,
                        t_jet.clone(),
                        scope,
                        GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
                    )
                    .expect("stats");
                    for row in &homologs {
                        stats.push_row(row);
                    }
                    let res = stats.finish().expect("finish");
                    for c in 0..l {
                        let m_epi = res.e_epi_wtfree[c].iter().copied().sum::<f32>() / 20.0;
                        let m_ind = res.e_ind_wtfree[c].iter().copied().sum::<f32>() / 20.0;
                        assert!(
                            res.e_epi_wtfree[c].iter().all(|v| v.is_finite()) && m_epi.abs() < 1e-6
                        );
                        assert!(
                            res.e_ind_wtfree[c].iter().all(|v| v.is_finite()) && m_ind.abs() < 1e-6
                        );
                    }
                    if let Some(ref exp) = ref_epi {
                        assert_row_bit_identical(
                            &res.e_epi_wtfree[c_test],
                            exp,
                            &format!("{scope:?} col={c_test} q={q_aa} epi"),
                        );
                    } else {
                        ref_epi = Some(res.e_epi_wtfree[c_test]);
                    }
                    if let Some(ref exp) = ref_ind {
                        assert_row_bit_identical(
                            &res.e_ind_wtfree[c_test],
                            exp,
                            &format!("{scope:?} col={c_test} q={q_aa} ind"),
                        );
                    } else {
                        ref_ind = Some(res.e_ind_wtfree[c_test]);
                    }
                }
                assert!(ref_epi.unwrap().iter().any(|&v| v.abs() > 1e-4));
                assert!(ref_ind.unwrap().iter().any(|&v| v.abs() > 1e-4));
            }
        }
    }

    #[test]
    fn gemme_wtfree_no_epi_emits_exact_zeros_while_preserving_ind() {
        // Only 3 qualifying rows (< MIN_GEMME_GLOBAL_COV_ROWS = 4) -> !has_epi.
        let q_norm = vec![0u8, 1, 2, 3, 4, 5];
        let col_occ = vec![1.0f32; 6];
        let t_jet = vec![0.8f32; 6];
        let mut stats = GemmeStreamingStats::from_t_jet(
            q_norm.clone(),
            &col_occ,
            t_jet,
            GemmeDistanceScope::AlignedDomainColumns,
            GemmeSelfCopyPolicy::AlreadyExcludedByCaller,
        )
        .expect("stats");
        for r in 0..3usize {
            let mut row = q_norm.clone();
            row[0] = u8::try_from(7 + (r % 2)).expect("aa");
            stats.push_row(&row);
        }
        let res = stats.finish().expect("finish");
        for c in 0..6 {
            assert_eq!(
                res.e_epi_wtfree[c], [0.0f32; 20],
                "col {c}: !has_epi must emit exact zero e_epi_wtfree"
            );
            let mean_ind: f32 = res.e_ind_wtfree[c].iter().copied().sum::<f32>() / 20.0;
            assert!(
                mean_ind.abs() < 1e-6,
                "col {c}: e_ind_wtfree must remain zero-mean under !has_epi"
            );
        }
        assert!(
            res.e_ind_wtfree[0].iter().any(|&v| v.abs() > 1e-3),
            "col 0: e_ind_wtfree must still carry homolog-only signal when !has_epi"
        );
    }

    #[test]
    fn boltzmann_loo_bit_exact_q_invariance_with_d95_and_weighted_homologs() {
        let (base_q_u8, _, homolog_rows) = build_wtfree_invariance_fixture();
        let l = base_q_u8.len();
        let n_hom = homolog_rows.len();
        let mut homolog_msa = Vec::with_capacity(n_hom * l);
        for row in &homolog_rows {
            homolog_msa.extend_from_slice(row);
        }
        let weights: Vec<f32> = (0..n_hom).map(|r| 0.25 + 0.1 * ((r % 5) as f32)).collect();
        let base_anchor: Vec<Residue> = base_q_u8
            .iter()
            .map(|&b| Residue::from_u8(b).expect("canonical residue"))
            .collect();

        for scope in [
            GemmeDistanceScope::FullQuery,
            GemmeDistanceScope::AlignedDomainColumns,
        ] {
            for &c_test in &[0usize, 5, 11, 14] {
                let mut ref_b4: Option<[f32; 20]> = None;
                let mut ref_b16: Option<[f32; 20]> = None;
                let mut ref_ind: Option<[f32; 20]> = None;
                for q_aa in 0u8..20u8 {
                    let mut mut_anchor = base_anchor.clone();
                    mut_anchor[c_test] = Residue::from_u8(q_aa).expect("aa");
                    let res = compute_boltzmann_loo_from_homologs(
                        &mut_anchor,
                        &homolog_msa,
                        &weights,
                        n_hom,
                        BoltzmannLooParams {
                            distance_scope: scope,
                            wt_gamma0: 0.0,
                        },
                    )
                    .expect("boltzmann loo result");

                    for c in 0..l {
                        for row in [&res.phi_b4[c], &res.phi_b16[c]] {
                            let mean = row.iter().copied().sum::<f32>() / 20.0;
                            assert!(
                                row.iter()
                                    .all(|v| v.is_finite() && v.abs() <= BOLTZMANN_LOO_PHI_CLAMP)
                                    && mean.abs() < 1e-5,
                                "scope={scope:?} col={c} mean={mean}"
                            );
                        }
                    }

                    if let Some(ref exp) = ref_b4 {
                        assert_row_bit_identical(
                            &res.phi_b4[c_test],
                            exp,
                            &format!("{scope:?} col={c_test} q={q_aa} phi_b4"),
                        );
                    } else {
                        ref_b4 = Some(res.phi_b4[c_test]);
                    }
                    if let Some(ref exp) = ref_b16 {
                        assert_row_bit_identical(
                            &res.phi_b16[c_test],
                            exp,
                            &format!("{scope:?} col={c_test} q={q_aa} phi_b16"),
                        );
                    } else {
                        ref_b16 = Some(res.phi_b16[c_test]);
                    }
                    if let Some(ref exp) = ref_ind {
                        assert_row_bit_identical(
                            &res.e_ind_wtfree[c_test],
                            exp,
                            &format!("{scope:?} col={c_test} q={q_aa} e_ind"),
                        );
                    } else {
                        ref_ind = Some(res.e_ind_wtfree[c_test]);
                    }
                }
                assert!(ref_b4.unwrap().iter().any(|&v| v.abs() > 1e-4));
                assert!(ref_b16.unwrap().iter().any(|&v| v.abs() > 1e-4));
            }
        }
    }

    #[test]
    fn boltzmann_loo_bayesian_wt_gamma0_boosts_wt_slot() {
        let (base_q_u8, _, homolog_rows) = build_wtfree_invariance_fixture();
        let l = base_q_u8.len();
        let n_hom = homolog_rows.len();
        let mut homolog_msa = Vec::with_capacity(n_hom * l);
        for row in &homolog_rows {
            homolog_msa.extend_from_slice(row);
        }
        let weights: Vec<f32> = (0..n_hom).map(|r| 0.25 + 0.1 * ((r % 5) as f32)).collect();
        let base_anchor: Vec<Residue> = base_q_u8
            .iter()
            .map(|&b| Residue::from_u8(b).expect("canonical residue"))
            .collect();

        let res_wt0 = compute_boltzmann_loo_from_homologs(
            &base_anchor,
            &homolog_msa,
            &weights,
            n_hom,
            BoltzmannLooParams {
                distance_scope: GemmeDistanceScope::AlignedDomainColumns,
                wt_gamma0: 0.0,
            },
        )
        .expect("wt0");
        let res_wt_boost = compute_boltzmann_loo_from_homologs(
            &base_anchor,
            &homolog_msa,
            &weights,
            n_hom,
            BoltzmannLooParams {
                distance_scope: GemmeDistanceScope::AlignedDomainColumns,
                wt_gamma0: 0.5,
            },
        )
        .expect("wt_boost");
        let wt_aa_5 = base_anchor[5].as_usize();
        assert!(
            res_wt_boost.phi_b4[5][wt_aa_5] > res_wt0.phi_b4[5][wt_aa_5],
            "Bayesian WT gamma_0 > 0 must raise WT slot potential"
        );
        assert!(
            res_wt_boost.phi_b16[5][wt_aa_5] > res_wt0.phi_b16[5][wt_aa_5],
            "Bayesian WT gamma_0 > 0 must raise WT slot beta=16 potential"
        );
    }
}
