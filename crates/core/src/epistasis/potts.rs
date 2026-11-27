//! Clean-Room CPU Direct-Coupling Potts Model (`mfDCA` / `GaussDCA`) Engine
//! (`pvault_core::epistasis::potts`).
//!
//! Strictly clean-room Rust implementation of published peer-reviewed equations:
//! - Morcos, F., Pagnani, A., Lunt, B., Bertolino, A., Marks, D. S., Sander, C., Zecchina, R.,
//!   Onuchic, J. N., Hwa, T., & Weigt, M. (2011). *Direct-coupling analysis of residue coevolution
//!   captures native contacts across many protein families.* `PNAS` 108(49):E1293–E1301.
//! - Ekeberg, M., Lövkvist, C., Lan, Y., Weigt, M., & Aurell, E. (2013). *Improved contact
//!   prediction in proteins: Using pseudolikelihoods to infer Potts models.* Phys. Rev. E
//!   87(1):012707.
//! - Baldassi, C., Zamparo, M., Feinauer, C., Procaccini, A., Zecchina, R., Weigt, M., &
//!   Pagnani, A. (2014). *Fast and Accurate Multivariate Gaussian Modeling of Protein Families.*
//!   `PLoS ONE` 9(3):e92721.
//! - Dunn, S. D., Wahl, L. M., & Gloor, G. B. (2008). *Mutual information without the influence
//!   of phylogeny or entropy dramatically improves residue contact prediction.* Bioinformatics
//!   24(3):333–340.
//!
//! Enforces `INV-POTTS-MFDCA-1` through `INV-POTTS-MFDCA-6`.

use super::msa_mi::SampledRowBitmask;
use super::{
    FLAT_MSA_GAP_BYTE, MAX_EPISTASIS_SAMPLED_ROWS, MIN_EPISTASIS_PAIRWISE_NEFF,
    NON_GAP_BITMASK_SLOT, canonical_aa_index,
};
use crate::simd::count_pairwise_mismatches_and_shared;
use crate::types::{CentroidCol0, CentroidColSpan1, Residue};

/// Potts state alphabet cardinality ($q = 21$: 20 canonical amino acids + gap reference state `20`).
pub const POTTS_ALPHABET_Q: usize = 21;

/// Number of non-gap canonical amino acid states ($q - 1 = 20$).
pub const POTTS_NON_GAP_STATES: usize = 20;

/// Flat row-major element count per $20 \times 20$ coupling block (`400`).
pub const POTTS_BLOCK_LEN: usize = POTTS_NON_GAP_STATES * POTTS_NON_GAP_STATES;

/// Maximum active polymorphic columns solved in a bounded CPU Potts model (`K <= 256`,
/// matching canonical single-domain `mfDCA`/`GaussDCA`/`EVmutation` Markov blanket coverage).
pub const MAX_POTTS_ACTIVE_COLS: usize = 256;

/// Strict upper bound on active columns for dense primal $D \times D$ Cholesky (`K <= 64` ->
/// `D <= 1280`, `<= 13.1 MiB` working matrix). All `K > 64` runs execute on factored `DualWoodbury`.
pub const MAX_PRIMAL_CHOLESKY_ACTIVE_COLS: usize = 64;

/// Minimum active polymorphic columns required for pairwise direct couplings (`K >= 2`).
pub const MIN_POTTS_ACTIVE_COLS: usize = 2;

/// Minimum effective MSA depth (`N_eff >= 64.0`) gating Potts inversion (`INV-EPISTASIS-NEFF64-GATE-1`).
pub const MIN_POTTS_EFFECTIVE_NEFF: f32 = MIN_EPISTASIS_PAIRWISE_NEFF;

/// Empirical-Bayes / James–Stein finite-sample half-saturation depth ($N_{0,\text{epi}} = 200.0$,
/// James & Stein 1961; Hopf et al. 2017) governing smooth pairwise/global epistatic shrinkage
/// $w_{\text{depth}}(N_{\text{eff}}) = N_{\text{eff}} / (N_{\text{eff}} + N_{0,\text{epi}})$
/// (`INV-MSA-POOL-QUALITY-1`).
pub const EPISTATIC_NEFF_SHRINKAGE_HALF_SAT: f32 = 200.0;

/// Canonical smooth empirical-Bayes depth-shrinkage weight
/// $w_{\text{depth}}(N_{\text{eff}}) = N_{\text{eff}} / (N_{\text{eff}} + 200.0) \in [0, 1)$
/// shared across GEMME global epistasis and Potts pairwise couplings (`INV-MSA-POOL-QUALITY-1`).
///
/// Fails closed to `0.0` for non-finite or non-positive `effective_neff`.
#[inline]
#[must_use]
pub fn epistatic_neff_shrinkage_weight(effective_neff: f32) -> f32 {
    if !effective_neff.is_finite() || effective_neff <= 0.0 {
        return 0.0;
    }
    (effective_neff / (effective_neff + EPISTATIC_NEFF_SHRINKAGE_HALF_SAT)).clamp(0.0, 1.0)
}

/// Positive conditioning floor on pseudocount shrinkage $\lambda$ (`[0.01, 1.0)`), guaranteeing
/// $\kappa(\tilde{C}) \le 28{,}224 / \lambda \le 2.82 \times 10^6 \ll \epsilon_{f64}^{-1}$ and
/// Cholesky pivots $\ge \sqrt{0.01 / 441} \approx 4.76 \times 10^{-3} \gg 10^{-10}$ (`INV-POTTS-MFDCA-2`).
pub const MIN_POTTS_PSEUDOCOUNT_LAMBDA: f32 = 0.01;

/// Canonical Morcos et al. (2011) `mfDCA` pseudocount shrinkage weight ($\lambda = 0.5$).
pub const DEFAULT_POTTS_PSEUDOCOUNT_LAMBDA: f32 = 0.5;

/// Canonical Morcos et al. (2011) / Baldassi et al. (2014) / Hopf et al. (2017) minimum non-gap
/// column occupancy (`50%`) for automatic Potts active-column selection.
pub const POTTS_MIN_COL_OCCUPANCY: f32 = 0.50;

/// Strict SPD Cholesky pivot threshold (`1e-10`).
const POTTS_CHOLESKY_PIVOT_EPS: f64 = 1e-10;

/// Canonical Hopf et al. (2017) *Nat. Biotechnol.* 35:128 (`EVmutation` / `plmc`) & Ekeberg et al.
/// (2013) *PRE* 87:012707 `L2` local-field regularization weight (`lambda_h = 0.01`).
pub const PLMDCA_LAMBDA_H: f64 = 0.01;

/// Canonical Hopf et al. (2017) *Nat. Biotechnol.* 35:128 (`EVmutation` / `plmc`) per-neighbor `L2`
/// coupling regularization coefficient (`lambda_J = 0.10 * (K - 1)` on `||J||_F^2`, exact equivalent
/// of `plmc`'s `0.5 * lambda_e * ||J||_F^2` with `lambda_e = 0.2 * (K - 1)`).
pub const PLMDCA_LAMBDA_J_PER_COL: f64 = 0.10;

/// L-BFGS history window (`m = 5` curvature pairs, Nocedal 1980).
const PLMDCA_LBFGS_HISTORY: usize = 5;

/// Hard upper bound on per-site L-BFGS iterations guaranteeing bounded CPU latency at `K <= 256`.
const PLMDCA_MAX_LBFGS_ITERS: usize = 40;

/// Relative gradient L2 convergence tolerance (`||g|| <= 1e-3 * max(1.0, ||g0||)`).
const PLMDCA_GRAD_TOL: f64 = 1e-3;

/// Maximum global helper threads permitted across concurrent `plmDCA` solves on native targets.
#[cfg(not(target_arch = "wasm32"))]
const PLMDCA_MAX_GLOBAL_WORKERS: usize = 16;

/// Closed, niche-optimized Potts direct-coupling statistical estimator kind (`1 byte`, non-zero niche).
///
/// Enforces a hard compile-time & runtime separation between contact-only mean-field Gaussian
/// precision inversion (`ContactMfDca`) and generative $L_2$-regularized pseudolikelihood
/// (`GenerativePlmDca`) so omitted diagonal Onsager terms in `mfDCA` can never leak into
/// mutational $\Delta H(\sigma)$ scoring.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PottsEstimatorKind {
    /// Contact-only Gaussian / mean-field precision inverse (`PrimalCholesky` / `DualWoodbury`,
    /// Morcos et al. 2011; Baldassi et al. 2014). Valid for $F_{ij}^{\text{APC}}$ contacts and
    /// pairwise double-mutant cycles $\Delta J$; strictly barred from mutational $\Delta H(\sigma)$.
    ContactMfDca = 1,
    /// Generative asymmetric $L_2$-regularized pseudolikelihood Potts model (`AsymmetricPlmDca`,
    /// Ekeberg et al. 2013 *PRE* 87:012707; Hopf et al. 2017 *Nat. Biotechnol.* 35:128).
    /// Valid for $F_{ij}^{\text{APC}}$ contacts, generative mutational $\Delta H(\sigma)$, and $\Delta J$.
    GenerativePlmDca = 2,
}

const _: () = assert!(core::mem::size_of::<PottsEstimatorKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PottsEstimatorKind>>() == 1);

/// Closed, niche-optimized mutational scoring capability of a solved Potts model (`1 byte`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PottsModelCapability {
    /// Direct contact prediction ($F_{ij}^{\text{APC}}$) and pairwise $\Delta J$ only;
    /// single-mutant and full-Hamiltonian $\Delta H(\sigma)$ abstain cleanly (`0.0`).
    ContactsOnly = 1,
    /// Full 21-state generative Potts Hamiltonian ($F_{ij}^{\text{APC}}$, $\Delta H(\sigma)$, and $\Delta J$).
    GenerativeFitnessAndContacts = 2,
}

const _: () = assert!(core::mem::size_of::<PottsModelCapability>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PottsModelCapability>>() == 1);

/// Column selection scope for bounded CPU Potts (`mfDCA` / `GaussDCA`) direct-coupling inference.
///
/// Uses validated [`CentroidColSpan1`] so inverted domain intervals are unrepresentable by type.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PottsColumnScope {
    /// Select all non-gappy polymorphic columns (`occ >= 0.50`) across the full alignment,
    /// retaining every qualifying column when `count <= max_active_cols` and truncating by
    /// descending `occ * entropy` only for giant single domains exceeding `max_active_cols`.
    #[default]
    FullOccupancyFiltered,
    /// Restrict Potts Markov-blanket column selection strictly to the inclusive `CentroidCol`-frame
    /// domain window `[span.start_0based()..=span.end_0based()]` (preserving all `occ >= 0.50`
    /// polymorphic columns of that globular domain without out-of-domain entropy starvation).
    DomainWindow(CentroidColSpan1),
}

impl PottsColumnScope {
    /// Constructs a validated [`Self::DomainWindow`] from `0-based` inclusive centroid column
    /// bounds `start_col0 <= end_col0` (`end_col0 < u16::MAX`), returning `None` on inverted
    /// intervals or overflow.
    #[inline]
    #[must_use]
    pub const fn domain_window_0based(start_col0: u16, end_col0: u16) -> Option<Self> {
        let Some(start_1) = start_col0.checked_add(1) else {
            return None;
        };
        let Some(end_1) = end_col0.checked_add(1) else {
            return None;
        };
        match CentroidColSpan1::from_raw_1based(start_1, end_1) {
            Some(span) => Some(Self::DomainWindow(span)),
            None => None,
        }
    }

    /// Resolves the inclusive-exclusive `[lo, hi)` centroid column bounds clamped to `c_len`,
    /// returning `None` if the window starts at or past `c_len`.
    #[inline]
    #[must_use]
    pub const fn col_range(self, c_len: usize) -> Option<(usize, usize)> {
        let limit = if c_len < u16::MAX as usize {
            c_len
        } else {
            u16::MAX as usize
        };
        if limit == 0 {
            return None;
        }
        match self {
            Self::FullOccupancyFiltered => Some((0, limit)),
            Self::DomainWindow(span) => {
                let lo = span.start_1based().saturating_sub(1) as usize;
                let hi_incl = span.end_1based().saturating_sub(1) as usize;
                if lo >= limit {
                    None
                } else {
                    let hi = if hi_incl + 1 < limit {
                        hi_incl + 1
                    } else {
                        limit
                    };
                    Some((lo, hi))
                }
            }
        }
    }
}

/// Closed, niche-optimized Potts direct-coupling solver execution regime (`1 byte`, non-zero niche).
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
pub enum PottsSolverRegime {
    /// Abstained: $N_{\text{eff}} < 64.0$, `< 2` sampled rows, or `< 2` polymorphic active columns.
    #[default]
    AbstainedLowNeff = 1,
    /// Abstained: caller requested $> 64$ active columns (`MAX_POTTS_ACTIVE_COLS`).
    AbstainedTooManyActiveCols = 2,
    /// Abstained: invalid $\lambda \notin [0.01, 1.0)$ or non-positive/non-finite Cholesky pivot.
    AbstainedSingular = 3,
    /// Solved via direct $D \times D$ ($D = 20 K$) SPD Cholesky factorization $L L^T = \tilde{C}$ (contact-only `mfDCA`).
    PrimalCholesky = 4,
    /// Solved via mathematically equivalent $R \times R$ ($R = M_{\text{unique}} + 1$) Dual Woodbury identity (contact-only `mfDCA`).
    DualWoodbury = 5,
    /// Solved via canonical 21-state asymmetric $L_2$-regularized pseudolikelihood (`plmDCA`, Ekeberg 2013; Hopf 2017).
    AsymmetricPlmDca = 6,
}

const _: () = assert!(core::mem::size_of::<PottsSolverRegime>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PottsSolverRegime>>() == 1);

impl PottsSolverRegime {
    /// Decodes a `PVEP` v5 wire discriminant byte (`1..=6`) fail-closed.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::AbstainedLowNeff),
            2 => Some(Self::AbstainedTooManyActiveCols),
            3 => Some(Self::AbstainedSingular),
            4 => Some(Self::PrimalCholesky),
            5 => Some(Self::DualWoodbury),
            6 => Some(Self::AsymmetricPlmDca),
            _ => None,
        }
    }

    /// Returns `true` iff this regime represents a solved Potts model
    /// (`PrimalCholesky`, `DualWoodbury`, or `AsymmetricPlmDca`).
    #[inline]
    #[must_use]
    pub const fn is_solved(self) -> bool {
        matches!(
            self,
            Self::PrimalCholesky | Self::DualWoodbury | Self::AsymmetricPlmDca
        )
    }

    /// Maps a solved regime to its closed [`PottsEstimatorKind`], returning `None` when abstained.
    #[inline]
    #[must_use]
    pub const fn estimator_kind(self) -> Option<PottsEstimatorKind> {
        match self {
            Self::PrimalCholesky | Self::DualWoodbury => Some(PottsEstimatorKind::ContactMfDca),
            Self::AsymmetricPlmDca => Some(PottsEstimatorKind::GenerativePlmDca),
            Self::AbstainedLowNeff | Self::AbstainedTooManyActiveCols | Self::AbstainedSingular => {
                None
            }
        }
    }

    /// Returns the canonical lowercase `snake_case` wire name.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AbstainedLowNeff => "abstained_low_neff",
            Self::AbstainedTooManyActiveCols => "abstained_too_many_active_cols",
            Self::AbstainedSingular => "abstained_singular",
            Self::PrimalCholesky => "primal_cholesky",
            Self::DualWoodbury => "dual_woodbury",
            Self::AsymmetricPlmDca => "asymmetric_plmdca",
        }
    }
}

/// Closed 1-byte Potts direct-coupling solve policy for hoisted/pooled epistasis table construction
/// (`INV-PLMDCA-LAZY-GATE-1`).
///
/// Decouples fast `CladeConservationProfile` + `GEMME` + bitmask `MI_APC` construction from
/// heavy generative `plmDCA` so default construct audits that abstain from mutational `ΔE` scoring
/// pay zero `plmDCA` overhead while preserving 100% bit-identical outputs whenever generative
/// `plmDCA` is required.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PottsSolvePolicy {
    /// Solve full 21-state generative asymmetric $L_2$-regularized `plmDCA` (`PottsSolverBackend::Auto`).
    #[default]
    GenerativePlmDca = 1,
    /// Solve lightweight contact-only Gaussian/mean-field `DualWoodbury` (`ContactMfDca`) for
    /// direct-coupling `top_couplings` ranking without generative `plmDCA`.
    ContactMfDcaOnly = 2,
    /// Skip Potts direct-coupling inference completely (retaining `CladeConservationProfile`,
    /// `GEMME` `dms_delta_e` / `col_t_jet`, `col_residue_masks`, and bitmask `MI_APC`).
    Skip = 3,
}

const _: () = assert!(core::mem::size_of::<PottsSolvePolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PottsSolvePolicy>>() == 1);

/// Solver estimator & linear-algebra backend dispatch policy (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PottsSolverBackend {
    /// Default generative estimator: canonical 21-state asymmetric $L_2$-regularized `plmDCA`.
    #[default]
    Auto = 1,
    /// Forces contact-only primal $D \times D$ `mfDCA` Cholesky inversion (`K <= 64`, `ContactsOnly`).
    ForcePrimalCholesky = 2,
    /// Forces contact-only dual $R \times R$ `mfDCA` Woodbury inversion (`K <= 256`, `ContactsOnly`).
    ForceDualWoodbury = 3,
    /// Explicitly forces generative 21-state asymmetric $L_2$-regularized `plmDCA` (`K <= 256`).
    ForcePlmDca = 4,
}

const _: () = assert!(core::mem::size_of::<Option<PottsSolverBackend>>() == 1);

/// Cohesive configuration parameters for clean-room Potts direct-coupling inference.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PottsSolverConfig {
    /// Shrinkage weight $\lambda \in [0.01, 1.0)$ (Morcos 2011: `0.5`, Baldassi 2014: `0.8`).
    pub pseudocount_lambda: f32,
    /// Maximum active polymorphic columns selected when auto-selecting (`<= MAX_POTTS_ACTIVE_COLS`).
    pub max_active_cols: usize,
    /// Linear-algebra backend selection policy (`Auto`, `ForcePrimalCholesky`, `ForceDualWoodbury`).
    pub backend: PottsSolverBackend,
    /// Active-column selection scope (`FullOccupancyFiltered` or `DomainWindow`).
    pub column_scope: PottsColumnScope,
}

impl Default for PottsSolverConfig {
    fn default() -> Self {
        Self {
            pseudocount_lambda: DEFAULT_POTTS_PSEUDOCOUNT_LAMBDA,
            max_active_cols: MAX_POTTS_ACTIVE_COLS,
            backend: PottsSolverBackend::Auto,
            column_scope: PottsColumnScope::FullOccupancyFiltered,
        }
    }
}

/// Single APC-corrected Frobenius-norm direct-coupling contact pair `(col_i, col_j)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PottsDirectCouplingPair {
    pub col_i: CentroidCol0,
    pub col_j: CentroidCol0,
    pub frob_raw: f32,
    pub frob_apc: f32,
}

/// Closed storage representation for zero-sum Potts couplings (`INV-POTTS-256-FACTORED-1`).
///
/// - `DenseUpper`: flat upper-triangle `n_pairs * 400` `f32` slab strictly for `PrimalCholesky`
///   (`K <= 64`, `<= 3.22 MiB`).
/// - `FactoredWoodbury`: compacted zero-sum Woodbury basis $\tilde{Y}^T$ (`D_eff * r_stride` `f32`,
///   with `r_stride = r_dim.next_multiple_of(8)`), eliminating the `156 MiB` dense $O(K^2 \cdot 400)$
///   allocation at `K <= 256` while preserving exact $J_{uv}^{\text{ZS}}(a, b) = \langle \tilde{Y}^T_{u,a}, \tilde{Y}^T_{v,b} \rangle$.
/// - `CompactUpperCsr`: flat 1D CSR upper-triangle 21-state zero-sum coupling slab for
///   `AsymmetricPlmDca`, exploiting exact `L2` symmetry of unobserved states per column
///   (`c_u <= 21`, stride `POTTS_ALPHABET_Q = 21` including gap state `20`) for $O(1)$ lookup.
#[derive(Clone, Debug, PartialEq)]
enum PottsCouplingStorage {
    DenseUpper(Vec<f32>),
    FactoredWoodbury {
        r_dim: usize,
        r_stride: usize,
        /// Flat `[slot * 20 + aa] -> basis_row_idx` (`K * 20` `u32`s, `<= 20 KiB` at `K = 256`).
        state_to_row: Vec<u32>,
        /// Flat `n_basis_rows * r_stride` `f32` zero-sum-centered basis (tail padding strictly `0.0`).
        yt_zs: Vec<f32>,
    },
    CompactUpperCsr {
        /// Flat `[slot * 21 + state] -> local_class` (`0..col_classes[slot]`, state `20` = gap).
        state_to_class: Vec<u8>,
        /// Number of distinct compacted states per active column (`1..=21`, length `K`).
        col_classes: Vec<u8>,
        /// Flat 1D CSR prefix offsets (`len = n_pairs + 1`) into `data`.
        pair_offsets: Vec<u32>,
        /// Contiguous `f32` upper-triangle coupling blocks (`c_u * c_v` entries per pair `u < v`).
        data: Vec<f32>,
    },
}

/// Compact, flat-1D zero-sum-gauge Potts direct-coupling model (`INV-POTTS-MFDCA-1..5`,
/// `INV-POTTS-256-FACTORED-1`).
///
/// Stores strictly contiguous 1D slabs (`fields_zs`, `fields_gap_zs`, `PottsCouplingStorage`,
/// `frob_raw`, `frob_apc`) with zero jagged `Vec<Vec<T>>` allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct PottsDirectCouplingModel {
    regime: PottsSolverRegime,
    pseudocount_lambda: f32,
    /// Empirical-Bayes pairwise coupling shrinkage weight `w_J(Neff) in [0, 1)`
    /// (`INV-MSA-POOL-QUALITY-1`), synchronized with `HoistedClusterEpistasisTable::effective_neff`.
    coupling_shrinkage: f32,
    active_cols: Vec<u16>,
    col_to_active: Vec<u16>,
    fields_zs: Vec<[f32; POTTS_NON_GAP_STATES]>,
    /// 21st-state (gap) zero-sum local field `h_i^ZS21(20)` for `AsymmetricPlmDca` (`len == K`),
    /// or empty for 20-state `ContactMfDca`.
    fields_gap_zs: Vec<f32>,
    storage: PottsCouplingStorage,
    frob_raw: Vec<f32>,
    frob_apc: Vec<f32>,
}

/// Closed per-active-site WT residue state distinguishing genuine alignment deletions (`Gap`,
/// Potts state `20`) from ambiguous non-canonical codes (`B, Z, J, U, O, X`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PottsWtSiteState {
    /// Canonical amino acid `0..20`.
    Canonical(u8),
    /// Genuine WT alignment gap (`wt_at_col[col] == None`, Potts state `20`).
    Gap,
    /// Ambiguous/non-canonical WT code (`Some(B|Z|J|U|O|X)`) excluded from coupling sums.
    Ambiguous,
}

/// Hoisted per-WT Potts Hamiltonian context enabling $O(1)$ single-mutant $\Delta H$ and
/// $O(d^2)$ / $O(d \cdot R)$ multi-mutant $\Delta H$ / $\Delta J$ evaluation (`INV-POTTS-BILINEAR-DELT-J-3`).
///
/// Enforces [`PottsModelCapability`]: contact-only `mfDCA` models construct a `ContactsOnly`
/// context that strictly abstains (`0.0`) on mutational $\Delta H(\sigma)$.
#[derive(Clone, Debug, PartialEq)]
pub struct HoistedPottsWtContext {
    capability: PottsModelCapability,
    /// Per-active-slot WT residue state (`Canonical(0..20)`, `Gap`, or `Ambiguous`).
    wt_state: Vec<PottsWtSiteState>,
    /// Precomputed single-mutant local-field shifts `h_u(a) - h_u(wt)` in `nats`.
    single_field_delta_nats: Vec<[f32; POTTS_NON_GAP_STATES]>,
    /// Precomputed single-mutant full-Potts Hamiltonian shifts `Delta H_single(u: wt -> a)` in `nats`.
    single_delta_h_nats: Vec<[f32; POTTS_NON_GAP_STATES]>,
}

/// Outcome of a bounded Potts direct-coupling solve enforcing the strict bijection
/// `model.is_some() <=> regime.is_solved()`.
#[derive(Clone, Debug, PartialEq)]
pub struct PottsSolveOutcome {
    pub regime: PottsSolverRegime,
    pub model: Option<PottsDirectCouplingModel>,
}

impl PottsSolveOutcome {
    #[inline]
    #[must_use]
    pub const fn abstained(regime: PottsSolverRegime) -> Self {
        Self {
            regime,
            model: None,
        }
    }

    #[inline]
    #[must_use]
    pub fn solved(model: PottsDirectCouplingModel) -> Self {
        Self {
            regime: model.regime,
            model: Some(model),
        }
    }
}

#[inline]
const fn upper_pair_index(u: usize, v: usize, k: usize) -> usize {
    u * k - (u * (u + 1)) / 2 + (v - u - 1)
}

#[inline]
const fn is_valid_potts_lambda(lambda: f32) -> bool {
    lambda.is_finite() && lambda >= MIN_POTTS_PSEUDOCOUNT_LAMBDA && lambda < 1.0
}

impl PottsDirectCouplingModel {
    /// Returns the solver regime (`PrimalCholesky`, `DualWoodbury`, or `AsymmetricPlmDca`).
    #[inline]
    #[must_use]
    pub const fn regime(&self) -> PottsSolverRegime {
        self.regime
    }

    /// Returns the closed statistical estimator kind (`ContactMfDca` vs `GenerativePlmDca`).
    #[inline]
    #[must_use]
    pub const fn estimator_kind(&self) -> PottsEstimatorKind {
        match self.regime {
            PottsSolverRegime::AsymmetricPlmDca => PottsEstimatorKind::GenerativePlmDca,
            PottsSolverRegime::PrimalCholesky
            | PottsSolverRegime::DualWoodbury
            | PottsSolverRegime::AbstainedLowNeff
            | PottsSolverRegime::AbstainedTooManyActiveCols
            | PottsSolverRegime::AbstainedSingular => PottsEstimatorKind::ContactMfDca,
        }
    }

    /// Returns the closed mutational scoring capability (`ContactsOnly` vs `GenerativeFitnessAndContacts`).
    #[inline]
    #[must_use]
    pub const fn capability(&self) -> PottsModelCapability {
        match self.estimator_kind() {
            PottsEstimatorKind::ContactMfDca => PottsModelCapability::ContactsOnly,
            PottsEstimatorKind::GenerativePlmDca => {
                PottsModelCapability::GenerativeFitnessAndContacts
            }
        }
    }

    /// Returns the 21st-state (gap) zero-sum local field `h_i^ZS21(20)` in `nats` for active slot `slot`
    /// (`0.0` for 20-state `ContactMfDca` or out-of-bounds slot).
    #[inline]
    #[must_use]
    pub fn field_gap_zs(&self, slot: usize) -> f32 {
        self.fields_gap_zs.get(slot).copied().unwrap_or(0.0)
    }

    /// Returns the pseudocount shrinkage weight $\lambda \in [0.01, 1.0)$.
    #[inline]
    #[must_use]
    pub const fn pseudocount_lambda(&self) -> f32 {
        self.pseudocount_lambda
    }

    /// Returns the empirical-Bayes pairwise coupling shrinkage weight
    /// `w_J(Neff) = Neff / (Neff + 200.0) in [0, 1)` (`INV-MSA-POOL-QUALITY-1`).
    #[inline]
    #[must_use]
    pub const fn coupling_shrinkage(&self) -> f32 {
        self.coupling_shrinkage
    }

    /// Synchronizes [`Self::coupling_shrinkage`] when the enclosing table's `effective_neff`
    /// changes (`INV-MSA-POOL-QUALITY-1`).
    #[inline]
    pub(super) fn set_coupling_shrinkage(&mut self, effective_neff: f32) {
        self.coupling_shrinkage = epistatic_neff_shrinkage_weight(effective_neff);
    }

    /// Returns the strictly ascending active centroid column indices (`2 <= len <= 256`).
    #[inline]
    #[must_use]
    pub fn active_cols(&self) -> &[u16] {
        &self.active_cols
    }

    /// Returns the zero-sum-gauge local fields (`h_i^ZS(a)`, in `nats`) for each active column `0..K`.
    #[inline]
    #[must_use]
    pub fn fields_zs(&self) -> &[[f32; POTTS_NON_GAP_STATES]] {
        &self.fields_zs
    }

    /// Returns the active slot index `0..K` for `col_idx`, or `None` if inactive ($O(1)$).
    #[inline]
    #[must_use]
    pub fn active_slot(&self, col_idx: usize) -> Option<usize> {
        let raw = *self.col_to_active.get(col_idx)?;
        (raw != u16::MAX).then_some(usize::from(raw))
    }

    /// Returns the symmetric zero-sum coupling $J_{ab}^{\text{ZS}}(\text{aa}_a, \text{aa}_b)$ in `nats`
    /// (`0.0` if inactive, diagonal, or non-canonical index `>= 20`).
    #[inline]
    #[must_use]
    pub fn coupling_entry(&self, col_a: usize, aa_a: usize, col_b: usize, aa_b: usize) -> f32 {
        if col_a == col_b || aa_a >= POTTS_NON_GAP_STATES || aa_b >= POTTS_NON_GAP_STATES {
            return 0.0;
        }
        let (Some(u), Some(v)) = (self.active_slot(col_a), self.active_slot(col_b)) else {
            return 0.0;
        };
        self.coupling_entry_by_slot(u, aa_a, v, aa_b)
    }

    /// Returns the symmetric 21-state zero-sum coupling $J_{ab}^{\text{ZS}}(\text{state}_a, \text{state}_b)$
    /// in `nats` where `0..20` are canonical AAs and `20` is gap (`0.0` if inactive, diagonal,
    /// out-of-range state `>= 21`, or gap state `20` on 20-state `ContactMfDca`).
    #[inline]
    #[must_use]
    pub fn coupling_entry_21(
        &self,
        col_a: usize,
        state_a: usize,
        col_b: usize,
        state_b: usize,
    ) -> f32 {
        if col_a == col_b || state_a >= POTTS_ALPHABET_Q || state_b >= POTTS_ALPHABET_Q {
            return 0.0;
        }
        let (Some(u), Some(v)) = (self.active_slot(col_a), self.active_slot(col_b)) else {
            return 0.0;
        };
        self.coupling_entry_21_by_slot(u, state_a, v, state_b)
    }

    #[inline]
    fn coupling_entry_21_by_slot(&self, u: usize, state_a: usize, v: usize, state_b: usize) -> f32 {
        if state_a < POTTS_NON_GAP_STATES && state_b < POTTS_NON_GAP_STATES {
            return self.coupling_entry_by_slot(u, state_a, v, state_b);
        }
        match &self.storage {
            PottsCouplingStorage::CompactUpperCsr {
                state_to_class,
                col_classes,
                pair_offsets,
                data,
            } => {
                let k = self.active_cols.len();
                let (lo, hi, s_lo, s_hi) = if u < v {
                    (u, v, state_a, state_b)
                } else {
                    (v, u, state_b, state_a)
                };
                let c_lo = usize::from(state_to_class[lo * POTTS_ALPHABET_Q + s_lo]);
                let c_hi = usize::from(state_to_class[hi * POTTS_ALPHABET_Q + s_hi]);
                let n_hi = usize::from(col_classes[hi]);
                let base = pair_offsets[upper_pair_index(lo, hi, k)] as usize;
                data.get(base + c_lo * n_hi + c_hi).copied().unwrap_or(0.0)
            }
            PottsCouplingStorage::DenseUpper(_) | PottsCouplingStorage::FactoredWoodbury { .. } => {
                0.0
            }
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Finite zero-sum Potts coupling entry fits cleanly in f32"
    )]
    fn coupling_entry_by_slot(&self, u: usize, aa_a: usize, v: usize, aa_b: usize) -> f32 {
        match &self.storage {
            PottsCouplingStorage::DenseUpper(slab) => {
                let k = self.active_cols.len();
                let (lo, hi, a_lo, a_hi) = if u < v {
                    (u, v, aa_a, aa_b)
                } else {
                    (v, u, aa_b, aa_a)
                };
                let base = upper_pair_index(lo, hi, k) * POTTS_BLOCK_LEN;
                slab.get(base + a_lo * POTTS_NON_GAP_STATES + a_hi)
                    .copied()
                    .unwrap_or(0.0)
            }
            PottsCouplingStorage::FactoredWoodbury {
                r_dim,
                r_stride,
                state_to_row,
                yt_zs,
            } => {
                let row_a = state_to_row[u * POTTS_NON_GAP_STATES + aa_a] as usize;
                let row_b = state_to_row[v * POTTS_NON_GAP_STATES + aa_b] as usize;
                let sa = &yt_zs[row_a * *r_stride..row_a * *r_stride + *r_dim];
                let sb = &yt_zs[row_b * *r_stride..row_b * *r_stride + *r_dim];
                let val = dot_f32_as_f64(sa, sb) as f32;
                if val.is_finite() { val } else { 0.0 }
            }
            PottsCouplingStorage::CompactUpperCsr {
                state_to_class,
                col_classes,
                pair_offsets,
                data,
            } => {
                let k = self.active_cols.len();
                let (lo, hi, a_lo, a_hi) = if u < v {
                    (u, v, aa_a, aa_b)
                } else {
                    (v, u, aa_b, aa_a)
                };
                let c_lo = usize::from(state_to_class[lo * POTTS_ALPHABET_Q + a_lo]);
                let c_hi = usize::from(state_to_class[hi * POTTS_ALPHABET_Q + a_hi]);
                let n_hi = usize::from(col_classes[hi]);
                let base = pair_offsets[upper_pair_index(lo, hi, k)] as usize;
                data.get(base + c_lo * n_hi + c_hi).copied().unwrap_or(0.0)
            }
        }
    }

    /// Returns the raw Frobenius norm $F_{ab}$ for active pair `(col_a, col_b)` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn frob_raw_for_pair(&self, col_a: usize, col_b: usize) -> Option<f32> {
        if col_a == col_b {
            return None;
        }
        let u = self.active_slot(col_a)?;
        let v = self.active_slot(col_b)?;
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        self.frob_raw
            .get(upper_pair_index(lo, hi, self.active_cols.len()))
            .copied()
    }

    /// Returns the Dunn APC-corrected Frobenius norm $F_{ab}^{\text{APC}}$ for `(col_a, col_b)` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn frob_apc_for_pair(&self, col_a: usize, col_b: usize) -> Option<f32> {
        if col_a == col_b {
            return None;
        }
        let u = self.active_slot(col_a)?;
        let v = self.active_slot(col_b)?;
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        self.frob_apc
            .get(upper_pair_index(lo, hi, self.active_cols.len()))
            .copied()
    }

    /// Evaluates the exact gauge-invariant double-mutant cycle epistatic interaction energy in `nats`:
    /// `Delta J(a, b) = J(m_a, m_b) - J(w_a, m_b) - J(m_a, w_b) + J(w_a, w_b)` (`INV-POTTS-MFDCA-5`).
    ///
    /// Returns `0.0` identically when `col_a == col_b`, `wt_a == mut_a`, `wt_b == mut_b`,
    /// either column is inactive, or any residue is non-canonical (`B, Z, J, U, O, X`).
    #[inline]
    #[must_use]
    pub fn double_mutant_cycle_delta_j(
        &self,
        col_a: usize,
        wt_a: Residue,
        mut_a: Residue,
        col_b: usize,
        wt_b: Residue,
        mut_b: Residue,
    ) -> f32 {
        if col_a == col_b || wt_a == mut_a || wt_b == mut_b {
            return 0.0;
        }
        let (Some(wa), Some(ma), Some(wb), Some(mb)) = (
            canonical_aa_index(wt_a),
            canonical_aa_index(mut_a),
            canonical_aa_index(wt_b),
            canonical_aa_index(mut_b),
        ) else {
            return 0.0;
        };
        let (Some(u), Some(v)) = (self.active_slot(col_a), self.active_slot(col_b)) else {
            return 0.0;
        };
        self.double_mutant_cycle_delta_j_slots(u, wa, ma, v, wb, mb)
    }

    /// Evaluates [`Self::double_mutant_cycle_delta_j`] explicitly converted to `bits` (`* log2(e)`).
    #[inline]
    #[must_use]
    pub fn double_mutant_cycle_delta_j_bits(
        &self,
        col_a: usize,
        wt_a: Residue,
        mut_a: Residue,
        col_b: usize,
        wt_b: Residue,
        mut_b: Residue,
    ) -> f32 {
        self.double_mutant_cycle_delta_j(col_a, wt_a, mut_a, col_b, wt_b, mut_b)
            * core::f32::consts::LOG2_E
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Double-mutant cycle Potts interaction energy fits cleanly in f32"
    )]
    fn double_mutant_cycle_delta_j_slots(
        &self,
        u: usize,
        wa: usize,
        ma: usize,
        v: usize,
        wb: usize,
        mb: usize,
    ) -> f32 {
        match &self.storage {
            PottsCouplingStorage::DenseUpper(slab) => {
                let k = self.active_cols.len();
                let (lo, hi, w_lo, m_lo, w_hi, m_hi) = if u < v {
                    (u, v, wa, ma, wb, mb)
                } else {
                    (v, u, wb, mb, wa, ma)
                };
                let base = upper_pair_index(lo, hi, k) * POTTS_BLOCK_LEN;
                let block = &slab[base..base + POTTS_BLOCK_LEN];
                let j_mm = f64::from(block[m_lo * POTTS_NON_GAP_STATES + m_hi]);
                let j_wm = f64::from(block[w_lo * POTTS_NON_GAP_STATES + m_hi]);
                let j_mw = f64::from(block[m_lo * POTTS_NON_GAP_STATES + w_hi]);
                let j_ww = f64::from(block[w_lo * POTTS_NON_GAP_STATES + w_hi]);
                let delta = ((j_mm - j_wm) - (j_mw - j_ww)) as f32;
                if delta.is_finite() { delta } else { 0.0 }
            }
            PottsCouplingStorage::FactoredWoodbury {
                r_dim,
                r_stride,
                state_to_row,
                yt_zs,
            } => {
                let rm_a = state_to_row[u * POTTS_NON_GAP_STATES + ma] as usize;
                let rw_a = state_to_row[u * POTTS_NON_GAP_STATES + wa] as usize;
                let rm_b = state_to_row[v * POTTS_NON_GAP_STATES + mb] as usize;
                let rw_b = state_to_row[v * POTTS_NON_GAP_STATES + wb] as usize;
                if rm_a == rw_a || rm_b == rw_b {
                    return 0.0;
                }
                let ma_row = &yt_zs[rm_a * *r_stride..rm_a * *r_stride + *r_dim];
                let wa_row = &yt_zs[rw_a * *r_stride..rw_a * *r_stride + *r_dim];
                let mb_row = &yt_zs[rm_b * *r_stride..rm_b * *r_stride + *r_dim];
                let wb_row = &yt_zs[rw_b * *r_stride..rw_b * *r_stride + *r_dim];
                let mut acc = 0.0f64;
                for r in 0..*r_dim {
                    let da = f64::from(ma_row[r]) - f64::from(wa_row[r]);
                    let db = f64::from(mb_row[r]) - f64::from(wb_row[r]);
                    acc += da * db;
                }
                let delta = acc as f32;
                if delta.is_finite() { delta } else { 0.0 }
            }
            PottsCouplingStorage::CompactUpperCsr { .. } => {
                let j_mm = f64::from(self.coupling_entry_by_slot(u, ma, v, mb));
                let j_wm = f64::from(self.coupling_entry_by_slot(u, wa, v, mb));
                let j_mw = f64::from(self.coupling_entry_by_slot(u, ma, v, wb));
                let j_ww = f64::from(self.coupling_entry_by_slot(u, wa, v, wb));
                let delta = ((j_mm - j_wm) - (j_mw - j_ww)) as f32;
                if delta.is_finite() { delta } else { 0.0 }
            }
        }
    }

    /// Evaluates the sum of pairwise double-mutant cycle epistatic energies $\sum_{p < q} \Delta J_{p, q}$
    /// (in `nats`) across a reference-relative mutation list `[(col_idx, ref_aa, mut_aa)]` in
    /// $O(d \cdot R)$ on `FactoredWoodbury` and $O(d^2)$ on `DenseUpper` (`INV-POTTS-BILINEAR-DELT-J-3`).
    /// Strictly `0.0` for `k <= 1` mutations.
    #[must_use]
    pub fn multi_mutant_delta_j(&self, mutations: &[(usize, Residue, Residue)]) -> f32 {
        if mutations.len() < 2 {
            return 0.0;
        }
        let mut active_muts: [(usize, usize, usize); MAX_POTTS_ACTIVE_COLS] =
            [(0, 0, 0); MAX_POTTS_ACTIVE_COLS];
        let n_active = self.collect_active_mutations(mutations, &mut active_muts);
        if n_active < 2 {
            return 0.0;
        }
        self.multi_mutant_delta_j_from_slots(&active_muts[..n_active])
    }

    /// Evaluates [`Self::multi_mutant_delta_j`] explicitly converted to `bits` (`* log2(e)`).
    #[inline]
    #[must_use]
    pub fn multi_mutant_delta_j_bits(&self, mutations: &[(usize, Residue, Residue)]) -> f32 {
        self.multi_mutant_delta_j(mutations) * core::f32::consts::LOG2_E
    }

    /// Evaluates [`Self::multi_mutant_delta_j_bits`] attenuated by the smooth empirical-Bayes
    /// depth-shrinkage weight `w_J(Neff) = Neff / (Neff + 200.0)` (`INV-MSA-POOL-QUALITY-1`).
    #[inline]
    #[must_use]
    pub fn shrunk_multi_mutant_delta_j_bits(&self, mutations: &[(usize, Residue, Residue)]) -> f32 {
        let val = self.multi_mutant_delta_j_bits(mutations) * self.coupling_shrinkage;
        if val.is_finite() { val } else { 0.0 }
    }

    fn collect_active_mutations(
        &self,
        mutations: &[(usize, Residue, Residue)],
        out: &mut [(usize, usize, usize); MAX_POTTS_ACTIVE_COLS],
    ) -> usize {
        let mut n_active = 0usize;
        for &(col_idx, ref_aa, mut_aa) in mutations {
            if ref_aa == mut_aa {
                continue;
            }
            let (Some(slot), Some(r_idx), Some(m_idx)) = (
                self.active_slot(col_idx),
                canonical_aa_index(ref_aa),
                canonical_aa_index(mut_aa),
            ) else {
                continue;
            };
            if let Some(existing) = out[..n_active].iter_mut().find(|x| x.0 == slot) {
                existing.2 = m_idx;
            } else if n_active < MAX_POTTS_ACTIVE_COLS {
                out[n_active] = (slot, r_idx, m_idx);
                n_active += 1;
            }
        }
        n_active
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Accumulated pairwise Potts double-mutant cycle energy fits cleanly in f32"
    )]
    fn multi_mutant_delta_j_factored(
        &self,
        active_muts: &[(usize, usize, usize)],
        r_dim: usize,
        r_stride: usize,
        state_to_row: &[u32],
        yt_zs: &[f32],
    ) -> f32 {
        if active_muts.len() == 2 {
            let (u0, w0, m0) = active_muts[0];
            let (u1, w1, m1) = active_muts[1];
            if u0 == u1 || w0 == m0 || w1 == m1 {
                return 0.0;
            }
            return self.double_mutant_cycle_delta_j_slots(u0, w0, m0, u1, w1, m1);
        }
        // Exact O(d * R) bilinear identity with zero heap allocation on the hot path
        // (`r_dim <= 1025`) and exact heap fallback when `r_dim > 1025` (zero truncation):
        // sum_{p < q} <delta_p, delta_q> = 0.5 * (||sum_p delta_p||^2 - sum_p ||delta_p||^2).
        let mut stack_buf = [0.0f64; MAX_EPISTASIS_SAMPLED_ROWS + 1];
        let mut heap_buf = Vec::new();
        let sum_delta: &mut [f64] = if r_dim <= stack_buf.len() {
            &mut stack_buf[..r_dim]
        } else {
            heap_buf.resize(r_dim, 0.0);
            &mut heap_buf
        };
        let mut sum_norm_sq = 0.0f64;
        for &(slot, wa, ma) in active_muts {
            if wa == ma {
                continue;
            }
            let rm = state_to_row[slot * POTTS_NON_GAP_STATES + ma] as usize;
            let rw = state_to_row[slot * POTTS_NON_GAP_STATES + wa] as usize;
            if rm == rw {
                continue;
            }
            let m_row = &yt_zs[rm * r_stride..rm * r_stride + r_dim];
            let w_row = &yt_zs[rw * r_stride..rw * r_stride + r_dim];
            for ((dst, &m_val), &w_val) in sum_delta.iter_mut().zip(m_row.iter()).zip(w_row.iter())
            {
                let d = f64::from(m_val) - f64::from(w_val);
                *dst += d;
                sum_norm_sq += d * d;
            }
        }
        let total_norm_sq = dot_f64(sum_delta, sum_delta);
        let out = (0.5 * (total_norm_sq - sum_norm_sq)) as f32;
        if out.is_finite() { out } else { 0.0 }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Accumulated pairwise Potts double-mutant cycle energy fits cleanly in f32"
    )]
    fn multi_mutant_delta_j_from_slots(&self, active_muts: &[(usize, usize, usize)]) -> f32 {
        let valid_count = active_muts.iter().filter(|&&(.., wa, ma)| wa != ma).count();
        if valid_count < 2 {
            return 0.0;
        }
        match &self.storage {
            PottsCouplingStorage::FactoredWoodbury {
                r_dim,
                r_stride,
                state_to_row,
                yt_zs,
            } => self.multi_mutant_delta_j_factored(
                active_muts,
                *r_dim,
                *r_stride,
                state_to_row,
                yt_zs,
            ),
            PottsCouplingStorage::DenseUpper(_) | PottsCouplingStorage::CompactUpperCsr { .. } => {
                let mut total = 0.0f64;
                for (p, &(slot_a, wa, ma)) in active_muts.iter().enumerate() {
                    if wa == ma {
                        continue;
                    }
                    for &(slot_b, wb, mb) in &active_muts[(p + 1)..] {
                        if wb == mb || slot_a == slot_b {
                            continue;
                        }
                        let j_mm = f64::from(self.coupling_entry_by_slot(slot_a, ma, slot_b, mb));
                        let j_wm = f64::from(self.coupling_entry_by_slot(slot_a, wa, slot_b, mb));
                        let j_mw = f64::from(self.coupling_entry_by_slot(slot_a, ma, slot_b, wb));
                        let j_ww = f64::from(self.coupling_entry_by_slot(slot_a, wa, slot_b, wb));
                        total += (j_mm - j_wm) - (j_mw - j_ww);
                    }
                }
                let out = total as f32;
                if out.is_finite() { out } else { 0.0 }
            }
        }
    }

    /// Prepares a hoisted WT Potts Hamiltonian context for `O(1)` single-mutant $\Delta H$ and
    /// `O(d^2)` / `O(d * R)` multi-mutant $\Delta H$ evaluation (`INV-POTTS-BILINEAR-DELT-J-3`).
    ///
    /// Strictly enforces [`PottsModelCapability`]: contact-only `mfDCA` models return a
    /// `ContactsOnly` context whose mutational $\Delta H$ abstains (`0.0`). For 21-state
    /// `AsymmetricPlmDca`, genuine WT deletions (`wt_at_col[col] == None`) are mapped to Potts
    /// gap state `20` in background coupling sums to preserve exact 21-state zero-sum gauge
    /// invariance, while ambiguous codes (`B, Z, J, U, O, X`) are excluded.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Canonical AA indices < 20 fit in u8"
    )]
    pub fn prepare_wt_context(&self, wt_at_col: &[Option<Residue>]) -> HoistedPottsWtContext {
        let capability = self.capability();
        let wt_state: Vec<PottsWtSiteState> = self
            .active_cols
            .iter()
            .map(
                |&col_u16| match wt_at_col.get(usize::from(col_u16)).copied().flatten() {
                    None => PottsWtSiteState::Gap,
                    Some(res) => match canonical_aa_index(res) {
                        Some(a) => PottsWtSiteState::Canonical(a as u8),
                        None => PottsWtSiteState::Ambiguous,
                    },
                },
            )
            .collect();
        let (single_field_delta_nats, single_delta_h_nats) = match capability {
            PottsModelCapability::ContactsOnly => (
                vec![[0.0f32; POTTS_NON_GAP_STATES]; self.active_cols.len()],
                vec![[0.0f32; POTTS_NON_GAP_STATES]; self.active_cols.len()],
            ),
            PottsModelCapability::GenerativeFitnessAndContacts => {
                self.build_wt_single_delta_h_21(&wt_state)
            }
        };
        HoistedPottsWtContext {
            capability,
            wt_state,
            single_field_delta_nats,
            single_delta_h_nats,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Finite single-mutant Potts Hamiltonian shifts fit cleanly in f32"
    )]
    fn build_wt_single_delta_h_21(
        &self,
        wt_state: &[PottsWtSiteState],
    ) -> (
        Vec<[f32; POTTS_NON_GAP_STATES]>,
        Vec<[f32; POTTS_NON_GAP_STATES]>,
    ) {
        let k = self.active_cols.len();
        let mut field_out = vec![[0.0f32; POTTS_NON_GAP_STATES]; k];
        let mut out = vec![[0.0f32; POTTS_NON_GAP_STATES]; k];
        for (u, &su) in wt_state.iter().enumerate() {
            let PottsWtSiteState::Canonical(wu_u8) = su else {
                continue;
            };
            let wu = usize::from(wu_u8);
            let h_wt = f64::from(self.fields_zs[u][wu]);
            for a in 0..POTTS_NON_GAP_STATES {
                if a == wu {
                    continue;
                }
                let dh_field = f64::from(self.fields_zs[u][a]) - h_wt;
                let mut dh = dh_field;
                for (v, &sv) in wt_state.iter().enumerate() {
                    if v == u {
                        continue;
                    }
                    let bg_state = match sv {
                        PottsWtSiteState::Canonical(wv) => usize::from(wv),
                        PottsWtSiteState::Gap => POTTS_NON_GAP_STATES,
                        PottsWtSiteState::Ambiguous => continue,
                    };
                    dh += f64::from(self.coupling_entry_21_by_slot(u, a, v, bg_state))
                        - f64::from(self.coupling_entry_21_by_slot(u, wu, v, bg_state));
                }
                let dh_field_f32 = dh_field as f32;
                let dh_f32 = dh as f32;
                if dh_field_f32.is_finite() {
                    field_out[u][a] = dh_field_f32;
                }
                if dh_f32.is_finite() {
                    out[u][a] = dh_f32;
                }
            }
        }
        (field_out, out)
    }

    /// Returns the top direct-coupling pairs satisfying `|col_j - col_i| >= min_seq_sep`, ranked
    /// strictly descending by `frob_apc`, breaking ties by descending `frob_raw`, then ascending `(col_i, col_j)`.
    #[must_use]
    pub fn top_direct_couplings(
        &self,
        min_seq_sep: usize,
        top_k: usize,
    ) -> Vec<PottsDirectCouplingPair> {
        let k = self.active_cols.len();
        if k < 2 || top_k == 0 {
            return Vec::new();
        }
        let mut pairs = Vec::with_capacity((k * (k - 1)) / 2);
        for u in 0..k {
            let col_u = self.active_cols[u];
            let Some(c_i) = CentroidCol0::new(col_u) else {
                continue;
            };
            for v in (u + 1)..k {
                let col_v = self.active_cols[v];
                if usize::from(col_v).saturating_sub(usize::from(col_u)) < min_seq_sep {
                    continue;
                }
                let Some(c_j) = CentroidCol0::new(col_v) else {
                    continue;
                };
                let idx = upper_pair_index(u, v, k);
                let frob_raw = self.frob_raw[idx];
                let frob_apc = self.frob_apc[idx];
                if frob_raw.is_finite() && frob_apc.is_finite() {
                    pairs.push(PottsDirectCouplingPair {
                        col_i: c_i,
                        col_j: c_j,
                        frob_raw,
                        frob_apc,
                    });
                }
            }
        }
        pairs.sort_unstable_by(|a, b| {
            b.frob_apc
                .total_cmp(&a.frob_apc)
                .then_with(|| b.frob_raw.total_cmp(&a.frob_raw))
                .then_with(|| a.col_i.cmp(&b.col_i))
                .then_with(|| a.col_j.cmp(&b.col_j))
        });
        pairs.truncate(top_k);
        pairs
    }
}

impl HoistedPottsWtContext {
    /// Returns the closed mutational scoring capability of this hoisted WT context.
    #[inline]
    #[must_use]
    pub const fn capability(&self) -> PottsModelCapability {
        self.capability
    }

    /// Returns the hoisted single-mutant Potts Hamiltonian shift $\Delta H_{\text{single}}(col: w \to m)$
    /// in `nats` (`0.0` if `ContactsOnly`, `col` is inactive, WT is gap/non-canonical, or `mut_aa == wt`).
    #[inline]
    #[must_use]
    pub fn single_delta_h_nats(
        &self,
        model: &PottsDirectCouplingModel,
        col_idx: usize,
        mut_aa: Residue,
    ) -> f32 {
        if self.capability != PottsModelCapability::GenerativeFitnessAndContacts {
            return 0.0;
        }
        let (Some(slot), Some(m_idx)) = (model.active_slot(col_idx), canonical_aa_index(mut_aa))
        else {
            return 0.0;
        };
        let Some(PottsWtSiteState::Canonical(wt_u8)) = self.wt_state.get(slot).copied() else {
            return 0.0;
        };
        if usize::from(wt_u8) == m_idx {
            0.0
        } else {
            self.single_delta_h_nats[slot][m_idx]
        }
    }

    fn collect_wt_active_mutations(
        &self,
        model: &PottsDirectCouplingModel,
        col_mutations: &[(usize, Residue, Residue)],
        out: &mut [(usize, usize, usize); MAX_POTTS_ACTIVE_COLS],
    ) -> usize {
        let mut n_active = 0usize;
        for &(col_idx, _ref_aa, mut_aa) in col_mutations {
            let (Some(slot), Some(m_idx)) =
                (model.active_slot(col_idx), canonical_aa_index(mut_aa))
            else {
                continue;
            };
            let Some(PottsWtSiteState::Canonical(wt_u8)) = self.wt_state.get(slot).copied() else {
                continue;
            };
            let w_idx = usize::from(wt_u8);
            if let Some(existing) = out[..n_active].iter_mut().find(|x| x.0 == slot) {
                existing.2 = m_idx;
            } else if n_active < MAX_POTTS_ACTIVE_COLS {
                out[n_active] = (slot, w_idx, m_idx);
                n_active += 1;
            }
        }
        n_active
    }

    /// Evaluates full Potts Hamiltonian shift $\Delta H(\sigma_{\text{mut}}) - H(\sigma_{\text{wt}})$
    /// in `nats` across centroid-column mutations `[(col_idx, wt_aa, mut_aa)]` in $O(1)$ for single
    /// mutants and $O(d^2)$ for multi-mutants (`INV-POTTS-BILINEAR-DELT-J-3`).
    /// Strictly abstains (`0.0`) on `ContactsOnly` (`ContactMfDca`) models.
    #[must_use]
    pub fn delta_h_nats_from_col_mutations(
        &self,
        model: &PottsDirectCouplingModel,
        col_mutations: &[(usize, Residue, Residue)],
    ) -> f32 {
        if self.capability != PottsModelCapability::GenerativeFitnessAndContacts
            || col_mutations.is_empty()
        {
            return 0.0;
        }
        let mut active_muts: [(usize, usize, usize); MAX_POTTS_ACTIVE_COLS] =
            [(0, 0, 0); MAX_POTTS_ACTIVE_COLS];
        let n_active = self.collect_wt_active_mutations(model, col_mutations, &mut active_muts);
        let mut sum_single = 0.0f32;
        for &(slot, w_idx, m_idx) in &active_muts[..n_active] {
            if w_idx != m_idx {
                sum_single += self.single_delta_h_nats[slot][m_idx];
            }
        }
        let pair_delta = if n_active >= 2 {
            model.multi_mutant_delta_j_from_slots(&active_muts[..n_active])
        } else {
            0.0
        };
        let total = sum_single + pair_delta;
        if total.is_finite() { total } else { 0.0 }
    }

    /// Evaluates [`Self::delta_h_nats_from_col_mutations`] explicitly converted to `bits` (`* log2(e)`).
    #[inline]
    #[must_use]
    pub fn delta_h_bits_from_col_mutations(
        &self,
        model: &PottsDirectCouplingModel,
        col_mutations: &[(usize, Residue, Residue)],
    ) -> f32 {
        self.delta_h_nats_from_col_mutations(model, col_mutations) * core::f32::consts::LOG2_E
    }

    /// Evaluates empirical-Bayes coupling-shrunk Potts Hamiltonian shift
    /// `H_s(mut) - H_s(wt)` in `nats` where
    /// `H_s(sigma) = sum_i h_i^ZS21(sigma_i) + w_J(Neff) * sum_{i < j} J_ij^ZS21(sigma_i, sigma_j)`
    /// (`INV-MSA-POOL-QUALITY-1`). Strictly abstains (`0.0`) on `ContactsOnly` models.
    #[must_use]
    pub fn shrunk_delta_h_nats_from_col_mutations(
        &self,
        model: &PottsDirectCouplingModel,
        col_mutations: &[(usize, Residue, Residue)],
    ) -> f32 {
        if self.capability != PottsModelCapability::GenerativeFitnessAndContacts
            || col_mutations.is_empty()
        {
            return 0.0;
        }
        let mut active_muts: [(usize, usize, usize); MAX_POTTS_ACTIVE_COLS] =
            [(0, 0, 0); MAX_POTTS_ACTIVE_COLS];
        let n_active = self.collect_wt_active_mutations(model, col_mutations, &mut active_muts);
        let w_j = model.coupling_shrinkage();
        let mut sum_single = 0.0f32;
        for &(slot, w_idx, m_idx) in &active_muts[..n_active] {
            if w_idx != m_idx {
                let dh_field = self.single_field_delta_nats[slot][m_idx];
                let dh_coupling = self.single_delta_h_nats[slot][m_idx] - dh_field;
                sum_single += dh_field + w_j * dh_coupling;
            }
        }
        let pair_delta = if n_active >= 2 {
            w_j * model.multi_mutant_delta_j_from_slots(&active_muts[..n_active])
        } else {
            0.0
        };
        let total = sum_single + pair_delta;
        if total.is_finite() { total } else { 0.0 }
    }

    /// Evaluates [`Self::shrunk_delta_h_nats_from_col_mutations`] explicitly converted to `bits` (`* log2(e)`).
    #[inline]
    #[must_use]
    pub fn shrunk_delta_h_bits_from_col_mutations(
        &self,
        model: &PottsDirectCouplingModel,
        col_mutations: &[(usize, Residue, Residue)],
    ) -> f32 {
        self.shrunk_delta_h_nats_from_col_mutations(model, col_mutations)
            * core::f32::consts::LOG2_E
    }
}

/// Returns the valid-row bitmask over word `word_idx` for `sampled_rows` (`<= 1024`).
#[inline]
const fn valid_row_word_mask(word_idx: usize, sampled_rows: usize) -> u64 {
    let row_base = word_idx << 6;
    if row_base >= sampled_rows {
        0
    } else {
        let rem = sampled_rows - row_base;
        if rem >= 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        }
    }
}

/// Eager $O(K)$ (`K <= 64`, `< 2 µs`) active-column bitmask validation shared by `PVEP` v4
/// `decode_wire_bytes` and `encode_wire_bytes`.
///
/// Enforces:
/// 1. `2 <= active_cols.len() <= MAX_POTTS_ACTIVE_COLS`, strictly ascending, `< col_residue_masks.len()`.
/// 2. Pairwise disjointness across the 20 canonical AA bitmasks (`0..20`) within row bits `0..sampled_rows`
///    for every column in `active_cols` (preventing multi-AA overwrite collisions during unpack).
/// 3. At least `2` columns in `active_cols` are polymorphic (`>= 2` non-empty canonical AA slots within
///    row bits `0..sampled_rows`), guaranteeing $M_{\text{unique}} \ge 2$ and positive active-column Ekeberg weight.
pub fn validate_active_cols_bitmask_support(
    col_residue_masks: &[[SampledRowBitmask; 21]],
    sampled_rows: usize,
    active_cols: &[u16],
) -> Result<(), &'static str> {
    let c_len = col_residue_masks.len();
    let n_rows = sampled_rows.min(MAX_EPISTASIS_SAMPLED_ROWS);
    if n_rows < 2 || c_len < MIN_POTTS_ACTIVE_COLS {
        return Err("Potts active-column support requires c_len >= 2 and sampled_rows >= 2");
    }
    if active_cols.len() < MIN_POTTS_ACTIVE_COLS || active_cols.len() > MAX_POTTS_ACTIVE_COLS {
        return Err("Potts active_cols count out of bounds (2..=256)");
    }
    let words_needed = n_rows.div_ceil(64);
    let mut prev: Option<u16> = None;
    let mut poly_cols = 0usize;
    for &col_u16 in active_cols {
        if prev.is_some_and(|p| col_u16 <= p) {
            return Err("Potts active_cols must be strictly ascending");
        }
        prev = Some(col_u16);
        let col = usize::from(col_u16);
        let Some(masks) = col_residue_masks.get(col) else {
            return Err("Potts active_cols index out of bounds");
        };
        let mut seen = [0u64; super::SAMPLED_ROW_BITMASK_WORDS];
        let mut non_empty_aa = 0usize;
        for aa_mask in &masks[..POTTS_NON_GAP_STATES] {
            let mut has_bit = false;
            for (w_idx, seen_word) in seen.iter_mut().enumerate().take(words_needed) {
                let masked = aa_mask.0[w_idx] & valid_row_word_mask(w_idx, n_rows);
                if (*seen_word & masked) != 0 {
                    return Err("Potts active column has overlapping canonical AA row bitmasks");
                }
                if masked != 0 {
                    has_bit = true;
                    *seen_word |= masked;
                }
            }
            if has_bit {
                non_empty_aa += 1;
            }
        }
        if non_empty_aa >= 2 {
            poly_cols += 1;
        }
    }
    if poly_cols < MIN_POTTS_ACTIVE_COLS {
        return Err("Potts active_cols requires at least 2 polymorphic columns in 0..sampled_rows");
    }
    Ok(())
}

/// Selects up to `max_active_cols.min(MAX_POTTS_ACTIVE_COLS)` polymorphic columns satisfying
/// canonical `>= 50%` non-gap occupancy (`2 * n_non_gap >= n_rows`, `>= 2` canonical AA states)
/// within `scope` from `col_residue_masks`, returned sorted ascending by column index
/// (`INV-POTTS-OCC50-SCOPE-4`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Sampled row counts <= 1024 fit losslessly in f32 and active column indices are filtered to < u16::MAX"
)]
pub fn select_potts_active_columns_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
    sampled_rows: usize,
    max_active_cols: usize,
    scope: PottsColumnScope,
) -> Vec<u16> {
    let n_rows = sampled_rows.min(MAX_EPISTASIS_SAMPLED_ROWS);
    let cap = max_active_cols.min(MAX_POTTS_ACTIVE_COLS);
    let Some((col_lo, col_hi)) = scope.col_range(col_residue_masks.len()) else {
        return Vec::new();
    };
    if col_hi.saturating_sub(col_lo) < MIN_POTTS_ACTIVE_COLS
        || n_rows < 2
        || cap < MIN_POTTS_ACTIVE_COLS
    {
        return Vec::new();
    }
    let words_needed = n_rows.div_ceil(64);
    let inv_rows = 1.0 / (n_rows as f32);
    let mut scored: Vec<(u16, f32)> = Vec::new();

    for (col_idx, masks) in col_residue_masks
        .iter()
        .enumerate()
        .take(col_hi)
        .skip(col_lo)
    {
        let mut n_non_gap = 0u32;
        for w_idx in 0..words_needed {
            let valid = valid_row_word_mask(w_idx, n_rows);
            n_non_gap += (masks[NON_GAP_BITMASK_SLOT].0[w_idx] & valid).count_ones();
        }
        // Exact integer occupancy >= 0.50 check (`2 * n_non_gap >= n_rows`) avoiding f32 rounding drift.
        if n_non_gap < 2 || (n_non_gap as usize).saturating_mul(2) < n_rows {
            continue;
        }
        let occ = (n_non_gap as f32) * inv_rows;
        let inv_ng = 1.0 / (n_non_gap as f32);
        let mut active_states = 0usize;
        let mut entropy = 0.0f32;
        for aa_mask in &masks[..POTTS_NON_GAP_STATES] {
            let mut c = 0u32;
            for w_idx in 0..words_needed {
                c += (aa_mask.0[w_idx] & valid_row_word_mask(w_idx, n_rows)).count_ones();
            }
            if c > 0 {
                active_states += 1;
                let p = (c as f32) * inv_ng;
                entropy -= p * p.log2();
            }
        }
        if active_states >= 2 {
            // Rank by Schneider & Stephens (1990) column information content (`occ * (log2(20) - H)`):
            // retains high-occupancy conserved & co-evolving structured core sites inside K <= 256
            // so any excluded columns beyond 256 are low-occupancy hyper-variable loops where
            // Delta H == 0.0 is biologically neutral (preventing conserved-vs-variable inversion).
            let info_bits = (occ * (4.321_928_f32 - entropy).max(0.0)).max(0.0);
            scored.push((col_idx as u16, info_bits));
        }
    }
    if scored.len() > cap {
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(cap);
    }
    scored.sort_unstable_by_key(|&(col, _)| col);
    scored.into_iter().map(|(col, _)| col).collect()
}

/// Selects up to `max_active_cols.min(MAX_POTTS_ACTIVE_COLS)` polymorphic columns satisfying
/// canonical `>= 50%` non-gap occupancy (`2 * n_non_gap >= n_rows`, `>= 2` canonical AA states)
/// within `scope` from a row-major `n_rows × c_len` flat MSA, returned sorted ascending by column
/// index (`INV-POTTS-OCC50-SCOPE-4`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Sampled row counts <= 1024 fit losslessly in f32 and active column indices are filtered to < u16::MAX"
)]
pub fn select_potts_active_columns_from_flat_msa(
    flat_msa: &[u8],
    n_rows: usize,
    c_len: usize,
    max_active_cols: usize,
    scope: PottsColumnScope,
) -> Vec<u16> {
    let cap = max_active_cols.min(MAX_POTTS_ACTIVE_COLS);
    let Some((col_lo, col_hi)) = scope.col_range(c_len) else {
        return Vec::new();
    };
    let span_len = col_hi.saturating_sub(col_lo);
    if span_len < MIN_POTTS_ACTIVE_COLS
        || n_rows < 2
        || cap < MIN_POTTS_ACTIVE_COLS
        || n_rows.checked_mul(c_len) != Some(flat_msa.len())
    {
        return Vec::new();
    }
    let mut counts = vec![[0u32; POTTS_NON_GAP_STATES]; span_len];
    let mut non_gaps = vec![0u32; span_len];
    for r in 0..n_rows {
        let row = &flat_msa[r * c_len + col_lo..r * c_len + col_hi];
        for (rel, &b) in row.iter().enumerate() {
            if b < FLAT_MSA_GAP_BYTE {
                counts[rel][usize::from(b)] += 1;
                non_gaps[rel] += 1;
            }
        }
    }
    let inv_rows = 1.0 / (n_rows as f32);
    let mut scored: Vec<(u16, f32)> = Vec::new();
    for rel in 0..span_len {
        let ng = non_gaps[rel];
        if ng < 2 || (ng as usize).saturating_mul(2) < n_rows {
            continue;
        }
        let occ = (ng as f32) * inv_rows;
        let inv_ng = 1.0 / (ng as f32);
        let mut active_states = 0usize;
        let mut entropy = 0.0f32;
        for &cnt in &counts[rel] {
            if cnt > 0 {
                active_states += 1;
                let p = (cnt as f32) * inv_ng;
                entropy -= p * p.log2();
            }
        }
        if active_states >= 2 {
            let info_bits = (occ * (4.321_928_f32 - entropy).max(0.0)).max(0.0);
            scored.push(((col_lo + rel) as u16, info_bits));
        }
    }
    if scored.len() > cap {
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(cap);
    }
    scored.sort_unstable_by_key(|&(col, _)| col);
    scored.into_iter().map(|(col, _)| col).collect()
}

/// Unpacks strictly the `active_cols` (`K <= 64`) from `col_residue_masks` over rows `0..n_rows`
/// into a bounded `<= 64 KiB` row-major active-column byte matrix (`0..20` AA, `20` gap).
fn unpack_active_cols_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
    n_rows: usize,
    active_cols: &[u16],
) -> Vec<u8> {
    let k = active_cols.len();
    let mut active_msa = vec![FLAT_MSA_GAP_BYTE; n_rows * k];
    let words_needed = n_rows.div_ceil(64);
    for (slot, &col_u16) in active_cols.iter().enumerate() {
        let Some(masks) = col_residue_masks.get(usize::from(col_u16)) else {
            continue;
        };
        for (aa_idx, mask) in masks[..POTTS_NON_GAP_STATES].iter().enumerate() {
            let aa_u8 = u8::try_from(aa_idx).unwrap_or(FLAT_MSA_GAP_BYTE);
            for (word_idx, &raw_word) in mask.0[..words_needed].iter().enumerate() {
                let mut w = raw_word & valid_row_word_mask(word_idx, n_rows);
                let row_base = word_idx << 6;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    let row = row_base + bit;
                    active_msa[row * k + slot] = aa_u8;
                    w &= w - 1;
                }
            }
        }
    }
    active_msa
}

/// Extracts strictly `active_cols` (`K <= 64`) from a full `n_rows × c_len` flat MSA into a
/// normalized `n_rows × K` active-column matrix (`<= 64 KiB` for `n_rows <= 1024`).
fn extract_active_cols_from_flat_msa(
    flat_msa: &[u8],
    n_rows: usize,
    c_len: usize,
    active_cols: &[u16],
) -> Vec<u8> {
    let k = active_cols.len();
    let mut active_msa = Vec::with_capacity(n_rows * k);
    for r in 0..n_rows {
        let row = &flat_msa[r * c_len..(r + 1) * c_len];
        for &col_u16 in active_cols {
            let b = row
                .get(usize::from(col_u16))
                .copied()
                .unwrap_or(FLAT_MSA_GAP_BYTE);
            active_msa.push(if b < FLAT_MSA_GAP_BYTE {
                b
            } else {
                FLAT_MSA_GAP_BYTE
            });
        }
    }
    active_msa
}

/// Canonically sorted, coalesced unique active-column MSA rows with exact Ekeberg (2013) weights.
struct WeightedUniqueActiveMsa {
    /// Flat row-major `m_unique * k` normalized bytes (`0..20` AA, `20` gap), sorted lexicographically.
    unique_rows: Vec<u8>,
    /// Number of unique active rows with positive Ekeberg weight ($M_{\text{unique}}$).
    m_unique: usize,
    /// Unnormalized Ekeberg weights (`w_u = mult_u / m_u > 0`, summing to $M_{\text{eff,active}}$).
    raw_weights: Vec<f64>,
    /// Normalized Ekeberg weights (`w_u / M_eff_active`, summing to `1.0`) for `mfDCA` covariance.
    norm_weights: Vec<f64>,
}

/// Coalesces identical active-column rows, sorts canonically (`INV-POTTS-MFDCA-4`), and computes
/// exact active-column Ekeberg et al. (2013) 80%-identity non-gap Jaccard weights (`INV-POTTS-MFDCA-1`).
fn coalesce_and_weight_active_rows(
    active_msa: &[u8],
    n_rows: usize,
    k: usize,
) -> Option<WeightedUniqueActiveMsa> {
    if n_rows < 2 || k < MIN_POTTS_ACTIVE_COLS || active_msa.len() != n_rows * k {
        return None;
    }
    let mut row_order: Vec<usize> = (0..n_rows).collect();
    row_order.sort_unstable_by(|&a, &b| {
        let sa = &active_msa[a * k..(a + 1) * k];
        let sb = &active_msa[b * k..(b + 1) * k];
        sa.cmp(sb)
    });

    let mut unique_rows: Vec<u8> = Vec::with_capacity(active_msa.len());
    let mut mults: Vec<u32> = Vec::with_capacity(n_rows);
    let mut non_gaps: Vec<u32> = Vec::with_capacity(n_rows);

    for r in row_order {
        let slice = &active_msa[r * k..(r + 1) * k];
        let ng = slice.iter().filter(|&&b| b < FLAT_MSA_GAP_BYTE).count();
        if ng == 0 {
            continue;
        }
        let ng_u32 = u32::try_from(ng).unwrap_or(u32::MAX);
        if let Some(last_mult) = mults.last_mut() {
            let prev_start = unique_rows.len() - k;
            if &unique_rows[prev_start..] == slice {
                *last_mult = last_mult.saturating_add(1);
                continue;
            }
        }
        unique_rows.extend_from_slice(slice);
        mults.push(1);
        non_gaps.push(ng_u32);
    }

    let m_unique = mults.len();
    if m_unique < 2 {
        return None;
    }

    // Verify at least 2 active columns are actually polymorphic across surviving non-gap rows.
    let mut poly_cols = 0usize;
    for col in 0..k {
        let mut first_aa: Option<u8> = None;
        let mut is_poly = false;
        for u in 0..m_unique {
            let b = unique_rows[u * k + col];
            if b < FLAT_MSA_GAP_BYTE {
                match first_aa {
                    None => first_aa = Some(b),
                    Some(prev) if prev != b => {
                        is_poly = true;
                        break;
                    }
                    Some(_) => {}
                }
            }
        }
        if is_poly {
            poly_cols += 1;
        }
    }
    if poly_cols < MIN_POTTS_ACTIVE_COLS {
        return None;
    }

    // Exact symmetric non-gap Jaccard Ekeberg (2013) weights on coalesced unique rows:
    // two rows are neighbors iff 5 * matches >= 4 * union_non_gap.
    let mut neighbor_counts: Vec<u32> = mults.clone();
    for u in 0..m_unique {
        let row_u = &unique_rows[u * k..(u + 1) * k];
        let ng_u = non_gaps[u];
        let mult_u = mults[u];
        for v in (u + 1)..m_unique {
            let ng_v = non_gaps[v];
            let u_min = ng_u.min(ng_v);
            let u_max = ng_u.max(ng_v);
            if u_min.saturating_mul(5) < u_max.saturating_mul(4) {
                continue;
            }
            let row_v = &unique_rows[v * k..(v + 1) * k];
            let (mismatches, shared) =
                count_pairwise_mismatches_and_shared(row_u, row_v, FLAT_MSA_GAP_BYTE);
            let matches = shared.saturating_sub(mismatches);
            let union_ng = ng_u.saturating_add(ng_v).saturating_sub(shared);
            if union_ng > 0 && matches.saturating_mul(5) >= union_ng.saturating_mul(4) {
                neighbor_counts[u] = neighbor_counts[u].saturating_add(mults[v]);
                neighbor_counts[v] = neighbor_counts[v].saturating_add(mult_u);
            }
        }
    }

    // Each unique group of `mults[u]` identical rows contributes `mults[u] / neighbor_counts[u]`.
    let mut raw_weights = Vec::with_capacity(m_unique);
    let mut total_w = 0.0f64;
    for u in 0..m_unique {
        let w = f64::from(mults[u]) / f64::from(neighbor_counts[u].max(1));
        raw_weights.push(w);
        total_w += w;
    }
    if !total_w.is_finite() || total_w <= 0.0 {
        return None;
    }
    let inv_total = 1.0 / total_w;
    let norm_weights: Vec<f64> = raw_weights.iter().map(|&w| w * inv_total).collect();
    Some(WeightedUniqueActiveMsa {
        unique_rows,
        m_unique,
        raw_weights,
        norm_weights,
    })
}

/// Empirical weighted single-site frequencies `f_i(a)` and regularized frequencies `f_tilde_i(a)`.
struct EmpiricalFreqs {
    /// Raw empirical single-site frequencies `f[i][a]` ($0 \le a < 20$, `f_gap = 1 - sum`).
    f1: Vec<[f64; POTTS_NON_GAP_STATES]>,
    /// Pseudocount-regularized single-site frequencies `f_tilde[i][a]` ($0 \le a < 20$).
    f1_tilde: Vec<[f64; POTTS_NON_GAP_STATES]>,
    /// Pseudocount-regularized gap frequencies `f_tilde_gap[i]`.
    f1_tilde_gap: Vec<f64>,
    /// Flat upper-triangle empirical pairwise frequencies `f2[pair * 400 + a*20 + b]` (only built for Primal).
    f2_upper: Vec<f64>,
}

/// Accumulates single-site empirical frequencies (and optionally sparse $O(M_{\text{unique}} K^2 / 2)$
/// upper-triangle pairwise frequencies when `build_pairwise` is true).
fn accumulate_empirical_freqs(
    msa: &WeightedUniqueActiveMsa,
    k: usize,
    lambda: f64,
    build_pairwise: bool,
) -> EmpiricalFreqs {
    let mut f1 = vec![[0.0f64; POTTS_NON_GAP_STATES]; k];
    let n_pairs = (k * (k - 1)) / 2;
    let mut f2_upper = if build_pairwise {
        vec![0.0f64; n_pairs * POTTS_BLOCK_LEN]
    } else {
        Vec::new()
    };

    for u in 0..msa.m_unique {
        let w = msa.norm_weights[u];
        let row = &msa.unique_rows[u * k..(u + 1) * k];
        for (i, &ai) in row.iter().enumerate() {
            if ai < FLAT_MSA_GAP_BYTE {
                f1[i][usize::from(ai)] += w;
            }
        }
        if build_pairwise {
            for i in 0..k {
                let ai = row[i];
                if ai >= FLAT_MSA_GAP_BYTE {
                    continue;
                }
                let a_off = usize::from(ai) * POTTS_NON_GAP_STATES;
                for (j, &aj) in row.iter().enumerate().take(k).skip(i + 1) {
                    if aj < FLAT_MSA_GAP_BYTE {
                        let base = upper_pair_index(i, j, k) * POTTS_BLOCK_LEN;
                        f2_upper[base + a_off + usize::from(aj)] += w;
                    }
                }
            }
        }
    }

    let q_f64 = POTTS_ALPHABET_Q as f64;
    let one_minus_l = 1.0 - lambda;
    let unif_p = lambda / q_f64;
    let mut f1_tilde = vec![[0.0f64; POTTS_NON_GAP_STATES]; k];
    let mut f1_tilde_gap = vec![0.0f64; k];
    for i in 0..k {
        let mut non_gap_sum = 0.0f64;
        for a in 0..POTTS_NON_GAP_STATES {
            let ft = one_minus_l * f1[i][a] + unif_p;
            f1_tilde[i][a] = ft;
            non_gap_sum += ft;
        }
        // Regularized gap frequency is strictly positive (>= lambda / 21).
        f1_tilde_gap[i] = (1.0 - non_gap_sum).max(unif_p * 0.5);
    }

    EmpiricalFreqs {
        f1,
        f1_tilde,
        f1_tilde_gap,
        f2_upper,
    }
}

/// Contiguous unit-stride `f64` dot product enabling LLVM AVX2 / WASM `simd128` auto-vectorization.
#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        s0 += xa[0] * xb[0];
        s1 += xa[1] * xb[1];
        s2 += xa[2] * xb[2];
        s3 += xa[3] * xb[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&xa, &xb) in ra.iter().zip(rb.iter()) {
        sum += xa * xb;
    }
    sum
}

/// Exact `f64`-accumulated dot product over two `f32` basis rows (`<= 1025` elements).
#[inline]
fn dot_f32_as_f64(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        s0 += f64::from(xa[0]) * f64::from(xb[0]);
        s1 += f64::from(xa[1]) * f64::from(xb[1]);
        s2 += f64::from(xa[2]) * f64::from(xb[2]);
        s3 += f64::from(xa[3]) * f64::from(xb[3]);
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&xa, &xb) in ra.iter().zip(rb.iter()) {
        sum += f64::from(xa) * f64::from(xb);
    }
    sum
}

/// Vectorized `f32` dot product over two 8-float-padded basis rows (tail lanes strictly `0.0`).
#[inline]
fn dot_f32_padded(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let (ca, _) = a.as_chunks::<8>();
    let (cb, _) = b.as_chunks::<8>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        for lane in 0..8 {
            acc[lane] += xa[lane] * xb[lane];
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// In-place Cholesky factorization $L L^T = M$ storing strict lower triangle of $L$ in `mat`,
/// diagonal $L_{ii}$ in `diag`, and $1 / L_{ii}$ in `inv_diag`. Returns `None` on non-SPD pivot.
fn cholesky_lower_in_place(mat: &mut [f64], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut diag = vec![0.0f64; d];
    let mut inv_diag = vec![0.0f64; d];

    for i in 0..d {
        let row_i = i * d;
        for j in 0..i {
            let (prefix, suffix) = mat.split_at_mut(row_i);
            let sum = dot_f64(&suffix[..j], &prefix[j * d..j * d + j]);
            let val = (suffix[j] - sum) * inv_diag[j];
            if !val.is_finite() {
                return None;
            }
            suffix[j] = val;
        }
        let l_row = &mat[row_i..row_i + i];
        let diag_val = mat[row_i + i] - dot_f64(l_row, l_row);
        if !diag_val.is_finite() || diag_val <= POTTS_CHOLESKY_PIVOT_EPS {
            return None;
        }
        let l_ii = diag_val.sqrt();
        diag[i] = l_ii;
        inv_diag[i] = 1.0 / l_ii;
    }

    Some((diag, inv_diag))
}

/// Computes the strict upper triangle of $W^T = (L^{-1})^T$ in-place into the strict upper triangle
/// of `mat`, leaving the strict lower triangle of $L$ untouched (`13.1 MiB` total at `D = 1280`).
fn invert_lower_cholesky_into_upper(mat: &mut [f64], inv_diag: &[f64], d: usize) -> Option<()> {
    for j in 0..d {
        let inv_jj = inv_diag[j];
        for i in (j + 1)..d {
            let (prefix, suffix) = mat.split_at_mut(i * d);
            let l_ij = suffix[j];
            let dot = if i > j + 1 {
                dot_f64(&suffix[(j + 1)..i], &prefix[j * d + (j + 1)..j * d + i])
            } else {
                0.0
            };
            let w_ij = -(l_ij * inv_jj + dot) * inv_diag[i];
            if !w_ij.is_finite() {
                return None;
            }
            prefix[j * d + i] = w_ij;
        }
    }
    Some(())
}

/// Projects a $20 \times 20$ gap-gauge coupling block `j_gap` into the 20-state zero-sum gauge
/// (`INV-POTTS-MFDCA-3`), returning `(j_zs, frob_raw, row_means)`.
fn project_block_to_zero_sum_20x20(
    j_gap: &[f64; POTTS_BLOCK_LEN],
) -> (
    [f64; POTTS_BLOCK_LEN],
    f64,
    [f64; POTTS_NON_GAP_STATES],
    [f64; POTTS_NON_GAP_STATES],
) {
    let inv_q = 1.0 / (POTTS_NON_GAP_STATES as f64);
    let mut row_means = [0.0f64; POTTS_NON_GAP_STATES];
    let mut col_means = [0.0f64; POTTS_NON_GAP_STATES];
    let mut grand = 0.0f64;
    for (a, rm_slot) in row_means.iter_mut().enumerate().take(POTTS_NON_GAP_STATES) {
        let base = a * POTTS_NON_GAP_STATES;
        let mut r_sum = 0.0f64;
        for (b, cm_slot) in col_means.iter_mut().enumerate().take(POTTS_NON_GAP_STATES) {
            let v = j_gap[base + b];
            r_sum += v;
            *cm_slot += v;
        }
        *rm_slot = r_sum * inv_q;
        grand += r_sum;
    }
    for cm in &mut col_means {
        *cm *= inv_q;
    }
    let grand_mean = grand * (inv_q * inv_q);

    let mut j_zs = [0.0f64; POTTS_BLOCK_LEN];
    let mut frob_sq = 0.0f64;
    for (a, &rm) in row_means.iter().enumerate().take(POTTS_NON_GAP_STATES) {
        let base = a * POTTS_NON_GAP_STATES;
        for (b, &cm) in col_means.iter().enumerate().take(POTTS_NON_GAP_STATES) {
            let val = j_gap[base + b] - rm - cm + grand_mean;
            j_zs[base + b] = val;
            frob_sq += val * val;
        }
    }
    (j_zs, frob_sq.sqrt(), row_means, col_means)
}

/// Raw solution shared across `PrimalCholesky`, `DualWoodbury`, and `AsymmetricPlmDca`
/// prior to Dunn APC and final packing.
struct RawPottsSolution {
    fields_zs: Vec<[f64; POTTS_NON_GAP_STATES]>,
    fields_gap_zs: Vec<f64>,
    storage: PottsCouplingStorage,
    frob_raw: Vec<f64>,
}

/// Solves $\tilde{C}^{-1}$ directly via `f64` in-place $D \times D$ Cholesky (`INV-POTTS-MFDCA-2`).
fn solve_primal_cholesky(
    freqs: &EmpiricalFreqs,
    k: usize,
    lambda: f64,
) -> Option<RawPottsSolution> {
    let d = k * POTTS_NON_GAP_STATES;
    let q_f64 = POTTS_ALPHABET_Q as f64;
    let one_minus_l = 1.0 - lambda;
    let unif_pair = lambda / (q_f64 * q_f64);

    // Populate lower triangle of symmetric covariance C̃ in a single d×d flat allocation.
    let mut mat = vec![0.0f64; d * d];
    for i in 0..k {
        let base_i = i * POTTS_NON_GAP_STATES;
        for a in 0..POTTS_NON_GAP_STATES {
            let fa = freqs.f1_tilde[i][a];
            for b in 0..=a {
                let diag_term = if a == b { fa } else { 0.0 };
                mat[(base_i + a) * d + (base_i + b)] = diag_term - fa * freqs.f1_tilde[i][b];
            }
        }
        for j in 0..i {
            let base_j = j * POTTS_NON_GAP_STATES;
            let p_base = upper_pair_index(j, i, k) * POTTS_BLOCK_LEN;
            for a in 0..POTTS_NON_GAP_STATES {
                let fa = freqs.f1_tilde[i][a];
                for b in 0..POTTS_NON_GAP_STATES {
                    let f_ji = freqs.f2_upper[p_base + b * POTTS_NON_GAP_STATES + a];
                    let f_tilde_ij = one_minus_l * f_ji + unif_pair;
                    mat[(base_i + a) * d + (base_j + b)] = f_tilde_ij - fa * freqs.f1_tilde[j][b];
                }
            }
        }
    }

    let (_diag, inv_diag) = cholesky_lower_in_place(&mut mat, d)?;
    invert_lower_cholesky_into_upper(&mut mat, &inv_diag, d)?;

    let n_pairs = (k * (k - 1)) / 2;
    let mut couplings_zs = vec![0.0f64; n_pairs * POTTS_BLOCK_LEN];
    let mut frob_raw = vec![0.0f64; n_pairs];
    let mut fields_shifted = vec![[0.0f64; POTTS_NON_GAP_STATES]; k];
    for (i, field_row) in fields_shifted.iter_mut().enumerate().take(k) {
        let inv_gap = 1.0 / freqs.f1_tilde_gap[i];
        for (a, slot) in field_row.iter_mut().enumerate().take(POTTS_NON_GAP_STATES) {
            *slot = (freqs.f1_tilde[i][a] * inv_gap).ln();
        }
    }

    let mut j_gap_block = [0.0f64; POTTS_BLOCK_LEN];
    for u in 0..k {
        let base_u = u * POTTS_NON_GAP_STATES;
        for v in (u + 1)..k {
            let base_v = v * POTTS_NON_GAP_STATES;
            for a in 0..POTTS_NON_GAP_STATES {
                let p = base_u + a;
                let row_p = &mat[p * d..(p + 1) * d];
                for b in 0..POTTS_NON_GAP_STATES {
                    let q_idx = base_v + b;
                    let row_q = &mat[q_idx * d..(q_idx + 1) * d];
                    let tail = if q_idx + 1 < d {
                        dot_f64(&row_p[(q_idx + 1)..d], &row_q[(q_idx + 1)..d])
                    } else {
                        0.0
                    };
                    let inv_pq = row_p[q_idx] * inv_diag[q_idx] + tail;
                    j_gap_block[a * POTTS_NON_GAP_STATES + b] = -inv_pq;
                }
            }

            // Accumulate exact Morcos (2011) gap-field coupling sum and zero-sum gauge shift:
            // h̃_i(a) = ln(f̃_i(a)/f̃_i(20)) - Σ_{j≠i,b} J_ij^gap(a,b) f̃_j(b) + Σ_{j≠i} J̄_ij^gap(a,·)
            let (j_zs, frob, row_means, col_means) = project_block_to_zero_sum_20x20(&j_gap_block);
            for a in 0..POTTS_NON_GAP_STATES {
                let base_a = a * POTTS_NON_GAP_STATES;
                let mut sum_jf = 0.0f64;
                for b in 0..POTTS_NON_GAP_STATES {
                    sum_jf += j_gap_block[base_a + b] * freqs.f1_tilde[v][b];
                }
                fields_shifted[u][a] += row_means[a] - sum_jf;
            }
            for b in 0..POTTS_NON_GAP_STATES {
                let mut sum_jf = 0.0f64;
                for a in 0..POTTS_NON_GAP_STATES {
                    sum_jf += j_gap_block[a * POTTS_NON_GAP_STATES + b] * freqs.f1_tilde[u][a];
                }
                fields_shifted[v][b] += col_means[b] - sum_jf;
            }

            let pair_idx = upper_pair_index(u, v, k);
            let out_base = pair_idx * POTTS_BLOCK_LEN;
            couplings_zs[out_base..out_base + POTTS_BLOCK_LEN].copy_from_slice(&j_zs);
            frob_raw[pair_idx] = frob;
        }
    }

    center_fields_zero_sum(&mut fields_shifted);
    let mut couplings_f32 = Vec::with_capacity(couplings_zs.len());
    for &src in &couplings_zs {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Finite zero-sum Potts coupling fits cleanly in f32"
        )]
        let v = src as f32;
        if !v.is_finite() {
            return None;
        }
        couplings_f32.push(v);
    }
    Some(RawPottsSolution {
        fields_zs: fields_shifted,
        fields_gap_zs: Vec::new(),
        storage: PottsCouplingStorage::DenseUpper(couplings_f32),
        frob_raw,
    })
}

/// Centers each active column's shifted fields so their 20-state sum equals `0.0`.
fn center_fields_zero_sum(fields: &mut [[f64; POTTS_NON_GAP_STATES]]) {
    let inv_q = 1.0 / (POTTS_NON_GAP_STATES as f64);
    for col_h in fields.iter_mut() {
        let mean = col_h.iter().copied().sum::<f64>() * inv_q;
        for h in col_h.iter_mut() {
            *h -= mean;
        }
    }
}

/// Bit-exact compacted per-column state layout for `DualWoodbury` (`INV-POTTS-256-FACTORED-1`).
///
/// Unobserved amino acid states in column `i` share identical columns in `V^T`, hence identical
/// columns in `Y = L_S^{-1} V^T` and zero-sum-centered `\tilde{Y}^T`, collapsing `D = 20K` to
/// `D_eff = sum_i min(observed_i + 1, 20)` with zero approximation.
struct CompactStateLayout {
    /// Prefix offsets `col_offsets[i]..col_offsets[i + 1]` into compacted basis rows (`len = k + 1`).
    col_offsets: Vec<usize>,
    /// Flat `[i * 20 + a] -> basis_row_idx` (`len = k * 20`).
    state_to_row: Vec<u32>,
    /// Canonical AA `0..20` for observed rows, or `FLAT_MSA_GAP_BYTE (20)` for shared unobserved row.
    row_aa: Vec<u8>,
    /// Multiplicity (`1` for each observed AA, `20 - o_i` for the shared unobserved row).
    row_mult: Vec<u8>,
    /// Total distinct compacted basis rows (`D_eff <= 20 * K`).
    n_basis_rows: usize,
}

impl CompactStateLayout {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "n_basis_rows <= 20 * 256 = 5120 fits in u32 and AA state indices/multiplicities <= 20 fit in u8"
    )]
    fn build(freqs: &EmpiricalFreqs, k: usize) -> Self {
        let mut col_offsets = Vec::with_capacity(k + 1);
        let mut state_to_row = vec![0u32; k * POTTS_NON_GAP_STATES];
        let mut row_aa = Vec::with_capacity(k * 8);
        let mut row_mult = Vec::with_capacity(k * 8);
        col_offsets.push(0);

        for i in 0..k {
            let mut unobs_count = 0u8;
            for a in 0..POTTS_NON_GAP_STATES {
                if freqs.f1[i][a] > 0.0 {
                    let row_idx = row_aa.len() as u32;
                    state_to_row[i * POTTS_NON_GAP_STATES + a] = row_idx;
                    row_aa.push(a as u8);
                    row_mult.push(1);
                } else {
                    unobs_count += 1;
                }
            }
            if unobs_count > 0 {
                let unobs_row = row_aa.len() as u32;
                row_aa.push(FLAT_MSA_GAP_BYTE);
                row_mult.push(unobs_count);
                for a in 0..POTTS_NON_GAP_STATES {
                    if freqs.f1[i][a] == 0.0 {
                        state_to_row[i * POTTS_NON_GAP_STATES + a] = unobs_row;
                    }
                }
            }
            col_offsets.push(row_aa.len());
        }

        let n_basis_rows = row_aa.len();
        Self {
            col_offsets,
            state_to_row,
            row_aa,
            row_mult,
            n_basis_rows,
        }
    }
}

/// Precomputed constants for sparse $O(R^2 K / 2)$ Dual Woodbury Gram matrix construction.
struct DualWoodburyGramMeta {
    scale_a: f64,
    one_minus_l: f64,
    col_s: Vec<f64>,
    row_sqrt_w: Vec<f64>,
    row_alpha: Vec<f64>,
    gamma: f64,
    v_delta_compact: Vec<f64>,
    mu_dot_v_delta: f64,
    delta_dot_v_delta: f64,
}

fn prepare_dual_woodbury_meta(
    msa: &WeightedUniqueActiveMsa,
    freqs: &EmpiricalFreqs,
    layout: &CompactStateLayout,
    k: usize,
    lambda: f64,
) -> DualWoodburyGramMeta {
    let q_f64 = POTTS_ALPHABET_Q as f64;
    let scale_a = q_f64 / lambda;
    let one_minus_l = 1.0 - lambda;
    let inv_q = 1.0 / q_f64;

    let mut col_s = vec![0.0f64; k];
    let mut gamma = 0.0f64;
    let mut v_delta_compact = vec![0.0f64; layout.n_basis_rows];
    let mut mu_dot_v_delta = 0.0f64;
    let mut delta_dot_v_delta = 0.0f64;

    for (i, s_slot) in col_s.iter_mut().enumerate().take(k) {
        let mut s_i = 0.0f64;
        let mut q_i = 0.0f64;
        for a in 0..POTTS_NON_GAP_STATES {
            let f = freqs.f1[i][a];
            s_i += f;
            q_i += f * f;
        }
        *s_slot = s_i;
        gamma += q_i + s_i * s_i;

        let delta_sum = s_i - (POTTS_NON_GAP_STATES as f64) * inv_q;
        for a in 0..POTTS_NON_GAP_STATES {
            let f = freqs.f1[i][a];
            let delta = f - inv_q;
            let vd = scale_a * (delta + delta_sum);
            mu_dot_v_delta += f * vd;
            delta_dot_v_delta += delta * vd;
        }
        let r_lo = layout.col_offsets[i];
        let r_hi = layout.col_offsets[i + 1];
        for (r_idx, vd_slot) in v_delta_compact.iter_mut().enumerate().take(r_hi).skip(r_lo) {
            let aa = layout.row_aa[r_idx];
            let f = if aa < FLAT_MSA_GAP_BYTE {
                freqs.f1[i][usize::from(aa)]
            } else {
                0.0
            };
            *vd_slot = scale_a * ((f - inv_q) + delta_sum);
        }
    }

    let mut row_sqrt_w = Vec::with_capacity(msa.m_unique);
    let mut row_alpha = Vec::with_capacity(msa.m_unique);
    for u in 0..msa.m_unique {
        row_sqrt_w.push((one_minus_l * msa.norm_weights[u]).sqrt());
        let row = &msa.unique_rows[u * k..(u + 1) * k];
        let mut alpha = 0.0f64;
        for (i, &ai) in row.iter().enumerate() {
            if ai < FLAT_MSA_GAP_BYTE {
                alpha += freqs.f1[i][usize::from(ai)] + col_s[i];
            }
        }
        row_alpha.push(alpha);
    }

    DualWoodburyGramMeta {
        scale_a,
        one_minus_l,
        col_s,
        row_sqrt_w,
        row_alpha,
        gamma,
        v_delta_compact,
        mu_dot_v_delta,
        delta_dot_v_delta,
    }
}

/// Builds the `R x R` (`R = M_unique + 1`) SPD Woodbury Gram matrix `S = I + U^T A^-1 U`
/// in $O(R^2 K / 2)$ via SIMD `count_pairwise_mismatches_and_shared` (`2*shared - mismatches`).
fn build_dual_woodbury_gram(
    msa: &WeightedUniqueActiveMsa,
    layout: &CompactStateLayout,
    meta: &DualWoodburyGramMeta,
    k: usize,
) -> Vec<f64> {
    let m = msa.m_unique;
    let r_dim = m + 1;
    let mut s_mat = vec![0.0f64; r_dim * r_dim];

    for u in 0..m {
        let row_u = &msa.unique_rows[u * k..(u + 1) * k];
        let wu = meta.row_sqrt_w[u];
        let au = meta.row_alpha[u];
        for v in 0..=u {
            let row_v = &msa.unique_rows[v * k..(v + 1) * k];
            let (mismatches, shared) =
                count_pairwise_mismatches_and_shared(row_u, row_v, FLAT_MSA_GAP_BYTE);
            let match_plus_shared = f64::from(shared.saturating_mul(2).saturating_sub(mismatches));
            let quad = meta.scale_a * (match_plus_shared - au - meta.row_alpha[v] + meta.gamma);
            let mut val = wu * meta.row_sqrt_w[v] * quad;
            if u == v {
                val += 1.0;
            }
            s_mat[u * r_dim + v] = val;
        }
    }

    let last_scale = (meta.one_minus_l * (1.0 - meta.one_minus_l)).sqrt();
    let row_m = m * r_dim;
    for u in 0..m {
        let row = &msa.unique_rows[u * k..(u + 1) * k];
        let mut x_dot_vd = 0.0f64;
        for (i, &ai) in row.iter().enumerate() {
            if ai < FLAT_MSA_GAP_BYTE {
                let b_row =
                    layout.state_to_row[i * POTTS_NON_GAP_STATES + usize::from(ai)] as usize;
                x_dot_vd += meta.v_delta_compact[b_row];
            }
        }
        s_mat[row_m + u] = meta.row_sqrt_w[u] * last_scale * (x_dot_vd - meta.mu_dot_v_delta);
    }
    s_mat[row_m + m] = 1.0 + (last_scale * last_scale) * meta.delta_dot_v_delta;
    s_mat
}

/// Builds compacted `V_compact^T` (`R × D_eff`) and solves `L_S * Y_compact = V_compact^T` in-place
/// with 4-row unrolled `f64` forward substitution (`INV-POTTS-256-FACTORED-1`).
fn solve_dual_woodbury_y_compact(
    msa: &WeightedUniqueActiveMsa,
    freqs: &EmpiricalFreqs,
    layout: &CompactStateLayout,
    meta: &DualWoodburyGramMeta,
    l_s: &[f64],
    inv_diag: &[f64],
    k: usize,
) -> Option<Vec<f64>> {
    let m = msa.m_unique;
    let r_dim = m + 1;
    let d_eff = layout.n_basis_rows;
    let mut y = vec![0.0f64; r_dim * d_eff];

    let mut neg_a_inv_mu = vec![0.0f64; d_eff];
    for i in 0..k {
        let s_i = meta.col_s[i];
        let r_lo = layout.col_offsets[i];
        let r_hi = layout.col_offsets[i + 1];
        for (r_idx, neg_slot) in neg_a_inv_mu.iter_mut().enumerate().take(r_hi).skip(r_lo) {
            let aa = layout.row_aa[r_idx];
            let f = if aa < FLAT_MSA_GAP_BYTE {
                freqs.f1[i][usize::from(aa)]
            } else {
                0.0
            };
            *neg_slot = -meta.scale_a * (f + s_i);
        }
    }

    for u in 0..m {
        let wu = meta.row_sqrt_w[u];
        let dst = &mut y[u * d_eff..(u + 1) * d_eff];
        for (slot, &base_val) in dst.iter_mut().zip(neg_a_inv_mu.iter()) {
            *slot = wu * base_val;
        }
        let add_scale = wu * meta.scale_a;
        let row = &msa.unique_rows[u * k..(u + 1) * k];
        for (i, &ai) in row.iter().enumerate() {
            if ai < FLAT_MSA_GAP_BYTE {
                let r_lo = layout.col_offsets[i];
                let r_hi = layout.col_offsets[i + 1];
                for slot in &mut dst[r_lo..r_hi] {
                    *slot += add_scale;
                }
                let b_row =
                    layout.state_to_row[i * POTTS_NON_GAP_STATES + usize::from(ai)] as usize;
                dst[b_row] += add_scale;
            }
        }
    }

    let last_scale = (meta.one_minus_l * (1.0 - meta.one_minus_l)).sqrt();
    let dst_last = &mut y[m * d_eff..(m + 1) * d_eff];
    for (slot, &vd) in dst_last.iter_mut().zip(meta.v_delta_compact.iter()) {
        *slot = last_scale * vd;
    }

    // 4-row unrolled forward substitution L_S * Y_compact = V_compact^T (4x fewer writes to y_r).
    for r in 0..r_dim {
        let (prefix, suffix) = y.split_at_mut(r * d_eff);
        let y_r = &mut suffix[..d_eff];
        let l_row = &l_s[r * r_dim..r * r_dim + r];
        let mut k_idx = 0usize;
        while k_idx + 4 <= r {
            let l0 = l_row[k_idx];
            let l1 = l_row[k_idx + 1];
            let l2 = l_row[k_idx + 2];
            let l3 = l_row[k_idx + 3];
            let y0 = &prefix[k_idx * d_eff..(k_idx + 1) * d_eff];
            let y1 = &prefix[(k_idx + 1) * d_eff..(k_idx + 2) * d_eff];
            let y2 = &prefix[(k_idx + 2) * d_eff..(k_idx + 3) * d_eff];
            let y3 = &prefix[(k_idx + 3) * d_eff..(k_idx + 4) * d_eff];
            for col in 0..d_eff {
                y_r[col] -= l0 * y0[col] + l1 * y1[col] + l2 * y2[col] + l3 * y3[col];
            }
            k_idx += 4;
        }
        for (off, &l_rk) in l_row[k_idx..].iter().enumerate() {
            let row_k = k_idx + off;
            let y_k = &prefix[row_k * d_eff..(row_k + 1) * d_eff];
            for (dst_val, &src_val) in y_r.iter_mut().zip(y_k.iter()) {
                *dst_val -= l_rk * src_val;
            }
        }
        let inv_d = inv_diag[r];
        for dst_val in y_r.iter_mut() {
            *dst_val *= inv_d;
            if !dst_val.is_finite() {
                return None;
            }
        }
    }
    Some(y)
}

/// Computes canonical Morcos (2011) zero-sum local fields from compacted Dual Woodbury factor
/// $Y_{\text{compact}} \in \mathbb{R}^{R \times D_{\text{eff}}}$ in $O(R \cdot D_{\text{eff}})$
/// using exact unobserved-state multiplicities (`INV-POTTS-MFDCA-3`, `INV-POTTS-256-FACTORED-1`).
fn compute_dual_woodbury_fields_zs_compact(
    y: &[f64],
    freqs: &EmpiricalFreqs,
    layout: &CompactStateLayout,
    k: usize,
    r_dim: usize,
    lambda: f64,
) -> Vec<[f64; POTTS_NON_GAP_STATES]> {
    let d_eff = layout.n_basis_rows;
    let inv_q = 1.0 / (POTTS_NON_GAP_STATES as f64);
    let unif_p = lambda / (POTTS_ALPHABET_Q as f64);

    let mut y_f_col = vec![0.0f64; k * r_dim];
    let mut y_mean_col = vec![0.0f64; k * r_dim];
    let mut z_f = vec![0.0f64; r_dim];
    let mut z_mean = vec![0.0f64; r_dim];

    for r in 0..r_dim {
        let y_r = &y[r * d_eff..(r + 1) * d_eff];
        let mut sum_f_all = 0.0f64;
        let mut sum_m_all = 0.0f64;
        for j in 0..k {
            let r_lo = layout.col_offsets[j];
            let r_hi = layout.col_offsets[j + 1];
            let mut dot_f = 0.0f64;
            let mut sum_y = 0.0f64;
            for (r_idx, &v) in y_r.iter().enumerate().take(r_hi).skip(r_lo) {
                let aa = layout.row_aa[r_idx];
                let mult = f64::from(layout.row_mult[r_idx]);
                let f_tilde_w = if aa < FLAT_MSA_GAP_BYTE {
                    freqs.f1_tilde[j][usize::from(aa)]
                } else {
                    mult * unif_p
                };
                dot_f += v * f_tilde_w;
                sum_y += v * mult;
            }
            let mean_y = sum_y * inv_q;
            y_f_col[j * r_dim + r] = dot_f;
            y_mean_col[j * r_dim + r] = mean_y;
            sum_f_all += dot_f;
            sum_m_all += mean_y;
        }
        z_f[r] = sum_f_all;
        z_mean[r] = sum_m_all;
    }

    let mut field_shift_compact = vec![0.0f64; d_eff];
    for i in 0..k {
        let r_lo = layout.col_offsets[i];
        let r_hi = layout.col_offsets[i + 1];
        let yf_i = &y_f_col[i * r_dim..(i + 1) * r_dim];
        let ym_i = &y_mean_col[i * r_dim..(i + 1) * r_dim];
        let dst = &mut field_shift_compact[r_lo..r_hi];
        for r in 0..r_dim {
            let coeff = (z_mean[r] - ym_i[r]) - (z_f[r] - yf_i[r]);
            let y_ri = &y[r * d_eff + r_lo..r * d_eff + r_hi];
            for (slot, &y_val) in dst.iter_mut().zip(y_ri.iter()) {
                *slot += y_val * coeff;
            }
        }
    }

    let mut fields = vec![[0.0f64; POTTS_NON_GAP_STATES]; k];
    for (i, field_row) in fields.iter_mut().enumerate().take(k) {
        let inv_gap = 1.0 / freqs.f1_tilde_gap[i];
        for (a, slot) in field_row.iter_mut().enumerate().take(POTTS_NON_GAP_STATES) {
            let b_row = layout.state_to_row[i * POTTS_NON_GAP_STATES + a] as usize;
            *slot = (freqs.f1_tilde[i][a] * inv_gap).ln() + field_shift_compact[b_row];
        }
    }
    center_fields_zero_sum(&mut fields);
    fields
}

/// Transposes & 20-state zero-sum centers compacted `Y_compact` into 8-float-padded `f32` basis
/// `yt_zs` (`D_eff × r_stride`, tail lanes strictly `0.0`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Finite zero-sum Woodbury basis coefficients fit cleanly in f32"
)]
fn pack_zero_sum_factored_basis(
    y: &[f64],
    layout: &CompactStateLayout,
    k: usize,
    r_dim: usize,
) -> Option<(usize, Vec<f32>)> {
    let d_eff = layout.n_basis_rows;
    let r_stride = r_dim.next_multiple_of(8);
    let inv_q = 1.0 / (POTTS_NON_GAP_STATES as f64);
    let mut yt_zs = vec![0.0f32; d_eff * r_stride];

    for r in 0..r_dim {
        let y_r = &y[r * d_eff..(r + 1) * d_eff];
        for i in 0..k {
            let r_lo = layout.col_offsets[i];
            let r_hi = layout.col_offsets[i + 1];
            let mut sum = 0.0f64;
            for (r_idx, &val) in y_r.iter().enumerate().take(r_hi).skip(r_lo) {
                sum += f64::from(layout.row_mult[r_idx]) * val;
            }
            let mean = sum * inv_q;
            for (r_idx, &val) in y_r.iter().enumerate().take(r_hi).skip(r_lo) {
                let v = (val - mean) as f32;
                if !v.is_finite() {
                    return None;
                }
                yt_zs[r_idx * r_stride + r] = v;
            }
        }
    }
    Some((r_stride, yt_zs))
}

/// Computes the 4×4 tile of `f32` dot products between four rows of column `u` and four rows of
/// column `v` over 8-float-padded `r_stride` and returns their multiplicity-weighted Frobenius sum.
#[inline]
fn frob_sq_tile_4x4(
    ra: [&[f32]; 4],
    rb: [&[f32]; 4],
    ma: [f64; 4],
    mb: [f64; 4],
    r_stride: usize,
) -> f64 {
    let mut acc = [[0.0f32; 4]; 4];
    let mut idx = 0usize;
    while idx < r_stride {
        for off in 0..8 {
            let k = idx + off;
            let a0 = ra[0][k];
            let a1 = ra[1][k];
            let a2 = ra[2][k];
            let a3 = ra[3][k];
            let b0 = rb[0][k];
            let b1 = rb[1][k];
            let b2 = rb[2][k];
            let b3 = rb[3][k];
            acc[0][0] += a0 * b0;
            acc[0][1] += a0 * b1;
            acc[0][2] += a0 * b2;
            acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0;
            acc[1][1] += a1 * b1;
            acc[1][2] += a1 * b2;
            acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0;
            acc[2][1] += a2 * b1;
            acc[2][2] += a2 * b2;
            acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0;
            acc[3][1] += a3 * b1;
            acc[3][2] += a3 * b2;
            acc[3][3] += a3 * b3;
        }
        idx += 8;
    }
    let mut sum = 0.0f64;
    for i_t in 0..4 {
        for j_t in 0..4 {
            let d = f64::from(acc[i_t][j_t]);
            sum += ma[i_t] * mb[j_t] * d * d;
        }
    }
    sum
}

/// Computes exact multiplicity-weighted squared Frobenius norm $\|J_{uv}^{\text{ZS}}\|_F^2$ directly
/// from compacted zero-sum Woodbury basis rows using a 4×4 register-tiled `f32` microkernel.
fn block_frob_sq_from_basis(
    yt_zs: &[f32],
    r_stride: usize,
    layout: &CompactStateLayout,
    col_u: usize,
    col_v: usize,
) -> f64 {
    let u_lo = layout.col_offsets[col_u];
    let u_hi = layout.col_offsets[col_u + 1];
    let v_lo = layout.col_offsets[col_v];
    let v_hi = layout.col_offsets[col_v + 1];

    let mut frob_sq = 0.0f64;
    let mut row_a = u_lo;
    while row_a + 4 <= u_hi {
        let ra = [
            &yt_zs[row_a * r_stride..(row_a + 1) * r_stride],
            &yt_zs[(row_a + 1) * r_stride..(row_a + 2) * r_stride],
            &yt_zs[(row_a + 2) * r_stride..(row_a + 3) * r_stride],
            &yt_zs[(row_a + 3) * r_stride..(row_a + 4) * r_stride],
        ];
        let ma = [
            f64::from(layout.row_mult[row_a]),
            f64::from(layout.row_mult[row_a + 1]),
            f64::from(layout.row_mult[row_a + 2]),
            f64::from(layout.row_mult[row_a + 3]),
        ];
        let mut row_b = v_lo;
        while row_b + 4 <= v_hi {
            let rb = [
                &yt_zs[row_b * r_stride..(row_b + 1) * r_stride],
                &yt_zs[(row_b + 1) * r_stride..(row_b + 2) * r_stride],
                &yt_zs[(row_b + 2) * r_stride..(row_b + 3) * r_stride],
                &yt_zs[(row_b + 3) * r_stride..(row_b + 4) * r_stride],
            ];
            let mb = [
                f64::from(layout.row_mult[row_b]),
                f64::from(layout.row_mult[row_b + 1]),
                f64::from(layout.row_mult[row_b + 2]),
                f64::from(layout.row_mult[row_b + 3]),
            ];
            frob_sq += frob_sq_tile_4x4(ra, rb, ma, mb, r_stride);
            row_b += 4;
        }
        for b_rem in row_b..v_hi {
            let rb_s = &yt_zs[b_rem * r_stride..(b_rem + 1) * r_stride];
            let mb_rem = f64::from(layout.row_mult[b_rem]);
            for (i_t, ra_slice) in ra.iter().enumerate() {
                let dot_val = f64::from(dot_f32_padded(ra_slice, rb_s));
                frob_sq += ma[i_t] * mb_rem * dot_val * dot_val;
            }
        }
        row_a += 4;
    }
    for a_rem in row_a..u_hi {
        let ra_s = &yt_zs[a_rem * r_stride..(a_rem + 1) * r_stride];
        let ma_rem = f64::from(layout.row_mult[a_rem]);
        for b_rem in v_lo..v_hi {
            let rb_s = &yt_zs[b_rem * r_stride..(b_rem + 1) * r_stride];
            let dot_val = f64::from(dot_f32_padded(ra_s, rb_s));
            frob_sq += ma_rem * f64::from(layout.row_mult[b_rem]) * dot_val * dot_val;
        }
    }
    frob_sq
}

/// Solves $\tilde{C}^{-1}$ via mathematically equivalent $R \times R$ Dual Woodbury identity
/// storing strictly the compacted factored basis (`INV-POTTS-MFDCA-2`, `INV-POTTS-256-FACTORED-1`).
fn solve_dual_woodbury(
    msa: &WeightedUniqueActiveMsa,
    freqs: &EmpiricalFreqs,
    k: usize,
    lambda: f64,
) -> Option<RawPottsSolution> {
    let r_dim = msa.m_unique + 1;
    let layout = CompactStateLayout::build(freqs, k);
    let meta = prepare_dual_woodbury_meta(msa, freqs, &layout, k, lambda);
    let mut s_mat = build_dual_woodbury_gram(msa, &layout, &meta, k);
    let (_diag, inv_diag) = cholesky_lower_in_place(&mut s_mat, r_dim)?;
    let y = solve_dual_woodbury_y_compact(msa, freqs, &layout, &meta, &s_mat, &inv_diag, k)?;
    let fields_zs = compute_dual_woodbury_fields_zs_compact(&y, freqs, &layout, k, r_dim, lambda);
    let (r_stride, yt_zs) = pack_zero_sum_factored_basis(&y, &layout, k, r_dim)?;

    let n_pairs = (k * (k - 1)) / 2;
    let mut frob_raw = vec![0.0f64; n_pairs];
    for u in 0..k {
        for v in (u + 1)..k {
            let pair_idx = upper_pair_index(u, v, k);
            frob_raw[pair_idx] = block_frob_sq_from_basis(&yt_zs, r_stride, &layout, u, v).sqrt();
        }
    }

    Some(RawPottsSolution {
        fields_zs,
        fields_gap_zs: Vec::new(),
        storage: PottsCouplingStorage::FactoredWoodbury {
            r_dim,
            r_stride,
            state_to_row: layout.state_to_row,
            yt_zs,
        },
        frob_raw,
    })
}

/// Fast-path residual table capacity (`1024 * 24 * 4 B = 96 KiB <= per-core L2`, indexed via
/// `r & 1023` for zero-bounds-check feature-outer backward accumulation).
const PLM_FAST_RESIDUAL_ROWS: usize = 1024;

/// Fast-path feature-vector capacity (`8192 > 1 + 256 * 21 = 5377`, indexed via `f1 & 8191` for
/// zero-bounds-check register-resident row-major forward accumulation under `unsafe_code = "deny"`).
const PLM_FAST_FEAT_SLOTS: usize = 8192;

/// Maximum compile-time padded `f32` lane stride (`24` = 3× AVX2 `f32x8` / 6× SIMD128 `f32x4`).
const PLM_MAX_PADDED_WIDTH: usize = 24;

#[inline]
const fn padded_plm_width(c_i: usize) -> usize {
    if c_i <= 4 {
        4
    } else if c_i <= 8 {
        8
    } else if c_i <= 16 {
        16
    } else {
        PLM_MAX_PADDED_WIDTH
    }
}

/// Compact 21-state row-major forward + feature-outer backward CSR index for exact isometric
/// `L2`-regularized `plmDCA` (`INV-PLMDCA-SIMD-TILE-SCRATCH-2`).
struct PlmFeatureTable {
    k: usize,
    m_unique: usize,
    total_feats: usize,
    max_padded_width: usize,
    /// Prefix offsets `col_feat_offsets[col]..col_feat_offsets[col + 1]` into `0..total_feats`.
    col_feat_offsets: Vec<usize>,
    /// Flat `[col * 21 + state] -> compacted_class` (`0..col_classes[col]`).
    state_to_class: Vec<u8>,
    /// Number of compacted classes per column (`1..=21`, length `K`).
    col_classes: Vec<u8>,
    /// Number of observed states per column (`1..=21`, length `K`).
    col_obs_counts: Vec<u8>,
    /// Multiplicity per compacted class `[col][class]` (`1` for observed, `unobs_count` for shared unobserved).
    col_class_mults: Vec<[u8; POTTS_ALPHABET_Q]>,
    /// Row-major `m_unique * k` 1-based feature indices (`1 + f`, `<= 5,377 < 8,192`) enabling
    /// zero-store, register-resident row-major forward passes over lexicographically sorted rows.
    row_feats_plus1: Vec<u16>,
    /// Feature-outer backward CSR offsets (`len == total_feats + 1`).
    feat_offsets: Vec<u32>,
    /// Feature-outer backward global row indices (`len == m_unique * k`).
    feat_rows: Vec<u16>,
    /// Row-major `m_unique * k` target classes (`row_targets[r * k + site]`) matching row-major
    /// forward evaluation with contiguous cache access.
    row_targets: Vec<u8>,
}

struct PlmBuiltCsrs {
    row_feats_plus1: Vec<u16>,
    feat_offsets: Vec<u32>,
    feat_rows: Vec<u16>,
    row_targets: Vec<u8>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Caller PlmFeatureTable::build enforces 1 <= k <= MAX_POTTS_ACTIVE_COLS (256) and 1 <= m_unique <= u16::MAX (65535), so 1 + total_feats <= 5377 < u16::MAX, r fits in u16, and m_unique * k <= 16_776_960 < u32::MAX"
)]
fn build_plm_csrs(
    msa: &WeightedUniqueActiveMsa,
    k: usize,
    next_feat: usize,
    state_to_class: &[u8],
    state_to_feat: &[u16],
) -> PlmBuiltCsrs {
    let m_unique = msa.m_unique;
    let total_entries = m_unique.saturating_mul(k);
    let mut feat_counts = vec![0u32; next_feat];
    let mut row_feats_plus1 = Vec::with_capacity(total_entries);
    let mut row_targets = Vec::with_capacity(total_entries);
    for r in 0..m_unique {
        let row = &msa.unique_rows[r * k..(r + 1) * k];
        for (col, &raw_s) in row.iter().enumerate() {
            let s = usize::from(raw_s.min(FLAT_MSA_GAP_BYTE));
            let f = usize::from(state_to_feat[col * POTTS_ALPHABET_Q + s]);
            feat_counts[f] += 1;
            row_feats_plus1.push((1 + f) as u16);
            row_targets.push(state_to_class[col * POTTS_ALPHABET_Q + s]);
        }
    }

    let mut feat_offsets = Vec::with_capacity(next_feat + 1);
    feat_offsets.push(0u32);
    let mut b_acc = 0u32;
    for &cnt in &feat_counts {
        b_acc += cnt;
        feat_offsets.push(b_acc);
    }
    let mut feat_write_pos = feat_offsets[..next_feat].to_vec();
    let mut feat_rows = vec![0u16; b_acc as usize];
    for r in 0..m_unique {
        let r_u16 = r as u16;
        let rf = &row_feats_plus1[r * k..(r + 1) * k];
        for &f1 in rf {
            let f = usize::from(f1) - 1;
            let dst = feat_write_pos[f] as usize;
            feat_rows[dst] = r_u16;
            feat_write_pos[f] = (dst + 1) as u32;
        }
    }

    PlmBuiltCsrs {
        row_feats_plus1,
        feat_offsets,
        feat_rows,
        row_targets,
    }
}

impl PlmFeatureTable {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Enforces 1 <= k <= MAX_POTTS_ACTIVE_COLS (256) and 1 <= m_unique <= u16::MAX (65535), so total_feats <= 5376 < u16::MAX and classes <= 21 fit in u8"
    )]
    fn build(msa: &WeightedUniqueActiveMsa, k: usize) -> Option<Self> {
        let m_unique = msa.m_unique;
        if k == 0
            || k > MAX_POTTS_ACTIVE_COLS
            || m_unique == 0
            || m_unique > usize::from(u16::MAX)
            || msa.unique_rows.len() < m_unique.saturating_mul(k)
        {
            return None;
        }
        let mut col_feat_offsets = Vec::with_capacity(k + 1);
        let mut state_to_class = vec![0u8; k * POTTS_ALPHABET_Q];
        let mut col_classes = Vec::with_capacity(k);
        let mut col_obs_counts = Vec::with_capacity(k);
        let mut col_class_mults = vec![[0u8; POTTS_ALPHABET_Q]; k];
        let mut state_to_feat = vec![u16::MAX; k * POTTS_ALPHABET_Q];
        col_feat_offsets.push(0);

        let mut next_feat = 0usize;
        let mut max_c_i = 1usize;
        for col in 0..k {
            let mut seen = [false; POTTS_ALPHABET_Q];
            for r in 0..m_unique {
                let s = usize::from(msa.unique_rows[r * k + col].min(FLAT_MSA_GAP_BYTE));
                seen[s] = true;
            }
            let mut obs_n = 0u8;
            for (s, &is_obs) in seen.iter().enumerate() {
                if is_obs {
                    state_to_class[col * POTTS_ALPHABET_Q + s] = obs_n;
                    col_class_mults[col][usize::from(obs_n)] = 1;
                    state_to_feat[col * POTTS_ALPHABET_Q + s] = next_feat as u16;
                    next_feat += 1;
                    obs_n += 1;
                }
            }
            let unobs_n = (POTTS_ALPHABET_Q as u8).saturating_sub(obs_n);
            let n_cls = if unobs_n > 0 {
                let unobs_cls = obs_n;
                col_class_mults[col][usize::from(unobs_cls)] = unobs_n;
                for (s, &is_obs) in seen.iter().enumerate() {
                    if !is_obs {
                        state_to_class[col * POTTS_ALPHABET_Q + s] = unobs_cls;
                    }
                }
                obs_n + 1
            } else {
                obs_n
            };
            max_c_i = max_c_i.max(usize::from(n_cls));
            col_obs_counts.push(obs_n);
            col_classes.push(n_cls);
            col_feat_offsets.push(next_feat);
        }

        let csrs = build_plm_csrs(msa, k, next_feat, &state_to_class, &state_to_feat);

        Some(Self {
            k,
            m_unique,
            total_feats: next_feat,
            max_padded_width: padded_plm_width(max_c_i),
            col_feat_offsets,
            state_to_class,
            col_classes,
            col_obs_counts,
            col_class_mults,
            row_feats_plus1: csrs.row_feats_plus1,
            feat_offsets: csrs.feat_offsets,
            feat_rows: csrs.feat_rows,
            row_targets: csrs.row_targets,
        })
    }
}

/// Compact per-site solution returned by isometric L-BFGS for site `i`.
struct SitePlmSolution {
    /// Local fields in native `theta` coordinates for each compacted class `0..c_i`.
    h_cls: [f64; POTTS_ALPHABET_Q],
    /// Directed couplings `j_flat[feat * c_i + cls]` for all observed features `0..total_feats`.
    j_flat: Vec<f64>,
    /// Compacted class count `c_i` (`1..=21`).
    c_i: usize,
}

/// Per-site immutable parameters for `plmDCA` objective & gradient evaluation.
struct PlmSiteEvalCtx<'a> {
    table: &'a PlmFeatureTable,
    raw_weights: &'a [f64],
    site: usize,
    c_i: usize,
    f_start: usize,
    f_end: usize,
    lambda_h: f64,
    lambda_j: f64,
    inv_sqrt_mu: [f64; POTTS_ALPHABET_Q],
    ln_mu: [f64; POTTS_ALPHABET_Q],
}

/// Reusable per-worker mixed-precision flat-1D scratch arena eliminating per-site L-BFGS heap
/// allocations and keeping forward/backward `SpMM` vectors L1d/L2-resident (`f32` vectors + `f64`
/// softmax/objective/curvature scalars; `INV-PLMDCA-SIMD-TILE-SCRATCH-2`).
struct PlmWorkerScratch {
    x: Vec<f32>,
    x_next: Vec<f32>,
    grad: Vec<f32>,
    g_next: Vec<f32>,
    dir: Vec<f32>,
    /// Compact `f32` flat 1D L-BFGS step history (`PLMDCA_LBFGS_HISTORY * dim`).
    s_hist: Vec<f32>,
    /// Compact `f32` flat 1D L-BFGS gradient-diff history (`PLMDCA_LBFGS_HISTORY * dim`).
    y_hist: Vec<f32>,
    rho_hist: [f64; PLMDCA_LBFGS_HISTORY],
    /// Cached Barzilai-Borwein initial Hessian scaling `sy / yy` per history slot,
    /// avoiding 2 full-vector `dot` passes on every L-BFGS direction step.
    gamma_hist: [f64; PLMDCA_LBFGS_HISTORY],
    /// L2-resident `f32` softmax residual buffer (`max(m_unique, 1024) * W`, `<= 96 KiB`) shared
    /// between objective-only Armijo checks and the single post-acceptance feature-outer backward pass.
    res_buf: Vec<f32>,
    /// Accumulated local-field data gradient for the current trial (`c_i..W == 0.0`).
    g_h: [f64; PLM_MAX_PADDED_WIDTH],
}

impl PlmWorkerScratch {
    fn new(table: &PlmFeatureTable) -> Self {
        let feat_slots = (1 + table.total_feats).max(PLM_FAST_FEAT_SLOTS);
        let x_cap = feat_slots.saturating_mul(table.max_padded_width);
        let max_dim = (1 + table.total_feats).saturating_mul(table.max_padded_width);
        let hist_cap = PLMDCA_LBFGS_HISTORY.saturating_mul(max_dim);
        let res_rows = table.m_unique.max(PLM_FAST_RESIDUAL_ROWS);
        Self {
            x: vec![0.0f32; x_cap],
            x_next: vec![0.0f32; x_cap],
            grad: vec![0.0f32; max_dim],
            g_next: vec![0.0f32; max_dim],
            dir: vec![0.0f32; max_dim],
            s_hist: vec![0.0f32; hist_cap],
            y_hist: vec![0.0f32; hist_cap],
            rho_hist: [0.0f64; PLMDCA_LBFGS_HISTORY],
            gamma_hist: [1.0f64; PLMDCA_LBFGS_HISTORY],
            res_buf: vec![0.0f32; res_rows.saturating_mul(table.max_padded_width)],
            g_h: [0.0f64; PLM_MAX_PADDED_WIDTH],
        }
    }
}

/// Fused 16-wide AVX2 `sum(a * a)` accumulated in `f64` every 256 elements.
#[inline]
fn norm_sq_f32(a: &[f32]) -> f64 {
    let mut total = 0.0f64;
    let (blocks, tail) = a.as_chunks::<256>();
    for b in blocks {
        let mut s0 = [0.0f32; 8];
        let mut s1 = [0.0f32; 8];
        for c in b.as_chunks::<16>().0 {
            for i in 0..8 {
                s0[i] = c[i].mul_add(c[i], s0[i]);
                s1[i] = c[8 + i].mul_add(c[8 + i], s1[i]);
            }
        }
        for i in 0..8 {
            total += f64::from(s0[i]) + f64::from(s1[i]);
        }
    }
    for &v in tail {
        total += f64::from(v) * f64::from(v);
    }
    total
}

/// Fused 16-wide AVX2 `dir += scale * src_a` and `dot(dir, src_b)` in a single memory pass,
/// halving L-BFGS two-loop cache traffic while accumulating partial sums in `f64` every 256 elements.
#[inline]
fn axpy_and_dot_f32(dir: &mut [f32], src_a: &[f32], scale: f32, src_b: &[f32]) -> f64 {
    let mut total = 0.0f64;
    let (d_blocks, d_tail) = dir.as_chunks_mut::<256>();
    let (a_blocks, a_tail) = src_a.as_chunks::<256>();
    let (b_blocks, b_tail) = src_b.as_chunks::<256>();
    for ((db, ab), bb) in d_blocks
        .iter_mut()
        .zip(a_blocks.iter())
        .zip(b_blocks.iter())
    {
        let mut s0 = [0.0f32; 8];
        let mut s1 = [0.0f32; 8];
        let d16 = db.as_chunks_mut::<16>().0;
        let a16 = ab.as_chunks::<16>().0;
        let b16 = bb.as_chunks::<16>().0;
        for ((dc, ac), bc) in d16.iter_mut().zip(a16.iter()).zip(b16.iter()) {
            for i in 0..8 {
                let v0 = scale.mul_add(ac[i], dc[i]);
                let v1 = scale.mul_add(ac[8 + i], dc[8 + i]);
                dc[i] = v0;
                dc[8 + i] = v1;
                s0[i] = v0.mul_add(bc[i], s0[i]);
                s1[i] = v1.mul_add(bc[8 + i], s1[i]);
            }
        }
        for i in 0..8 {
            total += f64::from(s0[i]) + f64::from(s1[i]);
        }
    }
    for ((dv, &av), &bv) in d_tail.iter_mut().zip(a_tail.iter()).zip(b_tail.iter()) {
        let v = scale.mul_add(av, *dv);
        *dv = v;
        total += f64::from(v) * f64::from(bv);
    }
    total
}

/// Fused 16-wide AVX2 `dir *= scale` and `dot(dir, src_b)` in a single memory pass.
#[inline]
fn scale_and_dot_f32(dir: &mut [f32], scale: f32, src_b: &[f32]) -> f64 {
    let mut total = 0.0f64;
    let (d_blocks, d_tail) = dir.as_chunks_mut::<256>();
    let (b_blocks, b_tail) = src_b.as_chunks::<256>();
    for (db, bb) in d_blocks.iter_mut().zip(b_blocks.iter()) {
        let mut s0 = [0.0f32; 8];
        let mut s1 = [0.0f32; 8];
        let d16 = db.as_chunks_mut::<16>().0;
        let b16 = bb.as_chunks::<16>().0;
        for (dc, bc) in d16.iter_mut().zip(b16.iter()) {
            for i in 0..8 {
                let v0 = dc[i] * scale;
                let v1 = dc[8 + i] * scale;
                dc[i] = v0;
                dc[8 + i] = v1;
                s0[i] = v0.mul_add(bc[i], s0[i]);
                s1[i] = v1.mul_add(bc[8 + i], s1[i]);
            }
        }
        for i in 0..8 {
            total += f64::from(s0[i]) + f64::from(s1[i]);
        }
    }
    for (dv, &bv) in d_tail.iter_mut().zip(b_tail.iter()) {
        let v = *dv * scale;
        *dv = v;
        total += f64::from(v) * f64::from(bv);
    }
    total
}

/// Fused 16-wide AVX2 `dir = -grad` and `dot(dir, src_b)` in a single memory pass.
#[inline]
fn neg_copy_and_dot_f32(dir: &mut [f32], grad: &[f32], src_b: &[f32]) -> f64 {
    let mut total = 0.0f64;
    let (d_blocks, d_tail) = dir.as_chunks_mut::<256>();
    let (g_blocks, g_tail) = grad.as_chunks::<256>();
    let (b_blocks, b_tail) = src_b.as_chunks::<256>();
    for ((db, gb), bb) in d_blocks
        .iter_mut()
        .zip(g_blocks.iter())
        .zip(b_blocks.iter())
    {
        let mut s0 = [0.0f32; 8];
        let mut s1 = [0.0f32; 8];
        let d16 = db.as_chunks_mut::<16>().0;
        let g16 = gb.as_chunks::<16>().0;
        let b16 = bb.as_chunks::<16>().0;
        for ((dc, gc), bc) in d16.iter_mut().zip(g16.iter()).zip(b16.iter()) {
            for i in 0..8 {
                let v0 = -gc[i];
                let v1 = -gc[8 + i];
                dc[i] = v0;
                dc[8 + i] = v1;
                s0[i] = v0.mul_add(bc[i], s0[i]);
                s1[i] = v1.mul_add(bc[8 + i], s1[i]);
            }
        }
        for i in 0..8 {
            total += f64::from(s0[i]) + f64::from(s1[i]);
        }
    }
    for ((dv, &gv), &bv) in d_tail.iter_mut().zip(g_tail.iter()).zip(b_tail.iter()) {
        let v = -gv;
        *dv = v;
        total += f64::from(v) * f64::from(bv);
    }
    total
}

/// Fused 16-wide AVX2 `dst = x + step * dir` and `sum(dst * dst)` in a single memory pass.
#[inline]
fn trial_step_and_norm_sq_f32(dst: &mut [f32], x: &[f32], dir: &[f32], step: f32) -> f64 {
    let mut total = 0.0f64;
    let (o_blocks, o_tail) = dst.as_chunks_mut::<256>();
    let (x_blocks, x_tail) = x.as_chunks::<256>();
    let (d_blocks, d_tail) = dir.as_chunks::<256>();
    for ((ob, xb), db) in o_blocks
        .iter_mut()
        .zip(x_blocks.iter())
        .zip(d_blocks.iter())
    {
        let mut s0 = [0.0f32; 8];
        let mut s1 = [0.0f32; 8];
        let o16 = ob.as_chunks_mut::<16>().0;
        let x16 = xb.as_chunks::<16>().0;
        let d16 = db.as_chunks::<16>().0;
        for ((oc, xc), dc) in o16.iter_mut().zip(x16.iter()).zip(d16.iter()) {
            for i in 0..8 {
                let v0 = step.mul_add(dc[i], xc[i]);
                let v1 = step.mul_add(dc[8 + i], xc[8 + i]);
                oc[i] = v0;
                oc[8 + i] = v1;
                s0[i] = v0.mul_add(v0, s0[i]);
                s1[i] = v1.mul_add(v1, s1[i]);
            }
        }
        for i in 0..8 {
            total += f64::from(s0[i]) + f64::from(s1[i]);
        }
    }
    for ((ov, &xv), &dv) in o_tail.iter_mut().zip(x_tail.iter()).zip(d_tail.iter()) {
        let v = step.mul_add(dv, xv);
        *ov = v;
        total += f64::from(v) * f64::from(v);
    }
    total
}

/// Active-site L-BFGS curvature ring-buffer indices backed by flat 1D `f32` `PlmWorkerScratch` slabs
/// with exact `f64` curvature scalars and fused `axpy+dot` passes.
struct FlatLbfgsRing {
    dim: usize,
    len: usize,
    head: usize,
}

impl FlatLbfgsRing {
    #[inline]
    const fn new(dim: usize) -> Self {
        Self {
            dim,
            len: 0,
            head: 0,
        }
    }

    #[inline]
    const fn clear(&mut self) {
        self.len = 0;
    }

    /// Computes L-BFGS descent direction `dir[..dim]` AND returns `dg = dot(dir, grad)` directly
    /// using fused `axpy + dot` passes and cached `gamma_hist` (`~50%` fewer memory passes).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "L-BFGS vector axpy updates use AVX2 f32 while alpha/beta/gamma/rho/dg scalars accumulate in f64"
    )]
    fn compute_direction_and_dg(
        &self,
        grad: &[f32],
        scratch_s: &[f32],
        scratch_y: &[f32],
        rho_hist: &[f64; PLMDCA_LBFGS_HISTORY],
        gamma_hist: &[f64; PLMDCA_LBFGS_HISTORY],
        dir: &mut [f32],
    ) -> f64 {
        let dim = self.dim;
        if self.len == 0 {
            return neg_copy_and_dot_f32(&mut dir[..dim], &grad[..dim], &grad[..dim]);
        }

        let mut alpha_buf = [0.0f64; PLMDCA_LBFGS_HISTORY];
        let newest = (self.head + PLMDCA_LBFGS_HISTORY - 1) % PLMDCA_LBFGS_HISTORY;
        let mut s_dot_dir = neg_copy_and_dot_f32(
            &mut dir[..dim],
            &grad[..dim],
            &scratch_s[newest * dim..(newest + 1) * dim],
        );

        for (back, alpha_slot) in alpha_buf.iter_mut().enumerate().take(self.len) {
            let slot = (self.head + PLMDCA_LBFGS_HISTORY - 1 - back) % PLMDCA_LBFGS_HISTORY;
            let a = rho_hist[slot] * s_dot_dir;
            *alpha_slot = a;
            let neg_a = (-a) as f32;
            let y_vec = &scratch_y[slot * dim..(slot + 1) * dim];
            if back + 1 < self.len {
                let next_slot =
                    (self.head + PLMDCA_LBFGS_HISTORY - 2 - back) % PLMDCA_LBFGS_HISTORY;
                let s_next = &scratch_s[next_slot * dim..(next_slot + 1) * dim];
                s_dot_dir = axpy_and_dot_f32(&mut dir[..dim], y_vec, neg_a, s_next);
            } else {
                for (d, &yv) in dir[..dim].iter_mut().zip(y_vec.iter()) {
                    *d = neg_a.mul_add(yv, *d);
                }
            }
        }

        let gamma = gamma_hist[newest] as f32;
        let oldest = (self.head + PLMDCA_LBFGS_HISTORY - self.len) % PLMDCA_LBFGS_HISTORY;
        let mut y_dot_dir = scale_and_dot_f32(
            &mut dir[..dim],
            gamma,
            &scratch_y[oldest * dim..(oldest + 1) * dim],
        );

        let mut dg = 0.0f64;
        for fwd in (0..self.len).rev() {
            let slot = (self.head + PLMDCA_LBFGS_HISTORY - 1 - fwd) % PLMDCA_LBFGS_HISTORY;
            let beta = rho_hist[slot] * y_dot_dir;
            let coeff = (alpha_buf[fwd] - beta) as f32;
            let s_vec = &scratch_s[slot * dim..(slot + 1) * dim];
            if fwd > 0 {
                let next_slot = (self.head + PLMDCA_LBFGS_HISTORY - fwd) % PLMDCA_LBFGS_HISTORY;
                let y_next = &scratch_y[next_slot * dim..(next_slot + 1) * dim];
                y_dot_dir = axpy_and_dot_f32(&mut dir[..dim], s_vec, coeff, y_next);
            } else {
                dg = axpy_and_dot_f32(&mut dir[..dim], s_vec, coeff, &grad[..dim]);
            }
        }
        dg
    }

    fn push_pair(
        &mut self,
        x: &[f32],
        x_next: &[f32],
        grad: &[f32],
        g_next: &[f32],
        scratch: &mut PlmWorkerScratch,
    ) {
        let dim = self.dim;
        let slot = self.head;
        let s_vec = &mut scratch.s_hist[slot * dim..(slot + 1) * dim];
        let y_vec = &mut scratch.y_hist[slot * dim..(slot + 1) * dim];
        let mut sy = 0.0f64;
        let mut ss = 0.0f64;
        let mut yy = 0.0f64;

        let (sb_all, s_tail) = s_vec.as_chunks_mut::<256>();
        let (yb_all, y_tail) = y_vec.as_chunks_mut::<256>();
        let (xb_all, x_tail) = x.as_chunks::<256>();
        let (xnb_all, xn_tail) = x_next.as_chunks::<256>();
        let (gb_all, g_tail) = grad.as_chunks::<256>();
        let (gnb_all, gn_tail) = g_next.as_chunks::<256>();

        for (((((sb, yb), xb), xnb), gb), gnb) in sb_all
            .iter_mut()
            .zip(yb_all.iter_mut())
            .zip(xb_all.iter())
            .zip(xnb_all.iter())
            .zip(gb_all.iter())
            .zip(gnb_all.iter())
        {
            let mut b_sy = [0.0f32; 8];
            let mut b_ss = [0.0f32; 8];
            let mut b_yy = [0.0f32; 8];
            let s8 = sb.as_chunks_mut::<8>().0;
            let y8 = yb.as_chunks_mut::<8>().0;
            let x8 = xb.as_chunks::<8>().0;
            let xn8 = xnb.as_chunks::<8>().0;
            let g8 = gb.as_chunks::<8>().0;
            let gn8 = gnb.as_chunks::<8>().0;
            for (((((sc, yc), xc), xnc), gc), gnc) in s8
                .iter_mut()
                .zip(y8.iter_mut())
                .zip(x8.iter())
                .zip(xn8.iter())
                .zip(g8.iter())
                .zip(gn8.iter())
            {
                for i in 0..8 {
                    let ds = xnc[i] - xc[i];
                    let dy = gnc[i] - gc[i];
                    sc[i] = ds;
                    yc[i] = dy;
                    b_sy[i] = ds.mul_add(dy, b_sy[i]);
                    b_ss[i] = ds.mul_add(ds, b_ss[i]);
                    b_yy[i] = dy.mul_add(dy, b_yy[i]);
                }
            }
            for i in 0..8 {
                sy += f64::from(b_sy[i]);
                ss += f64::from(b_ss[i]);
                yy += f64::from(b_yy[i]);
            }
        }
        for i in 0..s_tail.len() {
            let ds = xn_tail[i] - x_tail[i];
            let dy = gn_tail[i] - g_tail[i];
            s_tail[i] = ds;
            y_tail[i] = dy;
            let ds64 = f64::from(ds);
            let dy64 = f64::from(dy);
            sy += ds64 * dy64;
            ss += ds64 * ds64;
            yy += dy64 * dy64;
        }

        let curv_floor = 1e-12 * ss.sqrt() * yy.sqrt();
        if sy.is_finite() && sy > curv_floor {
            scratch.rho_hist[slot] = 1.0 / sy;
            scratch.gamma_hist[slot] = if yy > 1e-24 { sy / yy } else { 1.0 };
            self.head = (self.head + 1) % PLMDCA_LBFGS_HISTORY;
            if self.len < PLMDCA_LBFGS_HISTORY {
                self.len += 1;
            }
        }
    }
}

/// Computes exact `f64` softmax negative log-pseudolikelihood contribution + `f32` residual row
/// from register-resident `logit_row: &[f32; W]` (`0` intermediate logit-slab memory traffic).
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Softmax residuals feed L2-resident f32 backward SpMM while objective & g_h accumulate in exact f64"
)]
fn plm_row_softmax_and_residual<const W: usize>(
    ctx: &PlmSiteEvalCtx<'_>,
    m: usize,
    target_c: usize,
    logit_row: &[f32; W],
    res_row: &mut [f32; W],
    g_h: &mut [f64; PLM_MAX_PADDED_WIDTH],
) -> Option<f64> {
    let c_i = ctx.c_i;
    let w_m = ctx.raw_weights[m];
    let mut scaled_s = [0.0f64; POTTS_ALPHABET_Q];

    let mut max_s = f64::NEG_INFINITY;
    for c in 0..c_i {
        let s_c = f64::from(logit_row[c]).mul_add(ctx.inv_sqrt_mu[c], ctx.ln_mu[c]);
        scaled_s[c] = s_c;
        if s_c > max_s {
            max_s = s_c;
        }
    }
    if !max_s.is_finite() {
        return None;
    }
    let z_target = scaled_s[target_c] - ctx.ln_mu[target_c];

    let mut sum_exp = 0.0f64;
    for slot in scaled_s.iter_mut().take(c_i) {
        let e = (*slot - max_s).exp();
        *slot = e;
        sum_exp += e;
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return None;
    }
    let log_z = max_s + sum_exp.ln();
    let w_over_z = w_m / sum_exp;
    let row_obj = w_m * (log_z - z_target);

    for c in 0..c_i {
        let r_c = scaled_s[c] * w_over_z * ctx.inv_sqrt_mu[c];
        res_row[c] = r_c as f32;
        g_h[c] += r_c;
    }
    let target_sub = w_m * ctx.inv_sqrt_mu[target_c];
    let r_target = scaled_s[target_c].mul_add(w_over_z, -w_m) * ctx.inv_sqrt_mu[target_c];
    res_row[target_c] = r_target as f32;
    g_h[target_c] -= target_sub;
    for slot in &mut res_row[c_i..W] {
        *slot = 0.0;
    }
    Some(row_obj)
}

/// Register-resident zero-store 2-row-paired AVX2 forward pass + `f64` softmax & `L2` objective
/// (`x_8192` fast path eliminates per-posting bounds checks under `unsafe_code = "deny"`,
/// interleaves `acc0`/`acc1` to break the 3-cycle `vaddps` latency chain, and reuses L1d lines
/// across adjacent lexicographically-sorted rows; `INV-PLMDCA-SIMD-TILE-SCRATCH-2`).
fn eval_plm_site_obj_and_residuals<const W: usize>(
    ctx: &PlmSiteEvalCtx<'_>,
    x: &[f32],
    reg_penalty: f64,
    res_buf: &mut [f32],
    g_h: &mut [f64; PLM_MAX_PADDED_WIDTH],
) -> Option<f64> {
    let k = ctx.table.k;
    let site = ctx.site;
    let m_unique = ctx.table.m_unique;
    let total_feats = ctx.table.total_feats;
    let x_chunks = x.as_chunks::<W>().0;
    let x_h = x_chunks[0];
    let res_chunks = res_buf.as_chunks_mut::<W>().0;
    g_h[..W].fill(0.0);

    let mut obj = reg_penalty;
    if total_feats < PLM_FAST_FEAT_SLOTS
        && let Ok(x_8192) =
            <&[[f32; W]; PLM_FAST_FEAT_SLOTS]>::try_from(&x_chunks[..PLM_FAST_FEAT_SLOTS])
    {
        let (res_pairs, res_rem) = res_chunks[..m_unique].as_chunks_mut::<2>();
        for (pair_idx, [res_row0, res_row1]) in res_pairs.iter_mut().enumerate() {
            let m0 = pair_idx * 2;
            let m1 = m0 + 1;
            let r_base0 = m0 * k;
            let r_base1 = m1 * k;
            let rf0 = &ctx.table.row_feats_plus1[r_base0..r_base0 + k];
            let rf1 = &ctx.table.row_feats_plus1[r_base1..r_base1 + k];
            let mut acc0 = x_h;
            let mut acc1 = x_h;
            for (&f0, &f1) in rf0[..site].iter().zip(rf1[..site].iter()) {
                let xf0 = &x_8192[usize::from(f0) & (PLM_FAST_FEAT_SLOTS - 1)];
                let xf1 = &x_8192[usize::from(f1) & (PLM_FAST_FEAT_SLOTS - 1)];
                for c in 0..W {
                    acc0[c] += xf0[c];
                }
                for c in 0..W {
                    acc1[c] += xf1[c];
                }
            }
            for (&f0, &f1) in rf0[site + 1..].iter().zip(rf1[site + 1..].iter()) {
                let xf0 = &x_8192[usize::from(f0) & (PLM_FAST_FEAT_SLOTS - 1)];
                let xf1 = &x_8192[usize::from(f1) & (PLM_FAST_FEAT_SLOTS - 1)];
                for c in 0..W {
                    acc0[c] += xf0[c];
                }
                for c in 0..W {
                    acc1[c] += xf1[c];
                }
            }
            let tc0 = usize::from(ctx.table.row_targets[r_base0 + site]);
            let tc1 = usize::from(ctx.table.row_targets[r_base1 + site]);
            obj += plm_row_softmax_and_residual::<W>(ctx, m0, tc0, &acc0, res_row0, g_h)?;
            obj += plm_row_softmax_and_residual::<W>(ctx, m1, tc1, &acc1, res_row1, g_h)?;
        }
        if let Some(res_last) = res_rem.first_mut() {
            let m = m_unique - 1;
            let r_base = m * k;
            let r_feats = &ctx.table.row_feats_plus1[r_base..r_base + k];
            let mut acc = x_h;
            for &f1 in &r_feats[..site] {
                let xf = &x_8192[usize::from(f1) & (PLM_FAST_FEAT_SLOTS - 1)];
                for c in 0..W {
                    acc[c] += xf[c];
                }
            }
            for &f1 in &r_feats[site + 1..] {
                let xf = &x_8192[usize::from(f1) & (PLM_FAST_FEAT_SLOTS - 1)];
                for c in 0..W {
                    acc[c] += xf[c];
                }
            }
            let tc = usize::from(ctx.table.row_targets[r_base + site]);
            obj += plm_row_softmax_and_residual::<W>(ctx, m, tc, &acc, res_last, g_h)?;
        }
    } else {
        for (m, res_row) in res_chunks.iter_mut().enumerate().take(m_unique) {
            let r_base = m * k;
            let r_feats = &ctx.table.row_feats_plus1[r_base..r_base + k];
            let mut acc = x_h;
            for &f1 in &r_feats[..site] {
                let xf = &x_chunks[usize::from(f1)];
                for c in 0..W {
                    acc[c] += xf[c];
                }
            }
            for &f1 in &r_feats[site + 1..] {
                let xf = &x_chunks[usize::from(f1)];
                for c in 0..W {
                    acc[c] += xf[c];
                }
            }
            let target_c = usize::from(ctx.table.row_targets[r_base + site]);
            obj += plm_row_softmax_and_residual::<W>(ctx, m, target_c, &acc, res_row, g_h)?;
        }
    }

    obj.is_finite().then_some(obj)
}

/// Zero-bounds-check L2-resident feature-outer backward pass (`m_unique <= 1024`), writing
/// each `grad_chunks[1 + f]` once in pure 256-bit AVX2 `f32` (`3` `%ymm` registers, zero stack
/// spills and zero scalar lane shuffles for `W = 24`).
#[inline]
fn plm_backward_range_1024<const W: usize>(
    table: &PlmFeatureTable,
    res_1024: &[[f32; W]; PLM_FAST_RESIDUAL_ROWS],
    x_chunks: &[[f32; W]],
    two_lj: f32,
    feat_range: core::ops::Range<usize>,
    grad_chunks: &mut [[f32; W]],
) {
    for f in feat_range {
        let r0 = table.feat_offsets[f] as usize;
        let r1 = table.feat_offsets[f + 1] as usize;
        let mut acc = [0.0f32; W];
        for &r_u16 in &table.feat_rows[r0..r1] {
            let row = &res_1024[usize::from(r_u16) & (PLM_FAST_RESIDUAL_ROWS - 1)];
            for c in 0..W {
                acc[c] += row[c];
            }
        }
        let xv = &x_chunks[1 + f];
        let gv = &mut grad_chunks[1 + f];
        for c in 0..W {
            gv[c] = two_lj * xv[c] + acc[c];
        }
    }
}

/// General feature-outer backward accumulation fallback when `m_unique > 1024`.
#[inline]
fn plm_backward_range_general<const W: usize>(
    table: &PlmFeatureTable,
    res_chunks: &[[f32; W]],
    x_chunks: &[[f32; W]],
    two_lj: f32,
    feat_range: core::ops::Range<usize>,
    grad_chunks: &mut [[f32; W]],
) {
    for f in feat_range {
        let r0 = table.feat_offsets[f] as usize;
        let r1 = table.feat_offsets[f + 1] as usize;
        let mut acc = [0.0f32; W];
        for &r_u16 in &table.feat_rows[r0..r1] {
            let row = &res_chunks[usize::from(r_u16)];
            for c in 0..W {
                acc[c] += row[c];
            }
        }
        let xv = &x_chunks[1 + f];
        let gv = &mut grad_chunks[1 + f];
        for c in 0..W {
            gv[c] = two_lj * xv[c] + acc[c];
        }
    }
}

/// Computes the analytical gradient from L2-resident cached `f32` residuals in `res_buf`
/// using single-write feature-outer `SpMM` and returns `||grad||^2` in `f64`
/// (`INV-PLMDCA-SIMD-TILE-SCRATCH-2`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Gradient components are stored in AVX2 f32 while local-field g_h accumulates in f64"
)]
fn plm_site_backward_from_residuals<const W: usize>(
    ctx: &PlmSiteEvalCtx<'_>,
    x: &[f32],
    res_buf: &[f32],
    g_h: &[f64; PLM_MAX_PADDED_WIDTH],
    grad: &mut [f32],
) -> f64 {
    let total_feats = ctx.table.total_feats;
    let two_lh = 2.0 * ctx.lambda_h;
    let two_lj = (2.0 * ctx.lambda_j) as f32;
    let x_chunks = x.as_chunks::<W>().0;
    let grad_chunks = grad.as_chunks_mut::<W>().0;

    for c in 0..ctx.c_i {
        grad_chunks[0][c] = (g_h[c] + two_lh * f64::from(x_chunks[0][c])) as f32;
    }
    for slot in &mut grad_chunks[0][ctx.c_i..W] {
        *slot = 0.0;
    }
    for gv in &mut grad_chunks[(1 + ctx.f_start)..=ctx.f_end] {
        *gv = [0.0f32; W];
    }

    let res_chunks = res_buf.as_chunks::<W>().0;
    if ctx.table.m_unique <= PLM_FAST_RESIDUAL_ROWS
        && let Ok(res_1024) =
            <&[[f32; W]; PLM_FAST_RESIDUAL_ROWS]>::try_from(&res_chunks[..PLM_FAST_RESIDUAL_ROWS])
    {
        plm_backward_range_1024::<W>(
            ctx.table,
            res_1024,
            x_chunks,
            two_lj,
            0..ctx.f_start,
            grad_chunks,
        );
        plm_backward_range_1024::<W>(
            ctx.table,
            res_1024,
            x_chunks,
            two_lj,
            ctx.f_end..total_feats,
            grad_chunks,
        );
    } else {
        plm_backward_range_general::<W>(
            ctx.table,
            res_chunks,
            x_chunks,
            two_lj,
            0..ctx.f_start,
            grad_chunks,
        );
        plm_backward_range_general::<W>(
            ctx.table,
            res_chunks,
            x_chunks,
            two_lj,
            ctx.f_end..total_feats,
            grad_chunks,
        );
    }
    norm_sq_f32(grad)
}

/// Initializes local fields `x[0..c_i]` at the regularized 21-state empirical log-frequencies
/// (centered to zero sum, tail lanes `c_i..W` strictly `0.0`) and returns `||h||^2`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Warm-start local fields are computed in exact f64 and stored into AVX2 f32 parameter vector"
)]
fn init_plm_site_fields(
    table: &PlmFeatureTable,
    raw_weights: &[f64],
    site: usize,
    c_i: usize,
    x: &mut [f32],
) -> f64 {
    let k = table.k;
    let mut cls_w = [0.0f64; POTTS_ALPHABET_Q];
    let mut total_w = 0.0f64;
    for (m, &w_m) in raw_weights.iter().enumerate().take(table.m_unique) {
        let tc = usize::from(table.row_targets[m * k + site]);
        cls_w[tc] += w_m;
        total_w += w_m;
    }
    let pseudo = 1e-3 * total_w.max(1.0) / (POTTS_ALPHABET_Q as f64);
    let mut log_f = [0.0f64; POTTS_ALPHABET_Q];
    let mut mean_21 = 0.0f64;
    for c in 0..c_i {
        let mu = f64::from(table.col_class_mults[site][c]);
        let per_state_f = (cls_w[c] / mu) + pseudo;
        let lf = per_state_f.ln();
        log_f[c] = lf;
        mean_21 += mu * lf;
    }
    mean_21 /= POTTS_ALPHABET_Q as f64;
    let mut h_sq = 0.0f64;
    for c in 0..c_i {
        let mu = f64::from(table.col_class_mults[site][c]);
        let v = ((log_f[c] - mean_21) * mu.sqrt()) as f32;
        x[c] = v;
        h_sq += f64::from(v) * f64::from(v);
    }
    h_sq
}

/// Bundled current-point state for one objective-only Armijo backtracking line search.
struct PlmLineSearchInput<'a> {
    x: &'a [f32],
    dir: &'a [f32],
    obj: f64,
    dg: f64,
    initial_step: f64,
}

/// Performs one objective-only Armijo backtracking line search along descent direction `dir`,
/// running zero backward passes on rejected steps and returning `(next_obj, next_g_norm_sq)`
/// directly from cached `res_buf` residuals on the accepted step (`INV-PLMDCA-SIMD-TILE-SCRATCH-2`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "Armijo trial step updates AVX2 f32 parameter vector while objective and Armijo test stay in f64"
)]
fn plm_armijo_line_search<const W: usize>(
    ctx: &PlmSiteEvalCtx<'_>,
    input: &PlmLineSearchInput<'_>,
    scratch: &mut PlmWorkerScratch,
    dim: usize,
) -> Option<(f64, f64)> {
    let mut step = input.initial_step;
    for _trial in 0..12 {
        let step_f32 = step as f32;
        let mut h_sq = 0.0f64;
        for c in 0..W {
            let v = step_f32.mul_add(input.dir[c], input.x[c]);
            scratch.x_next[c] = v;
            h_sq += f64::from(v) * f64::from(v);
        }
        let j_sq = trial_step_and_norm_sq_f32(
            &mut scratch.x_next[W..dim],
            &input.x[W..dim],
            &input.dir[W..dim],
            step_f32,
        );
        let reg_penalty = ctx.lambda_h * h_sq + ctx.lambda_j * j_sq;
        if let Some(cand_obj) = eval_plm_site_obj_and_residuals::<W>(
            ctx,
            &scratch.x_next,
            reg_penalty,
            &mut scratch.res_buf,
            &mut scratch.g_h,
        ) && cand_obj <= input.obj + 1e-4 * step * input.dg
        {
            let g_norm_sq = plm_site_backward_from_residuals::<W>(
                ctx,
                &scratch.x_next[..dim],
                &scratch.res_buf,
                &scratch.g_h,
                &mut scratch.g_next[..dim],
            );
            return Some((cand_obj, g_norm_sq));
        }
        step *= 0.5;
    }
    None
}

/// Computes L-BFGS two-loop descent direction `scratch.dir[..dim]` (falling back to steepest
/// descent when curvature breaks down) and returns `(dg, initial_step)`.
fn lbfgs_prepare_descent_step(
    history: &mut FlatLbfgsRing,
    scratch: &mut PlmWorkerScratch,
    dim: usize,
    g_norm_sq: f64,
) -> Option<(f64, f64)> {
    let mut dg = history.compute_direction_and_dg(
        &scratch.grad[..dim],
        &scratch.s_hist,
        &scratch.y_hist,
        &scratch.rho_hist,
        &scratch.gamma_hist,
        &mut scratch.dir[..dim],
    );
    if !dg.is_finite() || dg >= 0.0 {
        history.clear();
        for (d, &g) in scratch.dir[..dim]
            .iter_mut()
            .zip(scratch.grad[..dim].iter())
        {
            *d = -g;
        }
        dg = -g_norm_sq;
        if !dg.is_finite() || dg >= 0.0 {
            return None;
        }
    }
    let initial_step = if history.len == 0 {
        let d_norm = g_norm_sq.sqrt();
        if d_norm > 1.0 { 1.0 / d_norm } else { 1.0 }
    } else {
        1.0
    };
    Some((dg, initial_step))
}

/// Solves one independent site `i` subproblem at compile-time padded stride `W in {4, 8, 16, 24}`
/// reusing `scratch` (`0` per-site L-BFGS heap allocations).
fn lbfgs_solve_plm_site_width<const W: usize>(
    ctx: &PlmSiteEvalCtx<'_>,
    scratch: &mut PlmWorkerScratch,
) -> Option<SitePlmSolution> {
    let dim = (1 + ctx.table.total_feats) * W;
    scratch.x[..dim].fill(0.0);
    let h0_sq = init_plm_site_fields(
        ctx.table,
        ctx.raw_weights,
        ctx.site,
        ctx.c_i,
        &mut scratch.x[..dim],
    );

    let mut obj = eval_plm_site_obj_and_residuals::<W>(
        ctx,
        &scratch.x,
        ctx.lambda_h * h0_sq,
        &mut scratch.res_buf,
        &mut scratch.g_h,
    )?;
    let mut g_norm_sq = plm_site_backward_from_residuals::<W>(
        ctx,
        &scratch.x[..dim],
        &scratch.res_buf,
        &scratch.g_h,
        &mut scratch.grad[..dim],
    );

    let g0_norm = g_norm_sq.sqrt();
    let tol = PLMDCA_GRAD_TOL * g0_norm.max(1.0);
    if g0_norm <= tol {
        return Some(unpack_site_plm_solution::<W>(
            &scratch.x[..dim],
            &ctx.inv_sqrt_mu,
            ctx.c_i,
            ctx.table.total_feats,
        ));
    }

    let mut history = FlatLbfgsRing::new(dim);
    for _iter in 0..PLMDCA_MAX_LBFGS_ITERS {
        let Some((dg, initial_step)) =
            lbfgs_prepare_descent_step(&mut history, scratch, dim, g_norm_sq)
        else {
            break;
        };
        let x_cur = core::mem::take(&mut scratch.x);
        let dir_cur = core::mem::take(&mut scratch.dir);
        let next_step = plm_armijo_line_search::<W>(
            ctx,
            &PlmLineSearchInput {
                x: &x_cur[..dim],
                dir: &dir_cur[..dim],
                obj,
                dg,
                initial_step,
            },
            scratch,
            dim,
        );
        scratch.x = x_cur;
        scratch.dir = dir_cur;
        let Some((next_obj, next_g_norm_sq)) = next_step else {
            break;
        };

        let x_cur = core::mem::take(&mut scratch.x);
        let x_nxt = core::mem::take(&mut scratch.x_next);
        let g_cur = core::mem::take(&mut scratch.grad);
        let g_nxt = core::mem::take(&mut scratch.g_next);
        history.push_pair(
            &x_cur[..dim],
            &x_nxt[..dim],
            &g_cur[..dim],
            &g_nxt[..dim],
            scratch,
        );
        scratch.x = x_nxt;
        scratch.x_next = x_cur;
        scratch.grad = g_nxt;
        scratch.g_next = g_cur;
        obj = next_obj;
        g_norm_sq = next_g_norm_sq;

        let g_norm = g_norm_sq.sqrt();
        if !g_norm.is_finite() {
            return None;
        }
        if g_norm <= tol {
            break;
        }
    }

    Some(unpack_site_plm_solution::<W>(
        &scratch.x[..dim],
        &ctx.inv_sqrt_mu,
        ctx.c_i,
        ctx.table.total_feats,
    ))
}

/// Dispatches site `i` to the exact compile-time padded SIMD width `W in {4, 8, 16, 24}`
/// reusing the worker's `PlmWorkerScratch`.
fn lbfgs_solve_plm_site(
    table: &PlmFeatureTable,
    raw_weights: &[f64],
    site: usize,
    lambda_h: f64,
    lambda_j: f64,
    scratch: &mut PlmWorkerScratch,
) -> Option<SitePlmSolution> {
    let c_i = usize::from(table.col_classes[site]);
    if c_i == 0 || c_i > POTTS_ALPHABET_Q {
        return None;
    }
    let mut inv_sqrt_mu = [0.0f64; POTTS_ALPHABET_Q];
    let mut ln_mu = [0.0f64; POTTS_ALPHABET_Q];
    for c in 0..c_i {
        let mu = f64::from(table.col_class_mults[site][c]);
        inv_sqrt_mu[c] = 1.0 / mu.sqrt();
        ln_mu[c] = mu.ln();
    }
    let ctx = PlmSiteEvalCtx {
        table,
        raw_weights,
        site,
        c_i,
        f_start: table.col_feat_offsets[site],
        f_end: table.col_feat_offsets[site + 1],
        lambda_h,
        lambda_j,
        inv_sqrt_mu,
        ln_mu,
    };

    match padded_plm_width(c_i) {
        4 => lbfgs_solve_plm_site_width::<4>(&ctx, scratch),
        8 => lbfgs_solve_plm_site_width::<8>(&ctx, scratch),
        16 => lbfgs_solve_plm_site_width::<16>(&ctx, scratch),
        _ => lbfgs_solve_plm_site_width::<24>(&ctx, scratch),
    }
}

fn unpack_site_plm_solution<const W: usize>(
    x: &[f32],
    inv_sqrt_mu: &[f64; POTTS_ALPHABET_Q],
    c_i: usize,
    total_feats: usize,
) -> SitePlmSolution {
    let mut h_cls = [0.0f64; POTTS_ALPHABET_Q];
    for c in 0..c_i {
        h_cls[c] = f64::from(x[c]) * inv_sqrt_mu[c];
    }
    let mut j_flat = vec![0.0f64; total_feats * c_i];
    for feat in 0..total_feats {
        let src_base = (1 + feat) * W;
        let dst_base = feat * c_i;
        for c in 0..c_i {
            j_flat[dst_base + c] = f64::from(x[src_base + c]) * inv_sqrt_mu[c];
        }
    }
    SitePlmSolution { h_cls, j_flat, c_i }
}

/// Process-wide global helper-thread counter preventing quadratic OS thread storms under
/// concurrent server requests or nested `rayon::par_iter()` loops (`INV-PLMDCA-LPT-THREADS-3`).
#[cfg(not(target_arch = "wasm32"))]
static ACTIVE_PLMDCA_HELPERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Returns the authoritative live `plmDCA` helper-thread budget derived dynamically from
/// `rayon::current_num_threads()` (honoring CLI `--threads N`, `init_rayon_pool`,
/// `RAYON_NUM_THREADS`, `pvault.toml`, and scoped `rayon::ThreadPool::install`;
/// `INV-PLMDCA-LPT-THREADS-3`).
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn live_plmdca_helper_budget() -> usize {
    rayon::current_num_threads()
        .clamp(1, PLMDCA_MAX_GLOBAL_WORKERS)
        .saturating_sub(1)
}

/// Panic-safe RAII permit reserving `granted` process-wide `plmDCA` helper-thread slots.
#[cfg(not(target_arch = "wasm32"))]
struct PlmDcaWorkerPermit {
    granted: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl PlmDcaWorkerPermit {
    fn acquire(desired: usize, cap: usize) -> Self {
        use std::sync::atomic::Ordering;
        if desired == 0 || cap == 0 {
            return Self { granted: 0 };
        }
        let mut cur = ACTIVE_PLMDCA_HELPERS.load(Ordering::Acquire);
        loop {
            let avail = cap.saturating_sub(cur);
            let take = desired.min(avail);
            if take == 0 {
                return Self { granted: 0 };
            }
            match ACTIVE_PLMDCA_HELPERS.compare_exchange_weak(
                cur,
                cur + take,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Self { granted: take },
                Err(next) => cur = next,
            }
        }
    }

    fn release_unused(&mut self, count: usize) {
        use std::sync::atomic::Ordering;
        let rel = count.min(self.granted);
        if rel > 0 {
            self.granted -= rel;
            ACTIVE_PLMDCA_HELPERS.fetch_sub(rel, Ordering::Release);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PlmDcaWorkerPermit {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if self.granted > 0 {
            ACTIVE_PLMDCA_HELPERS.fetch_sub(self.granted, Ordering::Release);
        }
    }
}

/// Drains LPT-ordered site indices using a single reusable `PlmWorkerScratch`, returning all
/// solved `(site, SitePlmSolution)` pairs for this worker (or `None` on numerical failure).
#[cfg(not(target_arch = "wasm32"))]
fn drain_plm_worker_sites(
    table: &PlmFeatureTable,
    raw_weights: &[f64],
    dispatch_order: &[usize],
    next_idx: &std::sync::atomic::AtomicUsize,
    lambda_h: f64,
    lambda_j: f64,
) -> Option<Vec<(usize, SitePlmSolution)>> {
    use std::sync::atomic::Ordering;
    let k = dispatch_order.len();
    let mut scratch = PlmWorkerScratch::new(table);
    let mut local_out = Vec::new();
    loop {
        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
        if idx >= k {
            break;
        }
        let site = dispatch_order[idx];
        let sol = lbfgs_solve_plm_site(table, raw_weights, site, lambda_h, lambda_j, &mut scratch)?;
        local_out.push((site, sol));
    }
    Some(local_out)
}

/// Solves all `K` independent `plmDCA` site subproblems deterministically via LPT descending-`c_i`
/// scheduling, reusable per-worker `PlmWorkerScratch`, and live `rayon::current_num_threads()`
/// concurrency budgeting (`INV-PLMDCA-LPT-THREADS-3`), or sequentially on `wasm32`.
fn solve_plm_sites_bounded_parallel(
    table: &PlmFeatureTable,
    raw_weights: &[f64],
    lambda_h: f64,
    lambda_j: f64,
) -> Option<Vec<SitePlmSolution>> {
    let k = table.k;
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::atomic::AtomicUsize;

        let work_units = k.saturating_mul(table.m_unique);
        let cap = live_plmdca_helper_budget();
        let desired_helpers = if k >= 8 && work_units >= 1024 {
            (k - 1).min(cap)
        } else {
            0
        };
        let mut permit = PlmDcaWorkerPermit::acquire(desired_helpers, cap);
        if permit.granted > 0 {
            let mut dispatch_order: Vec<usize> = (0..k).collect();
            dispatch_order.sort_unstable_by(|&a, &b| {
                table.col_classes[b]
                    .cmp(&table.col_classes[a])
                    .then_with(|| a.cmp(&b))
            });
            let next_idx = AtomicUsize::new(0);
            let dispatch_ref = dispatch_order.as_slice();
            let next_ref = &next_idx;

            let (caller_res, worker_results) = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(permit.granted);
                let mut failed_spawns = 0usize;
                for _ in 0..permit.granted {
                    let spawned = std::thread::Builder::new()
                        .name("pvault-plmdca".to_owned())
                        .spawn_scoped(scope, move || {
                            drain_plm_worker_sites(
                                table,
                                raw_weights,
                                dispatch_ref,
                                next_ref,
                                lambda_h,
                                lambda_j,
                            )
                        });
                    match spawned {
                        Ok(h) => handles.push(h),
                        Err(_) => failed_spawns += 1,
                    }
                }
                if failed_spawns > 0 {
                    permit.release_unused(failed_spawns);
                }
                let caller = drain_plm_worker_sites(
                    table,
                    raw_weights,
                    dispatch_ref,
                    next_ref,
                    lambda_h,
                    lambda_j,
                );
                let mut joined = Vec::with_capacity(handles.len());
                for h in handles {
                    joined.push(h.join().ok().flatten());
                }
                (caller, joined)
            });

            let mut slots: Vec<Option<SitePlmSolution>> = (0..k).map(|_| None).collect();
            for (site, sol) in caller_res? {
                slots[site] = Some(sol);
            }
            for worker_batch in worker_results {
                for (site, sol) in worker_batch? {
                    slots[site] = Some(sol);
                }
            }
            let mut out = Vec::with_capacity(k);
            for slot in slots {
                out.push(slot?);
            }
            return Some(out);
        }
    }

    let mut scratch = PlmWorkerScratch::new(table);
    let mut out = Vec::with_capacity(k);
    for site in 0..k {
        out.push(lbfgs_solve_plm_site(
            table,
            raw_weights,
            site,
            lambda_h,
            lambda_j,
            &mut scratch,
        )?);
    }
    Some(out)
}

/// Computes the Ekeberg et al. (2013) Sec. III.C 20×20 non-gap re-centered Frobenius norm
/// directly from a 21-state zero-sum compact coupling block `j_zs21` (`c_u * c_v`).
fn plm_non_gap_frob_norm_20x20(
    table: &PlmFeatureTable,
    u: usize,
    v: usize,
    j_zs21: &[f64],
    c_v: usize,
) -> f64 {
    let inv_20 = 1.0 / (POTTS_NON_GAP_STATES as f64);
    let mut row_means = [0.0f64; POTTS_NON_GAP_STATES];
    let mut col_means = [0.0f64; POTTS_NON_GAP_STATES];
    let mut grand = 0.0f64;

    for (a, rm_slot) in row_means.iter_mut().enumerate().take(POTTS_NON_GAP_STATES) {
        let cu = usize::from(table.state_to_class[u * POTTS_ALPHABET_Q + a]);
        let row_base = cu * c_v;
        let mut r_sum = 0.0f64;
        for (b, cm_slot) in col_means.iter_mut().enumerate().take(POTTS_NON_GAP_STATES) {
            let cv = usize::from(table.state_to_class[v * POTTS_ALPHABET_Q + b]);
            let val = j_zs21[row_base + cv];
            r_sum += val;
            *cm_slot += val;
        }
        *rm_slot = r_sum * inv_20;
        grand += r_sum;
    }
    for cm in &mut col_means {
        *cm *= inv_20;
    }
    let grand_mean = grand * (inv_20 * inv_20);

    let mut frob_sq = 0.0f64;
    for (a, &rm) in row_means.iter().enumerate().take(POTTS_NON_GAP_STATES) {
        let cu = usize::from(table.state_to_class[u * POTTS_ALPHABET_Q + a]);
        let row_base = cu * c_v;
        for (b, &cm) in col_means.iter().enumerate().take(POTTS_NON_GAP_STATES) {
            let cv = usize::from(table.state_to_class[v * POTTS_ALPHABET_Q + b]);
            let centered = j_zs21[row_base + cv] - rm - cm + grand_mean;
            frob_sq += centered * centered;
        }
    }
    frob_sq.sqrt()
}

/// Reusable scratch arrays for per-pair 21-state `plmDCA` symmetrization & zero-sum projection.
struct PlmPairGaugeScratch {
    j_sym: [f64; POTTS_ALPHABET_Q * POTTS_ALPHABET_Q],
    j_zs21: [f64; POTTS_ALPHABET_Q * POTTS_ALPHABET_Q],
    row_means: [f64; POTTS_ALPHABET_Q],
    col_means: [f64; POTTS_ALPHABET_Q],
}

impl PlmPairGaugeScratch {
    fn new() -> Self {
        Self {
            j_sym: [0.0f64; POTTS_ALPHABET_Q * POTTS_ALPHABET_Q],
            j_zs21: [0.0f64; POTTS_ALPHABET_Q * POTTS_ALPHABET_Q],
            row_means: [0.0f64; POTTS_ALPHABET_Q],
            col_means: [0.0f64; POTTS_ALPHABET_Q],
        }
    }
}

/// Symmetrizes one upper-triangle pair `(u, v)`, projects onto the exact 21-state zero-sum gauge,
/// accumulates gauge-consistent shifts into `fields_21`, appends packed `f32` entries to `data`,
/// and returns its Ekeberg (2013) 20×20 non-gap Frobenius norm.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Finite zero-sum Potts coupling entry fits cleanly in f32"
)]
fn project_and_pack_plm_pair(
    table: &PlmFeatureTable,
    site_sols: &[SitePlmSolution],
    u: usize,
    v: usize,
    scratch: &mut PlmPairGaugeScratch,
    fields_21: &mut [[f64; POTTS_ALPHABET_Q]],
    data: &mut Vec<f32>,
) -> Option<f64> {
    let inv_q = 1.0 / (POTTS_ALPHABET_Q as f64);
    let c_u = usize::from(table.col_classes[u]);
    let c_v = usize::from(table.col_classes[v]);
    let obs_u = usize::from(table.col_obs_counts[u]);
    let obs_v = usize::from(table.col_obs_counts[v]);
    let feat_base_u = table.col_feat_offsets[u];
    let feat_base_v = table.col_feat_offsets[v];
    let sol_u = &site_sols[u];
    let sol_v = &site_sols[v];
    let mult_u = &table.col_class_mults[u];
    let mult_v = &table.col_class_mults[v];

    scratch.row_means[..c_u].fill(0.0);
    scratch.col_means[..c_v].fill(0.0);
    let mut grand = 0.0f64;

    for (cu, &mu_u_raw) in mult_u.iter().enumerate().take(c_u) {
        let mu_u = f64::from(mu_u_raw);
        let mut r_sum = 0.0f64;
        for (cv, &mu_v_raw) in mult_v.iter().enumerate().take(c_v) {
            let mu_v = f64::from(mu_v_raw);
            let j_uv = if cv < obs_v {
                sol_u.j_flat[(feat_base_v + cv) * sol_u.c_i + cu]
            } else {
                0.0
            };
            let j_vu = if cu < obs_u {
                sol_v.j_flat[(feat_base_u + cu) * sol_v.c_i + cv]
            } else {
                0.0
            };
            let sym = f64::midpoint(j_uv, j_vu);
            scratch.j_sym[cu * c_v + cv] = sym;
            r_sum += mu_v * sym;
            scratch.col_means[cv] += mu_u * sym;
        }
        scratch.row_means[cu] = r_sum * inv_q;
        grand += mu_u * r_sum;
    }
    for cm in &mut scratch.col_means[..c_v] {
        *cm *= inv_q;
    }
    let grand_mean = grand * (inv_q * inv_q);

    for cu in 0..c_u {
        let rm = scratch.row_means[cu];
        for cv in 0..c_v {
            let val = scratch.j_sym[cu * c_v + cv] - rm - scratch.col_means[cv] + grand_mean;
            scratch.j_zs21[cu * c_v + cv] = val;
            let val_f32 = val as f32;
            if !val_f32.is_finite() {
                return None;
            }
            data.push(val_f32);
        }
    }

    let (fu, fv) = {
        let (left, right) = fields_21.split_at_mut(v);
        (&mut left[u], &mut right[0])
    };
    for (a, (h_u, h_v)) in fu
        .iter_mut()
        .zip(fv.iter_mut())
        .enumerate()
        .take(POTTS_ALPHABET_Q)
    {
        let cu = usize::from(table.state_to_class[u * POTTS_ALPHABET_Q + a]);
        let cv = usize::from(table.state_to_class[v * POTTS_ALPHABET_Q + a]);
        *h_u += scratch.row_means[cu] - grand_mean;
        *h_v += scratch.col_means[cv] - grand_mean;
    }

    Some(plm_non_gap_frob_norm_20x20(
        table,
        u,
        v,
        &scratch.j_zs21,
        c_v,
    ))
}

/// Symmetrizes asymmetric `plmDCA` site solutions (`J_bar_uv = 0.5 * (J_uv^(u) + J_vu^(v)^T)`),
/// projects onto the exact 21-state zero-sum gauge (`J_uv^ZS21`, `h_u^ZS21`),
/// computes Ekeberg (2013) 20x20 non-gap Frobenius contact norms, and packs into flat 1D CSR
/// [`PottsCouplingStorage::CompactUpperCsr`].
#[expect(
    clippy::cast_possible_truncation,
    reason = "CSR offsets <= 32640 * 441 = 14.4M fit cleanly in u32"
)]
fn symmetrize_and_gauge_plm_solution(
    table: &PlmFeatureTable,
    site_sols: &[SitePlmSolution],
) -> Option<RawPottsSolution> {
    let k = table.k;
    let n_pairs = (k * (k - 1)) / 2;
    let inv_q = 1.0 / (POTTS_ALPHABET_Q as f64);

    let mut fields_21 = vec![[0.0f64; POTTS_ALPHABET_Q]; k];
    for (u, col_h) in fields_21.iter_mut().enumerate().take(k) {
        for (a, slot) in col_h.iter_mut().enumerate().take(POTTS_ALPHABET_Q) {
            let cu = usize::from(table.state_to_class[u * POTTS_ALPHABET_Q + a]);
            *slot = site_sols[u].h_cls[cu];
        }
    }

    let mut pair_offsets = Vec::with_capacity(n_pairs + 1);
    pair_offsets.push(0u32);
    let mut total_entries = 0usize;
    for u in 0..k {
        let cu = usize::from(table.col_classes[u]);
        for v in (u + 1)..k {
            total_entries += cu * usize::from(table.col_classes[v]);
            pair_offsets.push(total_entries as u32);
        }
    }

    let mut data = Vec::with_capacity(total_entries);
    let mut frob_raw = Vec::with_capacity(n_pairs);
    let mut scratch = PlmPairGaugeScratch::new();
    for u in 0..k {
        for v in (u + 1)..k {
            let frob = project_and_pack_plm_pair(
                table,
                site_sols,
                u,
                v,
                &mut scratch,
                &mut fields_21,
                &mut data,
            )?;
            frob_raw.push(frob);
        }
    }

    let mut fields_zs = Vec::with_capacity(k);
    let mut fields_gap_zs = Vec::with_capacity(k);
    for col_h in &fields_21 {
        let mean_21 = col_h.iter().copied().sum::<f64>() * inv_q;
        let mut h20 = [0.0f64; POTTS_NON_GAP_STATES];
        for (a, slot) in h20.iter_mut().enumerate().take(POTTS_NON_GAP_STATES) {
            *slot = col_h[a] - mean_21;
        }
        fields_zs.push(h20);
        fields_gap_zs.push(col_h[POTTS_NON_GAP_STATES] - mean_21);
    }

    Some(RawPottsSolution {
        fields_zs,
        fields_gap_zs,
        storage: PottsCouplingStorage::CompactUpperCsr {
            state_to_class: table.state_to_class.clone(),
            col_classes: table.col_classes.clone(),
            pair_offsets,
            data,
        },
        frob_raw,
    })
}

/// Solves a canonical 21-state asymmetric `L2`-regularized pseudolikelihood Potts model
/// (`plmDCA`, Ekeberg et al. 2013 *PRE* 87:012707; Hopf et al. 2017 *Nat. Biotechnol.* 35:128)
/// with `lambda_h = 0.01` and `lambda_J = 0.01 * (K - 1)`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Active column count K <= 256 fits losslessly in f64"
)]
fn solve_asymmetric_plmdca(msa: &WeightedUniqueActiveMsa, k: usize) -> Option<RawPottsSolution> {
    let table = PlmFeatureTable::build(msa, k)?;
    let lambda_h = PLMDCA_LAMBDA_H;
    let lambda_j = PLMDCA_LAMBDA_J_PER_COL * ((k.saturating_sub(1)) as f64);
    let site_sols = solve_plm_sites_bounded_parallel(&table, &msa.raw_weights, lambda_h, lambda_j)?;
    symmetrize_and_gauge_plm_solution(&table, &site_sols)
}

/// Applies Dunn et al. (2008) APC correction to Frobenius norms (with `K == 2` guard) and packs
/// the finalized solution into a compact `f32` [`PottsDirectCouplingModel`].
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Active column count K <= 256 fits cleanly in f64/u16, and finite zero-sum Potts parameters fit in f32"
)]
fn finalize_potts_model(
    raw: RawPottsSolution,
    active_cols: Vec<u16>,
    c_len: usize,
    pseudocount_lambda: f32,
    effective_neff: f32,
    regime: PottsSolverRegime,
) -> Option<PottsDirectCouplingModel> {
    let k = active_cols.len();
    let n_pairs = (k * (k - 1)) / 2;

    // Dunn et al. (2008) APC correction on off-diagonal Frobenius norms; when K == 2 only one
    // pair exists, so APC background is undefined and F_01^APC = F_01 (`INV-POTTS-MFDCA-3`).
    let mut frob_apc_f64 = vec![0.0f64; n_pairs];
    if k == 2 {
        frob_apc_f64[0] = raw.frob_raw[0];
    } else {
        let mut col_sums = vec![0.0f64; k];
        let mut total_offdiag = 0.0f64;
        for u in 0..k {
            for v in (u + 1)..k {
                let f = raw.frob_raw[upper_pair_index(u, v, k)];
                col_sums[u] += f;
                col_sums[v] += f;
                total_offdiag += 2.0 * f;
            }
        }
        let inv_col = 1.0 / ((k - 1) as f64);
        let mean_all = total_offdiag / ((k * (k - 1)) as f64);
        for u in 0..k {
            let mu = col_sums[u] * inv_col;
            for (v, &cs_v) in col_sums.iter().enumerate().take(k).skip(u + 1) {
                let mv = cs_v * inv_col;
                let idx = upper_pair_index(u, v, k);
                let apc = if mean_all > 1e-12 {
                    (mu * mv) / mean_all
                } else {
                    0.0
                };
                frob_apc_f64[idx] = raw.frob_raw[idx] - apc;
            }
        }
    }

    let mut fields_zs = Vec::with_capacity(k);
    for col_h in &raw.fields_zs {
        let mut out_h = [0.0f32; POTTS_NON_GAP_STATES];
        for (dst, &src) in out_h.iter_mut().zip(col_h.iter()) {
            let v = src as f32;
            if !v.is_finite() {
                return None;
            }
            *dst = v;
        }
        fields_zs.push(out_h);
    }

    let mut fields_gap_zs = Vec::with_capacity(raw.fields_gap_zs.len());
    for &src in &raw.fields_gap_zs {
        let v = src as f32;
        if !v.is_finite() {
            return None;
        }
        fields_gap_zs.push(v);
    }

    let mut frob_raw = Vec::with_capacity(n_pairs);
    let mut frob_apc = Vec::with_capacity(n_pairs);
    for (&raw_f, &apc_f) in raw.frob_raw.iter().zip(frob_apc_f64.iter()) {
        let fr = raw_f as f32;
        let fa = apc_f as f32;
        if !fr.is_finite() || !fa.is_finite() {
            return None;
        }
        frob_raw.push(fr);
        frob_apc.push(fa);
    }

    let mut col_to_active = vec![u16::MAX; c_len];
    for (slot, &col_u16) in active_cols.iter().enumerate() {
        if let Some(entry) = col_to_active.get_mut(usize::from(col_u16)) {
            *entry = slot as u16;
        }
    }

    Some(PottsDirectCouplingModel {
        regime,
        pseudocount_lambda,
        coupling_shrinkage: epistatic_neff_shrinkage_weight(effective_neff),
        active_cols,
        col_to_active,
        fields_zs,
        fields_gap_zs,
        storage: raw.storage,
        frob_raw,
        frob_apc,
    })
}

/// Core solver given a normalized `n_rows × K` active-column matrix and canonical sorted `active_cols`.
fn solve_potts_on_active_matrix(
    active_msa: &[u8],
    n_rows: usize,
    c_len: usize,
    effective_neff: f32,
    active_cols: Vec<u16>,
    cfg: PottsSolverConfig,
) -> PottsSolveOutcome {
    if !effective_neff.is_finite() || effective_neff < MIN_POTTS_EFFECTIVE_NEFF || n_rows < 2 {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedLowNeff);
    }
    if active_cols.len() > MAX_POTTS_ACTIVE_COLS {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedTooManyActiveCols);
    }
    if active_cols.len() < MIN_POTTS_ACTIVE_COLS {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedLowNeff);
    }
    if cfg.backend == PottsSolverBackend::ForcePrimalCholesky
        && active_cols.len() > MAX_PRIMAL_CHOLESKY_ACTIVE_COLS
    {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedTooManyActiveCols);
    }
    if !is_valid_potts_lambda(cfg.pseudocount_lambda) {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedSingular);
    }

    let k = active_cols.len();
    let Some(msa) = coalesce_and_weight_active_rows(active_msa, n_rows, k) else {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedLowNeff);
    };

    let (regime, raw_opt) = match cfg.backend {
        PottsSolverBackend::Auto | PottsSolverBackend::ForcePlmDca => (
            PottsSolverRegime::AsymmetricPlmDca,
            solve_asymmetric_plmdca(&msa, k),
        ),
        PottsSolverBackend::ForceDualWoodbury => {
            let lambda_f64 = f64::from(cfg.pseudocount_lambda);
            let freqs = accumulate_empirical_freqs(&msa, k, lambda_f64, false);
            (
                PottsSolverRegime::DualWoodbury,
                solve_dual_woodbury(&msa, &freqs, k, lambda_f64),
            )
        }
        PottsSolverBackend::ForcePrimalCholesky => {
            let lambda_f64 = f64::from(cfg.pseudocount_lambda);
            let freqs = accumulate_empirical_freqs(&msa, k, lambda_f64, true);
            (
                PottsSolverRegime::PrimalCholesky,
                solve_primal_cholesky(&freqs, k, lambda_f64),
            )
        }
    };
    let Some(raw) = raw_opt else {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedSingular);
    };
    match finalize_potts_model(
        raw,
        active_cols,
        c_len,
        cfg.pseudocount_lambda,
        effective_neff,
        regime,
    ) {
        Some(model) => PottsSolveOutcome::solved(model),
        None => PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedSingular),
    }
}

/// Validates and canonicalizes an explicit caller-supplied active-column slice (`< c_len`, sorted, deduped).
fn canonicalize_explicit_active_cols(
    active_cols: &[u16],
    c_len: usize,
) -> Result<Vec<u16>, PottsSolverRegime> {
    if active_cols.len() > MAX_POTTS_ACTIVE_COLS {
        return Err(PottsSolverRegime::AbstainedTooManyActiveCols);
    }
    let mut cols: Vec<u16> = active_cols
        .iter()
        .copied()
        .filter(|&c| usize::from(c) < c_len)
        .collect();
    cols.sort_unstable();
    cols.dedup();
    if cols.len() < MIN_POTTS_ACTIVE_COLS {
        return Err(PottsSolverRegime::AbstainedLowNeff);
    }
    Ok(cols)
}

/// Solves a clean-room CPU Potts (`mfDCA` / `GaussDCA`) model over explicit `active_cols` from a
/// flat row-major `n_rows × c_len` MSA matrix (`INV-POTTS-MFDCA-1..5`).
#[must_use]
pub fn solve_potts_from_active_cols_flat_msa(
    flat_msa: &[u8],
    n_rows: usize,
    c_len: usize,
    effective_neff: f32,
    active_cols: &[u16],
    cfg: PottsSolverConfig,
) -> PottsSolveOutcome {
    if !effective_neff.is_finite()
        || effective_neff < MIN_POTTS_EFFECTIVE_NEFF
        || c_len < MIN_POTTS_ACTIVE_COLS
        || n_rows < 2
        || n_rows.checked_mul(c_len) != Some(flat_msa.len())
    {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedLowNeff);
    }
    let cols = match canonicalize_explicit_active_cols(active_cols, c_len) {
        Ok(c) => c,
        Err(regime) => return PottsSolveOutcome::abstained(regime),
    };
    let active_msa = extract_active_cols_from_flat_msa(flat_msa, n_rows, c_len, &cols);
    solve_potts_on_active_matrix(&active_msa, n_rows, c_len, effective_neff, cols, cfg)
}

/// Solves a clean-room CPU Potts (`mfDCA` / `GaussDCA`) model by auto-selecting up to
/// `cfg.max_active_cols.min(256)` occupancy-filtered (`>= 50%`) polymorphic columns within
/// `cfg.column_scope` from a flat `n_rows × c_len` MSA.
#[must_use]
pub fn solve_potts_from_flat_msa(
    flat_msa: &[u8],
    n_rows: usize,
    c_len: usize,
    effective_neff: f32,
    cfg: PottsSolverConfig,
) -> PottsSolveOutcome {
    if !effective_neff.is_finite()
        || effective_neff < MIN_POTTS_EFFECTIVE_NEFF
        || c_len < MIN_POTTS_ACTIVE_COLS
        || n_rows < 2
        || n_rows.checked_mul(c_len) != Some(flat_msa.len())
    {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedLowNeff);
    }
    if cfg.max_active_cols > MAX_POTTS_ACTIVE_COLS {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedTooManyActiveCols);
    }
    let cols = select_potts_active_columns_from_flat_msa(
        flat_msa,
        n_rows,
        c_len,
        cfg.max_active_cols,
        cfg.column_scope,
    );
    if cols.len() < MIN_POTTS_ACTIVE_COLS {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedLowNeff);
    }
    let active_msa = extract_active_cols_from_flat_msa(flat_msa, n_rows, c_len, &cols);
    solve_potts_on_active_matrix(&active_msa, n_rows, c_len, effective_neff, cols, cfg)
}

/// Solves a clean-room CPU Potts (`mfDCA` / `GaussDCA`) model directly from hoisted
/// `col_residue_masks` (unpacking strictly active columns over `0..sampled_rows`).
#[must_use]
pub fn solve_potts_from_bitmasks(
    col_residue_masks: &[[SampledRowBitmask; 21]],
    sampled_rows: usize,
    effective_neff: f32,
    explicit_active_cols: Option<&[u16]>,
    cfg: PottsSolverConfig,
) -> PottsSolveOutcome {
    let c_len = col_residue_masks.len();
    let n_rows = sampled_rows.min(MAX_EPISTASIS_SAMPLED_ROWS);
    if !effective_neff.is_finite()
        || effective_neff < MIN_POTTS_EFFECTIVE_NEFF
        || c_len < MIN_POTTS_ACTIVE_COLS
        || n_rows < 2
    {
        return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedLowNeff);
    }
    let cols = if let Some(raw_cols) = explicit_active_cols {
        match canonicalize_explicit_active_cols(raw_cols, c_len) {
            Ok(c) => c,
            Err(regime) => return PottsSolveOutcome::abstained(regime),
        }
    } else {
        if cfg.max_active_cols > MAX_POTTS_ACTIVE_COLS {
            return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedTooManyActiveCols);
        }
        let selected = select_potts_active_columns_from_bitmasks(
            col_residue_masks,
            n_rows,
            cfg.max_active_cols,
            cfg.column_scope,
        );
        if selected.len() < MIN_POTTS_ACTIVE_COLS {
            return PottsSolveOutcome::abstained(PottsSolverRegime::AbstainedLowNeff);
        }
        selected
    };
    let active_msa = unpack_active_cols_from_bitmasks(col_residue_masks, n_rows, &cols);
    solve_potts_on_active_matrix(&active_msa, n_rows, c_len, effective_neff, cols, cfg)
}

#[cfg(test)]
mod potts_unit_tests {
    use super::*;

    /// Deterministic xorshift64 PRNG for reproducible synthetic Markov-chain & Potts tests.
    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    /// Generates an exact 3-node Markov chain A <-> B <-> C embedded in `c_len` columns
    /// (columns 0, 4, 8 carry A, B, C so |i-j| >= 3; remaining columns are independent noise).
    fn build_markov_chain_msa(n_rows: usize, c_len: usize, seed: u64) -> Vec<u8> {
        let mut rng = SplitMix64(seed);
        let mut flat = vec![0u8; n_rows * c_len];
        for r in 0..n_rows {
            let row = &mut flat[r * c_len..(r + 1) * c_len];
            // Independent background across all columns over 4 states
            for slot in row.iter_mut() {
                *slot = (rng.next_u64() % 4) as u8;
            }
            // Markov chain A(0) -> B(mid) -> C(end) with 0.88 direct coupling
            let a_col = 0usize;
            let b_col = if c_len >= 9 { 4 } else { 1 };
            let c_col = if c_len >= 9 { 8 } else { 2 };
            let a_state = (rng.next_u64() % 4) as u8;
            let b_state = if rng.next_f64() < 0.88 {
                a_state
            } else {
                (a_state + 1 + (rng.next_u64() % 3) as u8) % 4
            };
            let c_state = if rng.next_f64() < 0.88 {
                b_state
            } else {
                (b_state + 1 + (rng.next_u64() % 3) as u8) % 4
            };
            row[a_col] = a_state;
            row[b_col] = b_state;
            row[c_col] = c_state;
        }
        flat
    }

    #[test]
    fn test_potts_markov_chain_direct_vs_transitive_separation() {
        for (c_len, a_col, b_col, c_col) in [(3usize, 0usize, 1usize, 2usize), (9, 0, 4, 8)] {
            let n_rows = 512;
            let flat = build_markov_chain_msa(n_rows, c_len, 0xA1B2_C3D4 + c_len as u64);
            let outcome = solve_potts_from_flat_msa(
                &flat,
                n_rows,
                c_len,
                256.0,
                PottsSolverConfig::default(),
            );
            assert!(outcome.regime.is_solved());
            let model = outcome.model.expect("solved Potts model");

            let f_ab = model.frob_apc_for_pair(a_col, b_col).expect("f_ab");
            let f_bc = model.frob_apc_for_pair(b_col, c_col).expect("f_bc");
            let f_ac = model.frob_apc_for_pair(a_col, c_col).expect("f_ac");
            assert!(
                f_ab > f_ac * 2.0 && f_bc > f_ac * 2.0,
                "c_len={c_len}: direct pairs (f_ab={f_ab:.4}, f_bc={f_bc:.4}) must strongly exceed transitive f_ac={f_ac:.4}"
            );
            let top = model.top_direct_couplings(1, 2);
            assert_eq!(top.len(), 2);
            let top_pairs: Vec<(usize, usize)> = top
                .iter()
                .map(|p| (p.col_i.as_usize(), p.col_j.as_usize()))
                .collect();
            assert!(
                top_pairs.contains(&(a_col, b_col)) && top_pairs.contains(&(b_col, c_col)),
                "c_len={c_len}: top-2 direct contacts must be (A,B) and (B,C), got {top_pairs:?}"
            );
        }
    }

    fn assert_zero_sum_and_symmetry(model: &PottsDirectCouplingModel, c_len: usize) {
        for u in 0..c_len {
            let h_sum: f32 = model.fields_zs()[u].iter().copied().sum();
            assert!(h_sum.abs() < 1e-4, "field zero-sum violated: {h_sum}");
            for v in (u + 1)..c_len {
                for a in 0..POTTS_NON_GAP_STATES {
                    let r_sum: f32 = (0..POTTS_NON_GAP_STATES)
                        .map(|b| model.coupling_entry(u, a, v, b))
                        .sum();
                    let c_sum: f32 = (0..POTTS_NON_GAP_STATES)
                        .map(|b| model.coupling_entry(u, b, v, a))
                        .sum();
                    assert!(r_sum.abs() < 1e-4, "row sum violated: {r_sum}");
                    assert!(c_sum.abs() < 1e-4, "col sum violated: {c_sum}");
                    for b in 0..POTTS_NON_GAP_STATES {
                        assert_eq!(
                            model.coupling_entry(u, a, v, b),
                            model.coupling_entry(v, b, u, a)
                        );
                    }
                }
            }
        }
    }

    fn assert_primal_dual_matrix_parity(
        mp: &PottsDirectCouplingModel,
        md: &PottsDirectCouplingModel,
        c_len: usize,
    ) {
        for (hp, hd) in mp.fields_zs().iter().zip(md.fields_zs()) {
            for (&a, &b) in hp.iter().zip(hd.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "Primal vs Dual field mismatch (K={c_len}): {a} vs {b}"
                );
            }
        }
        for u in 0..c_len {
            for v in (u + 1)..c_len {
                let fr_p = mp.frob_raw_for_pair(u, v).expect("fr_p");
                let fr_d = md.frob_raw_for_pair(u, v).expect("fr_d");
                assert!((fr_p - fr_d).abs() < 1e-5, "frob_raw mismatch ({u},{v})");
                let fp = mp.frob_apc_for_pair(u, v).expect("fp");
                let fd = md.frob_apc_for_pair(u, v).expect("fd");
                assert!((fp - fd).abs() < 1e-5, "frob_apc mismatch ({u},{v})");
                assert_eq!(mp.frob_apc_for_pair(v, u), Some(fp));
                assert_eq!(md.frob_apc_for_pair(v, u), Some(fd));
                for a in 0..POTTS_NON_GAP_STATES {
                    for b in 0..POTTS_NON_GAP_STATES {
                        let jp = mp.coupling_entry(u, a, v, b);
                        let jd = md.coupling_entry(u, a, v, b);
                        assert!(
                            (jp - jd).abs() < 1e-5,
                            "coupling mismatch ({u}:{a},{v}:{b}): {jp} vs {jd}"
                        );
                    }
                }
            }
        }
    }

    fn assert_primal_dual_case(n_rows: usize, c_len: usize, seed: u64, full_20: bool) {
        let mut flat = build_markov_chain_msa(n_rows, c_len, seed);
        if full_20 {
            for aa in 0..20u8 {
                flat[usize::from(aa) * c_len] = aa;
                flat[usize::from(aa) * c_len + 1] = (aa + 3) % 20;
            }
        }
        let primal_out = solve_potts_from_flat_msa(
            &flat,
            n_rows,
            c_len,
            128.0,
            PottsSolverConfig {
                pseudocount_lambda: 0.5,
                max_active_cols: MAX_POTTS_ACTIVE_COLS,
                backend: PottsSolverBackend::ForcePrimalCholesky,
                column_scope: PottsColumnScope::FullOccupancyFiltered,
            },
        );
        let dual_out = solve_potts_from_flat_msa(
            &flat,
            n_rows,
            c_len,
            128.0,
            PottsSolverConfig {
                pseudocount_lambda: 0.5,
                max_active_cols: MAX_POTTS_ACTIVE_COLS,
                backend: PottsSolverBackend::ForceDualWoodbury,
                column_scope: PottsColumnScope::FullOccupancyFiltered,
            },
        );
        assert_eq!(primal_out.regime, PottsSolverRegime::PrimalCholesky);
        assert_eq!(dual_out.regime, PottsSolverRegime::DualWoodbury);
        let mp = primal_out.model.expect("primal");
        let md = dual_out.model.expect("dual");
        assert_eq!(mp.active_cols(), md.active_cols());
        assert_primal_dual_matrix_parity(&mp, &md, c_len);

        let wt_at_col: Vec<Option<Residue>> = (0..c_len)
            .map(|c| Some(Residue::ALL[usize::from(flat[c])]))
            .collect();
        let wt_p = mp.prepare_wt_context(&wt_at_col);
        let wt_d = md.prepare_wt_context(&wt_at_col);
        assert_eq!(mp.estimator_kind(), PottsEstimatorKind::ContactMfDca);
        assert_eq!(md.estimator_kind(), PottsEstimatorKind::ContactMfDca);
        assert_eq!(wt_p.capability(), PottsModelCapability::ContactsOnly);
        assert_eq!(wt_d.capability(), PottsModelCapability::ContactsOnly);
        let mut_list: Vec<(usize, Residue, Residue)> = (0..c_len.min(4))
            .map(|c| {
                let w = wt_at_col[c].expect("wt");
                (c, w, Residue::ALL[(w.as_usize() + 1) % 20])
            })
            .collect();
        for d in 1..=mut_list.len() {
            let slice = &mut_list[..d];
            assert!((mp.multi_mutant_delta_j(slice) - md.multi_mutant_delta_j(slice)).abs() < 1e-5);
            // Contact-only mfDCA must strictly abstain (0.0) on mutational Delta H
            assert_eq!(wt_p.delta_h_nats_from_col_mutations(&mp, slice), 0.0);
            assert_eq!(wt_d.delta_h_nats_from_col_mutations(&md, slice), 0.0);
        }

        if c_len <= 8 {
            assert_zero_sum_and_symmetry(&md, c_len);
        }

        let mut rev_flat = Vec::with_capacity(flat.len());
        for r in (0..n_rows).rev() {
            rev_flat.extend_from_slice(&flat[r * c_len..(r + 1) * c_len]);
        }
        let rev_out = solve_potts_from_flat_msa(
            &rev_flat,
            n_rows,
            c_len,
            128.0,
            PottsSolverConfig {
                pseudocount_lambda: 0.5,
                max_active_cols: MAX_POTTS_ACTIVE_COLS,
                backend: PottsSolverBackend::ForceDualWoodbury,
                column_scope: PottsColumnScope::FullOccupancyFiltered,
            },
        );
        assert_eq!(rev_out.model.expect("rev"), md);
    }

    #[test]
    fn test_potts_primal_vs_dual_differential_zero_sum_hamiltonian_and_permutation_invariance() {
        for (n_rows, c_len, seed, full_20) in [
            (60usize, 6usize, 0x1111u64, false),
            (300, 4, 0x2222u64, false),
            (120, 16, 0x3333u64, true),
            (128, 32, 0x4444u64, false),
        ] {
            assert_primal_dual_case(n_rows, c_len, seed, full_20);
        }
    }

    #[test]
    fn test_potts_double_mutant_cycle_wt_single_zero_and_compensatory_sign() {
        // 2-site strongly co-evolving (A,A) / (C,C) MSA + 2 independent sites
        let n_rows = 200;
        let c_len = 4;
        let mut flat = vec![0u8; n_rows * c_len];
        for r in 0..n_rows {
            let row = &mut flat[r * c_len..(r + 1) * c_len];
            let pair_aa = if r % 2 == 0 {
                Residue::A.as_u8()
            } else {
                Residue::C.as_u8()
            };
            row[0] = pair_aa;
            row[1] = pair_aa;
            row[2] = u8::try_from(r % 5).expect("r % 5 fits u8");
            row[3] = u8::try_from((r / 5) % 5).expect("(r / 5) % 5 fits u8");
        }
        let outcome =
            solve_potts_from_flat_msa(&flat, n_rows, c_len, 100.0, PottsSolverConfig::default());
        let model = outcome.model.expect("solved");

        // Exact 0.0 for WT (k=0), single mutant (k=1), and non-canonical residue
        assert_eq!(model.multi_mutant_delta_j(&[]), 0.0);
        assert_eq!(
            model.multi_mutant_delta_j(&[(0, Residue::A, Residue::C)]),
            0.0
        );
        assert_eq!(
            model.double_mutant_cycle_delta_j(0, Residue::A, Residue::X, 1, Residue::A, Residue::C),
            0.0
        );

        // Compensatory double mutant (A,A) -> (C,C) must yield strictly positive epistatic synergy
        let dj_comp =
            model.multi_mutant_delta_j(&[(0, Residue::A, Residue::C), (1, Residue::A, Residue::C)]);
        assert!(
            dj_comp > 0.5,
            "Compensatory (A,A)->(C,C) cycle must be strongly positive, got {dj_comp}"
        );

        // Repulsive double mutant (A,A) -> (C,D) where (C,D) is never seen vs (C,A)/(A,D)
        let dj_rep =
            model.multi_mutant_delta_j(&[(0, Residue::A, Residue::C), (1, Residue::A, Residue::D)]);
        assert!(
            dj_rep < dj_comp,
            "Unobserved repulsive double mutant ({dj_rep}) must score below compensatory ({dj_comp})"
        );
    }

    #[test]
    fn test_potts_abstention_guards() {
        let flat = build_markov_chain_msa(128, 4, 0xCAFE);
        // Low Neff
        let low = solve_potts_from_flat_msa(&flat, 128, 4, 63.9, PottsSolverConfig::default());
        assert_eq!(low.regime, PottsSolverRegime::AbstainedLowNeff);
        assert!(low.model.is_none());

        // Too many active cols (> 256)
        let many_cols: Vec<u16> = (0..257).collect();
        let big_flat = vec![0u8; 128 * 260];
        let too_many = solve_potts_from_active_cols_flat_msa(
            &big_flat,
            128,
            260,
            128.0,
            &many_cols,
            PottsSolverConfig::default(),
        );
        assert_eq!(
            too_many.regime,
            PottsSolverRegime::AbstainedTooManyActiveCols
        );
        assert!(too_many.model.is_none());

        // ForcePrimalCholesky > 64 must abstain cleanly (`INV-POTTS-PRIMAL-CAP-2`)
        let cols_65: Vec<u16> = (0..65).collect();
        let primal_cap = solve_potts_from_active_cols_flat_msa(
            &big_flat,
            128,
            260,
            128.0,
            &cols_65,
            PottsSolverConfig {
                backend: PottsSolverBackend::ForcePrimalCholesky,
                ..PottsSolverConfig::default()
            },
        );
        assert_eq!(
            primal_cap.regime,
            PottsSolverRegime::AbstainedTooManyActiveCols
        );
        assert!(primal_cap.model.is_none());

        // Sub-floor & invalid lambda -> AbstainedSingular
        for bad_lambda in [0.0f32, 0.005, 1.0, 1.5, f32::NAN, -0.2] {
            let sing = solve_potts_from_flat_msa(
                &flat,
                128,
                4,
                128.0,
                PottsSolverConfig {
                    pseudocount_lambda: bad_lambda,
                    ..PottsSolverConfig::default()
                },
            );
            assert_eq!(sing.regime, PottsSolverRegime::AbstainedSingular);
            assert!(sing.model.is_none());
        }

        // All-gap MSA -> AbstainedLowNeff
        let all_gap = vec![FLAT_MSA_GAP_BYTE; 128 * 4];
        let gap_out =
            solve_potts_from_flat_msa(&all_gap, 128, 4, 128.0, PottsSolverConfig::default());
        assert_eq!(gap_out.regime, PottsSolverRegime::AbstainedLowNeff);
        assert!(gap_out.model.is_none());
    }

    /// Computes reference gap-gauge `(h_gap, j_gap)` directly from `EmpiricalFreqs` for gauge-invariance tests.
    fn reference_gap_gauge_hamiltonian(
        freqs: &EmpiricalFreqs,
        k: usize,
        lambda: f64,
    ) -> (Vec<[f64; POTTS_NON_GAP_STATES]>, Vec<f64>) {
        let d = k * POTTS_NON_GAP_STATES;
        let q_f64 = POTTS_ALPHABET_Q as f64;
        let one_minus_l = 1.0 - lambda;
        let unif_pair = lambda / (q_f64 * q_f64);
        let mut mat = vec![0.0f64; d * d];
        for i in 0..k {
            let base_i = i * POTTS_NON_GAP_STATES;
            for a in 0..POTTS_NON_GAP_STATES {
                let fa = freqs.f1_tilde[i][a];
                for b in 0..=a {
                    let diag_term = if a == b { fa } else { 0.0 };
                    mat[(base_i + a) * d + (base_i + b)] = diag_term - fa * freqs.f1_tilde[i][b];
                }
            }
            for j in 0..i {
                let base_j = j * POTTS_NON_GAP_STATES;
                let p_base = upper_pair_index(j, i, k) * POTTS_BLOCK_LEN;
                for a in 0..POTTS_NON_GAP_STATES {
                    let fa = freqs.f1_tilde[i][a];
                    for b in 0..POTTS_NON_GAP_STATES {
                        let f_ji = freqs.f2_upper[p_base + b * POTTS_NON_GAP_STATES + a];
                        let f_tilde_ij = one_minus_l * f_ji + unif_pair;
                        mat[(base_i + a) * d + (base_j + b)] =
                            f_tilde_ij - fa * freqs.f1_tilde[j][b];
                    }
                }
            }
        }
        let (_diag, inv_diag) = cholesky_lower_in_place(&mut mat, d).expect("chol");
        invert_lower_cholesky_into_upper(&mut mat, &inv_diag, d).expect("inv");

        let mut j_gap = vec![0.0f64; d * d];
        for p in 0..d {
            for q_idx in p..d {
                let row_p = &mat[p * d..(p + 1) * d];
                let row_q = &mat[q_idx * d..(q_idx + 1) * d];
                let tail = if q_idx + 1 < d {
                    dot_f64(&row_p[(q_idx + 1)..d], &row_q[(q_idx + 1)..d])
                } else {
                    0.0
                };
                let val = -(row_p[q_idx] * inv_diag[q_idx] + tail);
                j_gap[p * d + q_idx] = val;
                j_gap[q_idx * d + p] = val;
            }
        }
        let mut h_gap = vec![[0.0f64; POTTS_NON_GAP_STATES]; k];
        for (i, h_row) in h_gap.iter_mut().enumerate().take(k) {
            for (a, h_slot) in h_row.iter_mut().enumerate().take(POTTS_NON_GAP_STATES) {
                let mut h = (freqs.f1_tilde[i][a] / freqs.f1_tilde_gap[i]).ln();
                let p = i * POTTS_NON_GAP_STATES + a;
                for j in 0..k {
                    if j == i {
                        continue;
                    }
                    for b in 0..POTTS_NON_GAP_STATES {
                        h -= j_gap[p * d + j * POTTS_NON_GAP_STATES + b] * freqs.f1_tilde[j][b];
                    }
                }
                *h_slot = h;
            }
        }
        (h_gap, j_gap)
    }

    #[test]
    fn test_potts_hamiltonian_gauge_invariance_and_k2_apc_edge_guard() {
        // 1. Exact Hamiltonian gauge invariance: H^ZS(σ) - H^gap(σ) == const across distinct non-gap σ
        let n_rows = 128;
        let k = 4;
        let d = k * POTTS_NON_GAP_STATES;
        let lambda = 0.5f64;
        let flat = build_markov_chain_msa(n_rows, k, 0xFACE_B00C);
        let active_cols: Vec<u16> = (0..u16::try_from(k).expect("k")).collect();
        let weighted = coalesce_and_weight_active_rows(&flat, n_rows, k).expect("weighted");
        let freqs = accumulate_empirical_freqs(&weighted, k, lambda, true);
        let (h_gap, j_gap) = reference_gap_gauge_hamiltonian(&freqs, k, lambda);

        for backend in [
            PottsSolverBackend::ForcePrimalCholesky,
            PottsSolverBackend::ForceDualWoodbury,
        ] {
            let model = solve_potts_from_active_cols_flat_msa(
                &flat,
                n_rows,
                k,
                128.0,
                &active_cols,
                PottsSolverConfig {
                    pseudocount_lambda: 0.5,
                    max_active_cols: MAX_POTTS_ACTIVE_COLS,
                    backend,
                    column_scope: PottsColumnScope::FullOccupancyFiltered,
                },
            )
            .model
            .expect("solved model");

            let mut rng = SplitMix64(0xDEAD_BEEF);
            let mut ref_diff: Option<f64> = None;
            for _ in 0..24 {
                let seq: Vec<usize> = (0..k).map(|_| (rng.next_u64() % 20) as usize).collect();
                let mut h_gap_val = 0.0f64;
                let mut h_zs_val = 0.0f64;
                for i in 0..k {
                    h_gap_val += h_gap[i][seq[i]];
                    h_zs_val += f64::from(model.fields_zs()[i][seq[i]]);
                    for j in (i + 1)..k {
                        let p = i * POTTS_NON_GAP_STATES + seq[i];
                        let q_idx = j * POTTS_NON_GAP_STATES + seq[j];
                        h_gap_val += j_gap[p * d + q_idx];
                        h_zs_val += f64::from(model.coupling_entry(i, seq[i], j, seq[j]));
                    }
                }
                let diff = h_zs_val - h_gap_val;
                if let Some(expected) = ref_diff {
                    assert!(
                        (diff - expected).abs() < 1e-4,
                        "Hamiltonian gauge shift mismatch for {backend:?}: diff={diff} vs expected={expected}"
                    );
                } else {
                    ref_diff = Some(diff);
                }
            }
        }

        // 2. K == 2 Dunn APC edge guard: F_01^APC == F_01 > 0 (must not collapse to 0)
        let mut flat_k2 = vec![0u8; 128 * 2];
        for r in 0..128 {
            let aa = u8::from(r % 2 != 0);
            flat_k2[r * 2] = aa;
            flat_k2[r * 2 + 1] = aa;
        }
        let k2_model =
            solve_potts_from_flat_msa(&flat_k2, 128, 2, 128.0, PottsSolverConfig::default())
                .model
                .expect("K=2 solved");
        let f_apc = k2_model.frob_apc_for_pair(0, 1).expect("f_apc");
        let top = k2_model.top_direct_couplings(1, 4);
        assert_eq!(top.len(), 1);
        assert!(f_apc > 0.0, "K=2 frob_apc must remain strictly positive");
        assert!((top[0].frob_apc - top[0].frob_raw).abs() < 1e-6);
    }

    #[test]
    fn test_potts_domain_window_occ50_boundary_and_k256_dual_woodbury() {
        // 1. Exact integer occ >= 0.50 boundary (63/128 excluded, 64/128 included) & DomainWindow
        let n_rows = 128usize;
        let c_len = 300usize;
        let mut flat = build_markov_chain_msa(n_rows, c_len, 0xBEEF_1234);
        // Make col 100 have exact 63/128 non-gap (< 50%) and col 101 have exact 64/128 non-gap (== 50%).
        for r in 0..n_rows {
            flat[r * c_len + 100] = if r < 63 {
                u8::try_from(r % 4).expect("aa")
            } else {
                FLAT_MSA_GAP_BYTE
            };
            flat[r * c_len + 101] = if r < 64 {
                u8::try_from(r % 4).expect("aa")
            } else {
                FLAT_MSA_GAP_BYTE
            };
        }
        assert!(PottsColumnScope::domain_window_0based(120, 100).is_none());
        assert!(PottsColumnScope::domain_window_0based(0, u16::MAX).is_none());

        let scope = PottsColumnScope::domain_window_0based(100, 119).expect("valid window");
        let selected = select_potts_active_columns_from_flat_msa(&flat, n_rows, c_len, 256, scope);
        assert!(!selected.contains(&100), "63/128 (< 50%) must be excluded");
        assert!(selected.contains(&101), "64/128 (== 50%) must be included");
        assert!(
            selected.iter().all(|&c| (100..=119).contains(&c)),
            "DomainWindow must exclude all out-of-window columns"
        );
        assert_eq!(selected.len(), 19);

        // 2. Full K = 256 AsymmetricPlmDca solve via Auto backend (compact 21-state CSR)
        let k256_scope = PottsColumnScope::domain_window_0based(0, 255).expect("k256 window");
        let flat_256 = build_markov_chain_msa(96, 260, 0xCAFE_2560);
        let out_256 = solve_potts_from_flat_msa(
            &flat_256,
            96,
            260,
            128.0,
            PottsSolverConfig {
                column_scope: k256_scope,
                ..PottsSolverConfig::default()
            },
        );
        assert_eq!(out_256.regime, PottsSolverRegime::AsymmetricPlmDca);
        let model_256 = out_256.model.expect("K=256 AsymmetricPlmDca model");
        assert_eq!(
            model_256.estimator_kind(),
            PottsEstimatorKind::GenerativePlmDca
        );
        assert_eq!(model_256.active_cols().len(), MAX_POTTS_ACTIVE_COLS);
        let top = model_256.top_direct_couplings(3, 4);
        assert!(!top.is_empty());
        let top_pairs: Vec<(usize, usize)> = top
            .iter()
            .map(|p| (p.col_i.as_usize(), p.col_j.as_usize()))
            .collect();
        assert!(
            top_pairs.contains(&(0, 4)) && top_pairs.contains(&(4, 8)),
            "K=256 Markov chain direct contacts must rank in top-4, got {top_pairs:?}"
        );
    }

    #[test]
    fn test_plmdca_21state_zero_sum_gauge_and_gapped_wt_hamiltonian() {
        let n_rows = 160usize;
        let c_len = 6usize;
        let mut flat = build_markov_chain_msa(n_rows, c_len, 0x7777_8888);
        // Inject genuine gaps (state 20) into column 2 in 35% of rows (still >= 50% occ)
        for r in 0..n_rows {
            if r % 3 == 0 {
                flat[r * c_len + 2] = FLAT_MSA_GAP_BYTE;
            }
        }
        let outcome =
            solve_potts_from_flat_msa(&flat, n_rows, c_len, 128.0, PottsSolverConfig::default());
        assert_eq!(outcome.regime, PottsSolverRegime::AsymmetricPlmDca);
        let model = outcome.model.expect("plmDCA solved");
        assert_eq!(model.estimator_kind(), PottsEstimatorKind::GenerativePlmDca);
        assert_eq!(
            model.capability(),
            PottsModelCapability::GenerativeFitnessAndContacts
        );

        // 1. Exact 21-state zero-sum gauge on fields & couplings and symmetry J_uv(a,b) == J_vu(b,a)
        for u in 0..c_len {
            let h21_sum: f32 =
                model.fields_zs()[u].iter().copied().sum::<f32>() + model.field_gap_zs(u);
            assert!(
                h21_sum.abs() < 1e-4,
                "21-state field zero-sum violated at col {u}: {h21_sum}"
            );
            for v in (u + 1)..c_len {
                for a in 0..POTTS_ALPHABET_Q {
                    let r_sum: f32 = (0..POTTS_ALPHABET_Q)
                        .map(|b| model.coupling_entry_21(u, a, v, b))
                        .sum();
                    let c_sum: f32 = (0..POTTS_ALPHABET_Q)
                        .map(|b| model.coupling_entry_21(u, b, v, a))
                        .sum();
                    assert!(r_sum.abs() < 1e-4, "21-state row sum violated: {r_sum}");
                    assert!(c_sum.abs() < 1e-4, "21-state col sum violated: {c_sum}");
                    for b in 0..POTTS_ALPHABET_Q {
                        assert_eq!(
                            model.coupling_entry_21(u, a, v, b),
                            model.coupling_entry_21(v, b, u, a)
                        );
                    }
                }
            }
        }

        // 2. Exact 21-state Hamiltonian Delta H consistency when WT has a genuine gap (None) at col 2!
        let mut wt_at_col: Vec<Option<Residue>> = (0..c_len)
            .map(|c| Some(Residue::ALL[usize::from(flat[c].min(19))]))
            .collect();
        wt_at_col[2] = None; // Genuine WT deletion at active Potts column 2 (state 20)
        let wt_ctx = model.prepare_wt_context(&wt_at_col);
        assert_eq!(
            wt_ctx.capability(),
            PottsModelCapability::GenerativeFitnessAndContacts
        );
        // Mutating a gapped WT site abstains cleanly (0.0)
        assert_eq!(wt_ctx.single_delta_h_nats(&model, 2, Residue::A), 0.0);

        let eval_h21 = |states: &[usize]| -> f64 {
            let mut h = 0.0f64;
            for i in 0..c_len {
                h += if states[i] < POTTS_NON_GAP_STATES {
                    f64::from(model.fields_zs()[i][states[i]])
                } else {
                    f64::from(model.field_gap_zs(i))
                };
                for j in (i + 1)..c_len {
                    h += f64::from(model.coupling_entry_21(i, states[i], j, states[j]));
                }
            }
            h
        };
        let wt_states: Vec<usize> = wt_at_col
            .iter()
            .map(|o| o.map_or(POTTS_NON_GAP_STATES, Residue::as_usize))
            .collect();
        let h_wt = eval_h21(&wt_states);
        let mut mut_states = wt_states.clone();
        let m0 = (wt_states[0] + 1) % 20;
        let m4 = (wt_states[4] + 2) % 20;
        mut_states[0] = m0;
        mut_states[4] = m4;
        let expected_dh = eval_h21(&mut_states) - h_wt;
        let actual_dh = f64::from(wt_ctx.delta_h_nats_from_col_mutations(
            &model,
            &[
                (0, Residue::ALL[wt_states[0]], Residue::ALL[m0]),
                (4, Residue::ALL[wt_states[4]], Residue::ALL[m4]),
            ],
        ));
        assert!(
            (actual_dh - expected_dh).abs() < 1e-4,
            "21-state gapped-WT Delta H mismatch: actual={actual_dh} vs expected={expected_dh}"
        );
    }

    #[test]
    fn test_plmdca_row_permutation_invariance() {
        let n_rows = 160usize;
        let c_len = 6usize;
        let mut flat = build_markov_chain_msa(n_rows, c_len, 0x7777_8888);
        for r in 0..n_rows {
            if r % 3 == 0 {
                flat[r * c_len + 2] = FLAT_MSA_GAP_BYTE;
            }
        }
        let model =
            solve_potts_from_flat_msa(&flat, n_rows, c_len, 128.0, PottsSolverConfig::default())
                .model
                .expect("plmDCA solved");
        let mut rev_flat = Vec::with_capacity(flat.len());
        for r in (0..n_rows).rev() {
            rev_flat.extend_from_slice(&flat[r * c_len..(r + 1) * c_len]);
        }
        let rev_model = solve_potts_from_flat_msa(
            &rev_flat,
            n_rows,
            c_len,
            128.0,
            PottsSolverConfig::default(),
        )
        .model
        .expect("rev plmDCA");
        assert_eq!(rev_model, model);
    }

    #[test]
    fn test_potts_factored_multi_mutant_delta_j_no_truncation_above_1024_unique_rows() {
        // Construct 1,100 guaranteed-unique rows over K = 6 columns so DualWoodbury produces
        // r_dim = 1,101 > MAX_EPISTASIS_SAMPLED_ROWS + 1 (1,025), exercising the exact heap
        // fallback path without truncating basis dimensions 1025..r_dim.
        let n_rows = 1_100usize;
        let c_len = 6usize;
        let mut flat = vec![0u8; n_rows * c_len];
        for r in 0..n_rows {
            let row = &mut flat[r * c_len..(r + 1) * c_len];
            row[0] = u8::try_from(r % 20).expect("mod 20");
            row[1] = u8::try_from((r / 20) % 20).expect("mod 20");
            row[2] = u8::try_from((r / 400) % 20).expect("mod 20");
            // Strongly correlate cols 3..6 with cols 0..3 so J_ij couplings are non-trivial.
            row[3] = (row[0] + row[1]) % 20;
            row[4] = (row[1] + row[2] + 3) % 20;
            row[5] = (row[0] + row[2] + 7) % 20;
        }
        let dual = solve_potts_from_flat_msa(
            &flat,
            n_rows,
            c_len,
            256.0,
            PottsSolverConfig {
                pseudocount_lambda: 0.5,
                max_active_cols: MAX_POTTS_ACTIVE_COLS,
                backend: PottsSolverBackend::ForceDualWoodbury,
                column_scope: PottsColumnScope::FullOccupancyFiltered,
            },
        )
        .model
        .expect("dual model");
        let primal = solve_potts_from_flat_msa(
            &flat,
            n_rows,
            c_len,
            256.0,
            PottsSolverConfig {
                pseudocount_lambda: 0.5,
                max_active_cols: MAX_POTTS_ACTIVE_COLS,
                backend: PottsSolverBackend::ForcePrimalCholesky,
                column_scope: PottsColumnScope::FullOccupancyFiltered,
            },
        )
        .model
        .expect("primal model");
        match &dual.storage {
            PottsCouplingStorage::FactoredWoodbury { r_dim, .. } => {
                assert_eq!(*r_dim, n_rows + 1, "expected all 1100 unique rows + 1");
            }
            PottsCouplingStorage::DenseUpper(_) | PottsCouplingStorage::CompactUpperCsr { .. } => {
                panic!("expected FactoredWoodbury storage")
            }
        }

        let wt_at_col: Vec<Option<Residue>> = (0..c_len)
            .map(|c| Some(Residue::ALL[usize::from(flat[c])]))
            .collect();
        let wt_dual = dual.prepare_wt_context(&wt_at_col);
        let wt_primal = primal.prepare_wt_context(&wt_at_col);
        let muts: Vec<(usize, Residue, Residue)> = (0..4)
            .map(|c| {
                let w = wt_at_col[c].expect("wt");
                (c, w, Residue::ALL[(w.as_usize() + 5) % 20])
            })
            .collect();
        for d in [3usize, 4usize] {
            let slice = &muts[..d];
            let dj_dual = dual.multi_mutant_delta_j(slice);
            let dj_primal = primal.multi_mutant_delta_j(slice);
            let mut dj_pairs_sum = 0.0f32;
            for p in 0..d {
                for q in (p + 1)..d {
                    let (ci, wi, mi) = slice[p];
                    let (cj, wj, mj) = slice[q];
                    dj_pairs_sum += dual.double_mutant_cycle_delta_j(ci, wi, mi, cj, wj, mj);
                }
            }
            assert!(
                (dj_dual - dj_pairs_sum).abs() < 1e-5,
                "d={d}: multi_mutant_delta_j ({dj_dual}) diverged from pairwise sum ({dj_pairs_sum})"
            );
            assert!(
                (dj_dual - dj_primal).abs() < 1e-5,
                "d={d}: Dual ({dj_dual}) diverged from Primal ({dj_primal})"
            );
            let dh_dual = wt_dual.delta_h_nats_from_col_mutations(&dual, slice);
            let dh_primal = wt_primal.delta_h_nats_from_col_mutations(&primal, slice);
            assert!(
                (dh_dual - dh_primal).abs() < 1e-5,
                "d={d}: Dual delta_h ({dh_dual}) diverged from Primal ({dh_primal})"
            );
        }
    }

    #[test]
    fn test_potts_solve_policy_niche_and_default() {
        assert_eq!(core::mem::size_of::<PottsSolvePolicy>(), 1);
        assert_eq!(core::mem::size_of::<Option<PottsSolvePolicy>>(), 1);
        assert_eq!(
            PottsSolvePolicy::default(),
            PottsSolvePolicy::GenerativePlmDca
        );
    }

    #[test]
    fn test_plmdca_row_tiling_boundaries_and_thread_count_determinism() {
        for n_rows in [128usize, 255, 256, 257, 512] {
            let c_len = 12usize;
            let mut flat = build_markov_chain_msa(n_rows, c_len, 0xCAFE_BABE ^ (n_rows as u64));
            for r in 0..n_rows {
                if r % 5 == 0 {
                    flat[r * c_len + 3] = FLAT_MSA_GAP_BYTE;
                }
            }
            let cfg = PottsSolverConfig::default();
            let pool1 = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("1-thread rayon pool");
            let pool4 = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .expect("4-thread rayon pool");

            let out1 =
                pool1.install(|| solve_potts_from_flat_msa(&flat, n_rows, c_len, 128.0, cfg));
            let out4 =
                pool4.install(|| solve_potts_from_flat_msa(&flat, n_rows, c_len, 128.0, cfg));
            assert_eq!(out1.regime, PottsSolverRegime::AsymmetricPlmDca);
            assert_eq!(out4.regime, PottsSolverRegime::AsymmetricPlmDca);
            let m1 = out1.model.expect("1-thread plmDCA model");
            let m4 = out4.model.expect("4-thread plmDCA model");
            assert_eq!(
                m1, m4,
                "plmDCA model must be bit-identical across 1 vs 4 Rayon threads at M={n_rows}"
            );
            // Verify 21-state zero-sum gauge across all columns
            for u in 0..c_len {
                let h_sum: f32 =
                    m1.fields_zs()[u].iter().copied().sum::<f32>() + m1.field_gap_zs(u);
                assert!(
                    h_sum.abs() < 1e-4,
                    "M={n_rows} col {u} zero-sum field drift: {h_sum}"
                );
            }
        }
    }

    #[test]
    fn test_plm_feature_table_fails_closed_above_u16_max_unique_rows() {
        let oversized_rows = usize::from(u16::MAX) + 1;
        let k = 2usize;
        let msa = WeightedUniqueActiveMsa {
            unique_rows: vec![0u8; oversized_rows * k],
            norm_weights: vec![1.0f64 / 65_536.0; oversized_rows],
            raw_weights: vec![1.0f64; oversized_rows],
            m_unique: oversized_rows,
        };
        assert!(
            PlmFeatureTable::build(&msa, k).is_none(),
            "PlmFeatureTable::build must fail closed when m_unique > u16::MAX instead of wrapping u16 row indices"
        );
        assert!(
            solve_asymmetric_plmdca(&msa, k).is_none(),
            "solve_asymmetric_plmdca must fail closed cleanly on oversized unique-row MSAs"
        );
    }
}
