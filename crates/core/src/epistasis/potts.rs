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
use crate::simd::{count_pairwise_mismatches_and_shared, ekeberg_pair_ge_80pct};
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

/// Empirical-Bayes / Dirichlet-style finite-sample shrinkage half-saturation depth
/// ($N_{0,\text{epi}} = 200.0$; Hopf et al. 2017) governing smooth linear empirical-Bayes
/// shrinkage toward zero,
/// $w_{\text{depth}}(N_{\text{eff}}) = N_{\text{eff}} / (N_{\text{eff}} + N_{0,\text{epi}})$,
/// for pairwise and global epistatic terms (`INV-MSA-POOL-QUALITY-1`).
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

/// Canonical Baldassi et al. (2014) `GaussDCA` pseudocount shrinkage weight ($\lambda = 0.8$).
pub const GAUSS_DCA_DEFAULT_LAMBDA: f32 = 0.8;

/// Minimum long-range sequence separation (`|i - j| >= 6`) for `PVVSHD04` / `EvoTowerV4` `GaussDCA`
/// direct-contact edges (`INV-V40-POOLING-ORDER-3`).
pub const GAUSS_DCA_MIN_SEQ_SEP: usize = 6;

/// Maximum directed long-range `GaussDCA` CSR edges retained per residue (`top-20`).
pub const GAUSS_DCA_TOP_K_CSR: usize = 20;

/// Maximum reciprocal `GaussDCA` partners per active residue for canonical `J_Gauss` blocks (`top-8`).
pub const GAUSS_DCA_TOP_K_RECIP_PAIRS: usize = 8;

/// Maximum homolog rows admitted into bounded homolog-only `GaussDCA` (`R <= 513`).
pub const GAUSS_DCA_MAX_HOMOLOG_ROWS: usize = 512;

/// Fixed byte size of [`GaussDcaPairRecord`] (`408 B`, 8-byte aligned).
pub const GAUSS_DCA_PAIR_RECORD_BYTES: usize = 408;

/// Canonical undirected (`src < dst`) quantized zero-sum $20 \times 20$ `GaussDCA` coupling block
/// (`408 B` exact `bytemuck::Pod`, 8-byte aligned; `INV-V40-SHARD-V4-2`).
///
/// Encoding: `max_abs = max(|J|)`, `scale_f16 = f16(max_abs)`, `j_i8 = round((J / scale) * 127.0)`.
/// Decoding: `J_deq = (j_i8 as f32) * (scale_f16.to_f32() / 127.0)`.
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GaussDcaPairRecord {
    pub src: u16,
    pub dst: u16,
    pub scale_f16: u16,
    pub pad: u16,
    pub j_i8: [i8; POTTS_BLOCK_LEN],
}

const _: () = assert!(core::mem::size_of::<GaussDcaPairRecord>() == GAUSS_DCA_PAIR_RECORD_BYTES);
const _: () = assert!(core::mem::align_of::<GaussDcaPairRecord>() == 8);
const _: () = assert!(core::mem::offset_of!(GaussDcaPairRecord, src) == 0);
const _: () = assert!(core::mem::offset_of!(GaussDcaPairRecord, dst) == 2);
const _: () = assert!(core::mem::offset_of!(GaussDcaPairRecord, scale_f16) == 4);
const _: () = assert!(core::mem::offset_of!(GaussDcaPairRecord, pad) == 6);
const _: () = assert!(core::mem::offset_of!(GaussDcaPairRecord, j_i8) == 8);

impl GaussDcaPairRecord {
    /// Quantizes a zero-sum $20 \times 20$ coupling block (`row-major [a * 20 + b]`) for canonical
    /// undirected pair `src < dst` into `i8 + f16` scale (`scale_f16 = f16(max_abs)`) with `< 1%`
    /// max relative error.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Quantized i8 entries are explicitly clamped to [-127.0, 127.0]"
    )]
    pub fn quantize_zero_sum_block(src: u16, dst: u16, j_block: &[f32; POTTS_BLOCK_LEN]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in j_block {
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-8 {
            return Self {
                src,
                dst,
                scale_f16: 0,
                pad: 0,
                j_i8: [0i8; POTTS_BLOCK_LEN],
            };
        }
        let scale_f16 = crate::biophysics::pvvep::f32_to_f16_bits(max_abs);
        let scale = crate::biophysics::pvvep::f16_bits_to_f32(scale_f16);
        if !scale.is_finite() || scale <= 0.0 {
            return Self {
                src,
                dst,
                scale_f16: 0,
                pad: 0,
                j_i8: [0i8; POTTS_BLOCK_LEN],
            };
        }
        let inv_step = 127.0 / scale;
        let mut j_i8 = [0i8; POTTS_BLOCK_LEN];
        for (dst_slot, &v) in j_i8.iter_mut().zip(j_block.iter()) {
            let clean = if v.is_finite() { v } else { 0.0 };
            *dst_slot = (clean * inv_step).round().clamp(-127.0, 127.0) as i8;
        }
        Self {
            src,
            dst,
            scale_f16,
            pad: 0,
            j_i8,
        }
    }

    /// Reconstructs the approximate $20 \times 20$ zero-sum coupling block in `f32`.
    #[must_use]
    pub fn dequantize(&self) -> [f32; POTTS_BLOCK_LEN] {
        let scale = crate::biophysics::pvvep::f16_bits_to_f32(self.scale_f16);
        let mut out = [0.0f32; POTTS_BLOCK_LEN];
        if !scale.is_finite() || scale == 0.0 {
            return out;
        }
        let step = scale * (1.0 / 127.0);
        for (dst, &q) in out.iter_mut().zip(self.j_i8.iter()) {
            *dst = f32::from(q) * step;
        }
        out
    }
}

/// Output of bounded homolog-only `GaussDCA(λ=0.8)` direct-contact & reciprocal coupling extraction
/// (`INV-V40-POOLING-ORDER-3`, `INV-V40-SHARD-V4-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomologGaussDcaResult {
    /// Directed CSR row offsets (`len == c_len + 1`).
    pub row_offsets: Vec<u32>,
    /// Directed top-20 long-range (`|i - j| >= 6`) neighbor indices.
    pub edge_dst: Vec<u16>,
    /// IEEE-754 `f16` bits of Dunn APC-corrected Frobenius norm $F_{ij}^{\text{APC}} > 0$ per edge.
    pub edge_frob_apc_f16: Vec<u16>,
    /// Canonical undirected (`src < dst`) top-8 reciprocal pairs with quantized `i8 + f16` zero-sum `J_Gauss`.
    pub j_pairs: Vec<GaussDcaPairRecord>,
    /// Number of active polymorphic columns (`<= 256`).
    pub active_col_count: usize,
}

/// Strict SPD Cholesky pivot threshold (`1e-10`).
const POTTS_CHOLESKY_PIVOT_EPS: f64 = 1e-10;

/// Column selection scope for bounded CPU Potts (`mfDCA` / `GaussDCA`) direct-coupling inference.
///
/// Uses validated [`CentroidColSpan1`] so inverted domain intervals are unrepresentable by type.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PottsColumnScope {
    /// Select all non-gappy polymorphic columns (`occ >= 0.50`) across the full alignment,
    /// retaining every qualifying column when `count <= max_active_cols` and, when truncating
    /// `count > max_active_cols`, demoting near-invariant noise (`H < 0.15 bits`) strictly below
    /// polymorphic columns ranked by informative entropy-band score (`occ * H_band`).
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
    /// Abstained: caller requested $> 256$ active columns (`MAX_POTTS_ACTIVE_COLS`) or $> 64$ under `ForcePrimalCholesky`.
    AbstainedTooManyActiveCols = 2,
    /// Abstained: invalid $\lambda \notin [0.01, 1.0)$ or non-positive/non-finite Cholesky pivot.
    AbstainedSingular = 3,
    /// Solved via direct $D \times D$ ($D = 20 K$) SPD Cholesky factorization $L L^T = \tilde{C}$ (contact-only `mfDCA`).
    PrimalCholesky = 4,
    /// Solved via mathematically equivalent $R \times R$ ($R = M_{\text{unique}} + 1$) Dual Woodbury identity (contact-only `mfDCA`).
    DualWoodbury = 5,
}

const _: () = assert!(core::mem::size_of::<PottsSolverRegime>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PottsSolverRegime>>() == 1);

impl PottsSolverRegime {
    /// Decodes a `PVEP` v6 wire discriminant byte (`1..=5`) fail-closed.
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::AbstainedLowNeff),
            2 => Some(Self::AbstainedTooManyActiveCols),
            3 => Some(Self::AbstainedSingular),
            4 => Some(Self::PrimalCholesky),
            5 => Some(Self::DualWoodbury),
            _ => None,
        }
    }

    /// Returns `true` iff this regime represents a solved contact `mfDCA` model
    /// (`PrimalCholesky` or `DualWoodbury`).
    #[inline]
    #[must_use]
    pub const fn is_solved(self) -> bool {
        matches!(self, Self::PrimalCholesky | Self::DualWoodbury)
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
        }
    }
}

/// Closed 1-byte Potts direct-coupling solve policy for hoisted/pooled epistasis table construction
/// (`INV-PLMDCA-LAZY-GATE-1`).
///
/// Decouples fast `CladeConservationProfile` + `GEMME` + bitmask `MI_APC` construction from
/// closed-form `mfDCA` contact inversion so fitness-only, batch, rescue, and non-primary-domain
/// audits pay zero Potts overhead while direct-contact epistasis paths retain `DualWoodbury` /
/// `PrimalCholesky` $F_{ij}^{\text{APC}}$ ranking.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PottsSolvePolicy {
    /// Solve lightweight contact-only Gaussian/mean-field DCA (`PrimalCholesky` / `DualWoodbury`)
    /// for $K \le 256$ direct-coupling `top_couplings` ranking.
    #[default]
    ContactMfDcaOnly = 1,
    /// Skip Potts direct-coupling inference completely (retaining `CladeConservationProfile`,
    /// `GEMME` `dms_delta_e` / `col_t_jet`, `col_residue_masks`, and bitmask `MI_APC`).
    Skip = 2,
}

const _: () = assert!(core::mem::size_of::<PottsSolvePolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PottsSolvePolicy>>() == 1);

impl PottsSolvePolicy {
    /// Returns the lattice supremum under `Skip < ContactMfDcaOnly`.
    #[inline]
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::ContactMfDcaOnly, _) | (_, Self::ContactMfDcaOnly) => Self::ContactMfDcaOnly,
            (Self::Skip, Self::Skip) => Self::Skip,
        }
    }

    /// Returns `true` iff a table built under `self` satisfies a request for `required`
    /// under `Skip < ContactMfDcaOnly`.
    #[inline]
    #[must_use]
    pub const fn satisfies(self, required: Self) -> bool {
        matches!(
            (self, required),
            (Self::ContactMfDcaOnly, _) | (Self::Skip, Self::Skip)
        )
    }
}

/// Linear-algebra backend dispatch policy for closed-form contact `mfDCA` (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PottsSolverBackend {
    /// Automatic $O(\min(D^3, R^3))$ dispatch: selects `DualWoodbury` when `K > 64` or
    /// `R <= D` (`R = M_unique + 1`, `D = 20 * K`), else `PrimalCholesky`.
    #[default]
    Auto = 1,
    /// Forces contact-only primal $D \times D$ `mfDCA` Cholesky inversion (`K <= 64`).
    ForcePrimalCholesky = 2,
    /// Forces contact-only dual $R \times R$ `mfDCA` Woodbury inversion (`K <= 256`).
    ForceDualWoodbury = 3,
}

const _: () = assert!(core::mem::size_of::<PottsSolverBackend>() == 1);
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
}

/// Compact, flat-1D zero-sum-gauge Potts direct-coupling model (`INV-POTTS-MFDCA-1..5`,
/// `INV-POTTS-256-FACTORED-1`).
///
/// Stores strictly contiguous 1D slabs (`fields_zs`, `PottsCouplingStorage`, `frob_raw`,
/// `frob_apc`) with zero jagged `Vec<Vec<T>>` allocations.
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
    storage: PottsCouplingStorage,
    frob_raw: Vec<f32>,
    frob_apc: Vec<f32>,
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
    /// Returns the solver regime (`PrimalCholesky` or `DualWoodbury`).
    #[inline]
    #[must_use]
    pub const fn regime(&self) -> PottsSolverRegime {
        self.regime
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
            PottsCouplingStorage::DenseUpper(_) => {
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

/// Entropy floor (`0.15 bits`) separating informative polymorphic columns from near-invariant
/// singleton noise (e.g. `199:1`, `H ≈ 0.045 bits`) when truncating `> max_active_cols`
/// (`INV-W1-POTTS-COLSEL-1`).
const POTTS_COLSEL_MIN_ENTROPY_BITS: f32 = 0.15;

/// Center (`1.5 bits`, ~2.83 effective states) of the 2–4-state coevolution entropy band used by
/// the single-pass SSOT Potts column selector (`INV-W1-POTTS-COLSEL-1`).
const POTTS_COLSEL_ENTROPY_BAND_CENTER: f32 = 1.5;

/// Width (`1.0 bits`) of the Gaussian coevolution entropy band, peaking cleanly across 2–4-state
/// switches (`H ∈ [1.0, 2.0]`) while demoting hyper-variable loops (`H → log2(20)`).
const POTTS_COLSEL_ENTROPY_BAND_SIGMA: f32 = 1.0;

/// Compact per-column MSA summary consumed by the single canonical `O(L_cols)` SSOT Potts
/// active-column selector (`INV-W1-POTTS-COLSEL-1`).
#[derive(Copy, Clone, Debug)]
struct PottsColSummary {
    col_idx: u16,
    active_states: u8,
    occ: f32,
    entropy_bits: f32,
    minor_allele_frac: f32,
}

impl PottsColSummary {
    /// Informative entropy-band score `occ * H_band(H)` peaking across the 2–4-state coevolution
    /// band (`H ∈ [1.0, 2.0] bits`).
    #[inline]
    fn band_score(self) -> f32 {
        let z = (self.entropy_bits - POTTS_COLSEL_ENTROPY_BAND_CENTER)
            / POTTS_COLSEL_ENTROPY_BAND_SIGMA;
        let h_band = (-0.5 * z * z).exp();
        let score = self.occ * h_band;
        if score.is_finite() {
            score.max(0.0)
        } else {
            0.0
        }
    }

    #[inline]
    fn above_entropy_floor(self) -> bool {
        self.entropy_bits >= POTTS_COLSEL_MIN_ENTROPY_BITS
    }
}

/// Builds a [`PottsColSummary`] from canonical 20-AA non-gap counts when the column passes exact
/// `>= 50%` non-gap occupancy (`2 * n_non_gap >= n_rows`) and `>= 2` active states.
#[inline]
fn summarize_potts_column(
    col_idx: u16,
    counts: &[u32; POTTS_NON_GAP_STATES],
    n_non_gap: u32,
    n_rows: usize,
) -> Option<PottsColSummary> {
    // Exact integer occupancy >= 0.50 check (`2 * n_non_gap >= n_rows`) avoiding f32 rounding drift.
    if n_non_gap < 2 || (n_non_gap as usize).saturating_mul(2) < n_rows {
        return None;
    }
    let inv_ng = 1.0 / (n_non_gap as f32);
    let mut active_states = 0u8;
    let mut max_count = 0u32;
    let mut entropy = 0.0f32;
    for &c in counts {
        if c > 0 {
            active_states += 1;
            max_count = max_count.max(c);
            let p = (c as f32) * inv_ng;
            entropy -= p * p.log2();
        }
    }
    if active_states < 2 {
        return None;
    }
    let occ = (n_non_gap as f32) / (n_rows as f32);
    let minor_allele_frac = (1.0 - (max_count as f32) * inv_ng).clamp(0.0, 1.0);
    Some(PottsColSummary {
        col_idx,
        active_states,
        occ,
        entropy_bits: entropy.max(0.0),
        minor_allele_frac,
    })
}

/// Canonical `O(L_cols log L_cols)` SSOT Potts active-column selector (`INV-W1-POTTS-COLSEL-1`).
///
/// Retains every qualifying polymorphic column when `summaries.len() <= cap`. When truncating
/// `> cap`, strictly demotes sub-floor noise (`H < 0.15 bits`) below polymorphic columns
/// (`H >= 0.15 bits`), ranks within each tier by descending informative entropy-band score
/// `occ * H_band(H)` (with `minor_allele_frac` and ascending `col_idx` tie-breakers), and returns
/// selected column indices sorted strictly ascending.
fn select_potts_active_columns_from_summaries(
    mut summaries: Vec<PottsColSummary>,
    cap: usize,
) -> Vec<u16> {
    if summaries.len() > cap {
        summaries.sort_unstable_by(|a, b| {
            b.above_entropy_floor()
                .cmp(&a.above_entropy_floor())
                .then_with(|| b.band_score().total_cmp(&a.band_score()))
                .then_with(|| b.minor_allele_frac.total_cmp(&a.minor_allele_frac))
                .then_with(|| b.active_states.cmp(&a.active_states))
                .then_with(|| a.col_idx.cmp(&b.col_idx))
        });
        summaries.truncate(cap);
    }
    summaries.sort_unstable_by_key(|s| s.col_idx);
    summaries.into_iter().map(|s| s.col_idx).collect()
}

/// Selects up to `max_active_cols.min(MAX_POTTS_ACTIVE_COLS)` polymorphic columns satisfying
/// canonical `>= 50%` non-gap occupancy (`2 * n_non_gap >= n_rows`, `>= 2` canonical AA states)
/// within `scope` from `col_residue_masks`, returned sorted ascending by column index
/// (`INV-POTTS-OCC50-SCOPE-4`, `INV-W1-POTTS-COLSEL-1`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Active column indices are clamped to < u16::MAX by PottsColumnScope::col_range"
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
    let mut summaries = Vec::with_capacity(col_hi - col_lo);

    for (col_idx, masks) in col_residue_masks
        .iter()
        .enumerate()
        .take(col_hi)
        .skip(col_lo)
    {
        let mut n_non_gap = 0u32;
        for (w_idx, &word) in masks[NON_GAP_BITMASK_SLOT]
            .0
            .iter()
            .enumerate()
            .take(words_needed)
        {
            let valid = valid_row_word_mask(w_idx, n_rows);
            n_non_gap += (word & valid).count_ones();
        }
        if n_non_gap < 2 || (n_non_gap as usize).saturating_mul(2) < n_rows {
            continue;
        }
        let mut counts = [0u32; POTTS_NON_GAP_STATES];
        for (aa_idx, aa_mask) in masks[..POTTS_NON_GAP_STATES].iter().enumerate() {
            let mut c = 0u32;
            for (w_idx, &word) in aa_mask.0.iter().enumerate().take(words_needed) {
                c += (word & valid_row_word_mask(w_idx, n_rows)).count_ones();
            }
            counts[aa_idx] = c;
        }
        if let Some(summary) = summarize_potts_column(col_idx as u16, &counts, n_non_gap, n_rows) {
            summaries.push(summary);
        }
    }
    select_potts_active_columns_from_summaries(summaries, cap)
}

/// Selects up to `max_active_cols.min(MAX_POTTS_ACTIVE_COLS)` polymorphic columns satisfying
/// canonical `>= 50%` non-gap occupancy (`2 * n_non_gap >= n_rows`, `>= 2` canonical AA states)
/// within `scope` from a row-major `n_rows × c_len` flat MSA, returned sorted ascending by column
/// index (`INV-POTTS-OCC50-SCOPE-4`, `INV-W1-POTTS-COLSEL-1`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Active column indices are clamped to < u16::MAX by PottsColumnScope::col_range"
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
    let mut summaries = Vec::with_capacity(span_len);
    for rel in 0..span_len {
        if let Some(summary) =
            summarize_potts_column((col_lo + rel) as u16, &counts[rel], non_gaps[rel], n_rows)
        {
            summaries.push(summary);
        }
    }
    select_potts_active_columns_from_summaries(summaries, cap)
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
            if ekeberg_pair_ge_80pct(row_u, row_v, ng_u, ng_v) {
                neighbor_counts[u] = neighbor_counts[u].saturating_add(mults[v]);
                neighbor_counts[v] = neighbor_counts[v].saturating_add(mult_u);
            }
        }
    }

    // Each unique group of `mults[u]` identical rows contributes `mults[u] / neighbor_counts[u]`.
    let mut norm_weights = Vec::with_capacity(m_unique);
    let mut total_w = 0.0f64;
    for u in 0..m_unique {
        let w = f64::from(mults[u]) / f64::from(neighbor_counts[u].max(1));
        norm_weights.push(w);
        total_w += w;
    }
    if !total_w.is_finite() || total_w <= 0.0 {
        return None;
    }
    let inv_total = 1.0 / total_w;
    for w in &mut norm_weights {
        *w *= inv_total;
    }
    Some(WeightedUniqueActiveMsa {
        unique_rows,
        m_unique,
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

/// Raw solution shared across `PrimalCholesky` and `DualWoodbury` prior to Dunn APC and packing.
struct RawPottsSolution {
    fields_zs: Vec<[f64; POTTS_NON_GAP_STATES]>,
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
        for &f in &freqs.f1[i][..POTTS_NON_GAP_STATES] {
            s_i += f;
            q_i += f * f;
        }
        *s_slot = s_i;
        gamma += q_i + s_i * s_i;

        let delta_sum = s_i - (POTTS_NON_GAP_STATES as f64) * inv_q;
        for &f in &freqs.f1[i][..POTTS_NON_GAP_STATES] {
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
        storage: PottsCouplingStorage::FactoredWoodbury {
            r_dim,
            r_stride,
            state_to_row: layout.state_to_row,
            yt_zs,
        },
        frob_raw,
    })
}

/// Applies Dunn et al. (2008) APC correction to Frobenius norms (with `K == 2` guard) and packs
/// the finalized solution into a compact `f32` [`PottsDirectCouplingModel`].
#[expect(
    clippy::cast_possible_truncation,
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

    let use_dual = match cfg.backend {
        PottsSolverBackend::ForceDualWoodbury => true,
        PottsSolverBackend::ForcePrimalCholesky => false,
        PottsSolverBackend::Auto => {
            let d = k * POTTS_NON_GAP_STATES;
            let r = msa.m_unique + 1;
            k > MAX_PRIMAL_CHOLESKY_ACTIVE_COLS || r <= d
        }
    };
    let lambda_f64 = f64::from(cfg.pseudocount_lambda);
    let (regime, raw_opt) = if use_dual {
        let freqs = accumulate_empirical_freqs(&msa, k, lambda_f64, false);
        (
            PottsSolverRegime::DualWoodbury,
            solve_dual_woodbury(&msa, &freqs, k, lambda_f64),
        )
    } else {
        let freqs = accumulate_empirical_freqs(&msa, k, lambda_f64, true);
        (
            PottsSolverRegime::PrimalCholesky,
            solve_primal_cholesky(&freqs, k, lambda_f64),
        )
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

/// Solves bounded **homolog-only (`rows 1..n_rows`, Row 0 stripped!)** `GaussDCA` ($\lambda = 0.8$,
/// $R \le 513$, $K_{\text{active}} \le 256$, $N_{\text{eff}} \ge 64.0$) from a flat row-major
/// `n_rows × c_len` MSA matrix (`INV-V40-POOLING-ORDER-3`, `INV-V40-SHARD-V4-2`).
///
/// Row 0 (query/anchor WT) is strictly stripped before active-column selection and covariance
/// inversion, guaranteeing bit-exact `max |Δ| == 0.0` invariance under arbitrary mutations to Row 0.
///
/// Returns:
/// - Directed top-20 long-range (`|i - j| >= 6`) CSR `(row_offsets, edge_dst, edge_frob_apc_f16)`
/// - When `emit_j_pairs == true`: canonical undirected (`src < dst`) top-8 reciprocal pairs with
///   zero-sum `J_Gauss [20×20]` quantized to 408 B [`GaussDcaPairRecord`].
#[must_use]
pub fn solve_homolog_gauss_dca_from_flat_msa(
    flat_msa: &[u8],
    n_rows: usize,
    c_len: usize,
    effective_neff: f32,
    emit_j_pairs: bool,
) -> Option<HomologGaussDcaResult> {
    if !effective_neff.is_finite()
        || effective_neff < MIN_POTTS_EFFECTIVE_NEFF
        || c_len <= GAUSS_DCA_MIN_SEQ_SEP
        || n_rows < 3
        || n_rows.checked_mul(c_len) != Some(flat_msa.len())
    {
        return None;
    }
    // Strip Row 0 (query WT) unconditionally so Row 0 bytes are never read.
    let n_hom = (n_rows - 1).min(GAUSS_DCA_MAX_HOMOLOG_ROWS);
    let hom_msa = &flat_msa[c_len..c_len + n_hom * c_len];

    let cfg = PottsSolverConfig {
        pseudocount_lambda: GAUSS_DCA_DEFAULT_LAMBDA,
        max_active_cols: MAX_POTTS_ACTIVE_COLS,
        backend: PottsSolverBackend::Auto,
        column_scope: PottsColumnScope::FullOccupancyFiltered,
    };
    let outcome = solve_potts_from_flat_msa(hom_msa, n_hom, c_len, effective_neff, cfg);
    let model = outcome.model?;
    Some(extract_gauss_dca_csr_and_pairs(&model, c_len, emit_j_pairs))
}

fn extract_gauss_dca_csr_and_pairs(
    model: &PottsDirectCouplingModel,
    c_len: usize,
    emit_j_pairs: bool,
) -> HomologGaussDcaResult {
    let active_cols = model.active_cols();
    let k = active_cols.len();
    let mut row_offsets = Vec::with_capacity(c_len + 1);
    let mut edge_dst: Vec<u16> = Vec::new();
    let mut edge_frob_apc_f16: Vec<u16> = Vec::new();

    // Per-active-slot top-8 long-range partner slots for reciprocal pair intersection.
    let mut top8_slots: Vec<[u16; GAUSS_DCA_TOP_K_RECIP_PAIRS]> = if emit_j_pairs {
        vec![[u16::MAX; GAUSS_DCA_TOP_K_RECIP_PAIRS]; k]
    } else {
        Vec::new()
    };
    let mut top8_lens: Vec<usize> = if emit_j_pairs {
        vec![0usize; k]
    } else {
        Vec::new()
    };

    let mut cand: Vec<(f32, f32, u16, usize)> = Vec::with_capacity(k);
    for col_i in 0..c_len {
        row_offsets.push(u32::try_from(edge_dst.len()).unwrap_or(u32::MAX));
        let Some(u) = model.active_slot(col_i) else {
            continue;
        };
        cand.clear();
        for (v, &col_j_u16) in active_cols.iter().enumerate() {
            let col_j = usize::from(col_j_u16);
            if col_i.abs_diff(col_j) < GAUSS_DCA_MIN_SEQ_SEP {
                continue;
            }
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            let pair_idx = upper_pair_index(lo, hi, k);
            let f_apc = model.frob_apc[pair_idx];
            let f_raw = model.frob_raw[pair_idx];
            if f_apc.is_finite() && f_apc > 0.0 {
                cand.push((f_apc, f_raw, col_j_u16, v));
            }
        }
        cand.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        cand.truncate(GAUSS_DCA_TOP_K_CSR);
        for (rank, &(f_apc, _, dst_u16, v_slot)) in cand.iter().enumerate() {
            edge_dst.push(dst_u16);
            edge_frob_apc_f16.push(crate::biophysics::pvvep::f32_to_f16_bits(f_apc));
            if emit_j_pairs
                && rank < GAUSS_DCA_TOP_K_RECIP_PAIRS
                && let Ok(v_u16) = u16::try_from(v_slot)
            {
                top8_slots[u][rank] = v_u16;
                top8_lens[u] = rank + 1;
            }
        }
    }
    row_offsets.push(u32::try_from(edge_dst.len()).unwrap_or(u32::MAX));

    let mut j_pairs: Vec<GaussDcaPairRecord> = Vec::new();
    if emit_j_pairs {
        let mut j_block = [0.0f32; POTTS_BLOCK_LEN];
        for (u, &src_u16) in active_cols.iter().enumerate() {
            let u_u16 = u16::try_from(u).unwrap_or(u16::MAX);
            let mut recip_vs: [usize; GAUSS_DCA_TOP_K_RECIP_PAIRS] =
                [0; GAUSS_DCA_TOP_K_RECIP_PAIRS];
            let mut n_recip = 0usize;
            for &v_u16 in &top8_slots[u][..top8_lens[u]] {
                let v = usize::from(v_u16);
                if v <= u {
                    continue;
                }
                if top8_slots[v][..top8_lens[v]].contains(&u_u16) {
                    recip_vs[n_recip] = v;
                    n_recip += 1;
                }
            }
            recip_vs[..n_recip].sort_unstable();
            for &v in &recip_vs[..n_recip] {
                let dst_u16 = active_cols[v];
                for a in 0..POTTS_NON_GAP_STATES {
                    let row_off = a * POTTS_NON_GAP_STATES;
                    for b in 0..POTTS_NON_GAP_STATES {
                        j_block[row_off + b] = model.coupling_entry_by_slot(u, a, v, b);
                    }
                }
                j_pairs.push(GaussDcaPairRecord::quantize_zero_sum_block(
                    src_u16, dst_u16, &j_block,
                ));
            }
        }
    }

    HomologGaussDcaResult {
        row_offsets,
        edge_dst,
        edge_frob_apc_f16,
        j_pairs,
        active_col_count: k,
    }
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
        let mut_list: Vec<(usize, Residue, Residue)> = (0..c_len.min(4))
            .map(|c| {
                let w = wt_at_col[c].expect("wt");
                (c, w, Residue::ALL[(w.as_usize() + 1) % 20])
            })
            .collect();
        for d in 1..=mut_list.len() {
            let slice = &mut_list[..d];
            assert!((mp.multi_mutant_delta_j(slice) - md.multi_mutant_delta_j(slice)).abs() < 1e-5);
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

        // 2. Full K = 256 DualWoodbury solve via Auto backend (factored Woodbury basis)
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
        assert_eq!(out_256.regime, PottsSolverRegime::DualWoodbury);
        let model_256 = out_256.model.expect("K=256 DualWoodbury model");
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
            PottsCouplingStorage::DenseUpper(_) => {
                panic!("expected FactoredWoodbury storage")
            }
        }

        let wt_at_col: Vec<Option<Residue>> = (0..c_len)
            .map(|c| Some(Residue::ALL[usize::from(flat[c])]))
            .collect();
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
        }
    }

    #[test]
    fn test_potts_solve_policy_niche_and_default() {
        assert_eq!(core::mem::size_of::<PottsSolvePolicy>(), 1);
        assert_eq!(core::mem::size_of::<Option<PottsSolvePolicy>>(), 1);
        assert_eq!(
            PottsSolvePolicy::default(),
            PottsSolvePolicy::ContactMfDcaOnly
        );
        assert_eq!(
            PottsSolvePolicy::Skip.join(PottsSolvePolicy::Skip),
            PottsSolvePolicy::Skip
        );
        assert_eq!(
            PottsSolvePolicy::Skip.join(PottsSolvePolicy::ContactMfDcaOnly),
            PottsSolvePolicy::ContactMfDcaOnly
        );
        assert_eq!(
            PottsSolvePolicy::ContactMfDcaOnly.join(PottsSolvePolicy::Skip),
            PottsSolvePolicy::ContactMfDcaOnly
        );
        assert!(PottsSolvePolicy::Skip.satisfies(PottsSolvePolicy::Skip));
        assert!(!PottsSolvePolicy::Skip.satisfies(PottsSolvePolicy::ContactMfDcaOnly));
        assert!(PottsSolvePolicy::ContactMfDcaOnly.satisfies(PottsSolvePolicy::Skip));
        assert!(PottsSolvePolicy::ContactMfDcaOnly.satisfies(PottsSolvePolicy::ContactMfDcaOnly));
        assert!(PottsSolverRegime::from_u8(6).is_none());
        assert!(super::super::EpistaticFitnessModel::from_u8(3).is_none());
        assert!(super::super::EpistaticFitnessModel::from_u8(4).is_none());
    }

    #[test]
    fn test_homolog_gauss_dca_wt_invariance_and_quantization_fidelity() {
        let c_len = 24usize;
        let n_rows = 129usize; // Row 0 + 128 homologs
        let mut flat = build_markov_chain_msa(n_rows, c_len, 0xCAFE_BABE);
        // Inject strong long-range (|i - j| >= 6) direct coupling between col 2 and col 18.
        let mut rng = SplitMix64(0x1234_5678);
        for r in 1..n_rows {
            let s = (rng.next_u64() % 6) as u8;
            flat[r * c_len + 2] = s;
            flat[r * c_len + 18] = if rng.next_f64() < 0.90 {
                s
            } else {
                (s + 1) % 6
            };
        }

        // Neff < 64.0 must abstain cleanly.
        assert!(solve_homolog_gauss_dca_from_flat_msa(&flat, n_rows, c_len, 63.9, true).is_none());

        let base = solve_homolog_gauss_dca_from_flat_msa(&flat, n_rows, c_len, 128.0, true)
            .expect("solved homolog GaussDCA");
        assert_eq!(base.row_offsets.len(), c_len + 1);
        assert!(!base.edge_dst.is_empty());
        assert!(!base.j_pairs.is_empty());

        // Mutate Row 0 completely across all columns -> output MUST be bit-identical (`max |Δ| == 0.0`).
        let mut mut_flat = flat.clone();
        for slot in mut_flat.iter_mut().take(c_len) {
            *slot = (*slot + 7) % 20;
        }
        let mutated = solve_homolog_gauss_dca_from_flat_msa(&mut_flat, n_rows, c_len, 128.0, true)
            .expect("solved mutated Row 0 GaussDCA");
        assert_eq!(
            base, mutated,
            "Homolog-only GaussDCA must be bit-invariant to Row 0 mutations"
        );

        // Verify canonical undirected ordering, |src - dst| >= 6, and < 1% i8 quantization fidelity.
        let hom_only = &flat[c_len..];
        let direct_model = solve_potts_from_flat_msa(
            hom_only,
            n_rows - 1,
            c_len,
            128.0,
            PottsSolverConfig {
                pseudocount_lambda: GAUSS_DCA_DEFAULT_LAMBDA,
                ..PottsSolverConfig::default()
            },
        )
        .model
        .expect("direct model");

        let mut found_2_18 = false;
        for w in base.j_pairs.windows(2) {
            assert!((w[0].src, w[0].dst) < (w[1].src, w[1].dst));
        }
        for rec in &base.j_pairs {
            assert!(rec.src < rec.dst);
            assert!(usize::from(rec.dst - rec.src) >= GAUSS_DCA_MIN_SEQ_SEP);
            assert_eq!(rec.pad, 0);
            if rec.src == 2 && rec.dst == 18 {
                found_2_18 = true;
            }
            let deq = rec.dequantize();
            let mut max_abs = 0.0f32;
            let mut max_err = 0.0f32;
            for a in 0..POTTS_NON_GAP_STATES {
                for b in 0..POTTS_NON_GAP_STATES {
                    let exact = direct_model.coupling_entry(
                        usize::from(rec.src),
                        a,
                        usize::from(rec.dst),
                        b,
                    );
                    let approx = deq[a * POTTS_NON_GAP_STATES + b];
                    max_abs = max_abs.max(exact.abs());
                    max_err = max_err.max((exact - approx).abs());
                }
            }
            if max_abs > 1e-4 {
                let rel_err = max_err / max_abs;
                assert!(
                    rel_err < 0.01,
                    "pair ({}, {}): i8 quantization rel_err={rel_err:.5} >= 1% (max_err={max_err}, max_abs={max_abs})",
                    rec.src,
                    rec.dst
                );
            }
        }
        assert!(
            found_2_18,
            "strongly coupled long-range pair (2, 18) must appear in top-8 reciprocal J_Gauss pairs"
        );
    }

    #[test]
    fn test_potts_colsel_ssot_retains_40_coevolving_over_260_singleton_noise() {
        // Synthetic 300-column, 200-row MSA (`INV-W1-POTTS-COLSEL-1`):
        // - 260 singleton-noise columns (`199:1`, H ≈ 0.045 bits < 0.15 floor)
        // - 40 coevolving 2-state switch columns (`100:100`, H = 1.0 bits >= 0.15 floor)
        // Placed at the tail (cols 260..300) so tie-breaking cannot accidentally rescue them.
        let n_rows = 200usize;
        let c_len = 300usize;
        let mut flat = vec![0u8; n_rows * c_len];
        let mut bitmasks = vec![[SampledRowBitmask::default(); 21]; c_len];

        for r in 0..n_rows {
            // 260 singleton-noise columns: 199 rows AA=0, 1 row (r == 0) AA=1.
            for c in 0..260 {
                let aa = u8::from(r == 0);
                flat[r * c_len + c] = aa;
                bitmasks[c][usize::from(aa)].set(r);
                bitmasks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
            // 40 coevolving switch columns: 100 rows AA=2, 100 rows AA=3.
            let switch_aa = if r < 100 { 2u8 } else { 3u8 };
            for c in 260..300 {
                flat[r * c_len + c] = switch_aa;
                bitmasks[c][usize::from(switch_aa)].set(r);
                bitmasks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }

        let sel_flat = select_potts_active_columns_from_flat_msa(
            &flat,
            n_rows,
            c_len,
            MAX_POTTS_ACTIVE_COLS,
            PottsColumnScope::FullOccupancyFiltered,
        );
        let sel_mask = select_potts_active_columns_from_bitmasks(
            &bitmasks,
            n_rows,
            MAX_POTTS_ACTIVE_COLS,
            PottsColumnScope::FullOccupancyFiltered,
        );
        assert_eq!(
            sel_flat, sel_mask,
            "bitmask and flat-MSA Potts column selectors must be bit-identical"
        );
        assert_eq!(sel_flat.len(), MAX_POTTS_ACTIVE_COLS);
        assert!(
            sel_flat.windows(2).all(|w| w[0] < w[1]),
            "selected columns must be strictly ascending"
        );
        let retained_coevolving = (260u16..300u16)
            .filter(|c| sel_flat.binary_search(c).is_ok())
            .count();
        assert_eq!(
            retained_coevolving, 40,
            "SSOT selector must retain all 40/40 coevolving switches over 260 singleton-noise columns"
        );

        // Also verify 2-4 state coevolution columns outrank 20-state hyper-variable uniform loops
        // when both are above the H >= 0.15 floor and total > 256.
        let mut flat_hv = vec![0u8; n_rows * c_len];
        let mut mask_hv = vec![[SampledRowBitmask::default(); 21]; c_len];
        for r in 0..n_rows {
            // 260 uniform 20-state hyper-variable columns (H = log2(20) ≈ 4.32 bits).
            let hv_aa = u8::try_from(r % 20).expect("mod 20");
            for c in 0..260 {
                flat_hv[r * c_len + c] = hv_aa;
                mask_hv[c][usize::from(hv_aa)].set(r);
                mask_hv[c][NON_GAP_BITMASK_SLOT].set(r);
            }
            // 40 2-state coevolving switches (H = 1.0 bits).
            let sw_aa = if r < 100 { 4u8 } else { 5u8 };
            for c in 260..300 {
                flat_hv[r * c_len + c] = sw_aa;
                mask_hv[c][usize::from(sw_aa)].set(r);
                mask_hv[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        let sel_hv_flat = select_potts_active_columns_from_flat_msa(
            &flat_hv,
            n_rows,
            c_len,
            MAX_POTTS_ACTIVE_COLS,
            PottsColumnScope::FullOccupancyFiltered,
        );
        let sel_hv_mask = select_potts_active_columns_from_bitmasks(
            &mask_hv,
            n_rows,
            MAX_POTTS_ACTIVE_COLS,
            PottsColumnScope::FullOccupancyFiltered,
        );
        assert_eq!(sel_hv_flat, sel_hv_mask);
        let retained_over_hv = (260u16..300u16)
            .filter(|c| sel_hv_flat.binary_search(c).is_ok())
            .count();
        assert_eq!(
            retained_over_hv, 40,
            "entropy-band selector must retain all 40/40 2-state switches over 20-state uniform loops"
        );
    }
}
