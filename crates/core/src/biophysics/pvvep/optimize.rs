//! Pure-Safe-Rust `PVVEP08` Potts-Guided Construct Optimizer (`pvault_core::biophysics::pvvep::optimize`).
//!
//! Operates directly on a validated [`Pvvep08FusedOutput`] (`Struct3dTowerV4` and/or `EvoTowerV6`
//! weighted by `sqrt(w_i w_j) / T*`, plus optional Global Rank-`R` Hopfield modes up to
//! `PVVEP07_MAX_MEMBERS * PVVEP07_MAX_HOPFIELD_RANK = 320`) with zero duplication of `[f32; 400]`
//! coupling or Hopfield `W` slabs, `#![forbid(unsafe_code)]`, deterministic built-in
//! `SplitMix64`/`Xoshiro256**` PRNG, and exact physical-nat Hamiltonian parity with
//! [`Pvvep08FusedOutput::score_multi_mutant_nats`] and
//! [`Pvvep08FusedOutput::score_substitutions_decomposed`].
//!
//! Supports:
//! - All `PVVEP08` regimes: Dual (`3D + Evo`), `3D-only` (`evo == None`), and `Evo-only`
//!   (`struct3d == None`)
//! - Order-canonical bounded [`OptimizeStrategy::BeamSearch`] with direct dual-tower CSR + Hopfield
//!   epistatic-pair lookahead
//! - Budget-preserving [`OptimizeStrategy::GibbsMcmc`] annealing with exact `INV-W1-MCMC-DB-1`
//!   detailed-balance 2-site support swaps and coupled-edge / Hopfield block updates
//! - Hybrid [`OptimizeStrategy::BeamThenMcmc`] refinement
//! - Per-site canonical AA bitmask constraints (including forced-mutation sites and locked
//!   non-canonical wild-type residues) and greedy pairwise Hamming diversity selection.

use core::cmp::Ordering;
use core::fmt;
use core::num::{NonZeroU16, NonZeroU32, NonZeroUsize};
use std::collections::{BinaryHeap, HashSet};

use serde::{Deserialize, Serialize};

use super::kernel_v2::Pvvep07TowerOutput;
use super::pvvep08_fusion::{
    Pvvep08FusedOutput, compute_pvvep08_tower_cond_w_f64, sanitize_potts_temp,
};
use super::types::{
    MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, PVVEP07_MAX_HOPFIELD_RANK, PVVEP07_MAX_MEMBERS,
};

/// Bitmask covering all 20 canonical amino-acid channels (`0..20`).
pub const CANONICAL_AA_MASK: u32 = (1u32 << NUM_AA_CHANNELS) - 1;

/// Maximum concatenated multi-member Hopfield rank (`5 * 64 = 320`).
const MAX_ENSEMBLE_HOPFIELD_RANK: usize = PVVEP07_MAX_MEMBERS * PVVEP07_MAX_HOPFIELD_RANK;

/// Maximum permitted transpose asymmetry `|J_{i->j}[a, b] - J_{j->i}[b, a]|` on reciprocal edges.
const J_SYMMETRY_TOL: f32 = 1.0e-4;

/// Cutoff below which `exp(x)` is below `f64` machine epsilon (`e^-36 < 2.4e-16`), avoiding wasted
/// transcendental calls in low-temperature Boltzmann sampling.
const LOG_EXP_UNDERFLOW_CUTOFF: f64 = -36.0;

/// Per-site amino-acid search constraint over the 20 canonical amino acids (`0..20`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiteConstraint {
    /// Site is locked to wild-type and cannot be mutated.
    /// Mandatory for any site with non-canonical wild-type byte (`wt_aa[i] >= 20`).
    Locked,
    /// Any of the 20 canonical amino acids (including wild-type) is allowed.
    #[default]
    AnyCanonical,
    /// Explicit bitmask over canonical amino-acid channels `0..20` (`bit a` permits AA `a`).
    ///
    /// - Bits `>= 20` or an empty mask (`0`) are rejected fail-closed during validation.
    /// - Excluding `wt_aa[i]` while allowing `>= 1` non-WT AA creates a **forced-mutation site**.
    /// - Allowing only `1 << wt_aa[i]` behaves identically to [`SiteConstraint::Locked`].
    AllowedMask(u32),
}

impl SiteConstraint {
    /// Builds a single-AA [`SiteConstraint::AllowedMask`] if `aa < 20`.
    #[inline]
    #[must_use]
    pub const fn from_aa(aa: u8) -> Option<Self> {
        if (aa as usize) < NUM_AA_CHANNELS {
            Some(Self::AllowedMask(1u32 << aa))
        } else {
            None
        }
    }

    /// Builds an [`SiteConstraint::AllowedMask`] from a non-empty slice of canonical AA indices.
    /// Returns `None` if `aas` is empty or contains any byte `>= 20`.
    #[must_use]
    pub const fn from_aas(aas: &[u8]) -> Option<Self> {
        if aas.is_empty() {
            return None;
        }
        let mut mask = 0u32;
        let mut idx = 0usize;
        while idx < aas.len() {
            let aa = aas[idx];
            if (aa as usize) >= NUM_AA_CHANNELS {
                return None;
            }
            mask |= 1u32 << aa;
            idx += 1;
        }
        Some(Self::AllowedMask(mask))
    }

    /// Returns default per-site constraints for `wt_aa`: [`SiteConstraint::AnyCanonical`] on
    /// canonical residues (`< 20`) and [`SiteConstraint::Locked`] on non-canonical residues (`>= 20`).
    #[must_use]
    pub fn default_for_wt(wt_aa: &[u8]) -> Vec<Self> {
        wt_aa
            .iter()
            .map(|&aa| {
                if usize::from(aa) < NUM_AA_CHANNELS {
                    Self::AnyCanonical
                } else {
                    Self::Locked
                }
            })
            .collect()
    }
}

/// Validated inclusive mutation-count budget (`1 <= min_mutations <= max_mutations`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MutationBudget {
    pub min_mutations: NonZeroU16,
    pub max_mutations: NonZeroU16,
}

impl MutationBudget {
    /// Constructs a validated inclusive mutation budget (`min_mutations <= max_mutations`).
    pub const fn new(
        min_mutations: NonZeroU16,
        max_mutations: NonZeroU16,
    ) -> Result<Self, PvvepOptimizeError> {
        if min_mutations.get() > max_mutations.get() {
            return Err(PvvepOptimizeError::InvalidMutationBudget {
                min_mutations: min_mutations.get(),
                max_mutations: max_mutations.get(),
            });
        }
        Ok(Self {
            min_mutations,
            max_mutations,
        })
    }

    /// Constructs an exact-Hamming mutation budget (`min == max == count`).
    #[inline]
    #[must_use]
    pub const fn exact(count: NonZeroU16) -> Self {
        Self {
            min_mutations: count,
            max_mutations: count,
        }
    }
}

/// Search strategy for Potts-guided multi-mutant construct optimization.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizeStrategy {
    /// Deterministic order-canonical bounded beam search with direct CSR epistatic-pair lookahead.
    BeamSearch { beam_width: NonZeroUsize },
    /// Deterministic seeded Gibbs/MCMC simulated annealing with budget-preserving 2-site support
    /// swaps and coupled-edge block moves.
    GibbsMcmc {
        num_chains: NonZeroUsize,
        steps_per_chain: NonZeroUsize,
        temp_start: f32,
        temp_end: f32,
        seed: u64,
    },
    /// Bounded beam search followed by seeded Gibbs/MCMC refinement initialized from top beam basins.
    BeamThenMcmc {
        beam_width: NonZeroUsize,
        num_chains: NonZeroUsize,
        steps_per_chain: NonZeroUsize,
        temp_start: f32,
        temp_end: f32,
        seed: u64,
    },
}

/// Complete configuration for [`optimize_constructs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizeConfig {
    /// Per-site constraints of length `output.seq_len`.
    pub site_constraints: Vec<SiteConstraint>,
    /// Inclusive mutation count bounds (`min_mutations <= hamming <= max_mutations`).
    pub budget: MutationBudget,
    /// Maximum number of diverse constructs to return (sorted descending by `total_delta_e`).
    pub top_k: NonZeroUsize,
    /// Minimum pairwise Hamming distance between any two returned constructs (`0` disables diversity pruning).
    pub min_pairwise_hamming: u16,
    /// Optimization algorithm and hyperparameters.
    pub strategy: OptimizeStrategy,
}

/// Canonical single-site substitution in an [`OptimizedConstruct`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SiteMutation {
    /// 0-based residue index in `0..seq_len`.
    pub pos: u16,
    /// Wild-type canonical amino-acid index (`0..20`).
    pub wt: u8,
    /// Mutant canonical amino-acid index (`0..20`, `mut_aa != wt`).
    pub mut_aa: u8,
}

/// Proposed multi-mutant construct with exact additive + epistatic Potts $\Delta E$ decomposition
/// in calibrated `T = 1.0` physical nats (`delta_e_bits * LN_2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizedConstruct {
    /// Canonical mutation list strictly sorted by `pos` ascending.
    pub mutations: Vec<SiteMutation>,
    /// Exact total Potts $\Delta E = E(x) - E(x_{\text{wt}})$ in calibrated physical nats
    /// (`additive_delta_e + epistatic_delta_e`).
    pub total_delta_e: f64,
    /// Sum of single-mutant Potts $\Delta E$ terms in calibrated physical nats.
    pub additive_delta_e: f64,
    /// Exact pairwise + Hopfield epistatic correction in calibrated physical nats
    /// (`total_delta_e - additive_delta_e`).
    pub epistatic_delta_e: f64,
    /// Hamming distance from wild-type (`mutations.len()`).
    pub hamming_from_wt: u16,
}

/// Fail-closed validation and satisfiability errors for [`optimize_constructs`].
#[derive(Clone, Debug, PartialEq)]
pub enum PvvepOptimizeError {
    InvalidSeqLen {
        seq_len: usize,
        max: usize,
    },
    NoActiveTower,
    ShapeMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    InvalidSiteWeight {
        tower: &'static str,
        site: usize,
        weight: f32,
    },
    HopfieldRankExceedsMax {
        tower: &'static str,
        rank: usize,
        max: usize,
    },
    InvalidHopfieldShape {
        tower: &'static str,
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    NonFiniteHopfield {
        tower: &'static str,
    },
    NonFiniteField {
        site: usize,
        aa: u8,
    },
    NonFiniteCoupling {
        site: usize,
        slot: usize,
    },
    EdgeOutOfBounds {
        site: usize,
        slot: usize,
        nbr: usize,
        seq_len: usize,
    },
    SelfLoopEdge {
        site: usize,
        slot: usize,
    },
    DuplicateNeighbor {
        site: usize,
        slot: usize,
        nbr: usize,
    },
    InvalidReciprocalEdge {
        site: usize,
        slot: usize,
        nbr: usize,
        rev_slot: usize,
    },
    NonZeroNonReciprocalCoupling {
        site: usize,
        slot: usize,
        nbr: usize,
    },
    AsymmetricCoupling {
        site: usize,
        nbr: usize,
        aa_a: u8,
        aa_b: u8,
        forward: f32,
        reverse: f32,
    },
    ConstraintLengthMismatch {
        actual: usize,
        expected: usize,
    },
    NonCanonicalMutableSite {
        site: usize,
        wt_aa: u8,
    },
    InvalidAllowedMask {
        site: usize,
        mask: u32,
    },
    EmptyAllowedMask {
        site: usize,
    },
    InvalidMutationBudget {
        min_mutations: u16,
        max_mutations: u16,
    },
    ForcedMutationsExceedBudget {
        forced: usize,
        max_mutations: u16,
    },
    MaxMutationsExceedsMutableSites {
        max_mutations: u16,
        mutable_sites: usize,
    },
    InvalidTemperatureSchedule {
        temp_start: f32,
        temp_end: f32,
    },
}

impl PvvepOptimizeError {
    fn fmt_graph_error(&self, f: &mut fmt::Formatter<'_>) -> Option<fmt::Result> {
        Some(match self {
            Self::InvalidSeqLen { seq_len, max } => {
                write!(f, "invalid seq_len {seq_len} (expected 1..={max})")
            }
            Self::NoActiveTower => {
                write!(f, "Pvvep08FusedOutput has neither struct3d nor evo tower")
            }
            Self::ShapeMismatch {
                field,
                actual,
                expected,
            } => write!(
                f,
                "shape mismatch for {field}: actual {actual}, expected {expected}"
            ),
            Self::InvalidSiteWeight {
                tower,
                site,
                weight,
            } => write!(
                f,
                "invalid site weight for {tower} at site {site}: {weight} (expected finite >= 0.0)"
            ),
            Self::HopfieldRankExceedsMax { tower, rank, max } => write!(
                f,
                "Hopfield rank {rank} for {tower} exceeds maximum ensemble rank {max}"
            ),
            Self::InvalidHopfieldShape {
                tower,
                field,
                actual,
                expected,
            } => write!(
                f,
                "Hopfield shape mismatch for {tower}.{field}: actual {actual}, expected {expected}"
            ),
            Self::NonFiniteHopfield { tower } => {
                write!(f, "non-finite Hopfield parameter in {tower}")
            }
            Self::NonFiniteField { site, aa } => {
                write!(f, "non-finite h_i at site {site}, aa {aa}")
            }
            Self::NonFiniteCoupling { site, slot } => {
                write!(f, "non-finite j_ij at site {site}, slot {slot}")
            }
            Self::EdgeOutOfBounds {
                site,
                slot,
                nbr,
                seq_len,
            } => write!(
                f,
                "active edge ({site}, slot {slot}) -> out-of-bounds neighbor {nbr} (seq_len={seq_len})"
            ),
            Self::SelfLoopEdge { site, slot } => {
                write!(f, "active self-loop edge at site {site}, slot {slot}")
            }
            Self::DuplicateNeighbor { site, slot, nbr } => write!(
                f,
                "duplicate active neighbor {nbr} at site {site}, slot {slot}"
            ),
            Self::InvalidReciprocalEdge {
                site,
                slot,
                nbr,
                rev_slot,
            } => write!(
                f,
                "invalid reciprocal edge involution ({site}, slot {slot}) -> ({nbr}, rev_slot {rev_slot})"
            ),
            Self::NonZeroNonReciprocalCoupling { site, slot, nbr } => write!(
                f,
                "non-reciprocal active edge ({site}, slot {slot} -> {nbr}) carries non-zero j_ij"
            ),
            Self::AsymmetricCoupling {
                site,
                nbr,
                aa_a,
                aa_b,
                forward,
                reverse,
            } => write!(
                f,
                "asymmetric coupling ({site}, {nbr})[{aa_a},{aa_b}]: {forward} vs {reverse}"
            ),
            _ => return None,
        })
    }
}

impl fmt::Display for PvvepOptimizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(res) = self.fmt_graph_error(f) {
            return res;
        }
        match self {
            Self::ConstraintLengthMismatch { actual, expected } => {
                write!(f, "site_constraints length {actual} != seq_len {expected}")
            }
            Self::NonCanonicalMutableSite { site, wt_aa } => write!(
                f,
                "non-canonical WT ({wt_aa}) at site {site} must be SiteConstraint::Locked"
            ),
            Self::InvalidAllowedMask { site, mask } => {
                write!(
                    f,
                    "site {site} AllowedMask(0x{mask:08x}) sets bits outside 0..20"
                )
            }
            Self::EmptyAllowedMask { site } => {
                write!(f, "site {site} AllowedMask(0) permits no amino acids")
            }
            Self::InvalidMutationBudget {
                min_mutations,
                max_mutations,
            } => write!(
                f,
                "invalid budget: min_mutations ({min_mutations}) > max_mutations ({max_mutations})"
            ),
            Self::ForcedMutationsExceedBudget {
                forced,
                max_mutations,
            } => write!(
                f,
                "forced sites ({forced}) exceed max_mutations ({max_mutations})"
            ),
            Self::MaxMutationsExceedsMutableSites {
                max_mutations,
                mutable_sites,
            } => write!(
                f,
                "max_mutations ({max_mutations}) exceeds mutable sites ({mutable_sites})"
            ),
            Self::InvalidTemperatureSchedule {
                temp_start,
                temp_end,
            } => write!(
                f,
                "invalid temperatures: require finite 0.0 < temp_end ({temp_end}) <= temp_start ({temp_start})"
            ),
            _ => unreachable!("handled by fmt_graph_error"),
        }
    }
}

impl std::error::Error for PvvepOptimizeError {}

/// Exact pairwise Hamming distance between two canonical sorted mutation lists over the same WT.
#[must_use]
pub fn pairwise_hamming(a: &[SiteMutation], b: &[SiteMutation]) -> u16 {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut dist = 0usize;
    while i < a.len() && j < b.len() {
        match a[i].pos.cmp(&b[j].pos) {
            Ordering::Less => {
                dist += 1;
                i += 1;
            }
            Ordering::Greater => {
                dist += 1;
                j += 1;
            }
            Ordering::Equal => {
                if a[i].mut_aa != b[j].mut_aa {
                    dist += 1;
                }
                i += 1;
                j += 1;
            }
        }
    }
    dist += (a.len() - i) + (b.len() - j);
    u16::try_from(dist).unwrap_or(u16::MAX)
}

/// Niche-optimized pair of CSR edge indices (`idx + 1`, 4 bytes each) across both towers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct EdgePair {
    s3d: Option<NonZeroU32>,
    evo: Option<NonZeroU32>,
}

impl EdgePair {
    #[inline]
    const fn is_some(self) -> bool {
        self.s3d.is_some() || self.evo.is_some()
    }
}

/// Compact 12-byte deduplicated union edge `(u < v)` between two optional mutable sites.
#[derive(Copy, Clone, Debug)]
struct OptEdge {
    u: u16,
    v: u16,
    edges: EdgePair,
}

const _: () = assert!(core::mem::size_of::<OptEdge>() == 12);

/// Cohesive query describing a 2-site simultaneous move `(u, v)`.
#[derive(Copy, Clone, Debug)]
struct PairQuery {
    u: usize,
    v: usize,
    mask_u: u32,
    mask_v: u32,
    edges: EdgePair,
}

/// Zero-copy borrowed Hopfield global mode for one `PVVEP08` tower (`rank` in `1..=320`).
struct TowerHopfield<'a> {
    rank: usize,
    w: &'a [f32],
    gamma_scaled: Vec<f64>,
    sqrt_w: Vec<f64>,
}

impl TowerHopfield<'_> {
    #[inline]
    fn couples_pair(&self, u: usize, v: usize) -> bool {
        u != v && self.sqrt_w[u] > 0.0_f64 && self.sqrt_w[v] > 0.0_f64
    }

    fn compute_u_from_sites(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        mut_sites: &[u16],
        out_u: &mut [f64; MAX_ENSEMBLE_HOPFIELD_RANK],
    ) {
        let r = self.rank;
        out_u[..r].fill(0.0_f64);
        for &site_u16 in mut_sites {
            let s = usize::from(site_u16);
            let aa = seq[s];
            let wt = wt_aa[s];
            if aa == wt {
                continue;
            }
            let sw = self.sqrt_w[s];
            if sw == 0.0_f64 {
                continue;
            }
            let base_aa = (s * NUM_AA_CHANNELS + usize::from(aa)) * r;
            let base_wt = (s * NUM_AA_CHANNELS + usize::from(wt)) * r;
            for m in 0..r {
                let dw = f64::from(self.w[base_aa + m]) - f64::from(self.w[base_wt + m]);
                out_u[m] = sw.mul_add(dw, out_u[m]);
            }
        }
    }

    fn compute_u_from_muts(
        &self,
        wt_aa: &[u8],
        muts: &[(u16, u8)],
        out_u: &mut [f64; MAX_ENSEMBLE_HOPFIELD_RANK],
    ) {
        let r = self.rank;
        out_u[..r].fill(0.0_f64);
        for &(site_u16, aa) in muts {
            let s = usize::from(site_u16);
            let wt = wt_aa[s];
            if aa == wt {
                continue;
            }
            let sw = self.sqrt_w[s];
            if sw == 0.0_f64 {
                continue;
            }
            let base_aa = (s * NUM_AA_CHANNELS + usize::from(aa)) * r;
            let base_wt = (s * NUM_AA_CHANNELS + usize::from(wt)) * r;
            for m in 0..r {
                let dw = f64::from(self.w[base_aa + m]) - f64::from(self.w[base_wt + m]);
                out_u[m] = sw.mul_add(dw, out_u[m]);
            }
        }
    }

    fn add_site_deltas_from_u(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        site: usize,
        mask: u32,
        u_full: &[f64; MAX_ENSEMBLE_HOPFIELD_RANK],
        out: &mut [f64; NUM_AA_CHANNELS],
    ) {
        let sw_i = self.sqrt_w[site];
        if sw_i == 0.0_f64 {
            return;
        }
        let r = self.rank;
        let wt_i = usize::from(wt_aa[site]);
        let cur_i = usize::from(seq[site]);
        let base_wt = (site * NUM_AA_CHANNELS + wt_i) * r;
        let base_cur = (site * NUM_AA_CHANNELS + cur_i) * r;
        let mut g_u_minus = [0.0_f64; MAX_ENSEMBLE_HOPFIELD_RANK];
        if cur_i == wt_i {
            for m in 0..r {
                g_u_minus[m] = u_full[m] * self.gamma_scaled[m];
            }
        } else {
            for m in 0..r {
                let dw_self = f64::from(self.w[base_cur + m]) - f64::from(self.w[base_wt + m]);
                g_u_minus[m] = (u_full[m] - sw_i * dw_self) * self.gamma_scaled[m];
            }
        }
        let mut bits = mask;
        while bits != 0 {
            let c = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if c == wt_i {
                continue;
            }
            let base_c = (site * NUM_AA_CHANNELS + c) * r;
            let mut acc = 0.0_f64;
            for m in 0..r {
                let dw = f64::from(self.w[base_c + m]) - f64::from(self.w[base_wt + m]);
                acc = dw.mul_add(g_u_minus[m], acc);
            }
            out[c] = sw_i.mul_add(acc, out[c]);
        }
    }

    fn delta_single_flip(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        mut_sites: &[u16],
        site: usize,
        from_aa: u8,
        to_aa: u8,
    ) -> f64 {
        let sw_i = self.sqrt_w[site];
        if sw_i == 0.0_f64 || from_aa == to_aa {
            return 0.0_f64;
        }
        let r = self.rank;
        let mut u_full = [0.0_f64; MAX_ENSEMBLE_HOPFIELD_RANK];
        self.compute_u_from_sites(wt_aa, seq, mut_sites, &mut u_full);
        let wt_i = usize::from(wt_aa[site]);
        let cur_i = usize::from(seq[site]);
        let base_wt = (site * NUM_AA_CHANNELS + wt_i) * r;
        let base_cur = (site * NUM_AA_CHANNELS + cur_i) * r;
        let base_from = (site * NUM_AA_CHANNELS + usize::from(from_aa)) * r;
        let base_to = (site * NUM_AA_CHANNELS + usize::from(to_aa)) * r;
        let mut acc = 0.0_f64;
        for m in 0..r {
            let u_minus = if cur_i == wt_i {
                u_full[m]
            } else {
                let dw_cur = f64::from(self.w[base_cur + m]) - f64::from(self.w[base_wt + m]);
                u_full[m] - sw_i * dw_cur
            };
            let dw_diff = f64::from(self.w[base_to + m]) - f64::from(self.w[base_from + m]);
            acc = (dw_diff * self.gamma_scaled[m]).mul_add(u_minus, acc);
        }
        sw_i * acc
    }

    fn add_pair_interaction(
        &self,
        wt_aa: &[u8],
        site_u: usize,
        site_v: usize,
        mask_u: u32,
        mask_v: u32,
        pair_epi: &mut [f64; 400],
    ) {
        let sw_uv = self.sqrt_w[site_u] * self.sqrt_w[site_v];
        if sw_uv == 0.0_f64 {
            return;
        }
        let rank = self.rank;
        let wt_u = usize::from(wt_aa[site_u]);
        let wt_v = usize::from(wt_aa[site_v]);
        let base_wu = (site_u * NUM_AA_CHANNELS + wt_u) * rank;
        let base_wv = (site_v * NUM_AA_CHANNELS + wt_v) * rank;
        let mut scaled_dw_u = [0.0_f64; MAX_ENSEMBLE_HOPFIELD_RANK];
        let mut bits_u = mask_u;
        while bits_u != 0 {
            let aa_u = bits_u.trailing_zeros() as usize;
            bits_u &= bits_u - 1;
            let base_a = (site_u * NUM_AA_CHANNELS + aa_u) * rank;
            for mode in 0..rank {
                let dw_u = f64::from(self.w[base_a + mode]) - f64::from(self.w[base_wu + mode]);
                scaled_dw_u[mode] = sw_uv * self.gamma_scaled[mode] * dw_u;
            }
            let mut bits_v = mask_v;
            while bits_v != 0 {
                let aa_v = bits_v.trailing_zeros() as usize;
                bits_v &= bits_v - 1;
                let base_b = (site_v * NUM_AA_CHANNELS + aa_v) * rank;
                let mut acc = 0.0_f64;
                for mode in 0..rank {
                    let dw_v = f64::from(self.w[base_b + mode]) - f64::from(self.w[base_wv + mode]);
                    acc = scaled_dw_u[mode].mul_add(dw_v, acc);
                }
                pair_epi[aa_u * 20 + aa_v] += acc;
            }
        }
    }

    fn epistasis_exact(&self, wt_aa: &[u8], mutations: &[(u16, u8)]) -> f64 {
        let r = self.rank;
        let mut total = 0.0_f64;
        for m in 0..r {
            let mut sw_dw_sum = 0.0_f64;
            let mut w_dw_sq_sum = 0.0_f64;
            for &(pos_u16, alt_u8) in mutations {
                let pos = usize::from(pos_u16);
                let sw = self.sqrt_w[pos];
                if sw == 0.0_f64 {
                    continue;
                }
                let wt = usize::from(wt_aa[pos]);
                let alt = usize::from(alt_u8);
                let dw = f64::from(self.w[(pos * NUM_AA_CHANNELS + alt) * r + m])
                    - f64::from(self.w[(pos * NUM_AA_CHANNELS + wt) * r + m]);
                let sw_dw = sw * dw;
                sw_dw_sum += sw_dw;
                w_dw_sq_sum = sw_dw.mul_add(sw_dw, w_dw_sq_sum);
            }
            total += self.gamma_scaled[m] * (sw_dw_sum * sw_dw_sum - w_dw_sq_sum);
        }
        0.5_f64 * total
    }
}

/// Compact zero-copy read-only undirected CSR indexing directly into one `PVVEP08` tower's `j_ij`.
struct TowerCsr<'a> {
    j_ij: &'a [f32],
    nbr_offsets: Vec<u32>,
    nbr_sites: Vec<u16>,
    nbr_j_slot: Vec<u32>,
    /// Precomputed `sqrt(w_i * w_j) / T*` per CSR entry.
    nbr_scale: Vec<f64>,
    hopfield: Option<TowerHopfield<'a>>,
}

impl TowerCsr<'_> {
    #[inline]
    fn row_range(&self, site: usize) -> core::ops::Range<usize> {
        let start = self.nbr_offsets[site] as usize;
        let end = self.nbr_offsets[site + 1] as usize;
        start..end
    }

    /// Finds the CSR entry index (`idx + 1`) from `site_a` to `site_b`, if present.
    #[inline]
    fn find_edge_idx(&self, site_a: usize, site_b: u16) -> Option<NonZeroU32> {
        for idx in self.row_range(site_a) {
            if self.nbr_sites[idx] == site_b {
                return NonZeroU32::new(u32::try_from(idx + 1).unwrap_or(u32::MAX));
            }
        }
        None
    }

    #[inline]
    fn has_hopfield_coupling(&self, u: usize, v: usize) -> bool {
        self.hopfield.as_ref().is_some_and(|h| h.couples_pair(u, v))
    }

    fn delta_single_flip(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        mut_sites: &[u16],
        site: usize,
        from_aa: u8,
        to_aa: u8,
    ) -> f64 {
        let a = usize::from(from_aa);
        let b = usize::from(to_aa);
        let mut delta = 0.0_f64;
        for idx in self.row_range(site) {
            let nbr = usize::from(self.nbr_sites[idx]);
            let x_j = seq[nbr];
            let w_j = wt_aa[nbr];
            if x_j == w_j {
                continue;
            }
            let base = (self.nbr_j_slot[idx] as usize) * 400;
            let xj = usize::from(x_j);
            let wj = usize::from(w_j);
            let j_to =
                f64::from(self.j_ij[base + b * 20 + xj]) - f64::from(self.j_ij[base + b * 20 + wj]);
            let j_from =
                f64::from(self.j_ij[base + a * 20 + xj]) - f64::from(self.j_ij[base + a * 20 + wj]);
            delta = self.nbr_scale[idx].mul_add(j_to - j_from, delta);
        }
        if let Some(hop) = &self.hopfield {
            delta += hop.delta_single_flip(wt_aa, seq, mut_sites, site, from_aa, to_aa);
        }
        delta
    }

    fn add_local_site_deltas(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        site: usize,
        mask: u32,
        out: &mut [f64; NUM_AA_CHANNELS],
    ) {
        let w_i = usize::from(wt_aa[site]);
        for idx in self.row_range(site) {
            let nbr = usize::from(self.nbr_sites[idx]);
            let x_j = seq[nbr];
            let w_j = wt_aa[nbr];
            if x_j == w_j {
                continue;
            }
            let scale = self.nbr_scale[idx];
            let base = (self.nbr_j_slot[idx] as usize) * 400;
            let xj = usize::from(x_j);
            let wj = usize::from(w_j);
            let wt_shift = f64::from(self.j_ij[base + w_i * 20 + xj])
                - f64::from(self.j_ij[base + w_i * 20 + wj]);
            let mut b2 = mask;
            while b2 != 0 {
                let c = b2.trailing_zeros() as usize;
                b2 &= b2 - 1;
                let j_c = f64::from(self.j_ij[base + c * 20 + xj])
                    - f64::from(self.j_ij[base + c * 20 + wj]);
                out[c] = scale.mul_add(j_c - wt_shift, out[c]);
            }
        }
    }

    fn add_edge_pair_interaction(
        &self,
        wt_aa: &[u8],
        csr_idx_nz: NonZeroU32,
        query: PairQuery,
        pair_epi: &mut [f64; 400],
    ) {
        let idx = (csr_idx_nz.get() - 1) as usize;
        let scale = self.nbr_scale[idx];
        let base_j = (self.nbr_j_slot[idx] as usize) * 400;
        let wu = usize::from(wt_aa[query.u]);
        let wv = usize::from(wt_aa[query.v]);
        let j_ww = f64::from(self.j_ij[base_j + wu * 20 + wv]);
        let mut bu = query.mask_u;
        while bu != 0 {
            let a = bu.trailing_zeros() as usize;
            bu &= bu - 1;
            let j_aw = f64::from(self.j_ij[base_j + a * 20 + wv]);
            let mut bv = query.mask_v;
            while bv != 0 {
                let b = bv.trailing_zeros() as usize;
                bv &= bv - 1;
                let j_ab = f64::from(self.j_ij[base_j + a * 20 + b]);
                let j_wb = f64::from(self.j_ij[base_j + wu * 20 + b]);
                pair_epi[a * 20 + b] =
                    scale.mul_add(j_ab - j_aw - j_wb + j_ww, pair_epi[a * 20 + b]);
            }
        }
    }

    fn epistasis_exact(&self, wt_aa: &[u8], mutations: &[(u16, u8)]) -> f64 {
        let mut epistatic_twice = 0.0_f64;
        for &(pos_i, m_i_u8) in mutations {
            let i = usize::from(pos_i);
            let w_i = usize::from(wt_aa[i]);
            let m_i = usize::from(m_i_u8);
            for idx in self.row_range(i) {
                let nbr_u16 = self.nbr_sites[idx];
                if let Ok(found_idx) = mutations.binary_search_by_key(&nbr_u16, |&(p, _)| p) {
                    let m_j = usize::from(mutations[found_idx].1);
                    let w_j = usize::from(wt_aa[usize::from(nbr_u16)]);
                    let base = (self.nbr_j_slot[idx] as usize) * 400;
                    let d_ep = f64::from(self.j_ij[base + m_i * 20 + m_j])
                        - f64::from(self.j_ij[base + m_i * 20 + w_j])
                        - f64::from(self.j_ij[base + w_i * 20 + m_j])
                        + f64::from(self.j_ij[base + w_i * 20 + w_j]);
                    epistatic_twice = self.nbr_scale[idx].mul_add(d_ep, epistatic_twice);
                }
            }
        }
        let mut epi = 0.5_f64 * epistatic_twice;
        if let Some(hop) = &self.hopfield {
            epi += hop.epistasis_exact(wt_aa, mutations);
        }
        epi
    }
}

/// Reusable per-parent Hopfield delta-vector cache for $O(R)$-per-site beam expansion.
struct BeamHopfieldCache {
    s3d_u: [f64; MAX_ENSEMBLE_HOPFIELD_RANK],
    evo_u: [f64; MAX_ENSEMBLE_HOPFIELD_RANK],
}

impl BeamHopfieldCache {
    fn new_uninit_zeroed() -> Self {
        Self {
            s3d_u: [0.0_f64; MAX_ENSEMBLE_HOPFIELD_RANK],
            evo_u: [0.0_f64; MAX_ENSEMBLE_HOPFIELD_RANK],
        }
    }

    fn populate(&mut self, ham: &FusedPottsHamiltonian<'_>, wt_aa: &[u8], muts: &[(u16, u8)]) {
        if let Some(s3d) = &ham.struct3d
            && let Some(hop) = &s3d.hopfield
        {
            hop.compute_u_from_muts(wt_aa, muts, &mut self.s3d_u);
        }
        if let Some(evo) = &ham.evo
            && let Some(hop) = &evo.hopfield
        {
            hop.compute_u_from_muts(wt_aa, muts, &mut self.evo_u);
        }
    }
}

/// Fused zero-copy `PVVEP08` dual-tower Potts + Hopfield Hamiltonian in calibrated `T = 1.0` nats.
struct FusedPottsHamiltonian<'a> {
    seq_len: usize,
    struct3d: Option<TowerCsr<'a>>,
    evo: Option<TowerCsr<'a>>,
    /// Precomputed WT single-mutant $\Delta E[i][a]$ in calibrated `T = 1.0` nats (`0.0` on non-canonical sites).
    single_de: Vec<[f64; NUM_AA_CHANNELS]>,
}

impl FusedPottsHamiltonian<'_> {
    #[inline]
    fn find_edge_pair(&self, site_a: usize, site_b: u16) -> EdgePair {
        EdgePair {
            s3d: self
                .struct3d
                .as_ref()
                .and_then(|t| t.find_edge_idx(site_a, site_b)),
            evo: self
                .evo
                .as_ref()
                .and_then(|t| t.find_edge_idx(site_a, site_b)),
        }
    }

    #[inline]
    fn has_hopfield_coupling(&self, u: usize, v: usize) -> bool {
        self.struct3d
            .as_ref()
            .is_some_and(|t| t.has_hopfield_coupling(u, v))
            || self
                .evo
                .as_ref()
                .is_some_and(|t| t.has_hopfield_coupling(u, v))
    }

    #[inline]
    fn is_pair_coupled(&self, u: usize, v: usize, edges: EdgePair) -> bool {
        edges.is_some() || self.has_hopfield_coupling(u, v)
    }

    #[inline]
    fn delta_single_flip(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        mut_sites: &[u16],
        site: usize,
        from_aa: u8,
        to_aa: u8,
    ) -> f64 {
        if from_aa == to_aa {
            return 0.0;
        }
        let a = usize::from(from_aa);
        let b = usize::from(to_aa);
        let mut delta = self.single_de[site][b] - self.single_de[site][a];
        if let Some(s3d) = &self.struct3d {
            delta += s3d.delta_single_flip(wt_aa, seq, mut_sites, site, from_aa, to_aa);
        }
        if let Some(evo) = &self.evo {
            delta += evo.delta_single_flip(wt_aa, seq, mut_sites, site, from_aa, to_aa);
        }
        delta
    }

    fn fill_site_deltas_from_wt(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        mut_sites: &[u16],
        site: usize,
        mask: u32,
        out: &mut [f64; NUM_AA_CHANNELS],
    ) {
        let mut bits = mask;
        while bits != 0 {
            let c = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            out[c] = self.single_de[site][c];
        }
        if let Some(s3d) = &self.struct3d {
            s3d.add_local_site_deltas(wt_aa, seq, site, mask, out);
            if let Some(hop) = &s3d.hopfield {
                let mut u_buf = [0.0_f64; MAX_ENSEMBLE_HOPFIELD_RANK];
                hop.compute_u_from_sites(wt_aa, seq, mut_sites, &mut u_buf);
                hop.add_site_deltas_from_u(wt_aa, seq, site, mask, &u_buf, out);
            }
        }
        if let Some(evo) = &self.evo {
            evo.add_local_site_deltas(wt_aa, seq, site, mask, out);
            if let Some(hop) = &evo.hopfield {
                let mut u_buf = [0.0_f64; MAX_ENSEMBLE_HOPFIELD_RANK];
                hop.compute_u_from_sites(wt_aa, seq, mut_sites, &mut u_buf);
                hop.add_site_deltas_from_u(wt_aa, seq, site, mask, &u_buf, out);
            }
        }
    }

    fn fill_site_deltas_from_beam_cache(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        cache: Option<&BeamHopfieldCache>,
        site: usize,
        mask: u32,
        out: &mut [f64; NUM_AA_CHANNELS],
    ) {
        let mut bits = mask;
        while bits != 0 {
            let c = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            out[c] = self.single_de[site][c];
        }
        if let Some(s3d) = &self.struct3d {
            s3d.add_local_site_deltas(wt_aa, seq, site, mask, out);
            if let (Some(hop), Some(c)) = (&s3d.hopfield, cache) {
                hop.add_site_deltas_from_u(wt_aa, seq, site, mask, &c.s3d_u, out);
            }
        }
        if let Some(evo) = &self.evo {
            evo.add_local_site_deltas(wt_aa, seq, site, mask, out);
            if let (Some(hop), Some(c)) = (&evo.hopfield, cache) {
                hop.add_site_deltas_from_u(wt_aa, seq, site, mask, &c.evo_u, out);
            }
        }
    }

    #[inline]
    fn has_any_hopfield(&self) -> bool {
        self.struct3d.as_ref().is_some_and(|t| t.hopfield.is_some())
            || self.evo.as_ref().is_some_and(|t| t.hopfield.is_some())
    }

    fn fill_pair_epistasis(&self, wt_aa: &[u8], query: PairQuery, pair_epi: &mut [f64; 400]) {
        let mut bu = query.mask_u;
        while bu != 0 {
            let a = bu.trailing_zeros() as usize;
            bu &= bu - 1;
            let mut bv = query.mask_v;
            while bv != 0 {
                let b = bv.trailing_zeros() as usize;
                bv &= bv - 1;
                pair_epi[a * 20 + b] = 0.0_f64;
            }
        }
        if let Some(s3d) = &self.struct3d {
            if let Some(idx_nz) = query.edges.s3d {
                s3d.add_edge_pair_interaction(wt_aa, idx_nz, query, pair_epi);
            }
            if let Some(hop) = &s3d.hopfield {
                hop.add_pair_interaction(
                    wt_aa,
                    query.u,
                    query.v,
                    query.mask_u,
                    query.mask_v,
                    pair_epi,
                );
            }
        }
        if let Some(evo) = &self.evo {
            if let Some(idx_nz) = query.edges.evo {
                evo.add_edge_pair_interaction(wt_aa, idx_nz, query, pair_epi);
            }
            if let Some(hop) = &evo.hopfield {
                hop.add_pair_interaction(
                    wt_aa,
                    query.u,
                    query.v,
                    query.mask_u,
                    query.mask_v,
                    pair_epi,
                );
            }
        }
    }

    /// Exact additive + epistatic decomposition for a canonical mutation list (`total = additive + epistatic`).
    fn score_construct_exact(&self, wt_aa: &[u8], mutations: &[(u16, u8)]) -> (f64, f64, f64) {
        if mutations.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mut additive = 0.0_f64;
        for &(pos, mut_aa) in mutations {
            additive += self.single_de[usize::from(pos)][usize::from(mut_aa)];
        }
        if mutations.len() == 1 {
            return (additive, 0.0, additive);
        }
        let mut epistatic = 0.0_f64;
        if let Some(s3d) = &self.struct3d {
            epistatic += s3d.epistasis_exact(wt_aa, mutations);
        }
        if let Some(evo) = &self.evo {
            epistatic += evo.epistasis_exact(wt_aa, mutations);
        }
        (additive, epistatic, additive + epistatic)
    }
}

/// Validated optimization problem context shared across search strategies.
struct OptimizeProblem<'a> {
    csr: FusedPottsHamiltonian<'a>,
    wt_aa: &'a [u8],
    allowed_mask: Vec<u32>,
    alt_mask: Vec<u32>,
    is_forced: Vec<bool>,
    forced_sites: Vec<u16>,
    optional_sites: Vec<u16>,
    /// Deduplicated union of undirected CSR edges `(u < v)` where both endpoints are optional mutable sites.
    opt_edges: Vec<OptEdge>,
    min_mut: usize,
    max_mut: usize,
}

fn validate_tower_shapes_and_fields(
    tower: &Pvvep07TowerOutput,
    seq_len: usize,
) -> Result<usize, PvvepOptimizeError> {
    if tower.seq_len != seq_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "tower.seq_len",
            actual: tower.seq_len,
            expected: seq_len,
        });
    }
    if tower.h_i.len() != seq_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "h_i",
            actual: tower.h_i.len().saturating_mul(NUM_AA_CHANNELS),
            expected: seq_len.saturating_mul(NUM_AA_CHANNELS),
        });
    }
    let k = tower.k_neighbors;
    if tower.graph.seq_len != seq_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.seq_len",
            actual: tower.graph.seq_len,
            expected: seq_len,
        });
    }
    if tower.graph.k_neighbors != k {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.k_neighbors",
            actual: tower.graph.k_neighbors,
            expected: k,
        });
    }
    let total_edges = seq_len
        .checked_mul(k)
        .ok_or(PvvepOptimizeError::ShapeMismatch {
            field: "graph.nbr_idx",
            actual: tower.graph.nbr_idx.len(),
            expected: usize::MAX,
        })?;
    let expected_j_len = total_edges
        .checked_mul(400)
        .ok_or(PvvepOptimizeError::ShapeMismatch {
            field: "j_ij",
            actual: tower.j_ij.len(),
            expected: usize::MAX,
        })?;
    if tower.j_ij.len() != expected_j_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "j_ij",
            actual: tower.j_ij.len(),
            expected: expected_j_len,
        });
    }
    if tower.graph.nbr_idx.len() != total_edges {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.nbr_idx",
            actual: tower.graph.nbr_idx.len(),
            expected: total_edges,
        });
    }
    if tower.graph.edge_mask.len() != total_edges {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.edge_mask",
            actual: tower.graph.edge_mask.len(),
            expected: total_edges,
        });
    }
    if tower.graph.rev_edge_slot.len() != total_edges {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.rev_edge_slot",
            actual: tower.graph.rev_edge_slot.len(),
            expected: total_edges,
        });
    }
    for (site, row) in tower.h_i.iter().enumerate() {
        for (aa, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(PvvepOptimizeError::NonFiniteField {
                    site,
                    aa: u8::try_from(aa).unwrap_or(0),
                });
            }
        }
    }
    Ok(k)
}

fn validate_reciprocal_pair_symmetry(
    j_ij: &[f32],
    site: usize,
    slot: usize,
    nbr: usize,
    rev_slot: usize,
    e: usize,
    rev_e: usize,
) -> Result<(), PvvepOptimizeError> {
    let j_fwd = &j_ij[e * 400..(e + 1) * 400];
    let j_rev = &j_ij[rev_e * 400..(rev_e + 1) * 400];
    for a in 0..NUM_AA_CHANNELS {
        for b in 0..NUM_AA_CHANNELS {
            let v_ab = j_fwd[a * 20 + b];
            if !v_ab.is_finite() {
                return Err(PvvepOptimizeError::NonFiniteCoupling { site, slot });
            }
            let v_ba = j_rev[b * 20 + a];
            if !v_ba.is_finite() {
                return Err(PvvepOptimizeError::NonFiniteCoupling {
                    site: nbr,
                    slot: rev_slot,
                });
            }
            if (v_ab - v_ba).abs() > J_SYMMETRY_TOL {
                return Err(PvvepOptimizeError::AsymmetricCoupling {
                    site,
                    nbr,
                    aa_a: u8::try_from(a).unwrap_or(0),
                    aa_b: u8::try_from(b).unwrap_or(0),
                    forward: v_ab,
                    reverse: v_ba,
                });
            }
        }
    }
    Ok(())
}

fn validate_tower_hopfield<'a>(
    tower: &'a Pvvep07TowerOutput,
    tower_name: &'static str,
    seq_len: usize,
    inv_temp: f64,
    sqrt_w: Vec<f64>,
) -> Result<Option<TowerHopfield<'a>>, PvvepOptimizeError> {
    let Some(hop) = &tower.hopfield else {
        return Ok(None);
    };
    if hop.rank > MAX_ENSEMBLE_HOPFIELD_RANK {
        return Err(PvvepOptimizeError::HopfieldRankExceedsMax {
            tower: tower_name,
            rank: hop.rank,
            max: MAX_ENSEMBLE_HOPFIELD_RANK,
        });
    }
    if hop.gamma_eff.len() != hop.rank {
        return Err(PvvepOptimizeError::InvalidHopfieldShape {
            tower: tower_name,
            field: "gamma_eff",
            actual: hop.gamma_eff.len(),
            expected: hop.rank,
        });
    }
    let expected_w = seq_len
        .checked_mul(NUM_AA_CHANNELS)
        .and_then(|v| v.checked_mul(hop.rank))
        .ok_or(PvvepOptimizeError::InvalidHopfieldShape {
            tower: tower_name,
            field: "w",
            actual: hop.w.len(),
            expected: usize::MAX,
        })?;
    if hop.w.len() != expected_w {
        return Err(PvvepOptimizeError::InvalidHopfieldShape {
            tower: tower_name,
            field: "w",
            actual: hop.w.len(),
            expected: expected_w,
        });
    }
    if !hop.gamma_eff.iter().all(|v| v.is_finite()) || !hop.w.iter().all(|v| v.is_finite()) {
        return Err(PvvepOptimizeError::NonFiniteHopfield { tower: tower_name });
    }
    if hop.rank == 0 {
        return Ok(None);
    }
    let gamma_scaled: Vec<f64> = hop
        .gamma_eff
        .iter()
        .map(|&g| f64::from(g) * inv_temp)
        .collect();
    Ok(Some(TowerHopfield {
        rank: hop.rank,
        w: &hop.w,
        gamma_scaled,
        sqrt_w,
    }))
}

fn validate_tower_site_weights(
    site_weights: &[f32],
    seq_len: usize,
    tower_name: &'static str,
    weight_field: &'static str,
) -> Result<Vec<f64>, PvvepOptimizeError> {
    if site_weights.len() != seq_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: weight_field,
            actual: site_weights.len(),
            expected: seq_len,
        });
    }
    let mut sqrt_w = Vec::with_capacity(seq_len);
    for (site, &w) in site_weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0_f32 {
            return Err(PvvepOptimizeError::InvalidSiteWeight {
                tower: tower_name,
                site,
                weight: w,
            });
        }
        sqrt_w.push(if w > 0.0_f32 {
            f64::from(w).sqrt()
        } else {
            0.0_f64
        });
    }
    Ok(sqrt_w)
}

fn validate_tower_edge_slot(
    tower: &Pvvep07TowerOutput,
    seq_len: usize,
    k: usize,
    site: usize,
    slot: usize,
    seen_row: &mut [u32],
) -> Result<Option<usize>, PvvepOptimizeError> {
    let graph = &tower.graph;
    let e = site * k + slot;
    if !graph.edge_mask[e] {
        return Ok(None);
    }
    let nbr = graph.nbr_idx[e] as usize;
    if nbr >= seq_len {
        return Err(PvvepOptimizeError::EdgeOutOfBounds {
            site,
            slot,
            nbr,
            seq_len,
        });
    }
    if nbr == site {
        return Err(PvvepOptimizeError::SelfLoopEdge { site, slot });
    }
    let row_stamp = u32::try_from(site).unwrap_or(u32::MAX);
    if seen_row[nbr] == row_stamp {
        return Err(PvvepOptimizeError::DuplicateNeighbor { site, slot, nbr });
    }
    seen_row[nbr] = row_stamp;

    let rev = graph.rev_edge_slot[e];
    if rev < 0 {
        for &v in &tower.j_ij[e * 400..(e + 1) * 400] {
            if !v.is_finite() {
                return Err(PvvepOptimizeError::NonFiniteCoupling { site, slot });
            }
            if v != 0.0_f32 {
                return Err(PvvepOptimizeError::NonZeroNonReciprocalCoupling { site, slot, nbr });
            }
        }
        return Ok(None);
    }

    let rev_slot = usize::try_from(rev).unwrap_or(usize::MAX);
    if rev_slot >= k {
        return Err(PvvepOptimizeError::InvalidReciprocalEdge {
            site,
            slot,
            nbr,
            rev_slot,
        });
    }
    let rev_e = nbr * k + rev_slot;
    if !graph.edge_mask[rev_e]
        || (graph.nbr_idx[rev_e] as usize) != site
        || usize::try_from(graph.rev_edge_slot[rev_e]).ok() != Some(slot)
    {
        return Err(PvvepOptimizeError::InvalidReciprocalEdge {
            site,
            slot,
            nbr,
            rev_slot,
        });
    }
    if site < nbr {
        validate_reciprocal_pair_symmetry(&tower.j_ij, site, slot, nbr, rev_slot, e, rev_e)?;
    }
    Ok(Some(nbr))
}

fn validate_and_build_tower_csr<'a>(
    tower: &'a Pvvep07TowerOutput,
    site_weights: &[f32],
    potts_temp: f32,
    wt_aa: &[u8],
    tower_name: &'static str,
    weight_field: &'static str,
) -> Result<TowerCsr<'a>, PvvepOptimizeError> {
    let seq_len = wt_aa.len();
    let sqrt_w = validate_tower_site_weights(site_weights, seq_len, tower_name, weight_field)?;
    let k = validate_tower_shapes_and_fields(tower, seq_len)?;
    let inv_temp = sanitize_potts_temp(potts_temp).recip();

    let mut seen_row = vec![u32::MAX; seq_len];
    let mut nbr_offsets = Vec::with_capacity(seq_len + 1);
    let mut nbr_sites = Vec::with_capacity(seq_len.saturating_mul(k.min(32)));
    let mut nbr_j_slot = Vec::with_capacity(seq_len.saturating_mul(k.min(32)));
    let mut nbr_scale = Vec::with_capacity(seq_len.saturating_mul(k.min(32)));

    for i in 0..seq_len {
        nbr_offsets.push(u32::try_from(nbr_sites.len()).unwrap_or(u32::MAX));
        let wt_i_canon = usize::from(wt_aa[i]) < NUM_AA_CHANNELS;
        let sw_i = sqrt_w[i];
        for s in 0..k {
            let Some(nbr) = validate_tower_edge_slot(tower, seq_len, k, i, s, &mut seen_row)?
            else {
                continue;
            };
            let scale = sw_i * sqrt_w[nbr] * inv_temp;
            if wt_i_canon && usize::from(wt_aa[nbr]) < NUM_AA_CHANNELS && scale > 0.0_f64 {
                nbr_sites.push(u16::try_from(nbr).unwrap_or(u16::MAX));
                nbr_j_slot.push(u32::try_from(i * k + s).unwrap_or(u32::MAX));
                nbr_scale.push(scale);
            }
        }
    }
    nbr_offsets.push(u32::try_from(nbr_sites.len()).unwrap_or(u32::MAX));

    let hopfield = validate_tower_hopfield(tower, tower_name, seq_len, inv_temp, sqrt_w)?;
    Ok(TowerCsr {
        j_ij: &tower.j_ij,
        nbr_offsets,
        nbr_sites,
        nbr_j_slot,
        nbr_scale,
        hopfield,
    })
}

fn accumulate_tower_single_de(
    tower: &Pvvep07TowerOutput,
    site_weights: &[f32],
    potts_temp: f32,
    wt_aa: &[u8],
    single_de: &mut [[f64; NUM_AA_CHANNELS]],
) {
    let cond_w = compute_pvvep08_tower_cond_w_f64(tower, wt_aa, site_weights);
    let inv_t = sanitize_potts_temp(potts_temp).recip();
    for (i, dst) in single_de.iter_mut().enumerate() {
        let wt_i = usize::from(wt_aa[i]);
        if wt_i >= NUM_AA_CHANNELS {
            continue;
        }
        let wt_val = cond_w[i][wt_i];
        for a in 0..NUM_AA_CHANNELS {
            dst[a] += (cond_w[i][a] - wt_val) * inv_t;
        }
    }
}

fn validate_and_build_hamiltonian<'a>(
    output: &'a Pvvep08FusedOutput,
    wt_aa: &[u8],
) -> Result<FusedPottsHamiltonian<'a>, PvvepOptimizeError> {
    let seq_len = output.seq_len;
    if seq_len == 0 || seq_len > MAX_VEP_SEQ_LEN {
        return Err(PvvepOptimizeError::InvalidSeqLen {
            seq_len,
            max: MAX_VEP_SEQ_LEN,
        });
    }
    if wt_aa.len() != seq_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "wt_aa",
            actual: wt_aa.len(),
            expected: seq_len,
        });
    }
    if output.struct3d.is_none() && output.evo.is_none() {
        return Err(PvvepOptimizeError::NoActiveTower);
    }

    let struct3d = match &output.struct3d {
        Some(t) => Some(validate_and_build_tower_csr(
            t,
            &output.alpha_3d,
            output.s3d_potts_temp,
            wt_aa,
            "struct3d",
            "alpha_3d",
        )?),
        None => None,
    };
    let evo = match &output.evo {
        Some(t) => Some(validate_and_build_tower_csr(
            t,
            &output.beta_evo,
            output.evo_potts_temp,
            wt_aa,
            "evo",
            "beta_evo",
        )?),
        None => None,
    };

    let mut single_de = vec![[0.0_f64; NUM_AA_CHANNELS]; seq_len];
    if let Some(t) = &output.struct3d {
        accumulate_tower_single_de(
            t,
            &output.alpha_3d,
            output.s3d_potts_temp,
            wt_aa,
            &mut single_de,
        );
    }
    if let Some(t) = &output.evo {
        accumulate_tower_single_de(
            t,
            &output.beta_evo,
            output.evo_potts_temp,
            wt_aa,
            &mut single_de,
        );
    }

    Ok(FusedPottsHamiltonian {
        seq_len,
        struct3d,
        evo,
        single_de,
    })
}

fn validate_strategy_params(strategy: OptimizeStrategy) -> Result<(), PvvepOptimizeError> {
    match strategy {
        OptimizeStrategy::BeamSearch { .. } => Ok(()),
        OptimizeStrategy::GibbsMcmc {
            temp_start,
            temp_end,
            ..
        }
        | OptimizeStrategy::BeamThenMcmc {
            temp_start,
            temp_end,
            ..
        } => {
            if !temp_start.is_finite()
                || !temp_end.is_finite()
                || temp_end <= 0.0
                || temp_end > temp_start
            {
                Err(PvvepOptimizeError::InvalidTemperatureSchedule {
                    temp_start,
                    temp_end,
                })
            } else {
                Ok(())
            }
        }
    }
}

fn collect_optional_edges(
    ham: &FusedPottsHamiltonian<'_>,
    optional_sites: &[u16],
    is_optional: &[bool],
) -> Vec<OptEdge> {
    let mut opt_edges = Vec::new();
    for &u_u16 in optional_sites {
        let u = usize::from(u_u16);
        if let Some(s3d) = &ham.struct3d {
            for idx in s3d.row_range(u) {
                let v_u16 = s3d.nbr_sites[idx];
                if u_u16 < v_u16 && is_optional[usize::from(v_u16)] {
                    let s3d_nz = NonZeroU32::new(u32::try_from(idx + 1).unwrap_or(u32::MAX));
                    let evo_nz = ham.evo.as_ref().and_then(|e| e.find_edge_idx(u, v_u16));
                    opt_edges.push(OptEdge {
                        u: u_u16,
                        v: v_u16,
                        edges: EdgePair {
                            s3d: s3d_nz,
                            evo: evo_nz,
                        },
                    });
                }
            }
        }
        if let Some(evo) = &ham.evo {
            for idx in evo.row_range(u) {
                let v_u16 = evo.nbr_sites[idx];
                if u_u16 < v_u16 && is_optional[usize::from(v_u16)] {
                    // Skip edges already emitted in the struct3d loop above.
                    if ham
                        .struct3d
                        .as_ref()
                        .is_some_and(|s| s.find_edge_idx(u, v_u16).is_some())
                    {
                        continue;
                    }
                    let evo_nz = NonZeroU32::new(u32::try_from(idx + 1).unwrap_or(u32::MAX));
                    opt_edges.push(OptEdge {
                        u: u_u16,
                        v: v_u16,
                        edges: EdgePair {
                            s3d: None,
                            evo: evo_nz,
                        },
                    });
                }
            }
        }
    }
    opt_edges
}

fn validate_and_prepare_problem<'a>(
    output: &'a Pvvep08FusedOutput,
    wt_aa: &'a [u8],
    config: &OptimizeConfig,
) -> Result<OptimizeProblem<'a>, PvvepOptimizeError> {
    let csr = validate_and_build_hamiltonian(output, wt_aa)?;
    let seq_len = csr.seq_len;

    if config.site_constraints.len() != seq_len {
        return Err(PvvepOptimizeError::ConstraintLengthMismatch {
            actual: config.site_constraints.len(),
            expected: seq_len,
        });
    }
    validate_strategy_params(config.strategy)?;

    let min_mut_u16 = config.budget.min_mutations.get();
    let max_mut_u16 = config.budget.max_mutations.get();
    if min_mut_u16 > max_mut_u16 {
        return Err(PvvepOptimizeError::InvalidMutationBudget {
            min_mutations: min_mut_u16,
            max_mutations: max_mut_u16,
        });
    }

    let mut allowed_mask = vec![0u32; seq_len];
    let mut alt_mask = vec![0u32; seq_len];
    let mut is_forced = vec![false; seq_len];
    let mut forced_sites = Vec::new();
    let mut optional_sites = Vec::new();
    let mut is_optional = vec![false; seq_len];

    for (site, (&wt, &constraint)) in wt_aa.iter().zip(&config.site_constraints).enumerate() {
        let site_u16 = u16::try_from(site).unwrap_or(u16::MAX);
        if usize::from(wt) >= NUM_AA_CHANNELS {
            if constraint != SiteConstraint::Locked {
                return Err(PvvepOptimizeError::NonCanonicalMutableSite { site, wt_aa: wt });
            }
            continue;
        }
        let wt_bit = 1u32 << wt;
        let mask = match constraint {
            SiteConstraint::Locked => wt_bit,
            SiteConstraint::AnyCanonical => CANONICAL_AA_MASK,
            SiteConstraint::AllowedMask(m) => {
                if (m & !CANONICAL_AA_MASK) != 0 {
                    return Err(PvvepOptimizeError::InvalidAllowedMask { site, mask: m });
                }
                if m == 0 {
                    return Err(PvvepOptimizeError::EmptyAllowedMask { site });
                }
                m
            }
        };
        let alts = mask & !wt_bit;
        allowed_mask[site] = mask;
        alt_mask[site] = alts;
        if (mask & wt_bit) == 0 {
            is_forced[site] = true;
            forced_sites.push(site_u16);
        } else if alts != 0 {
            is_optional[site] = true;
            optional_sites.push(site_u16);
        }
    }

    let min_mut = usize::from(min_mut_u16);
    let max_mut = usize::from(max_mut_u16);
    if forced_sites.len() > max_mut {
        return Err(PvvepOptimizeError::ForcedMutationsExceedBudget {
            forced: forced_sites.len(),
            max_mutations: max_mut_u16,
        });
    }
    let mutable_sites = forced_sites.len() + optional_sites.len();
    if max_mut > mutable_sites {
        return Err(PvvepOptimizeError::MaxMutationsExceedsMutableSites {
            max_mutations: max_mut_u16,
            mutable_sites,
        });
    }

    let opt_edges = collect_optional_edges(&csr, &optional_sites, &is_optional);
    Ok(OptimizeProblem {
        csr,
        wt_aa,
        allowed_mask,
        alt_mask,
        is_forced,
        forced_sites,
        optional_sites,
        opt_edges,
        min_mut,
        max_mut,
    })
}

// ============================================================================
// Deterministic Built-In PRNG (`SplitMix64` + `Xoshiro256**`)
// ============================================================================

struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    #[inline]
    fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0; 4] {
            s[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self { s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    fn next_f64_unit(&mut self) -> f64 {
        const INV_2_POW_53: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * INV_2_POW_53
    }

    /// Unbiased uniform `usize` in `0..bound` (caller guarantees `bound > 0`).
    #[inline]
    fn gen_range_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return usize::try_from(r % bound_u64).unwrap_or(0);
            }
        }
    }

    /// Picks a uniform random set bit (`0..20`) from a non-zero canonical bitmask.
    #[inline]
    fn pick_bit(&mut self, mask: u32) -> u8 {
        let count = mask.count_ones() as usize;
        let target = self.gen_range_usize(count);
        let mut bits = mask;
        let mut seen = 0usize;
        while bits != 0 {
            let aa = bits.trailing_zeros();
            bits &= bits - 1;
            if seen == target {
                return u8::try_from(aa).unwrap_or(0);
            }
            seen += 1;
        }
        0
    }
}

/// Computes `log(sum_{a in mask} exp(deltas[a] / temp))` and writes shifted weights `exp((d - max)/temp)`
/// into `weights`, returning `(log_z, sum_w)` without overflow.
#[inline]
fn boltzmann_log_z_and_weights(
    deltas: &[f64; NUM_AA_CHANNELS],
    mask: u32,
    inv_temp: f64,
    weights: &mut [f64; NUM_AA_CHANNELS],
) -> (f64, f64) {
    let mut max_scaled = f64::NEG_INFINITY;
    let mut b = mask;
    while b != 0 {
        let c = b.trailing_zeros() as usize;
        b &= b - 1;
        let s = deltas[c] * inv_temp;
        if s > max_scaled {
            max_scaled = s;
        }
    }
    let mut sum_w = 0.0_f64;
    let mut b2 = mask;
    while b2 != 0 {
        let c = b2.trailing_zeros() as usize;
        b2 &= b2 - 1;
        let shifted = deltas[c] * inv_temp - max_scaled;
        let w = if shifted < LOG_EXP_UNDERFLOW_CUTOFF {
            0.0
        } else {
            shifted.exp()
        };
        weights[c] = w;
        sum_w += w;
    }
    (max_scaled + sum_w.ln(), sum_w)
}

#[inline]
fn sample_from_weights(
    weights: &[f64; NUM_AA_CHANNELS],
    mask: u32,
    sum_w: f64,
    rng: &mut Xoshiro256StarStar,
) -> u8 {
    let draw = rng.next_f64_unit() * sum_w;
    let mut acc = 0.0_f64;
    let mut last_aa = 0u8;
    let mut b = mask;
    while b != 0 {
        let c = b.trailing_zeros() as usize;
        b &= b - 1;
        last_aa = u8::try_from(c).unwrap_or(0);
        acc += weights[c];
        if draw < acc {
            return last_aa;
        }
    }
    last_aa
}

// ============================================================================
// Order-Canonical Bounded Beam Search
// ============================================================================

#[derive(Clone, Debug)]
struct BeamState {
    /// Strictly sorted by `pos` ascending (`len <= max_mut`).
    mutations: Vec<(u16, u8)>,
    /// Highest `optional_sites` rank (`0..optional_sites.len()`) mutated so far.
    last_opt_rank: Option<u16>,
    /// Exact `total_delta_e` relative to WT.
    total_delta_e: f64,
}

/// Wrapper implementing worst-first ordering for a bounded min-heap of size `<= beam_width`.
#[derive(Clone, Debug)]
struct WorstFirstBeam(BeamState);

impl PartialEq for WorstFirstBeam {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_delta_e.to_bits() == other.0.total_delta_e.to_bits()
            && self.0.mutations == other.0.mutations
    }
}

impl Eq for WorstFirstBeam {}

impl Ord for WorstFirstBeam {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap pops the LARGEST element; put the WORST state on top (lowest score, or
        // lexicographically largest mutation list on tie) so `peek()` is the eviction threshold.
        other
            .0
            .total_delta_e
            .total_cmp(&self.0.total_delta_e)
            .then_with(|| self.0.mutations.cmp(&other.0.mutations))
    }
}

impl PartialOrd for WorstFirstBeam {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn push_bounded_beam(
    heap: &mut BinaryHeap<WorstFirstBeam>,
    cap: usize,
    score: f64,
    build_state: impl FnOnce() -> BeamState,
) {
    if heap.len() < cap {
        heap.push(WorstFirstBeam(build_state()));
        return;
    }
    if let Some(worst) = heap.peek() {
        let cmp = score.total_cmp(&worst.0.total_delta_e);
        if cmp == Ordering::Less {
            return;
        }
        let cand = build_state();
        if cmp == Ordering::Greater || cand.mutations < worst.0.mutations {
            let _ = heap.pop();
            heap.push(WorstFirstBeam(cand));
        }
    }
}

fn drain_beam_sorted_desc(heap: BinaryHeap<WorstFirstBeam>) -> Vec<BeamState> {
    let mut out: Vec<BeamState> = heap.into_iter().map(|w| w.0).collect();
    out.sort_by(|a, b| {
        b.total_delta_e
            .total_cmp(&a.total_delta_e)
            .then_with(|| a.mutations.cmp(&b.mutations))
    });
    out
}

fn insert_mutation_sorted(parent: &[(u16, u8)], pos: u16, aa: u8) -> Vec<(u16, u8)> {
    let mut next = Vec::with_capacity(parent.len() + 1);
    let idx = parent.partition_point(|&(p, _)| p < pos);
    next.extend_from_slice(&parent[..idx]);
    next.push((pos, aa));
    next.extend_from_slice(&parent[idx..]);
    next
}

fn expand_forced_sites(
    prob: &OptimizeProblem<'_>,
    beam_width: usize,
    seq_scratch: &mut [u8],
) -> Vec<BeamState> {
    let mut beam = vec![BeamState {
        mutations: Vec::new(),
        last_opt_rank: None,
        total_delta_e: 0.0,
    }];
    let mut deltas = [0.0_f64; NUM_AA_CHANNELS];
    let mut hop_cache = prob
        .csr
        .has_any_hopfield()
        .then(BeamHopfieldCache::new_uninit_zeroed);

    for &pos_u16 in &prob.forced_sites {
        let pos = usize::from(pos_u16);
        let mask = prob.alt_mask[pos];
        let mut next_heap: BinaryHeap<WorstFirstBeam> = BinaryHeap::with_capacity(beam_width + 1);
        for parent in &beam {
            for &(p, a) in &parent.mutations {
                seq_scratch[usize::from(p)] = a;
            }
            if let Some(cache) = hop_cache.as_mut() {
                cache.populate(&prob.csr, prob.wt_aa, &parent.mutations);
            }
            prob.csr.fill_site_deltas_from_beam_cache(
                prob.wt_aa,
                seq_scratch,
                hop_cache.as_ref(),
                pos,
                mask,
                &mut deltas,
            );
            let mut b = mask;
            while b != 0 {
                let aa_usize = b.trailing_zeros() as usize;
                b &= b - 1;
                let aa = u8::try_from(aa_usize).unwrap_or(0);
                let score = parent.total_delta_e + deltas[aa_usize];
                push_bounded_beam(&mut next_heap, beam_width, score, || BeamState {
                    mutations: insert_mutation_sorted(&parent.mutations, pos_u16, aa),
                    last_opt_rank: None,
                    total_delta_e: score,
                });
            }
            for &(p, _) in &parent.mutations {
                seq_scratch[usize::from(p)] = prob.wt_aa[usize::from(p)];
            }
        }
        beam = drain_beam_sorted_desc(next_heap);
    }
    beam
}

/// Scans direct CSR edges `(u < v)` between optional sites over the top forced-site base states so
/// bounded beam search rescues strong epistatic pairs even when individual mutations are deleterious.
fn seed_epistatic_pairs(
    prob: &OptimizeProblem<'_>,
    base_beam: &[BeamState],
    beam_width: usize,
    opt_rank_of_site: &[u16],
    seq_scratch: &mut [u8],
) -> Vec<BeamState> {
    if prob.opt_edges.is_empty() || base_beam.is_empty() {
        return Vec::new();
    }
    let depth_step2 = prob.forced_sites.len() + 2;
    let rem_needed_step2 = prob.min_mut.saturating_sub(depth_step2);
    let end_rank_step2 = prob.optional_sites.len().saturating_sub(rem_needed_step2);
    if end_rank_step2 == 0 {
        return Vec::new();
    }
    let mut pair_heap: BinaryHeap<WorstFirstBeam> = BinaryHeap::with_capacity(beam_width + 1);
    let mut deltas_u = [0.0_f64; NUM_AA_CHANNELS];
    let mut deltas_v = [0.0_f64; NUM_AA_CHANNELS];
    let mut pair_epi = [0.0_f64; 400];
    let mut hop_cache = prob
        .csr
        .has_any_hopfield()
        .then(BeamHopfieldCache::new_uninit_zeroed);
    let parents_to_scan = base_beam.len().min(4);

    for parent in &base_beam[..parents_to_scan] {
        for &(p, a) in &parent.mutations {
            seq_scratch[usize::from(p)] = a;
        }
        if let Some(cache) = hop_cache.as_mut() {
            cache.populate(&prob.csr, prob.wt_aa, &parent.mutations);
        }
        for &edge in &prob.opt_edges {
            let u = usize::from(edge.u);
            let v = usize::from(edge.v);
            let v_rank = opt_rank_of_site[v];
            if usize::from(v_rank) >= end_rank_step2 {
                continue;
            }
            let mask_u = prob.alt_mask[u];
            let mask_v = prob.alt_mask[v];
            prob.csr.fill_site_deltas_from_beam_cache(
                prob.wt_aa,
                seq_scratch,
                hop_cache.as_ref(),
                u,
                mask_u,
                &mut deltas_u,
            );
            prob.csr.fill_site_deltas_from_beam_cache(
                prob.wt_aa,
                seq_scratch,
                hop_cache.as_ref(),
                v,
                mask_v,
                &mut deltas_v,
            );
            let query = PairQuery {
                u,
                v,
                mask_u,
                mask_v,
                edges: edge.edges,
            };
            prob.csr
                .fill_pair_epistasis(prob.wt_aa, query, &mut pair_epi);

            let mut best_pair_score = f64::NEG_INFINITY;
            let mut best_a = 0u8;
            let mut best_b = 0u8;
            let mut bu = mask_u;
            while bu != 0 {
                let a = bu.trailing_zeros() as usize;
                bu &= bu - 1;
                let du_base = parent.total_delta_e + deltas_u[a];
                let mut bv = mask_v;
                while bv != 0 {
                    let b = bv.trailing_zeros() as usize;
                    bv &= bv - 1;
                    let score = du_base + deltas_v[b] + pair_epi[a * 20 + b];
                    if score > best_pair_score {
                        best_pair_score = score;
                        best_a = u8::try_from(a).unwrap_or(0);
                        best_b = u8::try_from(b).unwrap_or(0);
                    }
                }
            }
            if best_pair_score.is_finite() {
                push_bounded_beam(&mut pair_heap, beam_width, best_pair_score, || {
                    let with_u = insert_mutation_sorted(&parent.mutations, edge.u, best_a);
                    let with_uv = insert_mutation_sorted(&with_u, edge.v, best_b);
                    BeamState {
                        mutations: with_uv,
                        last_opt_rank: Some(v_rank),
                        total_delta_e: best_pair_score,
                    }
                });
            }
        }
        for &(p, _) in &parent.mutations {
            seq_scratch[usize::from(p)] = prob.wt_aa[usize::from(p)];
        }
    }
    drain_beam_sorted_desc(pair_heap)
}

fn merge_pair_seeds_into_beam(
    beam: Vec<BeamState>,
    pair_seeds: &[BeamState],
    beam_width: usize,
) -> Vec<BeamState> {
    let mut merged = Vec::with_capacity(beam.len() + pair_seeds.len());
    merged.extend(beam);
    merged.extend(pair_seeds.iter().cloned());
    merged.sort_by(|a, b| {
        b.total_delta_e
            .total_cmp(&a.total_delta_e)
            .then_with(|| a.mutations.cmp(&b.mutations))
    });
    let mut seen: HashSet<Vec<(u16, u8)>> = HashSet::with_capacity(merged.len());
    merged.retain(|st| seen.insert(st.mutations.clone()));
    merged.truncate(beam_width);
    merged
}

fn run_beam_search(
    prob: &OptimizeProblem<'_>,
    beam_width: usize,
    candidates: &mut Vec<Vec<(u16, u8)>>,
) -> Vec<BeamState> {
    let mut seq_scratch = prob.wt_aa.to_vec();
    let mut beam = expand_forced_sites(prob, beam_width, &mut seq_scratch);
    let mut valid_beam_states: Vec<BeamState> = Vec::new();

    if prob.forced_sites.len() >= prob.min_mut {
        for st in &beam {
            candidates.push(st.mutations.clone());
            valid_beam_states.push(st.clone());
        }
    }

    let extra_steps = prob.max_mut.saturating_sub(prob.forced_sites.len());
    if extra_steps == 0 || prob.optional_sites.is_empty() {
        return valid_beam_states;
    }

    let mut opt_rank_of_site = vec![u16::MAX; prob.csr.seq_len];
    for (rank, &site_u16) in prob.optional_sites.iter().enumerate() {
        opt_rank_of_site[usize::from(site_u16)] = u16::try_from(rank).unwrap_or(u16::MAX);
    }

    let pair_seeds = if extra_steps >= 2 {
        seed_epistatic_pairs(prob, &beam, beam_width, &opt_rank_of_site, &mut seq_scratch)
    } else {
        Vec::new()
    };

    let n_opt = prob.optional_sites.len();
    let mut deltas = [0.0_f64; NUM_AA_CHANNELS];
    let mut hop_cache = prob
        .csr
        .has_any_hopfield()
        .then(BeamHopfieldCache::new_uninit_zeroed);

    for step in 1..=extra_steps {
        let depth = prob.forced_sites.len() + step;
        let rem_needed = prob.min_mut.saturating_sub(depth);
        let end_rank = n_opt.saturating_sub(rem_needed);
        let mut next_heap: BinaryHeap<WorstFirstBeam> = BinaryHeap::with_capacity(beam_width + 1);

        for parent in &beam {
            let start_rank = parent.last_opt_rank.map_or(0, |r| usize::from(r) + 1);
            if start_rank >= end_rank {
                continue;
            }
            for &(p, a) in &parent.mutations {
                seq_scratch[usize::from(p)] = a;
            }
            if let Some(cache) = hop_cache.as_mut() {
                cache.populate(&prob.csr, prob.wt_aa, &parent.mutations);
            }
            for (rank, &pos_u16) in prob.optional_sites[start_rank..end_rank].iter().enumerate() {
                let abs_rank = u16::try_from(start_rank + rank).unwrap_or(u16::MAX);
                let pos = usize::from(pos_u16);
                let mask = prob.alt_mask[pos];
                prob.csr.fill_site_deltas_from_beam_cache(
                    prob.wt_aa,
                    &seq_scratch,
                    hop_cache.as_ref(),
                    pos,
                    mask,
                    &mut deltas,
                );
                let mut b = mask;
                while b != 0 {
                    let aa_usize = b.trailing_zeros() as usize;
                    b &= b - 1;
                    let aa = u8::try_from(aa_usize).unwrap_or(0);
                    let score = parent.total_delta_e + deltas[aa_usize];
                    push_bounded_beam(&mut next_heap, beam_width, score, || BeamState {
                        mutations: insert_mutation_sorted(&parent.mutations, pos_u16, aa),
                        last_opt_rank: Some(abs_rank),
                        total_delta_e: score,
                    });
                }
            }
            for &(p, _) in &parent.mutations {
                seq_scratch[usize::from(p)] = prob.wt_aa[usize::from(p)];
            }
        }

        beam = drain_beam_sorted_desc(next_heap);

        if step == 2 && !pair_seeds.is_empty() {
            beam = merge_pair_seeds_into_beam(beam, &pair_seeds, beam_width);
        }

        if depth >= prob.min_mut {
            for st in &beam {
                candidates.push(st.mutations.clone());
                valid_beam_states.push(st.clone());
            }
        }
    }

    valid_beam_states.sort_by(|a, b| {
        b.total_delta_e
            .total_cmp(&a.total_delta_e)
            .then_with(|| a.mutations.cmp(&b.mutations))
    });
    valid_beam_states
}

// ============================================================================
// Budget-Preserving Gibbs/MCMC Simulated Annealing
// ============================================================================

struct McmcWorkspace {
    seq: Vec<u8>,
    mut_sites: Vec<u16>,
    mut_pos: Vec<u16>,
    non_forced_mut: Vec<u16>,
    nfm_pos: Vec<u16>,
    opt_wt_sites: Vec<u16>,
    owt_pos: Vec<u16>,
    current_delta_e: f64,
    best_delta_e: f64,
    best_mutations: Vec<(u16, u8)>,
    /// Reusable stack-like buffers for Boltzmann evaluations (zero inner-loop allocations).
    deltas_a: [f64; NUM_AA_CHANNELS],
    deltas_b: [f64; NUM_AA_CHANNELS],
    weights_a: [f64; NUM_AA_CHANNELS],
    weights_b: [f64; NUM_AA_CHANNELS],
    joint_scores: [f64; 400],
    joint_weights: [f64; 400],
}

impl McmcWorkspace {
    fn new(prob: &OptimizeProblem<'_>) -> Self {
        let l = prob.csr.seq_len;
        Self {
            seq: vec![0u8; l],
            mut_sites: Vec::with_capacity(prob.max_mut),
            mut_pos: vec![u16::MAX; l],
            non_forced_mut: Vec::with_capacity(prob.max_mut),
            nfm_pos: vec![u16::MAX; l],
            opt_wt_sites: Vec::with_capacity(prob.optional_sites.len()),
            owt_pos: vec![u16::MAX; l],
            current_delta_e: 0.0,
            best_delta_e: f64::NEG_INFINITY,
            best_mutations: Vec::with_capacity(prob.max_mut),
            deltas_a: [0.0; NUM_AA_CHANNELS],
            deltas_b: [0.0; NUM_AA_CHANNELS],
            weights_a: [0.0; NUM_AA_CHANNELS],
            weights_b: [0.0; NUM_AA_CHANNELS],
            joint_scores: [0.0; 400],
            joint_weights: [0.0; 400],
        }
    }

    fn reset_to_wt(&mut self, prob: &OptimizeProblem<'_>) {
        self.seq.copy_from_slice(prob.wt_aa);
        self.mut_sites.clear();
        self.mut_pos.fill(u16::MAX);
        self.non_forced_mut.clear();
        self.nfm_pos.fill(u16::MAX);
        self.opt_wt_sites.clear();
        self.owt_pos.fill(u16::MAX);
        for &site in &prob.optional_sites {
            let idx = u16::try_from(self.opt_wt_sites.len()).unwrap_or(u16::MAX);
            self.opt_wt_sites.push(site);
            self.owt_pos[usize::from(site)] = idx;
        }
        self.current_delta_e = 0.0;
        self.best_delta_e = f64::NEG_INFINITY;
        self.best_mutations.clear();
    }

    #[inline]
    fn mark_forced_mutated(&mut self, site: u16, aa: u8) {
        let s = usize::from(site);
        self.seq[s] = aa;
        let idx = u16::try_from(self.mut_sites.len()).unwrap_or(u16::MAX);
        self.mut_sites.push(site);
        self.mut_pos[s] = idx;
    }

    #[inline]
    fn activate_optional_site(&mut self, site: u16, aa: u8) {
        let s = usize::from(site);
        self.seq[s] = aa;
        // O(1) swap-remove from opt_wt_sites.
        let owt_idx = usize::from(self.owt_pos[s]);
        let swapped = self.opt_wt_sites.swap_remove(owt_idx);
        debug_assert_eq!(swapped, site);
        self.owt_pos[s] = u16::MAX;
        if owt_idx < self.opt_wt_sites.len() {
            let moved = usize::from(self.opt_wt_sites[owt_idx]);
            self.owt_pos[moved] = u16::try_from(owt_idx).unwrap_or(u16::MAX);
        }
        // O(1) push to mut_sites and non_forced_mut.
        let m_idx = u16::try_from(self.mut_sites.len()).unwrap_or(u16::MAX);
        self.mut_sites.push(site);
        self.mut_pos[s] = m_idx;

        let n_idx = u16::try_from(self.non_forced_mut.len()).unwrap_or(u16::MAX);
        self.non_forced_mut.push(site);
        self.nfm_pos[s] = n_idx;
    }

    #[inline]
    fn revert_optional_site(&mut self, site: u16, wt_aa: u8) {
        let s = usize::from(site);
        self.seq[s] = wt_aa;
        // O(1) swap-remove from mut_sites.
        let m_idx = usize::from(self.mut_pos[s]);
        let _ = self.mut_sites.swap_remove(m_idx);
        self.mut_pos[s] = u16::MAX;
        if m_idx < self.mut_sites.len() {
            let moved = usize::from(self.mut_sites[m_idx]);
            self.mut_pos[moved] = u16::try_from(m_idx).unwrap_or(u16::MAX);
        }
        // O(1) swap-remove from non_forced_mut.
        let n_idx = usize::from(self.nfm_pos[s]);
        let _ = self.non_forced_mut.swap_remove(n_idx);
        self.nfm_pos[s] = u16::MAX;
        if n_idx < self.non_forced_mut.len() {
            let moved = usize::from(self.non_forced_mut[n_idx]);
            self.nfm_pos[moved] = u16::try_from(n_idx).unwrap_or(u16::MAX);
        }
        // O(1) push to opt_wt_sites.
        let owt_idx = u16::try_from(self.opt_wt_sites.len()).unwrap_or(u16::MAX);
        self.opt_wt_sites.push(site);
        self.owt_pos[s] = owt_idx;
    }

    fn snapshot_best_mutations(&mut self) {
        self.best_mutations.clear();
        for &site in &self.mut_sites {
            self.best_mutations
                .push((site, self.seq[usize::from(site)]));
        }
        self.best_mutations.sort_unstable_by_key(|&(pos, _)| pos);
    }

    fn snapshot_sorted_mutations(&self, out: &mut Vec<(u16, u8)>) {
        out.clear();
        for &site in &self.mut_sites {
            out.push((site, self.seq[usize::from(site)]));
        }
        out.sort_unstable_by_key(|&(pos, _)| pos);
    }

    fn init_chain(
        &mut self,
        prob: &OptimizeProblem<'_>,
        chain_idx: usize,
        seed_state: Option<&[(u16, u8)]>,
        rng: &mut Xoshiro256StarStar,
    ) {
        self.reset_to_wt(prob);

        if let Some(muts) = seed_state {
            for &(site, aa) in muts {
                if prob.is_forced[usize::from(site)] {
                    self.mark_forced_mutated(site, aa);
                } else {
                    self.activate_optional_site(site, aa);
                }
            }
        } else {
            for &site in &prob.forced_sites {
                let aa = rng.pick_bit(prob.alt_mask[usize::from(site)]);
                self.mark_forced_mutated(site, aa);
            }
            let min_h = prob.min_mut.max(prob.forced_sites.len());
            let span = prob.max_mut.saturating_sub(min_h) + 1;
            let target_h = min_h + (chain_idx % span);
            let need_opt = target_h.saturating_sub(prob.forced_sites.len());
            for _ in 0..need_opt {
                let pick_idx = rng.gen_range_usize(self.opt_wt_sites.len());
                let site = self.opt_wt_sites[pick_idx];
                let aa = rng.pick_bit(prob.alt_mask[usize::from(site)]);
                self.activate_optional_site(site, aa);
            }
        }

        let mut sorted = Vec::with_capacity(self.mut_sites.len());
        self.snapshot_sorted_mutations(&mut sorted);
        let (_, _, total) = prob.csr.score_construct_exact(prob.wt_aa, &sorted);
        self.current_delta_e = total;
        self.best_delta_e = total;
        self.best_mutations = sorted;
    }
}

/// Exact move-selection counts `(c_single, c_add)` out of `128` at Hamming distance `h`
/// (`INV-W1-MCMC-DB-1`). Shared by `McmcWorkspace::mcmc_step` and the variable-Hamming
/// Metropolis–Hastings Hastings-ratio guards in `step_single_site` / `step_add_site`.
#[inline]
fn single_and_add_move_counts(prob: &OptimizeProblem<'_>, h: usize) -> (usize, usize) {
    let n_forced = prob.forced_sites.len();
    let k = h.saturating_sub(n_forced);
    let m = prob.optional_sites.len().saturating_sub(k);
    let can_swap = k > 0 && m > 0;
    let can_add = h < prob.max_mut && m > 0;
    if can_add {
        let c_single = 42;
        let c_add = if can_swap { 38 } else { 76 };
        (c_single, c_add)
    } else {
        let c_single = if can_swap { 60 } else { 118 };
        (c_single, 0)
    }
}

impl McmcWorkspace {
    /// Executes one detailed-balance-preserving MCMC transition step at constant `inv_temp`
    /// (`INV-W1-MCMC-DB-1`).
    fn mcmc_step(
        &mut self,
        prob: &OptimizeProblem<'_>,
        inv_temp: f64,
        rng: &mut Xoshiro256StarStar,
    ) {
        let h = self.mut_sites.len();
        let can_swap = !self.non_forced_mut.is_empty() && !self.opt_wt_sites.is_empty();
        let can_add = h < prob.max_mut && !self.opt_wt_sites.is_empty();
        let r = rng.next_u64() & 127;

        if r < 2 {
            if self.non_forced_mut.len() >= 2
                && self.opt_wt_sites.len() >= 2
                && !prob.opt_edges.is_empty()
            {
                self.step_coupled_pair_swap(prob, inv_temp, rng);
            }
        } else if r < 10 {
            if h >= 2 {
                let _ = self.step_adjacent_block_gibbs(prob, inv_temp, rng);
            }
        } else if can_add {
            if r < 52 {
                self.step_single_site(prob, inv_temp, rng);
            } else if r < 90 {
                self.step_add_site(prob, inv_temp, rng);
            } else if can_swap {
                self.step_support_swap(prob, inv_temp, rng);
            } else {
                self.step_add_site(prob, inv_temp, rng);
            }
        } else if can_swap && r < 68 {
            self.step_support_swap(prob, inv_temp, rng);
        } else {
            self.step_single_site(prob, inv_temp, rng);
        }
    }
}

impl McmcWorkspace {
    /// Move 1: Exact Gibbs AA re-sampling at a currently mutated site, with exact
    /// Metropolis–Hastings proposal-ratio acceptance on variable-Hamming revert moves
    /// (`h -> h - 1`, `INV-W1-MCMC-DB-1`).
    fn step_single_site(
        &mut self,
        prob: &OptimizeProblem<'_>,
        inv_temp: f64,
        rng: &mut Xoshiro256StarStar,
    ) {
        let cur_h = self.mut_sites.len();
        let pick = rng.gen_range_usize(cur_h);
        let site_u16 = self.mut_sites[pick];
        let site = usize::from(site_u16);
        let old_aa = self.seq[site];
        let wt_aa = prob.wt_aa[site];
        let can_revert = !prob.is_forced[site] && cur_h > prob.min_mut;
        let mask = if can_revert {
            prob.allowed_mask[site]
        } else {
            prob.alt_mask[site]
        };
        if mask.count_ones() <= 1 {
            return;
        }
        prob.csr.fill_site_deltas_from_wt(
            prob.wt_aa,
            &self.seq,
            &self.mut_sites,
            site,
            mask,
            &mut self.deltas_a,
        );
        let old_delta = self.deltas_a[usize::from(old_aa)];
        let (_, sum_w) =
            boltzmann_log_z_and_weights(&self.deltas_a, mask, inv_temp, &mut self.weights_a);
        let new_aa = sample_from_weights(&self.weights_a, mask, sum_w, rng);
        if new_aa == old_aa {
            return;
        }
        if new_aa == wt_aa {
            // Exact MH Hastings ratio for variable-Hamming revert (cur_h -> cur_h - 1):
            // Boltzmann weights and Z_full cancel identically between add and revert, leaving
            // (p_add(cur_h - 1) * cur_h) / (p_single(cur_h) * m(cur_h - 1)).
            let next_h = cur_h - 1;
            let (c_single_cur, _) = single_and_add_move_counts(prob, cur_h);
            let (_, c_add_next) = single_and_add_move_counts(prob, next_h);
            let m_next = self.opt_wt_sites.len() + 1;
            let denom = (c_single_cur.saturating_mul(m_next)) as f64;
            if denom <= 0.0 || c_add_next == 0 {
                return;
            }
            let acc_rev = ((c_add_next.saturating_mul(cur_h)) as f64) / denom;
            if acc_rev < 1.0 && rng.next_f64_unit() >= acc_rev {
                return;
            }
            self.current_delta_e -= old_delta;
            self.revert_optional_site(site_u16, wt_aa);
        } else {
            let new_delta = self.deltas_a[usize::from(new_aa)];
            self.current_delta_e += new_delta - old_delta;
            self.seq[site] = new_aa;
        }
    }

    /// Move 2: Exact Metropolis–Hastings Gibbs proposal to add a mutation at a mutable WT site
    /// (`h -> h + 1`, `INV-W1-MCMC-DB-1`).
    fn step_add_site(
        &mut self,
        prob: &OptimizeProblem<'_>,
        inv_temp: f64,
        rng: &mut Xoshiro256StarStar,
    ) {
        let cur_h = self.mut_sites.len();
        let m_cur = self.opt_wt_sites.len();
        if m_cur == 0 || cur_h >= prob.max_mut {
            return;
        }
        let pick = rng.gen_range_usize(m_cur);
        let site_u16 = self.opt_wt_sites[pick];
        let site = usize::from(site_u16);
        let wt_aa = prob.wt_aa[site];
        let mask = prob.allowed_mask[site];
        prob.csr.fill_site_deltas_from_wt(
            prob.wt_aa,
            &self.seq,
            &self.mut_sites,
            site,
            mask,
            &mut self.deltas_a,
        );
        let (_, sum_w) =
            boltzmann_log_z_and_weights(&self.deltas_a, mask, inv_temp, &mut self.weights_a);
        let new_aa = sample_from_weights(&self.weights_a, mask, sum_w, rng);
        if new_aa == wt_aa {
            return;
        }
        // Exact MH Hastings ratio for variable-Hamming add (cur_h -> cur_h + 1):
        // Boltzmann weights and Z_full cancel identically between add and revert, leaving
        // (p_single(cur_h + 1) * m(cur_h)) / (p_add(cur_h) * (cur_h + 1)).
        let next_h = cur_h + 1;
        let (_, c_add_cur) = single_and_add_move_counts(prob, cur_h);
        let (c_single_next, _) = single_and_add_move_counts(prob, next_h);
        let denom = (c_add_cur.saturating_mul(next_h)) as f64;
        if denom <= 0.0 || c_single_next == 0 {
            return;
        }
        let acc_add = ((c_single_next.saturating_mul(m_cur)) as f64) / denom;
        if acc_add < 1.0 && rng.next_f64_unit() >= acc_add {
            return;
        }
        self.current_delta_e += self.deltas_a[usize::from(new_aa)];
        self.activate_optional_site(site_u16, new_aa);
    }

    /// Move 3: Budget-preserving 2-site support swap `(i_mut -> wt[i_mut], j_wt -> alt)` with
    /// exact locally-informed MH ratio `min(1, Z_j / Z_i)` on intermediate state `x^{(1)}`.
    fn step_support_swap(
        &mut self,
        prob: &OptimizeProblem<'_>,
        inv_temp: f64,
        rng: &mut Xoshiro256StarStar,
    ) {
        if self.non_forced_mut.is_empty() || self.opt_wt_sites.is_empty() {
            return;
        }
        let i_u16 = self.non_forced_mut[rng.gen_range_usize(self.non_forced_mut.len())];
        let j_u16 = self.opt_wt_sites[rng.gen_range_usize(self.opt_wt_sites.len())];
        let i = usize::from(i_u16);
        let j = usize::from(j_u16);
        let old_aa_i = self.seq[i];
        let wt_i = prob.wt_aa[i];

        // Enter intermediate state x^{(1)} where both i and j are at WT.
        self.seq[i] = wt_i;

        let mask_i = prob.alt_mask[i];
        let mask_j = prob.alt_mask[j];
        prob.csr.fill_site_deltas_from_wt(
            prob.wt_aa,
            &self.seq,
            &self.mut_sites,
            i,
            mask_i,
            &mut self.deltas_a,
        );
        prob.csr.fill_site_deltas_from_wt(
            prob.wt_aa,
            &self.seq,
            &self.mut_sites,
            j,
            mask_j,
            &mut self.deltas_b,
        );

        let (log_z_i, _) =
            boltzmann_log_z_and_weights(&self.deltas_a, mask_i, inv_temp, &mut self.weights_a);
        let (log_z_j, sum_w_j) =
            boltzmann_log_z_and_weights(&self.deltas_b, mask_j, inv_temp, &mut self.weights_b);

        let log_acc = log_z_j - log_z_i;
        let accept = log_acc >= 0.0 || rng.next_f64_unit() < log_acc.exp();
        if accept {
            let new_aa_j = sample_from_weights(&self.weights_b, mask_j, sum_w_j, rng);
            let delta_revert_i = -self.deltas_a[usize::from(old_aa_i)];
            let delta_add_j = self.deltas_b[usize::from(new_aa_j)];
            self.current_delta_e += delta_revert_i + delta_add_j;
            // Restore seq[i] momentarily only if needed; revert_optional_site overwrites seq[i] = wt_i.
            self.revert_optional_site(i_u16, wt_i);
            self.activate_optional_site(j_u16, new_aa_j);
        } else {
            self.seq[i] = old_aa_i;
        }
    }

    /// Evaluates exact joint `[20 x 20]` Boltzmann `log_z` (and optionally fills `joint_weights`)
    /// for a coupled pair `(u, v)` on the current state where `seq[u] == wt[u]` and `seq[v] == wt[v]`,
    /// summing both towers' CSR edges (if present) and any active Hopfield global interaction.
    fn eval_coupled_pair_log_z(
        &mut self,
        prob: &OptimizeProblem<'_>,
        query: PairQuery,
        inv_temp: f64,
        fill_weights: bool,
    ) -> (f64, f64) {
        prob.csr.fill_site_deltas_from_wt(
            prob.wt_aa,
            &self.seq,
            &self.mut_sites,
            query.u,
            query.mask_u,
            &mut self.deltas_a,
        );
        prob.csr.fill_site_deltas_from_wt(
            prob.wt_aa,
            &self.seq,
            &self.mut_sites,
            query.v,
            query.mask_v,
            &mut self.deltas_b,
        );
        prob.csr
            .fill_pair_epistasis(prob.wt_aa, query, &mut self.joint_scores);

        let mut max_scaled = f64::NEG_INFINITY;
        let mut bu = query.mask_u;
        while bu != 0 {
            let aa_a = bu.trailing_zeros() as usize;
            bu &= bu - 1;
            let base_a = self.deltas_a[aa_a];
            let mut bv = query.mask_v;
            while bv != 0 {
                let aa_b = bv.trailing_zeros() as usize;
                bv &= bv - 1;
                let idx = aa_a * 20 + aa_b;
                let total_ab = base_a + self.deltas_b[aa_b] + self.joint_scores[idx];
                self.joint_scores[idx] = total_ab;
                let scaled = total_ab * inv_temp;
                if scaled > max_scaled {
                    max_scaled = scaled;
                }
            }
        }

        let mut sum_w = 0.0_f64;
        let mut bu2 = query.mask_u;
        while bu2 != 0 {
            let aa_a = bu2.trailing_zeros() as usize;
            bu2 &= bu2 - 1;
            let mut bv2 = query.mask_v;
            while bv2 != 0 {
                let aa_b = bv2.trailing_zeros() as usize;
                bv2 &= bv2 - 1;
                let idx = aa_a * 20 + aa_b;
                let shifted = self.joint_scores[idx] * inv_temp - max_scaled;
                let weight = if shifted < LOG_EXP_UNDERFLOW_CUTOFF {
                    0.0
                } else {
                    shifted.exp()
                };
                if fill_weights {
                    self.joint_weights[idx] = weight;
                }
                sum_w += weight;
            }
        }
        (max_scaled + sum_w.ln(), sum_w)
    }

    /// Samples `(a, b)` from `joint_weights` for `(mask_u, mask_v)`.
    fn sample_joint_pair(
        &self,
        mask_u: u32,
        mask_v: u32,
        sum_w: f64,
        rng: &mut Xoshiro256StarStar,
    ) -> (u8, u8) {
        let draw = rng.next_f64_unit() * sum_w;
        let mut acc = 0.0_f64;
        let mut last_pair = (0u8, 0u8);
        let mut bu = mask_u;
        while bu != 0 {
            let a = bu.trailing_zeros() as usize;
            bu &= bu - 1;
            let mut bv = mask_v;
            while bv != 0 {
                let b = bv.trailing_zeros() as usize;
                bv &= bv - 1;
                last_pair = (u8::try_from(a).unwrap_or(0), u8::try_from(b).unwrap_or(0));
                acc += self.joint_weights[a * 20 + b];
                if draw < acc {
                    return last_pair;
                }
            }
        }
        last_pair
    }

    /// Move 4a: Exact joint `[20 x 20]` block Gibbs update on two currently mutated union-CSR neighbors.
    fn step_adjacent_block_gibbs(
        &mut self,
        prob: &OptimizeProblem<'_>,
        inv_temp: f64,
        rng: &mut Xoshiro256StarStar,
    ) -> bool {
        if self.mut_sites.len() < 2 {
            return false;
        }
        let u_u16 = self.mut_sites[rng.gen_range_usize(self.mut_sites.len())];
        let u = usize::from(u_u16);
        let mut adj_count = 0usize;
        let mut chosen_v = 0u16;
        if let Some(s3d) = &prob.csr.struct3d {
            for idx in s3d.row_range(u) {
                let nbr = s3d.nbr_sites[idx];
                if self.mut_pos[usize::from(nbr)] != u16::MAX {
                    adj_count += 1;
                    if rng.gen_range_usize(adj_count) == 0 {
                        chosen_v = nbr;
                    }
                }
            }
        }
        if let Some(evo) = &prob.csr.evo {
            for idx in evo.row_range(u) {
                let nbr = evo.nbr_sites[idx];
                if self.mut_pos[usize::from(nbr)] != u16::MAX
                    && prob
                        .csr
                        .struct3d
                        .as_ref()
                        .is_none_or(|s| s.find_edge_idx(u, nbr).is_none())
                {
                    adj_count += 1;
                    if rng.gen_range_usize(adj_count) == 0 {
                        chosen_v = nbr;
                    }
                }
            }
        }
        if adj_count == 0 {
            return false;
        }

        let v = usize::from(chosen_v);
        let chosen_edges = prob.csr.find_edge_pair(u, chosen_v);
        let old_a = self.seq[u];
        let old_b = self.seq[v];
        let wt_u = prob.wt_aa[u];
        let wt_v = prob.wt_aa[v];

        // Compute exact energy change to revert (u, v) to WT via telescoping.
        let d_rev_u =
            prob.csr
                .delta_single_flip(prob.wt_aa, &self.seq, &self.mut_sites, u, old_a, wt_u);
        self.seq[u] = wt_u;
        let d_rev_v =
            prob.csr
                .delta_single_flip(prob.wt_aa, &self.seq, &self.mut_sites, v, old_b, wt_v);
        self.seq[v] = wt_v;

        let query = PairQuery {
            u,
            v,
            mask_u: prob.alt_mask[u],
            mask_v: prob.alt_mask[v],
            edges: chosen_edges,
        };
        let (_, sum_w) = self.eval_coupled_pair_log_z(prob, query, inv_temp, true);
        let (new_a, new_b) = self.sample_joint_pair(query.mask_u, query.mask_v, sum_w, rng);
        self.seq[u] = new_a;
        self.seq[v] = new_b;
        let new_joint = self.joint_scores[usize::from(new_a) * 20 + usize::from(new_b)];
        self.current_delta_e += d_rev_u + d_rev_v + new_joint;
        true
    }

    /// Evaluates exact `log Z` for a pair `(site_a, site_b)` on the current intermediate state,
    /// factoring as `log Z_a + log Z_b` iff neither tower has a local CSR edge NOR active Hopfield
    /// coupling between `(site_a, site_b)` (`INV-W1-MCMC-DB-1`).
    fn eval_pair_partition(
        &mut self,
        prob: &OptimizeProblem<'_>,
        site_a: usize,
        site_b: usize,
        edges: EdgePair,
        inv_temp: f64,
        fill_weights: bool,
    ) -> (f64, f64, f64, f64) {
        let ma = prob.alt_mask[site_a];
        let mb = prob.alt_mask[site_b];
        if prob.csr.is_pair_coupled(site_a, site_b, edges) {
            let query = PairQuery {
                u: site_a,
                v: site_b,
                mask_u: ma,
                mask_v: mb,
                edges,
            };
            let (lz, sw) = self.eval_coupled_pair_log_z(prob, query, inv_temp, fill_weights);
            (lz, sw, 0.0, 0.0)
        } else {
            prob.csr.fill_site_deltas_from_wt(
                prob.wt_aa,
                &self.seq,
                &self.mut_sites,
                site_a,
                ma,
                &mut self.deltas_a,
            );
            prob.csr.fill_site_deltas_from_wt(
                prob.wt_aa,
                &self.seq,
                &self.mut_sites,
                site_b,
                mb,
                &mut self.deltas_b,
            );
            let (lza, swa) =
                boltzmann_log_z_and_weights(&self.deltas_a, ma, inv_temp, &mut self.weights_a);
            let (lzb, swb) =
                boltzmann_log_z_and_weights(&self.deltas_b, mb, inv_temp, &mut self.weights_b);
            (lza + lzb, 0.0, swa, swb)
        }
    }

    /// Proposes a WT pair `(u, v, edges)` from the 50/50 CSR-edge + uniform-WT-pair mixture.
    fn propose_wt_pair(
        &self,
        prob: &OptimizeProblem<'_>,
        rng: &mut Xoshiro256StarStar,
    ) -> Option<(u16, u16, EdgePair)> {
        let owt = self.opt_wt_sites.len();
        if (rng.next_u64() & 1) == 0 {
            let edge = prob.opt_edges[rng.gen_range_usize(prob.opt_edges.len())];
            if self.owt_pos[usize::from(edge.u)] == u16::MAX
                || self.owt_pos[usize::from(edge.v)] == u16::MAX
            {
                return None;
            }
            Some((edge.u, edge.v, edge.edges))
        } else {
            let p1 = rng.gen_range_usize(owt);
            let mut p2 = rng.gen_range_usize(owt - 1);
            if p2 >= p1 {
                p2 += 1;
            }
            let su = self.opt_wt_sites[p1];
            let sv = self.opt_wt_sites[p2];
            let edges = prob.csr.find_edge_pair(usize::from(su), sv);
            Some((su, sv, edges))
        }
    }

    /// Move 4b: Exact-MH 2-site coupled-edge swap replacing 2 non-forced mutated sites `(i1, i2)`
    /// with a mixture-proposed WT pair `(u, v)` (50% random CSR edge in `opt_edges`, 50% uniform WT pair).
    fn step_coupled_pair_swap(
        &mut self,
        prob: &OptimizeProblem<'_>,
        inv_temp: f64,
        rng: &mut Xoshiro256StarStar,
    ) {
        let nfm = self.non_forced_mut.len();
        let owt = self.opt_wt_sites.len();
        if nfm < 2 || owt < 2 || prob.opt_edges.is_empty() {
            return;
        }
        let Some((u_u16, v_u16, uv_edges)) = self.propose_wt_pair(prob, rng) else {
            return;
        };

        let idx1 = rng.gen_range_usize(nfm);
        let mut idx2 = rng.gen_range_usize(nfm - 1);
        if idx2 >= idx1 {
            idx2 += 1;
        }
        let i1_u16 = self.non_forced_mut[idx1];
        let i2_u16 = self.non_forced_mut[idx2];
        let i1 = usize::from(i1_u16);
        let i2 = usize::from(i2_u16);
        let u = usize::from(u_u16);
        let v = usize::from(v_u16);

        let old_a1 = self.seq[i1];
        let old_a2 = self.seq[i2];
        let wt_i1 = prob.wt_aa[i1];
        let wt_i2 = prob.wt_aa[i2];
        let i12_edges = prob.csr.find_edge_pair(i1, i2_u16);

        // Enter intermediate state x^{(0)} with i1, i2, u, v all at WT.
        let d_rev_1 =
            prob.csr
                .delta_single_flip(prob.wt_aa, &self.seq, &self.mut_sites, i1, old_a1, wt_i1);
        self.seq[i1] = wt_i1;
        let d_rev_2 =
            prob.csr
                .delta_single_flip(prob.wt_aa, &self.seq, &self.mut_sites, i2, old_a2, wt_i2);
        self.seq[i2] = wt_i2;

        let (log_z_old, _, _, _) =
            self.eval_pair_partition(prob, i1, i2, i12_edges, inv_temp, false);
        let (log_z_new, sum_w_uv, sum_w_u, sum_w_v) =
            self.eval_pair_partition(prob, u, v, uv_edges, inv_temp, true);

        let e_opt = prob.opt_edges.len() as f64;
        let wt_pairs = ((owt * (owt - 1)) / 2) as f64;
        let q_uv = 0.5 / wt_pairs + if uv_edges.is_some() { 0.5 / e_opt } else { 0.0 };
        let q_i12 = 0.5 / wt_pairs
            + if i12_edges.is_some() {
                0.5 / e_opt
            } else {
                0.0
            };
        let log_acc = (log_z_new - log_z_old) + (q_i12 / q_uv).ln();

        if log_acc >= 0.0 || rng.next_f64_unit() < log_acc.exp() {
            let (new_a, new_b, delta_uv) = if prob.csr.is_pair_coupled(u, v, uv_edges) {
                let (a, b) =
                    self.sample_joint_pair(prob.alt_mask[u], prob.alt_mask[v], sum_w_uv, rng);
                (
                    a,
                    b,
                    self.joint_scores[usize::from(a) * 20 + usize::from(b)],
                )
            } else {
                let a = sample_from_weights(&self.weights_a, prob.alt_mask[u], sum_w_u, rng);
                let b = sample_from_weights(&self.weights_b, prob.alt_mask[v], sum_w_v, rng);
                (
                    a,
                    b,
                    self.deltas_a[usize::from(a)] + self.deltas_b[usize::from(b)],
                )
            };
            self.current_delta_e += d_rev_1 + d_rev_2 + delta_uv;
            self.revert_optional_site(i1_u16, wt_i1);
            self.revert_optional_site(i2_u16, wt_i2);
            self.activate_optional_site(u_u16, new_a);
            self.activate_optional_site(v_u16, new_b);
        } else {
            self.seq[i1] = old_a1;
            self.seq[i2] = old_a2;
        }
    }
}

#[derive(Copy, Clone)]
struct McmcParams {
    num_chains: usize,
    steps_per_chain: usize,
    temp_start: f32,
    temp_end: f32,
    seed: u64,
    top_k: usize,
}

fn run_mcmc(
    prob: &OptimizeProblem<'_>,
    params: McmcParams,
    seed_states: &[BeamState],
    candidates: &mut Vec<Vec<(u16, u8)>>,
) {
    let mut ws = McmcWorkspace::new(prob);
    let pool_cap = params.top_k.saturating_mul(16).clamp(64, 2048);
    let mut elite_heap: BinaryHeap<WorstFirstBeam> = BinaryHeap::with_capacity(pool_cap + 1);
    let mut snap_buf: Vec<(u16, u8)> = Vec::with_capacity(prob.max_mut);

    let t_start = f64::from(params.temp_start);
    let t_end = f64::from(params.temp_end);
    let step_mult = if params.steps_per_chain > 1 && t_end < t_start {
        (t_end / t_start).powf(1.0 / ((params.steps_per_chain - 1) as f64))
    } else {
        1.0
    };

    for chain_idx in 0..params.num_chains {
        let mut rng = Xoshiro256StarStar::from_seed(params.seed ^ (chain_idx as u64));
        let seed_slice = if seed_states.is_empty() {
            None
        } else {
            Some(
                seed_states[chain_idx % seed_states.len()]
                    .mutations
                    .as_slice(),
            )
        };
        ws.init_chain(prob, chain_idx, seed_slice, &mut rng);

        let mut temp = t_start;
        for _step in 0..params.steps_per_chain {
            let inv_temp = temp.max(f64::MIN_POSITIVE).recip();
            ws.mcmc_step(prob, inv_temp, &mut rng);

            if ws.current_delta_e > ws.best_delta_e {
                ws.best_delta_e = ws.current_delta_e;
                ws.snapshot_best_mutations();
                // Record improved chain-best into bounded elite pool (zero allocations on non-improving steps!).
                let score = ws.best_delta_e;
                let muts_ref = &ws.best_mutations;
                push_bounded_beam(&mut elite_heap, pool_cap, score, || BeamState {
                    mutations: muts_ref.clone(),
                    last_opt_rank: None,
                    total_delta_e: score,
                });
            }

            temp = (temp * step_mult).max(t_end);
        }

        // Unconditionally preserve both the chain's best state and final annealed state for diversity.
        if !ws.best_mutations.is_empty() {
            candidates.push(ws.best_mutations.clone());
        }
        ws.snapshot_sorted_mutations(&mut snap_buf);
        if !snap_buf.is_empty() {
            candidates.push(snap_buf.clone());
        }
    }

    for entry in elite_heap {
        candidates.push(entry.0.mutations);
    }
}

// ============================================================================
// Candidate Verification, Deduplication, Exact Scoring & Diversity Selection
// ============================================================================

fn finalize_candidates(
    prob: &OptimizeProblem<'_>,
    raw_candidates: Vec<Vec<(u16, u8)>>,
    top_k: usize,
    min_pairwise_hamming: u16,
) -> Vec<OptimizedConstruct> {
    let mut seen: HashSet<Vec<(u16, u8)>> = HashSet::with_capacity(raw_candidates.len());
    let mut scored: Vec<OptimizedConstruct> = Vec::with_capacity(raw_candidates.len());

    for mut muts in raw_candidates {
        muts.sort_unstable_by_key(|&(pos, _)| pos);
        if muts.len() < prob.min_mut || muts.len() > prob.max_mut {
            continue;
        }
        // Validate canonical uniqueness and site constraints.
        let mut valid = true;
        let mut prev_pos: Option<u16> = None;
        let mut forced_hits = 0usize;
        for &(pos, aa) in &muts {
            if prev_pos.is_some_and(|p| p >= pos) {
                valid = false;
                break;
            }
            prev_pos = Some(pos);
            let idx = usize::from(pos);
            if idx >= prob.csr.seq_len || usize::from(aa) >= NUM_AA_CHANNELS {
                valid = false;
                break;
            }
            if (prob.alt_mask[idx] & (1u32 << aa)) == 0 {
                valid = false;
                break;
            }
            if prob.is_forced[idx] {
                forced_hits += 1;
            }
        }
        if !valid || forced_hits != prob.forced_sites.len() {
            continue;
        }
        if !seen.insert(muts.clone()) {
            continue;
        }

        let (additive_delta_e, epistatic_delta_e, total_delta_e) =
            prob.csr.score_construct_exact(prob.wt_aa, &muts);
        let site_muts: Vec<SiteMutation> = muts
            .iter()
            .map(|&(pos, mut_aa)| SiteMutation {
                pos,
                wt: prob.wt_aa[usize::from(pos)],
                mut_aa,
            })
            .collect();
        let hamming_from_wt = u16::try_from(site_muts.len()).unwrap_or(u16::MAX);
        scored.push(OptimizedConstruct {
            mutations: site_muts,
            total_delta_e,
            additive_delta_e,
            epistatic_delta_e,
            hamming_from_wt,
        });
    }

    scored.sort_by(|a, b| {
        b.total_delta_e
            .total_cmp(&a.total_delta_e)
            .then_with(|| a.mutations.cmp(&b.mutations))
    });

    let mut selected: Vec<OptimizedConstruct> = Vec::with_capacity(top_k.min(scored.len()));
    for cand in scored {
        if selected.len() >= top_k {
            break;
        }
        let passes_diversity = min_pairwise_hamming == 0
            || selected.iter().all(|kept| {
                pairwise_hamming(&kept.mutations, &cand.mutations) >= min_pairwise_hamming
            });
        if passes_diversity {
            selected.push(cand);
        }
    }
    selected
}

/// Proposes up to `config.top_k` diverse, epistatically favorable multi-mutant constructs under
/// `output`'s fused `PVVEP08` dual-tower Potts + Hopfield Hamiltonian (`sqrt(w_i w_j) / T*`) and
/// user per-site constraints.
///
/// Supports Dual (`3D + Evo`), `3D-only` (`evo == None`), and `Evo-only` (`struct3d == None`)
/// regimes. Validates all active towers, site weights, Hopfield shapes, `wt_aa`, and `config`
/// fail-closed before indexing, executes deterministically, and guarantees
/// `additive_delta_e + epistatic_delta_e == total_delta_e` in calibrated `T = 1.0` physical nats
/// matching [`Pvvep08FusedOutput::score_multi_mutant_nats`] and
/// [`Pvvep08FusedOutput::score_substitutions_decomposed`] (`delta_e_*_bits / LOG2_E`) within
/// `< 1e-5`.
pub fn optimize_constructs(
    output: &Pvvep08FusedOutput,
    wt_aa: &[u8],
    config: &OptimizeConfig,
) -> Result<Vec<OptimizedConstruct>, PvvepOptimizeError> {
    let prob = validate_and_prepare_problem(output, wt_aa, config)?;
    let top_k = config.top_k.get();
    let mut candidates: Vec<Vec<(u16, u8)>> = Vec::new();

    match config.strategy {
        OptimizeStrategy::BeamSearch { beam_width } => {
            let _ = run_beam_search(&prob, beam_width.get(), &mut candidates);
        }
        OptimizeStrategy::GibbsMcmc {
            num_chains,
            steps_per_chain,
            temp_start,
            temp_end,
            seed,
        } => {
            run_mcmc(
                &prob,
                McmcParams {
                    num_chains: num_chains.get(),
                    steps_per_chain: steps_per_chain.get(),
                    temp_start,
                    temp_end,
                    seed,
                    top_k,
                },
                &[],
                &mut candidates,
            );
        }
        OptimizeStrategy::BeamThenMcmc {
            beam_width,
            num_chains,
            steps_per_chain,
            temp_start,
            temp_end,
            seed,
        } => {
            let beam_states = run_beam_search(&prob, beam_width.get(), &mut candidates);
            run_mcmc(
                &prob,
                McmcParams {
                    num_chains: num_chains.get(),
                    steps_per_chain: steps_per_chain.get(),
                    temp_start,
                    temp_end,
                    seed,
                    top_k,
                },
                &beam_states,
                &mut candidates,
            );
        }
    }

    Ok(finalize_candidates(
        &prob,
        candidates,
        top_k,
        config.min_pairwise_hamming,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biophysics::pvvep::features::DualGraphTensors;
    use crate::biophysics::pvvep::kernel_v2::{HopfieldGlobalMode, Pvvep07Scratch};
    use crate::biophysics::pvvep::pvvep08_format::{
        Pvvep08FusionConfig, SyntheticPvvep08Spec, build_synthetic_pvvep08_buf,
    };
    use crate::biophysics::pvvep::pvvep08_fusion::fuse_pvvep08_towers;
    use crate::biophysics::pvvep::pvvep08_kernel::infer_pvvep08;
    use crate::biophysics::pvvep::types::{
        IndelRegisterPolicy, NUM_PHYLO_SHELLS_V4, Pvvep07EvoMsaInput, Pvvep07ProteinInput,
        Pvvep08FusionMode, PvvepEnsembleMode, PvvepModalityRegime, PvvepStruct3dInput,
        PvvepStructureModality, pack_dssp_3di_u8,
    };
    use crate::epistasis::Pvvep08IndelPhysMode;
    use std::time::Instant;

    fn nz_u16(v: u16) -> NonZeroU16 {
        NonZeroU16::new(v).expect("non-zero u16")
    }

    fn nz_usize(v: usize) -> NonZeroUsize {
        NonZeroUsize::new(v).expect("non-zero usize")
    }

    fn next_f32_signed(rng: &mut Xoshiro256StarStar) -> f32 {
        let bits = u32::try_from(rng.next_u64() >> 40).unwrap_or(0);
        let unit = (bits as f32) / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    }

    fn build_ring_reciprocal_graph(
        seq_len: usize,
        k_neighbors: usize,
        rng: &mut Xoshiro256StarStar,
    ) -> (DualGraphTensors, Vec<f32>) {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); seq_len];
        if k_neighbors > 0 {
            let max_offset = (k_neighbors / 2).max(1).min(seq_len.saturating_sub(1));
            for d in 1..=max_offset {
                for i in 0..seq_len {
                    let j = (i + d) % seq_len;
                    if i != j
                        && adj[i].len() < k_neighbors
                        && adj[j].len() < k_neighbors
                        && !adj[i].contains(&j)
                    {
                        adj[i].push(j);
                        adj[j].push(i);
                    }
                }
            }
        }
        let total_edges = seq_len * k_neighbors;
        let mut nbr_idx = vec![0u32; total_edges];
        let mut edge_mask = vec![false; total_edges];
        let mut has_3d_edge = vec![false; total_edges];
        let mut rev_edge_slot = vec![-1i16; total_edges];
        let mut j_ij = vec![0.0_f32; total_edges * 400];

        for (i, row) in adj.iter().enumerate() {
            for (s, &j) in row.iter().enumerate() {
                let e = i * k_neighbors + s;
                nbr_idx[e] = u32::try_from(j).unwrap();
                edge_mask[e] = true;
                has_3d_edge[e] = true;
                let rev_s = adj[j].iter().position(|&x| x == i).unwrap();
                rev_edge_slot[e] = i16::try_from(rev_s).unwrap();
            }
        }
        for (i, row) in adj.iter().enumerate() {
            for (s, &j) in row.iter().enumerate() {
                if i >= j {
                    continue;
                }
                let e_fwd = i * k_neighbors + s;
                let rev_s = usize::try_from(rev_edge_slot[e_fwd]).unwrap();
                let e_rev = j * k_neighbors + rev_s;
                for a in 0..NUM_AA_CHANNELS {
                    for b in 0..NUM_AA_CHANNELS {
                        let v = next_f32_signed(rng) * 0.25;
                        j_ij[e_fwd * 400 + a * 20 + b] = v;
                        j_ij[e_rev * 400 + b * 20 + a] = v;
                    }
                }
            }
        }
        let graph = DualGraphTensors {
            seq_len,
            k_neighbors,
            nbr_idx,
            edge_mask,
            has_3d_edge,
            rev_edge_slot,
            apc_mi_val: vec![0.0_f32; total_edges],
        };
        (graph, j_ij)
    }

    fn make_clean_tower(
        seq_len: usize,
        k_neighbors: usize,
        hopfield_rank: usize,
        seed: u64,
    ) -> (Pvvep07TowerOutput, Vec<u8>) {
        let mut rng = Xoshiro256StarStar::from_seed(seed);
        let mut wt_aa = Vec::with_capacity(seq_len);
        let mut h_i = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
        for (i, row) in h_i.iter_mut().enumerate() {
            wt_aa.push(u8::try_from(i % NUM_AA_CHANNELS).unwrap());
            let mut mean = 0.0_f32;
            for slot in row.iter_mut() {
                let v = next_f32_signed(&mut rng);
                *slot = v;
                mean += v;
            }
            mean /= 20.0;
            for slot in row.iter_mut() {
                *slot -= mean;
            }
        }
        let (graph, j_ij) = build_ring_reciprocal_graph(seq_len, k_neighbors, &mut rng);
        let hopfield = (hopfield_rank > 0).then(|| {
            let mut w = vec![0.0_f32; seq_len * NUM_AA_CHANNELS * hopfield_rank];
            for val in &mut w {
                *val = next_f32_signed(&mut rng) * 0.2;
            }
            let gamma_eff: Vec<f32> = (0..hopfield_rank)
                .map(|m| 0.15 + 0.02 * (m as f32))
                .collect();
            HopfieldGlobalMode {
                seq_len,
                rank: hopfield_rank,
                w,
                gamma_eff,
            }
        });
        let tower = Pvvep07TowerOutput {
            seq_len,
            k_neighbors,
            h_i,
            j_ij,
            hopfield,
            indel_hmm_logits: vec![[0.0; 4]; seq_len],
            ins_aa_logits: vec![[0.0; NUM_AA_CHANNELS]; seq_len],
            graph,
        };
        (tower, wt_aa)
    }

    struct FusedFixtureSpec {
        s3d_temp: f32,
        evo_temp: f32,
        alpha_3d: Vec<f32>,
        beta_evo: Vec<f32>,
    }

    fn build_v8_fused_from_towers(
        struct3d: Option<Pvvep07TowerOutput>,
        evo: Option<Pvvep07TowerOutput>,
        wt_aa: &[u8],
        spec: FusedFixtureSpec,
    ) -> Pvvep08FusedOutput {
        let seq_len = wt_aa.len();
        let coords = vec![0.0_f32; seq_len * 12];
        let cmask = vec![true; seq_len];
        let has_col = vec![true; seq_len];
        let s3d_in = struct3d.as_ref().map(|_| PvvepStruct3dInput {
            coord_n_ca_c_o: &coords,
            coord_mask: &cmask,
            dssp_3di_u8: None,
            hse_up_down: None,
            plddt: None,
            modality: PvvepStructureModality::Experimental,
            resolution_hundredths: 200,
        });
        let evo_in = evo.as_ref().map(|_| Pvvep07EvoMsaInput {
            shell_profiles_u8: [None; NUM_PHYLO_SHELLS_V4],
            shell_log1p_neff: [3.0; NUM_PHYLO_SHELLS_V4],
            tier_neff: 32.0,
            tier_scalars: None,
            has_msa_col: &has_col,
            tkf91_indel_f16: None,
            evo_clade_jump_u8: None,
            evo_clade_depth_u8: None,
            boltz_loo_b4_f16: None,
            boltz_loo_b16_f16: None,
            e_ind_wtfree_f16: None,
            prod_gemme_delta_e: None,
            apc_mi: None,
            gauss_dca: None,
            gauss_dca_j_pairs: None,
            has_gauss_dca: false,
        });
        let input = Pvvep07ProteinInput {
            seq_len,
            crop_start: 0,
            orig_len: seq_len,
            struct_3d: s3d_in,
            struct_3d_extra: None,
            evo_msa: evo_in,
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
            s3d_potts_temp: spec.s3d_temp,
            evo_potts_temp: spec.evo_temp,
        };
        let mut fused = fuse_pvvep08_towers(struct3d, evo, wt_aa, &input, fcfg)
            .expect("fuse_pvvep08_towers succeeds");
        fused.alpha_3d = spec.alpha_3d;
        fused.beta_evo = spec.beta_evo;
        // Clear cached WT so score_multi_mutant_nats / score_substitutions_decomposed recompute
        // strictly from the customized site weights and towers.
        fused.cached_wt_aa.clear();
        fused
    }

    fn make_clean_v8_3d_only(
        seq_len: usize,
        k_neighbors: usize,
        seed: u64,
    ) -> (Pvvep08FusedOutput, Vec<u8>) {
        let (tower, wt_aa) = make_clean_tower(seq_len, k_neighbors, 0, seed);
        let out = build_v8_fused_from_towers(
            Some(tower),
            None,
            &wt_aa,
            FusedFixtureSpec {
                s3d_temp: 1.4974,
                evo_temp: 2.9120,
                alpha_3d: vec![1.0_f32; seq_len],
                beta_evo: vec![0.0_f32; seq_len],
            },
        );
        (out, wt_aa)
    }

    fn make_clean_v8_dual(
        seq_len: usize,
        k_s3d: usize,
        k_evo: usize,
        hopfield_rank: usize,
        seed: u64,
    ) -> (Pvvep08FusedOutput, Vec<u8>) {
        let (s3d, wt_aa) = make_clean_tower(seq_len, k_s3d, 0, seed);
        let (evo, _) = make_clean_tower(seq_len, k_evo, hopfield_rank, seed ^ 0x55AA_9911);
        let alpha_3d: Vec<f32> = (0..seq_len)
            .map(|i| if i % 7 == 0 { 0.35 } else { 0.65 })
            .collect();
        let beta_evo: Vec<f32> = (0..seq_len)
            .map(|i| if i % 7 == 0 { 0.65 } else { 0.35 })
            .collect();
        let out = build_v8_fused_from_towers(
            Some(s3d),
            Some(evo),
            &wt_aa,
            FusedFixtureSpec {
                s3d_temp: 1.4974,
                evo_temp: 2.9120,
                alpha_3d,
                beta_evo,
            },
        );
        (out, wt_aa)
    }

    fn assert_construct_matches_pvvep08(
        out: &Pvvep08FusedOutput,
        wt_aa: &[u8],
        construct: &OptimizedConstruct,
    ) {
        assert_eq!(
            usize::from(construct.hamming_from_wt),
            construct.mutations.len()
        );
        assert_eq!(
            construct.additive_delta_e + construct.epistatic_delta_e,
            construct.total_delta_e
        );
        let pairs: Vec<(usize, u8)> = construct
            .mutations
            .iter()
            .map(|m| (usize::from(m.pos), m.mut_aa))
            .collect();
        let ref_nats = out.score_multi_mutant_nats(wt_aa, &pairs);
        assert!(
            (construct.total_delta_e - ref_nats).abs() < 1e-5,
            "optimizer total_delta_e ({}) != score_multi_mutant_nats ({ref_nats}) for {:?}",
            construct.total_delta_e,
            construct.mutations
        );
        let decomp = out.score_substitutions_decomposed(wt_aa, &pairs);
        let log2_e = core::f64::consts::LOG2_E;
        assert!(
            (construct.additive_delta_e * log2_e - decomp.delta_e_indep_bits).abs() < 1e-5,
            "additive mismatch: {} vs {}",
            construct.additive_delta_e * log2_e,
            decomp.delta_e_indep_bits
        );
        assert!(
            (construct.epistatic_delta_e * log2_e - decomp.delta_e_epistatic_bits).abs() < 1e-5,
            "epistatic mismatch: {} vs {}",
            construct.epistatic_delta_e * log2_e,
            decomp.delta_e_epistatic_bits
        );
        assert!(
            (construct.total_delta_e * log2_e - decomp.delta_e_total_bits).abs() < 1e-5,
            "total bits mismatch: {} vs {}",
            construct.total_delta_e * log2_e,
            decomp.delta_e_total_bits
        );
    }

    fn make_helical_s3d_fixture(seq_len: usize) -> (Vec<f32>, Vec<bool>, Vec<u8>, Vec<u8>) {
        let mut coords = Vec::with_capacity(seq_len * 12);
        let cmask = vec![true; seq_len];
        let mut dssp_3di = Vec::with_capacity(seq_len);
        let mut wt_aa = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            let pf = pos as f32;
            let r = 3.0 + (pf * 0.35).sin() * 5.0;
            let ca = [
                r * (pf * 0.7).cos(),
                r * (pf * 0.7).sin(),
                pf * 1.9 + (pf * 0.2).cos() * 4.0,
            ];
            coords.extend_from_slice(&[ca[0] - 1.0, ca[1] - 0.5, ca[2] - 0.8]);
            coords.extend_from_slice(&ca);
            coords.extend_from_slice(&[ca[0] + 1.0, ca[1] + 0.4, ca[2] + 0.8]);
            coords.extend_from_slice(&[ca[0] + 1.7, ca[1] - 0.3, ca[2] + 1.0]);
            dssp_3di.push(pack_dssp_3di_u8(1, u8::try_from(pos % 20).unwrap()));
            wt_aa.push(u8::try_from(pos % 20).unwrap());
        }
        (coords, cmask, dssp_3di, wt_aa)
    }

    #[test]
    fn real_infer_pvvep08_all_three_regimes_optimize_with_exact_parity() {
        let seq_len = 36usize;
        let (coords, cmask, dssp_3di, wt_aa) = make_helical_s3d_fixture(seq_len);
        let has_col = vec![true; seq_len];
        let shell0: Vec<u8> = (0..seq_len * NUM_AA_CHANNELS)
            .map(|i| if i % 20 == (i / 20) % 20 { 180 } else { 4 })
            .collect();

        for hop_rank in [0u32, 4u32] {
            let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
                s3d_k_neighbors: 12,
                evo_k_neighbors: 12,
                evo_hopfield_rank: hop_rank,
                s3d_potts_temp: 1.4974,
                evo_potts_temp: 2.9120,
                seed: 4242 + u64::from(hop_rank),
                ..SyntheticPvvep08Spec::default()
            });
            let view = buf.as_view().expect("valid synthetic PVVEP08");
            let mut scratch = Pvvep07Scratch::new();

            for regime in [
                PvvepModalityRegime::Dual3dMsa,
                PvvepModalityRegime::Struct3dOnly,
                PvvepModalityRegime::MsaOnly,
            ] {
                let input = Pvvep07ProteinInput {
                    seq_len,
                    crop_start: 0,
                    orig_len: seq_len,
                    struct_3d: Some(PvvepStruct3dInput {
                        coord_n_ca_c_o: &coords,
                        coord_mask: &cmask,
                        dssp_3di_u8: Some(&dssp_3di),
                        hse_up_down: None,
                        plddt: None,
                        modality: PvvepStructureModality::AlphaFold,
                        resolution_hundredths: 0,
                    }),
                    struct_3d_extra: None,
                    evo_msa: Some(Pvvep07EvoMsaInput {
                        shell_profiles_u8: [Some(&shell0), None, None, None, None],
                        shell_log1p_neff: [4.0, 2.0, 1.0, 0.0, 0.0],
                        tier_neff: 64.0,
                        tier_scalars: None,
                        has_msa_col: &has_col,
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
                    }),
                    regime_override: Some(regime),
                };
                let out = infer_pvvep08(&view, &input, &wt_aa, &mut scratch)
                    .expect("infer_pvvep08 succeeds");

                for strategy in [
                    OptimizeStrategy::BeamSearch {
                        beam_width: nz_usize(12),
                    },
                    OptimizeStrategy::GibbsMcmc {
                        num_chains: nz_usize(3),
                        steps_per_chain: nz_usize(300),
                        temp_start: 1.5,
                        temp_end: 0.05,
                        seed: 12345,
                    },
                    OptimizeStrategy::BeamThenMcmc {
                        beam_width: nz_usize(8),
                        num_chains: nz_usize(2),
                        steps_per_chain: nz_usize(200),
                        temp_start: 1.0,
                        temp_end: 0.05,
                        seed: 54321,
                    },
                ] {
                    let cfg = OptimizeConfig {
                        site_constraints: SiteConstraint::default_for_wt(&wt_aa),
                        budget: MutationBudget::new(nz_u16(1), nz_u16(4)).unwrap(),
                        top_k: nz_usize(5),
                        min_pairwise_hamming: 1,
                        strategy,
                    };
                    let res = optimize_constructs(&out, &wt_aa, &cfg).expect("optimize succeeds");
                    assert!(!res.is_empty());
                    for c in &res {
                        assert_construct_matches_pvvep08(&out, &wt_aa, c);
                    }
                }
            }
        }
    }

    #[test]
    fn fail_closed_validation_rejects_corrupt_weights_and_hopfield() {
        let (base_out, wt_aa) = make_clean_v8_dual(12, 4, 4, 4, 99);
        let base_cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).unwrap(),
            top_k: nz_usize(4),
            min_pairwise_hamming: 0,
            strategy: OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(8),
            },
        };

        let mut o = base_out.clone();
        o.seq_len = 0;
        assert!(matches!(
            optimize_constructs(&o, &[], &base_cfg),
            Err(PvvepOptimizeError::InvalidSeqLen { seq_len: 0, .. })
        ));
        o.seq_len = MAX_VEP_SEQ_LEN + 1;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::InvalidSeqLen { .. })
        ));
        let mut no_tower = base_out.clone();
        no_tower.struct3d = None;
        no_tower.evo = None;
        assert!(matches!(
            optimize_constructs(&no_tower, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::NoActiveTower)
        ));

        let mut bad_w = base_out.clone();
        bad_w.alpha_3d.pop();
        assert!(matches!(
            optimize_constructs(&bad_w, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch {
                field: "alpha_3d",
                ..
            })
        ));
        let mut neg_w = base_out.clone();
        neg_w.beta_evo[2] = -0.1;
        assert!(matches!(
            optimize_constructs(&neg_w, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::InvalidSiteWeight {
                tower: "evo",
                site: 2,
                ..
            })
        ));
        let mut nan_w = base_out.clone();
        nan_w.alpha_3d[1] = f32::NAN;
        assert!(matches!(
            optimize_constructs(&nan_w, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::InvalidSiteWeight {
                tower: "struct3d",
                site: 1,
                ..
            })
        ));

        let mut bad_hop = base_out.clone();
        let hop = bad_hop.evo.as_mut().unwrap().hopfield.as_mut().unwrap();
        hop.rank = MAX_ENSEMBLE_HOPFIELD_RANK + 1;
        assert!(matches!(
            optimize_constructs(&bad_hop, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::HopfieldRankExceedsMax { tower: "evo", .. })
        ));
        let mut bad_hop_w = base_out.clone();
        bad_hop_w
            .evo
            .as_mut()
            .unwrap()
            .hopfield
            .as_mut()
            .unwrap()
            .w
            .pop();
        assert!(matches!(
            optimize_constructs(&bad_hop_w, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::InvalidHopfieldShape {
                tower: "evo",
                field: "w",
                ..
            })
        ));
        let mut nan_hop = base_out;
        nan_hop
            .evo
            .as_mut()
            .unwrap()
            .hopfield
            .as_mut()
            .unwrap()
            .gamma_eff[0] = f32::INFINITY;
        assert!(matches!(
            optimize_constructs(&nan_hop, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::NonFiniteHopfield { tower: "evo" })
        ));
    }

    #[test]
    fn fail_closed_validation_rejects_corrupt_potts_and_config() {
        let (base_out, wt_aa) = make_clean_v8_dual(12, 4, 4, 4, 99);
        let base_cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).unwrap(),
            top_k: nz_usize(4),
            min_pairwise_hamming: 0,
            strategy: OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(8),
            },
        };
        let mut bad_h = base_out.clone();
        bad_h.struct3d.as_mut().unwrap().h_i[0][3] = f32::NAN;
        assert!(matches!(
            optimize_constructs(&bad_h, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::NonFiniteField { site: 0, aa: 3 })
        ));
        let mut bad_sym = base_out.clone();
        bad_sym.struct3d.as_mut().unwrap().j_ij[5] += 5.0e-4;
        assert!(matches!(
            optimize_constructs(&bad_sym, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::AsymmetricCoupling { .. })
        ));
        let mut bad_nonrecip = base_out.clone();
        {
            let t = bad_nonrecip.struct3d.as_mut().unwrap();
            t.graph.rev_edge_slot[0] = -1;
            t.j_ij[0] = 0.25;
        }
        assert!(matches!(
            optimize_constructs(&bad_nonrecip, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::NonZeroNonReciprocalCoupling { .. })
        ));
        let mut wt_noncanon = wt_aa.clone();
        wt_noncanon[3] = 20;
        assert!(matches!(
            optimize_constructs(&base_out, &wt_noncanon, &base_cfg),
            Err(PvvepOptimizeError::NonCanonicalMutableSite { site: 3, wt_aa: 20 })
        ));
        let mut bad_temp = base_cfg;
        bad_temp.strategy = OptimizeStrategy::GibbsMcmc {
            num_chains: nz_usize(1),
            steps_per_chain: nz_usize(10),
            temp_start: 0.5,
            temp_end: 1.0,
            seed: 1,
        };
        assert!(matches!(
            optimize_constructs(&base_out, &wt_aa, &bad_temp),
            Err(PvvepOptimizeError::InvalidTemperatureSchedule { .. })
        ));
    }

    #[test]
    fn multi_member_hopfield_rank_above_64_accepted_and_exact() {
        // 5-member ensemble with per-member rank 16 -> concatenated rank = 80 (> 64, <= 320).
        let (out, wt_aa) = make_clean_v8_dual(10, 4, 4, 80, 0xCAFE_8080);
        let cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).unwrap(),
            top_k: nz_usize(4),
            min_pairwise_hamming: 1,
            strategy: OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(8),
                num_chains: nz_usize(2),
                steps_per_chain: nz_usize(150),
                temp_start: 1.0,
                temp_end: 0.05,
                seed: 8080,
            },
        };
        let res = optimize_constructs(&out, &wt_aa, &cfg).expect("rank=80 succeeds");
        assert!(!res.is_empty());
        for c in &res {
            assert_construct_matches_pvvep08(&out, &wt_aa, c);
        }
    }

    #[test]
    fn locked_non_canonical_wt_matches_pvvep08_exactly() {
        let (out, mut wt_aa) = make_clean_v8_dual(14, 4, 4, 4, 31415);
        wt_aa[2] = 20;
        wt_aa[9] = 25;
        let cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).unwrap(),
            top_k: nz_usize(5),
            min_pairwise_hamming: 1,
            strategy: OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(12),
                num_chains: nz_usize(2),
                steps_per_chain: nz_usize(250),
                temp_start: 1.5,
                temp_end: 0.05,
                seed: 77,
            },
        };
        let res = optimize_constructs(&out, &wt_aa, &cfg).expect("non-canonical locked succeeds");
        assert!(!res.is_empty());
        for c in &res {
            assert!(c.mutations.iter().all(|m| m.pos != 2 && m.pos != 9));
            assert_construct_matches_pvvep08(&out, &wt_aa, c);
        }
    }

    #[test]
    fn epistatic_synergy_rescue_found_by_both_beam_and_mcmc() {
        let (mut out, wt_aa) = make_clean_v8_3d_only(12, 4, 777);
        {
            let t = out.struct3d.as_mut().unwrap();
            for row in &mut t.h_i {
                row.fill(0.0_f32);
            }
            for (i, &w) in wt_aa.iter().enumerate() {
                for (a, slot) in t.h_i[i].iter_mut().enumerate() {
                    if a != usize::from(w) {
                        *slot = -1.5;
                    }
                }
            }
            t.j_ij.fill(0.0_f32);
            let u = 3usize;
            let v = 4usize;
            let slot_uv = (0..t.k_neighbors)
                .find(|&s| {
                    t.graph.edge_mask[u * t.k_neighbors + s]
                        && t.graph.nbr_idx[u * t.k_neighbors + s] as usize == v
                })
                .expect("edge u->v exists");
            let slot_vu =
                usize::try_from(t.graph.rev_edge_slot[u * t.k_neighbors + slot_uv]).unwrap();
            let e_uv = u * t.k_neighbors + slot_uv;
            let e_vu = v * t.k_neighbors + slot_vu;
            let a_star = (wt_aa[u] + 5) % 20;
            let b_star = (wt_aa[v] + 7) % 20;
            t.j_ij[e_uv * 400 + usize::from(a_star) * 20 + usize::from(b_star)] = 12.0;
            t.j_ij[e_vu * 400 + usize::from(b_star) * 20 + usize::from(a_star)] = 12.0;
        }
        out.cached_wt_aa.clear();

        let a_star = (wt_aa[3] + 5) % 20;
        let b_star = (wt_aa[4] + 7) % 20;
        for strategy in [
            OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(4),
            },
            OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(4),
                steps_per_chain: nz_usize(1500),
                temp_start: 2.0,
                temp_end: 0.05,
                seed: 2026,
            },
        ] {
            let cfg = OptimizeConfig {
                site_constraints: SiteConstraint::default_for_wt(&wt_aa),
                budget: MutationBudget::exact(nz_u16(2)),
                top_k: nz_usize(3),
                min_pairwise_hamming: 0,
                strategy,
            };
            let res = optimize_constructs(&out, &wt_aa, &cfg).expect("synergy optimize succeeds");
            let top = &res[0];
            assert_eq!(top.mutations.len(), 2);
            assert_eq!((top.mutations[0].pos, top.mutations[0].mut_aa), (3, a_star));
            assert_eq!((top.mutations[1].pos, top.mutations[1].mut_aa), (4, b_star));
            assert!(top.additive_delta_e < 0.0);
            assert!(top.epistatic_delta_e > 5.0);
            assert!(top.total_delta_e > 4.0);
            assert_construct_matches_pvvep08(&out, &wt_aa, top);
        }
    }

    #[test]
    fn determinism_diversity_and_zero_neighbor_edge_cases() {
        let (out, wt_aa) = make_clean_v8_dual(24, 6, 6, 4, 5555);
        let cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(2), nz_u16(4)).unwrap(),
            top_k: nz_usize(6),
            min_pairwise_hamming: 2,
            strategy: OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(12),
                num_chains: nz_usize(3),
                steps_per_chain: nz_usize(250),
                temp_start: 1.5,
                temp_end: 0.05,
                seed: 987_654,
            },
        };
        let run_a = optimize_constructs(&out, &wt_aa, &cfg).expect("run A succeeds");
        let run_b = optimize_constructs(&out, &wt_aa, &cfg).expect("run B succeeds");
        assert_eq!(run_a, run_b);
        for i in 0..run_a.len() {
            assert_construct_matches_pvvep08(&out, &wt_aa, &run_a[i]);
            for j in (i + 1)..run_a.len() {
                assert!(pairwise_hamming(&run_a[i].mutations, &run_a[j].mutations) >= 2);
            }
        }

        // k = 0 Evo-only with zero edges
        let (evo_k0, wt_k0) = make_clean_tower(10, 0, 0, 101);
        let out_k0 = build_v8_fused_from_towers(
            None,
            Some(evo_k0),
            &wt_k0,
            FusedFixtureSpec {
                s3d_temp: 1.0,
                evo_temp: 2.9120,
                alpha_3d: vec![0.0_f32; 10],
                beta_evo: vec![1.0_f32; 10],
            },
        );
        let cfg_k0 = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_k0),
            budget: MutationBudget::new(nz_u16(1), nz_u16(2)).unwrap(),
            top_k: nz_usize(4),
            min_pairwise_hamming: 1,
            strategy: OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(8),
                num_chains: nz_usize(2),
                steps_per_chain: nz_usize(100),
                temp_start: 1.0,
                temp_end: 0.1,
                seed: 7,
            },
        };
        let res_k0 = optimize_constructs(&out_k0, &wt_k0, &cfg_k0).expect("k=0 succeeds");
        assert!(!res_k0.is_empty());
        for c in &res_k0 {
            assert_eq!(c.epistatic_delta_e, 0.0);
            assert_construct_matches_pvvep08(&out_k0, &wt_k0, c);
        }
    }

    #[test]
    fn throughput_l400_k32_50k_mcmc_steps_within_budget() {
        let (out, wt_aa) = make_clean_v8_3d_only(400, 32, 0xABCD_EF01);
        let cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(1), nz_u16(5)).unwrap(),
            top_k: nz_usize(8),
            min_pairwise_hamming: 2,
            strategy: OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(1),
                steps_per_chain: nz_usize(50_000),
                temp_start: 2.0,
                temp_end: 0.05,
                seed: 1337,
            },
        };
        let start = Instant::now();
        let res = optimize_constructs(&out, &wt_aa, &cfg).expect("L=400 50k MCMC succeeds");
        let elapsed_ms = start.elapsed().as_millis();
        assert!(!res.is_empty());
        for c in &res {
            assert_construct_matches_pvvep08(&out, &wt_aa, c);
        }
        assert!(
            elapsed_ms < 15_000,
            "L=400 50k MCMC steps took {elapsed_ms} ms"
        );
    }

    fn build_non_csr_hopfield_4site_fixture() -> (Pvvep08FusedOutput, Vec<u8>) {
        let (mut s3d, wt_aa) = make_clean_tower(4, 1, 0, 0xD815_5A77);
        s3d.graph.edge_mask.fill(false);
        s3d.graph.rev_edge_slot.fill(-1);
        s3d.j_ij.fill(0.0_f32);
        s3d.graph.nbr_idx[0] = 1;
        s3d.graph.edge_mask[0] = true;
        s3d.graph.rev_edge_slot[0] = 0;
        s3d.graph.nbr_idx[1] = 0;
        s3d.graph.edge_mask[1] = true;
        s3d.graph.rev_edge_slot[1] = 0;
        for a in 0..NUM_AA_CHANNELS {
            for b in 0..NUM_AA_CHANNELS {
                let v = if (a + b) % 3 == 0 {
                    0.35_f32
                } else {
                    -0.15_f32
                };
                s3d.j_ij[a * 20 + b] = v;
                s3d.j_ij[400 + b * 20 + a] = v;
            }
        }
        let (mut evo, _) = make_clean_tower(4, 0, 4, 0x9988_7766);
        evo.hopfield.as_mut().unwrap().gamma_eff.fill(2.5);
        let out = build_v8_fused_from_towers(
            Some(s3d),
            Some(evo),
            &wt_aa,
            FusedFixtureSpec {
                s3d_temp: 1.3,
                evo_temp: 2.1,
                alpha_3d: vec![0.6, 0.7, 0.5, 0.8],
                beta_evo: vec![0.4, 0.3, 0.5, 0.2],
            },
        );
        (out, wt_aa)
    }

    fn exact_4site_boltzmann(
        out: &Pvvep08FusedOutput,
        prob: &OptimizeProblem<'_>,
        wt_aa: &[u8],
        allowed_aas: &[[u8; 3]],
        inv_temp: f64,
    ) -> ([f64; 81], [f64; 4], [bool; 81]) {
        let mut exact_w = [0.0_f64; 81];
        let mut feasible = [false; 81];
        let mut z_tot = 0.0_f64;
        let mut muts_buf = Vec::with_capacity(4);
        for code in 0..81usize {
            let digits = [code % 3, (code / 3) % 3, (code / 9) % 3, (code / 27) % 3];
            muts_buf.clear();
            for (site, &d) in digits.iter().enumerate() {
                if d != 0 {
                    muts_buf.push((u16::try_from(site).unwrap(), allowed_aas[site][d]));
                }
            }
            if (1..=3).contains(&muts_buf.len()) {
                let (_, _, de) = prob.csr.score_construct_exact(prob.wt_aa, &muts_buf);
                let ref_pairs: Vec<(usize, u8)> =
                    muts_buf.iter().map(|&(p, a)| (usize::from(p), a)).collect();
                let ref_de = out.score_multi_mutant_nats(wt_aa, &ref_pairs);
                assert!((de - ref_de).abs() < 1e-11);
                let w = (de * inv_temp).exp();
                exact_w[code] = w;
                feasible[code] = true;
                z_tot += w;
            }
        }
        let mut exact_p = [0.0_f64; 81];
        let mut exact_shell = [0.0_f64; 4];
        for code in 0..81usize {
            if feasible[code] {
                let p = exact_w[code] / z_tot;
                exact_p[code] = p;
                let h = [code % 3, (code / 3) % 3, (code / 9) % 3, (code / 27) % 3]
                    .iter()
                    .filter(|&&d| d != 0)
                    .count();
                exact_shell[h] += p;
            }
        }
        (exact_p, exact_shell, feasible)
    }

    /// Exact `INV-W1-MCMC-DB-1` constant-T Boltzmann stationary-distribution and zero-drift
    /// verification on a dual-tower + active-Hopfield (`rank = 4`) Hamiltonian where ONLY `(0, 1)`
    /// has a local CSR edge so `(0, 2)`, `(0, 3)`, `(1, 2)`, `(1, 3)`, `(2, 3)` are pure non-CSR
    /// Hopfield-coupled site pairs exercised by `step_coupled_pair_swap` and `eval_pair_partition`.
    #[test]
    fn variable_hamming_constant_temp_mcmc_matches_exact_boltzmann_with_non_csr_hopfield_pairs() {
        let (out, wt_aa) = build_non_csr_hopfield_4site_fixture();
        let mut site_constraints = Vec::with_capacity(4);
        let mut allowed_aas: Vec<[u8; 3]> = Vec::with_capacity(4);
        for &w in &wt_aa {
            let a1 = (w + 1) % 20;
            let a2 = (w + 2) % 20;
            allowed_aas.push([w, a1, a2]);
            site_constraints.push(SiteConstraint::from_aas(&[w, a1, a2]).expect("3 AAs"));
        }
        let cfg = OptimizeConfig {
            site_constraints,
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).expect("1..=3"),
            top_k: nz_usize(4),
            min_pairwise_hamming: 0,
            strategy: OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(1),
                steps_per_chain: nz_usize(100),
                temp_start: 1.5,
                temp_end: 1.5,
                seed: 2026,
            },
        };
        let prob = validate_and_prepare_problem(&out, &wt_aa, &cfg).expect("valid problem");
        assert_eq!(prob.opt_edges.len(), 1, "only edge (0, 1) is in CSR");
        assert!(prob.csr.has_hopfield_coupling(2, 3));

        let inv_temp = 1.0_f64 / 1.5_f64;
        let (exact_p, exact_shell, feasible) =
            exact_4site_boltzmann(&out, &prob, &wt_aa, &allowed_aas, inv_temp);

        let mut ws = McmcWorkspace::new(&prob);
        let mut rng = Xoshiro256StarStar::from_seed(0xA11C_E001);
        ws.init_chain(&prob, 0, None, &mut rng);

        for _ in 0..10_000usize {
            ws.mcmc_step(&prob, inv_temp, &mut rng);
        }
        let n_samples = 300_000usize;
        let mut counts = [0u64; 81];
        let mut shell_counts = [0u64; 4];
        let mut muts_buf = Vec::with_capacity(4);
        for step in 0..n_samples {
            ws.mcmc_step(&prob, inv_temp, &mut rng);
            let mut code = 0usize;
            let mut mul = 1usize;
            for site in 0..4 {
                let d = allowed_aas[site]
                    .iter()
                    .position(|&x| x == ws.seq[site])
                    .expect("allowed aa");
                code += d * mul;
                mul *= 3;
            }
            assert!(feasible[code], "MCMC left feasible Hamming shell");
            counts[code] += 1;
            shell_counts[ws.mut_sites.len()] += 1;
            if step % 10_000 == 0 {
                ws.snapshot_sorted_mutations(&mut muts_buf);
                let (_, _, exact_de) = prob.csr.score_construct_exact(prob.wt_aa, &muts_buf);
                assert!(
                    (ws.current_delta_e - exact_de).abs() < 1e-9,
                    "running current_delta_e drifted ({} vs {exact_de}) at step {step}",
                    ws.current_delta_e
                );
            }
        }

        let n_f = n_samples as f64;
        for h in 1..=3 {
            let emp = (shell_counts[h] as f64) / n_f;
            let err = (emp - exact_shell[h]).abs();
            assert!(
                err < 0.015,
                "Hamming shell h={h} stationary drift too large: emp={emp:.5} vs exact={:.5} (err={err:.5})",
                exact_shell[h]
            );
        }
        let tvd: f64 = 0.5
            * (0..81)
                .map(|c| ((counts[c] as f64) / n_f - exact_p[c]).abs())
                .sum::<f64>();
        assert!(
            tvd < 0.03,
            "variable-Hamming constant-T MCMC TVD with non-CSR Hopfield pairs too large: tvd={tvd:.5}"
        );
    }
}
