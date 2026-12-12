//! Pure-Safe-Rust Potts-Guided Construct Optimizer (`pvault_core::biophysics::pvvep::optimize`).
//!
//! Operates directly on a validated [`PvvepPottsOutput`] (`h_i`, `J_ij`, `graph`) with zero
//! duplication of `[f32; 400]` coupling slabs, `#![forbid(unsafe_code)]`, deterministic built-in
//! `SplitMix64`/`Xoshiro256**` PRNG, and exact Hamiltonian parity with
//! [`super::kernel::score_multi_mutant_delta_e`].
//!
//! Supports:
//! - Order-canonical bounded [`OptimizeStrategy::BeamSearch`] with direct CSR epistatic-pair lookahead
//! - Budget-preserving [`OptimizeStrategy::GibbsMcmc`] annealing with 2-site support swaps and
//!   coupled-edge block updates
//! - Hybrid [`OptimizeStrategy::BeamThenMcmc`] refinement
//! - Per-site canonical AA bitmask constraints (including forced-mutation sites and locked
//!   non-canonical wild-type residues) and greedy pairwise Hamming diversity selection.

use core::cmp::Ordering;
use core::fmt;
use core::num::{NonZeroU16, NonZeroUsize};
use std::collections::{BinaryHeap, HashSet};

use serde::{Deserialize, Serialize};

use super::kernel::PvvepPottsOutput;
use super::types::{MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS};

/// Bitmask covering all 20 canonical amino-acid channels (`0..20`).
pub const CANONICAL_AA_MASK: u32 = (1u32 << NUM_AA_CHANNELS) - 1;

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

/// Proposed multi-mutant construct with exact additive + epistatic Potts $\Delta E$ decomposition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizedConstruct {
    /// Canonical mutation list strictly sorted by `pos` ascending.
    pub mutations: Vec<SiteMutation>,
    /// Exact total Potts $\Delta E = E(x) - E(x_{\text{wt}})$ (`additive_delta_e + epistatic_delta_e`).
    pub total_delta_e: f64,
    /// Sum of single-mutant Potts $\Delta E$ terms.
    pub additive_delta_e: f64,
    /// Exact pairwise epistatic correction (`total_delta_e - additive_delta_e`).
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
    ShapeMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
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
            Self::ShapeMismatch {
                field,
                actual,
                expected,
            } => write!(
                f,
                "shape mismatch for {field}: actual {actual}, expected {expected}"
            ),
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

/// Compact zero-copy read-only undirected CSR indexing directly into `PvvepPottsOutput::j_ij`.
struct PottsCsr<'a> {
    seq_len: usize,
    j_ij: &'a [f32],
    nbr_offsets: Vec<u32>,
    nbr_sites: Vec<u16>,
    nbr_j_slot: Vec<u32>,
    /// Precomputed WT single-mutant $\Delta E[i][a]$ in `f64` for every site (`0.0` on non-canonical sites).
    single_de: Vec<[f64; NUM_AA_CHANNELS]>,
}

impl PottsCsr<'_> {
    #[inline]
    fn row_range(&self, site: usize) -> core::ops::Range<usize> {
        let start = self.nbr_offsets[site] as usize;
        let end = self.nbr_offsets[site + 1] as usize;
        start..end
    }

    /// Finds the direct CSR edge `j_slot` from `site_a` to `site_b`, if present.
    #[inline]
    fn find_edge_slot(&self, site_a: usize, site_b: u16) -> Option<u32> {
        let range = self.row_range(site_a);
        for idx in range {
            if self.nbr_sites[idx] == site_b {
                return Some(self.nbr_j_slot[idx]);
            }
        }
        None
    }

    /// Computes exact single-site energy change for flipping `site` from `from_aa` to `to_aa` in $O(\text{deg}(i))$.
    #[inline]
    fn delta_single_flip(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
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
        let range = self.row_range(site);
        for idx in range {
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
            delta += j_to - j_from;
        }
        delta
    }

    /// Fills `out[c] = \Delta E(x_i: \text{wt}_i \to c \mid x_{-i})` for all canonical AAs `c`
    /// permitted by `mask` in $O(\text{deg}(i))$ with zero heap allocations.
    #[inline]
    fn fill_site_deltas_from_wt(
        &self,
        wt_aa: &[u8],
        seq: &[u8],
        site: usize,
        mask: u32,
        out: &mut [f64; NUM_AA_CHANNELS],
    ) {
        let w_i = usize::from(wt_aa[site]);
        let mut bits = mask;
        while bits != 0 {
            let c = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            out[c] = self.single_de[site][c];
        }
        let range = self.row_range(site);
        for idx in range {
            let nbr = usize::from(self.nbr_sites[idx]);
            let x_j = seq[nbr];
            let w_j = wt_aa[nbr];
            if x_j == w_j {
                continue;
            }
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
                out[c] += j_c - wt_shift;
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
        let mut epistatic_twice = 0.0_f64;
        for &(pos_i, m_i_u8) in mutations {
            let i = usize::from(pos_i);
            let w_i = usize::from(wt_aa[i]);
            let m_i = usize::from(m_i_u8);
            let range = self.row_range(i);
            for idx in range {
                let nbr_u16 = self.nbr_sites[idx];
                if let Ok(found_idx) = mutations.binary_search_by_key(&nbr_u16, |&(p, _)| p) {
                    let m_j = usize::from(mutations[found_idx].1);
                    let w_j = usize::from(wt_aa[usize::from(nbr_u16)]);
                    let base = (self.nbr_j_slot[idx] as usize) * 400;
                    let d_ep = f64::from(self.j_ij[base + m_i * 20 + m_j])
                        - f64::from(self.j_ij[base + m_i * 20 + w_j])
                        - f64::from(self.j_ij[base + w_i * 20 + m_j])
                        + f64::from(self.j_ij[base + w_i * 20 + w_j]);
                    epistatic_twice += d_ep;
                }
            }
        }
        let epistatic = 0.5_f64 * epistatic_twice;
        let total = additive + epistatic;
        (additive, epistatic, total)
    }
}

/// Validated optimization problem context shared across search strategies.
struct OptimizeProblem<'a> {
    csr: PottsCsr<'a>,
    wt_aa: &'a [u8],
    allowed_mask: Vec<u32>,
    alt_mask: Vec<u32>,
    is_forced: Vec<bool>,
    forced_sites: Vec<u16>,
    optional_sites: Vec<u16>,
    /// Undirected CSR edges `(u < v, j_slot_u_to_v)` where both endpoints are optional mutable sites.
    opt_edges: Vec<(u16, u16, u32)>,
    min_mut: usize,
    max_mut: usize,
}

fn validate_output_shapes_and_fields(
    output: &PvvepPottsOutput,
    wt_aa: &[u8],
) -> Result<(usize, usize), PvvepOptimizeError> {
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
    if output.h_i.len() != seq_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "h_i",
            actual: output.h_i.len().saturating_mul(NUM_AA_CHANNELS),
            expected: seq_len.saturating_mul(NUM_AA_CHANNELS),
        });
    }
    let k = output.k_neighbors;
    if output.graph.seq_len != seq_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.seq_len",
            actual: output.graph.seq_len,
            expected: seq_len,
        });
    }
    if output.graph.k_neighbors != k {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.k_neighbors",
            actual: output.graph.k_neighbors,
            expected: k,
        });
    }
    let total_edges = seq_len
        .checked_mul(k)
        .ok_or(PvvepOptimizeError::ShapeMismatch {
            field: "graph.nbr_idx",
            actual: output.graph.nbr_idx.len(),
            expected: usize::MAX,
        })?;
    let expected_j_len = total_edges
        .checked_mul(400)
        .ok_or(PvvepOptimizeError::ShapeMismatch {
            field: "j_ij",
            actual: output.j_ij.len(),
            expected: usize::MAX,
        })?;
    if output.j_ij.len() != expected_j_len {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "j_ij",
            actual: output.j_ij.len(),
            expected: expected_j_len,
        });
    }
    if output.graph.nbr_idx.len() != total_edges {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.nbr_idx",
            actual: output.graph.nbr_idx.len(),
            expected: total_edges,
        });
    }
    if output.graph.edge_mask.len() != total_edges {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.edge_mask",
            actual: output.graph.edge_mask.len(),
            expected: total_edges,
        });
    }
    if output.graph.rev_edge_slot.len() != total_edges {
        return Err(PvvepOptimizeError::ShapeMismatch {
            field: "graph.rev_edge_slot",
            actual: output.graph.rev_edge_slot.len(),
            expected: total_edges,
        });
    }
    for (site, row) in output.h_i.iter().enumerate() {
        for (aa, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(PvvepOptimizeError::NonFiniteField {
                    site,
                    aa: u8::try_from(aa).unwrap_or(0),
                });
            }
        }
    }
    Ok((seq_len, k))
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

fn compute_wt_single_delta_e(
    output: &PvvepPottsOutput,
    wt_aa: &[u8],
    nbr_offsets: &[u32],
    nbr_sites: &[u16],
    nbr_j_slot: &[u32],
) -> Vec<[f64; NUM_AA_CHANNELS]> {
    let seq_len = output.seq_len;
    let mut single_de = vec![[0.0_f64; NUM_AA_CHANNELS]; seq_len];
    for i in 0..seq_len {
        let wt_i = usize::from(wt_aa[i]);
        if wt_i >= NUM_AA_CHANNELS {
            continue;
        }
        let mut cond = [0.0_f64; NUM_AA_CHANNELS];
        for a in 0..NUM_AA_CHANNELS {
            cond[a] = f64::from(output.h_i[i][a]);
        }
        let start = nbr_offsets[i] as usize;
        let end = nbr_offsets[i + 1] as usize;
        for idx in start..end {
            let nbr = usize::from(nbr_sites[idx]);
            let wj = usize::from(wt_aa[nbr]);
            let base = (nbr_j_slot[idx] as usize) * 400;
            for (a, dst) in cond.iter_mut().enumerate() {
                *dst += f64::from(output.j_ij[base + a * 20 + wj]);
            }
        }
        let wt_val = cond[wt_i];
        for a in 0..NUM_AA_CHANNELS {
            single_de[i][a] = cond[a] - wt_val;
        }
    }
    single_de
}

fn validate_and_build_csr<'a>(
    output: &'a PvvepPottsOutput,
    wt_aa: &[u8],
) -> Result<PottsCsr<'a>, PvvepOptimizeError> {
    let (seq_len, k) = validate_output_shapes_and_fields(output, wt_aa)?;
    let graph = &output.graph;

    let mut seen_row = vec![u32::MAX; seq_len];
    let mut nbr_offsets = Vec::with_capacity(seq_len + 1);
    let mut nbr_sites = Vec::with_capacity(seq_len.saturating_mul(k.min(32)));
    let mut nbr_j_slot = Vec::with_capacity(seq_len.saturating_mul(k.min(32)));

    for i in 0..seq_len {
        nbr_offsets.push(u32::try_from(nbr_sites.len()).unwrap_or(u32::MAX));
        let row_stamp = u32::try_from(i).unwrap_or(u32::MAX);
        let wt_i_canon = usize::from(wt_aa[i]) < NUM_AA_CHANNELS;
        let row_e = i * k;
        for s in 0..k {
            let e = row_e + s;
            if !graph.edge_mask[e] {
                continue;
            }
            let nbr = graph.nbr_idx[e] as usize;
            if nbr >= seq_len {
                return Err(PvvepOptimizeError::EdgeOutOfBounds {
                    site: i,
                    slot: s,
                    nbr,
                    seq_len,
                });
            }
            if nbr == i {
                return Err(PvvepOptimizeError::SelfLoopEdge { site: i, slot: s });
            }
            if seen_row[nbr] == row_stamp {
                return Err(PvvepOptimizeError::DuplicateNeighbor {
                    site: i,
                    slot: s,
                    nbr,
                });
            }
            seen_row[nbr] = row_stamp;

            let rev = graph.rev_edge_slot[e];
            if rev < 0 {
                // Active non-reciprocal k-NN edges are valid iff their 400-element coupling slab is identically zero.
                let j_block = &output.j_ij[e * 400..(e + 1) * 400];
                for &v in j_block {
                    if !v.is_finite() {
                        return Err(PvvepOptimizeError::NonFiniteCoupling { site: i, slot: s });
                    }
                    if v != 0.0_f32 {
                        return Err(PvvepOptimizeError::NonZeroNonReciprocalCoupling {
                            site: i,
                            slot: s,
                            nbr,
                        });
                    }
                }
                continue;
            }

            let rev_slot = usize::try_from(rev).unwrap_or(usize::MAX);
            if rev_slot >= k {
                return Err(PvvepOptimizeError::InvalidReciprocalEdge {
                    site: i,
                    slot: s,
                    nbr,
                    rev_slot,
                });
            }
            let rev_e = nbr * k + rev_slot;
            if !graph.edge_mask[rev_e]
                || (graph.nbr_idx[rev_e] as usize) != i
                || usize::try_from(graph.rev_edge_slot[rev_e]).ok() != Some(s)
            {
                return Err(PvvepOptimizeError::InvalidReciprocalEdge {
                    site: i,
                    slot: s,
                    nbr,
                    rev_slot,
                });
            }
            if i < nbr {
                validate_reciprocal_pair_symmetry(&output.j_ij, i, s, nbr, rev_slot, e, rev_e)?;
            }
            // Exclude edges incident to locked non-canonical WT sites to match kernel.rs exactly.
            if wt_i_canon && usize::from(wt_aa[nbr]) < NUM_AA_CHANNELS {
                nbr_sites.push(u16::try_from(nbr).unwrap_or(u16::MAX));
                nbr_j_slot.push(u32::try_from(e).unwrap_or(u32::MAX));
            }
        }
    }
    nbr_offsets.push(u32::try_from(nbr_sites.len()).unwrap_or(u32::MAX));

    let single_de = compute_wt_single_delta_e(output, wt_aa, &nbr_offsets, &nbr_sites, &nbr_j_slot);
    Ok(PottsCsr {
        seq_len,
        j_ij: &output.j_ij,
        nbr_offsets,
        nbr_sites,
        nbr_j_slot,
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
    csr: &PottsCsr<'_>,
    optional_sites: &[u16],
    is_optional: &[bool],
) -> Vec<(u16, u16, u32)> {
    let mut opt_edges = Vec::new();
    for &u_u16 in optional_sites {
        let u = usize::from(u_u16);
        for idx in csr.row_range(u) {
            let v_u16 = csr.nbr_sites[idx];
            if u_u16 < v_u16 && is_optional[usize::from(v_u16)] {
                opt_edges.push((u_u16, v_u16, csr.nbr_j_slot[idx]));
            }
        }
    }
    opt_edges
}

fn validate_and_prepare_problem<'a>(
    output: &'a PvvepPottsOutput,
    wt_aa: &'a [u8],
    config: &OptimizeConfig,
) -> Result<OptimizeProblem<'a>, PvvepOptimizeError> {
    let csr = validate_and_build_csr(output, wt_aa)?;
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

    for &pos_u16 in &prob.forced_sites {
        let pos = usize::from(pos_u16);
        let mask = prob.alt_mask[pos];
        let mut next_heap: BinaryHeap<WorstFirstBeam> = BinaryHeap::with_capacity(beam_width + 1);
        for parent in &beam {
            for &(p, a) in &parent.mutations {
                seq_scratch[usize::from(p)] = a;
            }
            prob.csr
                .fill_site_deltas_from_wt(prob.wt_aa, seq_scratch, pos, mask, &mut deltas);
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
    let parents_to_scan = base_beam.len().min(4);

    for parent in &base_beam[..parents_to_scan] {
        for &(p, a) in &parent.mutations {
            seq_scratch[usize::from(p)] = a;
        }
        for &(u_u16, v_u16, j_slot) in &prob.opt_edges {
            let u = usize::from(u_u16);
            let v = usize::from(v_u16);
            let v_rank = opt_rank_of_site[v];
            if usize::from(v_rank) >= end_rank_step2 {
                continue;
            }
            let mask_u = prob.alt_mask[u];
            let mask_v = prob.alt_mask[v];
            prob.csr
                .fill_site_deltas_from_wt(prob.wt_aa, seq_scratch, u, mask_u, &mut deltas_u);
            prob.csr
                .fill_site_deltas_from_wt(prob.wt_aa, seq_scratch, v, mask_v, &mut deltas_v);

            let base_j = (j_slot as usize) * 400;
            let wu = usize::from(prob.wt_aa[u]);
            let wv = usize::from(prob.wt_aa[v]);
            let j_ww = f64::from(prob.csr.j_ij[base_j + wu * 20 + wv]);

            let mut best_pair_score = f64::NEG_INFINITY;
            let mut best_a = 0u8;
            let mut best_b = 0u8;
            let mut bu = mask_u;
            while bu != 0 {
                let a = bu.trailing_zeros() as usize;
                bu &= bu - 1;
                let j_aw = f64::from(prob.csr.j_ij[base_j + a * 20 + wv]);
                let du_base = parent.total_delta_e + deltas_u[a] - j_aw + j_ww;
                let mut bv = mask_v;
                while bv != 0 {
                    let b = bv.trailing_zeros() as usize;
                    bv &= bv - 1;
                    let j_ab = f64::from(prob.csr.j_ij[base_j + a * 20 + b]);
                    let j_wb = f64::from(prob.csr.j_ij[base_j + wu * 20 + b]);
                    let score = du_base + deltas_v[b] + j_ab - j_wb;
                    if score > best_pair_score {
                        best_pair_score = score;
                        best_a = u8::try_from(a).unwrap_or(0);
                        best_b = u8::try_from(b).unwrap_or(0);
                    }
                }
            }
            if best_pair_score.is_finite() {
                push_bounded_beam(&mut pair_heap, beam_width, best_pair_score, || {
                    let with_u = insert_mutation_sorted(&parent.mutations, u_u16, best_a);
                    let with_uv = insert_mutation_sorted(&with_u, v_u16, best_b);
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
            for (rank, &pos_u16) in prob.optional_sites[start_rank..end_rank].iter().enumerate() {
                let abs_rank = u16::try_from(start_rank + rank).unwrap_or(u16::MAX);
                let pos = usize::from(pos_u16);
                let mask = prob.alt_mask[pos];
                prob.csr
                    .fill_site_deltas_from_wt(prob.wt_aa, &seq_scratch, pos, mask, &mut deltas);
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
            beam = merged;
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
        prob.csr
            .fill_site_deltas_from_wt(prob.wt_aa, &self.seq, site, mask, &mut self.deltas_a);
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
        prob.csr
            .fill_site_deltas_from_wt(prob.wt_aa, &self.seq, site, mask, &mut self.deltas_a);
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
        prob.csr
            .fill_site_deltas_from_wt(prob.wt_aa, &self.seq, i, mask_i, &mut self.deltas_a);
        prob.csr
            .fill_site_deltas_from_wt(prob.wt_aa, &self.seq, j, mask_j, &mut self.deltas_b);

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
    /// for a coupled pair `(u, v)` on the current state where `seq[u] == wt[u]` and `seq[v] == wt[v]`.
    fn eval_coupled_pair_log_z(
        &mut self,
        prob: &OptimizeProblem<'_>,
        site_u: usize,
        site_v: usize,
        j_slot_uv: u32,
        inv_temp: f64,
        fill_weights: bool,
    ) -> (f64, f64) {
        let mask_u = prob.alt_mask[site_u];
        let mask_v = prob.alt_mask[site_v];
        prob.csr.fill_site_deltas_from_wt(
            prob.wt_aa,
            &self.seq,
            site_u,
            mask_u,
            &mut self.deltas_a,
        );
        prob.csr.fill_site_deltas_from_wt(
            prob.wt_aa,
            &self.seq,
            site_v,
            mask_v,
            &mut self.deltas_b,
        );

        let base_j = (j_slot_uv as usize) * 400;
        let wu = usize::from(prob.wt_aa[site_u]);
        let wv = usize::from(prob.wt_aa[site_v]);
        let j_ww = f64::from(prob.csr.j_ij[base_j + wu * 20 + wv]);

        let mut max_scaled = f64::NEG_INFINITY;
        let mut bu = mask_u;
        while bu != 0 {
            let aa_a = bu.trailing_zeros() as usize;
            bu &= bu - 1;
            let j_aw = f64::from(prob.csr.j_ij[base_j + aa_a * 20 + wv]);
            let base_a = self.deltas_a[aa_a] - j_aw + j_ww;
            let mut bv = mask_v;
            while bv != 0 {
                let aa_b = bv.trailing_zeros() as usize;
                bv &= bv - 1;
                let j_ab = f64::from(prob.csr.j_ij[base_j + aa_a * 20 + aa_b]);
                let j_wb = f64::from(prob.csr.j_ij[base_j + wu * 20 + aa_b]);
                let total_ab = base_a + self.deltas_b[aa_b] + j_ab - j_wb;
                self.joint_scores[aa_a * 20 + aa_b] = total_ab;
                let scaled = total_ab * inv_temp;
                if scaled > max_scaled {
                    max_scaled = scaled;
                }
            }
        }

        let mut sum_w = 0.0_f64;
        let mut bu2 = mask_u;
        while bu2 != 0 {
            let aa_a = bu2.trailing_zeros() as usize;
            bu2 &= bu2 - 1;
            let mut bv2 = mask_v;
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

    /// Move 4a: Exact joint `[20 x 20]` block Gibbs update on two currently mutated CSR neighbors.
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
        let mut chosen_slot = 0u32;
        for idx in prob.csr.row_range(u) {
            let nbr = prob.csr.nbr_sites[idx];
            if self.mut_pos[usize::from(nbr)] != u16::MAX {
                adj_count += 1;
                if rng.gen_range_usize(adj_count) == 0 {
                    chosen_v = nbr;
                    chosen_slot = prob.csr.nbr_j_slot[idx];
                }
            }
        }
        if adj_count == 0 {
            return false;
        }

        let v = usize::from(chosen_v);
        let old_a = self.seq[u];
        let old_b = self.seq[v];
        let wt_u = prob.wt_aa[u];
        let wt_v = prob.wt_aa[v];

        // Compute exact energy change to revert (u, v) to WT via telescoping.
        let d_rev_u = prob
            .csr
            .delta_single_flip(prob.wt_aa, &self.seq, u, old_a, wt_u);
        self.seq[u] = wt_u;
        let d_rev_v = prob
            .csr
            .delta_single_flip(prob.wt_aa, &self.seq, v, old_b, wt_v);
        self.seq[v] = wt_v;

        let (_, sum_w) = self.eval_coupled_pair_log_z(prob, u, v, chosen_slot, inv_temp, true);
        let (new_a, new_b) = self.sample_joint_pair(prob.alt_mask[u], prob.alt_mask[v], sum_w, rng);
        self.seq[u] = new_a;
        self.seq[v] = new_b;
        let new_joint = self.joint_scores[usize::from(new_a) * 20 + usize::from(new_b)];
        self.current_delta_e += d_rev_u + d_rev_v + new_joint;
        true
    }

    /// Evaluates exact `log Z` for a pair `(site_a, site_b)` on the current intermediate state,
    /// factoring as `log Z_a + log Z_b` when uncoupled and populating sampling weights when requested.
    fn eval_pair_partition(
        &mut self,
        prob: &OptimizeProblem<'_>,
        site_a: usize,
        site_b: usize,
        edge_slot: Option<u32>,
        inv_temp: f64,
        fill_weights: bool,
    ) -> (f64, f64, f64, f64) {
        if let Some(slot) = edge_slot {
            let (lz, sw) =
                self.eval_coupled_pair_log_z(prob, site_a, site_b, slot, inv_temp, fill_weights);
            (lz, sw, 0.0, 0.0)
        } else {
            let ma = prob.alt_mask[site_a];
            let mb = prob.alt_mask[site_b];
            prob.csr.fill_site_deltas_from_wt(
                prob.wt_aa,
                &self.seq,
                site_a,
                ma,
                &mut self.deltas_a,
            );
            prob.csr.fill_site_deltas_from_wt(
                prob.wt_aa,
                &self.seq,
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

    /// Proposes a WT pair `(u, v, edge_slot)` from the 50/50 CSR-edge + uniform-WT-pair mixture.
    fn propose_wt_pair(
        &self,
        prob: &OptimizeProblem<'_>,
        rng: &mut Xoshiro256StarStar,
    ) -> Option<(u16, u16, Option<u32>)> {
        let owt = self.opt_wt_sites.len();
        if (rng.next_u64() & 1) == 0 {
            let (eu, ev, slot) = prob.opt_edges[rng.gen_range_usize(prob.opt_edges.len())];
            if self.owt_pos[usize::from(eu)] == u16::MAX
                || self.owt_pos[usize::from(ev)] == u16::MAX
            {
                return None;
            }
            Some((eu, ev, Some(slot)))
        } else {
            let p1 = rng.gen_range_usize(owt);
            let mut p2 = rng.gen_range_usize(owt - 1);
            if p2 >= p1 {
                p2 += 1;
            }
            let su = self.opt_wt_sites[p1];
            let sv = self.opt_wt_sites[p2];
            let slot = prob.csr.find_edge_slot(usize::from(su), sv);
            Some((su, sv, slot))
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
        let Some((u_u16, v_u16, uv_slot)) = self.propose_wt_pair(prob, rng) else {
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
        let i12_slot = prob.csr.find_edge_slot(i1, i2_u16);

        // Enter intermediate state x^{(0)} with i1, i2, u, v all at WT.
        let d_rev_1 = prob
            .csr
            .delta_single_flip(prob.wt_aa, &self.seq, i1, old_a1, wt_i1);
        self.seq[i1] = wt_i1;
        let d_rev_2 = prob
            .csr
            .delta_single_flip(prob.wt_aa, &self.seq, i2, old_a2, wt_i2);
        self.seq[i2] = wt_i2;

        let (log_z_old, _, _, _) =
            self.eval_pair_partition(prob, i1, i2, i12_slot, inv_temp, false);
        let (log_z_new, sum_w_uv, sum_w_u, sum_w_v) =
            self.eval_pair_partition(prob, u, v, uv_slot, inv_temp, true);

        let e_opt = prob.opt_edges.len() as f64;
        let wt_pairs = ((owt * (owt - 1)) / 2) as f64;
        let q_uv = 0.5 / wt_pairs + if uv_slot.is_some() { 0.5 / e_opt } else { 0.0 };
        let q_i12 = 0.5 / wt_pairs + if i12_slot.is_some() { 0.5 / e_opt } else { 0.0 };
        let log_acc = (log_z_new - log_z_old) + (q_i12 / q_uv).ln();

        if log_acc >= 0.0 || rng.next_f64_unit() < log_acc.exp() {
            let (new_a, new_b, delta_uv) = if uv_slot.is_some() {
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
/// `output`'s Potts Hamiltonian (`h_i`, `J_ij`, `graph`) and user per-site constraints.
///
/// Validates all fields of `output`, `wt_aa`, and `config` fail-closed before indexing, executes
/// deterministically (identical inputs produce bit-for-bit identical ranked constructs), and
/// guarantees `additive_delta_e + epistatic_delta_e == total_delta_e` matching
/// [`super::kernel::score_multi_mutant_delta_e`] within `< 1e-4`.
pub fn optimize_constructs(
    output: &PvvepPottsOutput,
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
    use crate::biophysics::pvvep::format::build_synthetic_pvvep_buf;
    use crate::biophysics::pvvep::kernel::{
        PvvepScratch, infer_pvvep, score_multi_mutant_delta_e, score_single_mutant_delta_e,
    };
    use crate::biophysics::pvvep::types::{
        PvvepModalityRegime, PvvepProteinInput, PvvepStruct3dInput, PvvepStructureModality,
        pack_dssp_3di_u8,
    };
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

    /// Builds a clean synthetic `PvvepPottsOutput` with exact reciprocal edges and double-centered
    /// zero-sum `h_i` / `J_ij` on a ring + stride topology.
    fn make_clean_potts_output(
        seq_len: usize,
        k_neighbors: usize,
        seed: u64,
    ) -> (PvvepPottsOutput, Vec<u8>) {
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

        // Build exact symmetric undirected adjacency lists of degree <= k_neighbors.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); seq_len];
        if k_neighbors > 0 {
            let max_offset = (k_neighbors / 2).max(1).min(seq_len.saturating_sub(1));
            for d in 1..=max_offset {
                for i in 0..seq_len {
                    let j = (i + d) % seq_len;
                    if i == j {
                        continue;
                    }
                    if adj[i].len() < k_neighbors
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
        let apc_mi_val = vec![0.0_f32; total_edges];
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
                        let v = next_f32_signed(&mut rng) * 0.25;
                        j_ij[e_fwd * 400 + a * 20 + b] = v;
                        j_ij[e_rev * 400 + b * 20 + a] = v;
                    }
                }
            }
        }

        let out = PvvepPottsOutput {
            seq_len,
            k_neighbors,
            regime: PvvepModalityRegime::Struct3dOnly,
            h_i,
            j_ij,
            indel_logits: vec![[0.0; 2]; seq_len],
            graph: DualGraphTensors {
                seq_len,
                k_neighbors,
                nbr_idx,
                edge_mask,
                has_3d_edge,
                rev_edge_slot,
                apc_mi_val,
            },
        };
        (out, wt_aa)
    }

    fn assert_construct_matches_kernel(
        out: &PvvepPottsOutput,
        wt_aa: &[u8],
        single_de: &[[f32; NUM_AA_CHANNELS]],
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
        let ref_de = score_multi_mutant_delta_e(out, wt_aa, single_de, &pairs);
        assert!(
            (construct.total_delta_e - ref_de).abs() < 1e-5,
            "optimizer total_delta_e ({}) != score_multi_mutant_delta_e ({ref_de}) for {:?}",
            construct.total_delta_e,
            construct.mutations
        );
    }

    #[test]
    fn real_infer_pvvep_output_with_non_reciprocal_edges_optimizes_cleanly() {
        // Real infer_pvvep produces legitimate directed k-NN edges with rev_edge_slot < 0 and j_ij == 0.
        let seq_len = 48usize;
        let mut coords = Vec::with_capacity(seq_len * 12);
        let mut cmask = vec![true; seq_len];
        let mut dssp_3di = Vec::with_capacity(seq_len);
        let mut wt_aa = Vec::with_capacity(seq_len);
        for pos in 0..seq_len {
            let pf = pos as f32;
            // Non-uniform geometry so k-NN graph naturally has asymmetric (rev_edge_slot == -1) edges!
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
        cmask[seq_len - 1] = true;

        let buf = build_synthetic_pvvep_buf(1, 128, 2, 16, 4242);
        let view = buf.as_view().expect("valid synthetic PVVEP01");
        let mut scratch = PvvepScratch::new();
        let input = PvvepProteinInput {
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
            phylo_msa: None,
            regime_override: Some(PvvepModalityRegime::Struct3dOnly),
        };
        let out = infer_pvvep(&view, &input, &mut scratch).expect("infer_pvvep succeeds");
        let non_recip_count = out
            .graph
            .edge_mask
            .iter()
            .zip(&out.graph.rev_edge_slot)
            .filter(|&(&m, &r)| m && r < 0)
            .count();
        assert!(
            non_recip_count > 0,
            "fixture must exercise real rev_edge_slot < 0 directed k-NN edges"
        );

        let single_de = score_single_mutant_delta_e(&out, &wt_aa);
        for strategy in [
            OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(16),
            },
            OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(4),
                steps_per_chain: nz_usize(500),
                temp_start: 1.5,
                temp_end: 0.05,
                seed: 12345,
            },
            OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(12),
                num_chains: nz_usize(4),
                steps_per_chain: nz_usize(400),
                temp_start: 1.0,
                temp_end: 0.05,
                seed: 99999,
            },
        ] {
            let cfg = OptimizeConfig {
                site_constraints: SiteConstraint::default_for_wt(&wt_aa),
                budget: MutationBudget::new(nz_u16(2), nz_u16(4)).unwrap(),
                top_k: nz_usize(8),
                min_pairwise_hamming: 1,
                strategy,
            };
            let res = optimize_constructs(&out, &wt_aa, &cfg).expect("optimize succeeds");
            assert!(!res.is_empty());
            for c in &res {
                assert_construct_matches_kernel(&out, &wt_aa, &single_de, c);
            }
        }
    }

    #[test]
    fn fail_closed_validation_rejects_corrupt_potts_shapes_and_edges() {
        let (base_out, wt_aa) = make_clean_potts_output(12, 4, 77);
        let base_cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).unwrap(),
            top_k: nz_usize(5),
            min_pairwise_hamming: 0,
            strategy: OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(8),
            },
        };

        // 1. Invalid seq_len (0 and > MAX_VEP_SEQ_LEN).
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

        // 2. Shape mismatches: wt_aa, h_i, j_ij, graph.{seq_len,k_neighbors,nbr_idx,edge_mask,rev_edge_slot}.
        assert!(matches!(
            optimize_constructs(&base_out, &wt_aa[..10], &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch { field: "wt_aa", .. })
        ));
        let mut o = base_out.clone();
        o.h_i.pop();
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch { field: "h_i", .. })
        ));
        let mut o = base_out.clone();
        o.j_ij.pop();
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch { field: "j_ij", .. })
        ));
        let mut o = base_out.clone();
        o.graph.seq_len = 11;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch {
                field: "graph.seq_len",
                ..
            })
        ));
        let mut o = base_out.clone();
        o.graph.k_neighbors = 3;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch {
                field: "graph.k_neighbors",
                ..
            })
        ));
        let mut o = base_out.clone();
        o.graph.nbr_idx.pop();
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch {
                field: "graph.nbr_idx",
                ..
            })
        ));
        let mut o = base_out.clone();
        o.graph.edge_mask.pop();
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch {
                field: "graph.edge_mask",
                ..
            })
        ));
        let mut o = base_out.clone();
        o.graph.rev_edge_slot.pop();
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::ShapeMismatch {
                field: "graph.rev_edge_slot",
                ..
            })
        ));
    }

    #[test]
    fn fail_closed_validation_rejects_corrupt_weights_topology_and_constraints() {
        let (base_out, wt_aa) = make_clean_potts_output(12, 4, 77);
        let base_cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).unwrap(),
            top_k: nz_usize(5),
            min_pairwise_hamming: 0,
            strategy: OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(8),
            },
        };

        // Non-finite h_i and j_ij.
        let mut o = base_out.clone();
        o.h_i[3][7] = f32::NAN;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::NonFiniteField { site: 3, aa: 7 })
        ));
        let mut o = base_out.clone();
        o.j_ij[0] = f32::INFINITY;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::NonFiniteCoupling { .. })
        ));

        // OOB edge, self-loop, duplicate neighbor, broken reciprocity involution.
        let mut o = base_out.clone();
        o.graph.nbr_idx[0] = 99;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::EdgeOutOfBounds { .. })
        ));
        let mut o = base_out.clone();
        o.graph.nbr_idx[0] = 0;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::SelfLoopEdge { site: 0, slot: 0 })
        ));
        let mut o = base_out.clone();
        o.graph.nbr_idx[1] = o.graph.nbr_idx[0];
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::DuplicateNeighbor {
                site: 0,
                slot: 1,
                ..
            })
        ));
        let mut o = base_out.clone();
        o.graph.rev_edge_slot[0] = 3;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::InvalidReciprocalEdge { .. })
        ));

        // Non-zero coupling on active non-reciprocal edge (`rev_edge_slot < 0`).
        let mut o = base_out.clone();
        let nbr0 = o.graph.nbr_idx[0] as usize;
        let rev_slot0 = usize::try_from(o.graph.rev_edge_slot[0]).unwrap();
        let rev_e0 = nbr0 * o.k_neighbors + rev_slot0;
        o.graph.rev_edge_slot[0] = -1;
        o.graph.edge_mask[rev_e0] = false;
        o.j_ij[0] = 0.25;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::NonZeroNonReciprocalCoupling {
                site: 0,
                slot: 0,
                ..
            })
        ));
        // Zeroing that non-reciprocal coupling block makes it valid again!
        o.j_ij[0..400].fill(0.0);
        assert!(optimize_constructs(&o, &wt_aa, &base_cfg).is_ok());

        // Asymmetric coupling > 1e-4.
        let mut o = base_out.clone();
        o.j_ij[5] += 5.0e-4;
        assert!(matches!(
            optimize_constructs(&o, &wt_aa, &base_cfg),
            Err(PvvepOptimizeError::AsymmetricCoupling { .. })
        ));
    }

    #[test]
    fn fail_closed_validation_rejects_invalid_constraints_budgets_and_temperatures() {
        let (base_out, wt_aa) = make_clean_potts_output(12, 4, 77);
        let base_cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).unwrap(),
            top_k: nz_usize(5),
            min_pairwise_hamming: 0,
            strategy: OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(8),
            },
        };

        let mut bad_cfg = base_cfg.clone();
        bad_cfg.site_constraints.pop();
        assert!(matches!(
            optimize_constructs(&base_out, &wt_aa, &bad_cfg),
            Err(PvvepOptimizeError::ConstraintLengthMismatch { .. })
        ));

        let mut wt_noncanon = wt_aa.clone();
        wt_noncanon[4] = 20;
        assert!(matches!(
            optimize_constructs(&base_out, &wt_noncanon, &base_cfg),
            Err(PvvepOptimizeError::NonCanonicalMutableSite { site: 4, wt_aa: 20 })
        ));

        let mut bad_cfg = base_cfg.clone();
        bad_cfg.site_constraints[2] = SiteConstraint::AllowedMask(1u32 << 20);
        assert!(matches!(
            optimize_constructs(&base_out, &wt_aa, &bad_cfg),
            Err(PvvepOptimizeError::InvalidAllowedMask { site: 2, .. })
        ));

        let mut bad_cfg = base_cfg.clone();
        bad_cfg.site_constraints[2] = SiteConstraint::AllowedMask(0);
        assert!(matches!(
            optimize_constructs(&base_out, &wt_aa, &bad_cfg),
            Err(PvvepOptimizeError::EmptyAllowedMask { site: 2 })
        ));

        let mut bad_cfg = base_cfg.clone();
        bad_cfg.budget = MutationBudget {
            min_mutations: nz_u16(4),
            max_mutations: nz_u16(2),
        };
        assert!(matches!(
            optimize_constructs(&base_out, &wt_aa, &bad_cfg),
            Err(PvvepOptimizeError::InvalidMutationBudget { .. })
        ));

        let mut bad_cfg = base_cfg.clone();
        bad_cfg.budget = MutationBudget::exact(nz_u16(1));
        bad_cfg.site_constraints[0] = SiteConstraint::from_aa((wt_aa[0] + 1) % 20).unwrap();
        bad_cfg.site_constraints[1] = SiteConstraint::from_aa((wt_aa[1] + 1) % 20).unwrap();
        assert!(matches!(
            optimize_constructs(&base_out, &wt_aa, &bad_cfg),
            Err(PvvepOptimizeError::ForcedMutationsExceedBudget {
                forced: 2,
                max_mutations: 1
            })
        ));

        let mut bad_cfg = base_cfg.clone();
        bad_cfg.site_constraints = vec![SiteConstraint::Locked; 12];
        bad_cfg.site_constraints[0] = SiteConstraint::AnyCanonical;
        bad_cfg.budget = MutationBudget::new(nz_u16(1), nz_u16(2)).unwrap();
        assert!(matches!(
            optimize_constructs(&base_out, &wt_aa, &bad_cfg),
            Err(PvvepOptimizeError::MaxMutationsExceedsMutableSites {
                max_mutations: 2,
                mutable_sites: 1
            })
        ));

        for (ts, te) in [
            (f32::NAN, 0.1),
            (1.0, 0.0),
            (0.5, 1.0),
            (f32::INFINITY, 0.1),
        ] {
            let mut bad_cfg = base_cfg.clone();
            bad_cfg.strategy = OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(1),
                steps_per_chain: nz_usize(10),
                temp_start: ts,
                temp_end: te,
                seed: 1,
            };
            assert!(matches!(
                optimize_constructs(&base_out, &wt_aa, &bad_cfg),
                Err(PvvepOptimizeError::InvalidTemperatureSchedule { .. })
            ));
        }
    }

    #[test]
    fn locked_non_canonical_wt_matches_kernel_exactly() {
        let (out, mut wt_aa) = make_clean_potts_output(18, 6, 31415);
        wt_aa[3] = 20;
        wt_aa[9] = 21;
        wt_aa[15] = 25;
        let single_de = score_single_mutant_delta_e(&out, &wt_aa);

        let cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(2), nz_u16(4)).unwrap(),
            top_k: nz_usize(10),
            min_pairwise_hamming: 1,
            strategy: OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(16),
                num_chains: nz_usize(4),
                steps_per_chain: nz_usize(600),
                temp_start: 1.5,
                temp_end: 0.05,
                seed: 27182,
            },
        };
        let res = optimize_constructs(&out, &wt_aa, &cfg).expect("non-canonical locked succeeds");
        assert!(!res.is_empty());
        for c in &res {
            for m in &c.mutations {
                assert!(!matches!(m.pos, 3 | 9 | 15));
            }
            assert_construct_matches_kernel(&out, &wt_aa, &single_de, c);
        }
    }

    #[test]
    fn exact_parity_across_50_plus_random_mutants_and_all_strategies() {
        let (out, wt_aa) = make_clean_potts_output(32, 8, 9001);
        let single_de = score_single_mutant_delta_e(&out, &wt_aa);
        let prob = validate_and_prepare_problem(
            &out,
            &wt_aa,
            &OptimizeConfig {
                site_constraints: SiteConstraint::default_for_wt(&wt_aa),
                budget: MutationBudget::new(nz_u16(1), nz_u16(6)).unwrap(),
                top_k: nz_usize(10),
                min_pairwise_hamming: 0,
                strategy: OptimizeStrategy::BeamSearch {
                    beam_width: nz_usize(16),
                },
            },
        )
        .expect("problem validates");

        // 1. 64 random multi-mutants (1..=6 mutations) checked against kernel + incremental telescoping.
        let mut rng = Xoshiro256StarStar::from_seed(555_555);
        for case in 0..64usize {
            let n_muts = (case % 6) + 1;
            let mut seq = wt_aa.clone();
            let mut muts: Vec<(u16, u8)> = Vec::new();
            let mut inc_energy = 0.0_f64;
            while muts.len() < n_muts {
                let pos = rng.gen_range_usize(out.seq_len);
                let pos_u16 = u16::try_from(pos).unwrap();
                if muts.iter().any(|&(p, _)| p == pos_u16) {
                    continue;
                }
                let alt = rng.pick_bit(prob.alt_mask[pos]);
                inc_energy += prob.csr.delta_single_flip(&wt_aa, &seq, pos, seq[pos], alt);
                seq[pos] = alt;
                muts.push((pos_u16, alt));
            }
            muts.sort_unstable_by_key(|&(p, _)| p);
            let (add, epi, tot) = prob.csr.score_construct_exact(&wt_aa, &muts);
            let pairs: Vec<(usize, u8)> = muts.iter().map(|&(p, a)| (usize::from(p), a)).collect();
            let ref_de = score_multi_mutant_delta_e(&out, &wt_aa, &single_de, &pairs);
            assert_eq!(add + epi, tot);
            assert!(
                (tot - ref_de).abs() < 1e-5,
                "exact score drift: {tot} vs {ref_de}"
            );
            assert!(
                (inc_energy - ref_de).abs() < 1e-5,
                "incremental flip drift: {inc_energy} vs {ref_de}"
            );
        }

        // 2. All 3 strategies produce constructs matching kernel within < 1e-5.
        for strategy in [
            OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(20),
            },
            OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(6),
                steps_per_chain: nz_usize(600),
                temp_start: 2.0,
                temp_end: 0.05,
                seed: 888,
            },
            OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(12),
                num_chains: nz_usize(4),
                steps_per_chain: nz_usize(400),
                temp_start: 1.0,
                temp_end: 0.05,
                seed: 777,
            },
        ] {
            let cfg = OptimizeConfig {
                site_constraints: SiteConstraint::default_for_wt(&wt_aa),
                budget: MutationBudget::new(nz_u16(2), nz_u16(5)).unwrap(),
                top_k: nz_usize(12),
                min_pairwise_hamming: 1,
                strategy,
            };
            let res = optimize_constructs(&out, &wt_aa, &cfg).expect("strategy succeeds");
            assert_eq!(res.len(), 12);
            for w in res.windows(2) {
                assert!(w[0].total_delta_e >= w[1].total_delta_e);
            }
            for c in &res {
                assert_construct_matches_kernel(&out, &wt_aa, &single_de, c);
            }
        }
    }

    #[test]
    fn epistatic_synergy_rescue_found_by_both_beam_and_mcmc() {
        // Construct a 30-site Potts model where every site has neutral/slightly negative single-mutant
        // energy, sites (5, 7) have individually deleterious mutations (-1.5 each), AND strong
        // reciprocal coupling J_{5,7}(a*, b*) = +8.0 -> net double-mutant delta_e = +5.0!
        let seq_len = 30usize;
        let k_neighbors = 4usize;
        let (mut out, wt_aa) = make_clean_potts_output(seq_len, k_neighbors, 101);
        out.h_i.fill([0.0_f32; NUM_AA_CHANNELS]);
        out.j_ij.fill(0.0_f32);

        let u = 5usize;
        let v = 7usize; // directly connected since k_neighbors=4 includes offset +2
        let a_star = (wt_aa[u] + 3) % 20;
        let b_star = (wt_aa[v] + 7) % 20;

        // Make both individual mutations bad (-1.5) while keeping all other single mutations ~0.0.
        out.h_i[u][usize::from(a_star)] = -1.5;
        out.h_i[v][usize::from(b_star)] = -1.5;

        // Locate reciprocal slots for (u, v).
        let s_uv = (0..k_neighbors)
            .find(|&s| {
                out.graph.edge_mask[u * k_neighbors + s]
                    && out.graph.nbr_idx[u * k_neighbors + s] as usize == v
            })
            .expect("edge (5, 7) exists");
        let s_vu = usize::try_from(out.graph.rev_edge_slot[u * k_neighbors + s_uv]).unwrap();
        let e_uv = u * k_neighbors + s_uv;
        let e_vu = v * k_neighbors + s_vu;
        out.j_ij[e_uv * 400 + usize::from(a_star) * 20 + usize::from(b_star)] = 8.0;
        out.j_ij[e_vu * 400 + usize::from(b_star) * 20 + usize::from(a_star)] = 8.0;

        let single_de = score_single_mutant_delta_e(&out, &wt_aa);
        assert!((single_de[u][usize::from(a_star)] - (-1.5)).abs() < 1e-5);
        assert!((single_de[v][usize::from(b_star)] - (-1.5)).abs() < 1e-5);

        let expected_pair = vec![
            SiteMutation {
                pos: 5,
                wt: wt_aa[u],
                mut_aa: a_star,
            },
            SiteMutation {
                pos: 7,
                wt: wt_aa[v],
                mut_aa: b_star,
            },
        ];

        for strategy in [
            OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(8),
            },
            OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(6),
                steps_per_chain: nz_usize(2000),
                temp_start: 2.5,
                temp_end: 0.05,
                seed: 2026,
            },
            OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(8),
                num_chains: nz_usize(4),
                steps_per_chain: nz_usize(500),
                temp_start: 1.5,
                temp_end: 0.05,
                seed: 2026,
            },
        ] {
            let cfg = OptimizeConfig {
                site_constraints: SiteConstraint::default_for_wt(&wt_aa),
                budget: MutationBudget::exact(nz_u16(2)),
                top_k: nz_usize(5),
                min_pairwise_hamming: 0,
                strategy,
            };
            let res = optimize_constructs(&out, &wt_aa, &cfg).expect("synergy optimize succeeds");
            let best = &res[0];
            assert_eq!(best.mutations, expected_pair, "failed for {strategy:?}");
            assert!((best.additive_delta_e - (-3.0)).abs() < 1e-5);
            assert!((best.epistatic_delta_e - 8.0).abs() < 1e-5);
            assert!((best.total_delta_e - 5.0).abs() < 1e-5);
            assert_construct_matches_kernel(&out, &wt_aa, &single_de, best);
        }
    }

    #[test]
    fn forced_mutation_and_two_site_swap_mobility_escapes_suboptimal_support() {
        // Exact budget min=max=2: site 0 is forced to a specific AA, and site 19 has the single
        // strong optimum (+6.0) among optional sites 1..20. Even at low constant temperature (0.05)
        // where reverting to WT is forbidden (min == max == 2), 2-site support swaps must move the
        // non-forced mutation from its random initial site onto site 19!
        let seq_len = 20usize;
        let (mut out, wt_aa) = make_clean_potts_output(seq_len, 4, 303);
        out.h_i.fill([0.0_f32; NUM_AA_CHANNELS]);
        out.j_ij.fill(0.0_f32);

        let forced_aa = (wt_aa[0] + 2) % 20;
        let opt_aa = (wt_aa[19] + 5) % 20;
        out.h_i[19][usize::from(opt_aa)] = 6.0;

        let mut constraints = SiteConstraint::default_for_wt(&wt_aa);
        constraints[0] = SiteConstraint::from_aa(forced_aa).unwrap();

        let cfg = OptimizeConfig {
            site_constraints: constraints,
            budget: MutationBudget::exact(nz_u16(2)),
            top_k: nz_usize(3),
            min_pairwise_hamming: 0,
            strategy: OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(2),
                steps_per_chain: nz_usize(600),
                temp_start: 0.05,
                temp_end: 0.05,
                seed: 42,
            },
        };
        let res = optimize_constructs(&out, &wt_aa, &cfg).expect("swap mobility succeeds");
        assert_eq!(res[0].mutations.len(), 2);
        assert_eq!(
            res[0].mutations[0],
            SiteMutation {
                pos: 0,
                wt: wt_aa[0],
                mut_aa: forced_aa,
            }
        );
        assert_eq!(
            res[0].mutations[1],
            SiteMutation {
                pos: 19,
                wt: wt_aa[19],
                mut_aa: opt_aa,
            }
        );
        assert!((res[0].total_delta_e - 6.0).abs() < 1e-5);
    }

    #[test]
    fn determinism_and_pairwise_hamming_diversity() {
        let (out, wt_aa) = make_clean_potts_output(36, 8, 707);
        let cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(2), nz_u16(4)).unwrap(),
            top_k: nz_usize(10),
            min_pairwise_hamming: 3,
            strategy: OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(24),
                num_chains: nz_usize(6),
                steps_per_chain: nz_usize(600),
                temp_start: 2.0,
                temp_end: 0.05,
                seed: 1337,
            },
        };
        let run_a = optimize_constructs(&out, &wt_aa, &cfg).expect("run A succeeds");
        let run_b = optimize_constructs(&out, &wt_aa, &cfg).expect("run B succeeds");
        assert_eq!(run_a, run_b, "results must be bit-for-bit deterministic");
        assert!(!run_a.is_empty());

        for i in 0..run_a.len() {
            for j in (i + 1)..run_a.len() {
                let d = pairwise_hamming(&run_a[i].mutations, &run_a[j].mutations);
                assert!(
                    d >= 3,
                    "diversity violated between #{i} and #{j}: hamming={d} < 3"
                );
            }
        }
    }

    #[test]
    fn throughput_l400_k32_50k_mcmc_steps_within_budget() {
        let (out, wt_aa) = make_clean_potts_output(400, 32, 99_999);
        let cfg = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_aa),
            budget: MutationBudget::new(nz_u16(3), nz_u16(6)).unwrap(),
            top_k: nz_usize(10),
            min_pairwise_hamming: 2,
            strategy: OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(5),
                steps_per_chain: nz_usize(10_000),
                temp_start: 2.0,
                temp_end: 0.05,
                seed: 20_261_205,
            },
        };
        let t0 = Instant::now();
        let res = optimize_constructs(&out, &wt_aa, &cfg).expect("L=400 50k MCMC succeeds");
        let elapsed = t0.elapsed();
        assert!(!res.is_empty());
        let single_de = score_single_mutant_delta_e(&out, &wt_aa);
        for c in &res {
            assert_construct_matches_kernel(&out, &wt_aa, &single_de, c);
        }
        eprintln!(
            "[pvvep::optimize bench] L=400 K=32 50,000 MCMC steps: {:.2} ms (best delta_e={:.3}, returned={})",
            elapsed.as_secs_f64() * 1000.0,
            res[0].total_delta_e,
            res.len()
        );
        // Debug profile compiles pvault-core with opt-level=2; allow generous 100 ms wall ceiling.
        assert!(
            elapsed.as_millis() < 100,
            "50k MCMC steps on L=400 K=32 took {:.2} ms (budget < 100 ms)",
            elapsed.as_secs_f64() * 1000.0
        );
    }

    #[test]
    fn edge_cases_zero_neighbors_all_forced_and_saturated_mutable_budget() {
        // 1. k_neighbors == 0 (pure additive Potts model).
        let (out_k0, wt_k0) = make_clean_potts_output(16, 0, 111);
        let single_k0 = score_single_mutant_delta_e(&out_k0, &wt_k0);
        let cfg_k0 = OptimizeConfig {
            site_constraints: SiteConstraint::default_for_wt(&wt_k0),
            budget: MutationBudget::new(nz_u16(1), nz_u16(3)).unwrap(),
            top_k: nz_usize(5),
            min_pairwise_hamming: 1,
            strategy: OptimizeStrategy::BeamThenMcmc {
                beam_width: nz_usize(8),
                num_chains: nz_usize(2),
                steps_per_chain: nz_usize(200),
                temp_start: 1.0,
                temp_end: 0.05,
                seed: 11,
            },
        };
        let res_k0 = optimize_constructs(&out_k0, &wt_k0, &cfg_k0).expect("k=0 succeeds");
        assert!(!res_k0.is_empty());
        for c in &res_k0 {
            assert_eq!(c.epistatic_delta_e, 0.0);
            assert_construct_matches_kernel(&out_k0, &wt_k0, &single_k0, c);
        }

        // 2. All mutations forced (`forced_mut_count == max_mutations == 2`).
        let (out, wt_aa) = make_clean_potts_output(12, 4, 222);
        let single_de = score_single_mutant_delta_e(&out, &wt_aa);
        let mut constraints = vec![SiteConstraint::Locked; 12];
        let mask_0 = CANONICAL_AA_MASK & !(1u32 << wt_aa[0]);
        let mask_1 = CANONICAL_AA_MASK & !(1u32 << wt_aa[1]);
        constraints[0] = SiteConstraint::AllowedMask(mask_0);
        constraints[1] = SiteConstraint::AllowedMask(mask_1);
        for strategy in [
            OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(8),
            },
            OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(3),
                steps_per_chain: nz_usize(300),
                temp_start: 1.5,
                temp_end: 0.05,
                seed: 22,
            },
        ] {
            let cfg = OptimizeConfig {
                site_constraints: constraints.clone(),
                budget: MutationBudget::new(nz_u16(1), nz_u16(2)).unwrap(),
                top_k: nz_usize(4),
                min_pairwise_hamming: 1,
                strategy,
            };
            let res = optimize_constructs(&out, &wt_aa, &cfg).expect("all-forced succeeds");
            assert!(!res.is_empty());
            for c in &res {
                assert_eq!(c.mutations.len(), 2);
                assert_eq!(c.mutations[0].pos, 0);
                assert_eq!(c.mutations[1].pos, 1);
                assert_construct_matches_kernel(&out, &wt_aa, &single_de, c);
            }
        }

        // 3. `max_mutations == mutable_site_count` (all optional sites simultaneously mutated).
        let mut sat_constraints = vec![SiteConstraint::Locked; 12];
        sat_constraints[2] = SiteConstraint::AnyCanonical;
        sat_constraints[5] = SiteConstraint::AnyCanonical;
        sat_constraints[8] = SiteConstraint::AnyCanonical;
        let cfg_sat = OptimizeConfig {
            site_constraints: sat_constraints,
            budget: MutationBudget::new(nz_u16(2), nz_u16(3)).unwrap(),
            top_k: nz_usize(5),
            min_pairwise_hamming: 1,
            strategy: OptimizeStrategy::GibbsMcmc {
                num_chains: nz_usize(3),
                steps_per_chain: nz_usize(300),
                temp_start: 1.5,
                temp_end: 0.05,
                seed: 33,
            },
        };
        let res_sat = optimize_constructs(&out, &wt_aa, &cfg_sat).expect("saturated succeeds");
        assert!(!res_sat.is_empty());
        for c in &res_sat {
            assert_construct_matches_kernel(&out, &wt_aa, &single_de, c);
        }
    }

    #[test]
    fn beam_search_epistatic_pair_seeds_respect_step2_min_mut_reachability() {
        // Exact R1 counterexample: L = 3, all optional, exact(3), beam_width = 1, strong positive
        // coupling on C-terminal edge (1, 2). Without step-2 reachability gating, pair (1, 2)
        // evicts the only completable prefix (0, 1) and returns an empty Vec.
        let (mut out, wt_aa) = make_clean_potts_output(3, 2, 0x0515_CAFE);
        for row in &mut out.h_i {
            row.fill(0.0);
        }
        out.h_i[0].fill(-1.0);
        out.h_i[0][usize::from(wt_aa[0])] = 0.0;
        out.j_ij.fill(0.0);

        let a1 = (usize::from(wt_aa[1]) + 1) % NUM_AA_CHANNELS;
        let a2 = (usize::from(wt_aa[2]) + 1) % NUM_AA_CHANNELS;
        let k = out.k_neighbors;
        let mut set_edge = false;
        for s in 0..k {
            let e_fwd = k + s;
            if out.graph.edge_mask[e_fwd] && out.graph.nbr_idx[e_fwd] == 2 {
                let rev_s = usize::try_from(out.graph.rev_edge_slot[e_fwd]).unwrap();
                let e_rev = 2 * k + rev_s;
                out.j_ij[e_fwd * 400 + a1 * 20 + a2] = 10.0;
                out.j_ij[e_rev * 400 + a2 * 20 + a1] = 10.0;
                set_edge = true;
            }
        }
        assert!(set_edge, "expected reciprocal edge (1, 2)");

        let single_de = score_single_mutant_delta_e(&out, &wt_aa);
        let cfg = OptimizeConfig {
            site_constraints: vec![SiteConstraint::AnyCanonical; 3],
            budget: MutationBudget::exact(nz_u16(3)),
            top_k: nz_usize(1),
            min_pairwise_hamming: 1,
            strategy: OptimizeStrategy::BeamSearch {
                beam_width: nz_usize(1),
            },
        };
        let res = optimize_constructs(&out, &wt_aa, &cfg).expect("satisfiable exact(3) succeeds");
        assert_eq!(res.len(), 1, "must return a valid 3-mutant construct");
        assert_eq!(res[0].mutations.len(), 3);
        assert_construct_matches_kernel(&out, &wt_aa, &single_de, &res[0]);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end exact 64-state Boltzmann enumeration and MCMC stationary distribution check"
    )]
    fn variable_hamming_constant_temp_mcmc_matches_exact_boltzmann_stationary_distribution() {
        // Exact stationary-distribution / detailed-balance verification (`INV-W1-MCMC-DB-1`):
        // L = 4 coupled Potts sites, 2 allowed alt AAs per site (3 states/site incl. WT),
        // variable Hamming budget min_mut = 1 .. max_mut = 3 -> 64 feasible states total.
        // Without the exact variable-Hamming Hastings factor, Hamming shell weights drift by > 0.15;
        // with exact MH Hastings ratios, empirical constant-T sampling matches exact Boltzmann pi(x).
        let (out, wt_aa) = make_clean_potts_output(4, 3, 0xD815_5A77);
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

        let inv_temp = 1.0_f64 / 1.5_f64;
        // Enumerate all 3^4 = 81 assignments and retain the 64 feasible states (1 <= h <= 3).
        let mut exact_w = [0.0_f64; 81];
        let mut feasible = [false; 81];
        let mut z_tot = 0.0_f64;
        let mut muts_buf = Vec::with_capacity(4);
        for code in 0..81usize {
            let d0 = code % 3;
            let d1 = (code / 3) % 3;
            let d2 = (code / 9) % 3;
            let d3 = (code / 27) % 3;
            let digits = [d0, d1, d2, d3];
            muts_buf.clear();
            for (site, &d) in digits.iter().enumerate() {
                if d != 0 {
                    muts_buf.push((u16::try_from(site).unwrap(), allowed_aas[site][d]));
                }
            }
            if (1..=3).contains(&muts_buf.len()) {
                let (_, _, de) = prob.csr.score_construct_exact(prob.wt_aa, &muts_buf);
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

        let mut ws = McmcWorkspace::new(&prob);
        let mut rng = Xoshiro256StarStar::from_seed(0xA11C_E001);
        ws.init_chain(&prob, 0, None, &mut rng);

        let burn_in = 10_000usize;
        let n_samples = 300_000usize;
        for _ in 0..burn_in {
            ws.mcmc_step(&prob, inv_temp, &mut rng);
        }
        let mut counts = [0u64; 81];
        let mut shell_counts = [0u64; 4];
        for _ in 0..n_samples {
            ws.mcmc_step(&prob, inv_temp, &mut rng);
            let mut code = 0usize;
            let mut mul = 1usize;
            for site in 0..4 {
                let aa = ws.seq[site];
                let d = allowed_aas[site]
                    .iter()
                    .position(|&x| x == aa)
                    .expect("allowed aa");
                code += d * mul;
                mul *= 3;
            }
            assert!(feasible[code], "MCMC left feasible Hamming shell");
            counts[code] += 1;
            shell_counts[ws.mut_sites.len()] += 1;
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
            "variable-Hamming constant-T MCMC TVD vs exact Boltzmann too large: tvd={tvd:.5}"
        );
    }
}
