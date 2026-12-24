//! Exact `fp32` 23-State Latent Region Sub-State & Gauge-Invariant 18-State `*_CS` Semi-Markov
//! Linear-Chain CRF Viterbi, Calibrated Forward-Backward Marginals, & Exact Graph-Disjoint
//! 8-Class Sequence Posteriors (`pvault_core::biophysics::pvtopo::crf`,
//! `INV-TOPO-V5-STATE18-CS-DECODE-4`).

use super::format::PvTopoGrammar;
use super::types::{
    CrfState, LATENT23_TO_STATE18, LatentCrfState, MembraneCrossingOrientation,
    PVTOPO_ALL_VALID_CRF_MASK, PVTOPO_MAX_MIN_TM_DURATION_AA, PVTOPO_NUM_CRF_STATES,
    PVTOPO_NUM_CS_STATES, PVTOPO_NUM_LATENT_CRF_STATES, PVTOPO_NUM_STATE18_STATES,
    PVTOPO_VERSION_V5, PvTopoError, PvTopoSortingSignal, PvTopoSpan, STATE18_CS_INDICES,
    STATE18_TO_CANON13, State18, TemperatureTableKind, TopoProteinClass,
};
use crate::simd::blis_gemm::exp_neg_f32;

const S_LATENT: usize = PVTOPO_NUM_LATENT_CRF_STATES;
const S_STATE18: usize = PVTOPO_NUM_STATE18_STATES;
const S_CANON: usize = PVTOPO_NUM_CRF_STATES;
const S_CS: usize = PVTOPO_NUM_CS_STATES;
const NUM_CLASSES: usize = 8;
const ALPHA_IN_TO_OUT: usize = LatentCrfState::AlphaTmInToOut as usize;
const ALPHA_OUT_TO_IN: usize = LatentCrfState::AlphaTmOutToIn as usize;
const BETA_IN_TO_OUT: usize = LatentCrfState::BetaOmpInToOut as usize;
const BETA_OUT_TO_IN: usize = LatentCrfState::BetaOmpOutToIn as usize;
const MAX_D: usize = PVTOPO_MAX_MIN_TM_DURATION_AA as usize;

/// Maximum expanded semi-Markov state count (`23 + 2 * (32 - 1) = 85`).
pub(crate) const MAX_EXP_STATES: usize = S_LATENT + 2 * (MAX_D - 1);
const MAX_CLASS_STATES: usize = MAX_EXP_STATES;
const MAX_EDGES: usize = S_LATENT * S_LATENT + 2 * MAX_D + 64;

const NEG_INF_F32: f32 = -1.0e30_f32;
const EXP_SUM_FLOOR: f32 = 1.0e-38_f32;
const POSTERIOR_LOG_FLOOR_F32: f32 = 1.0e-30_f32;

const fn s18_bit(s: State18) -> u32 {
    1u32 << (s as u32)
}

/// Canonical 18-state semi-Markov legal start mask (`bits 0..12`; `*_CS` forbidden).
const STATE18_LEGAL_START_MASK: u32 = PVTOPO_ALL_VALID_CRF_MASK as u32;
/// Canonical 18-state semi-Markov legal end mask (mature non-sorting states only).
const STATE18_LEGAL_END_MASK: u32 = s18_bit(State18::Inside)
    | s18_bit(State18::Outside)
    | s18_bit(State18::OmpPeriplasm)
    | s18_bit(State18::OmpOutside)
    | s18_bit(State18::AlphaTmInToOut)
    | s18_bit(State18::AlphaTmOutToIn)
    | s18_bit(State18::BetaOmpInToOut)
    | s18_bit(State18::BetaOmpOutToIn);

/// Canonical 18-state semi-Markov transition bitmasks matching `constants.py::STATE18_NEXT_STATE_MASKS`.
const STATE18_NEXT_STATE_MASKS: [u32; S_STATE18] = [
    s18_bit(State18::Inside) | s18_bit(State18::AlphaTmInToOut),
    s18_bit(State18::Outside) | s18_bit(State18::AlphaTmOutToIn),
    s18_bit(State18::OmpPeriplasm) | s18_bit(State18::BetaOmpInToOut),
    s18_bit(State18::OmpOutside) | s18_bit(State18::BetaOmpOutToIn),
    s18_bit(State18::SecSpiBody) | s18_bit(State18::SecSpiCs),
    s18_bit(State18::SecSpiiBody) | s18_bit(State18::SecSpiiCs),
    s18_bit(State18::TatBody) | s18_bit(State18::TatCs),
    s18_bit(State18::MtpBody) | s18_bit(State18::MtpCs),
    s18_bit(State18::CtpBody) | s18_bit(State18::CtpCs),
    s18_bit(State18::AlphaTmInToOut) | s18_bit(State18::Outside),
    s18_bit(State18::AlphaTmOutToIn) | s18_bit(State18::Inside),
    s18_bit(State18::BetaOmpInToOut) | s18_bit(State18::OmpOutside),
    s18_bit(State18::BetaOmpOutToIn) | s18_bit(State18::OmpPeriplasm),
    s18_bit(State18::Outside)
        | s18_bit(State18::OmpPeriplasm)
        | s18_bit(State18::AlphaTmOutToIn)
        | s18_bit(State18::BetaOmpInToOut),
    s18_bit(State18::Outside),
    s18_bit(State18::Outside),
    s18_bit(State18::Inside)
        | s18_bit(State18::Outside)
        | s18_bit(State18::AlphaTmInToOut)
        | s18_bit(State18::AlphaTmOutToIn),
    s18_bit(State18::Inside)
        | s18_bit(State18::Outside)
        | s18_bit(State18::AlphaTmInToOut)
        | s18_bit(State18::AlphaTmOutToIn),
];

const STATE18_ALPHA_IN_TO_OUT: usize = State18::AlphaTmInToOut as usize;
const STATE18_ALPHA_OUT_TO_IN: usize = State18::AlphaTmOutToIn as usize;

/// Borrowed 23-state linear-chain CRF potential parameters `(start, end, transitions)`.
#[derive(Copy, Clone, Debug)]
pub struct CrfPotentials<'a> {
    pub start: &'a [f32; S_LATENT],
    pub end: &'a [f32; S_LATENT],
    pub transitions: &'a [[f32; S_LATENT]; S_LATENT],
}

/// Cohesive parameter bundle specifying a duration-tied 23-state semi-Markov CRF lattice.
#[derive(Copy, Clone, Debug)]
pub struct CrfLattice<'a> {
    pub potentials: CrfPotentials<'a>,
    pub grammar: &'a PvTopoGrammar,
    pub min_tm_duration_aa: usize,
}

impl<'a> CrfLattice<'a> {
    /// Creates a first-order (`min_tm_duration_aa = 1`) 23-state CRF lattice.
    #[inline]
    #[must_use]
    pub const fn first_order(potentials: CrfPotentials<'a>, grammar: &'a PvTopoGrammar) -> Self {
        Self {
            potentials,
            grammar,
            min_tm_duration_aa: 1,
        }
    }

    /// Creates a duration-tied semi-Markov CRF lattice with explicit `min_tm_duration_aa` (`1..=32`).
    #[inline]
    #[must_use]
    pub const fn with_min_tm_duration(
        potentials: CrfPotentials<'a>,
        grammar: &'a PvTopoGrammar,
        min_tm_duration_aa: usize,
    ) -> Self {
        Self {
            potentials,
            grammar,
            min_tm_duration_aa,
        }
    }
}

/// Reusable flat 1D scratch workspace for exact CRF Viterbi and Forward-Backward passes.
#[derive(Clone, Debug, Default)]
pub struct CrfScratch {
    pub(crate) backpointers: Vec<u8>,
    pub(crate) alpha: Vec<f32>,
    pub(crate) alpha_valid: Vec<u8>,
}

/// Stack-allocated sparse CSR representation of an expanded CRF or class-constrained product
/// automaton (`num_states <= MAX_CLASS_STATES`, zero heap allocation).
pub(crate) struct SparseAutomaton {
    num_states: usize,
    base_of: [u8; MAX_CLASS_STATES],
    start_allowed: [bool; MAX_CLASS_STATES],
    end_allowed: [bool; MAX_CLASS_STATES],
    in_offsets: [u16; MAX_CLASS_STATES + 1],
    in_src: [u8; MAX_EDGES],
    out_offsets: [u16; MAX_CLASS_STATES + 1],
    out_dst: [u8; MAX_EDGES],
}

impl SparseAutomaton {
    fn from_edge_list(
        num_states: usize,
        base_of: [u8; MAX_CLASS_STATES],
        start_allowed: [bool; MAX_CLASS_STATES],
        end_allowed: [bool; MAX_CLASS_STATES],
        edges: &[(u8, u8)],
    ) -> Self {
        let mut in_deg = [0u16; MAX_CLASS_STATES];
        let mut out_deg = [0u16; MAX_CLASS_STATES];
        for &(u, v) in edges {
            out_deg[usize::from(u)] += 1;
            in_deg[usize::from(v)] += 1;
        }

        let mut in_offsets = [0u16; MAX_CLASS_STATES + 1];
        let mut out_offsets = [0u16; MAX_CLASS_STATES + 1];
        for i in 0..num_states {
            in_offsets[i + 1] = in_offsets[i] + in_deg[i];
            out_offsets[i + 1] = out_offsets[i] + out_deg[i];
        }

        let mut in_cursor = in_offsets;
        let mut out_cursor = out_offsets;
        let mut in_src = [0u8; MAX_EDGES];
        let mut out_dst = [0u8; MAX_EDGES];
        for &(u, v) in edges {
            let ui = usize::from(u);
            let vi = usize::from(v);
            in_src[usize::from(in_cursor[vi])] = u;
            in_cursor[vi] += 1;
            out_dst[usize::from(out_cursor[ui])] = v;
            out_cursor[ui] += 1;
        }

        Self {
            num_states,
            base_of,
            start_allowed,
            end_allowed,
            in_offsets,
            in_src,
            out_offsets,
            out_dst,
        }
    }

    #[inline]
    fn incoming(&self, v: usize) -> &[u8] {
        let s = usize::from(self.in_offsets[v]);
        let e = usize::from(self.in_offsets[v + 1]);
        &self.in_src[s..e]
    }

    #[inline]
    fn outgoing(&self, u: usize) -> &[u8] {
        let s = usize::from(self.out_offsets[u]);
        let e = usize::from(self.out_offsets[u + 1]);
        &self.out_dst[s..e]
    }
}

/// Pre-built stack-allocated automata hoisted once outside the `K`-member ensemble loop.
pub(crate) struct HoistedCrfAutomata {
    expanded: SparseAutomaton,
    sec_spi: SparseAutomaton,
    sec_spii: SparseAutomaton,
    tat: SparseAutomaton,
    mtp: SparseAutomaton,
    ctp: SparseAutomaton,
    alpha_tm: SparseAutomaton,
    beta_omp: SparseAutomaton,
}

impl HoistedCrfAutomata {
    /// Builds the expanded 23-state semi-Markov automaton and all 7 non-globular class product
    /// automata once for `(grammar, min_tm_duration_aa)` (`0` heap allocations).
    pub(crate) fn build(
        grammar: &PvTopoGrammar,
        min_tm_duration_aa: usize,
    ) -> Result<Self, PvTopoError> {
        if !grammar.is_canonical_subgraph() {
            return Err(PvTopoError::InvalidGrammarMask(
                "PVTOPO05 requires a graph-disjoint subgraph of PvTopoGrammar::CANONICAL",
            ));
        }
        let d = validate_min_tm_duration(min_tm_duration_aa)?;
        Ok(Self {
            expanded: build_expanded_crf_automaton(grammar, d)?,
            sec_spi: build_subset_automaton(grammar, &[8, 9, 10, 11, 1, 2], 8),
            sec_spii: build_subset_automaton(grammar, &[12, 13, 14, 1], 12),
            tat: build_subset_automaton(grammar, &[15, 16, 17, 18, 1], 15),
            mtp: build_subset_automaton(grammar, &[19, 20, 0, 1], 19),
            ctp: build_subset_automaton(grammar, &[21, 22, 0, 1], 21),
            alpha_tm: build_alpha_tm_product_automaton(grammar, d),
            beta_omp: build_beta_omp_product_automaton(grammar),
        })
    }
}

fn validate_min_tm_duration(min_tm_duration_aa: usize) -> Result<usize, PvTopoError> {
    if min_tm_duration_aa == 0 || min_tm_duration_aa > MAX_D {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "value is clamped to u8::MAX purely for diagnostic error reporting"
        )]
        let reported = min_tm_duration_aa.min(usize::from(u8::MAX)) as u8;
        return Err(PvTopoError::InvalidMinTmDuration {
            version: PVTOPO_VERSION_V5,
            value: reported,
        });
    }
    Ok(min_tm_duration_aa)
}

#[inline]
fn to_state_u8(idx: usize) -> u8 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "expanded CRF/product automaton state indices are strictly < MAX_CLASS_STATES (85 < 256)"
    )]
    {
        idx as u8
    }
}

/// Shared duration-tied semi-Markov automaton builder for both 23-state latent and 18-state
/// Posterior-Viterbi grammars (`E = num_base + 2 * (D - 1)`).
struct SemiMarkovGrammarSpec<'a> {
    num_base: usize,
    alpha_in: usize,
    alpha_out: usize,
    start_mask: u32,
    end_mask: u32,
    next_masks: &'a [u32],
}

fn build_expanded_semimarkov_automaton(
    spec: &SemiMarkovGrammarSpec<'_>,
    min_tm_duration_aa: usize,
) -> Result<SparseAutomaton, PvTopoError> {
    let d = validate_min_tm_duration(min_tm_duration_aa)?;
    let n_base = spec.num_base;
    let num_states = n_base + 2 * (d - 1);
    let mut base_of = [0u8; MAX_CLASS_STATES];
    let mut start_allowed = [false; MAX_CLASS_STATES];
    let mut end_allowed = [false; MAX_CLASS_STATES];

    for i in 0..n_base {
        base_of[i] = to_state_u8(i);
        start_allowed[i] = ((spec.start_mask >> i) & 1) != 0;
        let is_expanded_tm = d >= 2 && (i == spec.alpha_in || i == spec.alpha_out);
        end_allowed[i] = !is_expanded_tm && (((spec.end_mask >> i) & 1) != 0);
    }

    let in_chain_start = n_base;
    let out_chain_start = n_base + (d - 1);
    if d >= 2 {
        for step in 1..d {
            let idx_in = in_chain_start + (step - 1);
            base_of[idx_in] = to_state_u8(spec.alpha_in);
            end_allowed[idx_in] = (step == d - 1) && (((spec.end_mask >> spec.alpha_in) & 1) != 0);

            let idx_out = out_chain_start + (step - 1);
            base_of[idx_out] = to_state_u8(spec.alpha_out);
            end_allowed[idx_out] =
                (step == d - 1) && (((spec.end_mask >> spec.alpha_out) & 1) != 0);
        }
    }

    let mut edges = [(0u8, 0u8); MAX_EDGES];
    let mut n_edges = 0usize;
    let mut push_edge = |u: usize, v: usize| {
        edges[n_edges] = (to_state_u8(u), to_state_u8(v));
        n_edges += 1;
    };

    for (u, &mask) in spec.next_masks.iter().enumerate() {
        if d >= 2 && (u == spec.alpha_in || u == spec.alpha_out) {
            continue;
        }
        for v in 0..n_base {
            if ((mask >> v) & 1) != 0 {
                push_edge(u, v);
            }
        }
    }

    if d >= 2 {
        for (tm_base, chain_start) in [
            (spec.alpha_in, in_chain_start),
            (spec.alpha_out, out_chain_start),
        ] {
            let tm_end = chain_start + (d - 2);
            let mask = spec.next_masks[tm_base];
            if ((mask >> tm_base) & 1) != 0 {
                push_edge(tm_base, chain_start);
                for k in 0..(d - 2) {
                    push_edge(chain_start + k, chain_start + k + 1);
                }
                push_edge(tm_end, tm_end);
            }
            for v in 0..n_base {
                if v != tm_base && ((mask >> v) & 1) != 0 {
                    push_edge(tm_end, v);
                }
            }
        }
    }

    Ok(SparseAutomaton::from_edge_list(
        num_states,
        base_of,
        start_allowed,
        end_allowed,
        &edges[..n_edges],
    ))
}

fn build_expanded_crf_automaton(
    grammar: &PvTopoGrammar,
    min_tm_duration_aa: usize,
) -> Result<SparseAutomaton, PvTopoError> {
    build_expanded_semimarkov_automaton(
        &SemiMarkovGrammarSpec {
            num_base: S_LATENT,
            alpha_in: ALPHA_IN_TO_OUT,
            alpha_out: ALPHA_OUT_TO_IN,
            start_mask: grammar.legal_start_mask,
            end_mask: grammar.legal_end_mask,
            next_masks: &grammar.next_state_masks,
        },
        min_tm_duration_aa,
    )
}

fn build_expanded_state18_automaton(
    min_tm_duration_aa: usize,
) -> Result<SparseAutomaton, PvTopoError> {
    build_expanded_semimarkov_automaton(
        &SemiMarkovGrammarSpec {
            num_base: S_STATE18,
            alpha_in: STATE18_ALPHA_IN_TO_OUT,
            alpha_out: STATE18_ALPHA_OUT_TO_IN,
            start_mask: STATE18_LEGAL_START_MASK,
            end_mask: STATE18_LEGAL_END_MASK,
            next_masks: &STATE18_NEXT_STATE_MASKS,
        },
        min_tm_duration_aa,
    )
}

/// Surjectively collapses a 23-state [`LatentCrfState`] path onto canonical 13-state [`CrfState`].
#[must_use]
pub fn collapse_latent_path_to_canon13(path: &[LatentCrfState]) -> Vec<CrfState> {
    path.iter().map(|&s| s.to_canon13()).collect()
}

/// Surjectively collapses a gauge-invariant 18-state [`State18`] path onto canonical 13-state [`CrfState`].
#[must_use]
pub fn collapse_state18_path_to_canon13(path: &[State18]) -> Vec<CrfState> {
    path.iter().map(|&s| s.to_canon13()).collect()
}

/// Re-collapses `[L, 18]` posteriors onto canonical `[L, 13]` (`*_Body + *_CS -> *`) plus separate
/// `[L, 5]` pinned `*_CS` posteriors (`INV-TOPO-V5-STATE18-CS-DECODE-4`).
#[must_use]
pub fn collapse_state18_marginals_to_canon13(
    post18: &[[f32; S_STATE18]],
) -> (Vec<[f32; S_CANON]>, Vec<[f32; S_CS]>) {
    let mut c13 = vec![[0.0_f32; S_CANON]; post18.len()];
    let mut cs5 = vec![[0.0_f32; S_CS]; post18.len()];
    for ((dst13, dst5), src18) in c13.iter_mut().zip(&mut cs5).zip(post18) {
        for (s18_idx, &p) in src18.iter().enumerate() {
            dst13[STATE18_TO_CANON13[s18_idx].index()] += p;
        }
        for (cs_k, &s18_idx) in STATE18_CS_INDICES.iter().enumerate() {
            dst5[cs_k] = src18[s18_idx];
        }
    }
    (c13, cs5)
}

/// Gauge-invariant 18-state `*_CS`-preserving semi-Markov Posterior-Viterbi decoder returning
/// `(canon13_path, state18_path)` (`INV-TOPO-V5-STATE18-CS-DECODE-4`).
pub fn crf_posterior_viterbi_state18(
    posteriors_18: &[[f32; S_STATE18]],
    min_tm_duration_aa: usize,
    scratch: &mut CrfScratch,
) -> Result<(Vec<CrfState>, Vec<State18>), PvTopoError> {
    let seq_len = posteriors_18.len();
    if seq_len == 0 {
        return Err(PvTopoError::EmptySequence);
    }

    let auto = build_expanded_state18_automaton(min_tm_duration_aa)?;
    let n_st = auto.num_states;
    scratch.backpointers.clear();
    scratch.backpointers.resize(seq_len * n_st, 0u8);

    let mut valid = [false; MAX_CLASS_STATES];
    let mut score = [NEG_INF_F32; MAX_CLASS_STATES];
    for e in 0..n_st {
        if auto.start_allowed[e] {
            let b = usize::from(auto.base_of[e]);
            valid[e] = true;
            score[e] = posteriors_18[0][b].max(POSTERIOR_LOG_FLOOR_F32).ln();
        }
    }

    for (t, post_t) in posteriors_18.iter().enumerate().skip(1) {
        let mut next_valid = [false; MAX_CLASS_STATES];
        let mut next_score = [NEG_INF_F32; MAX_CLASS_STATES];
        let bp_row = &mut scratch.backpointers[t * n_st..(t + 1) * n_st];
        let mut log_p = [0.0_f32; S_STATE18];
        for s in 0..S_STATE18 {
            log_p[s] = post_t[s].max(POSTERIOR_LOG_FLOOR_F32).ln();
        }

        for v in 0..n_st {
            let e_v = log_p[usize::from(auto.base_of[v])];
            let inc = auto.incoming(v);
            if inc.len() == 1 {
                let u = usize::from(inc[0]);
                if valid[u] {
                    next_valid[v] = true;
                    next_score[v] = score[u] + e_v;
                    bp_row[v] = inc[0];
                }
                continue;
            }
            let mut best = NEG_INF_F32;
            let mut best_u = 0u8;
            let mut any = false;
            for &u_u8 in inc {
                let u = usize::from(u_u8);
                if valid[u] {
                    let cand = score[u] + e_v;
                    if !any || cand > best {
                        best = cand;
                        best_u = u_u8;
                        any = true;
                    }
                }
            }
            next_valid[v] = any;
            next_score[v] = best;
            bp_row[v] = best_u;
        }
        valid = next_valid;
        score = next_score;
    }

    let mut best_final = NEG_INF_F32;
    let mut curr_opt: Option<usize> = None;
    for e in 0..n_st {
        if valid[e] && auto.end_allowed[e] {
            let cand = score[e];
            if curr_opt.is_none() || cand > best_final {
                best_final = cand;
                curr_opt = Some(e);
            }
        }
    }
    let Some(mut curr) = curr_opt else {
        return Err(PvTopoError::NoLegalCrfPath);
    };

    let mut path18 = vec![State18::Inside; seq_len];
    let mut path13 = vec![CrfState::Inside; seq_len];
    for t in (0..seq_len).rev() {
        let s18 = State18::from_u8(auto.base_of[curr]).ok_or(PvTopoError::NoLegalCrfPath)?;
        path18[t] = s18;
        path13[t] = s18.to_canon13();
        if t > 0 {
            curr = usize::from(scratch.backpointers[t * n_st + curr]);
        }
    }
    Ok((path13, path18))
}

/// Exact unscaled 23-state first-order (`D = 1`) Viterbi decoding.
pub fn crf_viterbi_decode(
    emissions: &[[f32; S_LATENT]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    scratch: &mut CrfScratch,
) -> Result<Vec<LatentCrfState>, PvTopoError> {
    crf_viterbi_decode_lattice(
        emissions,
        &CrfLattice::first_order(potentials, grammar),
        scratch,
    )
}

/// Exact unscaled duration-tied 23-state semi-Markov CRF Viterbi decoding.
pub fn crf_viterbi_decode_lattice(
    emissions: &[[f32; S_LATENT]],
    lattice: &CrfLattice<'_>,
    scratch: &mut CrfScratch,
) -> Result<Vec<LatentCrfState>, PvTopoError> {
    if emissions.is_empty() {
        return Err(PvTopoError::EmptySequence);
    }
    let auto = build_expanded_crf_automaton(lattice.grammar, lattice.min_tm_duration_aa)?;
    crf_viterbi_decode_with_auto(emissions, lattice.potentials, &auto, scratch)
}

pub(crate) fn crf_viterbi_decode_hoisted(
    emissions: &[[f32; S_LATENT]],
    potentials: CrfPotentials<'_>,
    hoisted: &HoistedCrfAutomata,
    scratch: &mut CrfScratch,
) -> Result<Vec<LatentCrfState>, PvTopoError> {
    crf_viterbi_decode_with_auto(emissions, potentials, &hoisted.expanded, scratch)
}

fn crf_viterbi_decode_with_auto(
    emissions: &[[f32; S_LATENT]],
    potentials: CrfPotentials<'_>,
    auto: &SparseAutomaton,
    scratch: &mut CrfScratch,
) -> Result<Vec<LatentCrfState>, PvTopoError> {
    let seq_len = emissions.len();
    let n_st = auto.num_states;
    scratch.backpointers.clear();
    scratch.backpointers.resize(seq_len * n_st, 0u8);

    let mut valid = [false; MAX_CLASS_STATES];
    let mut score = [NEG_INF_F32; MAX_CLASS_STATES];
    for e in 0..n_st {
        if auto.start_allowed[e] {
            let b = usize::from(auto.base_of[e]);
            valid[e] = true;
            score[e] = potentials.start[b] + emissions[0][b];
        }
    }

    for (t, emit_t) in emissions.iter().enumerate().skip(1) {
        let mut next_valid = [false; MAX_CLASS_STATES];
        let mut next_score = [NEG_INF_F32; MAX_CLASS_STATES];
        let bp_row = &mut scratch.backpointers[t * n_st..(t + 1) * n_st];

        for v in 0..n_st {
            let bv = usize::from(auto.base_of[v]);
            let e_v = emit_t[bv];
            let inc = auto.incoming(v);
            if inc.len() == 1 {
                let u = usize::from(inc[0]);
                if valid[u] {
                    let bu = usize::from(auto.base_of[u]);
                    next_valid[v] = true;
                    next_score[v] = score[u] + potentials.transitions[bu][bv] + e_v;
                    bp_row[v] = inc[0];
                }
                continue;
            }
            let mut best_u = 0u8;
            let mut best_val = NEG_INF_F32;
            let mut any = false;
            for &u_u8 in inc {
                let u = usize::from(u_u8);
                if valid[u] {
                    let bu = usize::from(auto.base_of[u]);
                    let cand = score[u] + potentials.transitions[bu][bv] + e_v;
                    if !any || cand > best_val {
                        best_val = cand;
                        best_u = u_u8;
                        any = true;
                    }
                }
            }
            next_valid[v] = any;
            next_score[v] = if any { best_val } else { NEG_INF_F32 };
            bp_row[v] = best_u;
        }
        valid = next_valid;
        score = next_score;
    }

    let mut best_end_state = 0usize;
    let mut best_end_score = NEG_INF_F32;
    let mut any_end = false;
    for e in 0..n_st {
        if valid[e] && auto.end_allowed[e] {
            let b = usize::from(auto.base_of[e]);
            let cand = score[e] + potentials.end[b];
            if !any_end || cand > best_end_score {
                best_end_score = cand;
                best_end_state = e;
                any_end = true;
            }
        }
    }
    if !any_end {
        return Err(PvTopoError::NoLegalCrfPath);
    }

    let mut path = vec![LatentCrfState::Inside; seq_len];
    let mut curr = best_end_state;
    for t in (0..seq_len).rev() {
        let base_u8 = auto.base_of[curr];
        let state = LatentCrfState::from_u8(base_u8).ok_or(PvTopoError::NoLegalCrfPath)?;
        path[t] = state;
        if t > 0 {
            curr = usize::from(scratch.backpointers[t * n_st + curr]);
        }
    }
    Ok(path)
}

#[inline]
fn lse_slice(vals: &[f32]) -> f32 {
    if vals.len() == 1 {
        return vals[0];
    }
    let mut max_v = vals[0];
    for &v in &vals[1..] {
        if v > max_v {
            max_v = v;
        }
    }
    let mut exp_sum = 0.0_f32;
    for &v in vals {
        exp_sum += exp_neg_f32(v - max_v);
    }
    max_v + exp_sum.max(EXP_SUM_FLOOR).ln()
}

struct ScaledPotentials {
    inv_t: f32,
    start: [f32; S_LATENT],
    end: [f32; S_LATENT],
    trans: [[f32; S_LATENT]; S_LATENT],
}

impl ScaledPotentials {
    fn from_potentials(
        potentials: CrfPotentials<'_>,
        temperature: f32,
    ) -> Result<Self, PvTopoError> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(PvTopoError::InvalidTemperature {
                table: TemperatureTableKind::Crf,
                regime_idx: 0,
                class_idx: 0,
                value: temperature,
            });
        }
        let inv_t = 1.0_f32 / temperature;
        let mut start = [0.0_f32; S_LATENT];
        let mut end = [0.0_f32; S_LATENT];
        let mut trans = [[0.0_f32; S_LATENT]; S_LATENT];
        for (u, row) in trans.iter_mut().enumerate() {
            start[u] = potentials.start[u] * inv_t;
            end[u] = potentials.end[u] * inv_t;
            for (v, dst) in row.iter_mut().enumerate() {
                *dst = potentials.transitions[u][v] * inv_t;
            }
        }
        Ok(Self {
            inv_t,
            start,
            end,
            trans,
        })
    }
}

fn crf_forward_pass_expanded(
    emissions: &[[f32; S_LATENT]],
    scaled: &ScaledPotentials,
    auto: &SparseAutomaton,
    scratch: &mut CrfScratch,
) -> Result<f32, PvTopoError> {
    let seq_len = emissions.len();
    let n_st = auto.num_states;
    scratch.alpha.clear();
    scratch.alpha.resize(seq_len * n_st, 0.0_f32);
    scratch.alpha_valid.clear();
    scratch.alpha_valid.resize(seq_len * n_st, 0u8);

    for e in 0..n_st {
        if auto.start_allowed[e] {
            let b = usize::from(auto.base_of[e]);
            scratch.alpha_valid[e] = 1;
            scratch.alpha[e] = scaled.start[b] + emissions[0][b] * scaled.inv_t;
        }
    }

    let mut cand = [0.0_f32; MAX_CLASS_STATES];
    for (t, emit_t) in emissions.iter().enumerate().skip(1) {
        let prev_off = (t - 1) * n_st;
        let cur_off = t * n_st;
        let mut emit_scaled = [0.0_f32; S_LATENT];
        for s in 0..S_LATENT {
            emit_scaled[s] = emit_t[s] * scaled.inv_t;
        }

        for v in 0..n_st {
            let bv = usize::from(auto.base_of[v]);
            let e_v = emit_scaled[bv];
            let inc = auto.incoming(v);
            if inc.len() == 1 {
                let u = usize::from(inc[0]);
                if scratch.alpha_valid[prev_off + u] != 0 {
                    let bu = usize::from(auto.base_of[u]);
                    scratch.alpha[cur_off + v] =
                        scratch.alpha[prev_off + u] + scaled.trans[bu][bv] + e_v;
                    scratch.alpha_valid[cur_off + v] = 1;
                }
                continue;
            }
            let mut n_cand = 0usize;
            for &u_u8 in inc {
                let u = usize::from(u_u8);
                if scratch.alpha_valid[prev_off + u] != 0 {
                    let bu = usize::from(auto.base_of[u]);
                    cand[n_cand] = scratch.alpha[prev_off + u] + scaled.trans[bu][bv] + e_v;
                    n_cand += 1;
                }
            }
            if n_cand > 0 {
                scratch.alpha[cur_off + v] = lse_slice(&cand[..n_cand]);
                scratch.alpha_valid[cur_off + v] = 1;
            }
        }
    }

    let last_off = (seq_len - 1) * n_st;
    let mut n_end = 0usize;
    for e in 0..n_st {
        if scratch.alpha_valid[last_off + e] != 0 && auto.end_allowed[e] {
            let b = usize::from(auto.base_of[e]);
            cand[n_end] = scratch.alpha[last_off + e] + scaled.end[b];
            n_end += 1;
        }
    }
    if n_end == 0 {
        return Err(PvTopoError::NoLegalCrfPath);
    }
    Ok(lse_slice(&cand[..n_end]))
}

/// Accumulates expanded 23-state Forward-Backward joint posteriors directly onto the gauge-invariant
/// 18-state [`State18`] simplex (`INV-TOPO-V5-STATE18-CS-DECODE-4`).
fn accumulate_joint_posterior_row_to_state18(
    alpha_row: &[f32],
    alpha_v: &[u8],
    beta_row: &[f32],
    beta_v: &[bool],
    auto: &SparseAutomaton,
    dst_row: &mut [f32; S_STATE18],
) {
    let n_st = auto.num_states;
    let mut joint = [NEG_INF_F32; MAX_CLASS_STATES];
    let mut st_v = [false; MAX_CLASS_STATES];
    let mut row_max = NEG_INF_F32;
    let mut any_st = false;
    for e in 0..n_st {
        if alpha_v[e] != 0 && beta_v[e] {
            let j = alpha_row[e] + beta_row[e];
            joint[e] = j;
            st_v[e] = true;
            if !any_st || j > row_max {
                row_max = j;
            }
            any_st = true;
        }
    }
    if any_st {
        let mut weights = [0.0_f32; MAX_CLASS_STATES];
        let mut w_sum = 0.0_f32;
        for e in 0..n_st {
            if st_v[e] {
                let w = exp_neg_f32(joint[e] - row_max);
                weights[e] = w;
                w_sum += w;
            }
        }
        let inv_sum = 1.0_f32 / w_sum.max(EXP_SUM_FLOOR);
        for e in 0..n_st {
            if st_v[e] {
                let s18_idx = LATENT23_TO_STATE18[usize::from(auto.base_of[e])].index();
                dst_row[s18_idx] += weights[e] * inv_sum;
            }
        }
    }
}

/// Zero-allocation hoisted Forward-Backward accumulating gauge-invariant `[L, 18]` posteriors
/// into `post18_acc` and returning `log_z`.
pub(crate) fn crf_forward_backward_state18_accumulate_hoisted(
    emissions: &[[f32; S_LATENT]],
    potentials: CrfPotentials<'_>,
    hoisted: &HoistedCrfAutomata,
    temperature: f32,
    scratch: &mut CrfScratch,
    post18_acc: &mut [[f32; S_STATE18]],
) -> Result<f32, PvTopoError> {
    let scaled = ScaledPotentials::from_potentials(potentials, temperature)?;
    crf_fb_state18_accumulate_with_auto(emissions, &scaled, &hoisted.expanded, scratch, post18_acc)
}

fn crf_fb_state18_accumulate_with_auto(
    emissions: &[[f32; S_LATENT]],
    scaled: &ScaledPotentials,
    auto: &SparseAutomaton,
    scratch: &mut CrfScratch,
    post18_acc: &mut [[f32; S_STATE18]],
) -> Result<f32, PvTopoError> {
    let seq_len = emissions.len();
    let n_st = auto.num_states;
    let log_z = crf_forward_pass_expanded(emissions, scaled, auto, scratch)?;

    let mut beta_next = [0.0_f32; MAX_CLASS_STATES];
    let mut beta_next_v = [false; MAX_CLASS_STATES];
    let mut cand = [0.0_f32; MAX_CLASS_STATES];

    for t in (0..seq_len).rev() {
        let mut beta_cur = [0.0_f32; MAX_CLASS_STATES];
        let mut beta_cur_v = [false; MAX_CLASS_STATES];
        if t == seq_len - 1 {
            for e in 0..n_st {
                if auto.end_allowed[e] {
                    let b = usize::from(auto.base_of[e]);
                    beta_cur[e] = scaled.end[b];
                    beta_cur_v[e] = true;
                }
            }
        } else {
            let emit_next = emissions[t + 1];
            let mut emit_scaled = [0.0_f32; S_LATENT];
            for s in 0..S_LATENT {
                emit_scaled[s] = emit_next[s] * scaled.inv_t;
            }
            let mut next_term = [0.0_f32; MAX_CLASS_STATES];
            for v in 0..n_st {
                next_term[v] = emit_scaled[usize::from(auto.base_of[v])] + beta_next[v];
            }
            for u in 0..n_st {
                let bu = usize::from(auto.base_of[u]);
                let out = auto.outgoing(u);
                if out.len() == 1 {
                    let v = usize::from(out[0]);
                    if beta_next_v[v] {
                        let bv = usize::from(auto.base_of[v]);
                        beta_cur[u] = scaled.trans[bu][bv] + next_term[v];
                        beta_cur_v[u] = true;
                    }
                    continue;
                }
                let mut n_cand = 0usize;
                for &v_u8 in out {
                    let v = usize::from(v_u8);
                    if beta_next_v[v] {
                        let bv = usize::from(auto.base_of[v]);
                        cand[n_cand] = scaled.trans[bu][bv] + next_term[v];
                        n_cand += 1;
                    }
                }
                if n_cand > 0 {
                    beta_cur[u] = lse_slice(&cand[..n_cand]);
                    beta_cur_v[u] = true;
                }
            }
        }

        let row_off = t * n_st;
        accumulate_joint_posterior_row_to_state18(
            &scratch.alpha[row_off..row_off + n_st],
            &scratch.alpha_valid[row_off..row_off + n_st],
            &beta_cur[..n_st],
            &beta_cur_v[..n_st],
            auto,
            &mut post18_acc[t],
        );
        beta_next = beta_cur;
        beta_next_v = beta_cur_v;
    }

    Ok(log_z)
}

/// Exact temperature-scaled duration-tied 23-state semi-Markov Forward-Backward returning
/// gauge-invariant `[L, 18]` (`*_CS`-preserving) marginals and `log_z`.
pub fn crf_forward_backward_state18_lattice(
    emissions: &[[f32; S_LATENT]],
    lattice: &CrfLattice<'_>,
    temperature: f32,
    scratch: &mut CrfScratch,
) -> Result<(Vec<[f32; S_STATE18]>, f32), PvTopoError> {
    if emissions.is_empty() {
        return Err(PvTopoError::EmptySequence);
    }
    let scaled = ScaledPotentials::from_potentials(lattice.potentials, temperature)?;
    let auto = build_expanded_crf_automaton(lattice.grammar, lattice.min_tm_duration_aa)?;
    let mut post18 = vec![[0.0_f32; S_STATE18]; emissions.len()];
    let log_z =
        crf_fb_state18_accumulate_with_auto(emissions, &scaled, &auto, scratch, &mut post18)?;
    Ok((post18, log_z))
}

/// Exact temperature-scaled first-order (`D = 1`) 23-state Forward-Backward returning collapsed
/// canonical `[L, 13]` marginals and `log_z`.
pub fn crf_forward_backward(
    emissions: &[[f32; S_LATENT]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    temperature: f32,
    scratch: &mut CrfScratch,
) -> Result<(Vec<[f32; S_CANON]>, f32), PvTopoError> {
    crf_forward_backward_lattice(
        emissions,
        &CrfLattice::first_order(potentials, grammar),
        temperature,
        scratch,
    )
}

/// Exact temperature-scaled duration-tied 23-state semi-Markov Forward-Backward returning
/// collapsed canonical `[L, 13]` marginals and `log_z`.
pub fn crf_forward_backward_lattice(
    emissions: &[[f32; S_LATENT]],
    lattice: &CrfLattice<'_>,
    temperature: f32,
    scratch: &mut CrfScratch,
) -> Result<(Vec<[f32; S_CANON]>, f32), PvTopoError> {
    let (post18, log_z) =
        crf_forward_backward_state18_lattice(emissions, lattice, temperature, scratch)?;
    let (c13, _) = collapse_state18_marginals_to_canon13(&post18);
    Ok((c13, log_z))
}

/// Stack-only forward log-partition over an arbitrary small `SparseAutomaton` (`O(1)` memory).
fn forward_log_partition_stack(
    emissions: &[[f32; S_LATENT]],
    scaled: &ScaledPotentials,
    auto: &SparseAutomaton,
) -> Option<f32> {
    let n_st = auto.num_states;
    let mut prev_a = [0.0_f32; MAX_CLASS_STATES];
    let mut prev_v = [false; MAX_CLASS_STATES];

    for e in 0..n_st {
        if auto.start_allowed[e] {
            let b = usize::from(auto.base_of[e]);
            prev_v[e] = true;
            prev_a[e] = scaled.start[b] + emissions[0][b] * scaled.inv_t;
        }
    }

    let mut cand = [0.0_f32; MAX_CLASS_STATES];
    for emit_t in emissions.iter().skip(1) {
        let mut cur_a = [0.0_f32; MAX_CLASS_STATES];
        let mut cur_v = [false; MAX_CLASS_STATES];
        let mut emit_scaled = [0.0_f32; S_LATENT];
        for s in 0..S_LATENT {
            emit_scaled[s] = emit_t[s] * scaled.inv_t;
        }

        for v in 0..n_st {
            let bv = usize::from(auto.base_of[v]);
            let e_v = emit_scaled[bv];
            let inc = auto.incoming(v);
            if inc.len() == 1 {
                let u = usize::from(inc[0]);
                if prev_v[u] {
                    let bu = usize::from(auto.base_of[u]);
                    cur_a[v] = prev_a[u] + scaled.trans[bu][bv] + e_v;
                    cur_v[v] = true;
                }
                continue;
            }
            let mut n_cand = 0usize;
            for &u_u8 in inc {
                let u = usize::from(u_u8);
                if prev_v[u] {
                    let bu = usize::from(auto.base_of[u]);
                    cand[n_cand] = prev_a[u] + scaled.trans[bu][bv] + e_v;
                    n_cand += 1;
                }
            }
            if n_cand > 0 {
                cur_a[v] = lse_slice(&cand[..n_cand]);
                cur_v[v] = true;
            }
        }
        prev_a = cur_a;
        prev_v = cur_v;
    }

    let mut n_end = 0usize;
    for e in 0..n_st {
        if prev_v[e] && auto.end_allowed[e] {
            let b = usize::from(auto.base_of[e]);
            cand[n_end] = prev_a[e] + scaled.end[b];
            n_end += 1;
        }
    }
    if n_end == 0 {
        None
    } else {
        Some(lse_slice(&cand[..n_end]))
    }
}

fn compute_globular_log_z(
    emissions: &[[f32; S_LATENT]],
    scaled: &ScaledPotentials,
    grammar: &PvTopoGrammar,
) -> Option<f32> {
    let seq_len = emissions.len();
    let mut cand = [0.0_f32; 4];
    let mut n_cand = 0usize;
    for s in 0..4 {
        if !grammar.start_allowed(s) || !grammar.end_allowed(s) {
            continue;
        }
        if seq_len > 1 && !grammar.trans_allowed(s, s) {
            continue;
        }
        let mut acc = scaled.start[s] + emissions[0][s] * scaled.inv_t;
        let self_t = scaled.trans[s][s];
        for emit_t in emissions.iter().skip(1) {
            acc += self_t + emit_t[s] * scaled.inv_t;
        }
        acc += scaled.end[s];
        cand[n_cand] = acc;
        n_cand += 1;
    }
    if n_cand == 0 {
        None
    } else {
        Some(lse_slice(&cand[..n_cand]))
    }
}

fn build_subset_automaton(
    grammar: &PvTopoGrammar,
    states: &[usize],
    allowed_start_base: usize,
) -> SparseAutomaton {
    let num_states = states.len();
    let mut base_of = [0u8; MAX_CLASS_STATES];
    let mut start_allowed = [false; MAX_CLASS_STATES];
    let mut end_allowed = [false; MAX_CLASS_STATES];

    for (i, &b) in states.iter().enumerate() {
        base_of[i] = to_state_u8(b);
        start_allowed[i] = b == allowed_start_base && grammar.start_allowed(b);
        end_allowed[i] = grammar.end_allowed(b);
    }

    let mut edges = [(0u8, 0u8); MAX_EDGES];
    let mut n_edges = 0usize;
    for (u, &bu) in states.iter().enumerate() {
        for (v, &bv) in states.iter().enumerate() {
            if grammar.trans_allowed(bu, bv) {
                edges[n_edges] = (to_state_u8(u), to_state_u8(v));
                n_edges += 1;
            }
        }
    }
    SparseAutomaton::from_edge_list(
        num_states,
        base_of,
        start_allowed,
        end_allowed,
        &edges[..n_edges],
    )
}

fn build_alpha_tm_product_automaton(grammar: &PvTopoGrammar, d: usize) -> SparseAutomaton {
    const PRE_BASES: [usize; 17] = [
        0, 1, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    ];
    const N_PRE: usize = PRE_BASES.len();

    let tm_a_start = N_PRE;
    let tm_a_end = tm_a_start + d - 1;
    let tm_b_start = tm_a_start + d;
    let tm_b_end = tm_b_start + d - 1;
    let loc_post0 = tm_b_start + d;
    let loc_post1 = loc_post0 + 1;
    let num_states = loc_post1 + 1;

    let mut base_of = [0u8; MAX_CLASS_STATES];
    let mut start_allowed = [false; MAX_CLASS_STATES];
    let mut end_allowed = [false; MAX_CLASS_STATES];

    for (i, &b) in PRE_BASES.iter().enumerate() {
        base_of[i] = to_state_u8(b);
        start_allowed[i] = grammar.start_allowed(b);
    }
    for k in 0..d {
        base_of[tm_a_start + k] = to_state_u8(ALPHA_IN_TO_OUT);
        base_of[tm_b_start + k] = to_state_u8(ALPHA_OUT_TO_IN);
    }
    start_allowed[tm_a_start] = grammar.start_allowed(ALPHA_IN_TO_OUT);
    start_allowed[tm_b_start] = grammar.start_allowed(ALPHA_OUT_TO_IN);

    base_of[loc_post0] = 0;
    base_of[loc_post1] = 1;

    end_allowed[tm_a_end] = grammar.end_allowed(ALPHA_IN_TO_OUT);
    end_allowed[tm_b_end] = grammar.end_allowed(ALPHA_OUT_TO_IN);
    end_allowed[loc_post0] = grammar.end_allowed(0);
    end_allowed[loc_post1] = grammar.end_allowed(1);

    let mut edges = [(0u8, 0u8); MAX_EDGES];
    let mut n_edges = 0usize;
    let mut push_if = |u: usize, v: usize| {
        if grammar.trans_allowed(usize::from(base_of[u]), usize::from(base_of[v])) {
            edges[n_edges] = (to_state_u8(u), to_state_u8(v));
            n_edges += 1;
        }
    };

    for u in 0..N_PRE {
        for v in 0..N_PRE {
            push_if(u, v);
        }
        push_if(u, tm_a_start);
        push_if(u, tm_b_start);
    }

    for (start_loc, end_loc) in [(tm_a_start, tm_a_end), (tm_b_start, tm_b_end)] {
        for k in 0..(d - 1) {
            push_if(start_loc + k, start_loc + k + 1);
        }
        push_if(end_loc, end_loc);
        push_if(end_loc, loc_post0);
        push_if(end_loc, loc_post1);
    }

    for u in [loc_post0, loc_post1] {
        for v in [loc_post0, loc_post1] {
            push_if(u, v);
        }
        push_if(u, tm_a_start);
        push_if(u, tm_b_start);
    }

    SparseAutomaton::from_edge_list(
        num_states,
        base_of,
        start_allowed,
        end_allowed,
        &edges[..n_edges],
    )
}

fn build_beta_omp_product_automaton(grammar: &PvTopoGrammar) -> SparseAutomaton {
    const PRE_BASES: [usize; 6] = [2, 3, 8, 9, 10, 11];
    const N_PRE: usize = PRE_BASES.len();
    const LOC_B_IN: usize = N_PRE;
    const LOC_B_OUT: usize = N_PRE + 1;
    const LOC_POST_PERI: usize = N_PRE + 2;
    const LOC_POST_OUT: usize = N_PRE + 3;
    const NUM: usize = N_PRE + 4;

    let mut base_of = [0u8; MAX_CLASS_STATES];
    let mut start_allowed = [false; MAX_CLASS_STATES];
    let mut end_allowed = [false; MAX_CLASS_STATES];

    for (i, &b) in PRE_BASES.iter().enumerate() {
        base_of[i] = to_state_u8(b);
        start_allowed[i] = grammar.start_allowed(b);
    }
    base_of[LOC_B_IN] = to_state_u8(BETA_IN_TO_OUT);
    base_of[LOC_B_OUT] = to_state_u8(BETA_OUT_TO_IN);
    base_of[LOC_POST_PERI] = 2;
    base_of[LOC_POST_OUT] = 3;

    start_allowed[LOC_B_IN] = grammar.start_allowed(BETA_IN_TO_OUT);
    start_allowed[LOC_B_OUT] = grammar.start_allowed(BETA_OUT_TO_IN);
    end_allowed[LOC_B_IN] = grammar.end_allowed(BETA_IN_TO_OUT);
    end_allowed[LOC_B_OUT] = grammar.end_allowed(BETA_OUT_TO_IN);
    end_allowed[LOC_POST_PERI] = grammar.end_allowed(2);
    end_allowed[LOC_POST_OUT] = grammar.end_allowed(3);

    let mut edges = [(0u8, 0u8); MAX_EDGES];
    let mut n_edges = 0usize;
    let mut push_if = |u: usize, v: usize| {
        if grammar.trans_allowed(usize::from(base_of[u]), usize::from(base_of[v])) {
            edges[n_edges] = (to_state_u8(u), to_state_u8(v));
            n_edges += 1;
        }
    };

    for u in 0..N_PRE {
        for v in 0..N_PRE {
            push_if(u, v);
        }
        push_if(u, LOC_B_IN);
        push_if(u, LOC_B_OUT);
    }
    for u in [LOC_B_IN, LOC_B_OUT] {
        for v in [LOC_B_IN, LOC_B_OUT, LOC_POST_PERI, LOC_POST_OUT] {
            push_if(u, v);
        }
    }
    for u in [LOC_POST_PERI, LOC_POST_OUT] {
        for v in [LOC_POST_PERI, LOC_POST_OUT, LOC_B_IN, LOC_B_OUT] {
            push_if(u, v);
        }
    }

    SparseAutomaton::from_edge_list(NUM, base_of, start_allowed, end_allowed, &edges[..n_edges])
}

fn class_log_partitions_with_hoisted(
    emissions: &[[f32; S_LATENT]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    hoisted: &HoistedCrfAutomata,
    temperature: f32,
) -> Result<([f32; NUM_CLASSES], [bool; NUM_CLASSES]), PvTopoError> {
    let scaled = ScaledPotentials::from_potentials(potentials, temperature)?;
    let mut log_z = [NEG_INF_F32; NUM_CLASSES];
    let mut valid = [false; NUM_CLASSES];

    let mut store = |cls: TopoProteinClass, val: Option<f32>| {
        if let Some(v) = val {
            log_z[cls as usize] = v;
            valid[cls as usize] = true;
        }
    };

    store(
        TopoProteinClass::Globular,
        compute_globular_log_z(emissions, &scaled, grammar),
    );
    store(
        TopoProteinClass::SecSpi,
        forward_log_partition_stack(emissions, &scaled, &hoisted.sec_spi),
    );
    store(
        TopoProteinClass::SecSpii,
        forward_log_partition_stack(emissions, &scaled, &hoisted.sec_spii),
    );
    store(
        TopoProteinClass::Tat,
        forward_log_partition_stack(emissions, &scaled, &hoisted.tat),
    );
    store(
        TopoProteinClass::Mtp,
        forward_log_partition_stack(emissions, &scaled, &hoisted.mtp),
    );
    store(
        TopoProteinClass::Ctp,
        forward_log_partition_stack(emissions, &scaled, &hoisted.ctp),
    );
    store(
        TopoProteinClass::AlphaTm,
        forward_log_partition_stack(emissions, &scaled, &hoisted.alpha_tm),
    );
    store(
        TopoProteinClass::BetaOmp,
        forward_log_partition_stack(emissions, &scaled, &hoisted.beta_omp),
    );

    if !valid.iter().any(|&v| v) {
        return Err(PvTopoError::NoLegalCrfPath);
    }
    Ok((log_z, valid))
}

fn normalize_class_log_partitions(
    log_z: [f32; NUM_CLASSES],
    valid: [bool; NUM_CLASSES],
) -> Result<[f32; NUM_CLASSES], PvTopoError> {
    let mut max_v = NEG_INF_F32;
    let mut any = false;
    for c in 0..NUM_CLASSES {
        if valid[c] && (!any || log_z[c] > max_v) {
            max_v = log_z[c];
            any = true;
        }
    }
    if !any {
        return Err(PvTopoError::NoLegalCrfPath);
    }
    let mut weights = [0.0_f32; NUM_CLASSES];
    let mut w_sum = 0.0_f32;
    for c in 0..NUM_CLASSES {
        if valid[c] {
            let w = exp_neg_f32(log_z[c] - max_v);
            weights[c] = w;
            w_sum += w;
        }
    }
    let inv_sum = 1.0_f32 / w_sum.max(EXP_SUM_FLOOR);
    let mut probs = [0.0_f32; NUM_CLASSES];
    for c in 0..NUM_CLASSES {
        if valid[c] {
            probs[c] = weights[c] * inv_sum;
        }
    }
    Ok(probs)
}

pub(crate) fn crf_class_posteriors_hoisted(
    emissions: &[[f32; S_LATENT]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    hoisted: &HoistedCrfAutomata,
    temperature: f32,
) -> Result<[f32; NUM_CLASSES], PvTopoError> {
    let (log_z, valid) =
        class_log_partitions_with_hoisted(emissions, potentials, grammar, hoisted, temperature)?;
    normalize_class_log_partitions(log_z, valid)
}

/// Computes exact per-class constrained forward log-partitions `log Z_class[0..8]` (indexed by
/// [`TopoProteinClass`] discriminant `0..8`) using zero-heap stack-allocated forward vectors.
pub fn crf_class_log_partitions(
    emissions: &[[f32; S_LATENT]],
    lattice: &CrfLattice<'_>,
    temperature: f32,
) -> Result<([f32; NUM_CLASSES], [bool; NUM_CLASSES]), PvTopoError> {
    if emissions.is_empty() {
        return Err(PvTopoError::EmptySequence);
    }
    let hoisted = HoistedCrfAutomata::build(lattice.grammar, lattice.min_tm_duration_aa)?;
    class_log_partitions_with_hoisted(
        emissions,
        lattice.potentials,
        lattice.grammar,
        &hoisted,
        temperature,
    )
}

/// Computes exact calibrated sequence-level class posteriors
/// `P(class | x) = exp(log Z_class(x) - log Z_all(x))` across all 8 [`TopoProteinClass`] variants.
pub fn crf_class_posteriors(
    emissions: &[[f32; S_LATENT]],
    lattice: &CrfLattice<'_>,
    temperature: f32,
) -> Result<[f32; NUM_CLASSES], PvTopoError> {
    let (log_z, valid) = crf_class_log_partitions(emissions, lattice, temperature)?;
    normalize_class_log_partitions(log_z, valid)
}

fn extract_membrane_spans<F>(path: &[CrfState], extract_orient: F) -> Vec<PvTopoSpan>
where
    F: Fn(CrfState) -> Option<MembraneCrossingOrientation>,
{
    let mut spans = Vec::new();
    let n = path.len();
    let mut i = 0usize;
    while i < n {
        if let Some(orient) = extract_orient(path[i]) {
            let start = i;
            while i < n && extract_orient(path[i]) == Some(orient) {
                i += 1;
            }
            if let (Ok(s1), Ok(e1)) = (u16::try_from(start + 1), u16::try_from(i)) {
                spans.push(PvTopoSpan {
                    start_1based: s1,
                    end_1based: e1,
                    orientation: orient,
                });
            }
        } else {
            i += 1;
        }
    }
    spans
}

/// Decoded structural topology class, sorting signal, membrane spans, and exact sequence-level
/// calibrated `class_confidence` extracted from a legal `pvtopo` CRF path.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedCrfPathMetadata {
    pub primary_class: TopoProteinClass,
    pub sorting_signal: Option<PvTopoSortingSignal>,
    pub alpha_tm_spans: Vec<PvTopoSpan>,
    pub beta_omp_spans: Vec<PvTopoSpan>,
    pub class_confidence: f32,
}

/// Decodes `primary_class`, optional `sorting_signal` (preserving dual `SP+TM`/`SP+OMP`),
/// `alpha_tm_spans`, `beta_omp_spans`, and exact sequence-level `class_confidence`
/// (`class_posteriors[primary_class as usize]`) from a legal collapsed 13-state CRF path.
#[must_use]
pub fn decode_path_metadata(
    path: &[CrfState],
    class_posteriors: &[f32; NUM_CLASSES],
) -> DecodedCrfPathMetadata {
    let alpha_tm_spans = extract_membrane_spans(path, CrfState::alpha_tm_orientation);
    let beta_omp_spans = extract_membrane_spans(path, CrfState::beta_omp_orientation);

    let sorting_signal = path.first().and_then(|&first| {
        let kind = first.sorting_kind()?;
        let mut end = 0usize;
        while end < path.len() && path[end] == first {
            end += 1;
        }
        let cleavage_end0 = u16::try_from(end).ok()?;
        Some(PvTopoSortingSignal {
            kind,
            cleavage_end0,
        })
    });

    let primary_class = if !beta_omp_spans.is_empty() {
        TopoProteinClass::BetaOmp
    } else if !alpha_tm_spans.is_empty() {
        TopoProteinClass::AlphaTm
    } else if let Some(sig) = sorting_signal {
        sig.kind.to_protein_class()
    } else {
        TopoProteinClass::Globular
    };

    let class_confidence = if path.is_empty() {
        0.0
    } else {
        class_posteriors[primary_class as usize].clamp(0.0, 1.0)
    };
    DecodedCrfPathMetadata {
        primary_class,
        sorting_signal,
        alpha_tm_spans,
        beta_omp_spans,
        class_confidence,
    }
}
