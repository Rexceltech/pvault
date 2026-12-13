//! Exact `fp32` 13-State Graph-Disjoint & Duration-Tied Semi-Markov Linear-Chain CRF Viterbi,
//! Calibrated Forward-Backward Marginals & Exact Sequence-Level Class Posteriors
//! (`pvault_core::biophysics::pvtopo::crf`, `INV-TOPO-RUST-INFERENCE-1`,
//! `INV-TOPO-V3-CRF-DURATION-AND-EUK-BALANCE-1`).

use super::format::PvTopoGrammar;
use super::types::{
    CrfState, MembraneCrossingOrientation, PVTOPO_MAX_MIN_TM_DURATION_AA, PVTOPO_NUM_CRF_STATES,
    PVTOPO_VERSION_V2, PvTopoError, PvTopoSortingSignal, PvTopoSpan, TopoProteinClass,
};
use crate::simd::blis_gemm::exp_neg_f32;

const S: usize = PVTOPO_NUM_CRF_STATES;
const NUM_CLASSES: usize = 8;
const ALPHA_IN_TO_OUT: usize = CrfState::AlphaTmInToOut as usize;
const ALPHA_OUT_TO_IN: usize = CrfState::AlphaTmOutToIn as usize;
const MAX_D: usize = PVTOPO_MAX_MIN_TM_DURATION_AA as usize;
/// Maximum expanded semi-Markov state count (`13 + 2 * (32 - 1) = 75`).
pub(crate) const MAX_EXP_STATES: usize = S + 2 * (MAX_D - 1);
/// Maximum states in the `AlphaTm` 1-bit `has_seen_tm` product automaton (`75 + 2 = 77`).
const MAX_CLASS_STATES: usize = MAX_EXP_STATES + 2;
/// Maximum directed edges in any expanded 13-state or product automaton (`<= 256`).
const MAX_EDGES: usize = S * S + 2 * MAX_D + 16;

const NEG_INF_F32: f32 = -1.0e30_f32;
const EXP_SUM_FLOOR: f32 = 1.0e-38_f32;

/// Borrowed 13-state linear-chain CRF potential parameters `(start, end, transitions)`.
#[derive(Copy, Clone, Debug)]
pub struct CrfPotentials<'a> {
    pub start: &'a [f32; S],
    pub end: &'a [f32; S],
    pub transitions: &'a [[f32; S]; S],
}

/// Cohesive parameter bundle specifying a duration-tied 13-state CRF lattice.
#[derive(Copy, Clone, Debug)]
pub struct CrfLattice<'a> {
    pub potentials: CrfPotentials<'a>,
    pub grammar: &'a PvTopoGrammar,
    pub min_tm_duration_aa: usize,
}

impl<'a> CrfLattice<'a> {
    /// Creates a first-order (`min_tm_duration_aa = 1`) 13-state CRF lattice.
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
struct SparseAutomaton {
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

fn validate_min_tm_duration(min_tm_duration_aa: usize) -> Result<usize, PvTopoError> {
    if min_tm_duration_aa == 0 || min_tm_duration_aa > MAX_D {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "value is clamped to u8::MAX purely for diagnostic error reporting"
        )]
        let reported = min_tm_duration_aa.min(usize::from(u8::MAX)) as u8;
        return Err(PvTopoError::InvalidMinTmDuration {
            version: PVTOPO_VERSION_V2,
            value: reported,
        });
    }
    Ok(min_tm_duration_aa)
}

#[inline]
fn to_state_u8(idx: usize) -> u8 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "expanded CRF/product automaton state indices are strictly < MAX_CLASS_STATES (77 < 256)"
    )]
    {
        idx as u8
    }
}

/// Builds the exact duration-tied expanded semi-Markov CRF automaton (`E = 13 + 2 * (D - 1)`).
fn build_expanded_crf_automaton(
    grammar: &PvTopoGrammar,
    min_tm_duration_aa: usize,
) -> Result<SparseAutomaton, PvTopoError> {
    let d = validate_min_tm_duration(min_tm_duration_aa)?;
    let num_states = S + 2 * (d - 1);
    let mut base_of = [0u8; MAX_CLASS_STATES];
    let mut start_allowed = [false; MAX_CLASS_STATES];
    let mut end_allowed = [false; MAX_CLASS_STATES];

    for i in 0..S {
        base_of[i] = to_state_u8(i);
        start_allowed[i] = grammar.start_allowed(i);
        let is_expanded_tm = d >= 2 && (i == ALPHA_IN_TO_OUT || i == ALPHA_OUT_TO_IN);
        end_allowed[i] = !is_expanded_tm && grammar.end_allowed(i);
    }

    let in_chain_start = S;
    let out_chain_start = S + (d - 1);
    if d >= 2 {
        for step in 1..d {
            let idx_in = in_chain_start + (step - 1);
            base_of[idx_in] = to_state_u8(ALPHA_IN_TO_OUT);
            end_allowed[idx_in] = (step == d - 1) && grammar.end_allowed(ALPHA_IN_TO_OUT);

            let idx_out = out_chain_start + (step - 1);
            base_of[idx_out] = to_state_u8(ALPHA_OUT_TO_IN);
            end_allowed[idx_out] = (step == d - 1) && grammar.end_allowed(ALPHA_OUT_TO_IN);
        }
    }

    let mut edges = [(0u8, 0u8); MAX_EDGES];
    let mut n_edges = 0usize;
    let mut push_edge = |u: usize, v: usize| {
        edges[n_edges] = (to_state_u8(u), to_state_u8(v));
        n_edges += 1;
    };

    for u in 0..S {
        if d >= 2 && (u == ALPHA_IN_TO_OUT || u == ALPHA_OUT_TO_IN) {
            continue;
        }
        for v in 0..S {
            if grammar.trans_allowed(u, v) {
                push_edge(u, v);
            }
        }
    }

    if d >= 2 {
        for (tm_base, chain_start) in [
            (ALPHA_IN_TO_OUT, in_chain_start),
            (ALPHA_OUT_TO_IN, out_chain_start),
        ] {
            let tm_end = chain_start + (d - 2);
            if grammar.trans_allowed(tm_base, tm_base) {
                push_edge(tm_base, chain_start);
                for k in 0..(d - 2) {
                    push_edge(chain_start + k, chain_start + k + 1);
                }
                push_edge(tm_end, tm_end);
            }
            for v in 0..S {
                if v != tm_base && grammar.trans_allowed(tm_base, v) {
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

/// Exact unscaled 13-state first-order (`D = 1`) Viterbi decoding.
pub fn crf_viterbi_decode(
    emissions: &[[f32; S]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    scratch: &mut CrfScratch,
) -> Result<Vec<CrfState>, PvTopoError> {
    crf_viterbi_decode_lattice(
        emissions,
        &CrfLattice::first_order(potentials, grammar),
        scratch,
    )
}

/// Exact unscaled duration-tied semi-Markov CRF Viterbi decoding strictly enforcing
/// `(legal_start_mask, legal_end_mask, next_state_masks, min_tm_duration_aa)`.
pub fn crf_viterbi_decode_lattice(
    emissions: &[[f32; S]],
    lattice: &CrfLattice<'_>,
    scratch: &mut CrfScratch,
) -> Result<Vec<CrfState>, PvTopoError> {
    let seq_len = emissions.len();
    if seq_len == 0 {
        return Err(PvTopoError::EmptySequence);
    }

    let auto = build_expanded_crf_automaton(lattice.grammar, lattice.min_tm_duration_aa)?;
    let n_st = auto.num_states;
    scratch.backpointers.clear();
    scratch.backpointers.resize(seq_len * n_st, 0u8);

    let mut valid = [false; MAX_CLASS_STATES];
    let mut score = [NEG_INF_F32; MAX_CLASS_STATES];
    for e in 0..n_st {
        if auto.start_allowed[e] {
            let b = usize::from(auto.base_of[e]);
            valid[e] = true;
            score[e] = lattice.potentials.start[b] + emissions[0][b];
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
                    next_score[v] = score[u] + lattice.potentials.transitions[bu][bv] + e_v;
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
                    let cand = score[u] + lattice.potentials.transitions[bu][bv] + e_v;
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
            let cand = score[e] + lattice.potentials.end[b];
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

    let mut path = vec![CrfState::Inside; seq_len];
    let mut curr = best_end_state;
    for t in (0..seq_len).rev() {
        let base_u8 = auto.base_of[curr];
        let state = CrfState::from_u8(base_u8).ok_or(PvTopoError::NoLegalCrfPath)?;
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
    start: [f32; S],
    end: [f32; S],
    trans: [[f32; S]; S],
}

impl ScaledPotentials {
    fn from_potentials(
        potentials: CrfPotentials<'_>,
        temperature: f32,
    ) -> Result<Self, PvTopoError> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(PvTopoError::InvalidTemperature {
                regime_idx: 0,
                value: temperature,
            });
        }
        let inv_t = 1.0_f32 / temperature;
        let mut start = [0.0_f32; S];
        let mut end = [0.0_f32; S];
        let mut trans = [[0.0_f32; S]; S];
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
    emissions: &[[f32; S]],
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
        let mut emit_scaled = [0.0_f32; S];
        for s in 0..S {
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

fn collapse_joint_posterior_row(
    alpha_row: &[f32],
    alpha_v: &[u8],
    beta_row: &[f32],
    beta_v: &[bool],
    auto: &SparseAutomaton,
) -> [f32; S] {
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
    let mut out = [0.0_f32; S];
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
                out[usize::from(auto.base_of[e])] += weights[e] * inv_sum;
            }
        }
    }
    out
}

/// Exact temperature-scaled first-order (`D = 1`) 13-state Forward-Backward returning
/// `(state_posteriors, log_z)`.
pub fn crf_forward_backward(
    emissions: &[[f32; S]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    temperature: f32,
    scratch: &mut CrfScratch,
) -> Result<(Vec<[f32; S]>, f32), PvTopoError> {
    crf_forward_backward_lattice(
        emissions,
        &CrfLattice::first_order(potentials, grammar),
        temperature,
        scratch,
    )
}

/// Exact temperature-scaled duration-tied semi-Markov Forward-Backward returning collapsed
/// `[L * 13]` base-state marginals and `log_z`. Scales ALL potentials uniformly by `1.0 / T`.
pub fn crf_forward_backward_lattice(
    emissions: &[[f32; S]],
    lattice: &CrfLattice<'_>,
    temperature: f32,
    scratch: &mut CrfScratch,
) -> Result<(Vec<[f32; S]>, f32), PvTopoError> {
    let seq_len = emissions.len();
    if seq_len == 0 {
        return Err(PvTopoError::EmptySequence);
    }
    let scaled = ScaledPotentials::from_potentials(lattice.potentials, temperature)?;
    let auto = build_expanded_crf_automaton(lattice.grammar, lattice.min_tm_duration_aa)?;
    let n_st = auto.num_states;
    let log_z = crf_forward_pass_expanded(emissions, &scaled, &auto, scratch)?;

    let mut posteriors = vec![[0.0_f32; S]; seq_len];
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
            let mut emit_scaled = [0.0_f32; S];
            for s in 0..S {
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
        posteriors[t] = collapse_joint_posterior_row(
            &scratch.alpha[row_off..row_off + n_st],
            &scratch.alpha_valid[row_off..row_off + n_st],
            &beta_cur[..n_st],
            &beta_cur_v[..n_st],
            &auto,
        );
        beta_next = beta_cur;
        beta_next_v = beta_cur_v;
    }

    Ok((posteriors, log_z))
}

/// Stack-only forward log-partition over an arbitrary small `SparseAutomaton` (`O(1)` memory).
fn forward_log_partition_stack(
    emissions: &[[f32; S]],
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
        let mut emit_scaled = [0.0_f32; S];
        for s in 0..S {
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
    emissions: &[[f32; S]],
    scaled: &ScaledPotentials,
    grammar: &PvTopoGrammar,
) -> Option<f32> {
    // Under any canonical subgraph with TM/OMP states excluded, states {0, 1, 2, 3} have no
    // cross-edges, so legal Globular paths are strictly the constant paths s^L for s in 0..4.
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

fn build_soluble_sorting_automaton(
    grammar: &PvTopoGrammar,
    sort_state: usize,
    mature_loops: &[usize],
) -> SparseAutomaton {
    // Local state 0 = sort_state; local states 1..=k = mature_loops.
    let num_states = 1 + mature_loops.len();
    let mut base_of = [0u8; MAX_CLASS_STATES];
    let mut start_allowed = [false; MAX_CLASS_STATES];
    let mut end_allowed = [false; MAX_CLASS_STATES];
    base_of[0] = to_state_u8(sort_state);
    start_allowed[0] = grammar.start_allowed(sort_state);
    end_allowed[0] = grammar.end_allowed(sort_state);

    for (idx, &m_state) in mature_loops.iter().enumerate() {
        base_of[1 + idx] = to_state_u8(m_state);
        end_allowed[1 + idx] = grammar.end_allowed(m_state);
    }

    let mut edges = [(0u8, 0u8); MAX_EDGES];
    let mut n_edges = 0usize;
    for (u, &bu_u8) in base_of.iter().enumerate().take(num_states) {
        let bu = usize::from(bu_u8);
        for (v, &bv_u8) in base_of.iter().enumerate().take(num_states) {
            let bv = usize::from(bv_u8);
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
    // Local state layout:
    // 0: Inside_pre (0), 1: Outside_pre (1),
    // 2..7: Sorting {4, 5, 6, 7, 8},
    // 7: AlphaTmInToOut[0] (9), 8: AlphaTmOutToIn[0] (10),
    // 9 .. 9+(d-1): AlphaTmInToOut[1..d-1],
    // 9+(d-1) .. 9+2*(d-1): AlphaTmOutToIn[1..d-1],
    // post_in = 9 + 2*(d-1): Inside_post (0),
    // post_out = 10 + 2*(d-1): Outside_post (1).
    const LOC_IN_PRE: usize = 0;
    const LOC_OUT_PRE: usize = 1;
    const LOC_SORT_START: usize = 2;
    const SORT_BASES: [usize; 5] = [4, 5, 6, 7, 8];
    const LOC_TM_IN0: usize = 7;
    const LOC_TM_OUT0: usize = 8;

    let in_chain_start = 9usize;
    let out_chain_start = 9 + (d - 1);
    let loc_in_post = 9 + 2 * (d - 1);
    let loc_out_post = loc_in_post + 1;
    let num_states = loc_out_post + 1;

    let tm_in_end = if d == 1 {
        LOC_TM_IN0
    } else {
        in_chain_start + (d - 2)
    };
    let tm_out_end = if d == 1 {
        LOC_TM_OUT0
    } else {
        out_chain_start + (d - 2)
    };

    let mut base_of = [0u8; MAX_CLASS_STATES];
    let mut start_allowed = [false; MAX_CLASS_STATES];
    let mut end_allowed = [false; MAX_CLASS_STATES];

    base_of[LOC_IN_PRE] = 0;
    start_allowed[LOC_IN_PRE] = grammar.start_allowed(0);
    base_of[LOC_OUT_PRE] = 1;
    start_allowed[LOC_OUT_PRE] = grammar.start_allowed(1);

    for (i, &sb) in SORT_BASES.iter().enumerate() {
        base_of[LOC_SORT_START + i] = to_state_u8(sb);
        start_allowed[LOC_SORT_START + i] = grammar.start_allowed(sb);
    }

    base_of[LOC_TM_IN0] = to_state_u8(ALPHA_IN_TO_OUT);
    start_allowed[LOC_TM_IN0] = grammar.start_allowed(ALPHA_IN_TO_OUT);
    base_of[LOC_TM_OUT0] = to_state_u8(ALPHA_OUT_TO_IN);
    start_allowed[LOC_TM_OUT0] = grammar.start_allowed(ALPHA_OUT_TO_IN);

    if d >= 2 {
        for step in 1..d {
            base_of[in_chain_start + (step - 1)] = to_state_u8(ALPHA_IN_TO_OUT);
            base_of[out_chain_start + (step - 1)] = to_state_u8(ALPHA_OUT_TO_IN);
        }
    }

    base_of[loc_in_post] = 0;
    base_of[loc_out_post] = 1;

    // Strictly post-TM end states: guarantees >= 1 completed AlphaTM helix of length >= D.
    end_allowed[loc_in_post] = grammar.end_allowed(0);
    end_allowed[loc_out_post] = grammar.end_allowed(1);
    end_allowed[tm_in_end] = grammar.end_allowed(ALPHA_IN_TO_OUT);
    end_allowed[tm_out_end] = grammar.end_allowed(ALPHA_OUT_TO_IN);

    let mut edges = [(0u8, 0u8); MAX_EDGES];
    let mut n_edges = 0usize;
    let mut push_if_allowed = |u: usize, v: usize| {
        if grammar.trans_allowed(usize::from(base_of[u]), usize::from(base_of[v])) {
            edges[n_edges] = (to_state_u8(u), to_state_u8(v));
            n_edges += 1;
        }
    };

    // Sorting -> self, pre-TM loops, or TM entry[0]
    for i in 0..SORT_BASES.len() {
        let loc_s = LOC_SORT_START + i;
        push_if_allowed(loc_s, loc_s);
        push_if_allowed(loc_s, LOC_IN_PRE);
        push_if_allowed(loc_s, LOC_OUT_PRE);
        push_if_allowed(loc_s, LOC_TM_IN0);
        push_if_allowed(loc_s, LOC_TM_OUT0);
    }

    // Pre-TM loops -> pre-TM loops or TM entry[0]
    push_if_allowed(LOC_IN_PRE, LOC_IN_PRE);
    push_if_allowed(LOC_IN_PRE, LOC_TM_IN0);
    push_if_allowed(LOC_OUT_PRE, LOC_OUT_PRE);
    push_if_allowed(LOC_OUT_PRE, LOC_TM_OUT0);

    // Post-TM loops -> post-TM loops or TM entry[0]
    push_if_allowed(loc_in_post, loc_in_post);
    push_if_allowed(loc_in_post, LOC_TM_IN0);
    push_if_allowed(loc_out_post, loc_out_post);
    push_if_allowed(loc_out_post, LOC_TM_OUT0);

    // TM duration chains + exits into post-TM loops
    for (loc0, chain_start, loc_end) in [
        (LOC_TM_IN0, in_chain_start, tm_in_end),
        (LOC_TM_OUT0, out_chain_start, tm_out_end),
    ] {
        if d == 1 {
            push_if_allowed(loc0, loc0);
        } else {
            push_if_allowed(loc0, chain_start);
            for k in 0..(d - 2) {
                push_if_allowed(chain_start + k, chain_start + k + 1);
            }
            push_if_allowed(loc_end, loc_end);
        }
        push_if_allowed(loc_end, loc_in_post);
        push_if_allowed(loc_end, loc_out_post);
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
    // 7 states: 0: SecSpi(4), 1: OmpPeri_pre(2), 2: OmpOut_pre(3),
    // 3: BetaInToOut(11), 4: BetaOutToIn(12), 5: OmpPeri_post(2), 6: OmpOut_post(3).
    const LOC_SP: usize = 0;
    const LOC_PERI_PRE: usize = 1;
    const LOC_OUT_PRE: usize = 2;
    const LOC_B_IN: usize = 3;
    const LOC_B_OUT: usize = 4;
    const LOC_PERI_POST: usize = 5;
    const LOC_OUT_POST: usize = 6;
    const NUM: usize = 7;

    let mut base_of = [0u8; MAX_CLASS_STATES];
    let mut start_allowed = [false; MAX_CLASS_STATES];
    let mut end_allowed = [false; MAX_CLASS_STATES];

    let bases = [4u8, 2, 3, 11, 12, 2, 3];
    for (i, &b) in bases.iter().enumerate() {
        base_of[i] = b;
    }
    for i in 0..=LOC_B_OUT {
        start_allowed[i] = grammar.start_allowed(usize::from(base_of[i]));
    }
    for i in [LOC_B_IN, LOC_B_OUT, LOC_PERI_POST, LOC_OUT_POST] {
        end_allowed[i] = grammar.end_allowed(usize::from(base_of[i]));
    }

    let mut edges = [(0u8, 0u8); MAX_EDGES];
    let mut n_edges = 0usize;
    let mut push_if_allowed = |u: usize, v: usize| {
        if grammar.trans_allowed(usize::from(base_of[u]), usize::from(base_of[v])) {
            edges[n_edges] = (to_state_u8(u), to_state_u8(v));
            n_edges += 1;
        }
    };

    push_if_allowed(LOC_SP, LOC_SP);
    push_if_allowed(LOC_SP, LOC_PERI_PRE);
    push_if_allowed(LOC_SP, LOC_B_IN);
    push_if_allowed(LOC_PERI_PRE, LOC_PERI_PRE);
    push_if_allowed(LOC_PERI_PRE, LOC_B_IN);
    push_if_allowed(LOC_OUT_PRE, LOC_OUT_PRE);
    push_if_allowed(LOC_OUT_PRE, LOC_B_OUT);
    push_if_allowed(LOC_B_IN, LOC_B_IN);
    push_if_allowed(LOC_B_IN, LOC_OUT_POST);
    push_if_allowed(LOC_B_OUT, LOC_B_OUT);
    push_if_allowed(LOC_B_OUT, LOC_PERI_POST);
    push_if_allowed(LOC_PERI_POST, LOC_PERI_POST);
    push_if_allowed(LOC_PERI_POST, LOC_B_IN);
    push_if_allowed(LOC_OUT_POST, LOC_OUT_POST);
    push_if_allowed(LOC_OUT_POST, LOC_B_OUT);

    SparseAutomaton::from_edge_list(NUM, base_of, start_allowed, end_allowed, &edges[..n_edges])
}

/// Computes exact per-class constrained forward log-partitions `log Z_class[0..8]` (indexed by
/// `TopoProteinClass` discriminant `0..8`) using zero-heap stack-allocated forward vectors.
///
/// Fails closed with [`PvTopoError::InvalidGrammarMask`] if `grammar` is not a graph-disjoint
/// subgraph of [`PvTopoGrammar::CANONICAL`], guaranteeing `LSE(log Z_c) == log Z_all`.
pub fn crf_class_log_partitions(
    emissions: &[[f32; S]],
    lattice: &CrfLattice<'_>,
    temperature: f32,
) -> Result<([f32; NUM_CLASSES], [bool; NUM_CLASSES]), PvTopoError> {
    if emissions.is_empty() {
        return Err(PvTopoError::EmptySequence);
    }
    if !lattice.grammar.is_canonical_subgraph() {
        return Err(PvTopoError::InvalidGrammarMask(
            "crf_class_posteriors requires a graph-disjoint subgraph of PvTopoGrammar::CANONICAL",
        ));
    }
    let d = validate_min_tm_duration(lattice.min_tm_duration_aa)?;
    let scaled = ScaledPotentials::from_potentials(lattice.potentials, temperature)?;
    let g = lattice.grammar;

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
        compute_globular_log_z(emissions, &scaled, g),
    );
    store(
        TopoProteinClass::SecSpi,
        forward_log_partition_stack(
            emissions,
            &scaled,
            &build_soluble_sorting_automaton(g, 4, &[1, 2]),
        ),
    );
    store(
        TopoProteinClass::SecSpii,
        forward_log_partition_stack(
            emissions,
            &scaled,
            &build_soluble_sorting_automaton(g, 5, &[1]),
        ),
    );
    store(
        TopoProteinClass::Tat,
        forward_log_partition_stack(
            emissions,
            &scaled,
            &build_soluble_sorting_automaton(g, 6, &[1]),
        ),
    );
    store(
        TopoProteinClass::Mtp,
        forward_log_partition_stack(
            emissions,
            &scaled,
            &build_soluble_sorting_automaton(g, 7, &[0, 1]),
        ),
    );
    store(
        TopoProteinClass::Ctp,
        forward_log_partition_stack(
            emissions,
            &scaled,
            &build_soluble_sorting_automaton(g, 8, &[0, 1]),
        ),
    );
    store(
        TopoProteinClass::AlphaTm,
        forward_log_partition_stack(emissions, &scaled, &build_alpha_tm_product_automaton(g, d)),
    );
    store(
        TopoProteinClass::BetaOmp,
        forward_log_partition_stack(emissions, &scaled, &build_beta_omp_product_automaton(g)),
    );

    if !valid.iter().any(|&v| v) {
        return Err(PvTopoError::NoLegalCrfPath);
    }
    Ok((log_z, valid))
}

/// Computes exact calibrated sequence-level class posteriors
/// `P(class | x) = exp(log Z_class(x) - log Z_all(x))` across all 8 [`TopoProteinClass`] variants
/// (`sum == 1.0`, zero heap allocation, fails closed on non-canonical grammars).
pub fn crf_class_posteriors(
    emissions: &[[f32; S]],
    lattice: &CrfLattice<'_>,
    temperature: f32,
) -> Result<[f32; NUM_CLASSES], PvTopoError> {
    let (log_z, valid) = crf_class_log_partitions(emissions, lattice, temperature)?;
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

/// Extracts contiguous 1-based closed membrane spans from a decoded CRF state path.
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
/// calibrated `class_confidence` extracted from a legal `pvtopo` CRF path (`C4`).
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
/// (`class_posteriors[primary_class as usize]`) from a legal CRF path.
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
