//! Exact `fp32` 13-State Graph-Disjoint Linear-Chain CRF Viterbi & Calibrated Forward-Backward
//! Marginals (`pvault_core::biophysics::pvtopo::crf`, `INV-TOPO-RUST-INFERENCE-1`).

use super::format::PvTopoGrammar;
use super::types::{
    CrfState, MembraneCrossingOrientation, PVTOPO_NUM_CRF_STATES, PvTopoError, PvTopoSortingSignal,
    PvTopoSpan, TopoProteinClass,
};
use crate::simd::blis_gemm::exp_neg_f32;

const S: usize = PVTOPO_NUM_CRF_STATES;
const NEG_INF_F32: f32 = -1.0e30_f32;
const EXP_SUM_FLOOR: f32 = 1.0e-38_f32;

/// Borrowed 13-state linear-chain CRF potential parameters `(start, end, transitions)`.
#[derive(Copy, Clone, Debug)]
pub struct CrfPotentials<'a> {
    pub start: &'a [f32; S],
    pub end: &'a [f32; S],
    pub transitions: &'a [[f32; S]; S],
}

/// Reusable scratch workspace for exact 13-state CRF Viterbi and Forward-Backward passes.
#[derive(Clone, Debug, Default)]
pub struct CrfScratch {
    pub(crate) backpointers: Vec<u8>,
    pub(crate) alpha: Vec<[f32; S]>,
    pub(crate) alpha_valid: Vec<[bool; S]>,
}

/// Exact unscaled 13-state graph-disjoint Viterbi decoding strictly enforcing
/// `(legal_start_mask, legal_end_mask, next_state_masks)`.
pub fn crf_viterbi_decode(
    emissions: &[[f32; S]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    scratch: &mut CrfScratch,
) -> Result<Vec<CrfState>, PvTopoError> {
    let seq_len = emissions.len();
    if seq_len == 0 {
        return Err(PvTopoError::EmptySequence);
    }

    scratch.backpointers.clear();
    scratch.backpointers.resize(seq_len * S, 0u8);

    let mut valid = [false; S];
    let mut score = [NEG_INF_F32; S];
    for s in 0..S {
        if grammar.start_allowed(s) {
            valid[s] = true;
            score[s] = potentials.start[s] + emissions[0][s];
        }
    }

    for (t, emit_t) in emissions.iter().enumerate().skip(1) {
        let mut next_valid = [false; S];
        let mut next_score = [NEG_INF_F32; S];
        let bp_row = &mut scratch.backpointers[t * S..(t + 1) * S];

        for v in 0..S {
            let mut best_u = 0u8;
            let mut best_val = NEG_INF_F32;
            let mut any = false;
            for u in 0..S {
                if valid[u] && grammar.trans_allowed(u, v) {
                    let cand = score[u] + potentials.transitions[u][v] + emit_t[v];
                    if !any || cand > best_val {
                        best_val = cand;
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "CRF state index u is strictly in 0..13 (< u8::MAX)"
                        )]
                        {
                            best_u = u as u8;
                        }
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
    for s in 0..S {
        if valid[s] && grammar.end_allowed(s) {
            let cand = score[s] + potentials.end[s];
            if !any_end || cand > best_end_score {
                best_end_score = cand;
                best_end_state = s;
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
        #[expect(
            clippy::cast_possible_truncation,
            reason = "CRF state index curr is strictly in 0..13 (< u8::MAX)"
        )]
        let state = CrfState::from_u8(curr as u8).ok_or(PvTopoError::NoLegalCrfPath)?;
        path[t] = state;
        if t > 0 {
            curr = usize::from(scratch.backpointers[t * S + curr]);
        }
    }
    Ok(path)
}

#[inline]
fn masked_lse_13(scores: &[f32; S], valid: &[bool; S]) -> (f32, bool) {
    let mut max_v = NEG_INF_F32;
    let mut any = false;
    for s in 0..S {
        if valid[s] {
            if !any || scores[s] > max_v {
                max_v = scores[s];
            }
            any = true;
        }
    }
    if !any {
        return (0.0_f32, false);
    }
    let mut exp_sum = 0.0_f32;
    for s in 0..S {
        if valid[s] {
            exp_sum += exp_neg_f32(scores[s] - max_v);
        }
    }
    (max_v + exp_sum.max(EXP_SUM_FLOOR).ln(), true)
}

struct ScaledPotentials {
    inv_t: f32,
    start: [f32; S],
    end: [f32; S],
    trans: [[f32; S]; S],
}

impl ScaledPotentials {
    fn from_potentials(potentials: CrfPotentials<'_>, temperature: f32) -> Self {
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
        Self {
            inv_t,
            start,
            end,
            trans,
        }
    }
}

fn crf_forward_pass(
    emissions: &[[f32; S]],
    scaled: &ScaledPotentials,
    grammar: &PvTopoGrammar,
    scratch: &mut CrfScratch,
) -> Result<f32, PvTopoError> {
    let seq_len = emissions.len();
    scratch.alpha.clear();
    scratch.alpha.resize(seq_len, [0.0_f32; S]);
    scratch.alpha_valid.clear();
    scratch.alpha_valid.resize(seq_len, [false; S]);

    for (s, &e0) in emissions[0].iter().enumerate() {
        if grammar.start_allowed(s) {
            scratch.alpha_valid[0][s] = true;
            scratch.alpha[0][s] = scaled.start[s] + e0 * scaled.inv_t;
        }
    }

    for (t, emit_t) in emissions.iter().enumerate().skip(1) {
        let prev_a = scratch.alpha[t - 1];
        let prev_v = scratch.alpha_valid[t - 1];
        let mut cur_a = [0.0_f32; S];
        let mut cur_v = [false; S];
        for v in 0..S {
            let mut cand = [NEG_INF_F32; S];
            let mut cand_v = [false; S];
            let e_v = emit_t[v] * scaled.inv_t;
            for u in 0..S {
                if prev_v[u] && grammar.trans_allowed(u, v) {
                    cand[u] = prev_a[u] + scaled.trans[u][v] + e_v;
                    cand_v[u] = true;
                }
            }
            let (lse, ok) = masked_lse_13(&cand, &cand_v);
            cur_a[v] = lse;
            cur_v[v] = ok;
        }
        scratch.alpha[t] = cur_a;
        scratch.alpha_valid[t] = cur_v;
    }

    let mut end_cand = [NEG_INF_F32; S];
    let mut end_cand_v = [false; S];
    let last_a = scratch.alpha[seq_len - 1];
    let last_v = scratch.alpha_valid[seq_len - 1];
    for s in 0..S {
        if last_v[s] && grammar.end_allowed(s) {
            end_cand[s] = last_a[s] + scaled.end[s];
            end_cand_v[s] = true;
        }
    }
    let (log_z, end_any) = masked_lse_13(&end_cand, &end_cand_v);
    if !end_any {
        return Err(PvTopoError::NoLegalCrfPath);
    }
    Ok(log_z)
}

fn normalize_joint_posterior_row(
    alpha_row: &[f32; S],
    alpha_v: &[bool; S],
    beta_row: &[f32; S],
    beta_v: &[bool; S],
) -> [f32; S] {
    let mut joint = [NEG_INF_F32; S];
    let mut st_v = [false; S];
    let mut row_max = NEG_INF_F32;
    let mut any_st = false;
    for s in 0..S {
        if alpha_v[s] && beta_v[s] {
            let j = alpha_row[s] + beta_row[s];
            joint[s] = j;
            st_v[s] = true;
            if !any_st || j > row_max {
                row_max = j;
            }
            any_st = true;
        }
    }
    let mut out = [0.0_f32; S];
    if any_st {
        let mut weights = [0.0_f32; S];
        let mut w_sum = 0.0_f32;
        for s in 0..S {
            if st_v[s] {
                let w = exp_neg_f32(joint[s] - row_max);
                weights[s] = w;
                w_sum += w;
            }
        }
        let inv_sum = 1.0_f32 / w_sum.max(EXP_SUM_FLOOR);
        for s in 0..S {
            if st_v[s] {
                out[s] = weights[s] * inv_sum;
            }
        }
    }
    out
}

/// Exact temperature-scaled 13-state Forward-Backward returning `(state_posteriors, log_z)`.
/// Scales ALL potentials uniformly by `1.0 / temperature`, strictly matching `_numpy_crf_marginals`.
pub fn crf_forward_backward(
    emissions: &[[f32; S]],
    potentials: CrfPotentials<'_>,
    grammar: &PvTopoGrammar,
    temperature: f32,
    scratch: &mut CrfScratch,
) -> Result<(Vec<[f32; S]>, f32), PvTopoError> {
    let seq_len = emissions.len();
    if seq_len == 0 {
        return Err(PvTopoError::EmptySequence);
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(PvTopoError::InvalidTemperature {
            regime_idx: 0,
            value: temperature,
        });
    }

    let scaled = ScaledPotentials::from_potentials(potentials, temperature);
    let log_z = crf_forward_pass(emissions, &scaled, grammar, scratch)?;

    let mut posteriors = vec![[0.0_f32; S]; seq_len];
    let mut beta_next = [0.0_f32; S];
    let mut beta_next_v = [false; S];

    for t in (0..seq_len).rev() {
        let mut beta_cur = [0.0_f32; S];
        let mut beta_cur_v = [false; S];
        if t == seq_len - 1 {
            for s in 0..S {
                if grammar.end_allowed(s) {
                    beta_cur[s] = scaled.end[s];
                    beta_cur_v[s] = true;
                }
            }
        } else {
            let emit_next = emissions[t + 1];
            let mut next_term = [0.0_f32; S];
            for v in 0..S {
                next_term[v] = emit_next[v] * scaled.inv_t + beta_next[v];
            }
            for u in 0..S {
                let mut cand = [NEG_INF_F32; S];
                let mut cand_v = [false; S];
                for v in 0..S {
                    if grammar.trans_allowed(u, v) && beta_next_v[v] {
                        cand[v] = scaled.trans[u][v] + next_term[v];
                        cand_v[v] = true;
                    }
                }
                let (lse, ok) = masked_lse_13(&cand, &cand_v);
                beta_cur[u] = lse;
                beta_cur_v[u] = ok;
            }
        }

        posteriors[t] = normalize_joint_posterior_row(
            &scratch.alpha[t],
            &scratch.alpha_valid[t],
            &beta_cur,
            &beta_cur_v,
        );
        beta_next = beta_cur;
        beta_next_v = beta_cur_v;
    }

    Ok((posteriors, log_z))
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

/// Decoded structural topology class, sorting signal, membrane spans, and calibrated confidence
/// extracted from a legal `pvtopo` CRF path (`C4`).
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedCrfPathMetadata {
    pub primary_class: TopoProteinClass,
    pub sorting_signal: Option<PvTopoSortingSignal>,
    pub alpha_tm_spans: Vec<PvTopoSpan>,
    pub beta_omp_spans: Vec<PvTopoSpan>,
    pub class_confidence: f32,
}

/// Decodes `primary_class`, optional `sorting_signal` (preserving dual `SP+TM`/`SP+OMP`),
/// `alpha_tm_spans`, `beta_omp_spans`, and calibrated `class_confidence` from a legal CRF path.
#[must_use]
pub fn decode_path_metadata(path: &[CrfState], posteriors: &[[f32; S]]) -> DecodedCrfPathMetadata {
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

    let class_confidence =
        compute_class_confidence(path, posteriors, primary_class, sorting_signal);
    DecodedCrfPathMetadata {
        primary_class,
        sorting_signal,
        alpha_tm_spans,
        beta_omp_spans,
        class_confidence,
    }
}

fn compute_class_confidence(
    path: &[CrfState],
    posteriors: &[[f32; S]],
    primary_class: TopoProteinClass,
    sorting_signal: Option<PvTopoSortingSignal>,
) -> f32 {
    if path.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    match primary_class {
        TopoProteinClass::BetaOmp => {
            for (t, &st) in path.iter().enumerate() {
                if st.beta_omp_orientation().is_some() {
                    sum += f64::from(posteriors[t][st.index()]);
                    cnt += 1;
                }
            }
        }
        TopoProteinClass::AlphaTm => {
            for (t, &st) in path.iter().enumerate() {
                if st.alpha_tm_orientation().is_some() {
                    sum += f64::from(posteriors[t][st.index()]);
                    cnt += 1;
                }
            }
        }
        TopoProteinClass::SecSpi
        | TopoProteinClass::SecSpii
        | TopoProteinClass::Tat
        | TopoProteinClass::Mtp
        | TopoProteinClass::Ctp => {
            let prefix = sorting_signal
                .map_or(0, |s| usize::from(s.cleavage_end0))
                .min(path.len());
            for (t, &st) in path.iter().enumerate().take(prefix) {
                sum += f64::from(posteriors[t][st.index()]);
                cnt += 1;
            }
        }
        TopoProteinClass::Globular => {
            for (t, &st) in path.iter().enumerate() {
                sum += f64::from(posteriors[t][st.index()]);
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        return 0.0;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Mean probability is strictly clamped to [0.0, 1.0] before f32 narrowing"
    )]
    {
        (sum / (cnt as f64)).clamp(0.0, 1.0) as f32
    }
}
