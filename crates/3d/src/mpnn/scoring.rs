//! Canonical `ProteinMPNN` / `SolubleMPNN` Scoring Modes (`pvault_3d::mpnn::scoring`):
//!
//! 1. [`unconditional_probs`]: Dauparas et al. (2022) backbone-only `unconditional_probs`
//!    (`mask_bw = 0` everywhere), returning `L × 21` log-probabilities plus encoder/decoder hidden
//!    states (`h_v_enc`, `h_v_dec`) for Wave 3 `ThermoDdgHead`.
//! 2. [`forward_causal`] & [`score_sequence_causal_multi_order`]: Dauparas et al. (2022) explicit
//!    autoregressive `forward(decoding_order)` and deterministic `u64` `SplitMix64` `K`-order
//!    mixture + mean-NLL scoring.
//! 3. [`score_single_mutants_tied_ddg`]: Exact zero-leakage Dutton et al. (2024)
//!    *ProteinMPNN-ddG* binary-tree tied decoding (`work_efficient_decode_last`), computing exact
//!    single-mutant pseudolikelihood log-odds `log P(s_i = a | s_{-i}, X) - log P(s_i = wt_i | s_{-i}, X)`
//!    across all `L * 20` canonical substitutions with literal `0.0` multi-hop self-leakage.

use crate::mpnn::features::{
    compute_knn_edges, extract_initial_edge_embeddings, validate_and_build_indices,
};
use crate::mpnn::format::{DecLayerWeights, MpnnWeightsView};
use crate::mpnn::kernel::{
    EDGE_TILE_RESIDUES, MPNN_MESSAGE_SCALE, MpnnScratch, PackedWeights, TiedTileEdgeMeta,
    accum_vec_in_place, add_scaled_and_layer_norm_in_place, add_self_nbr_in_place,
    apply_ffn_and_norm2, log_softmax_21, matmul_nt_packed, run_edge_mlp_tail_in_place,
    run_edge_mlp_tail_into, run_encoder_layer, write_fused_w1_e_add2, write_fused_w1_e_add3,
};
use crate::mpnn::{
    MPNN_CANONICAL_AA_COUNT, MPNN_VOCAB_SIZE, MpnnBackboneInput, MpnnInputError, MpnnSequenceInput,
    MpnnToken,
};
use pvault_core::types::Residue;

/// Reusable encoded backbone representation produced by the `ProteinMPNN` encoder.
#[derive(Clone, Debug)]
pub struct MpnnEncodedBackbone {
    pub(crate) len: usize,
    pub(crate) k_eff: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) edge_idx: Vec<u32>,
    pub(crate) h_v_enc: Vec<f32>,
    pub(crate) h_e: Vec<f32>,
}

impl MpnnEncodedBackbone {
    /// Number of encoded backbone residues (`L >= 1`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` iff `self.len() == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Effective neighbor count per residue (`min(k_neighbors, L)`).
    #[inline]
    #[must_use]
    pub const fn k_eff(&self) -> usize {
        self.k_eff
    }

    /// Hidden representation width (`D`).
    #[inline]
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Flat `[L * k_eff]` $k$-NN neighbor indices (`0..L`).
    #[inline]
    #[must_use]
    pub fn edge_idx(&self) -> &[u32] {
        &self.edge_idx
    }

    /// Flat `[L * D]` final encoder node representations.
    #[inline]
    #[must_use]
    pub fn h_v_enc(&self) -> &[f32] {
        &self.h_v_enc
    }

    /// Flat `[L * k_eff * D]` final encoder edge representations.
    #[inline]
    #[must_use]
    pub fn h_e(&self) -> &[f32] {
        &self.h_e
    }

    /// Returns `true` iff `[start..end)` is non-empty, within `0..=self.len`, and every
    /// $k$-NN neighbor `edge_idx[i, k]` for `i in start..end` lies strictly inside `start..end`
    /// (`INV-MPNN-CROP-ISOLATION-6`).
    #[must_use]
    pub fn is_range_knn_isolated(&self, start: usize, end: usize) -> bool {
        if start >= end || end > self.len {
            return false;
        }
        let k_eff = self.k_eff;
        for i in start..end {
            for &nbr_u32 in &self.edge_idx[i * k_eff..(i + 1) * k_eff] {
                let nbr = nbr_u32 as usize;
                if nbr < start || nbr >= end {
                    return false;
                }
            }
        }
        true
    }

    /// Extracts an exact translation-invariant sub-slice `[start..end)` of this encoded backbone
    /// iff [`Self::is_range_knn_isolated`] holds, rebasing `edge_idx` by `-start` with `0.0 ULP`
    /// parity against cold [`encode_backbone_with_scratch`] (`INV-MPNN-CROP-ISOLATION-6`).
    #[must_use]
    pub fn slice_isolated(&self, start: usize, end: usize) -> Option<Self> {
        if !self.is_range_knn_isolated(start, end) {
            return None;
        }
        let sub_len = end - start;
        let k_eff = self.k_eff;
        let d = self.hidden_dim;
        let mut edge_idx = Vec::with_capacity(sub_len * k_eff);
        for &nbr_u32 in &self.edge_idx[start * k_eff..end * k_eff] {
            let rel = (nbr_u32 as usize).checked_sub(start)?;
            edge_idx.push(u32::try_from(rel).ok()?);
        }
        Some(Self {
            len: sub_len,
            k_eff,
            hidden_dim: d,
            edge_idx,
            h_v_enc: self.h_v_enc[start * d..end * d].to_vec(),
            h_e: self.h_e[start * k_eff * d..end * k_eff * d].to_vec(),
        })
    }
}

/// Output of [`unconditional_probs`] / [`unconditional_probs_from_encoded`].
#[derive(Clone, Debug)]
pub struct MpnnUnconditionalOutput {
    /// Per-residue normalized log-probabilities over the 21-token Dauparas alphabet.
    pub log_probs: Vec<[f32; MPNN_VOCAB_SIZE]>,
    /// Final encoder node hidden states (`len * hidden_dim`, flat row-major).
    pub h_v_enc: Vec<f32>,
    /// Final unconditional decoder node hidden states (`len * hidden_dim`, flat row-major).
    pub h_v_dec: Vec<f32>,
    pub hidden_dim: usize,
}

/// Output of [`forward_causal`] / [`score_sequence_causal_multi_order`].
#[derive(Clone, Debug)]
pub struct MpnnCausalOutput {
    /// Per-residue normalized log-probabilities (`sum_a exp(lp) == 1.0`).
    /// For `num_orders > 1`, aggregated in probability space via `logsumexp_m(lp_m) - ln(M)`.
    pub log_probs: Vec<[f32; MPNN_VOCAB_SIZE]>,
    /// Mean negative log-likelihood over all residues (for `num_orders > 1`, mean across orders
    /// matching Dauparas `--score_only`).
    pub sequence_nll: f32,
    /// Per-residue mean negative log-likelihood (`-lp_m[i, wt_i]` averaged over decoding orders).
    pub per_residue_nll: Vec<f32>,
}

/// Output of [`score_single_mutants_tied_ddg`] / [`score_single_mutants_tied_ddg_from_encoded`].
#[derive(Clone, Debug)]
pub struct MpnnTiedDdgOutput {
    /// Exact decode-last conditional log-probabilities `log P(s_i = a | s_{-i}, X)`.
    pub log_probs: Vec<[f32; MPNN_VOCAB_SIZE]>,
    /// Exact single-mutant pseudolikelihood log-odds
    /// `log P(s_i = a | s_{-i}, X) - log P(s_i = wt_i | s_{-i}, X)` for canonical
    /// substitutions `a in 0..20` (`A..Y`).
    pub ddg_log_odds: Vec<[f32; MPNN_CANONICAL_AA_COUNT]>,
    /// Wild-type Dauparas token index (`0..=20`) at each position.
    pub wt_tokens: Vec<u8>,
}

/// Encodes a backbone structure through `ProteinFeatures`, `W_e`, and all `EncLayer`s.
pub fn encode_backbone(
    weights: &MpnnWeightsView<'_>,
    input: &MpnnBackboneInput<'_>,
) -> Result<MpnnEncodedBackbone, MpnnInputError> {
    let mut scratch = MpnnScratch::new();
    encode_backbone_with_scratch(weights, input, &mut scratch)
}

/// Encodes a backbone structure using a caller-owned reusable [`MpnnScratch`] buffer.
pub fn encode_backbone_with_scratch(
    weights: &MpnnWeightsView<'_>,
    input: &MpnnBackboneInput<'_>,
    scratch: &mut MpnnScratch,
) -> Result<MpnnEncodedBackbone, MpnnInputError> {
    validate_and_build_indices(input, &mut scratch.residue_idx, &mut scratch.chain_ids)?;
    let len = input.atoms.len();
    let cfg = weights.config();
    let d = cfg.hidden_dim;

    let mut edge_idx = Vec::new();
    let k_eff = compute_knn_edges(input.atoms, cfg.k_neighbors, &mut edge_idx);

    let mut h_e = Vec::new();
    extract_initial_edge_embeddings(weights, input.atoms, &edge_idx, k_eff, scratch, &mut h_e);

    let mut h_v_enc = vec![0.0_f32; len * d];
    for layer in &weights.enc_layers {
        run_encoder_layer(
            layer,
            &edge_idx,
            len,
            k_eff,
            &mut h_v_enc,
            &mut h_e,
            scratch,
        );
    }

    Ok(MpnnEncodedBackbone {
        len,
        k_eff,
        hidden_dim: d,
        edge_idx,
        h_v_enc,
        h_e,
    })
}

fn check_encoded_compat(
    weights: &MpnnWeightsView<'_>,
    encoded: &MpnnEncodedBackbone,
    residues: Option<&[Residue]>,
) -> Result<(), MpnnInputError> {
    if encoded.len == 0 {
        return Err(MpnnInputError::EmptyBackbone);
    }
    let cfg = weights.config();
    if encoded.hidden_dim != cfg.hidden_dim {
        return Err(MpnnInputError::WeightsMismatch {
            expected_dim: cfg.hidden_dim,
            actual_dim: encoded.hidden_dim,
        });
    }
    let expected_k_eff = cfg.k_neighbors.min(encoded.len);
    if encoded.k_eff != expected_k_eff {
        return Err(MpnnInputError::LengthMismatch {
            field: "k_eff",
            expected: expected_k_eff,
            actual: encoded.k_eff,
        });
    }
    if let Some(seq) = residues
        && seq.len() != encoded.len
    {
        return Err(MpnnInputError::LengthMismatch {
            field: "residues",
            expected: encoded.len,
            actual: seq.len(),
        });
    }
    Ok(())
}

/// Computes `W_out(h_v)` followed by `log_softmax` for every residue `0..len`.
fn project_to_log_probs(
    weights: &MpnnWeightsView<'_>,
    h_v: &[f32],
    len: usize,
) -> Vec<[f32; MPNN_VOCAB_SIZE]> {
    let mut logits_flat = vec![0.0_f32; len * MPNN_VOCAB_SIZE];
    matmul_nt_packed(
        h_v,
        PackedWeights::full(&weights.w_out),
        weights.w_out.bias,
        &mut logits_flat,
        len,
        false,
    );
    let mut out = Vec::with_capacity(len);
    for row in logits_flat.as_chunks::<MPNN_VOCAB_SIZE>().0 {
        out.push(log_softmax_21(row));
    }
    out
}

/// Gathers `W_s[token]` for every residue into `h_s_out` (`len * D`).
fn embed_sequence(weights: &MpnnWeightsView<'_>, residues: &[Residue], h_s_out: &mut Vec<f32>) {
    let d = weights.config().hidden_dim;
    let len = residues.len();
    h_s_out.resize(len * d, 0.0);
    for (i, &res) in residues.iter().enumerate() {
        let tok = MpnnToken::from_residue(res).as_usize();
        h_s_out[i * d..(i + 1) * d].copy_from_slice(&weights.w_s[tok * d..(tok + 1) * d]);
    }
}

/// Evaluates one `DecLayer` with `mask_bw = 0` everywhere (`unconditional_probs`).
fn run_unconditional_decoder_layer(
    layer: &DecLayerWeights<'_>,
    encoded: &MpnnEncodedBackbone,
    h_v: &mut [f32],
    scratch: &mut MpnnScratch,
) {
    let len = encoded.len;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    scratch.node_self.resize(len * d, 0.0);
    scratch.node_enc_nbr.resize(len * d, 0.0);
    scratch.dh.resize(len * d, 0.0);
    let max_tile_edges = EDGE_TILE_RESIDUES.min(len) * k_eff;
    scratch.tile_a.resize(max_tile_edges * d, 0.0);
    scratch.tile_b.resize(max_tile_edges * d, 0.0);

    matmul_nt_packed(
        h_v,
        PackedWeights::col_block(&layer.w1, 0, d),
        layer.w1.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        &encoded.h_v_enc,
        PackedWeights::col_block(&layer.w1, 3 * d, d),
        None,
        &mut scratch.node_enc_nbr[..len * d],
        len,
        false,
    );

    let w1_edge = PackedWeights::col_block(&layer.w1, d, d);
    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(len);
        let tile_edges = (q1 - q0) * k_eff;
        let start = q0 * k_eff * d;
        let end = q1 * k_eff * d;
        matmul_nt_packed(
            &encoded.h_e[start..end],
            w1_edge,
            None,
            &mut scratch.tile_a,
            tile_edges,
            false,
        );

        for q in q0..q1 {
            let self_vec = &scratch.node_self[q * d..(q + 1) * d];
            let row_edges = &encoded.edge_idx[q * k_eff..(q + 1) * k_eff];
            for (k, &nbr_u32) in row_edges.iter().enumerate() {
                let j = nbr_u32 as usize;
                let nbr_vec = &scratch.node_enc_nbr[j * d..(j + 1) * d];
                let dst =
                    &mut scratch.tile_a[((q - q0) * k_eff + k) * d..((q - q0) * k_eff + k + 1) * d];
                add_self_nbr_in_place(dst, self_vec, nbr_vec);
            }
        }

        run_edge_mlp_tail_in_place(
            &layer.w2,
            &layer.w3,
            &mut scratch.tile_a,
            &mut scratch.tile_b,
            tile_edges,
        );
        reduce_tile_and_norm1(layer, encoded, q0, q1, h_v, scratch);
        q0 = q1;
    }

    apply_ffn_and_norm2(
        h_v,
        &layer.dense_in,
        &layer.dense_out,
        &layer.norm2,
        len,
        &mut scratch.ffn_hidden,
        &mut scratch.dh,
    );
}

#[inline]
fn reduce_tile_and_norm1(
    layer: &DecLayerWeights<'_>,
    encoded: &MpnnEncodedBackbone,
    q0: usize,
    q1: usize,
    h_v: &mut [f32],
    scratch: &mut MpnnScratch,
) {
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    let inv_scale = MPNN_MESSAGE_SCALE.recip();
    for q in q0..q1 {
        let dh_q = &mut scratch.dh[q * d..(q + 1) * d];
        dh_q.fill(0.0);
        for k in 0..k_eff {
            let msg = &scratch.tile_a[((q - q0) * k_eff + k) * d..((q - q0) * k_eff + k + 1) * d];
            accum_vec_in_place(dh_q, msg);
        }
        let hv_q = &mut h_v[q * d..(q + 1) * d];
        add_scaled_and_layer_norm_in_place(hv_q, dh_q, inv_scale, &layer.norm1);
    }
}

/// Mode 2: Official Dauparas et al. (2022) backbone-only `unconditional_probs` (`mask_bw = 0`).
pub fn unconditional_probs(
    weights: &MpnnWeightsView<'_>,
    input: &MpnnBackboneInput<'_>,
    scratch: &mut MpnnScratch,
) -> Result<MpnnUnconditionalOutput, MpnnInputError> {
    let encoded = encode_backbone_with_scratch(weights, input, scratch)?;
    unconditional_probs_from_encoded(weights, &encoded, scratch)
}

/// Evaluates `unconditional_probs` starting from a pre-encoded backbone.
pub fn unconditional_probs_from_encoded(
    weights: &MpnnWeightsView<'_>,
    encoded: &MpnnEncodedBackbone,
    scratch: &mut MpnnScratch,
) -> Result<MpnnUnconditionalOutput, MpnnInputError> {
    check_encoded_compat(weights, encoded, None)?;
    let mut h_v_dec = encoded.h_v_enc.clone();
    for layer in &weights.dec_layers {
        run_unconditional_decoder_layer(layer, encoded, &mut h_v_dec, scratch);
    }
    let log_probs = project_to_log_probs(weights, &h_v_dec, encoded.len);
    Ok(MpnnUnconditionalOutput {
        log_probs,
        h_v_enc: encoded.h_v_enc.clone(),
        h_v_dec,
        hidden_dim: encoded.hidden_dim,
    })
}

/// Validates that `decoding_order` is a bijection of `0..len` and returns `rank[pos] = order_idx`.
fn build_decoding_ranks(
    len: usize,
    decoding_order: &[usize],
) -> Result<Vec<usize>, MpnnInputError> {
    if decoding_order.len() != len {
        return Err(MpnnInputError::InvalidDecodingOrder);
    }
    let mut rank = vec![usize::MAX; len];
    for (step, &pos) in decoding_order.iter().enumerate() {
        if pos >= len || rank[pos] != usize::MAX {
            return Err(MpnnInputError::InvalidDecodingOrder);
        }
        rank[pos] = step;
    }
    Ok(rank)
}

fn prepare_causal_node_projections(
    layer: &DecLayerWeights<'_>,
    encoded: &MpnnEncodedBackbone,
    h_v: &[f32],
    scratch: &mut MpnnScratch,
) {
    let len = encoded.len;
    let d = encoded.hidden_dim;
    let max_tile_edges = EDGE_TILE_RESIDUES.min(len) * encoded.k_eff;
    scratch.node_self.resize(len * d, 0.0);
    scratch.node_nbr.resize(len * d, 0.0);
    scratch.node_seq.resize(len * d, 0.0);
    scratch.node_enc_nbr.resize(len * d, 0.0);
    scratch.dh.resize(len * d, 0.0);
    scratch.tile_a.resize(max_tile_edges * d, 0.0);
    scratch.tile_b.resize(max_tile_edges * d, 0.0);

    matmul_nt_packed(
        h_v,
        PackedWeights::col_block(&layer.w1, 0, d),
        layer.w1.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        &scratch.h_s[..len * d],
        PackedWeights::col_block(&layer.w1, 2 * d, d),
        None,
        &mut scratch.node_seq[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        h_v,
        PackedWeights::col_block(&layer.w1, 3 * d, d),
        None,
        &mut scratch.node_nbr[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        &encoded.h_v_enc,
        PackedWeights::col_block(&layer.w1, 3 * d, d),
        None,
        &mut scratch.node_enc_nbr[..len * d],
        len,
        false,
    );
    accum_vec_in_place(
        &mut scratch.node_nbr[..len * d],
        &scratch.node_seq[..len * d],
    );
}

/// Evaluates one `DecLayer` under a causal `rank` permutation (`mask_bw = rank[j] < rank[q]`).
fn run_causal_decoder_layer(
    layer: &DecLayerWeights<'_>,
    encoded: &MpnnEncodedBackbone,
    rank: &[usize],
    h_v: &mut [f32],
    scratch: &mut MpnnScratch,
) {
    let len = encoded.len;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    prepare_causal_node_projections(layer, encoded, h_v, scratch);

    let w1_edge = PackedWeights::col_block(&layer.w1, d, d);
    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(len);
        let tile_edges = (q1 - q0) * k_eff;
        let start = q0 * k_eff * d;
        let end = q1 * k_eff * d;
        matmul_nt_packed(
            &encoded.h_e[start..end],
            w1_edge,
            None,
            &mut scratch.tile_a,
            tile_edges,
            false,
        );
        for q in q0..q1 {
            let rank_q = rank[q];
            let self_vec = &scratch.node_self[q * d..(q + 1) * d];
            let row_edges = &encoded.edge_idx[q * k_eff..(q + 1) * k_eff];
            for (k, &nbr_u32) in row_edges.iter().enumerate() {
                let j = nbr_u32 as usize;
                let nbr_vec = if rank[j] < rank_q {
                    &scratch.node_nbr[j * d..(j + 1) * d]
                } else {
                    &scratch.node_enc_nbr[j * d..(j + 1) * d]
                };
                let dst =
                    &mut scratch.tile_a[((q - q0) * k_eff + k) * d..((q - q0) * k_eff + k + 1) * d];
                add_self_nbr_in_place(dst, self_vec, nbr_vec);
            }
        }
        run_edge_mlp_tail_in_place(
            &layer.w2,
            &layer.w3,
            &mut scratch.tile_a,
            &mut scratch.tile_b,
            tile_edges,
        );
        reduce_tile_and_norm1(layer, encoded, q0, q1, h_v, scratch);
        q0 = q1;
    }

    apply_ffn_and_norm2(
        h_v,
        &layer.dense_in,
        &layer.dense_out,
        &layer.norm2,
        len,
        &mut scratch.ffn_hidden,
        &mut scratch.dh,
    );
}

/// Mode 1: Official Dauparas et al. (2022) `ProteinMPNN.forward` with explicit `decoding_order`.
pub fn forward_causal(
    weights: &MpnnWeightsView<'_>,
    input: &MpnnSequenceInput<'_>,
    decoding_order: &[usize],
    scratch: &mut MpnnScratch,
) -> Result<MpnnCausalOutput, MpnnInputError> {
    if input.residues.len() != input.backbone.atoms.len() {
        return Err(MpnnInputError::LengthMismatch {
            field: "residues",
            expected: input.backbone.atoms.len(),
            actual: input.residues.len(),
        });
    }
    let encoded = encode_backbone_with_scratch(weights, &input.backbone, scratch)?;
    forward_causal_from_encoded(weights, &encoded, input.residues, decoding_order, scratch)
}

/// Evaluates `forward_causal` starting from a pre-encoded backbone.
pub fn forward_causal_from_encoded(
    weights: &MpnnWeightsView<'_>,
    encoded: &MpnnEncodedBackbone,
    residues: &[Residue],
    decoding_order: &[usize],
    scratch: &mut MpnnScratch,
) -> Result<MpnnCausalOutput, MpnnInputError> {
    check_encoded_compat(weights, encoded, Some(residues))?;
    let rank = build_decoding_ranks(encoded.len, decoding_order)?;
    embed_sequence(weights, residues, &mut scratch.h_s);

    let mut h_v = encoded.h_v_enc.clone();
    for layer in &weights.dec_layers {
        run_causal_decoder_layer(layer, encoded, &rank, &mut h_v, scratch);
    }
    let log_probs = project_to_log_probs(weights, &h_v, encoded.len);
    let mut per_residue_nll = Vec::with_capacity(encoded.len);
    let mut nll_sum = 0.0_f64;
    for (lp, &res) in log_probs.iter().zip(residues) {
        let tok = MpnnToken::from_residue(res).as_usize();
        let nll = -lp[tok];
        per_residue_nll.push(nll);
        nll_sum += f64::from(nll);
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Mean NLL is finite and bounded in magnitude, safe to narrow f64 -> f32"
    )]
    let sequence_nll = (nll_sum / (encoded.len as f64)) as f32;
    Ok(MpnnCausalOutput {
        log_probs,
        sequence_nll,
        per_residue_nll,
    })
}

/// Platform-independent `u64` `SplitMix64` PRNG for bitwise-deterministic multi-order shuffles
/// across native `x86_64` and `wasm32`.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Unbiased rejection-sampled integer in `0..bound` (strictly `u64` arithmetic).
    #[inline]
    fn gen_range_u64(&mut self, bound: u64) -> u64 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return r % bound;
            }
        }
    }

    fn shuffle_order(&mut self, order: &mut [usize]) {
        for i in (1..order.len()).rev() {
            let bound = (i + 1) as u64;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "gen_range_u64(i + 1) is strictly <= i < order.len() <= usize::MAX"
            )]
            let j = self.gen_range_u64(bound) as usize;
            order.swap(i, j);
        }
    }
}

/// Evaluates `num_orders` deterministic causal decoding orders (`SplitMix64` seeded by `seed`),
/// returning normalized mixture log-probabilities (`logsumexp_m(lp_m) - ln(M)`) and mean-of-orders
/// NLL matching Dauparas `--score_only`.
pub fn score_sequence_causal_multi_order(
    weights: &MpnnWeightsView<'_>,
    input: &MpnnSequenceInput<'_>,
    num_orders: usize,
    seed: u64,
    scratch: &mut MpnnScratch,
) -> Result<MpnnCausalOutput, MpnnInputError> {
    if num_orders == 0 {
        return Err(MpnnInputError::InvalidOrderCount);
    }
    if input.residues.len() != input.backbone.atoms.len() {
        return Err(MpnnInputError::LengthMismatch {
            field: "residues",
            expected: input.backbone.atoms.len(),
            actual: input.residues.len(),
        });
    }
    let encoded = encode_backbone_with_scratch(weights, &input.backbone, scratch)?;
    score_sequence_causal_multi_order_from_encoded(
        weights,
        &encoded,
        input.residues,
        num_orders,
        seed,
        scratch,
    )
}

/// Multi-order causal scoring starting from a pre-encoded backbone.
pub fn score_sequence_causal_multi_order_from_encoded(
    weights: &MpnnWeightsView<'_>,
    encoded: &MpnnEncodedBackbone,
    residues: &[Residue],
    num_orders: usize,
    seed: u64,
    scratch: &mut MpnnScratch,
) -> Result<MpnnCausalOutput, MpnnInputError> {
    if num_orders == 0 {
        return Err(MpnnInputError::InvalidOrderCount);
    }
    check_encoded_compat(weights, encoded, Some(residues))?;
    let len = encoded.len;
    let mut rng = SplitMix64::new(seed);
    let mut order: Vec<usize> = (0..len).collect();

    if num_orders == 1 {
        rng.shuffle_order(&mut order);
        return forward_causal_from_encoded(weights, encoded, residues, &order, scratch);
    }

    // Track per-position per-token logsumexp in f64 for exact mixture normalization.
    let mut max_lp = vec![[f64::NEG_INFINITY; MPNN_VOCAB_SIZE]; len];
    let mut sum_exp = vec![[0.0_f64; MPNN_VOCAB_SIZE]; len];
    let mut nll_accum = vec![0.0_f64; len];

    for _ in 0..num_orders {
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i;
        }
        rng.shuffle_order(&mut order);
        let single = forward_causal_from_encoded(weights, encoded, residues, &order, scratch)?;
        for i in 0..len {
            nll_accum[i] += f64::from(single.per_residue_nll[i]);
            for a in 0..MPNN_VOCAB_SIZE {
                let v = f64::from(single.log_probs[i][a]);
                let prev_max = max_lp[i][a];
                if v > prev_max {
                    if prev_max.is_finite() {
                        sum_exp[i][a] = sum_exp[i][a] * (prev_max - v).exp() + 1.0;
                    } else {
                        sum_exp[i][a] = 1.0;
                    }
                    max_lp[i][a] = v;
                } else {
                    sum_exp[i][a] += (v - prev_max).exp();
                }
            }
        }
    }

    let ln_m = (num_orders as f64).ln();
    let inv_m = (num_orders as f64).recip();
    let mut log_probs = vec![[0.0_f32; MPNN_VOCAB_SIZE]; len];
    let mut per_residue_nll = Vec::with_capacity(len);
    let mut total_nll = 0.0_f64;
    for i in 0..len {
        for a in 0..MPNN_VOCAB_SIZE {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Normalized log-probability in (-inf, 0] narrows safely from f64 to f32"
            )]
            let lp = (max_lp[i][a] + sum_exp[i][a].ln() - ln_m) as f32;
            log_probs[i][a] = lp;
        }
        let mean_nll = nll_accum[i] * inv_m;
        total_nll += mean_nll;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Per-residue mean NLL narrows safely from f64 to f32"
        )]
        per_residue_nll.push(mean_nll as f32);
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Sequence mean NLL narrows safely from f64 to f32"
    )]
    let sequence_nll = (total_nll / (len as f64)) as f32;
    Ok(MpnnCausalOutput {
        log_probs,
        sequence_nll,
        per_residue_nll,
    })
}

/// Binary-tree bit depth `B = ceil(log2(L))` (`0` for `L <= 1`).
#[inline]
#[must_use]
pub const fn tied_tree_bits(len: usize) -> usize {
    if len <= 1 {
        0
    } else {
        (len - 1).ilog2() as usize + 1
    }
}

/// $O(1)$ Dutton et al. (2024) binary-tree LCP level `pair_level(q, p) in 0..=B`.
#[inline]
const fn tied_pair_level(q: usize, p: usize, tree_bits: usize) -> usize {
    if q == p {
        tree_bits
    } else {
        (tree_bits - 1) - (q ^ p).ilog2() as usize
    }
}

/// Returns the canonical strict permutation $\pi^{(\text{target})}$ induced by Dutton et al.
/// (2024)'s binary-tree tied decoding schedule for `target`, placing `target` strictly last.
#[must_use]
pub fn canonical_tied_decoding_order(len: usize, target: usize) -> Vec<usize> {
    let tree_bits = tied_tree_bits(len);
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_unstable_by_key(|&p| (tied_pair_level(p, target, tree_bits), p));
    order
}

/// Scatters tile messages (`msg0_fw` in `tile_c`, `msg0_bw` in `tile_a`) across all `n_levels`
/// into `scratch.dh_levels` via an exact subtraction-free $O((K + B) \cdot D)$ 3-bucket prefix/suffix
/// scan matching `tied_attends_backward(q, p, lv, tree_bits) = (b < lv) || (b > lv && p < q)`.
fn scatter_tied_layer0_tile_prefix_suffix(
    encoded: &MpnnEncodedBackbone,
    q_range: core::ops::Range<usize>,
    tree_bits: usize,
    scratch: &mut MpnnScratch,
) {
    let q0 = q_range.start;
    let len = encoded.len;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    let n_levels = tree_bits + 1;
    let bucket_floats = n_levels * d;

    scratch.tied_l0_all_bw.resize(bucket_floats, 0.0);
    scratch.tied_l0_all_fw.resize(bucket_floats, 0.0);
    scratch.tied_l0_suf_mix.resize(bucket_floats, 0.0);

    for q in q_range {
        let all_bw = &mut scratch.tied_l0_all_bw[..bucket_floats];
        let all_fw = &mut scratch.tied_l0_all_fw[..bucket_floats];
        let suf_mix = &mut scratch.tied_l0_suf_mix[..bucket_floats];
        all_bw.fill(0.0);
        all_fw.fill(0.0);
        suf_mix.fill(0.0);

        for (k, &nbr_u32) in encoded.edge_idx[q * k_eff..(q + 1) * k_eff]
            .iter()
            .enumerate()
        {
            let p = nbr_u32 as usize;
            let b = tied_pair_level(q, p, tree_bits);
            let b_off = b * d;
            let off = ((q - q0) * k_eff + k) * d;
            let msg_fw = &scratch.tile_c[off..off + d];
            let msg_bw = &scratch.tile_a[off..off + d];
            accum_vec_in_place(&mut all_bw[b_off..b_off + d], msg_bw);
            accum_vec_in_place(&mut all_fw[b_off..b_off + d], msg_fw);
            let suf_src = if p < q { msg_bw } else { msg_fw };
            accum_vec_in_place(&mut suf_mix[b_off..b_off + d], suf_src);
        }

        // Forward prefix pass: dh_levels[lv, q] = sum_{b < lv} all_bw[b] + all_fw[lv].
        // Reuse scratch.dh[0..d] as running prefix accumulator (L1D-resident).
        let prefix = &mut scratch.dh[..d];
        prefix.fill(0.0);
        for lv in 0..n_levels {
            let dh_q = &mut scratch.dh_levels[lv * len * d + q * d..lv * len * d + (q + 1) * d];
            let fw_lv = &all_fw[lv * d..(lv + 1) * d];
            let (dc, dr) = dh_q.as_chunks_mut::<8>();
            let (pc, pr) = prefix.as_chunks::<8>();
            let (fc, fr) = fw_lv.as_chunks::<8>();
            let n8 = dc.len().min(pc.len()).min(fc.len());
            for ((dv, pv), fv) in dc[..n8].iter_mut().zip(&pc[..n8]).zip(&fc[..n8]) {
                for i in 0..8 {
                    dv[i] = pv[i] + fv[i];
                }
            }
            for ((dv, &pv), &fv) in dr.iter_mut().zip(pr).zip(fr) {
                *dv = pv + fv;
            }
            accum_vec_in_place(prefix, &all_bw[lv * d..(lv + 1) * d]);
        }

        // Backward suffix pass: dh_levels[lv, q] += sum_{b > lv} suf_mix[b].
        let suffix = &mut scratch.dh[..d];
        suffix.fill(0.0);
        for lv in (0..n_levels).rev() {
            let dh_q = &mut scratch.dh_levels[lv * len * d + q * d..lv * len * d + (q + 1) * d];
            accum_vec_in_place(dh_q, suffix);
            accum_vec_in_place(suffix, &suf_mix[lv * d..(lv + 1) * d]);
        }
    }
}

/// Selects whether Layer-0 tied-ddG assembles forward-only (`h_V_enc`) or backward (`h_V_enc + h_S`)
/// neighbor inputs into `scratch.tile_a`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TiedLayer0Pass {
    Forward,
    Backward,
}

fn fill_tied_layer0_tile_input_from_w1_e(
    encoded: &MpnnEncodedBackbone,
    q_range: core::ops::Range<usize>,
    pass: TiedLayer0Pass,
    scratch: &mut MpnnScratch,
) {
    let q0 = q_range.start;
    let q1 = q_range.end;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    let tile_edges = (q1 - q0) * k_eff;
    let w1_e = &scratch.w1_e_tile[..tile_edges * d];

    for q in q0..q1 {
        let self_vec = &scratch.node_self[q * d..(q + 1) * d];
        for (k, &nbr_u32) in encoded.edge_idx[q * k_eff..(q + 1) * k_eff]
            .iter()
            .enumerate()
        {
            let j = nbr_u32 as usize;
            let off = ((q - q0) * k_eff + k) * d;
            match pass {
                TiedLayer0Pass::Forward => write_fused_w1_e_add2(
                    &mut scratch.tile_a[off..off + d],
                    &w1_e[off..off + d],
                    self_vec,
                    &scratch.node_enc_nbr[j * d..(j + 1) * d],
                ),
                TiedLayer0Pass::Backward => write_fused_w1_e_add3(
                    &mut scratch.tile_a[off..off + d],
                    &w1_e[off..off + d],
                    self_vec,
                    &scratch.node_enc_nbr[j * d..(j + 1) * d],
                    &scratch.node_seq[j * d..(j + 1) * d],
                ),
            }
        }
    }
}

/// Computes `w1_e_tile` ONCE in L2 cache (`<= 196.6 KiB`), then evaluates `msg0_fw` (`tile_c`)
/// and `msg0_bw` (`tile_a` in-place) for tile `q0..q1` and scatters across all `n_levels`
/// (`INV-MPNN-L2-TILE-1`).
fn eval_and_scatter_tied_layer0_tile(
    layer: &DecLayerWeights<'_>,
    encoded: &MpnnEncodedBackbone,
    q_range: core::ops::Range<usize>,
    tree_bits: usize,
    scratch: &mut MpnnScratch,
) {
    let q0 = q_range.start;
    let q1 = q_range.end;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    let tile_edges = (q1 - q0) * k_eff;
    let tile_start = q0 * k_eff * d;
    let tile_end = q1 * k_eff * d;

    matmul_nt_packed(
        &encoded.h_e[tile_start..tile_end],
        PackedWeights::col_block(&layer.w1, d, d),
        None,
        &mut scratch.w1_e_tile[..tile_edges * d],
        tile_edges,
        false,
    );

    // Pass 1: msg0_fw -> scratch.tile_c
    fill_tied_layer0_tile_input_from_w1_e(encoded, q0..q1, TiedLayer0Pass::Forward, scratch);
    run_edge_mlp_tail_into(
        &layer.w2,
        &layer.w3,
        &mut scratch.tile_a,
        &mut scratch.tile_b,
        &mut scratch.tile_c,
        tile_edges,
    );

    // Pass 2: msg0_bw -> scratch.tile_a (in-place ping-pong)
    fill_tied_layer0_tile_input_from_w1_e(encoded, q0..q1, TiedLayer0Pass::Backward, scratch);
    run_edge_mlp_tail_in_place(
        &layer.w2,
        &layer.w3,
        &mut scratch.tile_a,
        &mut scratch.tile_b,
        tile_edges,
    );

    scatter_tied_layer0_tile_prefix_suffix(encoded, q0..q1, tree_bits, scratch);
}

/// Layer 0 of multi-layer tied-ddG: computes `w1_e_tile`, `msg0_fw`, and `msg0_bw` strictly per
/// `B_q <= 8` residue tile (`O(B_q * K * D)` L2-resident scratch), scatters into `dh_levels`,
/// and runs a single L2-tiled batched `apply_ffn_and_norm2` across all `n_levels`
/// (`INV-MPNN-L2-TILE-1`, `INV-MPNN-GEMM-MC-2`).
fn run_tied_decoder_layer0(
    layer: &DecLayerWeights<'_>,
    encoded: &MpnnEncodedBackbone,
    tree_bits: usize,
    scratch: &mut MpnnScratch,
) {
    let len = encoded.len;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    let n_levels = tree_bits + 1;

    scratch.node_self.resize(len * d, 0.0);
    scratch.node_seq.resize(len * d, 0.0);
    scratch.node_enc_nbr.resize(len * d, 0.0);
    scratch.dh.resize(len * d, 0.0);
    scratch.dh_levels.resize(n_levels * len * d, 0.0);

    let max_tile_edges = EDGE_TILE_RESIDUES.min(len) * k_eff;
    scratch.w1_e_tile.resize(max_tile_edges * d, 0.0);
    scratch.tile_a.resize(max_tile_edges * d, 0.0);
    scratch.tile_b.resize(max_tile_edges * d, 0.0);
    scratch.tile_c.resize(max_tile_edges * d, 0.0);

    matmul_nt_packed(
        &encoded.h_v_enc,
        PackedWeights::col_block(&layer.w1, 0, d),
        layer.w1.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        &scratch.h_s[..len * d],
        PackedWeights::col_block(&layer.w1, 2 * d, d),
        None,
        &mut scratch.node_seq[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        &encoded.h_v_enc,
        PackedWeights::col_block(&layer.w1, 3 * d, d),
        None,
        &mut scratch.node_enc_nbr[..len * d],
        len,
        false,
    );

    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(len);
        eval_and_scatter_tied_layer0_tile(layer, encoded, q0..q1, tree_bits, scratch);
        q0 = q1;
    }

    let inv_scale = MPNN_MESSAGE_SCALE.recip();
    scratch.h_v_levels_prev.resize(n_levels * len * d, 0.0);
    for lv in 0..n_levels {
        let lv_base = lv * len * d;
        let hv_lv = &mut scratch.h_v_levels_prev[lv_base..lv_base + len * d];
        hv_lv.copy_from_slice(&encoded.h_v_enc);
        for q in 0..len {
            let dh_q = &scratch.dh_levels[lv_base + q * d..lv_base + (q + 1) * d];
            add_scaled_and_layer_norm_in_place(
                &mut hv_lv[q * d..(q + 1) * d],
                dh_q,
                inv_scale,
                &layer.norm1,
            );
        }
    }
    apply_ffn_and_norm2(
        &mut scratch.h_v_levels_prev[..n_levels * len * d],
        &layer.dense_in,
        &layer.dense_out,
        &layer.norm2,
        n_levels * len,
        &mut scratch.ffn_hidden,
        &mut scratch.dh,
    );
}

/// Fuses `+ node_seq[p]` with a node-major `[lv][p][d] -> [p][lv][d]` scatter into the dead
/// `dh_levels` slab (`INV-MPNN-NODE-MAJOR-VJ-3`), writing sequentially per node `p` so all
/// `n_levels` representations of every neighbor `p` are contiguous in cache.
fn scatter_w1_vj_node_major(
    w1_vj_levels: &[f32],
    node_seq: &[f32],
    w1_vj_by_node: &mut [f32],
    len: usize,
    n_levels: usize,
    d: usize,
) {
    for p in 0..len {
        let seq_p = &node_seq[p * d..(p + 1) * d];
        let (sc, sr) = seq_p.as_chunks::<8>();
        let dst_node_base = p * n_levels * d;
        for lv in 0..n_levels {
            let src_off = (lv * len + p) * d;
            let dst_off = dst_node_base + lv * d;
            let src = &w1_vj_levels[src_off..src_off + d];
            let dst = &mut w1_vj_by_node[dst_off..dst_off + d];
            let (dc, dr) = dst.as_chunks_mut::<8>();
            let (vc, vr) = src.as_chunks::<8>();
            let n8 = dc.len().min(vc.len()).min(sc.len());
            for ((dv, vv), sv) in dc[..n8].iter_mut().zip(&vc[..n8]).zip(&sc[..n8]) {
                for i in 0..8 {
                    dv[i] = vv[i] + sv[i];
                }
            }
            for ((dv, &vv), &sv) in dr.iter_mut().zip(vr).zip(sr) {
                *dv = vv + sv;
            }
        }
    }
}

/// Precomputes `(nbr_idx, pair_lv, p_lt_q)` once per residue tile `q0..q1` so the inner level
/// loop avoids redundant `tied_pair_level` `ilog2` evaluations (`INV-MPNN-L2-TILE-1`).
fn populate_tied_tile_edge_meta(
    encoded: &MpnnEncodedBackbone,
    q_range: core::ops::Range<usize>,
    tree_bits: usize,
    out: &mut [TiedTileEdgeMeta],
) {
    let q0 = q_range.start;
    let k_eff = encoded.k_eff;
    for q in q_range {
        let row_base = (q - q0) * k_eff;
        for (k, &nbr_u32) in encoded.edge_idx[q * k_eff..(q + 1) * k_eff]
            .iter()
            .enumerate()
        {
            let p = nbr_u32 as usize;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "pair_lv <= tree_bits <= usize::BITS <= 64 fits losslessly in u16"
            )]
            let pair_lv = tied_pair_level(q, p, tree_bits) as u16;
            out[row_base + k] = TiedTileEdgeMeta {
                nbr_idx: nbr_u32,
                pair_lv,
                p_lt_q: u8::from(p < q),
                _pad: 0,
            };
        }
    }
}

#[derive(Copy, Clone)]
struct TiedHigherTileCtx {
    lv_start: usize,
    n_levels: usize,
    tree_bits: usize,
    use_w1_e_tile: bool,
}

fn fill_tied_higher_tile_level_input(
    encoded: &MpnnEncodedBackbone,
    q_range: core::ops::Range<usize>,
    lv: usize,
    ctx: TiedHigherTileCtx,
    scratch: &mut MpnnScratch,
) {
    let q0 = q_range.start;
    let q1 = q_range.end;
    let len = encoded.len;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    let tile_edges = (q1 - q0) * k_eff;
    let vi_base = (lv - ctx.lv_start) * len * d;
    let meta = &scratch.tied_edge_meta[..tile_edges];
    let w1_vj_by_node = &scratch.dh_levels[..ctx.n_levels * len * d];

    if ctx.use_w1_e_tile {
        let w1_e = &scratch.w1_e_tile[..tile_edges * d];
        for q in q0..q1 {
            let self_vec = &scratch.w1_vi_levels[vi_base + q * d..vi_base + (q + 1) * d];
            let row_base = (q - q0) * k_eff;
            for k in 0..k_eff {
                let edge_idx = row_base + k;
                let em = meta[edge_idx];
                let p = em.nbr_idx as usize;
                let pair_lv = usize::from(em.pair_lv);
                let attends = pair_lv < lv || (pair_lv > lv && em.p_lt_q != 0);
                let nbr_vec = if attends {
                    let src_lv = if pair_lv < lv { pair_lv } else { lv };
                    let nb = (p * ctx.n_levels + src_lv) * d;
                    &w1_vj_by_node[nb..nb + d]
                } else {
                    &scratch.node_enc_nbr[p * d..(p + 1) * d]
                };
                let off = edge_idx * d;
                write_fused_w1_e_add2(
                    &mut scratch.tile_a[off..off + d],
                    &w1_e[off..off + d],
                    self_vec,
                    nbr_vec,
                );
            }
        }
    } else {
        for q in q0..q1 {
            let self_vec = &scratch.w1_vi_levels[vi_base + q * d..vi_base + (q + 1) * d];
            let row_base = (q - q0) * k_eff;
            for k in 0..k_eff {
                let edge_idx = row_base + k;
                let em = meta[edge_idx];
                let p = em.nbr_idx as usize;
                let pair_lv = usize::from(em.pair_lv);
                let attends = pair_lv < lv || (pair_lv > lv && em.p_lt_q != 0);
                let nbr_vec = if attends {
                    let src_lv = if pair_lv < lv { pair_lv } else { lv };
                    let nb = (p * ctx.n_levels + src_lv) * d;
                    &w1_vj_by_node[nb..nb + d]
                } else {
                    &scratch.node_enc_nbr[p * d..(p + 1) * d]
                };
                let off = edge_idx * d;
                add_self_nbr_in_place(&mut scratch.tile_a[off..off + d], self_vec, nbr_vec);
            }
        }
    }
}

/// Evaluates all active tree levels `lv_start..n_levels` for a single L2-resident residue tile
/// `q0..q1`, computing `w1_e_tile` ONCE when `active_levels > 1` (`INV-MPNN-L2-TILE-1`).
fn eval_tied_higher_tile_all_levels(
    layer: &DecLayerWeights<'_>,
    encoded: &MpnnEncodedBackbone,
    q_range: core::ops::Range<usize>,
    ctx: TiedHigherTileCtx,
    scratch: &mut MpnnScratch,
) {
    let q0 = q_range.start;
    let q1 = q_range.end;
    let len = encoded.len;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    let tile_edges = (q1 - q0) * k_eff;
    let tile_start = q0 * k_eff * d;
    let tile_end = q1 * k_eff * d;
    let inv_scale = MPNN_MESSAGE_SCALE.recip();

    populate_tied_tile_edge_meta(
        encoded,
        q0..q1,
        ctx.tree_bits,
        &mut scratch.tied_edge_meta[..tile_edges],
    );
    if ctx.use_w1_e_tile {
        matmul_nt_packed(
            &encoded.h_e[tile_start..tile_end],
            PackedWeights::col_block(&layer.w1, d, d),
            None,
            &mut scratch.w1_e_tile[..tile_edges * d],
            tile_edges,
            false,
        );
    }

    for lv in ctx.lv_start..ctx.n_levels {
        if !ctx.use_w1_e_tile {
            matmul_nt_packed(
                &encoded.h_e[tile_start..tile_end],
                PackedWeights::col_block(&layer.w1, d, d),
                None,
                &mut scratch.tile_a[..tile_edges * d],
                tile_edges,
                false,
            );
        }
        fill_tied_higher_tile_level_input(encoded, q0..q1, lv, ctx, scratch);
        run_edge_mlp_tail_in_place(
            &layer.w2,
            &layer.w3,
            &mut scratch.tile_a,
            &mut scratch.tile_b,
            tile_edges,
        );

        let lv_base = lv * len * d;
        scratch.h_v_levels_cur[lv_base + q0 * d..lv_base + q1 * d]
            .copy_from_slice(&scratch.h_v_levels_prev[lv_base + q0 * d..lv_base + q1 * d]);
        for q in q0..q1 {
            let dh_q = &mut scratch.dh[..d];
            dh_q.fill(0.0);
            let row_base = (q - q0) * k_eff;
            for k in 0..k_eff {
                let msg = &scratch.tile_a[(row_base + k) * d..(row_base + k + 1) * d];
                accum_vec_in_place(dh_q, msg);
            }
            add_scaled_and_layer_norm_in_place(
                &mut scratch.h_v_levels_cur[lv_base + q * d..lv_base + (q + 1) * d],
                dh_q,
                inv_scale,
                &layer.norm1,
            );
        }
    }
}

/// Evaluates an intermediate (`lv_range = 0..n_levels`) or final (`lv_range = B..=B`) tied-ddG
/// decoder layer reading previous layer node states from `scratch.h_v_levels_prev` using
/// tile-outer streaming (`INV-MPNN-L2-TILE-1`), fused node-major `[p][lv][d]` neighbor projections
/// (`INV-MPNN-NODE-MAJOR-VJ-3`), and a single L2-tiled batched FFN pass (`INV-MPNN-GEMM-MC-2`).
fn run_tied_decoder_higher_layer(
    layer: &DecLayerWeights<'_>,
    encoded: &MpnnEncodedBackbone,
    tree_bits: usize,
    final_level_only: bool,
    scratch: &mut MpnnScratch,
) {
    let len = encoded.len;
    let k_eff = encoded.k_eff;
    let d = encoded.hidden_dim;
    let n_levels = tree_bits + 1;
    let lv_start = if final_level_only { tree_bits } else { 0 };
    let active_levels = n_levels - lv_start;
    let use_w1_e_tile = active_levels > 1;

    scratch.node_seq.resize(len * d, 0.0);
    scratch.node_enc_nbr.resize(len * d, 0.0);
    scratch.w1_vi_levels.resize(active_levels * len * d, 0.0);
    scratch.w1_vj_levels.resize(n_levels * len * d, 0.0);
    scratch.dh_levels.resize(n_levels * len * d, 0.0);

    matmul_nt_packed(
        &scratch.h_s[..len * d],
        PackedWeights::col_block(&layer.w1, 2 * d, d),
        None,
        &mut scratch.node_seq[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        &encoded.h_v_enc,
        PackedWeights::col_block(&layer.w1, 3 * d, d),
        None,
        &mut scratch.node_enc_nbr[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        &scratch.h_v_levels_prev[lv_start * len * d..n_levels * len * d],
        PackedWeights::col_block(&layer.w1, 0, d),
        layer.w1.bias,
        &mut scratch.w1_vi_levels[..active_levels * len * d],
        active_levels * len,
        false,
    );
    matmul_nt_packed(
        &scratch.h_v_levels_prev[..n_levels * len * d],
        PackedWeights::col_block(&layer.w1, 3 * d, d),
        None,
        &mut scratch.w1_vj_levels[..n_levels * len * d],
        n_levels * len,
        false,
    );
    scatter_w1_vj_node_major(
        &scratch.w1_vj_levels[..n_levels * len * d],
        &scratch.node_seq[..len * d],
        &mut scratch.dh_levels[..n_levels * len * d],
        len,
        n_levels,
        d,
    );

    let max_tile_edges = EDGE_TILE_RESIDUES.min(len) * k_eff;
    scratch
        .tied_edge_meta
        .resize(max_tile_edges, TiedTileEdgeMeta::default());
    if use_w1_e_tile {
        scratch.w1_e_tile.resize(max_tile_edges * d, 0.0);
    }
    scratch.tile_a.resize(max_tile_edges * d, 0.0);
    scratch.tile_b.resize(max_tile_edges * d, 0.0);
    scratch.dh.resize(d, 0.0);
    scratch.h_v_levels_cur.resize(n_levels * len * d, 0.0);

    let ctx = TiedHigherTileCtx {
        lv_start,
        n_levels,
        tree_bits,
        use_w1_e_tile,
    };
    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(len);
        eval_tied_higher_tile_all_levels(layer, encoded, q0..q1, ctx, scratch);
        q0 = q1;
    }

    apply_ffn_and_norm2(
        &mut scratch.h_v_levels_cur[lv_start * len * d..n_levels * len * d],
        &layer.dense_in,
        &layer.dense_out,
        &layer.norm2,
        active_levels * len,
        &mut scratch.ffn_hidden,
        &mut scratch.dh,
    );
    core::mem::swap(&mut scratch.h_v_levels_prev, &mut scratch.h_v_levels_cur);
}

/// Mode 3: Exact zero-leakage Dutton et al. (2024) *ProteinMPNN-ddG* binary-tree tied decoding
/// (`work_efficient_decode_last`).
pub fn score_single_mutants_tied_ddg(
    weights: &MpnnWeightsView<'_>,
    input: &MpnnSequenceInput<'_>,
    scratch: &mut MpnnScratch,
) -> Result<MpnnTiedDdgOutput, MpnnInputError> {
    if input.residues.len() != input.backbone.atoms.len() {
        return Err(MpnnInputError::LengthMismatch {
            field: "residues",
            expected: input.backbone.atoms.len(),
            actual: input.residues.len(),
        });
    }
    let encoded = encode_backbone_with_scratch(weights, &input.backbone, scratch)?;
    score_single_mutants_tied_ddg_from_encoded(weights, &encoded, input.residues, scratch)
}

/// Evaluates `score_single_mutants_tied_ddg` starting from a pre-encoded backbone.
pub fn score_single_mutants_tied_ddg_from_encoded(
    weights: &MpnnWeightsView<'_>,
    encoded: &MpnnEncodedBackbone,
    residues: &[Residue],
    scratch: &mut MpnnScratch,
) -> Result<MpnnTiedDdgOutput, MpnnInputError> {
    check_encoded_compat(weights, encoded, Some(residues))?;
    let len = encoded.len;
    let d = encoded.hidden_dim;
    let num_dec = weights.dec_layers.len();
    let tree_bits = tied_tree_bits(len);
    let n_levels = tree_bits + 1;

    embed_sequence(weights, residues, &mut scratch.h_s);

    let final_h_v: Vec<f32> = if num_dec == 1 {
        // 1-layer decoder has zero multi-hop paths: evaluate strictly final level g = B
        // where mask_bw = (p != q) and mask_fw = (p == q).
        scratch.h_v_levels_prev.resize(n_levels * len * d, 0.0);
        for lv in 0..n_levels {
            let base = lv * len * d;
            scratch.h_v_levels_prev[base..base + len * d].copy_from_slice(&encoded.h_v_enc);
        }
        run_tied_decoder_higher_layer(&weights.dec_layers[0], encoded, tree_bits, true, scratch);
        let final_base = tree_bits * len * d;
        scratch.h_v_levels_prev[final_base..final_base + len * d].to_vec()
    } else {
        // Multi-layer decoder: layer 0 via tiled 2-pass scatter, intermediate layers across all
        // levels, and final layer strictly at level g = B.
        run_tied_decoder_layer0(&weights.dec_layers[0], encoded, tree_bits, scratch);
        for li in 1..num_dec {
            let is_final = li + 1 == num_dec;
            run_tied_decoder_higher_layer(
                &weights.dec_layers[li],
                encoded,
                tree_bits,
                is_final,
                scratch,
            );
        }
        let final_base = tree_bits * len * d;
        scratch.h_v_levels_prev[final_base..final_base + len * d].to_vec()
    };

    let log_probs = project_to_log_probs(weights, &final_h_v, len);
    let mut ddg_log_odds = Vec::with_capacity(len);
    let mut wt_tokens = Vec::with_capacity(len);
    for (lp, &res) in log_probs.iter().zip(residues) {
        let wt_tok = MpnnToken::from_residue(res);
        let wt_lp = lp[wt_tok.as_usize()];
        let mut row = [0.0_f32; MPNN_CANONICAL_AA_COUNT];
        for a in 0..MPNN_CANONICAL_AA_COUNT {
            row[a] = lp[a] - wt_lp;
        }
        ddg_log_odds.push(row);
        wt_tokens.push(wt_tok.as_u8());
    }

    Ok(MpnnTiedDdgOutput {
        log_probs,
        ddg_log_odds,
        wt_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tied_tree_schedule_places_every_target_strictly_last() {
        for len in [1usize, 2, 3, 4, 5, 16, 30] {
            for target in 0..len {
                let order = canonical_tied_decoding_order(len, target);
                assert_eq!(order.len(), len);
                assert_eq!(order[len - 1], target);
                let mut seen = vec![false; len];
                for &p in &order {
                    assert!(!seen[p]);
                    seen[p] = true;
                }
            }
        }
    }

    #[test]
    fn splitmix64_shuffles_are_deterministic_permutations() {
        let mut rng_a = SplitMix64::new(0x5EED_CAFE);
        let mut rng_b = SplitMix64::new(0x5EED_CAFE);
        let mut ord_a: Vec<usize> = (0..37).collect();
        let mut ord_b: Vec<usize> = (0..37).collect();
        rng_a.shuffle_order(&mut ord_a);
        rng_b.shuffle_order(&mut ord_b);
        assert_eq!(ord_a, ord_b);
        assert!(build_decoding_ranks(37, &ord_a).is_ok());
    }

    fn build_tiny_mpnn_weights(
        num_dec_layers: usize,
        k_neighbors: usize,
    ) -> crate::mpnn::AlignedWeightsBuf {
        let cfg = crate::mpnn::MpnnConfig {
            hidden_dim: 16,
            pos_emb_dim: 8,
            num_enc_layers: 2,
            num_dec_layers,
            k_neighbors,
            num_rbf: 4,
            max_rel_pos: 8,
            vocab_size: MPNN_VOCAB_SIZE,
        };
        let lens = crate::mpnn::format::canonical_tensor_lengths(cfg);
        let owned: Vec<Vec<f32>> = lens
            .iter()
            .enumerate()
            .map(|(t, &n)| {
                (0..n)
                    .map(|k| (((t * 17 + k * 31) % 29) as f32 - 14.0) * 0.015)
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        crate::mpnn::serialize_mpnn_weights(
            cfg,
            crate::mpnn::MpnnModelKind::ProteinMpnn,
            &refs,
            "MIT License (scoring boundary test)",
        )
        .expect("serialize")
    }

    #[test]
    fn tied_ddg_matches_causal_across_tile_and_tree_boundaries() {
        let wbuf = build_tiny_mpnn_weights(3, 6);
        let weights = wbuf.as_view().expect("view");
        let deg = core::f32::consts::PI / 180.0;
        let mut scratch = MpnnScratch::new();
        for len in [1usize, 7, 8, 9, 17, 33] {
            let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();
            let angles = vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); len];
            let atoms = crate::nerf::synthesize_ideal_backbone(&seq, &angles);
            let bb = MpnnBackboneInput::single_chain(&atoms);
            let encoded = encode_backbone_with_scratch(&weights, &bb, &mut scratch).expect("enc");
            let tied =
                score_single_mutants_tied_ddg_from_encoded(&weights, &encoded, &seq, &mut scratch)
                    .expect("tied");
            let check_pos = [0usize, len / 2, len - 1];
            for pos in check_pos {
                let order = canonical_tied_decoding_order(len, pos);
                let causal =
                    forward_causal_from_encoded(&weights, &encoded, &seq, &order, &mut scratch)
                        .expect("causal");
                for a in 0..MPNN_VOCAB_SIZE {
                    let diff = (tied.log_probs[pos][a] - causal.log_probs[pos][a]).abs();
                    assert!(
                        diff < 2e-5,
                        "len={len} pos={pos} aa={a} tied vs causal diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn encoded_backbone_slice_isolated_matches_cold_encode_bitwise() {
        let wbuf = build_tiny_mpnn_weights(2, 4);
        let weights = wbuf.as_view().expect("view");
        let deg = core::f32::consts::PI / 180.0;
        let core_seq: Vec<Residue> = (0..12).map(|i| Residue::ALL[i % 20]).collect();
        let tail_seq: Vec<Residue> = (0..8).map(|i| Residue::ALL[(i + 5) % 20]).collect();
        let core_atoms = crate::nerf::synthesize_ideal_backbone(
            &core_seq,
            &vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); core_seq.len()],
        );
        let mut tail_atoms = crate::nerf::synthesize_ideal_backbone(
            &tail_seq,
            &vec![(-57.0 * deg, -47.0 * deg, core::f32::consts::PI); tail_seq.len()],
        );
        for a in &mut tail_atoms {
            for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
                pt[0] += 80.0;
            }
        }
        let mut full_atoms = tail_atoms.clone();
        full_atoms.extend_from_slice(&core_atoms);
        let mut scratch = MpnnScratch::new();
        let full_enc = encode_backbone_with_scratch(
            &weights,
            &MpnnBackboneInput::single_chain(&full_atoms),
            &mut scratch,
        )
        .expect("full enc");
        let sliced = full_enc.slice_isolated(8, 20).expect("isolated N-tail");
        let cold = encode_backbone_with_scratch(
            &weights,
            &MpnnBackboneInput::single_chain(&core_atoms),
            &mut scratch,
        )
        .expect("cold enc");
        assert_eq!(sliced.edge_idx(), cold.edge_idx());
        for (a, b) in sliced.h_v_enc().iter().zip(cold.h_v_enc()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in sliced.h_e().iter().zip(cold.h_e()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert!(full_enc.slice_isolated(4, 16).is_none());
    }
}
