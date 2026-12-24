//! Zero-Allocation Reusable-Scratch SIMD/WASM Forward Pass & Ensemble Engine for `PVTOPO05`
//! (`pvault_core::biophysics::pvtopo::kernel`, `INV-TOPO-V5-PROFILE-AND-MOTIF-FEATS-3`,
//! `INV-TOPO-V5-STATE18-CS-DECODE-4`, `INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).

use super::biophys_1d::{
    Biophys1dScratch, fill_biophys_1d_from_scratch_aa, fill_pssm_profile_features_strided,
};
use super::crf::{
    CrfPotentials, CrfScratch, HoistedCrfAutomata, MAX_EXP_STATES,
    collapse_state18_marginals_to_canon13, crf_class_posteriors_hoisted,
    crf_forward_backward_state18_accumulate_hoisted, crf_posterior_viterbi_state18,
    crf_viterbi_decode_hoisted, decode_path_metadata,
};
use super::format::{
    PvTopoBiGruView, PvTopoBlockView, PvTopoConfig, PvTopoGlobalCtxView, PvTopoGrammar,
    PvTopoLocHeadView, PvTopoMemberView, PvTopoWeightsView,
};
use super::types::{
    LOC10_TAX_MASK, LineageTax6, Loc10Prediction, LocMotifSpan, MemAssoc4Prediction,
    ModalityRegime, PVTOPO_FEATURE_DIM, PVTOPO_LINEAGE_TAX6_CHANNELS, PVTOPO_LOC_MOTIF_THRESHOLD,
    PVTOPO_MAX_BIGRU_HIDDEN, PVTOPO_MAX_CHANNELS, PVTOPO_MAX_GLOBAL_CTX_BOTTLENECK,
    PVTOPO_MAX_LOC_HEAD_BOTTLENECK, PVTOPO_MOTIF_WINDOW_AA, PVTOPO_MSA_CHANNELS,
    PVTOPO_NUM_LATENT_CRF_STATES, PVTOPO_NUM_LOC_CLASSES, PVTOPO_NUM_MEM_ASSOC,
    PVTOPO_NUM_STATE18_STATES, PVTOPO_STRUCT_3D_CHANNELS, PVTOPO_UNKNOWN_AA_U8, PvTopoError,
    PvTopoInput, PvTopoPrediction, PvTopoSequence, neff_to_confidence,
};
use crate::simd::blis_gemm::{
    GemmEpilogue, GemmOutputMode, PackedWeights, exp_neg_f32, gelu_in_place, horizontal_sum_8,
    layer_norm_in_place_eps, matmul_nt_packed_fused, sigmoid_f32,
};

const S_LATENT: usize = PVTOPO_NUM_LATENT_CRF_STATES;
const S_STATE18: usize = PVTOPO_NUM_STATE18_STATES;
const TAX6_N: usize = PVTOPO_LINEAGE_TAX6_CHANNELS;
const LOC10_N: usize = PVTOPO_NUM_LOC_CLASSES;
const MEM4_N: usize = PVTOPO_NUM_MEM_ASSOC;
const MAX_TRUNK_DIM: usize = PVTOPO_MAX_CHANNELS as usize;
const MAX_BIGRU_H: usize = PVTOPO_MAX_BIGRU_HIDDEN as usize;
const MAX_LOC_BN: usize = (PVTOPO_MAX_LOC_HEAD_BOTTLENECK as usize) + 1;
const EXP_SUM_FLOOR: f32 = 1.0e-38_f32;

/// L2-cache-resident row tile for pointwise FFN (`144 = 24 * 6` exact `6x16` microkernel rows).
const FFN_TILE_ROWS: usize = 144;

// PVTOPO05 87-channel input feature layout matching constants.py & export_pvtopo.py:
//   [0..21)  21 AA one-hot
//   [21..43) 22 MSA profile
//   [43]      1 continuous N_eff confidence
//   [44..47)  3 partial-missingness-safe PSSM profile channels
//   [47..53)  6 non-slab 3D features (has_3d at 52)
//   [53..59)  6 LineageTax6 one-hot
//   [59..64)  5 saturating positional encodings
//   [64..87) 23 deterministic 1D biophysical channels
const SLICE_MSA_START: usize = 21;
const IDX_HAS_MSA: usize = 43;
const SLICE_PSSM_START: usize = 44;
const SLICE_3D_START: usize = 47;
const IDX_HAS_3D: usize = 52;
const SLICE_TAX6_START: usize = 53;
const SLICE_POS_START: usize = 59;
const SLICE_BIOPHYS_START: usize = 64;

/// Reusable flat 1D scratch buffers eliminating per-layer jagged allocations and steady-state
/// heap churn across repeated `PVTOPO05` inferences.
#[derive(Clone, Debug, Default)]
pub struct PvTopoScratch {
    features: Vec<f32>,
    biophys: Biophys1dScratch,
    x: Vec<f32>,
    h: Vec<f32>,
    pw1_hidden: Vec<f32>,
    gru_gi: Vec<f32>,
    gru_out: Vec<f32>,
    member_emissions: Vec<[f32; S_LATENT]>,
    emissions_sum: Vec<[f32; S_LATENT]>,
    post18_sum: Vec<[f32; S_STATE18]>,
    loc_attn_member: Vec<[f32; LOC10_N]>,
    loc_attn_sum: Vec<[f32; LOC10_N]>,
    loc_pooled: Vec<f32>,
    crf: CrfScratch,
}

fn shrink_vec_if_over<T>(v: &mut Vec<T>, max_cap: usize) {
    if v.capacity() > max_cap {
        v.clear();
        v.shrink_to_fit();
    }
}

impl PvTopoScratch {
    /// Creates an empty reusable scratch workspace.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Releases excess capacity from any internal scratch arena grown beyond `max_retained_len`
    /// residues so outlier long chains do not pin multi-megabyte thread-local buffers permanently.
    pub fn shrink_if_oversized(&mut self, max_retained_len: usize) {
        const NOMINAL_CHANNELS: usize = 128;
        const NOMINAL_EXP_CHANNELS: usize = 256;

        shrink_vec_if_over(
            &mut self.features,
            max_retained_len.saturating_mul(PVTOPO_FEATURE_DIM),
        );
        self.biophys.shrink_if_oversized(max_retained_len);
        let cap_hidden = max_retained_len.saturating_mul(NOMINAL_CHANNELS);
        shrink_vec_if_over(&mut self.x, cap_hidden);
        shrink_vec_if_over(&mut self.h, cap_hidden);
        let cap_pw1 = FFN_TILE_ROWS
            .min(max_retained_len.max(1))
            .saturating_mul(NOMINAL_EXP_CHANNELS);
        shrink_vec_if_over(&mut self.pw1_hidden, cap_pw1);
        shrink_vec_if_over(&mut self.gru_gi, cap_hidden.saturating_mul(3));
        shrink_vec_if_over(&mut self.gru_out, cap_hidden);
        shrink_vec_if_over(&mut self.member_emissions, max_retained_len);
        shrink_vec_if_over(&mut self.emissions_sum, max_retained_len);
        shrink_vec_if_over(&mut self.post18_sum, max_retained_len);
        shrink_vec_if_over(&mut self.loc_attn_member, max_retained_len);
        shrink_vec_if_over(&mut self.loc_attn_sum, max_retained_len);
        shrink_vec_if_over(&mut self.loc_pooled, LOC10_N * NOMINAL_CHANNELS);
        let cap_crf = max_retained_len.saturating_mul(MAX_EXP_STATES);
        shrink_vec_if_over(&mut self.crf.backpointers, cap_crf);
        shrink_vec_if_over(&mut self.crf.alpha, cap_crf);
        shrink_vec_if_over(&mut self.crf.alpha_valid, cap_crf);
    }
}

/// Resolves the active [`ModalityRegime`] for `input` (honoring `regime_override` when set).
#[inline]
#[must_use]
pub fn resolve_modality_regime(input: &PvTopoInput<'_>) -> ModalityRegime {
    if let Some(r) = input.regime_override {
        return r;
    }
    let has_msa = input.msa.is_some_and(|m| m.has_msa_col.iter().any(|&v| v));
    let mask_k = input.adversarial_mask_nterm_3d_aa;
    let has_3d = input.struct_3d.is_some_and(|s| {
        s.has_3d_col
            .iter()
            .enumerate()
            .any(|(i, &v)| v && i >= mask_k)
    });
    ModalityRegime::from_modalities(has_msa, has_3d)
}

fn validate_feature_inputs(input: &PvTopoInput<'_>) -> Result<usize, PvTopoError> {
    let seq_len = input.seq.len();
    if seq_len == 0 {
        return Err(PvTopoError::EmptySequence);
    }
    if seq_len > usize::from(u16::MAX) {
        return Err(PvTopoError::SequenceTooLong {
            len: seq_len,
            max: u16::MAX,
        });
    }
    if let Some(msa) = input.msa {
        if msa.profile_f32.len() != seq_len * PVTOPO_MSA_CHANNELS {
            return Err(PvTopoError::FeatureShapeMismatch {
                modality: "msa.profile_f32",
                actual: msa.profile_f32.len(),
                expected: seq_len * PVTOPO_MSA_CHANNELS,
            });
        }
        if msa.has_msa_col.len() != seq_len {
            return Err(PvTopoError::FeatureShapeMismatch {
                modality: "msa.has_msa_col",
                actual: msa.has_msa_col.len(),
                expected: seq_len,
            });
        }
        if !msa.n_eff.is_finite() || msa.n_eff < 0.0 {
            return Err(PvTopoError::NonFiniteFeature {
                modality: "msa.n_eff",
                index: 0,
            });
        }
    }
    if let Some(s3d) = input.struct_3d {
        if s3d.features_f32.len() != seq_len * PVTOPO_STRUCT_3D_CHANNELS {
            return Err(PvTopoError::FeatureShapeMismatch {
                modality: "struct_3d.features_f32",
                actual: s3d.features_f32.len(),
                expected: seq_len * PVTOPO_STRUCT_3D_CHANNELS,
            });
        }
        if s3d.has_3d_col.len() != seq_len {
            return Err(PvTopoError::FeatureShapeMismatch {
                modality: "struct_3d.has_3d_col",
                actual: s3d.has_3d_col.len(),
                expected: seq_len,
            });
        }
    }
    Ok(seq_len)
}

fn populate_aa_tokens_and_onehot(
    seq: PvTopoSequence<'_>,
    aa_buf: &mut Vec<u8>,
    dst: &mut [f32],
) -> Result<(), PvTopoError> {
    aa_buf.clear();
    aa_buf.reserve(seq.len());
    match seq {
        PvTopoSequence::Residues(res) => {
            for (t, &r) in res.iter().enumerate() {
                let idx = r.as_usize();
                let tok = if idx < 20 {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "idx < 20 strictly fits in u8"
                    )]
                    {
                        idx as u8
                    }
                } else {
                    PVTOPO_UNKNOWN_AA_U8
                };
                aa_buf.push(tok);
                dst[t * PVTOPO_FEATURE_DIM + usize::from(tok)] = 1.0_f32;
            }
        }
        PvTopoSequence::RawAaU8(raw) => {
            for (t, &tok) in raw.iter().enumerate() {
                if tok > PVTOPO_UNKNOWN_AA_U8 {
                    return Err(PvTopoError::InvalidAaToken { pos: t, token: tok });
                }
                aa_buf.push(tok);
                dst[t * PVTOPO_FEATURE_DIM + usize::from(tok)] = 1.0_f32;
            }
        }
    }
    Ok(())
}

fn build_features_with_scratch(
    input: &PvTopoInput<'_>,
    regime: ModalityRegime,
    dst: &mut Vec<f32>,
    biophys: &mut Biophys1dScratch,
) -> Result<usize, PvTopoError> {
    let seq_len = validate_feature_inputs(input)?;
    dst.clear();
    dst.resize(seq_len * PVTOPO_FEATURE_DIM, 0.0_f32);

    // 1. Amino acid one-hot [0..21) + compact aa_u8 buffer for biophys_1d
    populate_aa_tokens_and_onehot(input.seq, biophys.aa_buf_mut(), dst)?;

    // 2. MSA channels [21..43) + continuous N_eff [43] + 3-ch PSSM profile [44..47)
    if regime.use_msa()
        && let Some(msa) = input.msa
    {
        let neff_conf = neff_to_confidence(msa.n_eff);
        for (t, &has_col) in msa.has_msa_col.iter().enumerate() {
            if !has_col {
                continue;
            }
            let src_base = t * PVTOPO_MSA_CHANNELS;
            let dst_base = t * PVTOPO_FEATURE_DIM + SLICE_MSA_START;
            for c in 0..PVTOPO_MSA_CHANNELS {
                let v = msa.profile_f32[src_base + c];
                if !v.is_finite() {
                    return Err(PvTopoError::NonFiniteFeature {
                        modality: "msa.profile_f32",
                        index: src_base + c,
                    });
                }
                dst[dst_base + c] = v;
            }
            dst[t * PVTOPO_FEATURE_DIM + IDX_HAS_MSA] = neff_conf;
        }
        // Strictly match export_pvtopo.py: PSSM channels activate iff feats[:, IDX_HAS_MSA] > 0.0.
        if neff_conf > 0.0_f32 {
            fill_pssm_profile_features_strided(
                msa.profile_f32,
                msa.has_msa_col,
                dst,
                PVTOPO_FEATURE_DIM,
                SLICE_PSSM_START,
                biophys,
            );
        }
    }

    // 3. Full-length non-slab AFDB 3D channels [47..53) with optional N-terminal adversarial masking
    if regime.use_3d()
        && let Some(s3d) = input.struct_3d
    {
        let mask_k = input.adversarial_mask_nterm_3d_aa.min(seq_len);
        for (t, &has_col) in s3d.has_3d_col.iter().enumerate() {
            if !has_col || t < mask_k {
                continue;
            }
            let src_base = t * PVTOPO_STRUCT_3D_CHANNELS;
            let dst_base = t * PVTOPO_FEATURE_DIM + SLICE_3D_START;
            for c in 0..(PVTOPO_STRUCT_3D_CHANNELS - 1) {
                let v = s3d.features_f32[src_base + c];
                if !v.is_finite() {
                    return Err(PvTopoError::NonFiniteFeature {
                        modality: "struct_3d.features_f32",
                        index: src_base + c,
                    });
                }
                dst[dst_base + c] = v;
            }
            dst[t * PVTOPO_FEATURE_DIM + IDX_HAS_3D] = 1.0_f32;
        }
    }

    // 4. 6-bucket LineageTax6 one-hot [53..59) + saturating N/C-term positional encodings [59..64)
    let tax_col = SLICE_TAX6_START + input.lineage_tax6.index();
    #[expect(
        clippy::cast_precision_loss,
        reason = "seq_len <= u16::MAX (65535) fits losslessly in f32 mantissa"
    )]
    let last_pos = (seq_len - 1) as f32;
    for t in 0..seq_len {
        let base = t * PVTOPO_FEATURE_DIM;
        dst[base + tax_col] = 1.0_f32;
        #[expect(
            clippy::cast_precision_loss,
            reason = "residue index t < seq_len <= u16::MAX fits losslessly in f32 mantissa"
        )]
        let pos = t as f32;
        dst[base + SLICE_POS_START] = (pos / 80.0_f32).min(1.0_f32);
        dst[base + SLICE_POS_START + 1] = (-pos / 20.0_f32).exp();
        dst[base + SLICE_POS_START + 2] = (-pos / 60.0_f32).exp();
        dst[base + SLICE_POS_START + 3] = if t == 0 { 1.0_f32 } else { 0.0_f32 };
        dst[base + SLICE_POS_START + 4] = (-(last_pos - pos) / 20.0_f32).exp();
    }

    // 5. 23-ch deterministic pure-Rust 1D biophysical channels [64..87) (zero steady-state alloc)
    fill_biophys_1d_from_scratch_aa(dst, PVTOPO_FEATURE_DIM, SLICE_BIOPHYS_START, biophys);

    Ok(seq_len)
}

/// Populates flat row-major `[L * 87]` `PVTOPO05` input features matching Python `export_pvtopo.py`
/// + `biophys_1d.py` within `< 1e-6`, validating sequence bounds and feature finiteness fail-closed.
pub fn build_features_into(
    input: &PvTopoInput<'_>,
    regime: ModalityRegime,
    dst: &mut Vec<f32>,
) -> Result<usize, PvTopoError> {
    let mut biophys = Biophys1dScratch::default();
    build_features_with_scratch(input, regime, dst, &mut biophys)
}

#[inline]
fn fma_row_8(dst: &mut [f32], src: &[f32], weight: &[f32]) {
    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (sc, sr) = src.as_chunks::<8>();
    let (wc, wr) = weight.as_chunks::<8>();
    let n8 = dc.len().min(sc.len()).min(wc.len());
    for ((dv, sv), wv) in dc[..n8].iter_mut().zip(&sc[..n8]).zip(&wc[..n8]) {
        for i in 0..8 {
            dv[i] = sv[i].mul_add(wv[i], dv[i]);
        }
    }
    for ((dv, &sv), &wv) in dr.iter_mut().zip(sr).zip(wr) {
        *dv = sv.mul_add(wv, *dv);
    }
}

#[inline]
fn fma_scale_row_8(dst: &mut [f32], src: &[f32], scale: f32) {
    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (sc, sr) = src.as_chunks::<8>();
    let n8 = dc.len().min(sc.len());
    for (dv, sv) in dc[..n8].iter_mut().zip(&sc[..n8]) {
        for i in 0..8 {
            dv[i] = sv[i].mul_add(scale, dv[i]);
        }
    }
    for (dv, &sv) in dr.iter_mut().zip(sr) {
        *dv = sv.mul_add(scale, *dv);
    }
}

#[inline]
fn dot_row_8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0_f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    let n8 = ac.len().min(bc.len());
    for (av, bv) in ac[..n8].iter().zip(&bc[..n8]) {
        for i in 0..8 {
            acc[i] = av[i].mul_add(bv[i], acc[i]);
        }
    }
    let mut r = horizontal_sum_8(acc);
    for (&av, &bv) in ar.iter().zip(br) {
        r = av.mul_add(bv, r);
    }
    r
}

struct StemBranchSpec<'a> {
    panels: &'a [[f32; 16]],
    bias: &'a [f32],
    kernel_size: usize,
    out_channels: usize,
    in_channels: usize,
}

fn run_packed_conv1d_branch(
    features: &[f32],
    branch: &StemBranchSpec<'_>,
    seq_len: usize,
    out: &mut [f32],
) {
    let c_out = branch.out_channels;
    let in_d = branch.in_channels;
    let k = branch.kernel_size;
    let pad = (k - 1) / 2;
    let tap_panel_stride = (c_out / 16) * in_d;

    let center_panels = &branch.panels[pad * tap_panel_stride..(pad + 1) * tap_panel_stride];
    matmul_nt_packed_fused(
        &features[..seq_len * in_d],
        PackedWeights::from_panels(center_panels, c_out, in_d),
        Some(branch.bias),
        &mut out[..seq_len * c_out],
        seq_len,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );

    for tap in 0..k {
        if tap == pad {
            continue;
        }
        let tap_panels = &branch.panels[tap * tap_panel_stride..(tap + 1) * tap_panel_stride];
        let w = PackedWeights::from_panels(tap_panels, c_out, in_d);
        if tap > pad {
            let shift = tap - pad;
            if let Some(n_valid) = seq_len.checked_sub(shift)
                && n_valid > 0
            {
                matmul_nt_packed_fused(
                    &features[shift * in_d..(shift + n_valid) * in_d],
                    w,
                    None,
                    &mut out[..n_valid * c_out],
                    n_valid,
                    GemmOutputMode::Accumulate,
                    GemmEpilogue::None,
                );
            }
        } else {
            let offset = pad - tap;
            if let Some(n_valid) = seq_len.checked_sub(offset)
                && n_valid > 0
            {
                matmul_nt_packed_fused(
                    &features[..n_valid * in_d],
                    w,
                    None,
                    &mut out[offset * c_out..(offset + n_valid) * c_out],
                    n_valid,
                    GemmOutputMode::Accumulate,
                    GemmEpilogue::None,
                );
            }
        }
    }
}

fn run_multiscale_stem_ln_gelu(
    member: &PvTopoMemberView<'_>,
    cfg: PvTopoConfig,
    seq_len: usize,
    scratch: &mut PvTopoScratch,
) {
    let c = cfg.channels;
    let half = c / 2;
    let in_d = cfg.input_dim;

    scratch.h.resize(seq_len * c, 0.0_f32);
    let (h_k1, h_k2) = scratch.h[..seq_len * c].split_at_mut(seq_len * half);

    run_packed_conv1d_branch(
        &scratch.features,
        &StemBranchSpec {
            panels: member.stem_k1_panels,
            bias: member.stem_k1_bias,
            kernel_size: cfg.stem_k1,
            out_channels: half,
            in_channels: in_d,
        },
        seq_len,
        h_k1,
    );
    run_packed_conv1d_branch(
        &scratch.features,
        &StemBranchSpec {
            panels: member.stem_k2_panels,
            bias: member.stem_k2_bias,
            kernel_size: cfg.stem_k2,
            out_channels: half,
            in_channels: in_d,
        },
        seq_len,
        h_k2,
    );

    scratch.x.resize(seq_len * c, 0.0_f32);
    for t in 0..seq_len {
        let row = &mut scratch.x[t * c..(t + 1) * c];
        row[..half].copy_from_slice(&h_k1[t * half..(t + 1) * half]);
        row[half..c].copy_from_slice(&h_k2[t * half..(t + 1) * half]);
        layer_norm_in_place_eps(
            row,
            member.stem_ln_weight,
            member.stem_ln_bias,
            cfg.layer_norm_eps,
        );
        gelu_in_place(row);
    }
}

fn apply_global_ctx_and_residual(
    gc: &PvTopoGlobalCtxView<'_>,
    cfg: PvTopoConfig,
    seq_len: usize,
    h: &[f32],
    x: &mut [f32],
) {
    let c = cfg.channels;
    let two_c = 2 * c;
    let bn = cfg.global_ctx_bottleneck;

    let mut ctx = [0.0_f32; MAX_TRUNK_DIM * 2];
    let (g_mean, g_max) = ctx[..two_c].split_at_mut(c);
    g_mean.copy_from_slice(&h[..c]);
    g_max.copy_from_slice(&h[..c]);

    for t in 1..seq_len {
        let row = &h[t * c..(t + 1) * c];
        for j in 0..c {
            g_mean[j] += row[j];
            if row[j] > g_max[j] {
                g_max[j] = row[j];
            }
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "seq_len <= u16::MAX (65535) fits losslessly in f32 mantissa"
    )]
    let inv_len = (seq_len as f32).recip();
    for v in g_mean.iter_mut() {
        *v *= inv_len;
    }

    let mut mid = [0.0_f32; (PVTOPO_MAX_GLOBAL_CTX_BOTTLENECK as usize) + 1];
    for j in 0..bn {
        let w_row = &gc.fc1_weight[j * two_c..(j + 1) * two_c];
        mid[j] = dot_row_8(&ctx[..two_c], w_row) + gc.fc1_bias[j];
    }
    layer_norm_in_place_eps(&mut mid[..bn], gc.ln_weight, gc.ln_bias, cfg.layer_norm_eps);
    gelu_in_place(&mut mid[..bn]);

    let mut gamma = [0.0_f32; MAX_TRUNK_DIM];
    let mut beta = [0.0_f32; MAX_TRUNK_DIM];
    for j in 0..c {
        let w_g = &gc.fc2_weight[j * bn..(j + 1) * bn];
        gamma[j] = 2.0_f32 * sigmoid_f32(dot_row_8(&mid[..bn], w_g) + gc.fc2_bias[j]);
        let w_b = &gc.fc2_weight[(c + j) * bn..(c + j + 1) * bn];
        beta[j] = dot_row_8(&mid[..bn], w_b) + gc.fc2_bias[c + j];
    }

    let gamma_s = &gamma[..c];
    let beta_s = &beta[..c];
    for t in 0..seq_len {
        let h_row = &h[t * c..(t + 1) * c];
        let x_row = &mut x[t * c..(t + 1) * c];
        let (xc, xr) = x_row.as_chunks_mut::<8>();
        let (hc, hr) = h_row.as_chunks::<8>();
        let (gc8, gr8) = gamma_s.as_chunks::<8>();
        let (bc8, br8) = beta_s.as_chunks::<8>();
        let n8 = xc.len().min(hc.len()).min(gc8.len()).min(bc8.len());
        for (((xv, hv), gv), bv) in xc[..n8]
            .iter_mut()
            .zip(&hc[..n8])
            .zip(&gc8[..n8])
            .zip(&bc8[..n8])
        {
            for i in 0..8 {
                xv[i] += hv[i].mul_add(gv[i], bv[i]);
            }
        }
        for (((xv, &hv), &gv), &bv) in xr.iter_mut().zip(hr).zip(gr8).zip(br8) {
            *xv += hv.mul_add(gv, bv);
        }
    }
}

fn run_dilated_residual_block(
    block: &PvTopoBlockView<'_>,
    dilation: usize,
    cfg: PvTopoConfig,
    seq_len: usize,
    scratch: &mut PvTopoScratch,
) {
    let c = cfg.channels;
    let exp_c = c * cfg.expand_ratio;
    let k_blk = cfg.kernel_size;
    let half_k = (k_blk - 1) / 2;

    scratch.h.resize(seq_len * c, 0.0_f32);
    for t in 0..seq_len {
        let h_row = &mut scratch.h[t * c..(t + 1) * c];
        h_row.copy_from_slice(block.dwconv_bias);
        for tap in 0..k_blk {
            let src_t = if tap >= half_k {
                t.checked_add((tap - half_k) * dilation)
                    .filter(|&idx| idx < seq_len)
            } else {
                t.checked_sub((half_k - tap) * dilation)
            };
            if let Some(src_idx) = src_t {
                let x_src = &scratch.x[src_idx * c..(src_idx + 1) * c];
                let w_tap = &block.dwconv_weight[tap * c..(tap + 1) * c];
                fma_row_8(h_row, x_src, w_tap);
            }
        }
        layer_norm_in_place_eps(h_row, block.ln_weight, block.ln_bias, cfg.layer_norm_eps);
    }

    let tile_max = FFN_TILE_ROWS.min(seq_len);
    scratch.pw1_hidden.resize(tile_max * exp_c, 0.0_f32);
    let pw1_w = PackedWeights::from_panels(block.pw1_panels, exp_c, c);
    let pw2_w = PackedWeights::from_panels(block.pw2_panels, c, exp_c);
    let has_gc = block.global_ctx.is_some();

    let mut r0 = 0usize;
    while r0 < seq_len {
        let r1 = (r0 + FFN_TILE_ROWS).min(seq_len);
        let chunk = r1 - r0;
        let hidden_chunk = &mut scratch.pw1_hidden[..chunk * exp_c];

        matmul_nt_packed_fused(
            &scratch.h[r0 * c..r1 * c],
            pw1_w,
            Some(block.pw1_bias),
            hidden_chunk,
            chunk,
            GemmOutputMode::Overwrite,
            GemmEpilogue::GeluExact,
        );

        if has_gc {
            matmul_nt_packed_fused(
                hidden_chunk,
                pw2_w,
                Some(block.pw2_bias),
                &mut scratch.h[r0 * c..r1 * c],
                chunk,
                GemmOutputMode::Overwrite,
                GemmEpilogue::None,
            );
        } else {
            matmul_nt_packed_fused(
                hidden_chunk,
                pw2_w,
                Some(block.pw2_bias),
                &mut scratch.x[r0 * c..r1 * c],
                chunk,
                GemmOutputMode::AccumulateWithBias,
                GemmEpilogue::None,
            );
        }
        r0 = r1;
    }

    if let Some(ref gc) = block.global_ctx {
        apply_global_ctx_and_residual(
            gc,
            cfg,
            seq_len,
            &scratch.h[..seq_len * c],
            &mut scratch.x[..seq_len * c],
        );
    }
}

struct GruDirWeights<'a> {
    w_ih: &'a [f32],
    w_hh: &'a [f32],
    b_ih: &'a [f32],
    b_hh: &'a [f32],
    reverse: bool,
    out_offset: usize,
}

fn run_gru_one_dir(
    input_x: &[f32],
    weights: &GruDirWeights<'_>,
    seq_len: usize,
    in_c: usize,
    h_dim: usize,
    gi_buf: &mut [f32],
    out: &mut [f32],
) {
    let three_h = 3 * h_dim;
    let two_h = 2 * h_dim;
    for pos in 0..seq_len {
        let x_row = &input_x[pos * in_c..(pos + 1) * in_c];
        let gi_row = &mut gi_buf[pos * three_h..(pos + 1) * three_h];
        for gate_idx in 0..three_h {
            let w_row = &weights.w_ih[gate_idx * in_c..(gate_idx + 1) * in_c];
            gi_row[gate_idx] = dot_row_8(x_row, w_row) + weights.b_ih[gate_idx];
        }
    }

    let mut h_state = [0.0_f32; MAX_BIGRU_H];
    let mut gh = [0.0_f32; MAX_BIGRU_H * 3];
    for step in 0..seq_len {
        let pos = if weights.reverse {
            seq_len - 1 - step
        } else {
            step
        };
        let gi = &gi_buf[pos * three_h..(pos + 1) * three_h];
        for gate_idx in 0..three_h {
            let w_row = &weights.w_hh[gate_idx * h_dim..(gate_idx + 1) * h_dim];
            gh[gate_idx] = dot_row_8(&h_state[..h_dim], w_row) + weights.b_hh[gate_idx];
        }
        let dst =
            &mut out[pos * two_h + weights.out_offset..pos * two_h + weights.out_offset + h_dim];
        for idx in 0..h_dim {
            let reset_g = sigmoid_f32(gi[idx] + gh[idx]);
            let update_g = sigmoid_f32(gi[h_dim + idx] + gh[h_dim + idx]);
            let cand_n = reset_g.mul_add(gh[two_h + idx], gi[two_h + idx]).tanh();
            let next_h = (1.0_f32 - update_g).mul_add(cand_n, update_g * h_state[idx]);
            h_state[idx] = next_h;
            dst[idx] = next_h;
        }
    }
}

fn run_bidir_gru(
    gru: &PvTopoBiGruView<'_>,
    cfg: PvTopoConfig,
    seq_len: usize,
    scratch: &mut PvTopoScratch,
) {
    let c = cfg.channels;
    let h_dim = cfg.bigru_hidden;
    let three_h = 3 * h_dim;
    let two_h = 2 * h_dim;
    scratch.gru_gi.resize(seq_len * three_h, 0.0_f32);
    scratch.gru_out.resize(seq_len * two_h, 0.0_f32);

    run_gru_one_dir(
        &scratch.x[..seq_len * c],
        &GruDirWeights {
            w_ih: gru.weight_ih_l0,
            w_hh: gru.weight_hh_l0,
            b_ih: gru.bias_ih_l0,
            b_hh: gru.bias_hh_l0,
            reverse: false,
            out_offset: 0,
        },
        seq_len,
        c,
        h_dim,
        &mut scratch.gru_gi[..seq_len * three_h],
        &mut scratch.gru_out[..seq_len * two_h],
    );
    run_gru_one_dir(
        &scratch.x[..seq_len * c],
        &GruDirWeights {
            w_ih: gru.weight_ih_l0_reverse,
            w_hh: gru.weight_hh_l0_reverse,
            b_ih: gru.bias_ih_l0_reverse,
            b_hh: gru.bias_hh_l0_reverse,
            reverse: true,
            out_offset: h_dim,
        },
        seq_len,
        c,
        h_dim,
        &mut scratch.gru_gi[..seq_len * three_h],
        &mut scratch.gru_out[..seq_len * two_h],
    );

    scratch.x.resize(seq_len * two_h, 0.0_f32);
    scratch.x[..seq_len * two_h].copy_from_slice(&scratch.gru_out[..seq_len * two_h]);
}

/// Evaluates the decoupled `Loc10MemAssocHead` MLP over pooled `[10, D]` attention representations
/// + global `[g_mean, g_max]` + `lineage_tax6` one-hot, returning `(loc10_logits[10], mem4_logits[4])`.
fn eval_loc10_and_memassoc4_mlps(
    loc_head: &PvTopoLocHeadView<'_>,
    cfg: PvTopoConfig,
    lineage_tax6: LineageTax6,
    pooled: &[f32],
    g_mean: &[f32],
    g_max: &[f32],
) -> ([f32; LOC10_N], [f32; MEM4_N]) {
    let d = cfg.trunk_dim();
    let bn = cfg.loc_head_bottleneck;
    let use_gctx = cfg.use_loc_global_ctx();
    let loc_in_dim = cfg.loc_fc1_in_dim();
    let tax_idx = lineage_tax6.index();

    let mut loc_in = [0.0_f32; MAX_TRUNK_DIM * 3 + TAX6_N];
    let mut loc_h = [0.0_f32; MAX_LOC_BN];
    let mut loc10_logits = [0.0_f32; LOC10_N];

    if use_gctx {
        loc_in[d..2 * d].copy_from_slice(&g_mean[..d]);
        loc_in[2 * d..3 * d].copy_from_slice(&g_max[..d]);
        loc_in[3 * d + tax_idx] = 1.0_f32;
    } else {
        loc_in[d + tax_idx] = 1.0_f32;
    }

    for (c, out_logit) in loc10_logits.iter_mut().enumerate() {
        loc_in[..d].copy_from_slice(&pooled[c * d..(c + 1) * d]);
        for j in 0..bn {
            let w_row = &loc_head.loc_fc1_weight[j * loc_in_dim..(j + 1) * loc_in_dim];
            loc_h[j] = dot_row_8(&loc_in[..loc_in_dim], w_row) + loc_head.loc_fc1_bias[j];
        }
        layer_norm_in_place_eps(
            &mut loc_h[..bn],
            loc_head.loc_ln_weight,
            loc_head.loc_ln_bias,
            cfg.layer_norm_eps,
        );
        gelu_in_place(&mut loc_h[..bn]);
        let w_out = &loc_head.loc_out_weight[c * bn..(c + 1) * bn];
        *out_logit = dot_row_8(&loc_h[..bn], w_out) + loc_head.loc_out_bias[c];
    }

    let mem_in_dim = 2 * d + TAX6_N;
    let mut mem_in = [0.0_f32; MAX_TRUNK_DIM * 2 + TAX6_N];
    mem_in[..d].copy_from_slice(&g_mean[..d]);
    mem_in[d..2 * d].copy_from_slice(&g_max[..d]);
    mem_in[2 * d + tax_idx] = 1.0_f32;

    let mut mem_h = [0.0_f32; MAX_LOC_BN];
    for j in 0..bn {
        let w_row = &loc_head.mem_fc1_weight[j * mem_in_dim..(j + 1) * mem_in_dim];
        mem_h[j] = dot_row_8(&mem_in[..mem_in_dim], w_row) + loc_head.mem_fc1_bias[j];
    }
    layer_norm_in_place_eps(
        &mut mem_h[..bn],
        loc_head.mem_ln_weight,
        loc_head.mem_ln_bias,
        cfg.layer_norm_eps,
    );
    gelu_in_place(&mut mem_h[..bn]);

    let mut mem4_logits = [0.0_f32; MEM4_N];
    for (m, out_logit) in mem4_logits.iter_mut().enumerate() {
        let w_row = &loc_head.mem_fc2_weight[m * bn..(m + 1) * bn];
        *out_logit = dot_row_8(&mem_h[..bn], w_row) + loc_head.mem_fc2_bias[m];
    }

    (loc10_logits, mem4_logits)
}

/// Fused post-trunk pass running `out_ln`, 23-state emission head, 10-query attention projection,
/// `g_mean`/`g_max` pooling, attention softmax, and `Loc10MemAssocHead` MLPs in minimal L1D passes.
fn forward_member_trunk_and_heads(
    member: &PvTopoMemberView<'_>,
    cfg: PvTopoConfig,
    seq_len: usize,
    lineage_tax6: LineageTax6,
    scratch: &mut PvTopoScratch,
) -> ([f32; LOC10_N], [f32; MEM4_N]) {
    run_multiscale_stem_ln_gelu(member, cfg, seq_len, scratch);
    for (b_idx, &dilation) in cfg.active_dilations().iter().enumerate() {
        if let Some(block) = member.block(b_idx) {
            run_dilated_residual_block(block, dilation, cfg, seq_len, scratch);
        }
    }
    if let Some(ref gru) = member.gru {
        run_bidir_gru(gru, cfg, seq_len, scratch);
    }

    let d = cfg.trunk_dim();
    let loc_head = &member.loc_head;
    scratch
        .member_emissions
        .resize(seq_len, [0.0_f32; S_LATENT]);
    scratch.loc_attn_member.resize(seq_len, [0.0_f32; LOC10_N]);

    let mut g_mean = [0.0_f32; MAX_TRUNK_DIM];
    let mut g_max = [f32::NEG_INFINITY; MAX_TRUNK_DIM];
    let mut col_max = [f32::NEG_INFINITY; LOC10_N];

    // Pass 1 (L1D-hot over x[t]): out_ln + g_mean/g_max + 23-state head + 10-query attn_proj.
    for t in 0..seq_len {
        let x_row = &mut scratch.x[t * d..(t + 1) * d];
        layer_norm_in_place_eps(
            x_row,
            member.out_ln_weight,
            member.out_ln_bias,
            cfg.layer_norm_eps,
        );
        for j in 0..d {
            let v = x_row[j];
            g_mean[j] += v;
            if v > g_max[j] {
                g_max[j] = v;
            }
        }
        let m_dst = &mut scratch.member_emissions[t];
        let sum_dst = &mut scratch.emissions_sum[t];
        for s in 0..S_LATENT {
            let w_row = &member.head_weight[s * d..(s + 1) * d];
            let v = dot_row_8(x_row, w_row) + member.head_bias[s];
            m_dst[s] = v;
            sum_dst[s] += v;
        }
        let attn_row = &mut scratch.loc_attn_member[t];
        for c in 0..LOC10_N {
            let w_row = &loc_head.attn_proj_weight[c * d..(c + 1) * d];
            let logit = dot_row_8(x_row, w_row) + loc_head.attn_proj_bias[c];
            attn_row[c] = logit;
            if logit > col_max[c] {
                col_max[c] = logit;
            }
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "seq_len <= u16::MAX (65535) fits losslessly in f32 mantissa"
    )]
    let inv_len = (seq_len as f32).recip();
    for v in &mut g_mean[..d] {
        *v *= inv_len;
    }

    // Pass 2: Branchless softmax numerator exp(logit - col_max) & column denominator sums.
    let mut col_sum = [0.0_f32; LOC10_N];
    for row in &mut scratch.loc_attn_member[..seq_len] {
        for c in 0..LOC10_N {
            let w = exp_neg_f32(row[c] - col_max[c]);
            row[c] = w;
            col_sum[c] += w;
        }
    }
    let mut inv_col_sum = [0.0_f32; LOC10_N];
    for c in 0..LOC10_N {
        inv_col_sum[c] = 1.0_f32 / col_sum[c].max(EXP_SUM_FLOOR);
    }

    // Pass 3: Normalize attention weights, accumulate ensemble attention sum, & pool [10, D].
    scratch.loc_pooled.clear();
    scratch.loc_pooled.resize(LOC10_N * d, 0.0_f32);
    for t in 0..seq_len {
        let x_row = &scratch.x[t * d..(t + 1) * d];
        let attn_row = &scratch.loc_attn_member[t];
        let sum_row = &mut scratch.loc_attn_sum[t];
        for c in 0..LOC10_N {
            let w = attn_row[c] * inv_col_sum[c];
            sum_row[c] += w;
            fma_scale_row_8(&mut scratch.loc_pooled[c * d..(c + 1) * d], x_row, w);
        }
    }

    eval_loc10_and_memassoc4_mlps(
        loc_head,
        cfg,
        lineage_tax6,
        &scratch.loc_pooled[..LOC10_N * d],
        &g_mean[..d],
        &g_max[..d],
    )
}

/// Unpacks per-member CRF potentials, applying the $O(1)$ `6×23` `LineageTax6 -> CRF` start prior
/// strictly on legal start states (`INV-TOPO-V5-PROFILE-AND-MOTIF-FEATS-3`).
fn unpack_member_crf_potentials(
    member: &PvTopoMemberView<'_>,
    grammar: &PvTopoGrammar,
    lineage_tax6: LineageTax6,
) -> (
    [f32; S_LATENT],
    [f32; S_LATENT],
    [[f32; S_LATENT]; S_LATENT],
) {
    let tax_row = &member.crf_tax_bias
        [lineage_tax6.index() * S_LATENT..(lineage_tax6.index() + 1) * S_LATENT];
    let mut start_m = [0.0_f32; S_LATENT];
    let mut end_m = [0.0_f32; S_LATENT];
    let mut trans_m = [[0.0_f32; S_LATENT]; S_LATENT];
    for (u, row) in trans_m.iter_mut().enumerate() {
        start_m[u] = if grammar.start_allowed(u) {
            member.crf_start_scores[u] + tax_row[u]
        } else {
            0.0_f32
        };
        end_m[u] = member.crf_end_scores[u];
        for (v, dst) in row.iter_mut().enumerate() {
            *dst = member.crf_transitions[u * S_LATENT + v];
        }
    }
    (start_m, end_m, trans_m)
}

/// Deterministic `W_eff = min(15, L)` top-attended `motif_span` extraction over ensemble-mean
/// attention `A_mean[L, 10]` using `f64` prefix sums (ties broken by smallest start index `i`;
/// suppressed `None` when taxonomy-masked or `loc10_probs[c] < 0.30`).
fn compute_loc10_motif_spans(
    attn_mean: &[[f32; LOC10_N]],
    loc10_probs: &[f32; LOC10_N],
    lineage_tax6: LineageTax6,
    prefix: &mut Vec<f64>,
) -> [Option<LocMotifSpan>; LOC10_N] {
    let seq_len = attn_mean.len();
    let mut spans = [None; LOC10_N];
    if seq_len == 0 {
        return spans;
    }
    let w_eff = PVTOPO_MOTIF_WINDOW_AA.min(seq_len);
    let tax_row = LOC10_TAX_MASK[lineage_tax6.index()];

    for c in 0..LOC10_N {
        if !tax_row[c] || loc10_probs[c] < PVTOPO_LOC_MOTIF_THRESHOLD {
            continue;
        }
        prefix.clear();
        prefix.reserve(seq_len + 1);
        prefix.push(0.0_f64);
        let mut acc = 0.0_f64;
        for row in attn_mean {
            acc += f64::from(row[c]);
            prefix.push(acc);
        }
        let mut best_i = 0usize;
        let mut best_sum = prefix[w_eff] - prefix[0];
        for i in 1..=(seq_len - w_eff) {
            let win_sum = prefix[i + w_eff] - prefix[i];
            if win_sum > best_sum {
                best_sum = win_sum;
                best_i = i;
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "seq_len <= u16::MAX fits losslessly in u32; attention_mass in [0, 1] narrows cleanly to f32"
        )]
        {
            spans[c] = Some(LocMotifSpan {
                start_1based: (best_i + 1) as u32,
                end_1based: (best_i + w_eff) as u32,
                attention_mass: best_sum as f32,
            });
        }
    }
    spans
}

struct EnsembleAccumulators {
    class_posteriors: [f32; 8],
    loc10_prob_sum: [f32; LOC10_N],
    mem4_prob_sum: [f32; MEM4_N],
    log_z_sum: f64,
    latent_state_path: Vec<super::types::LatentCrfState>,
    k_members: usize,
    seq_len: usize,
    min_tm_duration_aa: usize,
    regime: ModalityRegime,
    crf_temp: f32,
    tax6: LineageTax6,
}

fn finalize_ensemble_prediction(
    mut acc: EnsembleAccumulators,
    scratch: &mut PvTopoScratch,
) -> Result<PvTopoPrediction, PvTopoError> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "k_members <= PVTOPO_MAX_MEMBERS (5) fits losslessly in f32"
    )]
    let inv_k = 1.0_f32 / (acc.k_members as f32);
    let seq_len = acc.seq_len;
    let mut emissions = vec![[0.0_f32; S_LATENT]; seq_len];
    for (dst, src) in emissions.iter_mut().zip(&scratch.emissions_sum[..seq_len]) {
        for s in 0..S_LATENT {
            dst[s] = src[s] * inv_k;
        }
    }
    for row in &mut scratch.post18_sum[..seq_len] {
        for p in row.iter_mut() {
            *p *= inv_k;
        }
    }
    for row in &mut scratch.loc_attn_sum[..seq_len] {
        for a in row.iter_mut() {
            *a *= inv_k;
        }
    }
    for p in &mut acc.class_posteriors {
        *p *= inv_k;
    }

    let tax_mask = LOC10_TAX_MASK[acc.tax6.index()];
    let mut loc10_probs = [0.0_f32; LOC10_N];
    for c in 0..LOC10_N {
        loc10_probs[c] = if tax_mask[c] {
            acc.loc10_prob_sum[c] * inv_k
        } else {
            0.0_f32
        };
    }
    let mut mem_assoc4_probs = [0.0_f32; MEM4_N];
    for m in 0..MEM4_N {
        mem_assoc4_probs[m] = acc.mem4_prob_sum[m] * inv_k;
    }

    let motif_spans = compute_loc10_motif_spans(
        &scratch.loc_attn_sum[..seq_len],
        &loc10_probs,
        acc.tax6,
        scratch.biophys.f64_prefix_buf_mut(),
    );

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "k_members <= 5 fits losslessly in f64 and log_z_sum/k_members is bounded in f32"
    )]
    let log_z = (acc.log_z_sum / (acc.k_members as f64)) as f32;

    let (state_path, state18_path) = crf_posterior_viterbi_state18(
        &scratch.post18_sum[..seq_len],
        acc.min_tm_duration_aa,
        &mut scratch.crf,
    )?;
    let (state_posteriors, cs_posteriors) =
        collapse_state18_marginals_to_canon13(&scratch.post18_sum[..seq_len]);

    let meta = decode_path_metadata(&state_path, &acc.class_posteriors);
    let cleavage_end0 = meta.sorting_signal.map(|s| s.cleavage_end0);

    Ok(PvTopoPrediction {
        primary_class: meta.primary_class,
        sorting_signal: meta.sorting_signal,
        cleavage_end0,
        alpha_tm_spans: meta.alpha_tm_spans,
        beta_omp_spans: meta.beta_omp_spans,
        state_path,
        state18_path,
        latent_state_path: acc.latent_state_path,
        state_posteriors,
        cs_posteriors,
        emissions,
        class_posteriors: acc.class_posteriors,
        loc10: Loc10Prediction {
            probs: loc10_probs,
            motif_spans,
        },
        mem_assoc4: MemAssoc4Prediction {
            probs: mem_assoc4_probs,
        },
        regime: acc.regime,
        temperature: acc.crf_temp,
        log_z,
        class_confidence: meta.class_confidence,
    })
}

/// Runs deterministic single-member or `K`-member `PVTOPO05` 4-in-1 trafficking, topology &
/// 10-compartment localization inference on `input`, reusing `scratch` with zero steady-state
/// heap churn.
pub fn infer_pvtopo(
    weights: &PvTopoWeightsView<'_>,
    input: &PvTopoInput<'_>,
    scratch: &mut PvTopoScratch,
) -> Result<PvTopoPrediction, PvTopoError> {
    let regime = resolve_modality_regime(input);
    let seq_len =
        build_features_with_scratch(input, regime, &mut scratch.features, &mut scratch.biophys)?;
    let cfg = weights.config();
    let k_members = weights.num_members();
    let grammar = weights.grammar();
    let r_idx = regime.index();
    let crf_temp = weights.crf_temperatures_f32()[r_idx];
    let loc_temps = weights.loc10_temperatures_f32()[r_idx];
    let mem_temps = weights.memassoc4_temperatures_f32()[r_idx];
    let tax6 = input.lineage_tax6;

    let hoisted = HoistedCrfAutomata::build(&grammar, cfg.min_tm_duration_aa)?;

    scratch.emissions_sum.clear();
    scratch.emissions_sum.resize(seq_len, [0.0_f32; S_LATENT]);
    scratch.post18_sum.clear();
    scratch.post18_sum.resize(seq_len, [0.0_f32; S_STATE18]);
    scratch.loc_attn_sum.clear();
    scratch.loc_attn_sum.resize(seq_len, [0.0_f32; LOC10_N]);

    let mut acc = EnsembleAccumulators {
        class_posteriors: [0.0_f32; 8],
        loc10_prob_sum: [0.0_f32; LOC10_N],
        mem4_prob_sum: [0.0_f32; MEM4_N],
        log_z_sum: 0.0_f64,
        latent_state_path: Vec::new(),
        k_members,
        seq_len,
        min_tm_duration_aa: cfg.min_tm_duration_aa,
        regime,
        crf_temp,
        tax6,
    };

    for m_idx in 0..k_members {
        let Some(member) = weights.member(m_idx) else {
            return Err(PvTopoError::InvalidDimensions("missing member view"));
        };
        let (m_loc_z, m_mem_z) =
            forward_member_trunk_and_heads(member, cfg, seq_len, tax6, scratch);

        for c in 0..LOC10_N {
            acc.loc10_prob_sum[c] += sigmoid_f32(m_loc_z[c] / loc_temps[c]);
        }
        for m in 0..MEM4_N {
            acc.mem4_prob_sum[m] += sigmoid_f32(m_mem_z[m] / mem_temps[m]);
        }

        let (start_m, end_m, trans_m) = unpack_member_crf_potentials(member, &grammar, tax6);
        let potentials = CrfPotentials {
            start: &start_m,
            end: &end_m,
            transitions: &trans_m,
        };

        let m_log_z = crf_forward_backward_state18_accumulate_hoisted(
            &scratch.member_emissions,
            potentials,
            &hoisted,
            crf_temp,
            &mut scratch.crf,
            &mut scratch.post18_sum[..seq_len],
        )?;
        acc.log_z_sum += f64::from(m_log_z);

        let m_cls8 = crf_class_posteriors_hoisted(
            &scratch.member_emissions,
            potentials,
            &grammar,
            &hoisted,
            crf_temp,
        )?;
        for (d, &s) in acc.class_posteriors.iter_mut().zip(&m_cls8) {
            *d += s;
        }

        if k_members == 1 {
            acc.latent_state_path = crf_viterbi_decode_hoisted(
                &scratch.member_emissions,
                potentials,
                &hoisted,
                &mut scratch.crf,
            )?;
        }
    }

    finalize_ensemble_prediction(acc, scratch)
}
