//! Zero-Allocation Reusable-Scratch SIMD/WASM Forward Pass & Ensemble Engine for `PVTOPO04` `A1V2`
//! (`pvault_core::biophysics::pvtopo::kernel`, `INV-TOPO-RUST-INFERENCE-1`, `RM-194`).

use super::biophys_1d::{Biophys1dScratch, fill_biophys_1d_from_scratch_aa};
use super::crf::{
    CrfLattice, CrfPotentials, CrfScratch, MAX_EXP_STATES, crf_class_posteriors,
    crf_forward_backward_lattice, crf_posterior_viterbi_canon13, crf_viterbi_decode_lattice,
    decode_path_metadata,
};
use super::format::{
    PvTopoBlockView, PvTopoConfig, PvTopoGlobalCtxView, PvTopoMemberView, PvTopoWeightsView,
};
use super::types::{
    ModalityRegime, PVTOPO_FEATURE_DIM, PVTOPO_MAX_CHANNELS, PVTOPO_MAX_GLOBAL_CTX_BOTTLENECK,
    PVTOPO_MSA_CHANNELS, PVTOPO_NUM_LATENT_CRF_STATES, PVTOPO_STRUCT_3D_CHANNELS,
    PVTOPO_UNKNOWN_AA_U8, PvTopoError, PvTopoInput, PvTopoPrediction, PvTopoSequence,
    neff_to_confidence,
};
use crate::simd::blis_gemm::{
    GemmEpilogue, GemmOutputMode, PackedWeights, gelu_in_place, horizontal_sum_8,
    layer_norm_in_place_eps, matmul_nt_packed_fused, sigmoid_f32,
};

const S_LATENT: usize = PVTOPO_NUM_LATENT_CRF_STATES;
/// L2-cache-resident row tile for pointwise FFN (`144 = 24 * 6` exact `6x16` microkernel rows).
const FFN_TILE_ROWS: usize = 144;

const SLICE_MSA_START: usize = 21;
const IDX_HAS_MSA: usize = 43;
const SLICE_3D_START: usize = 44;
const IDX_HAS_3D: usize = 49;
const SLICE_TAX6_START: usize = 50;
const SLICE_POS_START: usize = 56;
const SLICE_BIOPHYS_START: usize = 61;

/// Reusable flat 1D scratch buffers eliminating per-layer jagged allocations and steady-state
/// heap churn across repeated `PVTOPO04` inferences.
#[derive(Clone, Debug, Default)]
pub struct PvTopoScratch {
    features: Vec<f32>,
    biophys: Biophys1dScratch,
    x: Vec<f32>,
    h: Vec<f32>,
    pw1_hidden: Vec<f32>,
    member_emissions: Vec<[f32; S_LATENT]>,
    emissions_sum: Vec<[f32; S_LATENT]>,
    crf: CrfScratch,
}

impl PvTopoScratch {
    /// Creates an empty reusable scratch workspace.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Releases excess capacity from any internal scratch arena grown beyond `max_retained_len`
    /// residues (used by thread-local scratch pools to prevent outlier long chains from pinning
    /// multi-megabyte buffers permanently).
    pub fn shrink_if_oversized(&mut self, max_retained_len: usize) {
        const NOMINAL_CHANNELS: usize = 128;
        const NOMINAL_EXP_CHANNELS: usize = 256;

        let cap_features = max_retained_len.saturating_mul(PVTOPO_FEATURE_DIM);
        if self.features.capacity() > cap_features {
            self.features.clear();
            self.features.shrink_to_fit();
        }
        self.biophys.shrink_if_oversized(max_retained_len);
        let cap_hidden = max_retained_len.saturating_mul(NOMINAL_CHANNELS);
        if self.x.capacity() > cap_hidden {
            self.x.clear();
            self.x.shrink_to_fit();
        }
        if self.h.capacity() > cap_hidden {
            self.h.clear();
            self.h.shrink_to_fit();
        }
        let cap_pw1 = FFN_TILE_ROWS
            .min(max_retained_len.max(1))
            .saturating_mul(NOMINAL_EXP_CHANNELS);
        if self.pw1_hidden.capacity() > cap_pw1 {
            self.pw1_hidden.clear();
            self.pw1_hidden.shrink_to_fit();
        }
        if self.member_emissions.capacity() > max_retained_len {
            self.member_emissions.clear();
            self.member_emissions.shrink_to_fit();
        }
        if self.emissions_sum.capacity() > max_retained_len {
            self.emissions_sum.clear();
            self.emissions_sum.shrink_to_fit();
        }
        let cap_crf = max_retained_len.saturating_mul(MAX_EXP_STATES);
        if self.crf.backpointers.capacity() > cap_crf {
            self.crf.backpointers.clear();
            self.crf.backpointers.shrink_to_fit();
        }
        if self.crf.alpha.capacity() > cap_crf {
            self.crf.alpha.clear();
            self.crf.alpha.shrink_to_fit();
        }
        if self.crf.alpha_valid.capacity() > cap_crf {
            self.crf.alpha_valid.clear();
            self.crf.alpha_valid.shrink_to_fit();
        }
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

    // 1. Amino acid one-hot [0..21] + compact aa_u8 buffer for biophys_1d
    populate_aa_tokens_and_onehot(input.seq, biophys.aa_buf_mut(), dst)?;

    // 2. MSA channels [21..43] + continuous N_eff confidence [43]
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
    }

    // 3. Full-length non-slab AFDB 3D channels [44..50] with optional N-terminal adversarial masking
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

    // 4. 6-bucket LineageTax6 one-hot [50..56] + saturating N/C-term positional encodings [56..61]
    let tax_col = SLICE_TAX6_START + input.lineage_tax6.index();
    let last_pos = (seq_len - 1) as f32;
    for t in 0..seq_len {
        let base = t * PVTOPO_FEATURE_DIM;
        dst[base + tax_col] = 1.0_f32;
        let pos = t as f32;
        dst[base + SLICE_POS_START] = (pos / 80.0_f32).min(1.0_f32);
        dst[base + SLICE_POS_START + 1] = (-pos / 20.0_f32).exp();
        dst[base + SLICE_POS_START + 2] = (-pos / 60.0_f32).exp();
        dst[base + SLICE_POS_START + 3] = if t == 0 { 1.0_f32 } else { 0.0_f32 };
        dst[base + SLICE_POS_START + 4] = (-(last_pos - pos) / 20.0_f32).exp();
    }

    // 5. 18-ch deterministic pure-Rust 1D biophysical channels [61..79] (zero steady-state alloc)
    fill_biophys_1d_from_scratch_aa(dst, PVTOPO_FEATURE_DIM, SLICE_BIOPHYS_START, biophys);

    Ok(seq_len)
}

/// Populates flat row-major `[L * 79]` `PVTOPO04` input features matching Python `dataset.py` +
/// `biophys_1d.py` bit-for-bit, validating sequence bounds and feature finiteness fail-closed.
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

/// Applies `MaskedGlobalContextGate` `FiLM` (`g_mean`, `g_max` -> `fc1 -> ln -> gelu -> fc2` ->
/// `gamma = 2 * sigmoid(z[0..C])`, `beta = z[C..2*C]`) to `h` and adds the gated result into `x`
/// (`x[t] += h[t] * gamma + beta`), matching `models.py::MaskedGlobalContextGate` bit-for-bit.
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

    // Stack-allocated pooling & FiLM vectors (c <= PVTOPO_MAX_CHANNELS = 1024, bn <= 128).
    let mut ctx = [0.0_f32; (PVTOPO_MAX_CHANNELS as usize) * 2];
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

    let mut mid = [0.0_f32; PVTOPO_MAX_GLOBAL_CTX_BOTTLENECK as usize];
    for j in 0..bn {
        let w_row = &gc.fc1_weight[j * two_c..(j + 1) * two_c];
        mid[j] = dot_row_8(&ctx[..two_c], w_row) + gc.fc1_bias[j];
    }
    layer_norm_in_place_eps(&mut mid[..bn], gc.ln_weight, gc.ln_bias, cfg.layer_norm_eps);
    gelu_in_place(&mut mid[..bn]);

    let mut gamma = [0.0_f32; PVTOPO_MAX_CHANNELS as usize];
    let mut beta = [0.0_f32; PVTOPO_MAX_CHANNELS as usize];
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

    // 1. Fused per-residue depthwise dilated Conv1d (tap-first [K, C]) + LayerNorm while h[t] is L1D-hot.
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

    // 2. L2-resident row-tiled pointwise FFN.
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
            // Overwrite consumed h[r0..r1] tile with pw2 output so Global FiLM operates strictly on h before x + h.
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

fn forward_member_emissions(
    member: &PvTopoMemberView<'_>,
    cfg: PvTopoConfig,
    seq_len: usize,
    scratch: &mut PvTopoScratch,
) {
    run_multiscale_stem_ln_gelu(member, cfg, seq_len, scratch);
    for (b_idx, &dilation) in cfg.active_dilations().iter().enumerate() {
        if let Some(block) = member.block(b_idx) {
            run_dilated_residual_block(block, dilation, cfg, seq_len, scratch);
        }
    }

    // Fused Output LayerNorm + [23, C] linear emission head writing member_emissions & accumulating emissions_sum.
    let c = cfg.channels;
    scratch
        .member_emissions
        .resize(seq_len, [0.0_f32; S_LATENT]);
    for t in 0..seq_len {
        let x_row = &mut scratch.x[t * c..(t + 1) * c];
        layer_norm_in_place_eps(
            x_row,
            member.out_ln_weight,
            member.out_ln_bias,
            cfg.layer_norm_eps,
        );
        let m_dst = &mut scratch.member_emissions[t];
        let sum_dst = &mut scratch.emissions_sum[t];
        for s in 0..S_LATENT {
            let w_row = &member.head_weight[s * c..(s + 1) * c];
            let v = dot_row_8(x_row, w_row) + member.head_bias[s];
            m_dst[s] = v;
            sum_dst[s] += v;
        }
    }
}

fn unpack_member_crf_potentials(
    member: &PvTopoMemberView<'_>,
) -> (
    [f32; S_LATENT],
    [f32; S_LATENT],
    [[f32; S_LATENT]; S_LATENT],
) {
    let mut start_m = [0.0_f32; S_LATENT];
    let mut end_m = [0.0_f32; S_LATENT];
    let mut trans_m = [[0.0_f32; S_LATENT]; S_LATENT];
    for (u, row) in trans_m.iter_mut().enumerate() {
        start_m[u] = member.crf_start_scores[u];
        end_m[u] = member.crf_end_scores[u];
        for (v, dst) in row.iter_mut().enumerate() {
            *dst = member.crf_transitions[u * S_LATENT + v];
        }
    }
    (start_m, end_m, trans_m)
}

/// Runs deterministic single-member or `K`-member `PVTOPO04` ensemble inference on `input`
/// reusing `scratch` with zero steady-state allocations.
///
/// Ensembles `K` members in gauge-invariant probability space (averaging per-member collapsed
/// 13-state marginals and exact 8-class posteriors, followed by canonical 13-state semi-Markov
/// Posterior-Viterbi) to avoid destructive interference across non-identifiable latent sub-state
/// boundaries (`SP_n/h/c`, `Lipo_n/h`, `Tat_n/h/c`).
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
    let temperature = weights.temperatures_f32()[regime.index()];

    scratch.emissions_sum.clear();
    scratch.emissions_sum.resize(seq_len, [0.0_f32; S_LATENT]);
    let mut state_posteriors = vec![[0.0_f32; super::types::PVTOPO_NUM_CRF_STATES]; seq_len];
    let mut class_posteriors = [0.0_f32; 8];
    let mut log_z_sum = 0.0_f64;
    let mut latent_state_path = Vec::new();

    for m_idx in 0..k_members {
        let Some(member) = weights.member(m_idx) else {
            return Err(PvTopoError::InvalidDimensions("missing member view"));
        };
        forward_member_emissions(member, cfg, seq_len, scratch);

        let (start_m, end_m, trans_m) = unpack_member_crf_potentials(member);
        let potentials = CrfPotentials {
            start: &start_m,
            end: &end_m,
            transitions: &trans_m,
        };
        let lattice =
            CrfLattice::with_min_tm_duration(potentials, &grammar, cfg.min_tm_duration_aa);

        let (m_post13, m_log_z) = crf_forward_backward_lattice(
            &scratch.member_emissions,
            &lattice,
            temperature,
            &mut scratch.crf,
        )?;
        for (dst_row, src_row) in state_posteriors.iter_mut().zip(&m_post13) {
            for (d, &s) in dst_row.iter_mut().zip(src_row) {
                *d += s;
            }
        }
        log_z_sum += f64::from(m_log_z);

        let m_cls8 = crf_class_posteriors(&scratch.member_emissions, &lattice, temperature)?;
        for (d, &s) in class_posteriors.iter_mut().zip(&m_cls8) {
            *d += s;
        }

        if k_members == 1 {
            latent_state_path =
                crf_viterbi_decode_lattice(&scratch.member_emissions, &lattice, &mut scratch.crf)?;
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "k_members <= PVTOPO_MAX_MEMBERS (5) fits losslessly in f32"
    )]
    let inv_k = 1.0_f32 / (k_members as f32);
    let mut emissions = vec![[0.0_f32; S_LATENT]; seq_len];
    for (dst, src) in emissions.iter_mut().zip(&scratch.emissions_sum) {
        for s in 0..S_LATENT {
            dst[s] = src[s] * inv_k;
        }
    }
    for row in &mut state_posteriors {
        for p in row.iter_mut() {
            *p *= inv_k;
        }
    }
    for p in &mut class_posteriors {
        *p *= inv_k;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "k_members <= 5 fits losslessly in f64 and log_z_sum/k_members is bounded in f32"
    )]
    let log_z = (log_z_sum / (k_members as f64)) as f32;

    let state_path =
        crf_posterior_viterbi_canon13(&state_posteriors, cfg.min_tm_duration_aa, &mut scratch.crf)?;

    let meta = decode_path_metadata(&state_path, &class_posteriors);
    let cleavage_end0 = meta.sorting_signal.map(|s| s.cleavage_end0);

    Ok(PvTopoPrediction {
        primary_class: meta.primary_class,
        sorting_signal: meta.sorting_signal,
        cleavage_end0,
        alpha_tm_spans: meta.alpha_tm_spans,
        beta_omp_spans: meta.beta_omp_spans,
        state_path,
        latent_state_path,
        state_posteriors,
        emissions,
        class_posteriors,
        regime,
        temperature,
        log_z,
        class_confidence: meta.class_confidence,
    })
}
