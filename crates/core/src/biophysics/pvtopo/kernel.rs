//! Zero-Allocation Reusable-Scratch SIMD/WASM Forward Pass & Ensemble Engine for `PVTOPO01` `A1`
//! (`pvault_core::biophysics::pvtopo::kernel`, `INV-TOPO-RUST-INFERENCE-1`).

use super::crf::{
    CrfLattice, CrfPotentials, CrfScratch, MAX_EXP_STATES, crf_class_posteriors,
    crf_forward_backward_lattice, crf_viterbi_decode_lattice, decode_path_metadata,
};
use super::format::{PvTopoBlockView, PvTopoConfig, PvTopoMemberView, PvTopoWeightsView};
use super::types::{
    ModalityRegime, PVTOPO_FEATURE_DIM, PVTOPO_MSA_CHANNELS, PVTOPO_NUM_CRF_STATES,
    PVTOPO_STRUCT_3D_CHANNELS, PVTOPO_UNKNOWN_AA_U8, PvTopoError, PvTopoInput, PvTopoPrediction,
    PvTopoSequence,
};
use crate::simd::blis_gemm::{
    GemmEpilogue, GemmOutputMode, PackedWeights, gelu_in_place, horizontal_sum_8,
    layer_norm_in_place_eps, matmul_nt_packed_fused,
};

const S: usize = PVTOPO_NUM_CRF_STATES;
/// L2-cache-resident row tile for pointwise FFN (`144 = 24 * 6` exact `6x16` microkernel rows;
/// `144 * 256 * 4 B = 144 KiB` `pw1_hidden` << `1 MiB` L2 while `pw2` accumulates in-place into
/// `scratch.x` and `n_blk0`-outer `NC=2` keeps `out_sub` = `144 * 32 * 4 B = 18 KiB < 32 KiB` L1D).
const FFN_TILE_ROWS: usize = 144;

const SLICE_MSA_START: usize = 21;
const IDX_HAS_MSA: usize = 43;
const SLICE_3D_START: usize = 44;
const IDX_HAS_3D: usize = 49;
const SLICE_TAX_START: usize = 50;
const SLICE_POS_START: usize = 54;

/// Reusable flat 1D scratch buffers eliminating per-layer jagged allocations and steady-state
/// heap churn across repeated `PVTOPO01` inferences.
#[derive(Clone, Debug, Default)]
pub struct PvTopoScratch {
    features: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    pw1_hidden: Vec<f32>,
    emissions_sum: Vec<[f32; S]>,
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

/// Populates flat row-major `[L * 59]` input features matching `export_pvtopo.py::build_features_from_raw_numpy`
/// bit-for-bit, validating sequence bounds and feature finiteness fail-closed.
pub fn build_features_into(
    input: &PvTopoInput<'_>,
    regime: ModalityRegime,
    dst: &mut Vec<f32>,
) -> Result<usize, PvTopoError> {
    let seq_len = validate_feature_inputs(input)?;
    dst.clear();
    dst.resize(seq_len * PVTOPO_FEATURE_DIM, 0.0_f32);

    // 1. Amino acid one-hot [0..21]
    match input.seq {
        PvTopoSequence::Residues(res) => {
            for (t, &r) in res.iter().enumerate() {
                let idx = r.as_usize();
                let aa = if idx < 20 {
                    idx
                } else {
                    usize::from(PVTOPO_UNKNOWN_AA_U8)
                };
                dst[t * PVTOPO_FEATURE_DIM + aa] = 1.0_f32;
            }
        }
        PvTopoSequence::RawAaU8(raw) => {
            for (t, &tok) in raw.iter().enumerate() {
                if tok > PVTOPO_UNKNOWN_AA_U8 {
                    return Err(PvTopoError::InvalidAaToken { pos: t, token: tok });
                }
                dst[t * PVTOPO_FEATURE_DIM + usize::from(tok)] = 1.0_f32;
            }
        }
    }

    // 2. MSA channels [21..43] + has_msa_col [43]
    if regime.use_msa()
        && let Some(msa) = input.msa
    {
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
            dst[t * PVTOPO_FEATURE_DIM + IDX_HAS_MSA] = 1.0_f32;
        }
    }

    // 3. Full-length AFDB 3D channels [44..50] with optional N-terminal adversarial masking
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

    // 4. Coarse taxonomy one-hot [50..54] + saturating N/C-term positional encodings [54..59]
    let tax_col = SLICE_TAX_START + input.coarse_tax.index();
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

    Ok(seq_len)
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

fn run_stem_conv_ln_gelu(
    member: &PvTopoMemberView<'_>,
    cfg: PvTopoConfig,
    seq_len: usize,
    scratch: &mut PvTopoScratch,
) {
    let c = cfg.channels;
    let in_d = cfg.input_dim;
    let stem_k = cfg.stem_kernel_size;
    let stem_pad = (stem_k - 1) / 2;
    let tap_panel_stride = (c / 16) * in_d;

    scratch.x.resize(seq_len * c, 0.0_f32);

    // Center tap (`tap == stem_pad`, `shift == 0`, covers all `0..seq_len` rows) runs first with
    // `Overwrite` + `stem_conv_bias`, eliminating the separate bias-fill sweep and first-tap `load_out`.
    let center_panels =
        &member.stem_conv_panels[stem_pad * tap_panel_stride..(stem_pad + 1) * tap_panel_stride];
    matmul_nt_packed_fused(
        &scratch.features[..seq_len * in_d],
        PackedWeights::from_panels(center_panels, c, in_d),
        Some(member.stem_conv_bias),
        &mut scratch.x[..seq_len * c],
        seq_len,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );

    for tap in 0..stem_k {
        if tap == stem_pad {
            continue;
        }
        let tap_panels =
            &member.stem_conv_panels[tap * tap_panel_stride..(tap + 1) * tap_panel_stride];
        let w = PackedWeights::from_panels(tap_panels, c, in_d);
        if tap > stem_pad {
            let shift = tap - stem_pad;
            if let Some(n_valid) = seq_len.checked_sub(shift)
                && n_valid > 0
            {
                matmul_nt_packed_fused(
                    &scratch.features[shift * in_d..(shift + n_valid) * in_d],
                    w,
                    None,
                    &mut scratch.x[..n_valid * c],
                    n_valid,
                    GemmOutputMode::Accumulate,
                    GemmEpilogue::None,
                );
            }
        } else {
            let offset = stem_pad - tap;
            if let Some(n_valid) = seq_len.checked_sub(offset)
                && n_valid > 0
            {
                matmul_nt_packed_fused(
                    &scratch.features[..n_valid * in_d],
                    w,
                    None,
                    &mut scratch.x[offset * c..(offset + n_valid) * c],
                    n_valid,
                    GemmOutputMode::Accumulate,
                    GemmEpilogue::None,
                );
            }
        }
    }

    for t in 0..seq_len {
        let row = &mut scratch.x[t * c..(t + 1) * c];
        layer_norm_in_place_eps(
            row,
            member.stem_ln_weight,
            member.stem_ln_bias,
            cfg.layer_norm_eps,
        );
        gelu_in_place(row);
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

    // 2. L2-resident row-tiled pointwise FFN: fused pw1+GELU -> in-place pw2+bias+residual into x.
    let tile_max = FFN_TILE_ROWS.min(seq_len);
    scratch.pw1_hidden.resize(tile_max * exp_c, 0.0_f32);
    let pw1_w = PackedWeights::from_panels(block.pw1_panels, exp_c, c);
    let pw2_w = PackedWeights::from_panels(block.pw2_panels, c, exp_c);

    let mut r0 = 0usize;
    while r0 < seq_len {
        let r1 = (r0 + FFN_TILE_ROWS).min(seq_len);
        let chunk = r1 - r0;
        let h_chunk = &scratch.h[r0 * c..r1 * c];
        let hidden_chunk = &mut scratch.pw1_hidden[..chunk * exp_c];

        matmul_nt_packed_fused(
            h_chunk,
            pw1_w,
            Some(block.pw1_bias),
            hidden_chunk,
            chunk,
            GemmOutputMode::Overwrite,
            GemmEpilogue::GeluExact,
        );
        matmul_nt_packed_fused(
            hidden_chunk,
            pw2_w,
            Some(block.pw2_bias),
            &mut scratch.x[r0 * c..r1 * c],
            chunk,
            GemmOutputMode::AccumulateWithBias,
            GemmEpilogue::None,
        );
        r0 = r1;
    }
}

fn forward_member_accum_emissions(
    member: &PvTopoMemberView<'_>,
    cfg: PvTopoConfig,
    seq_len: usize,
    scratch: &mut PvTopoScratch,
) {
    run_stem_conv_ln_gelu(member, cfg, seq_len, scratch);
    for (b_idx, &dilation) in cfg.active_dilations().iter().enumerate() {
        if let Some(block) = member.block(b_idx) {
            run_dilated_residual_block(block, dilation, cfg, seq_len, scratch);
        }
    }

    // Fused Output LayerNorm + [13, C] linear emission head accumulating into emissions_sum.
    let c = cfg.channels;
    for t in 0..seq_len {
        let x_row = &mut scratch.x[t * c..(t + 1) * c];
        layer_norm_in_place_eps(
            x_row,
            member.out_ln_weight,
            member.out_ln_bias,
            cfg.layer_norm_eps,
        );
        let emit_dst = &mut scratch.emissions_sum[t];
        for (s, dst) in emit_dst.iter_mut().enumerate() {
            let w_row = &member.head_weight[s * c..(s + 1) * c];
            *dst += dot_row_8(x_row, w_row) + member.head_bias[s];
        }
    }
}

/// Runs deterministic single-member or `K`-member `PVTOPO01` ensemble inference on `input`
/// reusing `scratch` with zero steady-state allocations.
pub fn infer_pvtopo(
    weights: &PvTopoWeightsView<'_>,
    input: &PvTopoInput<'_>,
    scratch: &mut PvTopoScratch,
) -> Result<PvTopoPrediction, PvTopoError> {
    let regime = resolve_modality_regime(input);
    let seq_len = build_features_into(input, regime, &mut scratch.features)?;
    let cfg = weights.config();
    let k_members = weights.num_members();

    scratch.emissions_sum.clear();
    scratch.emissions_sum.resize(seq_len, [0.0_f32; S]);
    let mut start_bar = [0.0_f32; S];
    let mut end_bar = [0.0_f32; S];
    let mut trans_bar = [[0.0_f32; S]; S];

    for m_idx in 0..k_members {
        let Some(member) = weights.member(m_idx) else {
            return Err(PvTopoError::InvalidDimensions("missing member view"));
        };
        forward_member_accum_emissions(member, cfg, seq_len, scratch);
        for (u, row) in trans_bar.iter_mut().enumerate() {
            start_bar[u] += member.crf_start_scores[u];
            end_bar[u] += member.crf_end_scores[u];
            for (v, dst) in row.iter_mut().enumerate() {
                *dst += member.crf_transitions[u * S + v];
            }
        }
    }

    let inv_k = 1.0_f32 / (k_members as f32);
    let mut emissions = vec![[0.0_f32; S]; seq_len];
    for (dst, src) in emissions.iter_mut().zip(&scratch.emissions_sum) {
        for s in 0..S {
            dst[s] = src[s] * inv_k;
        }
    }
    for (u, row) in trans_bar.iter_mut().enumerate() {
        start_bar[u] *= inv_k;
        end_bar[u] *= inv_k;
        for dst in row.iter_mut() {
            *dst *= inv_k;
        }
    }

    let grammar = weights.grammar();
    let potentials = CrfPotentials {
        start: &start_bar,
        end: &end_bar,
        transitions: &trans_bar,
    };
    let lattice = CrfLattice::with_min_tm_duration(potentials, &grammar, cfg.min_tm_duration_aa);
    let state_path = crf_viterbi_decode_lattice(&emissions, &lattice, &mut scratch.crf)?;
    let temperature = weights.temperatures_f32()[regime.index()];
    let (state_posteriors, log_z) =
        crf_forward_backward_lattice(&emissions, &lattice, temperature, &mut scratch.crf)?;
    let class_posteriors = crf_class_posteriors(&emissions, &lattice, temperature)?;

    let meta = decode_path_metadata(&state_path, &class_posteriors);
    let cleavage_end0 = meta.sorting_signal.map(|s| s.cleavage_end0);

    Ok(PvTopoPrediction {
        primary_class: meta.primary_class,
        sorting_signal: meta.sorting_signal,
        cleavage_end0,
        alpha_tm_spans: meta.alpha_tm_spans,
        beta_omp_spans: meta.beta_omp_spans,
        state_path,
        state_posteriors,
        emissions,
        regime,
        temperature,
        log_z,
        class_confidence: meta.class_confidence,
    })
}
