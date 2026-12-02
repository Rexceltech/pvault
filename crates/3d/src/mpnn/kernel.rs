//! Pure Safe Rust SIMD-Friendly Zero-Copy Pre-Packed GEMM, Exact GELU, `LayerNorm` & Factored
//! MPNN Layers (`pvault_3d::mpnn::kernel`).
//!
//! Enforces `INV-MPNN-SAFE-WASM-2`, `INV-MPNN-FLAT-SCRATCH-3` (residue-tiled `B_q <= 16`
//! streaming buffers), `INV-MPNN-ALGEBRAIC-GEMM-4` (exact `[D, D]` algebraic `W1`/`W11`
//! factoring), and `PVMPNN01` v2 zero-copy `[N/16][K][16]` + `[N%16][K]` BLIS panel streaming
//! with L1D-resident `MC=36 x KC=128 x NR=16` blocking.

use crate::mpnn::format::{EncLayerWeights, LayerNormWeights, LinearWeights};
#[cfg(test)]
use pvault_core::simd::blis_gemm::{PackedWeights, gelu_exact};
pub(crate) use pvault_core::simd::blis_gemm::{
    exp_neg_f32, finish_layer_norm_eps, gelu_in_place, horizontal_sum_8, layer_norm_in_place_eps,
    matmul_nt_packed,
};

/// Residue tile width for L2-cache-resident edge-MLP streaming (`B_q <= 8`, `8 * 48 = 384 = 64 * 6`
/// exact `6x16` microkernel tiles; `w1_e_tile + tile_a + tile_b + W2 + W3 ~= 716 KiB < 1 MiB` L2).
pub(crate) const EDGE_TILE_RESIDUES: usize = 8;

/// Canonical Dauparas `EncLayer` / `DecLayer` neighbor-sum divisor (`scale = 30.0`).
pub(crate) const MPNN_MESSAGE_SCALE: f32 = 30.0;

/// Canonical `PyTorch` `nn.LayerNorm` epsilon (`1e-5`).
const LAYER_NORM_EPS: f32 = 1e-5;

/// L2-resident FFN row tile (`144 = 24 * 6`; `144 * 512 * 4 B = 295 KiB` `ffn_hidden` +
/// `74 KiB` `dh` + `256 KiB` weights = `625 KiB < 1 MiB` L2 across all `L <= 2,048`).
const FFN_TILE_ROWS: usize = 144;

/// Precomputed per-edge tied-decoder tree metadata for a single residue tile `q0..q1`
/// (`<= 384 * 8 B = 3 KiB` L1D-resident at `B_q = 8, K = 48`).
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct TiedTileEdgeMeta {
    pub(crate) nbr_idx: u32,
    pub(crate) pair_lv: u16,
    pub(crate) p_lt_q: u8,
    pub(crate) _pad: u8,
}

/// Reusable flat 1D scratch workspace eliminating hot-loop heap allocations across MPNN passes.
#[derive(Clone, Debug, Default)]
pub struct MpnnScratch {
    pub(crate) residue_idx: Vec<i64>,
    pub(crate) chain_ids: Vec<u16>,
    pub(crate) cb: Vec<[f32; 3]>,
    pub(crate) pos_lut: Vec<f32>,
    pub(crate) rbf_mu: Vec<f32>,
    pub(crate) rbf_neg_mu_inv_sigma: Vec<f32>,
    pub(crate) rbf_tile: Vec<f32>,
    pub(crate) tile_a: Vec<f32>,
    pub(crate) tile_b: Vec<f32>,
    pub(crate) tile_c: Vec<f32>,
    pub(crate) w1_e_tile: Vec<f32>,
    pub(crate) tied_edge_meta: Vec<TiedTileEdgeMeta>,
    pub(crate) node_self: Vec<f32>,
    pub(crate) node_nbr: Vec<f32>,
    pub(crate) node_seq: Vec<f32>,
    pub(crate) node_enc_nbr: Vec<f32>,
    pub(crate) dh: Vec<f32>,
    pub(crate) ffn_hidden: Vec<f32>,
    pub(crate) h_s: Vec<f32>,
    pub(crate) h_v_levels_prev: Vec<f32>,
    pub(crate) h_v_levels_cur: Vec<f32>,
    pub(crate) dh_levels: Vec<f32>,
    pub(crate) w1_vi_levels: Vec<f32>,
    pub(crate) w1_vj_levels: Vec<f32>,
    pub(crate) tied_l0_all_bw: Vec<f32>,
    pub(crate) tied_l0_all_fw: Vec<f32>,
    pub(crate) tied_l0_suf_mix: Vec<f32>,
    pub(crate) h_v_partner_prev: Vec<f32>,
    pub(crate) h_v_partner_cur: Vec<f32>,
    pub(crate) w1_vi_partner: Vec<f32>,
    pub(crate) w1_vj_partner: Vec<f32>,
    pub(crate) partner_bw_sum: Vec<f32>,
}

impl MpnnScratch {
    /// Creates an empty reusable scratch workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Applies `LayerNorm(D, eps = 1e-5)` in-place over `x` using an 8-lane horizontal mean pass.
#[inline]
pub(crate) fn layer_norm_in_place(x: &mut [f32], norm: &LayerNormWeights<'_>) {
    layer_norm_in_place_eps(x, norm.weight, norm.bias, LAYER_NORM_EPS);
}

#[inline]
fn finish_layer_norm(x: &mut [f32], sum: f32, gamma: &[f32], beta: &[f32]) {
    finish_layer_norm_eps(x, sum, gamma, beta, LAYER_NORM_EPS);
}

/// Fuses `x[i] += residual[i]` into the 8-lane mean-accumulation pass of `LayerNorm(x + residual)`.
#[inline]
pub(crate) fn add_and_layer_norm_in_place(
    x: &mut [f32],
    residual: &[f32],
    norm: &LayerNormWeights<'_>,
) {
    if x.is_empty() {
        return;
    }
    let mut sum8 = [0.0_f32; 8];
    let (xc, xr) = x.as_chunks_mut::<8>();
    let (rc, rr) = residual.as_chunks::<8>();
    let n8 = xc.len().min(rc.len());
    for (xv, rv) in xc[..n8].iter_mut().zip(&rc[..n8]) {
        for i in 0..8 {
            let v = xv[i] + rv[i];
            xv[i] = v;
            sum8[i] += v;
        }
    }
    let mut sum = horizontal_sum_8(sum8);
    for (xv, &rv) in xr.iter_mut().zip(rr) {
        let v = *xv + rv;
        *xv = v;
        sum += v;
    }
    finish_layer_norm(x, sum, norm.weight, norm.bias);
}

/// Fuses `x[i] += dh[i] * scale` directly into the 8-lane mean pass of `LayerNorm`, eliminating
/// two redundant memory sweeps per residue in encoder, decoder, and tied-ddG message reductions.
#[inline]
pub(crate) fn add_scaled_and_layer_norm_in_place(
    x: &mut [f32],
    dh: &[f32],
    scale: f32,
    norm: &LayerNormWeights<'_>,
) {
    if x.is_empty() {
        return;
    }
    let mut sum8 = [0.0_f32; 8];
    let (xc, xr) = x.as_chunks_mut::<8>();
    let (dc, dr) = dh.as_chunks::<8>();
    let n8 = xc.len().min(dc.len());
    for (xv, dv) in xc[..n8].iter_mut().zip(&dc[..n8]) {
        for i in 0..8 {
            let v = dv[i].mul_add(scale, xv[i]);
            xv[i] = v;
            sum8[i] += v;
        }
    }
    let mut sum = horizontal_sum_8(sum8);
    for (xv, &dv) in xr.iter_mut().zip(dr) {
        let v = dv.mul_add(scale, *xv);
        *xv = v;
        sum += v;
    }
    finish_layer_norm(x, sum, norm.weight, norm.bias);
}

/// 8-wide chunked `dst[i] += src[i]`.
#[inline]
pub(crate) fn accum_vec_in_place(dst: &mut [f32], src: &[f32]) {
    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (sc, sr) = src.as_chunks::<8>();
    let n8 = dc.len().min(sc.len());
    for (dv, sv) in dc[..n8].iter_mut().zip(&sc[..n8]) {
        for i in 0..8 {
            dv[i] += sv[i];
        }
    }
    for (dv, &sv) in dr.iter_mut().zip(sr) {
        *dv += sv;
    }
}

/// 8-wide chunked `dst[i] += a[i] + b[i]`.
#[inline]
pub(crate) fn add_self_nbr_in_place(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    let n8 = dc.len().min(ac.len()).min(bc.len());
    for ((dv, av), bv) in dc[..n8].iter_mut().zip(&ac[..n8]).zip(&bc[..n8]) {
        for i in 0..8 {
            dv[i] += av[i] + bv[i];
        }
    }
    for ((dv, &av), &bv) in dr.iter_mut().zip(ar).zip(br) {
        *dv += av + bv;
    }
}

/// Zero-`memcpy` fused 8-wide `dst[i] = base[i] + a[i] + b[i]` (eliminates `w1_e_cache` copy).
#[inline]
pub(crate) fn write_fused_w1_e_add2(dst: &mut [f32], base: &[f32], a: &[f32], b: &[f32]) {
    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (ec, er) = base.as_chunks::<8>();
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    let n8 = dc.len().min(ec.len()).min(ac.len()).min(bc.len());
    for (((dv, ev), av), bv) in dc[..n8]
        .iter_mut()
        .zip(&ec[..n8])
        .zip(&ac[..n8])
        .zip(&bc[..n8])
    {
        for i in 0..8 {
            dv[i] = ev[i] + av[i] + bv[i];
        }
    }
    for (((dv, &ev), &av), &bv) in dr.iter_mut().zip(er).zip(ar).zip(br) {
        *dv = ev + av + bv;
    }
}

/// Zero-`memcpy` fused 8-wide `dst[i] = base[i] + a[i] + b[i] + c[i]`.
#[inline]
pub(crate) fn write_fused_w1_e_add3(
    dst: &mut [f32],
    base: &[f32],
    a: &[f32],
    b: &[f32],
    c: &[f32],
) {
    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (ec, er) = base.as_chunks::<8>();
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    let (cc, cr) = c.as_chunks::<8>();
    let n8 = dc
        .len()
        .min(ec.len())
        .min(ac.len())
        .min(bc.len())
        .min(cc.len());
    for ((((dv, ev), av), bv), cv) in dc[..n8]
        .iter_mut()
        .zip(&ec[..n8])
        .zip(&ac[..n8])
        .zip(&bc[..n8])
        .zip(&cc[..n8])
    {
        for i in 0..8 {
            dv[i] = ev[i] + av[i] + bv[i] + cv[i];
        }
    }
    for ((((dv, &ev), &av), &bv), &cv) in dr.iter_mut().zip(er).zip(ar).zip(br).zip(cr) {
        *dv = ev + av + bv + cv;
    }
}

/// Numerically stable `log_softmax` over a 21-token logit vector.
#[inline]
#[must_use]
pub(crate) fn log_softmax_21(logits: &[f32; 21]) -> [f32; 21] {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0_f32;
    for &v in logits {
        sum_exp += (v - max_v).exp();
    }
    let lse = max_v + sum_exp.ln();
    let mut out = [0.0_f32; 21];
    for (dst, &v) in out.iter_mut().zip(logits) {
        *dst = v - lse;
    }
    out
}

/// Applies `PositionWiseFeedForward`: `W_out(GELU(W_in(h_v)))` over `len` nodes in L2-resident
/// `FFN_TILE_ROWS = 144` chunks (`INV-MPNN-GEMM-MC-2`), adding residual into `h_v` and normalizing
/// via `norm2`.
pub(crate) fn apply_ffn_and_norm2(
    h_v: &mut [f32],
    dense_in: &LinearWeights<'_>,
    dense_out: &LinearWeights<'_>,
    norm2: &LayerNormWeights<'_>,
    len: usize,
    ffn_hidden: &mut Vec<f32>,
    dh: &mut Vec<f32>,
) {
    if len == 0 {
        return;
    }
    let d = dense_in.in_dim;
    let d_ff = dense_in.out_dim;
    let max_chunk = FFN_TILE_ROWS.min(len);
    ffn_hidden.resize(max_chunk * d_ff, 0.0);
    dh.resize(max_chunk * d, 0.0);

    let mut r0 = 0;
    while r0 < len {
        let r1 = (r0 + FFN_TILE_ROWS).min(len);
        let chunk = r1 - r0;
        let hv_chunk = &mut h_v[r0 * d..r1 * d];
        matmul_nt_packed(
            hv_chunk,
            dense_in.as_packed(),
            dense_in.bias,
            &mut ffn_hidden[..chunk * d_ff],
            chunk,
            false,
        );
        gelu_in_place(&mut ffn_hidden[..chunk * d_ff]);
        matmul_nt_packed(
            &ffn_hidden[..chunk * d_ff],
            dense_out.as_packed(),
            dense_out.bias,
            &mut dh[..chunk * d],
            chunk,
            false,
        );
        for i in 0..chunk {
            let hv_i = &mut hv_chunk[i * d..(i + 1) * d];
            let dh_i = &dh[i * d..(i + 1) * d];
            add_and_layer_norm_in_place(hv_i, dh_i, norm2);
        }
        r0 = r1;
    }
}

/// Runs one edge-MLP tile (`tile_edges` rows) in-place via ping-pong `tile_io <-> tile_hidden`:
/// `GELU(tile_io) -> W2 -> tile_hidden -> GELU -> W3 -> tile_io`, eliminating a 3rd tile buffer.
#[inline]
pub(crate) fn run_edge_mlp_tail_in_place(
    w2: &LinearWeights<'_>,
    w3: &LinearWeights<'_>,
    tile_io: &mut [f32],
    tile_hidden: &mut [f32],
    tile_edges: usize,
) {
    let d = w2.out_dim;
    let total = tile_edges * d;
    gelu_in_place(&mut tile_io[..total]);
    matmul_nt_packed(
        &tile_io[..total],
        w2.as_packed(),
        w2.bias,
        &mut tile_hidden[..total],
        tile_edges,
        false,
    );
    gelu_in_place(&mut tile_hidden[..total]);
    matmul_nt_packed(
        &tile_hidden[..total],
        w3.as_packed(),
        w3.bias,
        &mut tile_io[..total],
        tile_edges,
        false,
    );
}

/// Runs one edge-MLP tile (`tile_edges` rows) writing final output into a separate `tile_out`
/// buffer (used by Layer-0 tied-ddG Pass 1 so `msg0_fw` remains intact alongside Pass 2 `msg0_bw`).
#[inline]
pub(crate) fn run_edge_mlp_tail_into(
    w2: &LinearWeights<'_>,
    w3: &LinearWeights<'_>,
    tile_a: &mut [f32],
    tile_b: &mut [f32],
    tile_out: &mut [f32],
    tile_edges: usize,
) {
    let d = w2.out_dim;
    let total = tile_edges * d;
    gelu_in_place(&mut tile_a[..total]);
    matmul_nt_packed(
        &tile_a[..total],
        w2.as_packed(),
        w2.bias,
        &mut tile_b[..total],
        tile_edges,
        false,
    );
    gelu_in_place(&mut tile_b[..total]);
    matmul_nt_packed(
        &tile_b[..total],
        w3.as_packed(),
        w3.bias,
        &mut tile_out[..total],
        tile_edges,
        false,
    );
}

/// Executes one Dauparas `EncLayer` in-place on `(h_v, h_e)` using factored `[D, D]` `W1`/`W11`
/// blocks and `B_q <= 16` L2-resident residue tiles.
pub(crate) fn run_encoder_layer(
    layer: &EncLayerWeights<'_>,
    edge_idx: &[u32],
    len: usize,
    k_eff: usize,
    h_v: &mut [f32],
    h_e: &mut [f32],
    scratch: &mut MpnnScratch,
) {
    run_encoder_node_update(layer, edge_idx, len, k_eff, h_v, h_e, scratch);
    run_encoder_edge_update(layer, edge_idx, len, k_eff, h_v, h_e, scratch);
}

fn run_encoder_node_update(
    layer: &EncLayerWeights<'_>,
    edge_idx: &[u32],
    len: usize,
    k_eff: usize,
    h_v: &mut [f32],
    h_e: &[f32],
    scratch: &mut MpnnScratch,
) {
    let d = layer.w1.out_dim;
    scratch.node_self.resize(len * d, 0.0);
    scratch.node_nbr.resize(len * d, 0.0);
    scratch.dh.resize(len * d, 0.0);
    let max_tile_edges = EDGE_TILE_RESIDUES.min(len) * k_eff;
    scratch.tile_a.resize(max_tile_edges * d, 0.0);
    scratch.tile_b.resize(max_tile_edges * d, 0.0);

    matmul_nt_packed(
        h_v,
        layer.w1.as_packed_col_block(0, d),
        layer.w1.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        h_v,
        layer.w1.as_packed_col_block(2 * d, d),
        None,
        &mut scratch.node_nbr[..len * d],
        len,
        false,
    );

    let w1_edge = layer.w1.as_packed_col_block(d, d);
    let inv_scale = MPNN_MESSAGE_SCALE.recip();
    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(len);
        let tile_edges = (q1 - q0) * k_eff;
        let he_tile = &h_e[q0 * k_eff * d..q1 * k_eff * d];
        matmul_nt_packed(
            he_tile,
            w1_edge,
            None,
            &mut scratch.tile_a,
            tile_edges,
            false,
        );

        for q in q0..q1 {
            let self_vec = &scratch.node_self[q * d..(q + 1) * d];
            let row_edges = &edge_idx[q * k_eff..(q + 1) * k_eff];
            for (k, &nbr_u32) in row_edges.iter().enumerate() {
                let j = nbr_u32 as usize;
                let nbr_vec = &scratch.node_nbr[j * d..(j + 1) * d];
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

        for q in q0..q1 {
            let dh_q = &mut scratch.dh[q * d..(q + 1) * d];
            dh_q.fill(0.0);
            for k in 0..k_eff {
                let msg =
                    &scratch.tile_a[((q - q0) * k_eff + k) * d..((q - q0) * k_eff + k + 1) * d];
                accum_vec_in_place(dh_q, msg);
            }
            let hv_q = &mut h_v[q * d..(q + 1) * d];
            add_scaled_and_layer_norm_in_place(hv_q, dh_q, inv_scale, &layer.norm1);
        }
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

fn run_encoder_edge_update(
    layer: &EncLayerWeights<'_>,
    edge_idx: &[u32],
    len: usize,
    k_eff: usize,
    h_v: &[f32],
    h_e: &mut [f32],
    scratch: &mut MpnnScratch,
) {
    let d = layer.w11.out_dim;
    matmul_nt_packed(
        h_v,
        layer.w11.as_packed_col_block(0, d),
        layer.w11.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        h_v,
        layer.w11.as_packed_col_block(2 * d, d),
        None,
        &mut scratch.node_nbr[..len * d],
        len,
        false,
    );

    let w11_edge = layer.w11.as_packed_col_block(d, d);
    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(len);
        let tile_edges = (q1 - q0) * k_eff;
        let he_tile = &mut h_e[q0 * k_eff * d..q1 * k_eff * d];
        matmul_nt_packed(
            he_tile,
            w11_edge,
            None,
            &mut scratch.tile_a,
            tile_edges,
            false,
        );

        for q in q0..q1 {
            let self_vec = &scratch.node_self[q * d..(q + 1) * d];
            let row_edges = &edge_idx[q * k_eff..(q + 1) * k_eff];
            for (k, &nbr_u32) in row_edges.iter().enumerate() {
                let j = nbr_u32 as usize;
                let nbr_vec = &scratch.node_nbr[j * d..(j + 1) * d];
                let dst =
                    &mut scratch.tile_a[((q - q0) * k_eff + k) * d..((q - q0) * k_eff + k + 1) * d];
                add_self_nbr_in_place(dst, self_vec, nbr_vec);
            }
        }

        run_edge_mlp_tail_in_place(
            &layer.w12,
            &layer.w13,
            &mut scratch.tile_a,
            &mut scratch.tile_b,
            tile_edges,
        );

        for e in 0..tile_edges {
            let he_e = &mut he_tile[e * d..(e + 1) * d];
            let msg_e = &scratch.tile_a[e * d..(e + 1) * d];
            add_and_layer_norm_in_place(he_e, msg_e, &layer.norm3);
        }
        q0 = q1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpnn::format::pack_linear_row_major;

    #[test]
    fn matmul_nt_packed_matches_naive_across_shapes_and_accumulate() {
        for (rows, out_dim, in_dim, full_in_dim, col0) in [
            (1, 1, 1, 1, 0),
            (3, 5, 7, 9, 2),
            (5, 13, 25, 32, 4),
            (6, 16, 16, 16, 0),
            (7, 21, 32, 48, 16),
            (37, 32, 131, 135, 3),
            (73, 37, 128, 384, 128),
            (36, 128, 128, 128, 0),
            (37, 128, 128, 128, 0),
            (150, 133, 512, 512, 0),
        ] {
            let x: Vec<f32> = (0..rows * in_dim)
                .map(|i| ((i * 7 + 3) % 19) as f32 * 0.1 - 0.9)
                .collect();
            let w_row_major: Vec<f32> = (0..out_dim * full_in_dim)
                .map(|i| ((i * 11 + 5) % 23) as f32 * 0.08 - 0.8)
                .collect();
            let mut packed_buf = Vec::new();
            pack_linear_row_major(&w_row_major, out_dim, full_in_dim, &mut packed_buf);
            let n_full = (out_dim / 16) * 16;
            let (p_raw, tail) = packed_buf.split_at(n_full * full_in_dim);
            let panels: &[[f32; 16]] = bytemuck::cast_slice(p_raw);
            let w = PackedWeights {
                panels,
                tail,
                out_dim,
                in_dim,
                full_in_dim,
                col_offset: col0,
            };
            let bias: Vec<f32> = (0..out_dim).map(|i| i as f32 * 0.05 - 0.2).collect();

            for accumulate in [false, true] {
                let init: Vec<f32> = (0..rows * out_dim)
                    .map(|i| {
                        if accumulate {
                            (i % 7) as f32 * 0.3
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let mut out = init.clone();
                matmul_nt_packed(&x, w, Some(&bias), &mut out, rows, accumulate);
                for m in 0..rows {
                    for n in 0..out_dim {
                        let mut ref_v = if accumulate {
                            init[m * out_dim + n]
                        } else {
                            bias[n]
                        };
                        for k in 0..in_dim {
                            ref_v += x[m * in_dim + k] * w_row_major[n * full_in_dim + col0 + k];
                        }
                        assert!(
                            (out[m * out_dim + n] - ref_v).abs() < 2e-5,
                            "mismatch (acc={accumulate}) at shape=({rows},{out_dim},{in_dim}) ({m},{n}): got {}, expected {ref_v}",
                            out[m * out_dim + n]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exp_neg_magic_bits_and_layer_norm_parity() {
        // Exhaustive grid over [-100.0, 0.0] + exact boundary checks.
        assert_eq!(exp_neg_f32(0.0), 1.0);
        assert_eq!(exp_neg_f32(-0.0), 1.0);
        assert!(exp_neg_f32(-87.0).is_finite() && exp_neg_f32(-87.0) > 0.0);
        assert_eq!(exp_neg_f32(-88.0), 0.0);
        assert_eq!(exp_neg_f32(f32::NEG_INFINITY), 0.0);
        for step in 0..=8700 {
            let u = -(step as f32) * 0.01;
            let got = f64::from(exp_neg_f32(u));
            let expected = f64::from(u).exp();
            let rel_err = (got - expected).abs() / expected.max(1e-37);
            assert!(
                rel_err < 4e-6,
                "exp_neg_f32({u}) rel_err={rel_err} (got={got}, expected={expected})"
            );
        }

        // LayerNorm + fused scaled residual parity against f64 reference across multiple dims.
        for d in [1usize, 7, 8, 15, 16, 128, 133] {
            let x_init: Vec<f32> = (0..d).map(|i| (i as f32 * 0.37).sin() * 2.5).collect();
            let dh: Vec<f32> = (0..d).map(|i| (i as f32 * 0.23).cos() * 1.3).collect();
            let gamma: Vec<f32> = (0..d).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect();
            let beta: Vec<f32> = (0..d).map(|i| -0.2 + (i % 7) as f32 * 0.05).collect();
            let scale = 1.0_f32 / 30.0;
            let norm = LayerNormWeights {
                weight: &gamma,
                bias: &beta,
            };

            let mut x_got = x_init.clone();
            add_scaled_and_layer_norm_in_place(&mut x_got, &dh, scale, &norm);

            let combined: Vec<f64> = x_init
                .iter()
                .zip(&dh)
                .map(|(&a, &b)| f64::from(a) + f64::from(b) * f64::from(scale))
                .collect();
            let mean = combined.iter().sum::<f64>() / (d as f64);
            let var = combined
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / (d as f64);
            let inv_std = (var + 1e-5_f64).sqrt().recip();
            for i in 0..d {
                let ref_v =
                    (combined[i] - mean) * inv_std * f64::from(gamma[i]) + f64::from(beta[i]);
                assert!(
                    (f64::from(x_got[i]) - ref_v).abs() < 1e-5,
                    "layer_norm mismatch at d={d}, i={i}: got {}, ref {ref_v}",
                    x_got[i]
                );
            }

            let mut x_add = x_init.clone();
            add_and_layer_norm_in_place(&mut x_add, &dh, &norm);
            let sum_add: Vec<f64> = x_init
                .iter()
                .zip(&dh)
                .map(|(&a, &b)| f64::from(a) + f64::from(b))
                .collect();
            let mean_a = sum_add.iter().sum::<f64>() / (d as f64);
            let var_a = sum_add
                .iter()
                .map(|&v| (v - mean_a) * (v - mean_a))
                .sum::<f64>()
                / (d as f64);
            let inv_std_a = (var_a + 1e-5_f64).sqrt().recip();
            for i in 0..d {
                let ref_v =
                    (sum_add[i] - mean_a) * inv_std_a * f64::from(gamma[i]) + f64::from(beta[i]);
                assert!(
                    (f64::from(x_add[i]) - ref_v).abs() < 1e-5,
                    "add_layer_norm mismatch at d={d}, i={i}: got {}, ref {ref_v}",
                    x_add[i]
                );
            }
        }
    }

    #[test]
    fn gelu_and_log_softmax_properties() {
        assert!((gelu_exact(0.0)).abs() < 1e-6);
        assert!((gelu_exact(3.0) - 2.995_950_2).abs() < 1e-5);
        assert!((gelu_exact(-3.0) - (-0.004_049_7)).abs() < 1e-5);
        let logits = [0.2_f32; 21];
        let lp = log_softmax_21(&logits);
        let prob_sum: f32 = lp.iter().map(|v| v.exp()).sum();
        assert!((prob_sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn apply_ffn_and_norm2_tiled_matches_single_row_reference() {
        let len = FFN_TILE_ROWS * 2 + 17;
        let d = 16;
        let d_ff = 32;
        let w_in_rm: Vec<f32> = (0..d_ff * d)
            .map(|i| ((i * 5 + 1) % 17) as f32 * 0.04 - 0.3)
            .collect();
        let w_out_rm: Vec<f32> = (0..d * d_ff)
            .map(|i| ((i * 7 + 3) % 19) as f32 * 0.03 - 0.25)
            .collect();
        let b_in: Vec<f32> = (0..d_ff).map(|i| i as f32 * 0.01 - 0.1).collect();
        let b_out: Vec<f32> = (0..d).map(|i| i as f32 * 0.02 - 0.15).collect();
        let mut p_in = Vec::new();
        pack_linear_row_major(&w_in_rm, d_ff, d, &mut p_in);
        let mut p_out = Vec::new();
        pack_linear_row_major(&w_out_rm, d, d_ff, &mut p_out);
        let dense_in = LinearWeights {
            panels: bytemuck::cast_slice(&p_in),
            tail: &[],
            bias: Some(&b_in),
            out_dim: d_ff,
            in_dim: d,
        };
        let dense_out = LinearWeights {
            panels: bytemuck::cast_slice(&p_out),
            tail: &[],
            bias: Some(&b_out),
            out_dim: d,
            in_dim: d_ff,
        };
        let gamma = vec![1.05_f32; d];
        let beta = vec![-0.05_f32; d];
        let norm2 = LayerNormWeights {
            weight: &gamma,
            bias: &beta,
        };
        let h_init: Vec<f32> = (0..len * d).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut h_tiled = h_init.clone();
        let mut ffn_h = Vec::new();
        let mut dh = Vec::new();
        apply_ffn_and_norm2(
            &mut h_tiled,
            &dense_in,
            &dense_out,
            &norm2,
            len,
            &mut ffn_h,
            &mut dh,
        );
        assert_eq!(ffn_h.len(), FFN_TILE_ROWS * d_ff);
        for row in [0usize, FFN_TILE_ROWS - 1, FFN_TILE_ROWS, len - 1] {
            let mut single = h_init[row * d..(row + 1) * d].to_vec();
            let mut f_s = Vec::new();
            let mut d_s = Vec::new();
            apply_ffn_and_norm2(
                &mut single,
                &dense_in,
                &dense_out,
                &norm2,
                1,
                &mut f_s,
                &mut d_s,
            );
            for j in 0..d {
                assert_eq!(
                    h_tiled[row * d + j].to_bits(),
                    single[j].to_bits(),
                    "tiled FFN diverged at row={row}, j={j}"
                );
            }
        }
    }
}
