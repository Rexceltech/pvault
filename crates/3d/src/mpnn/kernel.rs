//! Pure Safe Rust SIMD-Friendly Tiled GEMM, Exact GELU, `LayerNorm` & Factored MPNN Layers
//! (`pvault_3d::mpnn::kernel`).
//!
//! Enforces `INV-MPNN-SAFE-WASM-2`, `INV-MPNN-FLAT-SCRATCH-3` (residue-tiled `B_q <= 16`
//! streaming buffers), and `INV-MPNN-ALGEBRAIC-GEMM-4` (exact `[D, D]` algebraic `W1`/`W11`
//! factoring on zero-copy row-major `[out_dim, in_dim]` weight slices).

use crate::mpnn::format::{DecLayerWeights, EncLayerWeights, LayerNormWeights, LinearWeights};

/// Residue tile width for L2-cache-resident edge-MLP streaming (`B_q <= 16`).
pub(crate) const EDGE_TILE_RESIDUES: usize = 16;

/// Upper bound (`4,194,304` `f32` = `16 MiB`) for hoisting `W1_edge * h_E` across multi-level
/// tied-ddG or multi-order causal decoding; larger chains stream `W1_edge * h_E` per `B_q` tile.
pub(crate) const MAX_HOISTED_W1_E_FLOATS: usize = 4_194_304;

/// Canonical Dauparas `EncLayer` / `DecLayer` neighbor-sum divisor (`scale = 30.0`).
pub(crate) const MPNN_MESSAGE_SCALE: f32 = 30.0;

/// Canonical `PyTorch` `nn.LayerNorm` epsilon (`1e-5`).
const LAYER_NORM_EPS: f32 = 1e-5;

/// Reusable flat 1D scratch workspace eliminating hot-loop heap allocations across MPNN passes.
#[derive(Clone, Debug, Default)]
pub struct MpnnScratch {
    pub(crate) residue_idx: Vec<i64>,
    pub(crate) chain_ids: Vec<u16>,
    pub(crate) cb: Vec<[f32; 3]>,
    pub(crate) pos_lut: Vec<f32>,
    pub(crate) rbf_mu: Vec<f32>,
    pub(crate) rbf_tile: Vec<f32>,
    pub(crate) tile_a: Vec<f32>,
    pub(crate) tile_b: Vec<f32>,
    pub(crate) tile_c: Vec<f32>,
    pub(crate) node_self: Vec<f32>,
    pub(crate) node_nbr: Vec<f32>,
    pub(crate) node_seq: Vec<f32>,
    pub(crate) node_enc_nbr: Vec<f32>,
    pub(crate) dh: Vec<f32>,
    pub(crate) ffn_hidden: Vec<f32>,
    pub(crate) h_s: Vec<f32>,
    pub(crate) w1_e_cache: Vec<f32>,
    pub(crate) h_v_levels_prev: Vec<f32>,
    pub(crate) h_v_levels_cur: Vec<f32>,
    pub(crate) dh_levels: Vec<f32>,
    pub(crate) w1_vi_levels: Vec<f32>,
    pub(crate) w1_vj_levels: Vec<f32>,
}

impl MpnnScratch {
    /// Creates an empty reusable scratch workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Zero-copy strided view into a row-major `[out_dim, row_stride]` weight matrix, reading columns
/// `[col_offset .. col_offset + in_dim)` without copying sub-blocks.
#[derive(Copy, Clone, Debug)]
pub(crate) struct StridedWeights<'a> {
    pub data: &'a [f32],
    pub out_dim: usize,
    pub in_dim: usize,
    pub row_stride: usize,
    pub col_offset: usize,
}

impl<'a> StridedWeights<'a> {
    #[inline]
    pub(crate) const fn full(lin: &LinearWeights<'a>) -> Self {
        Self {
            data: lin.weight,
            out_dim: lin.out_dim,
            in_dim: lin.in_dim,
            row_stride: lin.in_dim,
            col_offset: 0,
        }
    }

    #[inline]
    pub(crate) const fn col_block(
        lin: &LinearWeights<'a>,
        col_offset: usize,
        in_dim: usize,
    ) -> Self {
        Self {
            data: lin.weight,
            out_dim: lin.out_dim,
            in_dim,
            row_stride: lin.in_dim,
            col_offset,
        }
    }
}

/// Branchless pure-safe-Rust `exp(u)` for `u <= 0.0` accurate to `< 2e-7` relative error
/// (Cody-Waite range reduction + degree-5 polynomial + IEEE-754 exponent scaling).
/// Eliminates scalar `expf@PLT` libm calls so LLVM auto-vectorizes across 8-wide AVX2 / 4-wide WASM.
#[inline]
#[must_use]
pub(crate) fn exp_neg_f32(u: f32) -> f32 {
    const LOG2_E: f32 = core::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75_f32;
    const LN2_LO: f32 = 1.428_606_8e-6_f32;
    let clamped = u.clamp(-87.0_f32, 0.0_f32);
    let kf = (clamped * LOG2_E).round();
    let r = kf.mul_add(-LN2_LO, kf.mul_add(-LN2_HI, clamped));
    let poly = r.mul_add(
        r.mul_add(
            r.mul_add(
                r.mul_add(
                    r.mul_add(0.008_333_334_f32, 0.041_666_668_f32),
                    0.166_666_67_f32,
                ),
                0.5_f32,
            ),
            1.0_f32,
        ),
        1.0_f32,
    );
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped in [-87.0, 0.0] => kf in [-126.0, 0.0] => (kf + 127.0) in [1.0, 127.0]"
    )]
    let exp_bits = ((kf + 127.0_f32) as u32) << 23;
    let res = poly * f32::from_bits(exp_bits);
    if u < -87.0_f32 { 0.0_f32 } else { res }
}

/// Exact GELU $\frac{x}{2}(1 + \operatorname{erf}(x/\sqrt{2}))$ via Abramowitz & Stegun 7.1.26
/// (`max |err| <= 1.2e-6` vs `torch.nn.GELU(approximate='none')`).
#[inline]
#[must_use]
pub(crate) fn gelu_exact(x: f32) -> f32 {
    let z = x * core::f32::consts::FRAC_1_SQRT_2;
    let az = z.abs();
    let t = (1.0_f32 + 0.327_591_1_f32 * az).recip();
    let poly = t
        * (0.254_829_6_f32
            + t * (-0.284_496_72_f32
                + t * (1.421_413_8_f32 + t * (-1.453_152_f32 + t * 1.061_405_4_f32))));
    let erf_abs = 1.0_f32 - poly * exp_neg_f32(-(az * az));
    let erf = erf_abs.copysign(z);
    0.5_f32 * x * (1.0_f32 + erf)
}

/// Applies exact GELU in-place over a flat slice (chunked by 8 for AVX2 auto-vectorization).
#[inline]
pub(crate) fn gelu_in_place(buf: &mut [f32]) {
    let (chunks, rem) = buf.as_chunks_mut::<8>();
    for chunk in chunks {
        for v in chunk.iter_mut() {
            *v = gelu_exact(*v);
        }
    }
    for v in rem {
        *v = gelu_exact(*v);
    }
}

/// Applies PyTorch-exact `nn.LayerNorm(D, eps=1e-5)` (population variance `1/D`) in-place.
#[inline]
pub(crate) fn layer_norm_in_place(x: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let d = x.len();
    if d == 0 {
        return;
    }
    let inv_d = (d as f32).recip();
    let mut sum = 0.0_f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum * inv_d;
    let mut var_sum = 0.0_f32;
    for &v in x.iter() {
        let diff = v - mean;
        var_sum = diff.mul_add(diff, var_sum);
    }
    let inv_std = (var_sum * inv_d + LAYER_NORM_EPS).sqrt().recip();
    for ((v, &g), &b) in x.iter_mut().zip(gamma).zip(beta) {
        *v = ((*v - mean) * inv_std).mul_add(g, b);
    }
}

/// Computes `x[0..n] = LayerNorm(x + residual, norm)` in-place.
#[inline]
pub(crate) fn add_and_layer_norm_in_place(
    x: &mut [f32],
    residual: &[f32],
    norm: &LayerNormWeights<'_>,
) {
    for (dst, &r) in x.iter_mut().zip(residual) {
        *dst += r;
    }
    layer_norm_in_place(x, norm.weight, norm.bias);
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

/// Stack-resident L1D cache block depth (`KC = 128`, `128 * 16 * 4 B = 8 KiB`) for outer-product
/// `MR x NR = 6 x 16` GEMM microkernels.
const GEMM_KC: usize = 128;

/// Packs `W[n0..n0+16, k0..k0+kb]` into a contiguous L1D-resident `[kb][16]` panel.
#[inline]
fn pack_w_panel_16(
    w: StridedWeights<'_>,
    n0: usize,
    k0: usize,
    kb: usize,
    panel: &mut [[f32; 16]; GEMM_KC],
) {
    for j in 0..16 {
        let base = (n0 + j) * w.row_stride + w.col_offset + k0;
        let row = &w.data[base..base + kb];
        for (dst, &val) in panel[..kb].iter_mut().zip(row) {
            dst[j] = val;
        }
    }
}

#[derive(Copy, Clone)]
struct GemmTileCoord {
    x_k_in: usize,
    k0: usize,
    out_stride: usize,
    n0: usize,
    m0: usize,
    load_out: bool,
}

/// 6x16 outer-product AVX2/SIMD128-friendly microkernel (`12` `ymm` accumulators + `2` `w` loads
/// + `1` broadcast `x` = `15` `ymm` regs, zero register spills, zero horizontal reductions).
#[inline]
fn gemm_kernel_6x16(
    x: &[f32],
    panel: &[[f32; 16]],
    out: &mut [f32],
    coord: GemmTileCoord,
    init_bias: Option<&[f32; 16]>,
) {
    let mut acc = if coord.load_out {
        let mut a = [[0.0_f32; 16]; 6];
        for (r, dst) in a.iter_mut().enumerate() {
            let off = (coord.m0 + r) * coord.out_stride + coord.n0;
            dst.copy_from_slice(&out[off..off + 16]);
        }
        a
    } else if let Some(b) = init_bias {
        [*b; 6]
    } else {
        [[0.0_f32; 16]; 6]
    };

    let kb = panel.len();
    let x_base = coord.m0 * coord.x_k_in + coord.k0;
    let x0 = &x[x_base..x_base + kb];
    let x1 = &x[x_base + coord.x_k_in..x_base + coord.x_k_in + kb];
    let x2 = &x[x_base + 2 * coord.x_k_in..x_base + 2 * coord.x_k_in + kb];
    let x3 = &x[x_base + 3 * coord.x_k_in..x_base + 3 * coord.x_k_in + kb];
    let x4 = &x[x_base + 4 * coord.x_k_in..x_base + 4 * coord.x_k_in + kb];
    let x5 = &x[x_base + 5 * coord.x_k_in..x_base + 5 * coord.x_k_in + kb];

    for kk in 0..kb {
        let wp = &panel[kk];
        let xs = [x0[kk], x1[kk], x2[kk], x3[kk], x4[kk], x5[kk]];
        for r in 0..6 {
            let xv = xs[r];
            let acc_r = &mut acc[r];
            for j in 0..16 {
                acc_r[j] = xv.mul_add(wp[j], acc_r[j]);
            }
        }
    }

    for (r, src) in acc.iter().enumerate() {
        let off = (coord.m0 + r) * coord.out_stride + coord.n0;
        out[off..off + 16].copy_from_slice(src);
    }
}

/// 1x16 outer-product tail microkernel for trailing rows `m < rows` (`rows % 6 != 0`).
#[inline]
fn gemm_kernel_1x16(
    x_row: &[f32],
    panel: &[[f32; 16]],
    out_slice: &mut [f32],
    init_bias: Option<&[f32; 16]>,
    load_out: bool,
) {
    let mut acc = if load_out {
        let mut a = [0.0_f32; 16];
        a.copy_from_slice(out_slice);
        a
    } else if let Some(b) = init_bias {
        *b
    } else {
        [0.0_f32; 16]
    };
    for (&xv, wp) in x_row.iter().zip(panel) {
        for j in 0..16 {
            acc[j] = xv.mul_add(wp[j], acc[j]);
        }
    }
    out_slice.copy_from_slice(&acc);
}

#[inline]
fn dot_1x1(x0: &[f32], w0: &[f32]) -> f32 {
    let mut a0 = [0.0_f32; 8];
    let (x_chunks, x_rem) = x0.as_chunks::<8>();
    let (w_chunks, w_rem) = w0.as_chunks::<8>();
    for (xc, wc) in x_chunks.iter().zip(w_chunks) {
        for i in 0..8 {
            a0[i] = xc[i].mul_add(wc[i], a0[i]);
        }
    }
    let mut r = (a0[0] + a0[4]) + (a0[1] + a0[5]) + (a0[2] + a0[6]) + (a0[3] + a0[7]);
    for (&xv, &wv) in x_rem.iter().zip(w_rem) {
        r = xv.mul_add(wv, r);
    }
    r
}

/// Computes batched `out[m, n] = (accumulate ? out[m, n] : bias[n]) + dot(x[m], w[n])`
/// using L1-cached `KC=128` packed `[kb][16]` panels and `6x16` outer-product microkernels.
pub(crate) fn matmul_nt_strided(
    x: &[f32],
    w: StridedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    accumulate: bool,
) {
    let n_out = w.out_dim;
    let k_in = w.in_dim;
    let n_blocks16 = (n_out / 16) * 16;
    let mut panel = [[0.0_f32; 16]; GEMM_KC];

    let mut n0 = 0;
    while n0 < n_blocks16 {
        let b16 = bias.map(|b| {
            let mut arr = [0.0_f32; 16];
            arr.copy_from_slice(&b[n0..n0 + 16]);
            arr
        });
        let mut k0 = 0;
        while k0 < k_in {
            let kb = (k_in - k0).min(GEMM_KC);
            pack_w_panel_16(w, n0, k0, kb, &mut panel);
            let load_out = accumulate || k0 > 0;
            let pass_bias = if k0 == 0 { b16.as_ref() } else { None };
            let mut m = 0;
            while m + 6 <= rows {
                gemm_kernel_6x16(
                    x,
                    &panel[..kb],
                    out,
                    GemmTileCoord {
                        x_k_in: k_in,
                        k0,
                        out_stride: n_out,
                        n0,
                        m0: m,
                        load_out,
                    },
                    pass_bias,
                );
                m += 6;
            }
            while m < rows {
                let x_row = &x[m * k_in + k0..m * k_in + k0 + kb];
                let out_slice = &mut out[m * n_out + n0..m * n_out + n0 + 16];
                gemm_kernel_1x16(x_row, &panel[..kb], out_slice, pass_bias, load_out);
                m += 1;
            }
            k0 += kb;
        }
        n0 += 16;
    }

    // Scalar-column tail for n_out % 16 != 0 (e.g., W_out with out_dim = 21, tiny d = 8).
    for n in n_blocks16..n_out {
        let base = n * w.row_stride + w.col_offset;
        let wr = &w.data[base..base + k_in];
        let b_val = bias.map_or(0.0, |b| b[n]);
        for m in 0..rows {
            let val = dot_1x1(&x[m * k_in..(m + 1) * k_in], wr);
            let dst = &mut out[m * n_out + n];
            if accumulate {
                *dst += val;
            } else {
                *dst = val + b_val;
            }
        }
    }
}

/// Applies `PositionWiseFeedForward`: `W_out(GELU(W_in(h_v)))` over `len` nodes, adding residual
/// into `h_v` and normalizing via `norm2`.
pub(crate) fn apply_ffn_and_norm2(
    h_v: &mut [f32],
    dense_in: &LinearWeights<'_>,
    dense_out: &LinearWeights<'_>,
    norm2: &LayerNormWeights<'_>,
    len: usize,
    ffn_hidden: &mut Vec<f32>,
    dh: &mut Vec<f32>,
) {
    let d = dense_in.in_dim;
    let d_ff = dense_in.out_dim;
    ffn_hidden.resize(len * d_ff, 0.0);
    dh.resize(len * d, 0.0);

    matmul_nt_strided(
        h_v,
        StridedWeights::full(dense_in),
        dense_in.bias,
        &mut ffn_hidden[..len * d_ff],
        len,
        false,
    );
    gelu_in_place(&mut ffn_hidden[..len * d_ff]);
    matmul_nt_strided(
        &ffn_hidden[..len * d_ff],
        StridedWeights::full(dense_out),
        dense_out.bias,
        &mut dh[..len * d],
        len,
        false,
    );
    for i in 0..len {
        let hv_i = &mut h_v[i * d..(i + 1) * d];
        let dh_i = &dh[i * d..(i + 1) * d];
        add_and_layer_norm_in_place(hv_i, dh_i, norm2);
    }
}

/// Runs one edge-MLP tile (`tile_edges` rows): `GELU(tile_a) -> W2 -> GELU -> W3 -> tile_c`.
#[inline]
pub(crate) fn run_edge_mlp_tail(
    w2: &LinearWeights<'_>,
    w3: &LinearWeights<'_>,
    tile_a: &mut [f32],
    tile_b: &mut [f32],
    tile_c: &mut [f32],
    tile_edges: usize,
) {
    let d = w2.out_dim;
    let total = tile_edges * d;
    gelu_in_place(&mut tile_a[..total]);
    matmul_nt_strided(
        &tile_a[..total],
        StridedWeights::full(w2),
        w2.bias,
        &mut tile_b[..total],
        tile_edges,
        false,
    );
    gelu_in_place(&mut tile_b[..total]);
    matmul_nt_strided(
        &tile_b[..total],
        StridedWeights::full(w3),
        w3.bias,
        &mut tile_c[..total],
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
    scratch.tile_c.resize(max_tile_edges * d, 0.0);

    // Factor W1([h_V[i], h_E[i,k], h_V[j]]) + b1 into O(L) node GEMMs + tiled edge GEMM.
    matmul_nt_strided(
        h_v,
        StridedWeights::col_block(&layer.w1, 0, d),
        layer.w1.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_strided(
        h_v,
        StridedWeights::col_block(&layer.w1, 2 * d, d),
        None,
        &mut scratch.node_nbr[..len * d],
        len,
        false,
    );

    let w1_edge = StridedWeights::col_block(&layer.w1, d, d);
    let inv_scale = MPNN_MESSAGE_SCALE.recip();
    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(len);
        let tile_edges = (q1 - q0) * k_eff;
        let he_tile = &h_e[q0 * k_eff * d..q1 * k_eff * d];
        matmul_nt_strided(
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
                for ((dv, &sv), &nv) in dst.iter_mut().zip(self_vec).zip(nbr_vec) {
                    *dv += sv + nv;
                }
            }
        }

        run_edge_mlp_tail(
            &layer.w2,
            &layer.w3,
            &mut scratch.tile_a,
            &mut scratch.tile_b,
            &mut scratch.tile_c,
            tile_edges,
        );

        for q in q0..q1 {
            let dh_q = &mut scratch.dh[q * d..(q + 1) * d];
            dh_q.fill(0.0);
            for k in 0..k_eff {
                let msg =
                    &scratch.tile_c[((q - q0) * k_eff + k) * d..((q - q0) * k_eff + k + 1) * d];
                for (acc, &mv) in dh_q.iter_mut().zip(msg) {
                    *acc += mv;
                }
            }
            for acc in dh_q.iter_mut() {
                *acc *= inv_scale;
            }
            let hv_q = &mut h_v[q * d..(q + 1) * d];
            add_and_layer_norm_in_place(hv_q, dh_q, &layer.norm1);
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
    matmul_nt_strided(
        h_v,
        StridedWeights::col_block(&layer.w11, 0, d),
        layer.w11.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_strided(
        h_v,
        StridedWeights::col_block(&layer.w11, 2 * d, d),
        None,
        &mut scratch.node_nbr[..len * d],
        len,
        false,
    );

    let w11_edge = StridedWeights::col_block(&layer.w11, d, d);
    let mut q0 = 0;
    while q0 < len {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(len);
        let tile_edges = (q1 - q0) * k_eff;
        let he_tile = &mut h_e[q0 * k_eff * d..q1 * k_eff * d];
        matmul_nt_strided(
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
                for ((dv, &sv), &nv) in dst.iter_mut().zip(self_vec).zip(nbr_vec) {
                    *dv += sv + nv;
                }
            }
        }

        run_edge_mlp_tail(
            &layer.w12,
            &layer.w13,
            &mut scratch.tile_a,
            &mut scratch.tile_b,
            &mut scratch.tile_c,
            tile_edges,
        );

        for e in 0..tile_edges {
            let he_e = &mut he_tile[e * d..(e + 1) * d];
            let msg_e = &scratch.tile_c[e * d..(e + 1) * d];
            add_and_layer_norm_in_place(he_e, msg_e, &layer.norm3);
        }
        q0 = q1;
    }
}

/// Optionally caches `W1[:, D..2*D] * h_E` for a decoder layer when `L * K * D <= 16 MiB`.
pub(crate) fn maybe_cache_decoder_w1_e(
    layer: &DecLayerWeights<'_>,
    h_e: &[f32],
    len: usize,
    k_eff: usize,
    cache_out: &mut Vec<f32>,
) -> bool {
    let d = layer.w1.out_dim;
    let total = len * k_eff * d;
    if total > MAX_HOISTED_W1_E_FLOATS {
        return false;
    }
    cache_out.resize(total, 0.0);
    matmul_nt_strided(
        h_e,
        StridedWeights::col_block(&layer.w1, d, d),
        None,
        &mut cache_out[..total],
        len * k_eff,
        false,
    );
    true
}

/// Fills `tile_a` with `W1[:, D..2*D] * h_E[q0..q1]` either by copying from `w1_e_cache` or
/// computing on-the-fly for giant chains (`L * K * D > 16 MiB`).
#[inline]
pub(crate) fn load_decoder_w1_e_tile(
    layer: &DecLayerWeights<'_>,
    h_e: &[f32],
    w1_e_cache: Option<&[f32]>,
    q0: usize,
    q1: usize,
    k_eff: usize,
    tile_a: &mut [f32],
) {
    let d = layer.w1.out_dim;
    let tile_edges = (q1 - q0) * k_eff;
    let start = q0 * k_eff * d;
    let end = q1 * k_eff * d;
    if let Some(cached) = w1_e_cache {
        tile_a[..tile_edges * d].copy_from_slice(&cached[start..end]);
    } else {
        matmul_nt_strided(
            &h_e[start..end],
            StridedWeights::col_block(&layer.w1, d, d),
            None,
            tile_a,
            tile_edges,
            false,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_nt_strided_matches_naive_across_shapes() {
        for (rows, out_dim, in_dim, stride, col0) in [
            (1, 1, 1, 1, 0),
            (3, 5, 7, 9, 2),
            (5, 13, 25, 32, 4),
            (8, 16, 32, 48, 16),
        ] {
            let x: Vec<f32> = (0..rows * in_dim)
                .map(|i| ((i * 7 + 3) % 19) as f32 * 0.1 - 0.9)
                .collect();
            let w_data: Vec<f32> = (0..out_dim * stride)
                .map(|i| ((i * 11 + 5) % 23) as f32 * 0.08 - 0.8)
                .collect();
            let bias: Vec<f32> = (0..out_dim).map(|i| i as f32 * 0.05 - 0.2).collect();
            let mut out = vec![0.0_f32; rows * out_dim];
            matmul_nt_strided(
                &x,
                StridedWeights {
                    data: &w_data,
                    out_dim,
                    in_dim,
                    row_stride: stride,
                    col_offset: col0,
                },
                Some(&bias),
                &mut out,
                rows,
                false,
            );
            for m in 0..rows {
                for n in 0..out_dim {
                    let mut ref_v = bias[n];
                    for k in 0..in_dim {
                        ref_v += x[m * in_dim + k] * w_data[n * stride + col0 + k];
                    }
                    assert!(
                        (out[m * out_dim + n] - ref_v).abs() < 1e-5,
                        "mismatch at ({m},{n}): got {}, expected {ref_v}",
                        out[m * out_dim + n]
                    );
                }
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
}
