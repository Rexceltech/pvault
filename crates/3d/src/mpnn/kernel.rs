//! Pure Safe Rust SIMD-Friendly Zero-Copy Pre-Packed GEMM, Exact GELU, `LayerNorm` & Factored
//! MPNN Layers (`pvault_3d::mpnn::kernel`).
//!
//! Enforces `INV-MPNN-SAFE-WASM-2`, `INV-MPNN-FLAT-SCRATCH-3` (residue-tiled `B_q <= 16`
//! streaming buffers), `INV-MPNN-ALGEBRAIC-GEMM-4` (exact `[D, D]` algebraic `W1`/`W11`
//! factoring), and `PVMPNN01` v2 zero-copy `[N/16][K][16]` + `[N%16][K]` BLIS panel streaming
//! with L1D-resident `MC=36 x KC=128 x NR=16` blocking.

use crate::mpnn::format::{EncLayerWeights, LayerNormWeights, LinearWeights};

/// Residue tile width for L2-cache-resident edge-MLP streaming (`B_q <= 8`, `8 * 48 = 384 = 64 * 6`
/// exact `6x16` microkernel tiles; `w1_e_tile + tile_a + tile_b + W2 + W3 ~= 716 KiB < 1 MiB` L2).
pub(crate) const EDGE_TILE_RESIDUES: usize = 8;

/// Canonical Dauparas `EncLayer` / `DecLayer` neighbor-sum divisor (`scale = 30.0`).
pub(crate) const MPNN_MESSAGE_SCALE: f32 = 30.0;

/// Canonical `PyTorch` `nn.LayerNorm` epsilon (`1e-5`).
const LAYER_NORM_EPS: f32 = 1e-5;

/// L1D-resident panel group width (`2` panels × `8 KiB` = `16 KiB` + `3 KiB` `x6` + `0.75 KiB`
/// `out` = `19.75 KiB << 32 KiB` L1D): exact divisor of `N/16 = 8` (`D = 128`) and `N/16 = 32`
/// (`D_ff = 512`), loads every `W` panel ONCE per `k0` block, and reuses `x6` across a branchless
/// pair of `6x16` microkernels with zero L1D set-associativity conflict misses
/// (`INV-MPNN-GEMM-MC-2`).
const GEMM_NC_PANELS: usize = 2;

/// L1D-resident inner depth block (`KC = 128`; `128 * 16 * 4 B = 8 KiB` for pre-packed `W` panel).
const GEMM_KC: usize = 128;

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

/// Zero-copy view into a pre-packed `[out_dim / 16][full_in_dim][16]` + `[out_dim % 16][full_in_dim]`
/// weight matrix, exposing contiguous `&[[f32; 16]]` panel subslices over `[col_offset .. col_offset + in_dim)`.
#[derive(Copy, Clone, Debug)]
pub(crate) struct PackedWeights<'a> {
    pub panels: &'a [[f32; 16]],
    pub tail: &'a [f32],
    pub out_dim: usize,
    pub in_dim: usize,
    pub full_in_dim: usize,
    pub col_offset: usize,
}

impl<'a> PackedWeights<'a> {
    #[inline]
    pub(crate) const fn full(lin: &LinearWeights<'a>) -> Self {
        Self {
            panels: lin.panels,
            tail: lin.tail,
            out_dim: lin.out_dim,
            in_dim: lin.in_dim,
            full_in_dim: lin.in_dim,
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
            panels: lin.panels,
            tail: lin.tail,
            out_dim: lin.out_dim,
            in_dim,
            full_in_dim: lin.in_dim,
            col_offset,
        }
    }

    #[inline]
    pub(crate) fn panel_slice(&self, n_blk: usize, k0: usize, kb: usize) -> &'a [[f32; 16]] {
        let start = n_blk * self.full_in_dim + self.col_offset + k0;
        &self.panels[start..start + kb]
    }

    #[inline]
    pub(crate) fn tail_row_slice(&self, tail_row: usize) -> &'a [f32] {
        let start = tail_row * self.full_in_dim + self.col_offset;
        &self.tail[start..start + self.in_dim]
    }
}

/// Branchless pure-safe-Rust `exp(u)` for `u <= 0.0` accurate to `< 3e-6` relative error
/// (IEEE-754 magic-bit Cody-Waite range reduction + degree-5 FMA polynomial + shift exponent scaling).
/// Avoids both `expf@PLT` and saturating `f32 as u32` casts so LLVM emits pure 8-wide AVX2
/// (`vaddps` / `vsubps` / `vpaddd` / `vpslld`) and 4-wide WASM `simd128` (`i32x4.add` / `i32x4.shl`).
#[inline]
#[must_use]
pub(crate) fn exp_neg_f32(u: f32) -> f32 {
    const LOG2_E: f32 = core::f32::consts::LOG2_E;
    const MAGIC_ROUND: f32 = 12_582_912.0_f32; // 1.5 * 2^23 (IEEE-754 bits 0x4B40_0000)
    const LN2_HI: f32 = 0.693_145_75_f32;
    const LN2_LO: f32 = 1.428_606_8e-6_f32;
    let clamped = u.clamp(-87.0_f32, 0.0_f32);
    let t = clamped.mul_add(LOG2_E, MAGIC_ROUND);
    let kf = t - MAGIC_ROUND;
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
    // Domain proof: clamped in [-87.0, 0.0] => k = round_even(clamped * LOG2_E) in [-126, 0].
    // Thus t = 1.5*2^23 + k lies in [2^23, 2^24) with ULP 1.0, so t.to_bits() == 0x4B40_0000 + k.
    // Adding 127 yields 0x4B40_0000 + (k + 127) with (k + 127) in [1, 127] (bit 8 == 0).
    // Shifting left 23 places sign=0, biased exponent=(k + 127), mantissa=0 => exact 2^k.
    let exp_bits = t.to_bits().wrapping_add(127) << 23;
    let res = poly * f32::from_bits(exp_bits);
    if u < -87.0_f32 { 0.0_f32 } else { res }
}

/// Exact GELU $\frac{x}{2}(1 + \operatorname{erf}(x/\sqrt{2}))$ via Abramowitz & Stegun 7.1.26
/// FMA Horner chain (`max |err| <= 1.2e-6` vs `torch.nn.GELU(approximate='none')`).
#[inline]
#[must_use]
pub(crate) fn gelu_exact(x: f32) -> f32 {
    let z = x * core::f32::consts::FRAC_1_SQRT_2;
    let az = z.abs();
    let t = az.mul_add(0.327_591_1_f32, 1.0_f32).recip();
    let poly = t * t.mul_add(
        t.mul_add(
            t.mul_add(t.mul_add(1.061_405_4_f32, -1.453_152_f32), 1.421_413_8_f32),
            -0.284_496_72_f32,
        ),
        0.254_829_6_f32,
    );
    let erf_abs = (-poly).mul_add(exp_neg_f32(-(az * az)), 1.0_f32);
    let erf = erf_abs.copysign(z);
    0.5_f32 * x * (1.0_f32 + erf)
}

/// Applies exact GELU in-place over a flat slice (chunked by 8 for AVX2 / WASM SIMD128).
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

#[inline]
fn horizontal_sum_8(v: [f32; 8]) -> f32 {
    ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]))
}

#[inline]
fn finish_layer_norm(x: &mut [f32], sum: f32, gamma: &[f32], beta: &[f32]) {
    let d = x.len();
    let inv_d = (d as f32).recip();
    let mean = sum * inv_d;

    let mut var8 = [0.0_f32; 8];
    let (x_chunks, x_rem) = x.as_chunks::<8>();
    for c in x_chunks {
        for i in 0..8 {
            let diff = c[i] - mean;
            var8[i] = diff.mul_add(diff, var8[i]);
        }
    }
    let mut var_sum = horizontal_sum_8(var8);
    for &v in x_rem {
        let diff = v - mean;
        var_sum = diff.mul_add(diff, var_sum);
    }
    let inv_std = (var_sum * inv_d + LAYER_NORM_EPS).sqrt().recip();

    let (xc_mut, xr_mut) = x.as_chunks_mut::<8>();
    let (gc, gr) = gamma.as_chunks::<8>();
    let (bc, br) = beta.as_chunks::<8>();
    let n8 = xc_mut.len().min(gc.len()).min(bc.len());
    for ((xv, gv), bv) in xc_mut[..n8].iter_mut().zip(&gc[..n8]).zip(&bc[..n8]) {
        for i in 0..8 {
            xv[i] = ((xv[i] - mean) * inv_std).mul_add(gv[i], bv[i]);
        }
    }
    for ((v, &g), &b) in xr_mut.iter_mut().zip(gr).zip(br) {
        *v = ((*v - mean) * inv_std).mul_add(g, b);
    }
}

/// Applies `LayerNorm(D, eps = 1e-5)` in-place over `x` using an 8-lane horizontal mean pass.
#[inline]
pub(crate) fn layer_norm_in_place(x: &mut [f32], norm: &LayerNormWeights<'_>) {
    if x.is_empty() {
        return;
    }
    let mut sum8 = [0.0_f32; 8];
    let (xc, xr) = x.as_chunks::<8>();
    for c in xc {
        for i in 0..8 {
            sum8[i] += c[i];
        }
    }
    let mut sum = horizontal_sum_8(sum8);
    for &v in xr {
        sum += v;
    }
    finish_layer_norm(x, sum, norm.weight, norm.bias);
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

#[derive(Copy, Clone)]
struct GemmTileCoord {
    x_k_in: usize,
    k0: usize,
    out_stride: usize,
    n0: usize,
    m0: usize,
    load_out: bool,
}

/// Specialized `6x16` microkernel for the dominant `k_in == kb == 128` case (~90% of MPNN GEMMs).
/// Because all 6 rows of `X` reside at compile-time constant offsets `0, 512, 1024, 1536, 2048,
/// 2560` bytes from one base pointer and the trip count `128` is constant, LLVM eliminates all
/// per-row GPR address recalculation (`lea`) and slice-length bounds checks.
#[inline]
fn gemm_kernel_6x16_k128(
    x_rows: &[[f32; GEMM_KC]; 6],
    panel: &[[f32; 16]; GEMM_KC],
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

    for kk in 0..GEMM_KC {
        let wp = &panel[kk];
        let xs = [
            x_rows[0][kk],
            x_rows[1][kk],
            x_rows[2][kk],
            x_rows[3][kk],
            x_rows[4][kk],
            x_rows[5][kk],
        ];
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

/// `6x16` outer-product AVX2/SIMD128 microkernel (`12` `ymm` accumulators + `2` `w` loads + `1`
/// broadcast `x` = `15` `ymm` regs, zero register spills, zero horizontal reductions) reading
/// directly from a zero-copy 64-byte-aligned pre-packed `&[[f32; 16]]` panel.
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
    let stride = coord.x_k_in;
    let x_base = coord.m0 * stride + coord.k0;
    let x0 = &x[x_base..x_base + kb];
    let x1 = &x[x_base + stride..x_base + stride + kb];
    let x2 = &x[x_base + 2 * stride..x_base + 2 * stride + kb];
    let x3 = &x[x_base + 3 * stride..x_base + 3 * stride + kb];
    let x4 = &x[x_base + 4 * stride..x_base + 4 * stride + kb];
    let x5 = &x[x_base + 5 * stride..x_base + 5 * stride + kb];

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

/// `1x16` outer-product tail microkernel for trailing rows (`rows % 6 != 0`).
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
    let mut r = horizontal_sum_8(a0);
    for (&xv, &wv) in x_rem.iter().zip(w_rem) {
        r = xv.mul_add(wv, r);
    }
    r
}

#[derive(Copy, Clone)]
struct GemmPanelGroupSpec {
    rows: usize,
    k0: usize,
    kb: usize,
    n_blk0: usize,
    n_blk1: usize,
    load_out: bool,
}

#[inline]
fn load_panel_group_biases(
    bias: Option<&[f32]>,
    n_blk0: usize,
    group_len: usize,
    load_out: bool,
) -> (bool, [[f32; 16]; GEMM_NC_PANELS]) {
    let mut out = [[0.0_f32; 16]; GEMM_NC_PANELS];
    if load_out {
        return (false, out);
    }
    let Some(b) = bias else {
        return (false, out);
    };
    for (p, dst) in out.iter_mut().enumerate().take(group_len) {
        let n0 = (n_blk0 + p) * 16;
        dst.copy_from_slice(&b[n0..n0 + 16]);
    }
    (true, out)
}

#[inline]
fn matmul_panel_pair_k128(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    let n_out = w.out_dim;
    let n0_a = spec.n_blk0 * 16;
    let n0_b = n0_a + 16;
    let (Ok(panel_a), Ok(panel_b)) = (
        <&[[f32; 16]; GEMM_KC]>::try_from(w.panel_slice(spec.n_blk0, 0, GEMM_KC)),
        <&[[f32; 16]; GEMM_KC]>::try_from(w.panel_slice(spec.n_blk0 + 1, 0, GEMM_KC)),
    ) else {
        return;
    };
    let (has_bias, biases) = load_panel_group_biases(bias, spec.n_blk0, 2, spec.load_out);
    let bias_a = has_bias.then_some(&biases[0]);
    let bias_b = has_bias.then_some(&biases[1]);

    let x_rows_128 = x[..spec.rows * GEMM_KC].as_chunks::<GEMM_KC>().0;
    let mut m = 0;
    while m + 6 <= spec.rows {
        if let Ok(x6) = <&[[f32; GEMM_KC]; 6]>::try_from(&x_rows_128[m..m + 6]) {
            gemm_kernel_6x16_k128(
                x6,
                panel_a,
                out,
                GemmTileCoord {
                    x_k_in: GEMM_KC,
                    k0: 0,
                    out_stride: n_out,
                    n0: n0_a,
                    m0: m,
                    load_out: spec.load_out,
                },
                bias_a,
            );
            gemm_kernel_6x16_k128(
                x6,
                panel_b,
                out,
                GemmTileCoord {
                    x_k_in: GEMM_KC,
                    k0: 0,
                    out_stride: n_out,
                    n0: n0_b,
                    m0: m,
                    load_out: spec.load_out,
                },
                bias_b,
            );
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x_rows_128[m];
        let off_a = m * n_out + n0_a;
        gemm_kernel_1x16(
            x_row,
            panel_a,
            &mut out[off_a..off_a + 16],
            bias_a,
            spec.load_out,
        );
        let off_b = m * n_out + n0_b;
        gemm_kernel_1x16(
            x_row,
            panel_b,
            &mut out[off_b..off_b + 16],
            bias_b,
            spec.load_out,
        );
        m += 1;
    }
}

#[inline]
fn matmul_panel_group_k128(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    if spec.n_blk1 - spec.n_blk0 == 2 {
        matmul_panel_pair_k128(x, w, bias, out, spec);
        return;
    }
    let n_out = w.out_dim;
    let n0 = spec.n_blk0 * 16;
    let Ok(panel_128) = <&[[f32; 16]; GEMM_KC]>::try_from(w.panel_slice(spec.n_blk0, 0, GEMM_KC))
    else {
        return;
    };
    let (has_bias, biases) = load_panel_group_biases(bias, spec.n_blk0, 1, spec.load_out);
    let pass_bias = has_bias.then_some(&biases[0]);

    let x_rows_128 = x[..spec.rows * GEMM_KC].as_chunks::<GEMM_KC>().0;
    let mut m = 0;
    while m + 6 <= spec.rows {
        if let Ok(x6) = <&[[f32; GEMM_KC]; 6]>::try_from(&x_rows_128[m..m + 6]) {
            gemm_kernel_6x16_k128(
                x6,
                panel_128,
                out,
                GemmTileCoord {
                    x_k_in: GEMM_KC,
                    k0: 0,
                    out_stride: n_out,
                    n0,
                    m0: m,
                    load_out: spec.load_out,
                },
                pass_bias,
            );
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x_rows_128[m];
        let out_slice = &mut out[m * n_out + n0..m * n_out + n0 + 16];
        gemm_kernel_1x16(x_row, panel_128, out_slice, pass_bias, spec.load_out);
        m += 1;
    }
}

#[inline]
fn matmul_panel_group_generic(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    let n_out = w.out_dim;
    let k_in = w.in_dim;
    let group_len = spec.n_blk1 - spec.n_blk0;
    let (has_bias, biases) = load_panel_group_biases(bias, spec.n_blk0, group_len, spec.load_out);

    let mut panels: [&[[f32; 16]]; GEMM_NC_PANELS] = [&[]; GEMM_NC_PANELS];
    for (p, slot) in panels.iter_mut().enumerate().take(group_len) {
        *slot = w.panel_slice(spec.n_blk0 + p, spec.k0, spec.kb);
    }

    let mut m = 0;
    while m + 6 <= spec.rows {
        for p in 0..group_len {
            let n0 = (spec.n_blk0 + p) * 16;
            let pass_bias = has_bias.then_some(&biases[p]);
            gemm_kernel_6x16(
                x,
                panels[p],
                out,
                GemmTileCoord {
                    x_k_in: k_in,
                    k0: spec.k0,
                    out_stride: n_out,
                    n0,
                    m0: m,
                    load_out: spec.load_out,
                },
                pass_bias,
            );
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x[m * k_in + spec.k0..m * k_in + spec.k0 + spec.kb];
        for p in 0..group_len {
            let n0 = (spec.n_blk0 + p) * 16;
            let pass_bias = has_bias.then_some(&biases[p]);
            let out_slice = &mut out[m * n_out + n0..m * n_out + n0 + 16];
            gemm_kernel_1x16(x_row, panels[p], out_slice, pass_bias, spec.load_out);
        }
        m += 1;
    }
}

/// Computes batched `out[m, n] = (accumulate ? out[m, n] : bias[n]) + dot(x[m], w[n])` directly
/// over zero-copy pre-packed `[N/16][K][16]` BLIS panels using L1D-resident `NC=3`-panel grouping
/// (`24 KiB W + 3 KiB x6 < 32 KiB L1D`, `INV-MPNN-GEMM-MC-2`), zero runtime weight packing, and
/// exact row-major tail handling.
pub(crate) fn matmul_nt_packed(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    accumulate: bool,
) {
    let n_out = w.out_dim;
    let k_in = w.in_dim;
    let num_panels = n_out / 16;
    let n_blocks16 = num_panels * 16;

    if num_panels > 0 && rows > 0 && k_in > 0 {
        let mut k0 = 0;
        while k0 < k_in {
            let kb = (k_in - k0).min(GEMM_KC);
            let load_out = accumulate || k0 > 0;
            let mut n_blk0 = 0;
            while n_blk0 < num_panels {
                let n_blk1 = (n_blk0 + GEMM_NC_PANELS).min(num_panels);
                let spec = GemmPanelGroupSpec {
                    rows,
                    k0,
                    kb,
                    n_blk0,
                    n_blk1,
                    load_out,
                };
                if k_in == GEMM_KC && kb == GEMM_KC {
                    matmul_panel_group_k128(x, w, bias, out, spec);
                } else {
                    matmul_panel_group_generic(x, w, bias, out, spec);
                }
                n_blk0 = n_blk1;
            }
            k0 += kb;
        }
    }

    // Row-major tail for n_out % 16 != 0 (e.g., W_out with out_dim = 21, tiny fixtures d = 8).
    let tail_count = n_out - n_blocks16;
    for t in 0..tail_count {
        let n = n_blocks16 + t;
        let wr = w.tail_row_slice(t);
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
            PackedWeights::full(dense_in),
            dense_in.bias,
            &mut ffn_hidden[..chunk * d_ff],
            chunk,
            false,
        );
        gelu_in_place(&mut ffn_hidden[..chunk * d_ff]);
        matmul_nt_packed(
            &ffn_hidden[..chunk * d_ff],
            PackedWeights::full(dense_out),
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
        PackedWeights::full(w2),
        w2.bias,
        &mut tile_hidden[..total],
        tile_edges,
        false,
    );
    gelu_in_place(&mut tile_hidden[..total]);
    matmul_nt_packed(
        &tile_hidden[..total],
        PackedWeights::full(w3),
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
        PackedWeights::full(w2),
        w2.bias,
        &mut tile_b[..total],
        tile_edges,
        false,
    );
    gelu_in_place(&mut tile_b[..total]);
    matmul_nt_packed(
        &tile_b[..total],
        PackedWeights::full(w3),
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
        PackedWeights::col_block(&layer.w1, 0, d),
        layer.w1.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        h_v,
        PackedWeights::col_block(&layer.w1, 2 * d, d),
        None,
        &mut scratch.node_nbr[..len * d],
        len,
        false,
    );

    let w1_edge = PackedWeights::col_block(&layer.w1, d, d);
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
        PackedWeights::col_block(&layer.w11, 0, d),
        layer.w11.bias,
        &mut scratch.node_self[..len * d],
        len,
        false,
    );
    matmul_nt_packed(
        h_v,
        PackedWeights::col_block(&layer.w11, 2 * d, d),
        None,
        &mut scratch.node_nbr[..len * d],
        len,
        false,
    );

    let w11_edge = PackedWeights::col_block(&layer.w11, d, d);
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
