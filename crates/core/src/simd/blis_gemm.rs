//! Pure Safe Rust SIMD-Friendly Zero-Copy Pre-Packed BLIS GEMM, Exact `erf`-GELU & `LayerNorm`
//! (`pvault_core::simd::blis_gemm`).
//!
//! Shared single source of truth for both `pvault_core::biophysics::pvtopo` (`PVTOPO01` v1) and
//! `pvault-core` neural inference kernels (`PVVEP05` / `PVTOPO01`): zero `unsafe`, zero runtime weight repacking, L1D-resident
//! `NC=2 x KC=128 x NR=16` panel blocking (`16 KiB W + 3 KiB x6 < 32 KiB L1D`), and branchless
//! 8-lane auto-vectorized activations for `x86-64-v3` (`AVX2+FMA`), `aarch64` (`NEON`), and
//! `wasm32` (`simd128`).

#![forbid(unsafe_code)]

/// L1D-resident panel group width (`2` panels × `8 KiB` = `16 KiB` + `3 KiB` `x6` + `0.75 KiB`
/// `out` = `19.75 KiB << 32 KiB` L1D).
pub const GEMM_NC_PANELS: usize = 2;

/// L1D-resident inner depth block (`KC = 128`; `128 * 16 * 4 B = 8 KiB` per pre-packed `W` panel).
pub const GEMM_KC: usize = 128;

/// Zero-copy view into a pre-packed `[out_dim / 16][full_in_dim][16]` + `[out_dim % 16][full_in_dim]`
/// weight matrix, exposing contiguous `&[[f32; 16]]` panel subslices over
/// `[col_offset .. col_offset + in_dim)`.
#[derive(Copy, Clone, Debug)]
pub struct PackedWeights<'a> {
    pub panels: &'a [[f32; 16]],
    pub tail: &'a [f32],
    pub out_dim: usize,
    pub in_dim: usize,
    pub full_in_dim: usize,
    pub col_offset: usize,
}

impl<'a> PackedWeights<'a> {
    /// Constructs a full-width view over a `16`-multiple pre-packed weight matrix (`tail` empty).
    #[inline]
    #[must_use]
    pub const fn from_panels(panels: &'a [[f32; 16]], out_dim: usize, in_dim: usize) -> Self {
        Self {
            panels,
            tail: &[],
            out_dim,
            in_dim,
            full_in_dim: in_dim,
            col_offset: 0,
        }
    }

    /// Borrows the `[kb][16]` pre-packed panel subslice for output panel `n_blk` at depth `k0`.
    #[inline]
    #[must_use]
    pub fn panel_slice(&self, n_blk: usize, k0: usize, kb: usize) -> &'a [[f32; 16]] {
        let start = n_blk * self.full_in_dim + self.col_offset + k0;
        &self.panels[start..start + kb]
    }

    /// Borrows the row-major tail slice for output row `out_dim / 16 * 16 + tail_row`.
    #[inline]
    #[must_use]
    pub fn tail_row_slice(&self, tail_row: usize) -> &'a [f32] {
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
pub fn exp_neg_f32(u: f32) -> f32 {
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

/// Exact Gaussian GELU $\frac{x}{2}(1 + \operatorname{erf}(x/\sqrt{2}))$ via Abramowitz & Stegun
/// 7.1.26 FMA Horner chain (`max |err| <= 1.2e-6` vs `torch.nn.GELU(approximate='none')`).
#[inline]
#[must_use]
pub fn gelu_exact(x: f32) -> f32 {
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

/// Applies exact Gaussian `erf`-GELU in-place over a flat slice (chunked by 8 for AVX2 / NEON / WASM `simd128`).
#[inline]
pub fn gelu_in_place(buf: &mut [f32]) {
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

/// Branchless pure-safe-Rust logistic sigmoid $\sigma(x) = 1 / (1 + e^{-x})$ using [`exp_neg_f32`]
/// (`max |err| <= 3e-6`, zero `expf@PLT` calls, auto-vectorizes across 8 AVX2 lanes).
#[inline]
#[must_use]
pub fn sigmoid_f32(x: f32) -> f32 {
    let c = x.clamp(-60.0_f32, 60.0_f32);
    let e = exp_neg_f32(-c.abs());
    let inv = (1.0_f32 + e).recip();
    if c >= 0.0_f32 { inv } else { e * inv }
}

/// Applies logistic sigmoid in-place over a flat slice (chunked by 8 for AVX2 / NEON / WASM `simd128`).
#[inline]
pub fn sigmoid_in_place(buf: &mut [f32]) {
    let (chunks, rem) = buf.as_chunks_mut::<8>();
    for chunk in chunks {
        for v in chunk.iter_mut() {
            *v = sigmoid_f32(*v);
        }
    }
    for v in rem {
        *v = sigmoid_f32(*v);
    }
}

/// Deterministic tree horizontal sum of 8 `f32` lanes matching AVX2 `vaddps` pair-reduction order.
#[inline]
#[must_use]
pub fn horizontal_sum_8(v: [f32; 8]) -> f32 {
    ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]))
}

/// Completes `LayerNorm(D, eps, ddof = 0)` given a pre-accumulated lane sum `sum`.
#[inline]
pub fn finish_layer_norm_eps(x: &mut [f32], sum: f32, gamma: &[f32], beta: &[f32], eps: f32) {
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
    let inv_std = (var_sum * inv_d + eps).sqrt().recip();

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

/// Applies `LayerNorm(D, eps, ddof = 0)` in-place over `x` using an 8-lane horizontal mean pass.
#[inline]
pub fn layer_norm_in_place_eps(x: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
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
    finish_layer_norm_eps(x, sum, gamma, beta, eps);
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

/// Specialized `6x16` microkernel for compile-time constant inner dimension `K` (`59`, `128`, `256`),
/// eliminating per-row GPR address recalculation (`lea`), `k0` split store/reloads, and slice bounds checks.
#[inline]
fn gemm_kernel_6x16_fixed<const K: usize>(
    x_rows: &[[f32; K]; 6],
    panel: &[[f32; 16]; K],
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

    for kk in 0..K {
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

/// `6x16` outer-product AVX2/NEON/SIMD128 microkernel (`12` `ymm` accumulators + `2` `w` loads +
/// `1` broadcast `x` = `15` `ymm` regs, zero register spills, zero horizontal reductions).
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
fn matmul_panel_pair_fixed<const K: usize>(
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
        <&[[f32; 16]; K]>::try_from(w.panel_slice(spec.n_blk0, 0, K)),
        <&[[f32; 16]; K]>::try_from(w.panel_slice(spec.n_blk0 + 1, 0, K)),
    ) else {
        return;
    };
    let (has_bias, biases) = load_panel_group_biases(bias, spec.n_blk0, 2, spec.load_out);
    let bias_a = has_bias.then_some(&biases[0]);
    let bias_b = has_bias.then_some(&biases[1]);

    let x_rows = x[..spec.rows * K].as_chunks::<K>().0;
    let mut m = 0;
    while m + 6 <= spec.rows {
        if let Ok(x6) = <&[[f32; K]; 6]>::try_from(&x_rows[m..m + 6]) {
            gemm_kernel_6x16_fixed::<K>(
                x6,
                panel_a,
                out,
                GemmTileCoord {
                    x_k_in: K,
                    k0: 0,
                    out_stride: n_out,
                    n0: n0_a,
                    m0: m,
                    load_out: spec.load_out,
                },
                bias_a,
            );
            gemm_kernel_6x16_fixed::<K>(
                x6,
                panel_b,
                out,
                GemmTileCoord {
                    x_k_in: K,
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
        let x_row = &x_rows[m];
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
fn matmul_panel_group_fixed<const K: usize>(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    if spec.n_blk1 - spec.n_blk0 == 2 {
        matmul_panel_pair_fixed::<K>(x, w, bias, out, spec);
        return;
    }
    let n_out = w.out_dim;
    let n0 = spec.n_blk0 * 16;
    let Ok(panel) = <&[[f32; 16]; K]>::try_from(w.panel_slice(spec.n_blk0, 0, K)) else {
        return;
    };
    let (has_bias, biases) = load_panel_group_biases(bias, spec.n_blk0, 1, spec.load_out);
    let pass_bias = has_bias.then_some(&biases[0]);

    let x_rows = x[..spec.rows * K].as_chunks::<K>().0;
    let mut m = 0;
    while m + 6 <= spec.rows {
        if let Ok(x6) = <&[[f32; K]; 6]>::try_from(&x_rows[m..m + 6]) {
            gemm_kernel_6x16_fixed::<K>(
                x6,
                panel,
                out,
                GemmTileCoord {
                    x_k_in: K,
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
        let x_row = &x_rows[m];
        let out_slice = &mut out[m * n_out + n0..m * n_out + n0 + 16];
        gemm_kernel_1x16(x_row, panel, out_slice, pass_bias, spec.load_out);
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
/// over zero-copy pre-packed `[N/16][K][16]` BLIS panels using L1D-resident `NC=2`-panel grouping
/// (`16 KiB W + 3 KiB x6 < 32 KiB L1D`), zero runtime weight packing, and exact row-major tail
/// handling.
pub fn matmul_nt_packed(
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
        if k_in == 256 {
            // Single-pass L1D-resident NC=1 panel (16 KiB W + 6 KiB x6 = 22 KiB < 32 KiB L1D)
            // keeping all 12 AVX2 accumulators in registers across all 256 inner steps.
            for n_blk0 in 0..num_panels {
                let spec = GemmPanelGroupSpec {
                    rows,
                    k0: 0,
                    kb: 256,
                    n_blk0,
                    n_blk1: n_blk0 + 1,
                    load_out: accumulate,
                };
                matmul_panel_group_fixed::<256>(x, w, bias, out, spec);
            }
        } else if k_in == 59 {
            let mut n_blk0 = 0;
            while n_blk0 < num_panels {
                let n_blk1 = (n_blk0 + GEMM_NC_PANELS).min(num_panels);
                let spec = GemmPanelGroupSpec {
                    rows,
                    k0: 0,
                    kb: 59,
                    n_blk0,
                    n_blk1,
                    load_out: accumulate,
                };
                matmul_panel_group_fixed::<59>(x, w, bias, out, spec);
                n_blk0 = n_blk1;
            }
        } else {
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
                        matmul_panel_group_fixed::<GEMM_KC>(x, w, bias, out, spec);
                    } else {
                        matmul_panel_group_generic(x, w, bias, out, spec);
                    }
                    n_blk0 = n_blk1;
                }
                k0 += kb;
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_row_major(w: &[f32], out_dim: usize, in_dim: usize) -> (Vec<[f32; 16]>, Vec<f32>) {
        let num_panels = out_dim / 16;
        let mut panels = vec![[0.0_f32; 16]; num_panels * in_dim];
        for p in 0..num_panels {
            for k in 0..in_dim {
                for lane in 0..16 {
                    panels[p * in_dim + k][lane] = w[(p * 16 + lane) * in_dim + k];
                }
            }
        }
        let tail_start = num_panels * 16;
        let tail = w[tail_start * in_dim..].to_vec();
        (panels, tail)
    }

    #[test]
    fn matmul_nt_packed_matches_naive_across_pvtopo_and_vep_shapes() {
        for (rows, out_dim, in_dim) in [
            (1, 16, 59),
            (7, 128, 59),
            (13, 256, 128),
            (19, 128, 256),
            (17, 13, 128),
            (37, 32, 131),
        ] {
            let x: Vec<f32> = (0..rows * in_dim)
                .map(|i| ((i * 7 + 3) % 19) as f32 * 0.1 - 0.9)
                .collect();
            let w_rm: Vec<f32> = (0..out_dim * in_dim)
                .map(|i| ((i * 11 + 5) % 23) as f32 * 0.08 - 0.8)
                .collect();
            let (panels, tail) = pack_row_major(&w_rm, out_dim, in_dim);
            let w = PackedWeights {
                panels: &panels,
                tail: &tail,
                out_dim,
                in_dim,
                full_in_dim: in_dim,
                col_offset: 0,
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
                        let mut expected = if accumulate {
                            init[m * out_dim + n]
                        } else {
                            bias[n]
                        };
                        for k in 0..in_dim {
                            expected += x[m * in_dim + k] * w_rm[n * in_dim + k];
                        }
                        assert!(
                            (out[m * out_dim + n] - expected).abs() < 2e-5,
                            "shape=({rows},{out_dim},{in_dim}) acc={accumulate} ({m},{n}): got {}, expected {expected}",
                            out[m * out_dim + n]
                        );
                    }
                }
            }
        }
    }
}
