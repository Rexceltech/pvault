//! Pure Safe Rust SIMD-Friendly Zero-Copy Pre-Packed BLIS GEMM, Exact `erf`-GELU & `LayerNorm`
//! (`pvault_core::simd::blis_gemm`).
//!
//! Shared single source of truth for both `pvault_core::biophysics::pvtopo` (`PVTOPO01` v1) and
//! `pvault-core` neural inference kernels (`PVVEP05` / `PVTOPO01`): zero `unsafe`, zero runtime weight repacking, L1D-resident
//! `NC=2 x KC=128 x NR=16` panel blocking (`16 KiB W + 3 KiB x6 < 32 KiB L1D`), and branchless
//! 8-lane auto-vectorized activations for `x86-64-v3` (`AVX2+FMA`), `aarch64` (`NEON`), and
//! `wasm32` (`simd128`).

#![forbid(unsafe_code)]

/// L1D-resident panel group width for `KC = 128` (`2` panels × `8 KiB` = `16 KiB` + `3 KiB` `x6`
/// + `0.75 KiB` `out` = `19.75 KiB << 32 KiB` L1D).
pub const GEMM_NC_PANELS: usize = 2;

/// L1D-resident inner depth block (`KC = 128`; `128 * 16 * 4 B = 8 KiB` per pre-packed `W` panel).
pub const GEMM_KC: usize = 128;

/// L1D-resident panel group width for narrow stem depth `K = 59` (`4` panels × `59 × 64 B`
/// = `14.75 KiB` + `1.38 KiB` `x6` + `1.5 KiB` `out` = `17.63 KiB << 32 KiB` L1D, single-pass).
const GEMM_STEM59_NC_PANELS: usize = 4;

/// Closed 1-byte output accumulation policy for [`matmul_nt_packed_fused`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GemmOutputMode {
    /// Overwrite `out`: initialize from `bias` (if `Some`) else `0.0` before accumulating `x * W^T`.
    Overwrite = 0,
    /// Accumulate into existing `out` without adding `bias`.
    Accumulate = 1,
    /// Accumulate `bias + x * W^T` directly into existing `out` in-place (fusing residual add).
    AccumulateWithBias = 2,
}

/// Closed 1-byte fused activation epilogue applied strictly on the final `k0` write-back in
/// [`matmul_nt_packed_fused`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GemmEpilogue {
    /// Store raw `f32` dot-product output without activation.
    None = 0,
    /// Apply exact Gaussian `erf`-GELU ([`gelu_exact`]) in-register on the final `k0` pass.
    GeluExact = 1,
}

const _: () = assert!(core::mem::size_of::<GemmOutputMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<GemmOutputMode>>() == 1);
const _: () = assert!(core::mem::size_of::<GemmEpilogue>() == 1);
const _: () = assert!(core::mem::size_of::<Option<GemmEpilogue>>() == 1);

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

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TileInitMode {
    Zero = 0,
    Bias = 1,
    LoadOut = 2,
    LoadOutPlusBias = 3,
}

impl TileInitMode {
    #[inline]
    const fn for_k_slice(output_mode: GemmOutputMode, has_bias: bool, is_first_k: bool) -> Self {
        if !is_first_k {
            return Self::LoadOut;
        }
        match output_mode {
            GemmOutputMode::Overwrite => {
                if has_bias {
                    Self::Bias
                } else {
                    Self::Zero
                }
            }
            GemmOutputMode::Accumulate => Self::LoadOut,
            GemmOutputMode::AccumulateWithBias => {
                if has_bias {
                    Self::LoadOutPlusBias
                } else {
                    Self::LoadOut
                }
            }
        }
    }

    #[inline]
    const fn uses_bias(self) -> bool {
        matches!(self, Self::Bias | Self::LoadOutPlusBias)
    }
}

#[derive(Copy, Clone)]
struct GemmTileCoord {
    x_k_in: usize,
    k0: usize,
    out_stride: usize,
    n0: usize,
    m0: usize,
    init_mode: TileInitMode,
    epilogue: GemmEpilogue,
}

const INIT_ZERO: u8 = 0;
const INIT_BIAS: u8 = 1;
const INIT_LOAD_OUT: u8 = 2;
const INIT_LOAD_OUT_PLUS_BIAS: u8 = 3;

const EPI_NONE: u8 = 0;
const EPI_GELU: u8 = 1;

#[inline]
fn init_acc_6x16_const<const INIT: u8>(
    out: &[f32],
    m0: usize,
    out_stride: usize,
    n0: usize,
    bias: &[f32; 16],
) -> [[f32; 16]; 6] {
    match INIT {
        INIT_ZERO => [[0.0_f32; 16]; 6],
        INIT_BIAS => [*bias; 6],
        INIT_LOAD_OUT => {
            let mut a = [[0.0_f32; 16]; 6];
            for (r, dst) in a.iter_mut().enumerate() {
                let off = (m0 + r) * out_stride + n0;
                dst.copy_from_slice(&out[off..off + 16]);
            }
            a
        }
        _ => {
            let mut a = [[0.0_f32; 16]; 6];
            for (r, dst) in a.iter_mut().enumerate() {
                let off = (m0 + r) * out_stride + n0;
                let src = &out[off..off + 16];
                for j in 0..16 {
                    dst[j] = src[j] + bias[j];
                }
            }
            a
        }
    }
}

#[inline]
fn gelu_16_in_place(row: &mut [f32; 16]) {
    let (chunks, _) = row.as_chunks_mut::<8>();
    for chunk in chunks {
        for v in chunk.iter_mut() {
            *v = gelu_exact(*v);
        }
    }
}

#[inline]
fn store_acc_6x16_const<const EPI: u8>(
    out: &mut [f32],
    m0: usize,
    out_stride: usize,
    n0: usize,
    mut acc: [[f32; 16]; 6],
) {
    if EPI == EPI_GELU {
        for (r, row) in acc.iter_mut().enumerate() {
            gelu_16_in_place(row);
            let off = (m0 + r) * out_stride + n0;
            out[off..off + 16].copy_from_slice(row);
        }
    } else {
        for (r, src) in acc.iter().enumerate() {
            let off = (m0 + r) * out_stride + n0;
            out[off..off + 16].copy_from_slice(src);
        }
    }
}

/// Specialized `6x16` microkernel for compile-time constant inner dimension `K` (`59`, `128`, `256`),
/// accumulation mode `INIT`, and epilogue `EPI` — single base pointer `x_rows: &[[f32; K]; 6]`,
/// zero runtime branch dispatch, zero inner-loop bounds checks.
#[inline]
fn gemm_kernel_6x16_fixed<const K: usize, const INIT: u8, const EPI: u8>(
    x_rows: &[[f32; K]; 6],
    panel: &[[f32; 16]; K],
    out: &mut [f32],
    m0: usize,
    out_stride: usize,
    n0: usize,
    bias: &[f32; 16],
) {
    let mut acc = init_acc_6x16_const::<INIT>(out, m0, out_stride, n0, bias);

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

    store_acc_6x16_const::<EPI>(out, m0, out_stride, n0, acc);
}

/// `6x16` outer-product AVX2/NEON/SIMD128 microkernel (`12` `ymm` accumulators + `2` `w` loads +
/// `1` broadcast `x` = `15` `ymm` regs, zero register spills, zero horizontal reductions).
#[inline]
fn gemm_kernel_6x16(
    x: &[f32],
    panel: &[[f32; 16]],
    out: &mut [f32],
    coord: GemmTileCoord,
    bias: &[f32; 16],
) {
    let mut acc = match coord.init_mode {
        TileInitMode::Zero => {
            init_acc_6x16_const::<INIT_ZERO>(out, coord.m0, coord.out_stride, coord.n0, bias)
        }
        TileInitMode::Bias => {
            init_acc_6x16_const::<INIT_BIAS>(out, coord.m0, coord.out_stride, coord.n0, bias)
        }
        TileInitMode::LoadOut => {
            init_acc_6x16_const::<INIT_LOAD_OUT>(out, coord.m0, coord.out_stride, coord.n0, bias)
        }
        TileInitMode::LoadOutPlusBias => init_acc_6x16_const::<INIT_LOAD_OUT_PLUS_BIAS>(
            out,
            coord.m0,
            coord.out_stride,
            coord.n0,
            bias,
        ),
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

    match coord.epilogue {
        GemmEpilogue::None => {
            store_acc_6x16_const::<EPI_NONE>(out, coord.m0, coord.out_stride, coord.n0, acc);
        }
        GemmEpilogue::GeluExact => {
            store_acc_6x16_const::<EPI_GELU>(out, coord.m0, coord.out_stride, coord.n0, acc);
        }
    }
}

/// `1x16` outer-product tail microkernel for trailing rows (`rows % 6 != 0`).
#[inline]
fn gemm_kernel_1x16(
    x_row: &[f32],
    panel: &[[f32; 16]],
    out_slice: &mut [f32],
    bias: &[f32; 16],
    init_mode: TileInitMode,
    epilogue: GemmEpilogue,
) {
    let mut acc = match init_mode {
        TileInitMode::Zero => [0.0_f32; 16],
        TileInitMode::Bias => *bias,
        TileInitMode::LoadOut => {
            let mut a = [0.0_f32; 16];
            a.copy_from_slice(out_slice);
            a
        }
        TileInitMode::LoadOutPlusBias => {
            let mut a = [0.0_f32; 16];
            for j in 0..16 {
                a[j] = out_slice[j] + bias[j];
            }
            a
        }
    };

    for (&xv, wp) in x_row.iter().zip(panel) {
        for j in 0..16 {
            acc[j] = xv.mul_add(wp[j], acc[j]);
        }
    }
    match epilogue {
        GemmEpilogue::None => out_slice.copy_from_slice(&acc),
        GemmEpilogue::GeluExact => {
            gelu_16_in_place(&mut acc);
            out_slice.copy_from_slice(&acc);
        }
    }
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
    init_mode: TileInitMode,
    epilogue: GemmEpilogue,
}

#[inline]
fn load_panel_group_biases<const MAX_P: usize>(
    bias: Option<&[f32]>,
    n_blk0: usize,
    group_len: usize,
    init_mode: TileInitMode,
) -> [[f32; 16]; MAX_P] {
    let mut out = [[0.0_f32; 16]; MAX_P];
    if !init_mode.uses_bias() {
        return out;
    }
    let Some(b) = bias else {
        return out;
    };
    for (p, dst) in out.iter_mut().enumerate().take(group_len) {
        let n0 = (n_blk0 + p) * 16;
        dst.copy_from_slice(&b[n0..n0 + 16]);
    }
    out
}

#[inline]
fn run_fixed_pair_loop<const K: usize, const INIT: u8, const EPI: u8>(
    x_rows: &[[f32; K]],
    panels: [&[[f32; 16]; K]; 2],
    biases: &[[f32; 16]; 2],
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
    n_out: usize,
) {
    let n0_a = spec.n_blk0 * 16;
    let n0_b = n0_a + 16;
    let mut m = 0;
    while m + 6 <= spec.rows {
        if let Ok(x6) = <&[[f32; K]; 6]>::try_from(&x_rows[m..m + 6]) {
            gemm_kernel_6x16_fixed::<K, INIT, EPI>(x6, panels[0], out, m, n_out, n0_a, &biases[0]);
            gemm_kernel_6x16_fixed::<K, INIT, EPI>(x6, panels[1], out, m, n_out, n0_b, &biases[1]);
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x_rows[m];
        let off_a = m * n_out + n0_a;
        gemm_kernel_1x16(
            x_row,
            panels[0],
            &mut out[off_a..off_a + 16],
            &biases[0],
            spec.init_mode,
            spec.epilogue,
        );
        let off_b = m * n_out + n0_b;
        gemm_kernel_1x16(
            x_row,
            panels[1],
            &mut out[off_b..off_b + 16],
            &biases[1],
            spec.init_mode,
            spec.epilogue,
        );
        m += 1;
    }
}

#[inline]
fn run_fixed_quad_loop<const K: usize, const INIT: u8, const EPI: u8>(
    x_rows: &[[f32; K]],
    panels: [&[[f32; 16]; K]; 4],
    biases: &[[f32; 16]; 4],
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
    n_out: usize,
) {
    let n0_base = spec.n_blk0 * 16;
    let mut m = 0;
    while m + 6 <= spec.rows {
        if let Ok(x6) = <&[[f32; K]; 6]>::try_from(&x_rows[m..m + 6]) {
            gemm_kernel_6x16_fixed::<K, INIT, EPI>(
                x6, panels[0], out, m, n_out, n0_base, &biases[0],
            );
            gemm_kernel_6x16_fixed::<K, INIT, EPI>(
                x6,
                panels[1],
                out,
                m,
                n_out,
                n0_base + 16,
                &biases[1],
            );
            gemm_kernel_6x16_fixed::<K, INIT, EPI>(
                x6,
                panels[2],
                out,
                m,
                n_out,
                n0_base + 32,
                &biases[2],
            );
            gemm_kernel_6x16_fixed::<K, INIT, EPI>(
                x6,
                panels[3],
                out,
                m,
                n_out,
                n0_base + 48,
                &biases[3],
            );
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x_rows[m];
        for p in 0..4 {
            let off = m * n_out + n0_base + p * 16;
            gemm_kernel_1x16(
                x_row,
                panels[p],
                &mut out[off..off + 16],
                &biases[p],
                spec.init_mode,
                spec.epilogue,
            );
        }
        m += 1;
    }
}

#[inline]
fn run_fixed_panel_loop<const K: usize, const INIT: u8, const EPI: u8>(
    x_rows: &[[f32; K]],
    panels: &[&[[f32; 16]; K]],
    biases: &[[f32; 16]],
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
    n_out: usize,
) {
    if panels.len() == 1 {
        let panel = panels[0];
        let b0 = &biases[0];
        let n0 = spec.n_blk0 * 16;
        let mut m = 0;
        while m + 6 <= spec.rows {
            if let Ok(x6) = <&[[f32; K]; 6]>::try_from(&x_rows[m..m + 6]) {
                gemm_kernel_6x16_fixed::<K, INIT, EPI>(x6, panel, out, m, n_out, n0, b0);
            }
            m += 6;
        }
        while m < spec.rows {
            let x_row = &x_rows[m];
            let out_slice = &mut out[m * n_out + n0..m * n_out + n0 + 16];
            gemm_kernel_1x16(x_row, panel, out_slice, b0, spec.init_mode, spec.epilogue);
            m += 1;
        }
        return;
    }
    if panels.len() == 2 {
        let pair_b = [biases[0], biases[1]];
        run_fixed_pair_loop::<K, INIT, EPI>(
            x_rows,
            [panels[0], panels[1]],
            &pair_b,
            out,
            spec,
            n_out,
        );
        return;
    }
    if panels.len() == 4 {
        let quad_b = [biases[0], biases[1], biases[2], biases[3]];
        run_fixed_quad_loop::<K, INIT, EPI>(
            x_rows,
            [panels[0], panels[1], panels[2], panels[3]],
            &quad_b,
            out,
            spec,
            n_out,
        );
        return;
    }
    let n0_base = spec.n_blk0 * 16;
    let mut m = 0;
    while m + 6 <= spec.rows {
        if let Ok(x6) = <&[[f32; K]; 6]>::try_from(&x_rows[m..m + 6]) {
            for (p, &panel) in panels.iter().enumerate() {
                gemm_kernel_6x16_fixed::<K, INIT, EPI>(
                    x6,
                    panel,
                    out,
                    m,
                    n_out,
                    n0_base + p * 16,
                    &biases[p],
                );
            }
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x_rows[m];
        for (p, &panel) in panels.iter().enumerate() {
            let n0 = n0_base + p * 16;
            let out_slice = &mut out[m * n_out + n0..m * n_out + n0 + 16];
            gemm_kernel_1x16(
                x_row,
                panel,
                out_slice,
                &biases[p],
                spec.init_mode,
                spec.epilogue,
            );
        }
        m += 1;
    }
}

#[inline]
fn matmul_panel_group_fixed<const K: usize, const MAX_P: usize>(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    let group_len = spec.n_blk1 - spec.n_blk0;
    let biases = load_panel_group_biases::<MAX_P>(bias, spec.n_blk0, group_len, spec.init_mode);
    let n_out = w.out_dim;
    let Ok(first_panel) = <&[[f32; 16]; K]>::try_from(w.panel_slice(spec.n_blk0, 0, K)) else {
        return;
    };
    let mut panels: [&[[f32; 16]; K]; MAX_P] = [first_panel; MAX_P];
    for (p, slot) in panels.iter_mut().enumerate().take(group_len).skip(1) {
        let Ok(panel) = <&[[f32; 16]; K]>::try_from(w.panel_slice(spec.n_blk0 + p, 0, K)) else {
            return;
        };
        *slot = panel;
    }
    let active_panels = &panels[..group_len];
    let active_biases = &biases[..group_len];
    let x_rows = x[..spec.rows * K].as_chunks::<K>().0;

    match (spec.init_mode, spec.epilogue) {
        (TileInitMode::Zero, GemmEpilogue::None) => {
            run_fixed_panel_loop::<K, INIT_ZERO, EPI_NONE>(
                x_rows,
                active_panels,
                active_biases,
                out,
                spec,
                n_out,
            );
        }
        (TileInitMode::Bias, GemmEpilogue::None) => {
            run_fixed_panel_loop::<K, INIT_BIAS, EPI_NONE>(
                x_rows,
                active_panels,
                active_biases,
                out,
                spec,
                n_out,
            );
        }
        (TileInitMode::LoadOut, GemmEpilogue::None) => {
            run_fixed_panel_loop::<K, INIT_LOAD_OUT, EPI_NONE>(
                x_rows,
                active_panels,
                active_biases,
                out,
                spec,
                n_out,
            );
        }
        (TileInitMode::LoadOutPlusBias, GemmEpilogue::None) => {
            run_fixed_panel_loop::<K, INIT_LOAD_OUT_PLUS_BIAS, EPI_NONE>(
                x_rows,
                active_panels,
                active_biases,
                out,
                spec,
                n_out,
            );
        }
        (TileInitMode::Zero, GemmEpilogue::GeluExact) => {
            run_fixed_panel_loop::<K, INIT_ZERO, EPI_GELU>(
                x_rows,
                active_panels,
                active_biases,
                out,
                spec,
                n_out,
            );
        }
        (TileInitMode::Bias, GemmEpilogue::GeluExact) => {
            run_fixed_panel_loop::<K, INIT_BIAS, EPI_GELU>(
                x_rows,
                active_panels,
                active_biases,
                out,
                spec,
                n_out,
            );
        }
        (TileInitMode::LoadOut, GemmEpilogue::GeluExact) => {
            run_fixed_panel_loop::<K, INIT_LOAD_OUT, EPI_GELU>(
                x_rows,
                active_panels,
                active_biases,
                out,
                spec,
                n_out,
            );
        }
        (TileInitMode::LoadOutPlusBias, GemmEpilogue::GeluExact) => {
            run_fixed_panel_loop::<K, INIT_LOAD_OUT_PLUS_BIAS, EPI_GELU>(
                x_rows,
                active_panels,
                active_biases,
                out,
                spec,
                n_out,
            );
        }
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
    let biases =
        load_panel_group_biases::<GEMM_NC_PANELS>(bias, spec.n_blk0, group_len, spec.init_mode);

    let mut panels: [&[[f32; 16]]; GEMM_NC_PANELS] = [&[]; GEMM_NC_PANELS];
    for (p, slot) in panels.iter_mut().enumerate().take(group_len) {
        *slot = w.panel_slice(spec.n_blk0 + p, spec.k0, spec.kb);
    }

    let mut m = 0;
    while m + 6 <= spec.rows {
        for p in 0..group_len {
            let n0 = (spec.n_blk0 + p) * 16;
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
                    init_mode: spec.init_mode,
                    epilogue: spec.epilogue,
                },
                &biases[p],
            );
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x[m * k_in + spec.k0..m * k_in + spec.k0 + spec.kb];
        for p in 0..group_len {
            let n0 = (spec.n_blk0 + p) * 16;
            let out_slice = &mut out[m * n_out + n0..m * n_out + n0 + 16];
            gemm_kernel_1x16(
                x_row,
                panels[p],
                out_slice,
                &biases[p],
                spec.init_mode,
                spec.epilogue,
            );
        }
        m += 1;
    }
}

#[inline]
fn apply_zero_depth_output(
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    n_out: usize,
    output_mode: GemmOutputMode,
    epilogue: GemmEpilogue,
) {
    for m in 0..rows {
        let row = &mut out[m * n_out..(m + 1) * n_out];
        for (n, dst) in row.iter_mut().enumerate() {
            let b_val = bias.map_or(0.0, |b| b[n]);
            let val = match output_mode {
                GemmOutputMode::Overwrite => b_val,
                GemmOutputMode::Accumulate => *dst,
                GemmOutputMode::AccumulateWithBias => *dst + b_val,
            };
            *dst = match epilogue {
                GemmEpilogue::None => val,
                GemmEpilogue::GeluExact => gelu_exact(val),
            };
        }
    }
}

#[inline]
fn matmul_row_major_tail(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    output_mode: GemmOutputMode,
    epilogue: GemmEpilogue,
) {
    let n_out = w.out_dim;
    let k_in = w.in_dim;
    let n_blocks16 = (n_out / 16) * 16;
    let tail_count = n_out - n_blocks16;
    for t in 0..tail_count {
        let n = n_blocks16 + t;
        let wr = w.tail_row_slice(t);
        let b_val = bias.map_or(0.0, |b| b[n]);
        for m in 0..rows {
            let val = dot_1x1(&x[m * k_in..(m + 1) * k_in], wr);
            let dst = &mut out[m * n_out + n];
            let sum = match output_mode {
                GemmOutputMode::Overwrite => val + b_val,
                GemmOutputMode::Accumulate => *dst + val,
                GemmOutputMode::AccumulateWithBias => (*dst + b_val) + val,
            };
            *dst = match epilogue {
                GemmEpilogue::None => sum,
                GemmEpilogue::GeluExact => gelu_exact(sum),
            };
        }
    }
}

/// Computes batched `out[m, n] = epilogue(init(out[m, n], bias[n]) + dot(x[m], w[n]))` directly
/// over zero-copy pre-packed `[N/16][K][16]` BLIS panels using single-pass L1D-resident panel
/// grouping (`NC=4` for `K=59`, `NC=2` for `K=128`, `NC=1` for `K=256`), fused in-register
/// [`GemmEpilogue`], and exact row-major tail handling.
pub fn matmul_nt_packed_fused(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    output_mode: GemmOutputMode,
    epilogue: GemmEpilogue,
) {
    let n_out = w.out_dim;
    let k_in = w.in_dim;
    if rows == 0 || n_out == 0 {
        return;
    }
    if k_in == 0 {
        apply_zero_depth_output(bias, out, rows, n_out, output_mode, epilogue);
        return;
    }

    let num_panels = n_out / 16;
    let has_bias = bias.is_some();

    if num_panels > 0 {
        if k_in == 256 {
            // Single-pass L1D-resident `NC=1` panel (`16 KiB W + 6 KiB x6 = 22 KiB < 32 KiB` L1D)
            // keeping all 12 AVX2 accumulators in registers across all 256 inner steps with zero
            // intermediate `out` load/store traffic.
            let init0 = TileInitMode::for_k_slice(output_mode, has_bias, true);
            for n_blk0 in 0..num_panels {
                matmul_panel_group_fixed::<256, 1>(
                    x,
                    w,
                    bias,
                    out,
                    GemmPanelGroupSpec {
                        rows,
                        k0: 0,
                        kb: 256,
                        n_blk0,
                        n_blk1: n_blk0 + 1,
                        init_mode: init0,
                        epilogue,
                    },
                );
            }
        } else if k_in == 59 {
            let init_mode = TileInitMode::for_k_slice(output_mode, has_bias, true);
            let mut n_blk0 = 0;
            while n_blk0 < num_panels {
                let n_blk1 = (n_blk0 + GEMM_STEM59_NC_PANELS).min(num_panels);
                let spec = GemmPanelGroupSpec {
                    rows,
                    k0: 0,
                    kb: 59,
                    n_blk0,
                    n_blk1,
                    init_mode,
                    epilogue,
                };
                matmul_panel_group_fixed::<59, GEMM_STEM59_NC_PANELS>(x, w, bias, out, spec);
                n_blk0 = n_blk1;
            }
        } else {
            let mut k0 = 0;
            while k0 < k_in {
                let kb = (k_in - k0).min(GEMM_KC);
                let init_mode = TileInitMode::for_k_slice(output_mode, has_bias, k0 == 0);
                let slice_epilogue = if k0 + kb == k_in {
                    epilogue
                } else {
                    GemmEpilogue::None
                };
                let mut n_blk0 = 0;
                while n_blk0 < num_panels {
                    let n_blk1 = (n_blk0 + GEMM_NC_PANELS).min(num_panels);
                    let spec = GemmPanelGroupSpec {
                        rows,
                        k0,
                        kb,
                        n_blk0,
                        n_blk1,
                        init_mode,
                        epilogue: slice_epilogue,
                    };
                    if k_in == GEMM_KC && kb == GEMM_KC {
                        matmul_panel_group_fixed::<GEMM_KC, GEMM_NC_PANELS>(x, w, bias, out, spec);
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
    matmul_row_major_tail(x, w, bias, out, rows, output_mode, epilogue);
}

/// Computes batched `out[m, n] = (accumulate ? out[m, n] : bias[n]) + dot(x[m], w[n])` directly
/// over zero-copy pre-packed `[N/16][K][16]` BLIS panels using L1D-resident `NC=4 x KC=64`
/// panel blocking (`16 KiB W + 1.5 KiB x6 < 32 KiB` L1D), zero runtime weight packing, and exact
/// row-major tail handling.
#[inline]
pub fn matmul_nt_packed(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    accumulate: bool,
) {
    let mode = if accumulate {
        GemmOutputMode::Accumulate
    } else {
        GemmOutputMode::Overwrite
    };
    matmul_nt_packed_fused(x, w, bias, out, rows, mode, GemmEpilogue::None);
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

    #[test]
    fn matmul_nt_packed_fused_exhaustive_modes_epilogues_and_degenerate_dims() {
        let shapes = [
            (0, 16, 64),
            (5, 0, 64),
            (1, 16, 0),
            (7, 21, 0),
            (13, 64, 0),
            (6, 13, 0),
            (1, 16, 59),
            (7, 48, 59),
            (13, 64, 64),
            (19, 80, 65),
            (13, 256, 128),
            (19, 128, 256),
            (7, 21, 17),
            (37, 32, 131),
        ];
        for (rows, out_dim, in_dim) in shapes {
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
            let init: Vec<f32> = (0..rows * out_dim)
                .map(|i| ((i % 7) as f32) * 0.3 - 0.4)
                .collect();

            for use_bias in [false, true] {
                let b_opt = use_bias.then_some(bias.as_slice());
                for mode in [
                    GemmOutputMode::Overwrite,
                    GemmOutputMode::Accumulate,
                    GemmOutputMode::AccumulateWithBias,
                ] {
                    for epilogue in [GemmEpilogue::None, GemmEpilogue::GeluExact] {
                        let mut out = init.clone();
                        matmul_nt_packed_fused(&x, w, b_opt, &mut out, rows, mode, epilogue);
                        for m in 0..rows {
                            for n in 0..out_dim {
                                let b_val = b_opt.map_or(0.0, |b| b[n]);
                                let mut expected = match mode {
                                    GemmOutputMode::Overwrite => b_val,
                                    GemmOutputMode::Accumulate => init[m * out_dim + n],
                                    GemmOutputMode::AccumulateWithBias => {
                                        init[m * out_dim + n] + b_val
                                    }
                                };
                                for k in 0..in_dim {
                                    expected += x[m * in_dim + k] * w_rm[n * in_dim + k];
                                }
                                if epilogue == GemmEpilogue::GeluExact {
                                    expected = gelu_exact(expected);
                                }
                                let got = out[m * out_dim + n];
                                assert!(
                                    (got - expected).abs() < 2e-5,
                                    "shape=({rows},{out_dim},{in_dim}) bias={use_bias} mode={mode:?} epi={epilogue:?} ({m},{n}): got {got}, expected {expected}",
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matmul_nt_packed_fused_handles_nonzero_col_offset_subblock() {
        let rows = 13;
        let out_dim = 80;
        let full_in_dim = 192;
        let col_offset = 64;
        let in_dim = 128;
        let x: Vec<f32> = (0..rows * in_dim)
            .map(|i| ((i * 5 + 1) % 17) as f32 * 0.09 - 0.7)
            .collect();
        let w_rm: Vec<f32> = (0..out_dim * full_in_dim)
            .map(|i| ((i * 13 + 7) % 29) as f32 * 0.06 - 0.8)
            .collect();
        let (panels, tail) = pack_row_major(&w_rm, out_dim, full_in_dim);
        let w = PackedWeights {
            panels: &panels,
            tail: &tail,
            out_dim,
            in_dim,
            full_in_dim,
            col_offset,
        };
        let bias: Vec<f32> = (0..out_dim).map(|i| i as f32 * 0.03 - 0.5).collect();
        let mut out = vec![0.25_f32; rows * out_dim];
        matmul_nt_packed_fused(
            &x,
            w,
            Some(&bias),
            &mut out,
            rows,
            GemmOutputMode::AccumulateWithBias,
            GemmEpilogue::GeluExact,
        );
        for m in 0..rows {
            for n in 0..out_dim {
                let mut expected = 0.25_f32 + bias[n];
                for k in 0..in_dim {
                    expected += x[m * in_dim + k] * w_rm[n * full_in_dim + col_offset + k];
                }
                expected = gelu_exact(expected);
                let got = out[m * out_dim + n];
                assert!(
                    (got - expected).abs() < 2e-5,
                    "col_offset ({m},{n}): got {got}, expected {expected}"
                );
            }
        }
    }
}
