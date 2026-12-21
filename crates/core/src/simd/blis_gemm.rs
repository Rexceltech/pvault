//! Pure Safe Rust SIMD-Friendly Zero-Copy Pre-Packed BLIS GEMM, Exact `erf`-GELU & `LayerNorm`
//! (`pvault_core::simd::blis_gemm`).
//!
//! Shared single source of truth for both `pvault_core::biophysics::pvtopo` (`PVTOPO01` v1) and
//! `pvault-core` neural inference kernels (`PVVEP08` / `PVTOPO01`): zero `unsafe`, zero runtime
//! weight repacking, L1D-resident `NC=2 × KC=128 × NR=16` panel blocking (`16 KiB W + 3 KiB x6 < 32 KiB`
//! L1D, plus exact tail slices `32`/`64` for `PVVEP08` `EvoTowerV6` `K=160/320`), and branchless
//! 8-lane auto-vectorized activations for `x86-64-v3` (`AVX2+FMA`), `aarch64` (`NEON`), and
//! `wasm32` (`simd128`).

#![forbid(unsafe_code)]

/// L1D-resident panel group width for `KC = 128` (`2` panels = `32` output columns).
pub const GEMM_NC_PANELS: usize = 2;

/// L1D-resident inner depth block (`KC = 128`; `2` panels × `8 KiB` = `16 KiB` `W` [4 of 8 L1D
/// ways] + `3 KiB` `x6` + `0.75 KiB` `out6` = `19.75 KiB << 32 KiB` L1D).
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
    /// Apply branchless logistic sigmoid ([`sigmoid_f32`]) in-register on the final `k0` pass.
    Sigmoid = 2,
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

/// Applies `LayerNorm(D, eps, ddof = 0)` out-of-place from `src` directly into `dst`,
/// eliminating a separate `copy_from_slice` pass while keeping the active row L1D-resident.
///
/// Enforces a uniform 4-way length clamp `d = min(src, dst, gamma, beta)` prior to 8-lane
/// chunking so chunk counts and remainder offsets match identically across all four slices.
#[inline]
pub fn layer_norm_into_eps(src: &[f32], dst: &mut [f32], gamma: &[f32], beta: &[f32], eps: f32) {
    let d = src.len().min(dst.len()).min(gamma.len()).min(beta.len());
    if d == 0 {
        return;
    }
    let src = &src[..d];
    let dst = &mut dst[..d];
    let gamma = &gamma[..d];
    let beta = &beta[..d];

    let (sc, sr) = src.as_chunks::<8>();
    let mut sum8 = [0.0_f32; 8];
    for c in sc {
        for i in 0..8 {
            sum8[i] += c[i];
        }
    }
    let mut sum = horizontal_sum_8(sum8);
    for &v in sr {
        sum += v;
    }
    let inv_d = (d as f32).recip();
    let mean = sum * inv_d;

    let mut var8 = [0.0_f32; 8];
    for c in sc {
        for i in 0..8 {
            let diff = c[i] - mean;
            var8[i] = diff.mul_add(diff, var8[i]);
        }
    }
    let mut var_sum = horizontal_sum_8(var8);
    for &v in sr {
        let diff = v - mean;
        var_sum = diff.mul_add(diff, var_sum);
    }
    let inv_std = (var_sum * inv_d + eps).sqrt().recip();

    let (dc, dr) = dst.as_chunks_mut::<8>();
    let (gc, gr) = gamma.as_chunks::<8>();
    let (bc, br) = beta.as_chunks::<8>();
    for (((sv, dv), gv), bv) in sc.iter().zip(dc.iter_mut()).zip(gc).zip(bc) {
        for i in 0..8 {
            dv[i] = ((sv[i] - mean) * inv_std).mul_add(gv[i], bv[i]);
        }
    }
    for (((&sv, dv), &g), &b) in sr.iter().zip(dr.iter_mut()).zip(gr).zip(br) {
        *dv = ((sv - mean) * inv_std).mul_add(g, b);
    }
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
}

const INIT_ZERO: u8 = 0;
const INIT_BIAS: u8 = 1;
const INIT_LOAD_OUT: u8 = 2;
const INIT_LOAD_OUT_PLUS_BIAS: u8 = 3;

const EPI_NONE: u8 = 0;
const EPI_GELU: u8 = 1;
const EPI_SIGMOID: u8 = 2;

#[inline]
fn sigmoid_16_in_place(row: &mut [f32; 16]) {
    const LOG2_E: f32 = core::f32::consts::LOG2_E;
    const MAGIC_ROUND: f32 = 12_582_912.0_f32;
    const LN2_HI: f32 = 0.693_145_75_f32;
    const LN2_LO: f32 = 1.428_606_8e-6_f32;
    // Domain proof: ax in [0.0, 60.0] => kf = round_even(ax * LOG2_E) in [0, 87],
    // t = 1.5*2^23 + kf => t.to_bits() = 0x4B40_0000 + kf,
    // 0x4B40_007F - t.to_bits() = (127 - kf) in [40, 127], << 23 => exact 2^(-kf).
    const EXP_BIAS_BASE: u32 = 0x4B40_007F;
    for v in row.iter_mut() {
        let x = *v;
        // NaN-preserving upper clamp: compiles to a single branchless `vminps` (60.0 first operand)
        // on AVX2 / `f32x4.pmin` on WASM `simd128` while propagating `NaN` identically to `sigmoid_f32`.
        let abs_x = x.abs();
        let ax = if abs_x > 60.0_f32 { 60.0_f32 } else { abs_x };
        let t = ax.mul_add(LOG2_E, MAGIC_ROUND);
        let kf = t - MAGIC_ROUND;
        let r = kf.mul_add(LN2_LO, kf.mul_add(LN2_HI, -ax));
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
        let exp_bits = EXP_BIAS_BASE.wrapping_sub(t.to_bits()) << 23;
        let e = poly * f32::from_bits(exp_bits);
        let inv = (1.0_f32 + e).recip();
        *v = if x >= 0.0_f32 { inv } else { e * inv };
    }
}

#[inline]
fn init_acc_6x16_const<const INIT: u8>(
    out6: &[f32],
    stride: usize,
    n0: usize,
    bias: &[f32; 16],
) -> [[f32; 16]; 6] {
    match INIT {
        INIT_ZERO => [[0.0_f32; 16]; 6],
        INIT_BIAS => [*bias; 6],
        INIT_LOAD_OUT => {
            let mut a = [[0.0_f32; 16]; 6];
            if let Some(tail) = out6.get(n0..)
                && tail.len() >= 5 * stride + 16
            {
                let mut off = 0;
                for dst in &mut a {
                    dst.copy_from_slice(&tail[off..off + 16]);
                    off += stride;
                }
            }
            a
        }
        _ => {
            let mut a = [[0.0_f32; 16]; 6];
            if let Some(tail) = out6.get(n0..)
                && tail.len() >= 5 * stride + 16
            {
                let mut off = 0;
                for dst in &mut a {
                    let src = &tail[off..off + 16];
                    for j in 0..16 {
                        dst[j] = src[j] + bias[j];
                    }
                    off += stride;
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
fn apply_epilogue_6x16<const EPI: u8>(tail: &mut [f32], stride: usize) {
    let mut off = 0;
    if EPI == EPI_GELU {
        for _ in 0..6 {
            if let Ok(row) = <&mut [f32; 16]>::try_from(&mut tail[off..off + 16]) {
                gelu_16_in_place(row);
            }
            off += stride;
        }
    } else if EPI == EPI_SIGMOID {
        for _ in 0..6 {
            if let Ok(row) = <&mut [f32; 16]>::try_from(&mut tail[off..off + 16]) {
                sigmoid_16_in_place(row);
            }
            off += stride;
        }
    }
}

#[inline]
fn store_acc_6x16_const<const EPI: u8>(
    out6: &mut [f32],
    stride: usize,
    n0: usize,
    acc: &[[f32; 16]; 6],
) {
    let Some(tail) = out6.get_mut(n0..) else {
        return;
    };
    if tail.len() < 5 * stride + 16 {
        return;
    }
    // Store all 6 accumulator rows straight from `ymm0..ymm11` into L1D-hot `out6` first so
    // epilogue activation never forces a 384 B stack spill frame on `acc`.
    let mut off = 0;
    for src in acc {
        tail[off..off + 16].copy_from_slice(src);
        off += stride;
    }
    if EPI != EPI_NONE {
        apply_epilogue_6x16::<EPI>(tail, stride);
    }
}

#[inline]
fn fma_step_6x16(acc: &mut [[f32; 16]; 6], xs: [f32; 6], wp: &[f32; 16]) {
    for r in 0..6 {
        let xv = xs[r];
        let acc_r = &mut acc[r];
        for j in 0..16 {
            acc_r[j] = xv.mul_add(wp[j], acc_r[j]);
        }
    }
}

/// Specialized `6x16` microkernel for compile-time constant row stride `K_STRIDE` (`59`, `128`,
/// `160`, `256`, `320`, `512`, `640`), inner depth block `KC` (`32`, `59`, `64`, `128`),
/// accumulation mode `INIT`, and epilogue `EPI` — single base pointer `x_rows: &[[f32; K_STRIDE]; 6]`,
/// 4x unrolled depth loop for multiples of 4, zero runtime branch dispatch, zero inner-loop bounds
/// checks, and `15` `ymm` regs (`12` accumulators + `2` `W` + `1` `x`).
#[inline]
fn gemm_kernel_6x16_fixed<const K_STRIDE: usize, const KC: usize, const INIT: u8, const EPI: u8>(
    x_rows: &[[f32; K_STRIDE]; 6],
    k0: usize,
    panel: &[[f32; 16]; KC],
    out6: &mut [f32],
    stride: usize,
    n0: usize,
    bias: &[f32; 16],
) {
    let (Some(x0), Some(x1), Some(x2), Some(x3), Some(x4), Some(x5)) = (
        x_rows[0]
            .get(k0..k0 + KC)
            .and_then(|s| <&[f32; KC]>::try_from(s).ok()),
        x_rows[1]
            .get(k0..k0 + KC)
            .and_then(|s| <&[f32; KC]>::try_from(s).ok()),
        x_rows[2]
            .get(k0..k0 + KC)
            .and_then(|s| <&[f32; KC]>::try_from(s).ok()),
        x_rows[3]
            .get(k0..k0 + KC)
            .and_then(|s| <&[f32; KC]>::try_from(s).ok()),
        x_rows[4]
            .get(k0..k0 + KC)
            .and_then(|s| <&[f32; KC]>::try_from(s).ok()),
        x_rows[5]
            .get(k0..k0 + KC)
            .and_then(|s| <&[f32; KC]>::try_from(s).ok()),
    ) else {
        return;
    };

    let mut acc = init_acc_6x16_const::<INIT>(out6, stride, n0, bias);

    if KC.is_multiple_of(4) {
        let mut kk = 0;
        while kk < KC {
            for sub in 0..4 {
                let k = kk + sub;
                fma_step_6x16(
                    &mut acc,
                    [x0[k], x1[k], x2[k], x3[k], x4[k], x5[k]],
                    &panel[k],
                );
            }
            kk += 4;
        }
    } else {
        for kk in 0..KC {
            fma_step_6x16(
                &mut acc,
                [x0[kk], x1[kk], x2[kk], x3[kk], x4[kk], x5[kk]],
                &panel[kk],
            );
        }
    }

    store_acc_6x16_const::<EPI>(out6, stride, n0, &acc);
}

/// `6x16` outer-product AVX2/NEON/SIMD128 microkernel with compile-time hoisted `INIT` and `EPI`
/// (`12` `ymm` accumulators + `2` `w` loads + `1` broadcast `x` = `15` `ymm` regs, zero register
/// spills, zero per-tile mode branching).
#[inline]
fn gemm_kernel_6x16_const<const INIT: u8, const EPI: u8>(
    x: &[f32],
    panel: &[[f32; 16]],
    out: &mut [f32],
    coord: GemmTileCoord,
    bias: &[f32; 16],
) {
    let out6 = &mut out[coord.m0 * coord.out_stride..(coord.m0 + 6) * coord.out_stride];
    let mut acc = init_acc_6x16_const::<INIT>(out6, coord.out_stride, coord.n0, bias);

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
        fma_step_6x16(
            &mut acc,
            [x0[kk], x1[kk], x2[kk], x3[kk], x4[kk], x5[kk]],
            &panel[kk],
        );
    }

    store_acc_6x16_const::<EPI>(out6, coord.out_stride, coord.n0, &acc);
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
        GemmEpilogue::Sigmoid => {
            sigmoid_16_in_place(&mut acc);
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
fn run_fixed_panel_loop<const K_STRIDE: usize, const KC: usize, const INIT: u8, const EPI: u8>(
    x_rows: &[[f32; K_STRIDE]],
    panels: &[&[[f32; 16]; KC]],
    biases: &[[f32; 16]],
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
    n_out: usize,
) {
    let k0 = spec.k0;
    let n0_base = spec.n_blk0 * 16;
    let mut m = 0;
    while m + 6 <= spec.rows {
        if let Ok(x6) = <&[[f32; K_STRIDE]; 6]>::try_from(&x_rows[m..m + 6]) {
            let out6 = &mut out[m * n_out..(m + 6) * n_out];
            for (p, &panel) in panels.iter().enumerate() {
                gemm_kernel_6x16_fixed::<K_STRIDE, KC, INIT, EPI>(
                    x6,
                    k0,
                    panel,
                    out6,
                    n_out,
                    n0_base + p * 16,
                    &biases[p],
                );
            }
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x_rows[m][k0..k0 + KC];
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
fn dispatch_fixed_panel_init<const K_STRIDE: usize, const KC: usize, const EPI: u8>(
    x_rows: &[[f32; K_STRIDE]],
    active_panels: &[&[[f32; 16]; KC]],
    active_biases: &[[f32; 16]],
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
    n_out: usize,
) {
    match spec.init_mode {
        TileInitMode::Zero => run_fixed_panel_loop::<K_STRIDE, KC, INIT_ZERO, EPI>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            n_out,
        ),
        TileInitMode::Bias => run_fixed_panel_loop::<K_STRIDE, KC, INIT_BIAS, EPI>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            n_out,
        ),
        TileInitMode::LoadOut => run_fixed_panel_loop::<K_STRIDE, KC, INIT_LOAD_OUT, EPI>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            n_out,
        ),
        TileInitMode::LoadOutPlusBias => {
            run_fixed_panel_loop::<K_STRIDE, KC, INIT_LOAD_OUT_PLUS_BIAS, EPI>(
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
fn collect_fixed_panels<const KC: usize, const MAX_P: usize>(
    w: PackedWeights<'_>,
    spec: GemmPanelGroupSpec,
) -> Option<[&[[f32; 16]; KC]; MAX_P]> {
    let group_len = spec.n_blk1 - spec.n_blk0;
    let first_panel = <&[[f32; 16]; KC]>::try_from(w.panel_slice(spec.n_blk0, spec.k0, KC)).ok()?;
    let mut panels: [&[[f32; 16]; KC]; MAX_P] = [first_panel; MAX_P];
    for (p, slot) in panels.iter_mut().enumerate().take(group_len).skip(1) {
        *slot = <&[[f32; 16]; KC]>::try_from(w.panel_slice(spec.n_blk0 + p, spec.k0, KC)).ok()?;
    }
    Some(panels)
}

#[inline]
fn matmul_panel_group_fixed<const K_STRIDE: usize, const KC: usize, const MAX_P: usize>(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    let group_len = spec.n_blk1 - spec.n_blk0;
    let biases = load_panel_group_biases::<MAX_P>(bias, spec.n_blk0, group_len, spec.init_mode);
    let Some(panels) = collect_fixed_panels::<KC, MAX_P>(w, spec) else {
        return;
    };
    let active_panels = &panels[..group_len];
    let active_biases = &biases[..group_len];
    let x_rows = x[..spec.rows * K_STRIDE].as_chunks::<K_STRIDE>().0;

    match spec.epilogue {
        GemmEpilogue::None => dispatch_fixed_panel_init::<K_STRIDE, KC, EPI_NONE>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            w.out_dim,
        ),
        GemmEpilogue::GeluExact => dispatch_fixed_panel_init::<K_STRIDE, KC, EPI_GELU>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            w.out_dim,
        ),
        GemmEpilogue::Sigmoid => dispatch_fixed_panel_init::<K_STRIDE, KC, EPI_SIGMOID>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            w.out_dim,
        ),
    }
}

/// First `k0 = 0` depth slice of a multi-slice fixed-`K` GEMM: always `EPI_NONE` (`4` `INIT` arms).
#[inline]
fn matmul_panel_group_fixed_first<const K_STRIDE: usize, const KC: usize, const MAX_P: usize>(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    let group_len = spec.n_blk1 - spec.n_blk0;
    let biases = load_panel_group_biases::<MAX_P>(bias, spec.n_blk0, group_len, spec.init_mode);
    let Some(panels) = collect_fixed_panels::<KC, MAX_P>(w, spec) else {
        return;
    };
    let x_rows = x[..spec.rows * K_STRIDE].as_chunks::<K_STRIDE>().0;
    dispatch_fixed_panel_init::<K_STRIDE, KC, EPI_NONE>(
        x_rows,
        &panels[..group_len],
        &biases[..group_len],
        out,
        spec,
        w.out_dim,
    );
}

/// Interior depth slice (`0 < k0 < K_STRIDE - KC`) of a multi-slice fixed-`K` GEMM: always
/// `INIT_LOAD_OUT` + `EPI_NONE` (`1` monomorphization, zero bias loads).
#[inline]
fn matmul_panel_group_fixed_mid<const K_STRIDE: usize, const KC: usize, const MAX_P: usize>(
    x: &[f32],
    w: PackedWeights<'_>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    let group_len = spec.n_blk1 - spec.n_blk0;
    let Some(panels) = collect_fixed_panels::<KC, MAX_P>(w, spec) else {
        return;
    };
    let zero_biases = [[0.0_f32; 16]; MAX_P];
    let x_rows = x[..spec.rows * K_STRIDE].as_chunks::<K_STRIDE>().0;
    run_fixed_panel_loop::<K_STRIDE, KC, INIT_LOAD_OUT, EPI_NONE>(
        x_rows,
        &panels[..group_len],
        &zero_biases[..group_len],
        out,
        spec,
        w.out_dim,
    );
}

/// Final depth slice (`k0 = K_STRIDE - KC > 0`) of a multi-slice fixed-`K` GEMM: always
/// `INIT_LOAD_OUT` (`3` `EPI` arms, zero bias loads).
#[inline]
fn matmul_panel_group_fixed_last<const K_STRIDE: usize, const KC: usize, const MAX_P: usize>(
    x: &[f32],
    w: PackedWeights<'_>,
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
) {
    let group_len = spec.n_blk1 - spec.n_blk0;
    let Some(panels) = collect_fixed_panels::<KC, MAX_P>(w, spec) else {
        return;
    };
    let zero_biases = [[0.0_f32; 16]; MAX_P];
    let active_panels = &panels[..group_len];
    let active_biases = &zero_biases[..group_len];
    let x_rows = x[..spec.rows * K_STRIDE].as_chunks::<K_STRIDE>().0;

    match spec.epilogue {
        GemmEpilogue::None => run_fixed_panel_loop::<K_STRIDE, KC, INIT_LOAD_OUT, EPI_NONE>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            w.out_dim,
        ),
        GemmEpilogue::GeluExact => run_fixed_panel_loop::<K_STRIDE, KC, INIT_LOAD_OUT, EPI_GELU>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            w.out_dim,
        ),
        GemmEpilogue::Sigmoid => run_fixed_panel_loop::<K_STRIDE, KC, INIT_LOAD_OUT, EPI_SIGMOID>(
            x_rows,
            active_panels,
            active_biases,
            out,
            spec,
            w.out_dim,
        ),
    }
}

#[inline]
fn run_generic_panel_loop<const INIT: u8, const EPI: u8>(
    x: &[f32],
    panels: &[&[[f32; 16]]],
    biases: &[[f32; 16]],
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
    dims: (usize, usize),
) {
    let (n_out, k_in) = dims;
    let n0_base = spec.n_blk0 * 16;
    let mut m = 0;
    while m + 6 <= spec.rows {
        for (p, &panel) in panels.iter().enumerate() {
            gemm_kernel_6x16_const::<INIT, EPI>(
                x,
                panel,
                out,
                GemmTileCoord {
                    x_k_in: k_in,
                    k0: spec.k0,
                    out_stride: n_out,
                    n0: n0_base + p * 16,
                    m0: m,
                },
                &biases[p],
            );
        }
        m += 6;
    }
    while m < spec.rows {
        let x_row = &x[m * k_in + spec.k0..m * k_in + spec.k0 + spec.kb];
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
fn dispatch_generic_panel_init<const EPI: u8>(
    x: &[f32],
    panels: &[&[[f32; 16]]],
    biases: &[[f32; 16]],
    out: &mut [f32],
    spec: GemmPanelGroupSpec,
    dims: (usize, usize),
) {
    match spec.init_mode {
        TileInitMode::Zero => {
            run_generic_panel_loop::<INIT_ZERO, EPI>(x, panels, biases, out, spec, dims);
        }
        TileInitMode::Bias => {
            run_generic_panel_loop::<INIT_BIAS, EPI>(x, panels, biases, out, spec, dims);
        }
        TileInitMode::LoadOut => {
            run_generic_panel_loop::<INIT_LOAD_OUT, EPI>(x, panels, biases, out, spec, dims);
        }
        TileInitMode::LoadOutPlusBias => {
            run_generic_panel_loop::<INIT_LOAD_OUT_PLUS_BIAS, EPI>(
                x, panels, biases, out, spec, dims,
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
    let group_len = spec.n_blk1 - spec.n_blk0;
    let biases =
        load_panel_group_biases::<GEMM_NC_PANELS>(bias, spec.n_blk0, group_len, spec.init_mode);

    let mut panels: [&[[f32; 16]]; GEMM_NC_PANELS] = [&[]; GEMM_NC_PANELS];
    for (p, slot) in panels.iter_mut().enumerate().take(group_len) {
        *slot = w.panel_slice(spec.n_blk0 + p, spec.k0, spec.kb);
    }
    let active_panels = &panels[..group_len];
    let active_biases = &biases[..group_len];
    let dims = (w.out_dim, w.in_dim);

    match spec.epilogue {
        GemmEpilogue::None => {
            dispatch_generic_panel_init::<EPI_NONE>(
                x,
                active_panels,
                active_biases,
                out,
                spec,
                dims,
            );
        }
        GemmEpilogue::GeluExact => {
            dispatch_generic_panel_init::<EPI_GELU>(
                x,
                active_panels,
                active_biases,
                out,
                spec,
                dims,
            );
        }
        GemmEpilogue::Sigmoid => {
            dispatch_generic_panel_init::<EPI_SIGMOID>(
                x,
                active_panels,
                active_biases,
                out,
                spec,
                dims,
            );
        }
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
                GemmEpilogue::Sigmoid => sigmoid_f32(val),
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
                GemmEpilogue::Sigmoid => sigmoid_f32(sum),
            };
        }
    }
}

/// Unified compile-time-specialized BLIS panel driver for `K_STRIDE = q * KC + REM` (`KC = 128`
/// L1D-resident full depth blocks + optional exact tail slice `REM ∈ {32, 64}`).
///
/// Prunes unreachable `(INIT × EPI)` monomorphizations by slice role (first slice never runs an
/// epilogue, interior slices run `LoadOut + None` only, final slice runs `LoadOut` only) while
/// matching [`matmul_generic_blocked`]'s exact `KC = 128` + tail depth-slicing and ascending
/// `k = 0..K_STRIDE` IEEE-754 `f32::mul_add` accumulation order (`0 ULP` bit-exact).
#[inline]
fn matmul_k_fixed_blocked<
    const K_STRIDE: usize,
    const KC: usize,
    const REM: usize,
    const NC_PANELS: usize,
>(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    output_mode: GemmOutputMode,
    epilogue: GemmEpilogue,
) {
    const {
        assert!(K_STRIDE > 0 && KC > 0 && K_STRIDE % KC == REM);
        assert!(REM == 0 || K_STRIDE > KC);
    }
    let num_panels = w.out_dim / 16;
    let has_bias = bias.is_some();
    let first_init = TileInitMode::for_k_slice(output_mode, has_bias, true);
    let mut n_blk0 = 0;
    while n_blk0 < num_panels {
        let n_blk1 = (n_blk0 + NC_PANELS).min(num_panels);
        if K_STRIDE == KC {
            let spec = GemmPanelGroupSpec {
                rows,
                k0: 0,
                kb: KC,
                n_blk0,
                n_blk1,
                init_mode: first_init,
                epilogue,
            };
            matmul_panel_group_fixed::<K_STRIDE, KC, NC_PANELS>(x, w, bias, out, spec);
        } else {
            let first_spec = GemmPanelGroupSpec {
                rows,
                k0: 0,
                kb: KC,
                n_blk0,
                n_blk1,
                init_mode: first_init,
                epilogue: GemmEpilogue::None,
            };
            matmul_panel_group_fixed_first::<K_STRIDE, KC, NC_PANELS>(x, w, bias, out, first_spec);

            let last_kc = if REM == 0 { KC } else { REM };
            let last_k0 = K_STRIDE - last_kc;
            let mut k0 = KC;
            while k0 < last_k0 {
                let mid_spec = GemmPanelGroupSpec {
                    rows,
                    k0,
                    kb: KC,
                    n_blk0,
                    n_blk1,
                    init_mode: TileInitMode::LoadOut,
                    epilogue: GemmEpilogue::None,
                };
                matmul_panel_group_fixed_mid::<K_STRIDE, KC, NC_PANELS>(x, w, out, mid_spec);
                k0 += KC;
            }

            let last_spec = GemmPanelGroupSpec {
                rows,
                k0: last_k0,
                kb: last_kc,
                n_blk0,
                n_blk1,
                init_mode: TileInitMode::LoadOut,
                epilogue,
            };
            if REM == 0 {
                matmul_panel_group_fixed_last::<K_STRIDE, KC, NC_PANELS>(x, w, out, last_spec);
            } else {
                matmul_panel_group_fixed_last::<K_STRIDE, REM, NC_PANELS>(x, w, out, last_spec);
            }
        }
        n_blk0 = n_blk1;
    }
}

#[inline]
fn matmul_generic_blocked(
    x: &[f32],
    w: PackedWeights<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    rows: usize,
    output_mode: GemmOutputMode,
    epilogue: GemmEpilogue,
) {
    let num_panels = w.out_dim / 16;
    let k_in = w.in_dim;
    let has_bias = bias.is_some();
    let mut n_blk0 = 0;
    while n_blk0 < num_panels {
        let n_blk1 = (n_blk0 + GEMM_NC_PANELS).min(num_panels);
        let mut k0 = 0;
        while k0 < k_in {
            let kb = (k_in - k0).min(GEMM_KC);
            let init_mode = TileInitMode::for_k_slice(output_mode, has_bias, k0 == 0);
            let slice_epilogue = if k0 + kb == k_in {
                epilogue
            } else {
                GemmEpilogue::None
            };
            let spec = GemmPanelGroupSpec {
                rows,
                k0,
                kb,
                n_blk0,
                n_blk1,
                init_mode,
                epilogue: slice_epilogue,
            };
            matmul_panel_group_generic(x, w, bias, out, spec);
            k0 += kb;
        }
        n_blk0 = n_blk1;
    }
}

/// Computes batched `out[m, n] = epilogue(init(out[m, n], bias[n]) + dot(x[m], w[n]))` directly
/// over zero-copy pre-packed `[N/16][K][16]` BLIS panels using L1D-resident fixed-`K` blocking
/// (`NC=4` for `K=59`; `KC=128 × NC=2` + exact `32`/`64` tail slices for `K ∈ {128, 160, 256,
/// 320, 512, 640}`), fused in-register [`GemmEpilogue`], and exact row-major tail handling.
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

    if num_panels > 0 {
        match k_in {
            59 => matmul_k_fixed_blocked::<59, 59, 0, GEMM_STEM59_NC_PANELS>(
                x,
                w,
                bias,
                out,
                rows,
                output_mode,
                epilogue,
            ),
            128 => matmul_k_fixed_blocked::<128, GEMM_KC, 0, GEMM_NC_PANELS>(
                x,
                w,
                bias,
                out,
                rows,
                output_mode,
                epilogue,
            ),
            160 => matmul_k_fixed_blocked::<160, GEMM_KC, 32, GEMM_NC_PANELS>(
                x,
                w,
                bias,
                out,
                rows,
                output_mode,
                epilogue,
            ),
            256 => matmul_k_fixed_blocked::<256, GEMM_KC, 0, GEMM_NC_PANELS>(
                x,
                w,
                bias,
                out,
                rows,
                output_mode,
                epilogue,
            ),
            320 => matmul_k_fixed_blocked::<320, GEMM_KC, 64, GEMM_NC_PANELS>(
                x,
                w,
                bias,
                out,
                rows,
                output_mode,
                epilogue,
            ),
            512 => matmul_k_fixed_blocked::<512, GEMM_KC, 0, GEMM_NC_PANELS>(
                x,
                w,
                bias,
                out,
                rows,
                output_mode,
                epilogue,
            ),
            640 => matmul_k_fixed_blocked::<640, GEMM_KC, 0, GEMM_NC_PANELS>(
                x,
                w,
                bias,
                out,
                rows,
                output_mode,
                epilogue,
            ),
            _ => matmul_generic_blocked(x, w, bias, out, rows, output_mode, epilogue),
        }
    }

    // Row-major tail for n_out % 16 != 0 (e.g., W_out with out_dim = 21, tiny fixtures d = 8).
    matmul_row_major_tail(x, w, bias, out, rows, output_mode, epilogue);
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
            (7, 13, 128),
            (1, 16, 256),
            (5, 32, 256),
            (7, 48, 256),
            (13, 85, 256),
            (19, 128, 256),
            (25, 256, 256),
            (7, 21, 17),
            (37, 32, 131),
            (13, 64, 384),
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
                    for epilogue in [
                        GemmEpilogue::None,
                        GemmEpilogue::GeluExact,
                        GemmEpilogue::Sigmoid,
                    ] {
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
                                expected = match epilogue {
                                    GemmEpilogue::None => expected,
                                    GemmEpilogue::GeluExact => gelu_exact(expected),
                                    GemmEpilogue::Sigmoid => sigmoid_f32(expected),
                                };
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
        for (in_dim, full_in_dim, col_offset, epilogue) in [
            (128, 192, 64, GemmEpilogue::GeluExact),
            (160, 224, 64, GemmEpilogue::GeluExact),
            (256, 320, 64, GemmEpilogue::Sigmoid),
            (320, 384, 64, GemmEpilogue::Sigmoid),
            (512, 576, 64, GemmEpilogue::None),
            (640, 704, 64, GemmEpilogue::GeluExact),
        ] {
            let rows = 13;
            let out_dim = 85;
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
                epilogue,
            );
            for m in 0..rows {
                for n in 0..out_dim {
                    let mut expected = 0.25_f32 + bias[n];
                    for k in 0..in_dim {
                        expected += x[m * in_dim + k] * w_rm[n * full_in_dim + col_offset + k];
                    }
                    expected = match epilogue {
                        GemmEpilogue::None => expected,
                        GemmEpilogue::GeluExact => gelu_exact(expected),
                        GemmEpilogue::Sigmoid => sigmoid_f32(expected),
                    };
                    let got = out[m * out_dim + n];
                    assert!(
                        (got - expected).abs() < 2e-5,
                        "col_offset in={in_dim} ({m},{n}): got {got}, expected {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn layer_norm_into_eps_matches_in_place_and_clamps_mismatched_lengths() {
        let eps = 1e-5_f32;
        for d in [0usize, 1, 7, 8, 10, 16, 128, 131] {
            let src: Vec<f32> = (0..d).map(|i| (i as f32) * 0.13 - 2.5).collect();
            let gamma: Vec<f32> = (0..d).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect();
            let beta: Vec<f32> = (0..d).map(|i| -0.3 + (i % 7) as f32 * 0.07).collect();
            let mut expected = src.clone();
            layer_norm_in_place_eps(&mut expected, &gamma, &beta, eps);
            let mut got = vec![999.0_f32; d];
            layer_norm_into_eps(&src, &mut got, &gamma, &beta, eps);
            for i in 0..d {
                assert_eq!(
                    got[i].to_bits(),
                    expected[i].to_bits(),
                    "0 ULP parity mismatch at d={d}, i={i}"
                );
            }
        }

        // Mismatched gamma/beta lengths with non-multiple-of-8 d (sentinel check for stale tails).
        let src_10: Vec<f32> = (0..10).map(|i| (i as f32) * 0.25 - 1.0).collect();
        for g_len in [6usize, 10, 16, 17] {
            let gamma: Vec<f32> = (0..g_len).map(|i| 1.0 + (i as f32) * 0.05).collect();
            let beta: Vec<f32> = (0..17).map(|i| -0.2 + (i as f32) * 0.03).collect();
            let eff_d = src_10.len().min(g_len);
            let mut expected = src_10[..eff_d].to_vec();
            layer_norm_in_place_eps(&mut expected, &gamma[..eff_d], &beta[..eff_d], eps);
            let sentinel = -777.0_f32;
            let mut dst = vec![sentinel; 10];
            layer_norm_into_eps(&src_10, &mut dst, &gamma, &beta, eps);
            for i in 0..eff_d {
                assert_eq!(
                    dst[i].to_bits(),
                    expected[i].to_bits(),
                    "mismatched gamma len={g_len}, i={i}: got {}, expected {}",
                    dst[i],
                    expected[i]
                );
            }
            for &tail_v in &dst[eff_d..] {
                assert_eq!(tail_v.to_bits(), sentinel.to_bits());
            }
        }
    }

    #[test]
    fn sigmoid_epilogue_preserves_nan_and_matches_sigmoid_f32_on_nonfinite_across_all_paths() {
        // Covers fixed 6x16 (`K = 128`, `K = 256`), generic 6x16 (`K = 17`), `1x16` tail row
        // (`rows = 7` => 6 + 1), row-major tail (`out_dim = 21` => 16 panel + 5 tail), and `K = 0`.
        let out_dim = 21usize;
        let rows = 7usize;
        let probes = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            100.0_f32,
            -100.0_f32,
            0.0_f32,
            1.25_f32,
        ];
        for in_dim in [0usize, 17, 128, 160, 256, 320, 512, 640] {
            let x = vec![0.0_f32; rows * in_dim];
            let w_rm = vec![0.0_f32; out_dim * in_dim];
            let (panels, tail) = pack_row_major(&w_rm, out_dim, in_dim);
            let w = PackedWeights {
                panels: &panels,
                tail: &tail,
                out_dim,
                in_dim,
                full_in_dim: in_dim,
                col_offset: 0,
            };
            for &probe in &probes {
                let bias = vec![probe; out_dim];
                let mut out = vec![0.0_f32; rows * out_dim];
                matmul_nt_packed_fused(
                    &x,
                    w,
                    Some(&bias),
                    &mut out,
                    rows,
                    GemmOutputMode::Overwrite,
                    GemmEpilogue::Sigmoid,
                );
                let expected = sigmoid_f32(probe);
                for m in 0..rows {
                    for n in 0..out_dim {
                        let got = out[m * out_dim + n];
                        if probe.is_nan() {
                            assert!(
                                got.is_nan(),
                                "K={in_dim} ({m},{n}) must propagate NaN across panel & tail paths, got {got}"
                            );
                        } else {
                            assert!(
                                (got - expected).abs() <= 1e-6,
                                "K={in_dim} probe={probe} ({m},{n}): got {got}, expected {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn run_generic_reference(
        x: &[f32],
        w: PackedWeights<'_>,
        bias: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        output_mode: GemmOutputMode,
        epilogue: GemmEpilogue,
    ) {
        if rows == 0 || w.out_dim == 0 {
            return;
        }
        if w.in_dim == 0 {
            apply_zero_depth_output(bias, out, rows, w.out_dim, output_mode, epilogue);
            return;
        }
        if w.out_dim / 16 > 0 {
            matmul_generic_blocked(x, w, bias, out, rows, output_mode, epilogue);
        }
        matmul_row_major_tail(x, w, bias, out, rows, output_mode, epilogue);
    }

    #[test]
    fn matmul_specialized_k_shapes_are_strictly_bit_identical_to_generic_blocked() {
        let specialized_ks = [59usize, 128, 160, 256, 320, 512, 640];
        let row_counts = [0usize, 1, 5, 6, 7, 13, 24];
        let out_dims = [16usize, 21, 32, 48, 85];

        for &in_dim in &specialized_ks {
            for &out_dim in &out_dims {
                let w_rm: Vec<f32> = (0..out_dim * in_dim)
                    .map(|i| match i % 29 {
                        0 => -0.0_f32,
                        1 => f32::MIN_POSITIVE * 0.5_f32,
                        2 => -f32::MIN_POSITIVE * 0.25_f32,
                        _ => ((i * 11 + 5) % 23) as f32 * 0.08 - 0.88,
                    })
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
                let bias: Vec<f32> = (0..out_dim)
                    .map(|i| {
                        if i % 11 == 0 {
                            -0.0_f32
                        } else {
                            (i as f32) * 0.03 - 0.35
                        }
                    })
                    .collect();

                for &rows in &row_counts {
                    let x: Vec<f32> = (0..rows * in_dim)
                        .map(|i| match i % 31 {
                            0 => -0.0_f32,
                            1 => f32::MIN_POSITIVE * 0.5_f32,
                            _ => ((i * 7 + 3) % 19) as f32 * 0.11 - 0.95,
                        })
                        .collect();
                    let init: Vec<f32> = (0..rows * out_dim)
                        .map(|i| {
                            if i % 13 == 0 {
                                -0.0_f32
                            } else {
                                ((i % 7) as f32) * 0.25 - 0.5
                            }
                        })
                        .collect();

                    for use_bias in [false, true] {
                        let b_opt = use_bias.then_some(bias.as_slice());
                        for mode in [
                            GemmOutputMode::Overwrite,
                            GemmOutputMode::Accumulate,
                            GemmOutputMode::AccumulateWithBias,
                        ] {
                            for epilogue in [
                                GemmEpilogue::None,
                                GemmEpilogue::GeluExact,
                                GemmEpilogue::Sigmoid,
                            ] {
                                let mut out_spec = init.clone();
                                let mut out_gen = init.clone();
                                matmul_nt_packed_fused(
                                    &x,
                                    w,
                                    b_opt,
                                    &mut out_spec,
                                    rows,
                                    mode,
                                    epilogue,
                                );
                                run_generic_reference(
                                    &x,
                                    w,
                                    b_opt,
                                    &mut out_gen,
                                    rows,
                                    mode,
                                    epilogue,
                                );
                                for i in 0..out_spec.len() {
                                    assert_eq!(
                                        out_spec[i].to_bits(),
                                        out_gen[i].to_bits(),
                                        "0-ULP mismatch: k={in_dim} out_dim={out_dim} rows={rows} bias={use_bias} mode={mode:?} epi={epilogue:?} idx={i} spec={} ({:#010x}) gen={} ({:#010x})",
                                        out_spec[i],
                                        out_spec[i].to_bits(),
                                        out_gen[i],
                                        out_gen[i].to_bits(),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matmul_specialized_k_shapes_bit_exact_on_zero_negzero_subnormals_and_col_offset() {
        for (in_dim, full_in_dim, col_offset) in [
            (160usize, 192usize, 32usize),
            (320, 384, 64),
            (512, 576, 64),
            (640, 704, 64),
        ] {
            let rows = 13usize;
            let out_dim = 53usize;
            let x: Vec<f32> = (0..rows * in_dim)
                .map(|i| match i % 5 {
                    0 => 0.0_f32,
                    1 => -0.0_f32,
                    2 => f32::MIN_POSITIVE * 0.125_f32,
                    3 => -f32::MIN_POSITIVE * 0.5_f32,
                    _ => 1.0e-20_f32,
                })
                .collect();
            let w_rm: Vec<f32> = (0..out_dim * full_in_dim)
                .map(|i| match i % 4 {
                    0 => -0.0_f32,
                    1 => 0.0_f32,
                    2 => -f32::MIN_POSITIVE * 0.25_f32,
                    _ => 1.0e-20_f32,
                })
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
            let bias = vec![-0.0_f32; out_dim];
            let init = vec![-0.0_f32; rows * out_dim];

            for mode in [
                GemmOutputMode::Overwrite,
                GemmOutputMode::Accumulate,
                GemmOutputMode::AccumulateWithBias,
            ] {
                for epilogue in [
                    GemmEpilogue::None,
                    GemmEpilogue::GeluExact,
                    GemmEpilogue::Sigmoid,
                ] {
                    let mut out_spec = init.clone();
                    let mut out_gen = init.clone();
                    matmul_nt_packed_fused(&x, w, Some(&bias), &mut out_spec, rows, mode, epilogue);
                    run_generic_reference(&x, w, Some(&bias), &mut out_gen, rows, mode, epilogue);
                    for i in 0..out_spec.len() {
                        assert_eq!(
                            out_spec[i].to_bits(),
                            out_gen[i].to_bits(),
                            "edge bit-exact mismatch: k={in_dim} col_offset={col_offset} mode={mode:?} epi={epilogue:?} idx={i}"
                        );
                    }
                }
            }
        }
    }
}
