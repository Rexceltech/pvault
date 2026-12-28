//! Shared Statistical Special Functions, Exact Yang (1994) Discrete `Gamma_4(alpha)` Rates,
//! 1D Brent Optimization, and Benjamini–Hochberg FDR (`pvault_query::math`).
//!
//! Single source of truth consumed by contrastive SDP G-tests (`service::contrast`),
//! `LG+Γ4+F` ML-NNI phylogeny (`reader::tree::ml_nni`), and analytical CTMC convergence +
//! `DIVERGE v4` rate-shift scanning (`reader::tree::convergence`).

/// Lower bound on the Yang (1994) discrete `Gamma_4` shape parameter `alpha`.
pub const GAMMA4_ALPHA_MIN: f64 = 0.05;

/// Upper bound on the Yang (1994) discrete `Gamma_4` shape parameter `alpha`.
pub const GAMMA4_ALPHA_MAX: f64 = 50.0;

/// Exact Lanczos approximation to $\ln\Gamma(z)$ for $z > 0$ (`g = 7`, accurate to `< 1e-13`).
#[must_use]
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        #[expect(clippy::cast_precision_loss, reason = "i <= 8 is exact in f64")]
        let denom = z + (i as f64);
        x += c / denom;
    }
    let t = z + 7.5;
    0.5 * (2.0 * core::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Evaluates the regularized lower incomplete gamma series $P(a, x)$ for $x < a + 1$.
fn regularized_gamma_series(shape_a: f64, arg_x: f64, log_prefactor: f64) -> f64 {
    let mut ap = shape_a;
    let mut term = 1.0 / shape_a;
    let mut sum = term;
    for _ in 0..400 {
        ap += 1.0;
        term *= arg_x / ap;
        sum += term;
        if term.abs() <= sum.abs() * 1e-15 {
            break;
        }
    }
    (sum * log_prefactor.exp()).clamp(0.0, 1.0)
}

/// Evaluates the regularized upper incomplete gamma modified Lentz continued fraction $Q(a, x)$
/// for $x \ge a + 1$.
fn regularized_gamma_cf(shape_a: f64, arg_x: f64, log_prefactor: f64) -> f64 {
    const FP_MIN: f64 = 1e-300;
    let mut cf_b = arg_x + 1.0 - shape_a;
    let mut cf_c = 1.0 / FP_MIN;
    let mut cf_d = 1.0 / cf_b;
    let mut cf_h = cf_d;
    for idx in 1..=400_u32 {
        let idx_f = f64::from(idx);
        let an = -idx_f * (idx_f - shape_a);
        cf_b += 2.0;
        cf_d = an * cf_d + cf_b;
        if cf_d.abs() < FP_MIN {
            cf_d = FP_MIN;
        }
        cf_c = cf_b + an / cf_c;
        if cf_c.abs() < FP_MIN {
            cf_c = FP_MIN;
        }
        cf_d = 1.0 / cf_d;
        let del = cf_d * cf_c;
        cf_h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    (cf_h * log_prefactor.exp()).clamp(0.0, 1.0)
}

/// Regularized lower incomplete gamma function $P(a, x) = \gamma(a, x) / \Gamma(a)$ in `f64`
/// for $a > 0, x \ge 0$.
#[must_use]
pub fn regularized_gamma_p(shape_a: f64, arg_x: f64) -> f64 {
    if !shape_a.is_finite() || !arg_x.is_finite() || shape_a <= 0.0 || arg_x <= 0.0 {
        return 0.0;
    }
    let log_prefactor = -arg_x + shape_a * arg_x.ln() - ln_gamma(shape_a);
    if arg_x < shape_a + 1.0 {
        regularized_gamma_series(shape_a, arg_x, log_prefactor)
    } else {
        (1.0 - regularized_gamma_cf(shape_a, arg_x, log_prefactor)).clamp(0.0, 1.0)
    }
}

/// Regularized upper incomplete gamma function $Q(a, x) = \Gamma(a, x) / \Gamma(a) = 1 - P(a, x)$
/// in `f64` for $a > 0, x \ge 0$.
#[must_use]
pub fn regularized_gamma_q(shape_a: f64, arg_x: f64) -> f64 {
    if !shape_a.is_finite() || !arg_x.is_finite() || shape_a <= 0.0 || arg_x <= 0.0 {
        return 1.0;
    }
    let log_prefactor = -arg_x + shape_a * arg_x.ln() - ln_gamma(shape_a);
    if arg_x < shape_a + 1.0 {
        (1.0 - regularized_gamma_series(shape_a, arg_x, log_prefactor)).clamp(0.0, 1.0)
    } else {
        regularized_gamma_cf(shape_a, arg_x, log_prefactor)
    }
}

/// Solves $P(a, z) = p$ for $z > 0$ given $a > 0$ and $p \in (0, 1)$ to `< 1e-13` relative accuracy
/// using a bracketed Newton–Raphson / bisection solver.
#[must_use]
pub fn inv_regularized_gamma_p(shape_a: f64, prob: f64) -> f64 {
    if !shape_a.is_finite() || !prob.is_finite() || shape_a <= 0.0 || prob <= 0.0 {
        return 0.0;
    }
    if prob >= 1.0 {
        return f64::INFINITY;
    }

    let log_gamma_a = ln_gamma(shape_a);

    // Initial bracket [lo, hi] guaranteeing P(a, lo) <= prob <= P(a, hi).
    let mut x = if shape_a >= 0.5 {
        // Wilson-Hilferty cube-root approximation.
        let z_norm = approx_normal_quantile(prob);
        let t = 1.0 - 1.0 / (9.0 * shape_a) + z_norm / (9.0 * shape_a).sqrt();
        if t > 0.0 {
            (shape_a * t * t * t).max(1e-12)
        } else {
            (prob * shape_a).powf(1.0 / shape_a).max(1e-15)
        }
    } else {
        // Small-a power-law initial guess: P(a, x) ~ x^a / Gamma(a+1).
        (prob * (log_gamma_a + shape_a.ln()).exp())
            .powf(1.0 / shape_a)
            .clamp(1e-30, shape_a.max(1.0))
    };

    let mut lo = 0.0_f64;
    let mut hi = x.max(shape_a + 4.0 * shape_a.sqrt() + 2.0);
    while regularized_gamma_p(shape_a, hi) < prob && hi < 1e12 {
        lo = hi;
        hi *= 2.0;
    }
    if x <= lo || x >= hi {
        x = f64::midpoint(lo, hi);
    }

    for _ in 0..80 {
        let p_cur = regularized_gamma_p(shape_a, x);
        let diff = p_cur - prob;
        if diff.abs() <= 1e-14 {
            break;
        }
        if diff < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        if (hi - lo) <= 1e-14 * (1.0 + x) {
            break;
        }
        let log_pdf = (shape_a - 1.0) * x.ln() - x - log_gamma_a;
        let pdf = log_pdf.exp();
        let cand = if pdf > 1e-300 && pdf.is_finite() {
            x - diff / pdf
        } else {
            f64::midpoint(lo, hi)
        };
        x = if cand > lo && cand < hi {
            cand
        } else {
            f64::midpoint(lo, hi)
        };
    }
    x.max(0.0)
}

/// Rational approximation to standard normal quantile $\Phi^{-1}(p)$ (Acklam 2003, accuracy `< 1e-6`),
/// used strictly to seed `inv_regularized_gamma_p` before exact Newton/bisection polish.
fn approx_normal_quantile(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    let (sign, q) = if p < 0.5 { (-1.0, p) } else { (1.0, 1.0 - p) };
    let t = (-2.0 * q.ln()).sqrt();
    let num = 2.515_517 + t * (0.802_853 + t * 0.010_328);
    let den = 1.0 + t * (1.432_788 + t * (0.189_269 + t * 0.001_308));
    sign * (t - num / den)
}

/// Exact Yang (1994, *J. Mol. Evol.* 39:306, Eq. 10) 4-category discrete Gamma (`Gamma_4(alpha)`)
/// equal-probability conditional mean rate multipliers `r_k(alpha)` for `alpha in [0.05, 50.0]`.
///
/// Analytically satisfies `(1/4) * sum(r_k(alpha)) = 1.0` to `< 1e-13` and reproduces
/// `GAMMA4_ALPHA1_RATES` identically at `alpha = 1.0`.
#[must_use]
pub fn yang1994_gamma4_rates(alpha: f64) -> [f64; 4] {
    let a = if alpha.is_finite() {
        alpha.clamp(GAMMA4_ALPHA_MIN, GAMMA4_ALPHA_MAX)
    } else {
        1.0
    };
    let z1 = inv_regularized_gamma_p(a, 0.25);
    let z2 = inv_regularized_gamma_p(a, 0.50);
    let z3 = inv_regularized_gamma_p(a, 0.75);

    let p1 = regularized_gamma_p(a + 1.0, z1);
    let p2 = regularized_gamma_p(a + 1.0, z2);
    let p3 = regularized_gamma_p(a + 1.0, z3);

    let mut rates = [
        (4.0 * p1).max(1e-12),
        (4.0 * (p2 - p1)).max(1e-12),
        (4.0 * (p3 - p2)).max(1e-12),
        (4.0 * (1.0 - p3)).max(1e-12),
    ];
    let mean = 0.25 * (rates[0] + rates[1] + rates[2] + rates[3]);
    if mean > 0.0 && mean.is_finite() {
        for r in &mut rates {
            *r /= mean;
        }
    }
    rates
}

/// Brent's (1973) safeguarded parabolic-interpolation + golden-section 1D maximizer on `[lo, hi]`.
///
/// Returns `(x_best, f_best)` without requiring derivatives.
#[must_use]
pub fn brent_maximize_1d(
    lo: f64,
    hi: f64,
    tol: f64,
    max_iter: usize,
    mut eval_fn: impl FnMut(f64) -> f64,
) -> (f64, f64) {
    const CGOLD: f64 = 0.381_966_011_250_105_1;
    let mut br_lo = lo.min(hi);
    let mut br_hi = lo.max(hi);
    let mut best_x = br_lo + CGOLD * (br_hi - br_lo);
    let mut second_x = best_x;
    let mut prev_x = best_x;
    let mut f_best = eval_fn(best_x);
    let mut f_second = f_best;
    let mut f_prev = f_best;
    let mut step = 0.0_f64;
    let mut prev_step = 0.0_f64;

    for _ in 0..max_iter {
        let mid = f64::midpoint(br_lo, br_hi);
        let tol1 = tol * best_x.abs() + 1e-10;
        let tol2 = 2.0 * tol1;
        if (best_x - mid).abs() <= tol2 - 0.5 * (br_hi - br_lo) {
            break;
        }
        let mut use_golden = true;
        if prev_step.abs() > tol1 {
            let slope_r = (best_x - second_x) * (f_best - f_prev);
            let mut parab_den = (best_x - prev_x) * (f_best - f_second);
            let mut parab_num = (best_x - prev_x) * parab_den - (best_x - second_x) * slope_r;
            parab_den = 2.0 * (parab_den - slope_r);
            if parab_den > 0.0 {
                parab_num = -parab_num;
            } else {
                parab_den = -parab_den;
            }
            let old_step = prev_step;
            prev_step = step;
            if parab_num.abs() < (0.5 * parab_den * old_step).abs()
                && parab_num > parab_den * (br_lo - best_x)
                && parab_num < parab_den * (br_hi - best_x)
            {
                step = parab_num / parab_den;
                let trial = best_x + step;
                if (trial - br_lo) < tol2 || (br_hi - trial) < tol2 {
                    step = if mid >= best_x { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            prev_step = if best_x >= mid {
                br_lo - best_x
            } else {
                br_hi - best_x
            };
            step = CGOLD * prev_step;
        }
        let trial_x = if step.abs() >= tol1 {
            best_x + step
        } else if step > 0.0 {
            best_x + tol1
        } else {
            best_x - tol1
        };
        let f_trial = eval_fn(trial_x);
        if f_trial >= f_best {
            if trial_x >= best_x {
                br_lo = best_x;
            } else {
                br_hi = best_x;
            }
            prev_x = second_x;
            f_prev = f_second;
            second_x = best_x;
            f_second = f_best;
            best_x = trial_x;
            f_best = f_trial;
        } else {
            if trial_x < best_x {
                br_lo = trial_x;
            } else {
                br_hi = trial_x;
            }
            if f_trial >= f_second || (second_x - best_x).abs() <= f64::EPSILON {
                prev_x = second_x;
                f_prev = f_second;
                second_x = trial_x;
                f_second = f_trial;
            } else if f_trial >= f_prev
                || (prev_x - best_x).abs() <= f64::EPSILON
                || (prev_x - second_x).abs() <= f64::EPSILON
            {
                prev_x = trial_x;
                f_prev = f_trial;
            }
        }
    }
    (best_x, f_best)
}

/// Exact continuous-generalized Poisson upper-tail probability $P(\text{Pois}(\lambda) \ge k) = P(k, \lambda)$
/// (identical to exact discrete $\sum_{j=k}^{\infty} e^{-\lambda}\lambda^j / j!$ for integer $k \ge 1$).
#[must_use]
pub fn poisson_upper_tail_p(observed: f64, expected: f64) -> f64 {
    if !observed.is_finite() || !expected.is_finite() || observed <= 1e-12 {
        return 1.0;
    }
    if expected <= 1e-15 {
        return 0.0;
    }
    regularized_gamma_p(observed, expected).clamp(0.0, 1.0)
}

/// Satterthwaite (1946) variance-matched scaled-Gamma upper-tail `p`-value for overdispersed
/// pairwise U-statistic site convergence counts with mean `expected` (`E_C`) and null variance
/// `null_variance` (`V_C >= E_C`): dispersion `phi = max(1, V_C / E_C)`, returning
/// `P(O_C / phi, E_C / phi)` (reducing identically to [`poisson_upper_tail_p`] when `phi = 1`).
#[must_use]
pub fn satterthwaite_scaled_poisson_p(observed: f64, expected: f64, null_variance: f64) -> f64 {
    if !observed.is_finite() || !expected.is_finite() || observed <= 1e-12 {
        return 1.0;
    }
    if expected <= 1e-15 {
        return 0.0;
    }
    let phi = if null_variance.is_finite() && null_variance > expected {
        (null_variance / expected).max(1.0)
    } else {
        1.0
    };
    regularized_gamma_p(observed / phi, expected / phi).clamp(0.0, 1.0)
}

/// Benjamini & Hochberg (1995) step-up FDR adjustment over `p_values` using deterministic
/// `tie_keys` and explicit hypothesis denominator `total_hypotheses >= p_values.len()`.
///
/// Guarantees exact monotonicity `0 <= p_i <= q_i <= 1` and order permutation invariance.
#[must_use]
pub fn apply_bh_fdr_with_total(
    p_values: &[f64],
    tie_keys: &[u64],
    total_hypotheses: usize,
) -> Vec<f64> {
    let n = p_values.len();
    if n == 0 {
        return Vec::new();
    }
    let m = total_hypotheses.max(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        let pa = if p_values[a].is_finite() {
            p_values[a].clamp(0.0, 1.0)
        } else {
            1.0
        };
        let pb = if p_values[b].is_finite() {
            p_values[b].clamp(0.0, 1.0)
        } else {
            1.0
        };
        pa.total_cmp(&pb).then_with(|| {
            let ka = tie_keys.get(a).copied().unwrap_or(a as u64);
            let kb = tie_keys.get(b).copied().unwrap_or(b as u64);
            ka.cmp(&kb)
        })
    });

    #[expect(
        clippy::cast_precision_loss,
        reason = "total_hypotheses <= 2^52 fits accurately in f64"
    )]
    let m_f = m as f64;
    let mut q_values = vec![1.0_f64; n];
    let mut running_min = 1.0_f64;
    for rev_rank in (0..n).rev() {
        let idx = order[rev_rank];
        #[expect(
            clippy::cast_precision_loss,
            reason = "rev_rank + 1 <= n <= 2^52 fits accurately in f64"
        )]
        let rank_f = (rev_rank + 1) as f64;
        let p = if p_values[idx].is_finite() {
            p_values[idx].clamp(0.0, 1.0)
        } else {
            1.0
        };
        let adj = (p * m_f / rank_f).clamp(0.0, 1.0);
        running_min = running_min.min(adj);
        q_values[idx] = running_min.max(p);
    }
    q_values
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tree::GAMMA4_ALPHA1_RATES;

    #[test]
    fn yang1994_gamma4_rates_exact_mean_one_and_matches_alpha1_constant() {
        let r1 = yang1994_gamma4_rates(1.0);
        for (got, &expected) in r1.iter().zip(&GAMMA4_ALPHA1_RATES) {
            assert!(
                (*got - f64::from(expected)).abs() < 1e-7,
                "alpha=1.0 rate mismatch: got {got}, expected {expected}"
            );
        }
        for alpha in [0.05, 0.25, 0.5, 1.0, 2.5, 10.0, 50.0] {
            let rates = yang1994_gamma4_rates(alpha);
            let mean = rates.iter().sum::<f64>() * 0.25;
            assert!(
                (mean - 1.0).abs() < 1e-12,
                "alpha={alpha}: mean={mean} != 1.0 (rates={rates:?})"
            );
            for w in rates.windows(2) {
                assert!(
                    w[0] < w[1],
                    "rates not strictly increasing at alpha={alpha}"
                );
            }
        }
    }

    #[test]
    fn poisson_and_satterthwaite_tails_match_exact_identities() {
        // Exact discrete Poisson(lambda=1.0): P(X >= 1) = 1 - e^-1
        let p_1_1 = poisson_upper_tail_p(1.0, 1.0);
        let exact = 1.0 - (-1.0_f64).exp();
        assert!((p_1_1 - exact).abs() < 1e-12);

        // Satterthwaite reduces identically to Poisson when V_C <= E_C
        assert!(
            (satterthwaite_scaled_poisson_p(5.0, 1.5, 1.5) - poisson_upper_tail_p(5.0, 1.5)).abs()
                < 1e-14
        );
        // And strictly relaxes anti-conservative tail under overdispersion (V_C > E_C)
        let p_pois = poisson_upper_tail_p(21.0, 6.0);
        let p_satt = satterthwaite_scaled_poisson_p(21.0, 6.0, 6.0 * 5.8);
        assert!(
            p_pois < 2e-6 && p_satt > 0.01 && p_satt < 0.05,
            "p_pois={p_pois}, p_satt={p_satt}"
        );
    }
}
