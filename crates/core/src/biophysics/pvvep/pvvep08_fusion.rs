//! 2-Pass 0-Parameter Analytical Convex `LoP` Fusion (`D3-eq` & `D4-div-k1`) and Complete 6-Site
//! Exact `sqrt(w_i w_j)` Potts + Global Hopfield + `UnifiedMdi` Hamiltonian for `PVVEP08`
//! (`pvault_core::biophysics::pvvep::pvvep08_fusion`, `INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).

use super::fusion::{
    Pvvep07DecomposedVariantScore, compute_s3d_c3d_site_weights, compute_v5_shell_conservation,
    sanitize_potts_temp,
};
use super::kernel_v2::{Pvvep07TowerOutput, compute_pvvep07_tower_cond_logits};
use super::pvvep08_format::Pvvep08FusionConfig;
use super::types::{
    IndelRegisterPolicy, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS_V4, NUM_TIER_SCALAR_CHANNELS,
    Pvvep07ProteinInput, Pvvep08FusionMode, PvvepError, PvvepStructureModality,
};
use crate::epistasis::Pvvep08IndelPhysMode;

/// Canonical identity-shell midpoint divergences `d_s = 1 - mid_id_s` for `D4-div-k1` and `v8.1`
/// (`Shell 0 (>90%): 0.05`, `Shell 1 (70-90%): 0.20`, `Shell 2 (50-70%): 0.40`,
/// `Shell 3 (30-50%): 0.60`, `Shell 4 (<30%): 0.80`).
pub const PVVEP08_DIV_SHELL_WEIGHTS: [f64; NUM_PHYLO_SHELLS_V4] = [0.05, 0.20, 0.40, 0.60, 0.80];

/// Canonical `v8.1` evolutionary reliability ramp half-saturation `K_neff = 8.0`
/// (`m_evo = N_eff_eff / (N_eff_eff + 8.0)`, `INV-V81-FP-RELIABILITY-FUSION-1`).
pub const PVVEP08_V81_NEFF_RAMP_K: f64 = 8.0_f64;

/// `v8.1` predicted-structure `pLDDT` lower cutoff (exact `c_3d == 0.0` at `pLDDT <= 40.0`).
const PVVEP08_V81_PLDDT_MIN: f32 = 40.0_f32;
/// `v8.1` predicted-structure `pLDDT` ramp width (`40.0..=70.0 -> 0.0..=1.0`).
const PVVEP08_V81_PLDDT_SPAN: f32 = 30.0_f32;
/// `v8.1` continuous orphan / `--3d-only` low-pLDDT anti-annihilation floor base scale.
const PVVEP08_V81_ORPHAN_FLOOR_SCALE: f64 = 0.05_f64;
/// `v8.1` orphan floor minimum `pLDDT / 40.0` clamp ratio (`0.05 * 0.1 = 0.005`).
const PVVEP08_V81_ORPHAN_PLDDT_RATIO_MIN: f64 = 0.1_f64;

/// `ln(20)` maximum Shannon entropy over the 20 canonical amino acids (nats).
const LN_20_F64: f64 = 2.995_732_273_553_991_f64;

fn accumulate_sqrtw_hopfield_cond_f64(
    hop: &super::kernel_v2::HopfieldGlobalMode,
    sw: &[f64],
    wt_aa_u8: &[u8],
    cond: &mut [[f64; NUM_AA_CHANNELS]],
) {
    let l = cond.len();
    let r = hop.rank;
    let mut s_tot = vec![0.0_f64; r];
    for (i, &swi) in sw.iter().enumerate().take(l) {
        if swi == 0.0_f64 {
            continue;
        }
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let base = (i * NUM_AA_CHANNELS + usize::from(wt_i)) * r;
        for m in 0..r {
            s_tot[m] = swi.mul_add(f64::from(hop.w[base + m]), s_tot[m]);
        }
    }
    let mut s_minus = vec![0.0_f64; r];
    for (i, cond_row) in cond.iter_mut().enumerate().take(l) {
        let swi = sw[i];
        if swi == 0.0_f64 {
            continue;
        }
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) < NUM_AA_CHANNELS {
            let base = (i * NUM_AA_CHANNELS + usize::from(wt_i)) * r;
            for m in 0..r {
                let wi_term = swi * f64::from(hop.w[base + m]);
                s_minus[m] = (s_tot[m] - wi_term) * f64::from(hop.gamma_eff[m]);
            }
        } else {
            for m in 0..r {
                s_minus[m] = s_tot[m] * f64::from(hop.gamma_eff[m]);
            }
        }
        for (a, dst) in cond_row.iter_mut().enumerate() {
            let base = (i * NUM_AA_CHANNELS + a) * r;
            let mut acc = 0.0_f64;
            for m in 0..r {
                acc = f64::from(hop.w[base + m]).mul_add(s_minus[m], acc);
            }
            *dst = swi.mul_add(acc, *dst);
        }
    }
}

/// Site 1 of exact `sqrt(w_i w_j)` Hamiltonian: Pass-2 weighted conditional logits `cond_w [L, 20]`
/// computed strictly in `f64` for `< 1e-12` parity with brute-force `E_w(mut) - E_w(wt)`:
///
/// `cond_w[i, a] = w_i * h_i[a] + sum_j sqrt(w_i w_j) J_ij[a, wt_j]`
/// `              + sqrt(w_i) * sum_m gamma_m W_{i, a, m} * (sum_{k != i} sqrt(w_k) W_{k, wt_k, m})`.
#[must_use]
pub fn compute_pvvep08_tower_cond_w_f64(
    tower: &Pvvep07TowerOutput,
    wt_aa_u8: &[u8],
    site_weights: &[f32],
) -> Vec<[f64; NUM_AA_CHANNELS]> {
    let l = tower.seq_len;
    let k = tower.k_neighbors;
    let mut cond = vec![[0.0_f64; NUM_AA_CHANNELS]; l];
    if l == 0 {
        return cond;
    }

    let mut w = Vec::with_capacity(l);
    let mut sw = Vec::with_capacity(l);
    for i in 0..l {
        let raw = site_weights.get(i).copied().unwrap_or(0.0_f32);
        let wi = if raw.is_finite() && raw > 0.0_f32 {
            f64::from(raw)
        } else {
            0.0_f64
        };
        w.push(wi);
        sw.push(wi.sqrt());
    }

    for (i, cond_row) in cond.iter_mut().enumerate().take(l) {
        let wi = w[i];
        let swi = sw[i];
        if wi == 0.0_f64 {
            continue;
        }
        for a in 0..NUM_AA_CHANNELS {
            cond_row[a] = wi * f64::from(tower.h_i[i][a]);
        }
        let row_e = i * k;
        for s in 0..k {
            let g_e = row_e + s;
            if !tower.graph.edge_mask[g_e] {
                continue;
            }
            let rev = tower.graph.rev_edge_slot[g_e];
            if rev < 0 {
                continue;
            }
            let j = tower.graph.nbr_idx[g_e] as usize;
            let swj = sw.get(j).copied().unwrap_or(0.0_f64);
            if swj == 0.0_f64 {
                continue;
            }
            let wt_j = wt_aa_u8.get(j).copied().unwrap_or(20);
            if usize::from(wt_j) >= NUM_AA_CHANNELS {
                continue;
            }
            let w_ij = swi * swj;
            let wj = usize::from(wt_j);
            #[expect(clippy::cast_sign_loss, reason = "rev >= 0 checked immediately above")]
            let rev_e = j * k + (rev as usize);
            let row_start = rev_e * 400 + wj * NUM_AA_CHANNELS;
            if let Some(j_row) = tower.j_ij.get(row_start..row_start + NUM_AA_CHANNELS) {
                for (dst, &jv) in cond_row.iter_mut().zip(j_row) {
                    *dst = w_ij.mul_add(f64::from(jv), *dst);
                }
            }
        }
    }

    if let Some(hop) = &tower.hopfield {
        accumulate_sqrtw_hopfield_cond_f64(hop, &sw, wt_aa_u8, &mut cond);
    }

    cond
}

/// Strictly WT-`i`-free Shannon information gain `I_t[i] = max(0, ln(20) - H(softmax(cond_raw[i] / T*)))`.
#[must_use]
pub fn compute_shannon_info_gain_site_f64(
    cond_row: &[f32; NUM_AA_CHANNELS],
    potts_temp: f64,
) -> f64 {
    let t_eff = if potts_temp.is_finite() && potts_temp > 0.0_f64 {
        potts_temp.max(1.0e-6_f64)
    } else {
        1.0_f64
    };
    let mut logits = [0.0_f64; NUM_AA_CHANNELS];
    let mut max_l = f64::NEG_INFINITY;
    for a in 0..NUM_AA_CHANNELS {
        let raw = f64::from(cond_row[a]);
        let v = if raw.is_finite() {
            raw / t_eff
        } else {
            0.0_f64
        };
        logits[a] = v;
        if v > max_l {
            max_l = v;
        }
    }
    let mut exp_vals = [0.0_f64; NUM_AA_CHANNELS];
    let mut sum_exp = 0.0_f64;
    for a in 0..NUM_AA_CHANNELS {
        let e = (logits[a] - max_l).exp();
        exp_vals[a] = e;
        sum_exp += e;
    }
    let denom = sum_exp.max(1.0e-30_f64);
    let mut entropy = 0.0_f64;
    for &e in &exp_vals {
        let p = e / denom;
        if p > 1.0e-30_f64 {
            entropy -= p * p.ln();
        }
    }
    let info = (LN_20_F64 - entropy).max(0.0_f64);
    if info.is_finite() { info } else { 0.0_f64 }
}

/// Computes divergence-weighted effective sequence count
/// `N_eff_div = sum_s d_s * expm1(clamp(shell_log1p_neff[s], 0.0, 12.0))` shared by `D4-div-k1`
/// and `v8.1` (`INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`, `INV-V81-FP-RELIABILITY-FUSION-1`).
#[must_use]
pub fn compute_pvvep08_n_eff_div(shell_log1p_neff: &[f32; NUM_PHYLO_SHELLS_V4]) -> f64 {
    let mut n_eff_div = 0.0_f64;
    for (sh, &raw) in shell_log1p_neff.iter().enumerate() {
        let clamped = f64::from(super::features::nan_to_num(raw, 0.0_f32, 12.0_f32, 0.0_f32))
            .clamp(0.0_f64, 12.0_f64);
        let n_s = clamped.exp_m1().max(0.0_f64);
        n_eff_div += PVVEP08_DIV_SHELL_WEIGHTS[sh] * n_s;
    }
    if n_eff_div > 0.0_f64 && n_eff_div.is_finite() {
        n_eff_div
    } else {
        0.0_f64
    }
}

/// Computes canonical Laplace `k = 1` molecular-clock divergence depth factor
/// `N_eff_div / (N_eff_div + 1)` with fail-closed `[0.0, 12.0]` clamping prior to `expm1`
/// (`INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).
#[must_use]
pub fn compute_d4_div_k1_laplace_factor(shell_log1p_neff: &[f32; NUM_PHYLO_SHELLS_V4]) -> f64 {
    let n_eff_div = compute_pvvep08_n_eff_div(shell_log1p_neff);
    if n_eff_div > 0.0_f64 {
        n_eff_div / (n_eff_div + 1.0_f64)
    } else {
        0.0_f64
    }
}

/// Computes exact 0-parameter analytical Convex `LoP` weights `(alpha_3d, beta_evo)` with
/// `0 <= alpha_i, beta_i` and `alpha_i + beta_i <= 1.0` (`INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).
#[must_use]
pub fn compute_convex_lop_weights_site(
    c_3d: f64,
    m_evo: f64,
    info_3d: f64,
    info_evo: f64,
) -> (f32, f32) {
    let c = if c_3d.is_finite() {
        c_3d.clamp(0.0_f64, 1.0_f64)
    } else {
        0.0_f64
    };
    let m = if m_evo.is_finite() {
        m_evo.clamp(0.0_f64, 1.0_f64)
    } else {
        0.0_f64
    };
    let i3 = if info_3d.is_finite() && info_3d > 0.0_f64 {
        info_3d
    } else {
        0.0_f64
    };
    let ie = if info_evo.is_finite() && info_evo > 0.0_f64 {
        info_evo
    } else {
        0.0_f64
    };
    let cap = c.max(m);
    let u3 = c * i3;
    let ue = m * ie;
    let u_sum = u3 + ue;
    let (a, b) = if u_sum > 0.0_f64 {
        (cap * (u3 / u_sum), cap * (ue / u_sum))
    } else {
        let cm_sum = c + m;
        if cm_sum > 0.0_f64 {
            (cap * (c / cm_sum), cap * (m / cm_sum))
        } else {
            (0.0_f64, 0.0_f64)
        }
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Convex LoP weights (alpha, beta) lie strictly in [0.0, 1.0] and fit cleanly in f32"
    )]
    (a as f32, b as f32)
}

/// Exact Sites 2 & 5 `sqrt(w_i w_j)` multi-mutant epistasis (`M x M` local `J_ij` + symmetric
fn eval_sqrtw_j_ij_epistasis_raw_nats_f64(
    tower: &Pvvep07TowerOutput,
    site_weights: &[f32],
    wt_aa_u8: &[u8],
    subs: &[(usize, u8)],
) -> f64 {
    const COMPACT_SPAN_CAP: usize = 64;
    let mut min_pos = usize::MAX;
    let mut max_pos = 0usize;
    for &(pos, _) in subs {
        min_pos = min_pos.min(pos);
        max_pos = max_pos.max(pos);
    }
    let use_compact = (max_pos - min_pos) < COMPACT_SPAN_CAP;
    let mut alt_by_off = [u8::MAX; COMPACT_SPAN_CAP];
    let mut sw_by_off = [0.0_f64; COMPACT_SPAN_CAP];
    if use_compact {
        for &(pos, alt_u8) in subs {
            let off = pos - min_pos;
            if alt_by_off[off] == u8::MAX {
                alt_by_off[off] = alt_u8;
                let w_raw = site_weights.get(pos).copied().unwrap_or(0.0_f32);
                if w_raw.is_finite() && w_raw > 0.0_f32 {
                    sw_by_off[off] = f64::from(w_raw).sqrt();
                }
            }
        }
    }

    let k = tower.k_neighbors;
    let mut j_epi = 0.0_f64;
    for &(pos_i, m_i_u8) in subs {
        let sw_i = if use_compact {
            let sw = sw_by_off[pos_i - min_pos];
            if sw <= 0.0_f64 {
                continue;
            }
            sw
        } else {
            let wi_raw = site_weights.get(pos_i).copied().unwrap_or(0.0_f32);
            if !wi_raw.is_finite() || wi_raw <= 0.0_f32 {
                continue;
            }
            f64::from(wi_raw).sqrt()
        };
        let wt_i_u8 = wt_aa_u8.get(pos_i).copied().unwrap_or(20);
        if usize::from(wt_i_u8) >= NUM_AA_CHANNELS || usize::from(m_i_u8) >= NUM_AA_CHANNELS {
            continue;
        }
        let wt_i = usize::from(wt_i_u8);
        let m_i = usize::from(m_i_u8);
        let row_e = pos_i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let pos_j = tower.graph.nbr_idx[row_e + s] as usize;
            if pos_j == pos_i || pos_j < min_pos || pos_j > max_pos {
                continue;
            }
            let (m_j_u8, sw_j) = if use_compact {
                let off_j = pos_j - min_pos;
                let m_j = alt_by_off[off_j];
                if usize::from(m_j) >= NUM_AA_CHANNELS {
                    continue;
                }
                let sw = sw_by_off[off_j];
                if sw <= 0.0_f64 {
                    continue;
                }
                (m_j, sw)
            } else {
                let Some(&(_, m_j)) = subs.iter().find(|&&(p, _)| p == pos_j) else {
                    continue;
                };
                if usize::from(m_j) >= NUM_AA_CHANNELS {
                    continue;
                }
                let wj_raw = site_weights.get(pos_j).copied().unwrap_or(0.0_f32);
                if !wj_raw.is_finite() || wj_raw <= 0.0_f32 {
                    continue;
                }
                (m_j, f64::from(wj_raw).sqrt())
            };
            let wt_j_u8 = wt_aa_u8.get(pos_j).copied().unwrap_or(20);
            if usize::from(wt_j_u8) >= NUM_AA_CHANNELS {
                continue;
            }
            let w_ij = sw_i * sw_j;
            let wt_j = usize::from(wt_j_u8);
            let m_j = usize::from(m_j_u8);
            let j_base = (row_e + s) * 400;
            let d_ep = f64::from(tower.j_ij[j_base + m_i * 20 + m_j])
                - f64::from(tower.j_ij[j_base + m_i * 20 + wt_j])
                - f64::from(tower.j_ij[j_base + wt_i * 20 + m_j])
                + f64::from(tower.j_ij[j_base + wt_i * 20 + wt_j]);
            j_epi += w_ij * d_ep;
        }
    }
    0.5_f64 * j_epi
}

/// `O(|M| * R)` Hopfield) in raw (pre-`/ T_t`) Potts nats (`f64`).
#[must_use]
pub fn eval_sqrtw_mm_epistasis_raw_nats_f64(
    tower: &Pvvep07TowerOutput,
    site_weights: &[f32],
    wt_aa_u8: &[u8],
    subs: &[(usize, u8)],
) -> f64 {
    if subs.len() < 2 {
        return 0.0_f64;
    }
    let mut total = eval_sqrtw_j_ij_epistasis_raw_nats_f64(tower, site_weights, wt_aa_u8, subs);

    if let Some(hop) = &tower.hopfield {
        let r = hop.rank;
        let mut hop_epi = 0.0_f64;
        for m in 0..r {
            let mut sw_dw_sum = 0.0_f64;
            let mut w_dw_sq_sum = 0.0_f64;
            for &(pos, alt_u8) in subs {
                let wp_raw = site_weights.get(pos).copied().unwrap_or(0.0_f32);
                if !wp_raw.is_finite() || wp_raw <= 0.0_f32 {
                    continue;
                }
                let wt_u8 = wt_aa_u8.get(pos).copied().unwrap_or(20);
                if usize::from(wt_u8) >= NUM_AA_CHANNELS || usize::from(alt_u8) >= NUM_AA_CHANNELS {
                    continue;
                }
                let w_p = f64::from(wp_raw);
                let sw_p = w_p.sqrt();
                let dw = f64::from(hop.w[(pos * NUM_AA_CHANNELS + usize::from(alt_u8)) * r + m])
                    - f64::from(hop.w[(pos * NUM_AA_CHANNELS + usize::from(wt_u8)) * r + m]);
                sw_dw_sum = sw_p.mul_add(dw, sw_dw_sum);
                w_dw_sq_sum = (w_p * dw).mul_add(dw, w_dw_sq_sum);
            }
            hop_epi += f64::from(hop.gamma_eff[m]) * (sw_dw_sum * sw_dw_sum - w_dw_sq_sum);
        }
        total += 0.5_f64 * hop_epi;
    }
    total
}

/// Exact unweighted single-tower multi-mutant epistasis in raw Potts nats (`w_i = 1.0` on active sites)
/// used for Pass-1 unattenuated single-tower decomposition (`INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).
fn eval_unweighted_mm_epistasis_raw_nats_f64(
    tower: &Pvvep07TowerOutput,
    wt_aa_u8: &[u8],
    active_subs: &[(usize, u8)],
) -> f64 {
    if active_subs.len() < 2 {
        return 0.0_f64;
    }
    let ones = vec![1.0_f32; tower.seq_len];
    eval_sqrtw_mm_epistasis_raw_nats_f64(tower, &ones, wt_aa_u8, active_subs)
}

/// Fused `PVVEP08` output bundling 2-pass 0-parameter analytical Convex `LoP` weights (`alpha_3d`,
/// `beta_evo`), physical coverage (`c_3d`, `m_evo`), Pass-1 unweighted `cond_raw` (for unattenuated
/// single-tower decomposition), Pass-2 `f64` `sqrt(w_i w_j)` weighted `cond_w`, and unified
/// `T = 1.0` physical-nat single-mutant scores (`INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`).
#[derive(Clone, Debug)]
pub struct Pvvep08FusedOutput {
    pub seq_len: usize,
    pub fusion_mode: Pvvep08FusionMode,
    pub indel_phys_mode: Pvvep08IndelPhysMode,
    pub rms_eps: f32,
    pub rms_min_scale: f32,
    pub indel_reg_policy: IndelRegisterPolicy,
    pub fusion_indel_phys3d_alpha: f32,
    pub s3d_potts_temp: f32,
    pub evo_potts_temp: f32,
    pub struct3d: Option<Pvvep07TowerOutput>,
    pub evo: Option<Pvvep07TowerOutput>,
    /// Physical 3D site coverage (`Exp = 1.0`, `AF2 = pLDDT / 100`, unmodeled = `0.0`).
    pub c_3d: Vec<f32>,
    /// Evolutionary site coverage (`D3-eq`: `has_evo`; `D4-div-k1`: `has_evo * N_eff_div / (N_eff_div + 1)`).
    pub m_evo: Vec<f32>,
    /// Per-residue 3D Convex `LoP` weight (`0 <= alpha_i`, `alpha_i + beta_i <= 1.0`).
    pub alpha_3d: Vec<f32>,
    /// Per-residue Evo Convex `LoP` weight (`0 <= beta_i`, `alpha_i + beta_i <= 1.0`).
    pub beta_evo: Vec<f32>,
    /// Pass-1 unweighted `Struct3dTowerV4` conditional logits `[L, 20]` (unattenuated decomposition).
    pub struct3d_cond_raw: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    /// Pass-1 unweighted `EvoTowerV6` conditional logits `[L, 20]` (unattenuated decomposition).
    pub evo_cond_raw: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    /// Pass-2 exact `sqrt(w_i w_j)` `Struct3dTowerV4` conditional logits `[L, 20]` in `f64`.
    pub struct3d_cond_w: Option<Vec<[f64; NUM_AA_CHANNELS]>>,
    /// Pass-2 exact `sqrt(w_i w_j)` `EvoTowerV6` conditional logits `[L, 20]` in `f64`.
    pub evo_cond_w: Option<Vec<[f64; NUM_AA_CHANNELS]>>,
    /// Calibrated `T = 1.0` physical-nat fused conditional logits `cond_w_3d / T*_3d + cond_w_evo / T*_evo`.
    pub cond_fused_nats: Vec<[f64; NUM_AA_CHANNELS]>,
    /// Calibrated `T = 1.0` physical-nat fused single-mutant `ΔE` matrix `[L, 20]` (`WT -> 0.0`).
    pub fused_single_de_nats: Vec<[f64; NUM_AA_CHANNELS]>,
    /// WT amino-acid sequence `[L]` corresponding to cached conditional logits.
    pub cached_wt_aa: Vec<u8>,
    /// Precomputed post-fusion cross-gene unit-RMS scale `σ_fused_nats(p)` cached once per protein.
    cached_sigma_fused_nats: f64,
}

struct SigmaFusedParams<'a> {
    seq_len: usize,
    fusion_mode: Pvvep08FusionMode,
    rms_eps: f32,
    rms_min_scale: f32,
    c_3d: &'a [f32],
    m_evo: &'a [f32],
    alpha_3d: &'a [f32],
    beta_evo: &'a [f32],
    cond_fused_nats: &'a [[f64; NUM_AA_CHANNELS]],
}

fn compute_sigma_fused_nats(p: &SigmaFusedParams<'_>) -> f64 {
    let floor = f64::from(p.rms_min_scale).max(1.0e-3_f64);
    let eps = f64::from(p.rms_eps).max(0.0_f64);
    let use_active_weights = matches!(
        p.fusion_mode,
        Pvvep08FusionMode::FirstPrinciplesReliabilityV81
            | Pvvep08FusionMode::AdditiveBayesianPoeV82
    );
    let mut w_sum = 0.0_f64;
    let mut w_var_sum = 0.0_f64;
    for i in 0..p.seq_len {
        let wi = if use_active_weights {
            let a = f64::from(p.alpha_3d.get(i).copied().unwrap_or(0.0_f32).max(0.0_f32));
            let b = f64::from(p.beta_evo.get(i).copied().unwrap_or(0.0_f32).max(0.0_f32));
            a + b
        } else {
            let c3 = f64::from(p.c_3d.get(i).copied().unwrap_or(0.0_f32).max(0.0_f32));
            let me = f64::from(p.m_evo.get(i).copied().unwrap_or(0.0_f32).max(0.0_f32));
            c3.max(me)
        };
        if !wi.is_finite() || wi <= 0.0_f64 {
            continue;
        }
        let row = &p.cond_fused_nats[i];
        if !row.iter().all(|v| v.is_finite()) {
            continue;
        }
        let mean = row.iter().sum::<f64>() / (NUM_AA_CHANNELS as f64);
        let var =
            row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (NUM_AA_CHANNELS as f64);
        w_sum += wi;
        w_var_sum += wi * var;
    }
    if w_sum > 0.0_f64 {
        ((w_var_sum / w_sum) + eps).sqrt().max(floor)
    } else {
        floor
    }
}

impl Pvvep08FusedOutput {
    /// Returns the canonical post-fusion cross-gene unit-RMS scale `σ_fused_nats(p)` over
    /// `cond_fused_nats` with `rms_eps` and `rms_min_scale` floor (strictly WT-`i`-free, `O(1)`):
    /// - For `fusion_mode in {0, 1}`: weighted by `max(c_3d[i], m_evo[i])` (**0-ULP preserved**).
    /// - For `fusion_mode in {2, 3}` (`v8.1`, `v8.2`): weighted by `alpha_3d[i] + beta_evo[i]` so
    ///   low-pLDDT orphan IDRs with active anti-annihilation weight never collapse to the `1e-3` floor.
    #[inline]
    #[must_use]
    pub const fn sigma_fused_nats(&self) -> f64 {
        self.cached_sigma_fused_nats
    }

    /// Borrows the calibrated `T = 1.0` physical-nat single-mutant `ΔE` matrix `[L, 20]`.
    #[inline]
    #[must_use]
    pub fn fused_single_de_nats(&self) -> &[[f64; NUM_AA_CHANNELS]] {
        &self.fused_single_de_nats
    }

    fn dedup_valid_substitutions(
        &self,
        wt_aa_u8: &[u8],
        mutations: &[(usize, u8)],
    ) -> Vec<(usize, u8)> {
        let mut dedup: Vec<(usize, u8)> = Vec::with_capacity(mutations.len());
        for &(pos, aa) in mutations {
            if pos >= self.seq_len
                || usize::from(aa) >= NUM_AA_CHANNELS
                || usize::from(wt_aa_u8.get(pos).copied().unwrap_or(20)) >= NUM_AA_CHANNELS
                || wt_aa_u8[pos] == aa
            {
                continue;
            }
            if let Some(existing) = dedup.iter_mut().find(|(p, _)| *p == pos) {
                existing.1 = aa;
            } else {
                dedup.push((pos, aa));
            }
        }
        dedup
    }

    /// Evaluates an arbitrary single- or multi-mutant substitution in calibrated `T = 1.0` physical
    /// nats using exact `sqrt(w_i w_j)` Pass-2 `cond_w` + `J_ij` + symmetric Hopfield (`Site 2`).
    #[must_use]
    pub fn score_multi_mutant_nats(&self, wt_aa_u8: &[u8], mutations: &[(usize, u8)]) -> f64 {
        let dedup = self.dedup_valid_substitutions(wt_aa_u8, mutations);
        if dedup.is_empty() {
            return 0.0_f64;
        }
        let (indep_nats, epi_nats) = self.eval_fused_indep_and_epi_nats(wt_aa_u8, &dedup);
        indep_nats + epi_nats
    }

    fn eval_fused_indep_and_epi_nats(&self, wt_aa_u8: &[u8], dedup: &[(usize, u8)]) -> (f64, f64) {
        let t3 = sanitize_potts_temp(self.s3d_potts_temp);
        let te = sanitize_potts_temp(self.evo_potts_temp);
        let same_wt = self.cached_wt_aa.as_slice() == wt_aa_u8;

        let indep_nats: f64 = if same_wt {
            dedup
                .iter()
                .map(|&(pos, aa)| self.fused_single_de_nats[pos][usize::from(aa)])
                .sum()
        } else {
            let mut acc = 0.0_f64;
            if let Some(s3d) = &self.struct3d {
                let cond_w = compute_pvvep08_tower_cond_w_f64(s3d, wt_aa_u8, &self.alpha_3d);
                for &(pos, aa) in dedup {
                    acc += (cond_w[pos][usize::from(aa)] - cond_w[pos][usize::from(wt_aa_u8[pos])])
                        / t3;
                }
            }
            if let Some(evo) = &self.evo {
                let cond_w = compute_pvvep08_tower_cond_w_f64(evo, wt_aa_u8, &self.beta_evo);
                for &(pos, aa) in dedup {
                    acc += (cond_w[pos][usize::from(aa)] - cond_w[pos][usize::from(wt_aa_u8[pos])])
                        / te;
                }
            }
            acc
        };

        let mut epi_nats = 0.0_f64;
        if dedup.len() >= 2 {
            if let Some(s3d) = &self.struct3d {
                epi_nats +=
                    eval_sqrtw_mm_epistasis_raw_nats_f64(s3d, &self.alpha_3d, wt_aa_u8, dedup) / t3;
            }
            if let Some(evo) = &self.evo {
                epi_nats +=
                    eval_sqrtw_mm_epistasis_raw_nats_f64(evo, &self.beta_evo, wt_aa_u8, dedup) / te;
            }
        }
        (indep_nats, epi_nats)
    }

    /// Evaluates single- or multi-mutant substitutions with exact `T = 1.0` nat/bit decomposition:
    /// - Fused fields (`delta_e_*_bits`) use Pass-2 `sqrt(w_i w_j)` Convex `LoP` weights (`alpha_3d`, `beta_evo`).
    /// - Unattenuated single-tower fields (`struct3d_total_nats`, `evo_indep_bits`, `evo_total_bits`)
    ///   use Pass-1 unweighted `cond_raw` gated strictly on tower coverage (`c_3d > 0`, `m_evo > 0`)!
    #[must_use]
    pub fn score_substitutions_decomposed(
        &self,
        wt_aa_u8: &[u8],
        mutations: &[(usize, u8)],
    ) -> Pvvep07DecomposedVariantScore {
        let dedup = self.dedup_valid_substitutions(wt_aa_u8, mutations);
        if dedup.is_empty() {
            return Pvvep07DecomposedVariantScore::default();
        }
        let (indep_nats, epi_nats) = self.eval_fused_indep_and_epi_nats(wt_aa_u8, &dedup);
        let log2_e = core::f64::consts::LOG2_E;
        let same_wt = self.cached_wt_aa.as_slice() == wt_aa_u8;

        let struct3d_total_nats = self.struct3d.as_ref().and_then(|s3d| {
            let active: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| self.c_3d.get(p).copied().unwrap_or(0.0_f32) > 0.0_f32)
                .collect();
            if active.is_empty() {
                return None;
            }
            let owned_cond;
            let cond = if same_wt && let Some(cached) = self.struct3d_cond_raw.as_deref() {
                cached
            } else {
                owned_cond = compute_pvvep07_tower_cond_logits(s3d, wt_aa_u8);
                &owned_cond
            };
            let t3 = sanitize_potts_temp(self.s3d_potts_temp);
            let ind: f64 = active
                .iter()
                .map(|&(p, a)| {
                    f64::from(cond[p][usize::from(a)])
                        - f64::from(cond[p][usize::from(wt_aa_u8[p])])
                })
                .sum();
            let epi = eval_unweighted_mm_epistasis_raw_nats_f64(s3d, wt_aa_u8, &active);
            Some((ind + epi) / t3)
        });

        let (evo_indep_bits, evo_total_bits) = self.evo.as_ref().map_or((None, None), |evo| {
            let active: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| self.m_evo.get(p).copied().unwrap_or(0.0_f32) > 0.0_f32)
                .collect();
            if active.is_empty() {
                return (None, None);
            }
            let owned_cond;
            let cond = if same_wt && let Some(cached) = self.evo_cond_raw.as_deref() {
                cached
            } else {
                owned_cond = compute_pvvep07_tower_cond_logits(evo, wt_aa_u8);
                &owned_cond
            };
            let te = sanitize_potts_temp(self.evo_potts_temp);
            let ind_nats: f64 = active
                .iter()
                .map(|&(p, a)| {
                    f64::from(cond[p][usize::from(a)])
                        - f64::from(cond[p][usize::from(wt_aa_u8[p])])
                })
                .sum::<f64>()
                / te;
            let epi_nats = eval_unweighted_mm_epistasis_raw_nats_f64(evo, wt_aa_u8, &active) / te;
            (
                Some(ind_nats * log2_e),
                Some((ind_nats + epi_nats) * log2_e),
            )
        });

        Pvvep07DecomposedVariantScore {
            delta_e_indep_bits: indep_nats * log2_e,
            delta_e_epistatic_bits: epi_nats * log2_e,
            delta_e_total_bits: (indep_nats + epi_nats) * log2_e,
            evo_indep_bits,
            evo_total_bits,
            struct3d_total_nats,
        }
    }
}

fn resolve_v8_seq_len(
    struct3d: Option<&Pvvep07TowerOutput>,
    evo: Option<&Pvvep07TowerOutput>,
) -> Result<usize, PvvepError> {
    match (struct3d, evo) {
        (Some(s), Some(e)) => {
            if s.seq_len != e.seq_len {
                return Err(PvvepError::InvalidDimensions(
                    "struct3d and evo tower seq_len mismatch",
                ));
            }
            Ok(s.seq_len)
        }
        (Some(s), None) => Ok(s.seq_len),
        (None, Some(e)) => Ok(e.seq_len),
        (None, None) => Err(PvvepError::TowerNotPresent(
            "at least one of Struct3dTowerV4 or EvoTowerV6",
        )),
    }
}

struct V81S3dSiteState {
    c_3d: Vec<f32>,
    /// `Some(plddt_clean)` strictly when `struct3d` tower is active, `coord_valid[i]` holds,
    /// `modality == AlphaFold`, and per-site `plddt` is annotated; drives the continuous orphan floor.
    orphan_plddt: Vec<Option<f32>>,
}

fn compute_v81_s3d_site_state(
    seq_len: usize,
    has_s3d_tower: bool,
    input: &Pvvep07ProteinInput<'_>,
) -> V81S3dSiteState {
    if !has_s3d_tower {
        return V81S3dSiteState {
            c_3d: vec![0.0_f32; seq_len],
            orphan_plddt: vec![None; seq_len],
        };
    }
    let Some(s3d) = input.struct_3d else {
        return V81S3dSiteState {
            c_3d: vec![0.0_f32; seq_len],
            orphan_plddt: vec![None; seq_len],
        };
    };
    let mut c_3d = vec![0.0_f32; seq_len];
    let mut orphan_plddt = vec![None; seq_len];
    for i in 0..seq_len {
        let coord_valid = s3d.coord_mask.get(i).copied().unwrap_or(false)
            && s3d.coord_n_ca_c_o.len() >= (i + 1) * 12
            && s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12]
                .iter()
                .all(|v| v.is_finite());
        if !coord_valid {
            continue;
        }
        match s3d.modality {
            PvvepStructureModality::None => {}
            PvvepStructureModality::Experimental => {
                c_3d[i] = 1.0_f32;
            }
            PvvepStructureModality::AlphaFold => {
                if let Some(raw_p) = s3d.plddt.and_then(|sl| sl.get(i).copied()) {
                    let p_clean = super::features::nan_to_num(raw_p, 0.0_f32, 100.0_f32, 0.0_f32)
                        .clamp(0.0_f32, 100.0_f32);
                    c_3d[i] = ((p_clean - PVVEP08_V81_PLDDT_MIN) / PVVEP08_V81_PLDDT_SPAN)
                        .clamp(0.0_f32, 1.0_f32);
                    orphan_plddt[i] = Some(p_clean);
                } else {
                    c_3d[i] = 1.0_f32;
                }
            }
        }
    }
    V81S3dSiteState { c_3d, orphan_plddt }
}

fn compute_v8_evo_coverage(
    seq_len: usize,
    has_evo_tower: bool,
    input: &Pvvep07ProteinInput<'_>,
    fusion_mode: Pvvep08FusionMode,
) -> Vec<f32> {
    if !has_evo_tower {
        return vec![0.0_f32; seq_len];
    }
    let Some(msa) = input.evo_msa else {
        return vec![0.0_f32; seq_len];
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Reliability coverage factor lies strictly in [0.0, 1.0] and fits cleanly in f32"
    )]
    let prot_factor = match fusion_mode {
        Pvvep08FusionMode::EqualConvexLop => {
            if !(msa.tier_neff.is_finite() && msa.tier_neff > 0.0_f32) {
                return vec![0.0_f32; seq_len];
            }
            1.0_f32
        }
        Pvvep08FusionMode::ShannonDivK1ConvexLop => {
            if !(msa.tier_neff.is_finite() && msa.tier_neff > 0.0_f32) {
                return vec![0.0_f32; seq_len];
            }
            compute_d4_div_k1_laplace_factor(&msa.shell_log1p_neff) as f32
        }
        Pvvep08FusionMode::FirstPrinciplesReliabilityV81
        | Pvvep08FusionMode::AdditiveBayesianPoeV82 => {
            let tier_clean = if msa.tier_neff.is_finite() && msa.tier_neff > 0.0_f32 {
                f64::from(msa.tier_neff)
            } else {
                0.0_f64
            };
            let n_div = compute_pvvep08_n_eff_div(&msa.shell_log1p_neff);
            let n_eff_eff = tier_clean.max(n_div);
            if n_eff_eff > 0.0_f64 && n_eff_eff.is_finite() {
                (n_eff_eff / (n_eff_eff + PVVEP08_V81_NEFF_RAMP_K)) as f32
            } else {
                return vec![0.0_f32; seq_len];
            }
        }
    };
    (0..seq_len)
        .map(|i| {
            if msa.has_msa_col.get(i).copied().unwrap_or(false) {
                prot_factor
            } else {
                0.0_f32
            }
        })
        .collect()
}

struct V8FusionWeightCtx<'a> {
    fusion_cfg: Pvvep08FusionConfig,
    c_3d: &'a [f32],
    m_evo: &'a [f32],
    cons: Option<&'a [f32]>,
    orphan_plddt: Option<&'a [Option<f32>]>,
    struct3d_cond_raw: Option<&'a [[f32; NUM_AA_CHANNELS]]>,
    evo_cond_raw: Option<&'a [[f32; NUM_AA_CHANNELS]]>,
    t3: f64,
    te: f64,
}

#[inline]
fn v81_orphan_floor_f64(p_clean: f32) -> f64 {
    PVVEP08_V81_ORPHAN_FLOOR_SCALE
        * (f64::from(p_clean) / f64::from(PVVEP08_V81_PLDDT_MIN))
            .clamp(PVVEP08_V81_ORPHAN_PLDDT_RATIO_MIN, 1.0_f64)
}

/// Canonical per-site conservation `cons_i in [0.0, 1.0]` for `v8.2` (`INV-V82-POE-FUSION-1`):
/// reads `hom_div_rate` (`tier_scalars[4*i + 1]`) with a strict `gap_frac < 1.0` guard
/// (`tier_scalars[4*i + 2]`) so 100%-gapped columns abstain (`cons_i = 0.0`), falling back to
/// `compute_v5_shell_conservation` only when legacy/synthetic Rust callers pass `tier_scalars: None`.
fn compute_v82_site_conservation(
    seq_len: usize,
    has_evo_tower: bool,
    input: &Pvvep07ProteinInput<'_>,
) -> Result<Vec<f32>, PvvepError> {
    if !has_evo_tower {
        return Ok(vec![0.0_f32; seq_len]);
    }
    let Some(msa) = input.evo_msa else {
        return Ok(vec![0.0_f32; seq_len]);
    };
    let Some(sc) = msa.tier_scalars else {
        return Ok(compute_v5_shell_conservation(
            seq_len,
            input.evo_msa.as_ref(),
        ));
    };
    let expected = seq_len * NUM_TIER_SCALAR_CHANNELS;
    if sc.len() != expected {
        return Err(PvvepError::FeatureShapeMismatch {
            field: "evo_msa.tier_scalars",
            actual: sc.len(),
            expected,
        });
    }
    let mut cons = vec![0.0_f32; seq_len];
    for (i, dst) in cons.iter_mut().enumerate().take(seq_len) {
        let has_col = msa.has_msa_col.get(i).copied().unwrap_or(false);
        let div_rate = sc[i * NUM_TIER_SCALAR_CHANNELS + 1];
        let gap_frac = sc[i * NUM_TIER_SCALAR_CHANNELS + 2];
        if has_col && div_rate.is_finite() && gap_frac.is_finite() && gap_frac < 1.0_f32 {
            *dst = (1.0_f32 - div_rate.clamp(0.0_f32, 1.0_f32)).clamp(0.0_f32, 1.0_f32);
        }
    }
    Ok(cons)
}

#[inline]
fn compute_v81_reliability_weights_site(
    c_3d: f64,
    m_evo: f64,
    w_evo_prior: f64,
    orphan_plddt: Option<f32>,
) -> (f32, f32) {
    let c = if c_3d.is_finite() {
        c_3d.clamp(0.0_f64, 1.0_f64)
    } else {
        0.0_f64
    };
    let m = if m_evo.is_finite() {
        m_evo.clamp(0.0_f64, 1.0_f64)
    } else {
        0.0_f64
    };
    let (a, b) = if m > 0.0_f64 {
        let cap = c.max(m);
        let num_3d = c;
        let num_evo = w_evo_prior * m;
        let denom = num_3d + num_evo;
        (cap * (num_3d / denom), cap * (num_evo / denom))
    } else if let Some(p_clean) = orphan_plddt {
        let floor = v81_orphan_floor_f64(p_clean);
        (c.max(floor), 0.0_f64)
    } else if c > 0.0_f64 {
        (c, 0.0_f64)
    } else {
        (0.0_f64, 0.0_f64)
    };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "v8.1 reliability weights (alpha, beta) lie strictly in [0.0, 1.0] and fit cleanly in f32"
    )]
    (a as f32, b as f32)
}

/// Computes `v8.2` Additive Bayesian `PoE` per-site weights `(alpha_3d, beta_evo)` using `N2`
/// sitewise-max-sum protein scaling, Bayesian-shrunk per-site conservation modulation, and the
/// continuous `v8.1` orphan IDR floor (`INV-V82-POE-FUSION-1`).
fn compute_v82_poe_weights(
    c_3d: &[f32],
    m_evo: &[f32],
    cons: &[f32],
    orphan_plddt: Option<&[Option<f32>]>,
    w_evo_prior: f64,
) -> (Vec<f32>, Vec<f32>) {
    let seq_len = c_3d.len();
    let mut alpha_3d = vec![0.0_f32; seq_len];
    let mut beta_evo = vec![0.0_f32; seq_len];
    let mut max_sum = 0.0_f64;
    for i in 0..seq_len {
        let c = if c_3d[i].is_finite() {
            f64::from(c_3d[i]).clamp(0.0_f64, 1.0_f64)
        } else {
            0.0_f64
        };
        let m = if m_evo[i].is_finite() {
            f64::from(m_evo[i]).clamp(0.0_f64, 1.0_f64)
        } else {
            0.0_f64
        };
        max_sum = max_sum.max(c + w_evo_prior * m);
    }
    let norm = 1.0_f64 / max_sum.max(1.0_f64);
    for i in 0..seq_len {
        let c = if c_3d[i].is_finite() {
            f64::from(c_3d[i]).clamp(0.0_f64, 1.0_f64)
        } else {
            0.0_f64
        };
        let m = if m_evo[i].is_finite() {
            f64::from(m_evo[i]).clamp(0.0_f64, 1.0_f64)
        } else {
            0.0_f64
        };
        let cons_raw = cons.get(i).copied().unwrap_or(0.0_f32);
        let cons_i = if cons_raw.is_finite() {
            f64::from(cons_raw).clamp(0.0_f64, 1.0_f64)
        } else {
            0.0_f64
        };
        let cons_site = 1.0_f64 - 0.5_f64 * m * (1.0_f64 - cons_i);
        let c_eff = if m == 0.0_f64
            && let Some(p_clean) = orphan_plddt.and_then(|sl| sl.get(i).copied()).flatten()
        {
            c.max(v81_orphan_floor_f64(p_clean))
        } else {
            c
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "v8.2 PoE weights (alpha, beta) satisfy 0.0 <= alpha + beta <= 1.0 and fit cleanly in f32"
        )]
        {
            alpha_3d[i] = (norm * cons_site * c_eff) as f32;
            beta_evo[i] = (norm * cons_site * w_evo_prior * m) as f32;
        }
    }
    (alpha_3d, beta_evo)
}

fn compute_v8_convex_lop_site_vectors(ctx: &V8FusionWeightCtx<'_>) -> (Vec<f32>, Vec<f32>) {
    let w_evo_prior = if ctx.fusion_cfg.s3d_info_gain_nats.is_finite()
        && ctx.fusion_cfg.evo_info_gain_nats.is_finite()
        && ctx.fusion_cfg.s3d_info_gain_nats > 0.0_f32
        && ctx.fusion_cfg.evo_info_gain_nats > 0.0_f32
    {
        f64::from(ctx.fusion_cfg.evo_info_gain_nats) / f64::from(ctx.fusion_cfg.s3d_info_gain_nats)
    } else {
        1.0_f64
    };
    let seq_len = ctx.c_3d.len();
    match ctx.fusion_cfg.fusion_mode {
        Pvvep08FusionMode::AdditiveBayesianPoeV82 => compute_v82_poe_weights(
            ctx.c_3d,
            ctx.m_evo,
            ctx.cons.unwrap_or(&[]),
            ctx.orphan_plddt,
            w_evo_prior,
        ),
        Pvvep08FusionMode::EqualConvexLop => {
            let mut alpha_3d = vec![0.0_f32; seq_len];
            let mut beta_evo = vec![0.0_f32; seq_len];
            for i in 0..seq_len {
                let c = f64::from(ctx.c_3d[i]);
                let m = f64::from(ctx.m_evo[i]);
                let i3 = if c > 0.0_f64 { 1.0_f64 } else { 0.0_f64 };
                let ie = if m > 0.0_f64 { 1.0_f64 } else { 0.0_f64 };
                (alpha_3d[i], beta_evo[i]) = compute_convex_lop_weights_site(c, m, i3, ie);
            }
            (alpha_3d, beta_evo)
        }
        Pvvep08FusionMode::ShannonDivK1ConvexLop => {
            let mut alpha_3d = vec![0.0_f32; seq_len];
            let mut beta_evo = vec![0.0_f32; seq_len];
            for i in 0..seq_len {
                let c = f64::from(ctx.c_3d[i]);
                let m = f64::from(ctx.m_evo[i]);
                let g3 = if c > 0.0_f64
                    && let Some(cond) = ctx.struct3d_cond_raw
                {
                    compute_shannon_info_gain_site_f64(&cond[i], ctx.t3)
                } else {
                    0.0_f64
                };
                let ge = if m > 0.0_f64
                    && let Some(cond) = ctx.evo_cond_raw
                {
                    compute_shannon_info_gain_site_f64(&cond[i], ctx.te)
                } else {
                    0.0_f64
                };
                (alpha_3d[i], beta_evo[i]) = compute_convex_lop_weights_site(c, m, g3, ge);
            }
            (alpha_3d, beta_evo)
        }
        Pvvep08FusionMode::FirstPrinciplesReliabilityV81 => {
            let mut alpha_3d = vec![0.0_f32; seq_len];
            let mut beta_evo = vec![0.0_f32; seq_len];
            for i in 0..seq_len {
                let c = f64::from(ctx.c_3d[i]);
                let m = f64::from(ctx.m_evo[i]);
                let orph = ctx.orphan_plddt.and_then(|sl| sl.get(i).copied()).flatten();
                (alpha_3d[i], beta_evo[i]) =
                    compute_v81_reliability_weights_site(c, m, w_evo_prior, orph);
            }
            (alpha_3d, beta_evo)
        }
    }
}

fn combine_fused_cond_and_single_de(
    seq_len: usize,
    struct3d_cond_w: Option<&[[f64; NUM_AA_CHANNELS]]>,
    evo_cond_w: Option<&[[f64; NUM_AA_CHANNELS]]>,
    t3: f64,
    te: f64,
    wt_aa_u8: &[u8],
) -> (Vec<[f64; NUM_AA_CHANNELS]>, Vec<[f64; NUM_AA_CHANNELS]>) {
    let mut cond_fused_nats = vec![[0.0_f64; NUM_AA_CHANNELS]; seq_len];
    if let Some(c3) = struct3d_cond_w {
        for (dst, src) in cond_fused_nats.iter_mut().zip(c3) {
            for a in 0..NUM_AA_CHANNELS {
                dst[a] += src[a] / t3;
            }
        }
    }
    if let Some(ce) = evo_cond_w {
        for (dst, src) in cond_fused_nats.iter_mut().zip(ce) {
            for a in 0..NUM_AA_CHANNELS {
                dst[a] += src[a] / te;
            }
        }
    }
    let mut fused_single_de_nats = vec![[0.0_f64; NUM_AA_CHANNELS]; seq_len];
    for (i, (de_row, c_row)) in fused_single_de_nats
        .iter_mut()
        .zip(&cond_fused_nats)
        .enumerate()
        .take(seq_len)
    {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wt_val = c_row[usize::from(wt_i)];
        for a in 0..NUM_AA_CHANNELS {
            de_row[a] = c_row[a] - wt_val;
        }
    }
    (cond_fused_nats, fused_single_de_nats)
}

/// Executes 2-pass analytical Convex `LoP` (`D3-eq`, `D4-div-k1`), `v8.1` first-principles
/// reliability, or `v8.2` additive Bayesian `PoE` fusion and builds exact `f64` Pass-2
/// `sqrt(w_i w_j)` conditional logits (`INV-V80-CONVEX-LOP-SQRTW-HAMILTONIAN-5`,
/// `INV-V81-FP-RELIABILITY-FUSION-1`, `INV-V82-POE-FUSION-1`).
pub fn fuse_pvvep08_towers(
    struct3d: Option<Pvvep07TowerOutput>,
    evo: Option<Pvvep07TowerOutput>,
    wt_aa_u8: &[u8],
    input: &Pvvep07ProteinInput<'_>,
    fusion_cfg: Pvvep08FusionConfig,
) -> Result<Pvvep08FusedOutput, PvvepError> {
    let seq_len = resolve_v8_seq_len(struct3d.as_ref(), evo.as_ref())?;
    let (c_3d, orphan_plddt) = match fusion_cfg.fusion_mode {
        Pvvep08FusionMode::EqualConvexLop | Pvvep08FusionMode::ShannonDivK1ConvexLop => {
            let c = if struct3d.is_some() {
                compute_s3d_c3d_site_weights(seq_len, input, 0.0_f32).0
            } else {
                vec![0.0_f32; seq_len]
            };
            (c, None)
        }
        Pvvep08FusionMode::FirstPrinciplesReliabilityV81
        | Pvvep08FusionMode::AdditiveBayesianPoeV82 => {
            let st = compute_v81_s3d_site_state(seq_len, struct3d.is_some(), input);
            (st.c_3d, Some(st.orphan_plddt))
        }
    };
    let m_evo = compute_v8_evo_coverage(seq_len, evo.is_some(), input, fusion_cfg.fusion_mode);
    let v82_cons = if fusion_cfg.fusion_mode == Pvvep08FusionMode::AdditiveBayesianPoeV82 {
        Some(compute_v82_site_conservation(
            seq_len,
            evo.is_some(),
            input,
        )?)
    } else {
        None
    };

    // Pass 1: unweighted conditional logits (retained for unattenuated single-tower decomposition)
    let struct3d_cond_raw = struct3d
        .as_ref()
        .map(|s| compute_pvvep07_tower_cond_logits(s, wt_aa_u8));
    let evo_cond_raw = evo
        .as_ref()
        .map(|e| compute_pvvep07_tower_cond_logits(e, wt_aa_u8));

    let t3 = sanitize_potts_temp(fusion_cfg.s3d_potts_temp);
    let te = sanitize_potts_temp(fusion_cfg.evo_potts_temp);

    let (alpha_3d, beta_evo) = compute_v8_convex_lop_site_vectors(&V8FusionWeightCtx {
        fusion_cfg,
        c_3d: &c_3d,
        m_evo: &m_evo,
        cons: v82_cons.as_deref(),
        orphan_plddt: orphan_plddt.as_deref(),
        struct3d_cond_raw: struct3d_cond_raw.as_deref(),
        evo_cond_raw: evo_cond_raw.as_deref(),
        t3,
        te,
    });

    // Pass 2: exact sqrt(w_i w_j) weighted conditional logits in f64
    let struct3d_cond_w = struct3d
        .as_ref()
        .map(|s| compute_pvvep08_tower_cond_w_f64(s, wt_aa_u8, &alpha_3d));
    let evo_cond_w = evo
        .as_ref()
        .map(|e| compute_pvvep08_tower_cond_w_f64(e, wt_aa_u8, &beta_evo));

    let (cond_fused_nats, fused_single_de_nats) = combine_fused_cond_and_single_de(
        seq_len,
        struct3d_cond_w.as_deref(),
        evo_cond_w.as_deref(),
        t3,
        te,
        wt_aa_u8,
    );

    let cached_sigma_fused_nats = compute_sigma_fused_nats(&SigmaFusedParams {
        seq_len,
        fusion_mode: fusion_cfg.fusion_mode,
        rms_eps: fusion_cfg.rms_eps,
        rms_min_scale: fusion_cfg.rms_min_scale,
        c_3d: &c_3d,
        m_evo: &m_evo,
        alpha_3d: &alpha_3d,
        beta_evo: &beta_evo,
        cond_fused_nats: &cond_fused_nats,
    });

    Ok(Pvvep08FusedOutput {
        seq_len,
        fusion_mode: fusion_cfg.fusion_mode,
        indel_phys_mode: fusion_cfg.indel_phys_mode,
        rms_eps: fusion_cfg.rms_eps,
        rms_min_scale: fusion_cfg.rms_min_scale,
        indel_reg_policy: fusion_cfg.indel_reg_policy,
        fusion_indel_phys3d_alpha: fusion_cfg.fusion_indel_phys3d_alpha,
        s3d_potts_temp: fusion_cfg.s3d_potts_temp,
        evo_potts_temp: fusion_cfg.evo_potts_temp,
        struct3d,
        evo,
        c_3d,
        m_evo,
        alpha_3d,
        beta_evo,
        struct3d_cond_raw,
        evo_cond_raw,
        struct3d_cond_w,
        evo_cond_w,
        cond_fused_nats,
        fused_single_de_nats,
        cached_wt_aa: wt_aa_u8.to_vec(),
        cached_sigma_fused_nats,
    })
}
