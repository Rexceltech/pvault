//! 2-Pass 0-Parameter Analytical Additive Bayesian Product-of-Experts (`PoE-F1`, `v8.2`) Fusion
//! and Complete 6-Site Exact `sqrt(w_i w_j)` Potts + Global Hopfield + `UnifiedMdi` Hamiltonian
//! for `PVVEP08` (`pvault_core::biophysics::pvvep::pvvep08_fusion`, `INV-V82-POE-FUSION-1`).

use super::features::nan_to_num;
use super::kernel_v2::{Pvvep07TowerOutput, compute_pvvep07_tower_cond_logits};
use super::pvvep08_format::Pvvep08FusionConfig;
use super::types::{
    IndelRegisterPolicy, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS_V4, NUM_TIER_SCALAR_CHANNELS,
    Pvvep07EvoMsaInput, Pvvep07ProteinInput, Pvvep08FusionMode, PvvepError, PvvepStructureModality,
};
use crate::epistasis::Pvvep08IndelPhysMode;

/// Decomposed unit-homogeneous `PVVEP08` variant score bundle in calibrated physical nats
/// (`T = 1.0`, base $e$, `INV-VEP-CALIBRATION-UNITS-1`, `INV-VEP-UNITS-HOMOGENEITY-6`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Pvvep07DecomposedVariantScore {
    /// Independent additive fused `ΔE` in calibrated physical nats (`T = 1.0`).
    pub delta_e_indep_nats: f64,
    /// Epistatic pairwise `J_ij` + Hopfield cross-term `ΔE` in calibrated physical nats
    /// (`delta_e_epi_struct3d_nats + delta_e_epi_evo_nats`).
    pub delta_e_epistatic_nats: f64,
    /// 3D-contact-local `Struct3dTowerV4` pairwise `J_ij` epistatic contribution in calibrated nats.
    pub delta_e_epi_struct3d_nats: f64,
    /// Global Hopfield + sequence-graph `EvoTowerV6` epistatic contribution in calibrated nats.
    pub delta_e_epi_evo_nats: f64,
    /// Total fused `ΔE` in calibrated physical nats (`delta_e_indep_nats + delta_e_epistatic_nats`).
    pub delta_e_total_nats: f64,
    /// Independent evolutionary pillar `ΔE` in calibrated physical nats (`None` when `EvoTowerV6` absent).
    pub evo_indep_nats: Option<f64>,
    /// Total evolutionary pillar `ΔE` (indep + evo epistatic) in calibrated physical nats.
    pub evo_total_nats: Option<f64>,
    /// Total 3D structural pillar `ΔE` in calibrated `T = 1.0` `Struct3dTowerV4` nat units (`None` when 3D absent).
    pub struct3d_total_nats: Option<f64>,
}

/// Sanitizes an unsupervised tower Potts calibration temperature (`> 0.0` and finite, else `1.0`).
#[inline]
#[must_use]
pub fn sanitize_potts_temp(raw: f32) -> f64 {
    if raw.is_finite() && raw > 0.0_f32 {
        f64::from(raw)
    } else {
        1.0_f64
    }
}

/// Computes strictly WT-free per-residue 5-shell conservation
/// `shell_cons[i] = clamp(1.0 - H(p_bar_i) / ln(20), 0.0, 1.0)`.
#[must_use]
pub fn compute_v5_shell_conservation(
    seq_len: usize,
    msa: Option<&Pvvep07EvoMsaInput<'_>>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len];
    let Some(msa) = msa else {
        return out;
    };
    if seq_len == 0 {
        return out;
    }

    let sh_neff_w: [f32; NUM_PHYLO_SHELLS_V4] = core::array::from_fn(|sh| {
        let raw_log = nan_to_num(msa.shell_log1p_neff[sh], 0.0, 12.0, 0.0).clamp(0.0_f32, 12.0_f32);
        raw_log.exp_m1()
    });
    let inv_255 = 1.0_f32 / 255.0_f32;
    let inv_ln20 = (NUM_AA_CHANNELS as f32).ln().recip();

    for (i, dst) in out.iter_mut().enumerate().take(seq_len) {
        if !msa.has_msa_col.get(i).copied().unwrap_or(false) {
            continue;
        }
        let mut sh_pres = [false; NUM_PHYLO_SHELLS_V4];
        let mut w_sh = [0.0_f32; NUM_PHYLO_SHELLS_V4];
        let mut w_sum = 0.0_f32;
        let mut pres_cnt = 0u32;
        for sh in 0..NUM_PHYLO_SHELLS_V4 {
            if let Some(prof) = msa.shell_profiles_u8[sh]
                && let Some(slice) = prof.get(i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS)
                && slice.iter().map(|&b| u32::from(b)).sum::<u32>() > 0
            {
                sh_pres[sh] = true;
                w_sh[sh] = sh_neff_w[sh];
                w_sum += sh_neff_w[sh];
                pres_cnt += 1;
            }
        }
        if pres_cnt == 0 {
            continue;
        }
        let eff_w: [f32; NUM_PHYLO_SHELLS_V4] = if w_sum > 1.0e-6_f32 {
            let inv_w = w_sum.recip();
            core::array::from_fn(|sh| {
                if sh_pres[sh] {
                    w_sh[sh] * inv_w
                } else {
                    0.0_f32
                }
            })
        } else {
            #[expect(
                clippy::cast_precision_loss,
                reason = "pres_cnt in 1..=5 fits losslessly in f32"
            )]
            let inv_cnt = (pres_cnt as f32).recip();
            core::array::from_fn(|sh| if sh_pres[sh] { inv_cnt } else { 0.0_f32 })
        };

        let mut p_bar = [0.0_f32; NUM_AA_CHANNELS];
        let mut p_sum = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            let mut val = 0.0_f32;
            for sh in 0..NUM_PHYLO_SHELLS_V4 {
                if sh_pres[sh]
                    && let Some(prof) = msa.shell_profiles_u8[sh]
                {
                    let p = f32::from(prof[i * NUM_AA_CHANNELS + a]) * inv_255;
                    val = p.mul_add(eff_w[sh], val);
                }
            }
            let vc = val.max(0.0_f32);
            p_bar[a] = vc;
            p_sum += vc;
        }
        if p_sum <= 1.0e-6_f32 {
            continue;
        }
        let inv_p = p_sum.recip();
        let mut ent = 0.0_f32;
        for &pv in &p_bar {
            let pn = pv * inv_p;
            if pn > 0.0_f32 {
                ent -= pn * pn.max(1.0e-30_f32).ln();
            }
        }
        *dst = (1.0_f32 - ent * inv_ln20).clamp(0.0_f32, 1.0_f32);
    }
    out
}

/// Canonical identity-shell midpoint divergences `d_s = 1 - mid_id_s` for `N_eff_div`
/// (`Shell 0 (>90%): 0.05`, `Shell 1 (70-90%): 0.20`, `Shell 2 (50-70%): 0.40`,
/// `Shell 3 (30-50%): 0.60`, `Shell 4 (<30%): 0.80`).
pub const PVVEP08_DIV_SHELL_WEIGHTS: [f64; NUM_PHYLO_SHELLS_V4] = [0.05, 0.20, 0.40, 0.60, 0.80];

/// Canonical evolutionary reliability ramp half-saturation `K_neff = 8.0`
/// (`m_evo = N_eff_eff / (N_eff_eff + 8.0)`, `INV-V82-POE-FUSION-1`).
pub const PVVEP08_V81_NEFF_RAMP_K: f64 = 8.0_f64;

/// Predicted-structure `pLDDT` lower cutoff (exact `c_3d == 0.0` at `pLDDT <= 40.0`).
const PVVEP08_V81_PLDDT_MIN: f32 = 40.0_f32;
/// Predicted-structure `pLDDT` ramp width (`40.0..=70.0 -> 0.0..=1.0`).
const PVVEP08_V81_PLDDT_SPAN: f32 = 30.0_f32;
/// Continuous orphan / `--3d-only` low-pLDDT anti-annihilation floor base scale.
const PVVEP08_V81_ORPHAN_FLOOR_SCALE: f64 = 0.05_f64;
/// Orphan floor minimum `pLDDT / 40.0` clamp ratio (`0.05 * 0.1 = 0.005`).
const PVVEP08_V81_ORPHAN_PLDDT_RATIO_MIN: f64 = 0.1_f64;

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

/// Computes divergence-weighted effective sequence count
/// `N_eff_div = sum_s d_s * expm1(clamp(shell_log1p_neff[s], 0.0, 12.0))` with fail-closed
/// `[0.0, 12.0]` clamping (`INV-V82-POE-FUSION-1`).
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

/// Fused `PVVEP08` output bundling 2-pass 0-parameter analytical `v8.2` Additive Bayesian `PoE-F1`
/// weights (`alpha_3d`, `beta_evo`), physical coverage (`c_3d`, `m_evo`), Pass-1 unweighted
/// `cond_raw` (for unattenuated single-tower decomposition), Pass-2 `f64` `sqrt(w_i w_j)` weighted
/// `cond_w`, and unified `T = 1.0` physical-nat single-mutant scores (`INV-V82-POE-FUSION-1`).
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
    /// Physical 3D site coverage (`Exp = 1.0`, `AF2 = ((pLDDT - 40)/30).clamp(0, 1)`, unmodeled = `0.0`).
    pub c_3d: Vec<f32>,
    /// Evolutionary site coverage (`has_msa_col * N_eff_eff / (N_eff_eff + 8.0)`).
    pub m_evo: Vec<f32>,
    /// Per-residue 3D `PoE-F1` weight (`0 <= alpha_i`, `alpha_i + beta_i <= 1.0`).
    pub alpha_3d: Vec<f32>,
    /// Per-residue Evo `PoE-F1` weight (`0 <= beta_i`, `alpha_i + beta_i <= 1.0`).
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
    rms_eps: f32,
    rms_min_scale: f32,
    alpha_3d: &'a [f32],
    beta_evo: &'a [f32],
    cond_fused_nats: &'a [[f64; NUM_AA_CHANNELS]],
}

fn compute_sigma_fused_nats(p: &SigmaFusedParams<'_>) -> f64 {
    let floor = f64::from(p.rms_min_scale).max(1.0e-3_f64);
    let eps = f64::from(p.rms_eps).max(0.0_f64);
    let mut w_sum = 0.0_f64;
    let mut w_var_sum = 0.0_f64;
    for i in 0..p.seq_len {
        let a = f64::from(p.alpha_3d.get(i).copied().unwrap_or(0.0_f32).max(0.0_f32));
        let b = f64::from(p.beta_evo.get(i).copied().unwrap_or(0.0_f32).max(0.0_f32));
        let wi = a + b;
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

#[derive(Copy, Clone, Default)]
struct V8TowerMasks<'a> {
    struct3d_active_mask: Option<&'a [bool]>,
    msa_active_mask: Option<&'a [bool]>,
}

impl V8TowerMasks<'_> {
    const UNMASKED: Self = Self {
        struct3d_active_mask: None,
        msa_active_mask: None,
    };

    #[inline]
    fn s3d_allows(self, pos: usize) -> bool {
        self.struct3d_active_mask
            .is_none_or(|m| m.get(pos).copied().unwrap_or(false))
    }

    #[inline]
    fn msa_allows(self, pos: usize) -> bool {
        self.msa_active_mask
            .is_none_or(|m| m.get(pos).copied().unwrap_or(false))
    }
}

#[inline]
fn site_weight_positive(weights: &[f32], pos: usize) -> bool {
    weights
        .get(pos)
        .copied()
        .is_some_and(|w| w.is_finite() && w > 0.0_f32)
}

impl Pvvep08FusedOutput {
    /// Returns the canonical post-fusion cross-gene unit-RMS scale `σ_fused_nats(p)` over
    /// `cond_fused_nats` weighted by active `alpha_3d[i] + beta_evo[i]` with `rms_eps` and
    /// `rms_min_scale` floor (strictly WT-`i`-free, `O(1)`), ensuring low-pLDDT orphan IDRs
    /// with active anti-annihilation weight never collapse to the `1e-3` floor.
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
        let (indep_nats, epi_s3d_nats, epi_evo_nats) =
            self.eval_fused_indep_and_epi_nats_with_masks(wt_aa_u8, &dedup, V8TowerMasks::UNMASKED);
        indep_nats + epi_s3d_nats + epi_evo_nats
    }

    #[inline]
    fn is_fused_s3d_active(&self, pos: usize, masks: V8TowerMasks<'_>) -> bool {
        self.struct3d.is_some()
            && site_weight_positive(&self.alpha_3d, pos)
            && masks.s3d_allows(pos)
    }

    #[inline]
    fn is_fused_evo_active(&self, pos: usize, masks: V8TowerMasks<'_>) -> bool {
        self.evo.is_some() && site_weight_positive(&self.beta_evo, pos) && masks.msa_allows(pos)
    }

    fn eval_fused_indep_nats_with_masks(
        &self,
        wt_aa_u8: &[u8],
        dedup: &[(usize, u8)],
        masks: V8TowerMasks<'_>,
        t3: f64,
        te: f64,
    ) -> f64 {
        let same_wt = self.cached_wt_aa.as_slice() == wt_aa_u8;
        let mut owned_s3d_cond: Option<Vec<[f64; NUM_AA_CHANNELS]>> = None;
        let mut owned_evo_cond: Option<Vec<[f64; NUM_AA_CHANNELS]>> = None;

        let mut acc = 0.0_f64;
        for &(pos, aa) in dedup {
            let s3d_has_w = self.struct3d.is_some() && site_weight_positive(&self.alpha_3d, pos);
            let evo_has_w = self.evo.is_some() && site_weight_positive(&self.beta_evo, pos);
            let s3d_active = s3d_has_w && masks.s3d_allows(pos);
            let evo_active = evo_has_w && masks.msa_allows(pos);
            if !s3d_active && !evo_active {
                continue;
            }
            let s3d_masked_out = s3d_has_w && !s3d_active;
            let evo_masked_out = evo_has_w && !evo_active;
            if same_wt && !s3d_masked_out && !evo_masked_out {
                acc += self.fused_single_de_nats[pos][usize::from(aa)];
                continue;
            }
            let wt_idx = usize::from(wt_aa_u8[pos]);
            let aa_idx = usize::from(aa);
            if s3d_active && let Some(s3d) = &self.struct3d {
                let cond = if same_wt && let Some(cached) = self.struct3d_cond_w.as_deref() {
                    cached
                } else {
                    owned_s3d_cond.get_or_insert_with(|| {
                        compute_pvvep08_tower_cond_w_f64(s3d, wt_aa_u8, &self.alpha_3d)
                    })
                };
                acc += (cond[pos][aa_idx] - cond[pos][wt_idx]) / t3;
            }
            if evo_active && let Some(evo) = &self.evo {
                let cond = if same_wt && let Some(cached) = self.evo_cond_w.as_deref() {
                    cached
                } else {
                    owned_evo_cond.get_or_insert_with(|| {
                        compute_pvvep08_tower_cond_w_f64(evo, wt_aa_u8, &self.beta_evo)
                    })
                };
                acc += (cond[pos][aa_idx] - cond[pos][wt_idx]) / te;
            }
        }
        acc
    }

    fn eval_fused_epi_nats_with_masks(
        &self,
        wt_aa_u8: &[u8],
        dedup: &[(usize, u8)],
        masks: V8TowerMasks<'_>,
        t3: f64,
        te: f64,
    ) -> (f64, f64) {
        if dedup.len() < 2 {
            return (0.0_f64, 0.0_f64);
        }
        let mut epi_s3d_nats = 0.0_f64;
        if let Some(s3d) = &self.struct3d {
            let active_3d: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| self.is_fused_s3d_active(p, masks))
                .collect();
            if active_3d.len() >= 2 {
                epi_s3d_nats =
                    eval_sqrtw_mm_epistasis_raw_nats_f64(s3d, &self.alpha_3d, wt_aa_u8, &active_3d)
                        / t3;
            }
        }
        let mut epi_evo_nats = 0.0_f64;
        if let Some(evo) = &self.evo {
            let active_evo: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| self.is_fused_evo_active(p, masks))
                .collect();
            if active_evo.len() >= 2 {
                epi_evo_nats = eval_sqrtw_mm_epistasis_raw_nats_f64(
                    evo,
                    &self.beta_evo,
                    wt_aa_u8,
                    &active_evo,
                ) / te;
            }
        }
        (epi_s3d_nats, epi_evo_nats)
    }

    fn eval_fused_indep_and_epi_nats_with_masks(
        &self,
        wt_aa_u8: &[u8],
        dedup: &[(usize, u8)],
        masks: V8TowerMasks<'_>,
    ) -> (f64, f64, f64) {
        let t3 = sanitize_potts_temp(self.s3d_potts_temp);
        let te = sanitize_potts_temp(self.evo_potts_temp);
        let indep_nats = self.eval_fused_indep_nats_with_masks(wt_aa_u8, dedup, masks, t3, te);
        let (epi_s3d_nats, epi_evo_nats) =
            self.eval_fused_epi_nats_with_masks(wt_aa_u8, dedup, masks, t3, te);
        (indep_nats, epi_s3d_nats, epi_evo_nats)
    }

    fn eval_pass1_tower_decomp_nats(
        tower: &Pvvep07TowerOutput,
        cached_cond_raw: Option<&[[f32; NUM_AA_CHANNELS]]>,
        same_wt: bool,
        potts_temp: f32,
        wt_aa_u8: &[u8],
        active: &[(usize, u8)],
    ) -> (f64, f64) {
        let owned_cond;
        let cond = if same_wt && let Some(cached) = cached_cond_raw {
            cached
        } else {
            owned_cond = compute_pvvep07_tower_cond_logits(tower, wt_aa_u8);
            &owned_cond
        };
        let temp = sanitize_potts_temp(potts_temp);
        let ind_nats = active
            .iter()
            .map(|&(p, a)| {
                f64::from(cond[p][usize::from(a)]) - f64::from(cond[p][usize::from(wt_aa_u8[p])])
            })
            .sum::<f64>()
            / temp;
        let epi_nats = eval_unweighted_mm_epistasis_raw_nats_f64(tower, wt_aa_u8, active) / temp;
        (ind_nats, ind_nats + epi_nats)
    }

    /// Evaluates single- or multi-mutant substitutions with exact `T = 1.0` calibrated nat decomposition:
    /// - Fused fields (`delta_e_*_nats`) use Pass-2 `sqrt(w_i w_j)` Convex `LoP` weights (`alpha_3d`, `beta_evo`).
    /// - Unattenuated single-tower fields (`struct3d_total_nats`, `evo_indep_nats`, `evo_total_nats`)
    ///   use Pass-1 unweighted `cond_raw` gated strictly on physical tower coverage (`c_3d > 0`, `m_evo > 0`)!
    #[must_use]
    pub fn score_substitutions_decomposed(
        &self,
        wt_aa_u8: &[u8],
        mutations: &[(usize, u8)],
    ) -> Pvvep07DecomposedVariantScore {
        self.score_substitutions_decomposed_with_masks(wt_aa_u8, mutations, None, None)
    }

    /// Mask-aware variant of [`Self::score_substitutions_decomposed`] enforcing external per-tower
    /// active-site masks (`struct3d_active_mask` for `Struct3dTowerV4` and `msa_active_mask` for
    /// `EvoTowerV6`) so unmodeled 3D gaps and MSA-uncovered overhangs never leak tower or fused
    /// single-site logits or pairwise `J_ij`/Hopfield couplings (`INV-VEP-CALIBRATION-UNITS-1`,
    /// `INV-VEP-UNITS-HOMOGENEITY-6`, `INV-SCI-EXTERNAL-ORACLE-1`, `INV-W1-POTTS-STATE-1`,
    /// `INV-V82-POE-FUSION-1`).
    ///
    /// Pass-1 unattenuated single-tower scores (`struct3d_total_nats`, `evo_indep_nats`,
    /// `evo_total_nats`) remain gated strictly on physical tower coverage (`c_3d > 0.0` /
    /// `m_evo > 0.0`) intersected with the external mask so orphan low-pLDDT AF2 IDR sites
    /// (`pLDDT <= 40.0`, `c_3d == 0.0`, `alpha_3d > 0.0`) retain their damped fused ranking signal
    /// without emitting unattenuated `1.0x` `struct3d_total_nats`.
    #[must_use]
    pub fn score_substitutions_decomposed_with_masks(
        &self,
        wt_aa_u8: &[u8],
        mutations: &[(usize, u8)],
        struct3d_active_mask: Option<&[bool]>,
        msa_active_mask: Option<&[bool]>,
    ) -> Pvvep07DecomposedVariantScore {
        let dedup = self.dedup_valid_substitutions(wt_aa_u8, mutations);
        if dedup.is_empty() {
            return Pvvep07DecomposedVariantScore {
                evo_indep_nats: self.evo.as_ref().map(|_| 0.0),
                evo_total_nats: self.evo.as_ref().map(|_| 0.0),
                struct3d_total_nats: self.struct3d.as_ref().map(|_| 0.0),
                ..Pvvep07DecomposedVariantScore::default()
            };
        }
        let masks = V8TowerMasks {
            struct3d_active_mask,
            msa_active_mask,
        };
        let (indep_nats, epi_s3d_nats, epi_evo_nats) =
            self.eval_fused_indep_and_epi_nats_with_masks(wt_aa_u8, &dedup, masks);
        let epi_nats = epi_s3d_nats + epi_evo_nats;
        let same_wt = self.cached_wt_aa.as_slice() == wt_aa_u8;

        let struct3d_total_nats = self.struct3d.as_ref().and_then(|s3d| {
            let active: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| site_weight_positive(&self.c_3d, p) && masks.s3d_allows(p))
                .collect();
            if active.is_empty() {
                return None;
            }
            let (_, total_nats) = Self::eval_pass1_tower_decomp_nats(
                s3d,
                self.struct3d_cond_raw.as_deref(),
                same_wt,
                self.s3d_potts_temp,
                wt_aa_u8,
                &active,
            );
            Some(total_nats)
        });

        let (evo_indep_nats, evo_total_nats) = self.evo.as_ref().map_or((None, None), |evo| {
            let active: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| site_weight_positive(&self.m_evo, p) && masks.msa_allows(p))
                .collect();
            if active.is_empty() {
                return (None, None);
            }
            let (ind_nats, total_nats) = Self::eval_pass1_tower_decomp_nats(
                evo,
                self.evo_cond_raw.as_deref(),
                same_wt,
                self.evo_potts_temp,
                wt_aa_u8,
                &active,
            );
            (Some(ind_nats), Some(total_nats))
        });

        Pvvep07DecomposedVariantScore {
            delta_e_indep_nats: indep_nats,
            delta_e_epistatic_nats: epi_nats,
            delta_e_epi_struct3d_nats: epi_s3d_nats,
            delta_e_epi_evo_nats: epi_evo_nats,
            delta_e_total_nats: indep_nats + epi_nats,
            evo_indep_nats,
            evo_total_nats,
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
) -> Vec<f32> {
    if !has_evo_tower {
        return vec![0.0_f32; seq_len];
    }
    let Some(msa) = input.evo_msa else {
        return vec![0.0_f32; seq_len];
    };
    let tier_clean = if msa.tier_neff.is_finite() && msa.tier_neff > 0.0_f32 {
        f64::from(msa.tier_neff)
    } else {
        0.0_f64
    };
    let n_div = compute_pvvep08_n_eff_div(&msa.shell_log1p_neff);
    let n_eff_eff = tier_clean.max(n_div);
    if !(n_eff_eff > 0.0_f64 && n_eff_eff.is_finite()) {
        return vec![0.0_f32; seq_len];
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Reliability coverage factor lies strictly in [0.0, 1.0] and fits cleanly in f32"
    )]
    let prot_factor = (n_eff_eff / (n_eff_eff + PVVEP08_V81_NEFF_RAMP_K)) as f32;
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

/// Computes `v8.2` Additive Bayesian `PoE-F1` per-site weights `(alpha_3d, beta_evo)` using `N2`
/// sitewise-max-sum protein scaling (`r_evo = 1.0`), Bayesian-shrunk per-site conservation
/// modulation, and the continuous orphan IDR floor (`INV-V82-POE-FUSION-1`).
fn compute_v82_poe_weights(
    c_3d: &[f32],
    m_evo: &[f32],
    cons: &[f32],
    orphan_plddt: &[Option<f32>],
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
        max_sum = max_sum.max(c + m);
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
            && let Some(p_clean) = orphan_plddt.get(i).copied().flatten()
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
            beta_evo[i] = (norm * cons_site * m) as f32;
        }
    }
    (alpha_3d, beta_evo)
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

/// Executes 2-pass analytical `v8.2` Additive Bayesian `PoE-F1` fusion and builds exact `f64`
/// Pass-2 `sqrt(w_i w_j)` conditional logits (`INV-V82-POE-FUSION-1`).
pub fn fuse_pvvep08_towers(
    struct3d: Option<Pvvep07TowerOutput>,
    evo: Option<Pvvep07TowerOutput>,
    wt_aa_u8: &[u8],
    input: &Pvvep07ProteinInput<'_>,
    fusion_cfg: Pvvep08FusionConfig,
) -> Result<Pvvep08FusedOutput, PvvepError> {
    let seq_len = resolve_v8_seq_len(struct3d.as_ref(), evo.as_ref())?;
    let s3d_state = compute_v81_s3d_site_state(seq_len, struct3d.is_some(), input);
    let c_3d = s3d_state.c_3d;
    let m_evo = compute_v8_evo_coverage(seq_len, evo.is_some(), input);
    let v82_cons = compute_v82_site_conservation(seq_len, evo.is_some(), input)?;

    // Pass 1: unweighted conditional logits (retained for unattenuated single-tower decomposition)
    let struct3d_cond_raw = struct3d
        .as_ref()
        .map(|s| compute_pvvep07_tower_cond_logits(s, wt_aa_u8));
    let evo_cond_raw = evo
        .as_ref()
        .map(|e| compute_pvvep07_tower_cond_logits(e, wt_aa_u8));

    let t3 = sanitize_potts_temp(fusion_cfg.s3d_potts_temp);
    let te = sanitize_potts_temp(fusion_cfg.evo_potts_temp);

    let (alpha_3d, beta_evo) =
        compute_v82_poe_weights(&c_3d, &m_evo, &v82_cons, &s3d_state.orphan_plddt);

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
        rms_eps: fusion_cfg.rms_eps,
        rms_min_scale: fusion_cfg.rms_min_scale,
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
