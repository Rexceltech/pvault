//! Hierarchical 3-Pillar `PVVEP07` Tower Fusion, Canonical Per-Pillar Neural Attenuation Slabs,
//! and Exact Multi-Mutant Potts + Global Hopfield Scoring (`pvault_core::biophysics::pvvep::fusion`,
//! `INV-V50-FUSION-3`, `INV-W1-POTTS-STATE-1`).

use super::features::{dist_sq3, nan_to_num};
use super::format_v2::Pvvep07FusionConfig;
use super::kernel_v2::{Pvvep07TowerOutput, compute_pvvep07_tower_cond_logits};
use super::types::{
    IndelRegisterPolicy, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS_V4, NUM_TIER_SCALAR_CHANNELS,
    Pvvep07DefaultIndelMode, Pvvep07EvoMsaInput, Pvvep07ProteinInput, PvvepError,
    PvvepStructureModality, f16_bits_to_f32,
};

/// Non-local Cα contact cutoff squared (`10.0 Å * 10.0 Å = 100.0`) for AF2 IDR packing gate.
const AFDB_PACK_CUTOFF_SQ_A2: f32 = 100.0;
/// Minimum sequence separation `|i - j| >= 6` for non-local AF2 packing contacts (`INV-V50-FUSION-3`).
const AFDB_PACK_MIN_SEQ_SEP: usize = 6;

/// Fused independent dual-tower `PVVEP07` output bundling `Struct3dTowerV3` and `EvoTowerV4`
/// Potts/Hopfield/HMM models, per-tower WT-free RMS scales, hierarchical 3-pillar fused
/// single-mutant scores (`fused_single_de`), per-residue fusion weights `(alpha_3d, beta_evo)`,
/// canonical per-pillar neural attenuation slabs `(pillar_3d_nn_scale, pillar_evo_nn_scale)`,
/// and `S2` register marginalization policy (`INV-V50-FUSION-3`, `INV-W1-POTTS-STATE-1`).
#[derive(Clone, Debug)]
pub struct Pvvep07FusedOutput {
    pub seq_len: usize,
    pub rms_min_scale: f32,
    pub indel_reg_policy: IndelRegisterPolicy,
    pub default_indel_mode: Pvvep07DefaultIndelMode,
    /// Pure-3D thermodynamic indel prior weight (`0.0` = pure neural `UnifiedMdi`, `[0.0, 2.0]`).
    pub fusion_indel_phys3d_alpha: f32,
    /// Unsupervised `val_fold_1` `Struct3dTowerV3` Potts calibration temperature (`> 0`, default `1.0`).
    pub s3d_potts_temp: f32,
    /// Unsupervised `val_fold_1` `EvoTowerV5` Potts calibration temperature (`> 0`, default `1.0`).
    pub evo_potts_temp: f32,
    pub struct3d: Option<Pvvep07TowerOutput>,
    pub evo: Option<Pvvep07TowerOutput>,
    pub sigma_3d: Option<f32>,
    pub sigma_evo: Option<f32>,
    pub alpha_3d: Vec<f32>,
    pub beta_evo: Vec<f32>,
    /// Canonical per-site neural attenuation slab `(1 - alpha_phys_eff_i) / sigma_u3d` (`[L]`)
    /// matching the exact linear scaling of `Struct3dTowerV3` inside `s_3d_tilde`
    /// (`INV-W1-POTTS-STATE-1`).
    pub pillar_3d_nn_scale: Vec<f32>,
    /// Canonical per-site neural attenuation slab `(1 - a_gemme_i) / sigma_umsa` (`[L]`)
    /// matching the exact linear scaling of `EvoTowerV4` inside `s_msa_tilde`
    /// (`INV-W1-POTTS-STATE-1`).
    pub pillar_evo_nn_scale: Vec<f32>,
    /// Precomputed unit-RMS-normalized unified 3D pillar `[L, 20]` (`Struct3dTowerV3 + Phys-ΔΔG`),
    /// retained with zero extra FLOPs for exact nat-scale `struct3d_delta_e` decomposition and
    /// `ProssVepGuidance` (`INV-VEP-CALIBRATION-UNITS-1`).
    pub s_3d_tilde: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    /// Precomputed unit-RMS-normalized unified evolutionary pillar `[L, 20]` (`EvoTowerV4 + prod_gemme`),
    /// retained with zero extra FLOPs for exact bit-scale `msa_delta_e` / `evo_total_delta_e`
    /// decomposition (`INV-VEP-CALIBRATION-UNITS-1`).
    pub s_msa_tilde: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    /// Precomputed hierarchical 3-pillar fused single-mutant `ΔE` matrix `[L, 20]` (`WT -> 0.0`).
    pub fused_single_de: Vec<[f32; NUM_AA_CHANNELS]>,
    /// WT amino-acid sequence `[L]` corresponding to `struct3d_cond_logits` and `evo_cond_logits`.
    pub cached_wt_aa: Vec<u8>,
    /// Cached WT conditional logits `[L, 20]` for `Struct3dTowerV3`, computed once in
    /// [`fuse_pvvep07_towers`] and borrowed zero-allocation across `UnifiedMdi` indel scoring.
    pub struct3d_cond_logits: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    /// Cached WT conditional logits `[L, 20]` for `EvoTowerV4`, computed once in
    /// [`fuse_pvvep07_towers`] and borrowed zero-allocation across `UnifiedMdi` indel scoring.
    pub evo_cond_logits: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
}

/// Decomposed unit-homogeneous `PVVEP07` variant score bundle (`INV-VEP-CALIBRATION-UNITS-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Pvvep07DecomposedVariantScore {
    /// Independent additive fused `ΔE` in wire bit units (`sum(fused_single_de) * scale_bits`).
    pub delta_e_indep_bits: f64,
    /// Epistatic pairwise `J_ij` + Hopfield cross-term `ΔE` in wire bit units.
    pub delta_e_epistatic_bits: f64,
    /// Total fused `ΔE` in wire bit units (`delta_e_indep_bits + delta_e_epistatic_bits`).
    pub delta_e_total_bits: f64,
    /// Independent evolutionary pillar `ΔE` in wire bit units (`None` when `EvoTowerV4` absent).
    pub evo_indep_bits: Option<f64>,
    /// Total evolutionary pillar `ΔE` (indep + evo epistatic) in wire bit units.
    pub evo_total_bits: Option<f64>,
    /// Total 3D structural pillar `ΔE` in raw `Struct3dTowerV3` nat units (`None` when 3D absent).
    pub struct3d_total_nats: Option<f64>,
}

#[derive(Copy, Clone)]
struct TowerDecompView<'a> {
    tilde: Option<&'a [[f32; NUM_AA_CHANNELS]]>,
    tower: Option<&'a Pvvep07TowerOutput>,
    sigma: Option<f32>,
    site_weights: &'a [f32],
    pillar_nn_scale: &'a [f32],
    active_mask: Option<&'a [bool]>,
}

#[inline]
fn clean_nonneg_weight(slab: &[f32], pos: usize, default_val: f32) -> f64 {
    let raw = slab.get(pos).copied().unwrap_or(default_val);
    if raw.is_finite() && raw > 0.0_f32 {
        f64::from(raw)
    } else {
        0.0_f64
    }
}

impl Pvvep07FusedOutput {
    /// Computes the strictly positive per-protein reference scale `sigma_ref_nats` converting
    /// unit-RMS fused scores back to natural log-odds units (`INV-VEP-CALIBRATION-UNITS-1`).
    #[must_use]
    pub fn sigma_ref_nats(&self) -> f64 {
        let floor = f64::from(self.rms_min_scale).max(1.0e-3);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for i in 0..self.seq_len {
            let a = f64::from(self.alpha_3d.get(i).copied().unwrap_or(0.0).max(0.0));
            let b = f64::from(self.beta_evo.get(i).copied().unwrap_or(0.0).max(0.0));
            if let Some(s3) = self.sigma_3d
                && s3.is_finite()
                && a > 0.0
            {
                num += a * f64::from(s3.max(self.rms_min_scale));
                den += a;
            }
            if let Some(se) = self.sigma_evo
                && se.is_finite()
                && b > 0.0
            {
                num += b * f64::from(se.max(self.rms_min_scale));
                den += b;
            }
        }
        if den > 0.0 {
            (num / den).max(floor)
        } else if let Some(se) = self.sigma_evo
            && se.is_finite()
        {
            f64::from(se).max(floor)
        } else if let Some(s3) = self.sigma_3d
            && s3.is_finite()
        {
            f64::from(s3).max(floor)
        } else {
            1.0
        }
    }

    /// Computes the unsupervised temperature-calibrated per-protein Potts reference scale
    /// `sigma_cal_ref = sum_t w_t * (sigma_t / T_potts,t)` in true `T = 1.0` physical nats
    /// (`INV-V72-TEMP-CALIB-1`). Identical to [`Self::sigma_ref_nats`] when both temperatures are `1.0`.
    #[must_use]
    pub fn sigma_cal_ref_nats(&self) -> f64 {
        let floor = f64::from(self.rms_min_scale).max(1.0e-3);
        let t3 = if self.s3d_potts_temp.is_finite() && self.s3d_potts_temp > 0.0 {
            f64::from(self.s3d_potts_temp)
        } else {
            1.0_f64
        };
        let te = if self.evo_potts_temp.is_finite() && self.evo_potts_temp > 0.0 {
            f64::from(self.evo_potts_temp)
        } else {
            1.0_f64
        };
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for i in 0..self.seq_len {
            let a = f64::from(self.alpha_3d.get(i).copied().unwrap_or(0.0).max(0.0));
            let b = f64::from(self.beta_evo.get(i).copied().unwrap_or(0.0).max(0.0));
            if let Some(s3) = self.sigma_3d
                && s3.is_finite()
                && a > 0.0
            {
                num += a * (f64::from(s3.max(self.rms_min_scale)) / t3);
                den += a;
            }
            if let Some(se) = self.sigma_evo
                && se.is_finite()
                && b > 0.0
            {
                num += b * (f64::from(se.max(self.rms_min_scale)) / te);
                den += b;
            }
        }
        if den > 0.0 {
            (num / den).max(floor)
        } else if let Some(se) = self.sigma_evo
            && se.is_finite()
        {
            (f64::from(se) / te).max(floor)
        } else if let Some(s3) = self.sigma_3d
            && s3.is_finite()
        {
            (f64::from(s3) / t3).max(floor)
        } else {
            1.0
        }
    }

    /// Strictly positive per-protein scalar converting unit-RMS fused scores into wire bit units
    /// (`sigma_ref_nats * LOG2_E`, preserving 100% rank order across all variants of a protein).
    #[inline]
    #[must_use]
    pub fn scale_bits(&self) -> f64 {
        self.sigma_ref_nats() * core::f64::consts::LOG2_E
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

    fn tower_unscaled_nats_decomp(
        &self,
        view: TowerDecompView<'_>,
        wt_aa_u8: &[u8],
        dedup: &[(usize, u8)],
    ) -> Option<(f64, f64)> {
        let (s_tilde, sig) = (view.tilde?, view.sigma?);
        let sig_eff = if sig.is_finite() {
            f64::from(sig.max(self.rms_min_scale))
        } else {
            f64::from(self.rms_min_scale)
        };
        let is_active = |pos: usize| -> bool {
            view.site_weights.get(pos).copied().unwrap_or(0.0) > 0.0
                && view
                    .active_mask
                    .is_none_or(|m| m.get(pos).copied().unwrap_or(false))
        };
        if let &[(pos, aa)] = dedup {
            if !is_active(pos) {
                return None;
            }
            let v = f64::from(s_tilde[pos][usize::from(aa)]) * sig_eff;
            return Some((v, v));
        }
        let active: Vec<(usize, u8)> = dedup
            .iter()
            .copied()
            .filter(|&(pos, _)| is_active(pos))
            .collect();
        if active.is_empty() {
            return None;
        }
        let indep_nats: f64 = active
            .iter()
            .map(|&(pos, aa)| f64::from(s_tilde[pos][usize::from(aa)]) * sig_eff)
            .sum();
        let epi_nats = if active.len() >= 2
            && let Some(t) = view.tower
        {
            tower_multi_mutant_epistasis_f64(
                t,
                1.0,
                1.0,
                |pos| clean_nonneg_weight(view.pillar_nn_scale, pos, 1.0_f32),
                wt_aa_u8,
                &active,
            )
        } else {
            0.0
        };
        Some((indep_nats, indep_nats + epi_nats))
    }

    /// Evaluates single- or uncapped multi-mutant substitutions with full wire-unit decomposition
    /// (`delta_e_indep_bits`, `delta_e_epistatic_bits`, `delta_e_total_bits`, `evo_indep_bits`,
    /// `evo_total_bits`, and `struct3d_total_nats`; `INV-VEP-CALIBRATION-UNITS-1`,
    /// `INV-W1-POTTS-STATE-1`).
    #[must_use]
    pub fn score_substitutions_decomposed(
        &self,
        wt_aa_u8: &[u8],
        mutations: &[(usize, u8)],
    ) -> Pvvep07DecomposedVariantScore {
        self.score_substitutions_decomposed_with_masks(wt_aa_u8, mutations, None, None)
    }

    fn site_masked_indep_rms(
        &self,
        pos: usize,
        aa: usize,
        s3d_active: bool,
        evo_active: bool,
    ) -> f64 {
        let a = self.alpha_3d.get(pos).copied().unwrap_or(0.0);
        let b = self.beta_evo.get(pos).copied().unwrap_or(0.0);
        let s3d_masked_out = self.s_3d_tilde.is_some() && a > 0.0 && !s3d_active;
        let evo_masked_out = self.s_msa_tilde.is_some() && b > 0.0 && !evo_active;
        if !s3d_masked_out && !evo_masked_out {
            return f64::from(self.fused_single_de[pos][aa]);
        }
        let mut v = 0.0_f64;
        if s3d_active && let Some(s3) = self.s_3d_tilde.as_deref() {
            v += f64::from(a) * f64::from(s3[pos][aa]);
        }
        if evo_active && let Some(se) = self.s_msa_tilde.as_deref() {
            v += f64::from(b) * f64::from(se[pos][aa]);
        }
        v
    }

    fn masked_fused_epi_rms(
        &self,
        wt_aa_u8: &[u8],
        dedup: &[(usize, u8)],
        struct3d_active_mask: Option<&[bool]>,
        msa_active_mask: Option<&[bool]>,
    ) -> f64 {
        let mut epi_rms = 0.0_f64;
        if dedup.len() < 2 {
            return epi_rms;
        }
        if let (Some(s3d), Some(sig)) = (&self.struct3d, self.sigma_3d) {
            let active_3d: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| {
                    self.s_3d_tilde.is_some()
                        && self.alpha_3d.get(p).copied().unwrap_or(0.0) > 0.0
                        && struct3d_active_mask.is_none_or(|m| m.get(p).copied().unwrap_or(false))
                })
                .collect();
            if active_3d.len() >= 2 {
                epi_rms += tower_multi_mutant_epistasis_f64(
                    s3d,
                    sig,
                    self.rms_min_scale,
                    |pos| {
                        clean_nonneg_weight(&self.alpha_3d, pos, 0.0_f32)
                            * clean_nonneg_weight(&self.pillar_3d_nn_scale, pos, 1.0_f32)
                    },
                    wt_aa_u8,
                    &active_3d,
                );
            }
        }
        if let (Some(evo), Some(sig)) = (&self.evo, self.sigma_evo) {
            let active_evo: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| {
                    self.s_msa_tilde.is_some()
                        && self.beta_evo.get(p).copied().unwrap_or(0.0) > 0.0
                        && msa_active_mask.is_none_or(|m| m.get(p).copied().unwrap_or(false))
                })
                .collect();
            if active_evo.len() >= 2 {
                epi_rms += tower_multi_mutant_epistasis_f64(
                    evo,
                    sig,
                    self.rms_min_scale,
                    |pos| {
                        clean_nonneg_weight(&self.beta_evo, pos, 0.0_f32)
                            * clean_nonneg_weight(&self.pillar_evo_nn_scale, pos, 1.0_f32)
                    },
                    wt_aa_u8,
                    &active_evo,
                );
            }
        }
        epi_rms
    }

    /// Evaluates single- or uncapped multi-mutant substitutions with per-tower active-site masking
    /// (`alpha_3d > 0.0` with optional `struct3d_active_mask` for `Struct3dTowerV3`, and
    /// `beta_evo > 0.0` with optional `msa_active_mask` for `EvoTowerV4`) so unmodeled 3D gaps
    /// and MSA-uncovered overhangs never leak fabricated tower or fused logits
    /// (`INV-VEP-CALIBRATION-UNITS-1`, `INV-SCI-EXTERNAL-ORACLE-1`, `INV-W1-POTTS-STATE-1`).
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
                evo_indep_bits: self.s_msa_tilde.as_ref().map(|_| 0.0),
                evo_total_bits: self.s_msa_tilde.as_ref().map(|_| 0.0),
                struct3d_total_nats: self.s_3d_tilde.as_ref().map(|_| 0.0),
                ..Pvvep07DecomposedVariantScore::default()
            };
        }
        let is_3d_active = |pos: usize| -> bool {
            self.s_3d_tilde.is_some()
                && self.alpha_3d.get(pos).copied().unwrap_or(0.0) > 0.0
                && struct3d_active_mask.is_none_or(|m| m.get(pos).copied().unwrap_or(false))
        };
        let is_evo_active = |pos: usize| -> bool {
            self.s_msa_tilde.is_some()
                && self.beta_evo.get(pos).copied().unwrap_or(0.0) > 0.0
                && msa_active_mask.is_none_or(|m| m.get(pos).copied().unwrap_or(false))
        };
        let scale_bits = self.scale_bits();
        let indep_rms: f64 = dedup
            .iter()
            .map(|&(pos, aa)| {
                self.site_masked_indep_rms(
                    pos,
                    usize::from(aa),
                    is_3d_active(pos),
                    is_evo_active(pos),
                )
            })
            .sum();
        let epi_rms =
            self.masked_fused_epi_rms(wt_aa_u8, &dedup, struct3d_active_mask, msa_active_mask);
        let delta_e_indep_bits = indep_rms * scale_bits;
        let delta_e_epistatic_bits = epi_rms * scale_bits;
        let (evo_indep_bits, evo_total_bits) = self
            .tower_unscaled_nats_decomp(
                TowerDecompView {
                    tilde: self.s_msa_tilde.as_deref(),
                    tower: self.evo.as_ref(),
                    sigma: self.sigma_evo,
                    site_weights: &self.beta_evo,
                    pillar_nn_scale: &self.pillar_evo_nn_scale,
                    active_mask: msa_active_mask,
                },
                wt_aa_u8,
                &dedup,
            )
            .map_or((None, None), |(indep, tot)| {
                (
                    Some(indep * core::f64::consts::LOG2_E),
                    Some(tot * core::f64::consts::LOG2_E),
                )
            });
        let struct3d_total_nats = self
            .tower_unscaled_nats_decomp(
                TowerDecompView {
                    tilde: self.s_3d_tilde.as_deref(),
                    tower: self.struct3d.as_ref(),
                    sigma: self.sigma_3d,
                    site_weights: &self.alpha_3d,
                    pillar_nn_scale: &self.pillar_3d_nn_scale,
                    active_mask: struct3d_active_mask,
                },
                wt_aa_u8,
                &dedup,
            )
            .map(|(_, tot)| tot);

        Pvvep07DecomposedVariantScore {
            delta_e_indep_bits,
            delta_e_epistatic_bits,
            delta_e_total_bits: delta_e_indep_bits + delta_e_epistatic_bits,
            evo_indep_bits,
            evo_total_bits,
            struct3d_total_nats,
        }
    }

    /// Materializes per-residue raw nat-scale `Struct3dTowerV3` `[L, 20]` ΔΔG matrix
    /// (`s_3d_tilde[i][a] * sigma_3d`, exact nats) for `ProssVepGuidance` and 3D indel info
    /// (`INV-VEP-CALIBRATION-UNITS-1`), zeroing unmodeled/IDR-gated (`alpha_3d[i] <= 0.0`) rows.
    #[must_use]
    pub fn struct3d_single_de_nats(&self) -> Option<Vec<[f32; NUM_AA_CHANNELS]>> {
        self.struct3d_single_de_nats_with_mask(None)
    }

    /// Mask-aware variant of [`Self::struct3d_single_de_nats`] that additionally zeroes rows where
    /// `struct3d_active_mask[i] == false` (covering single-tower `Pvvep3dOnly` unmodeled 3D gaps).
    #[must_use]
    pub fn struct3d_single_de_nats_with_mask(
        &self,
        struct3d_active_mask: Option<&[bool]>,
    ) -> Option<Vec<[f32; NUM_AA_CHANNELS]>> {
        let s3 = self.s_3d_tilde.as_ref()?;
        let sig = self.sigma_3d?.max(self.rms_min_scale);
        let mut out = vec![[0.0_f32; NUM_AA_CHANNELS]; self.seq_len];
        for (i, (dst, src)) in out.iter_mut().zip(s3.iter()).enumerate() {
            if self.alpha_3d.get(i).copied().unwrap_or(0.0) <= 0.0
                || struct3d_active_mask.is_some_and(|m| !m.get(i).copied().unwrap_or(false))
            {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = src[a] * sig;
            }
        }
        Some(out)
    }
}

/// Computes exact canonical row-centered weighted RMS scale and variance indicator
/// `(sigma, has_nonzero_var)` (`INV-V50-FUSION-3`):
/// - Skips any row containing non-finite entries from BOTH weighted and unweighted denominators
///   (matching `export_pvvep.py::numpy_pvvep07_row_centered_rms` bit-for-bit).
/// - `z_c(i, a) = x(i, a) - mean_b x(i, b)`, `sigma = max(sqrt(weighted_mean(z_c^2) + rms_eps), rms_min_scale)`.
/// - `has_nonzero_var = (mean_sq > 0.0) && (sigma > rms_min_scale)`.
///
/// Falls back cleanly to unweighted mean across finite rows if `site_weights` is `None` or sums to `0.0`.
#[must_use]
pub fn compute_row_centered_weighted_rms_scale_with_var(
    mat: &[[f32; NUM_AA_CHANNELS]],
    rms_eps: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
) -> (f32, bool) {
    if mat.is_empty() {
        return (rms_min_scale, false);
    }
    let inv_20 = 1.0_f64 / 20.0_f64;
    let mut valid_rows = 0usize;
    let mut u_sq_total = 0.0_f64;
    let mut w_sq_total = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for (i, row) in mat.iter().enumerate() {
        if !row.iter().all(|v| v.is_finite()) {
            continue;
        }
        valid_rows += 1;
        let mut sum_a = 0.0_f64;
        for &v in row {
            sum_a += f64::from(v);
        }
        let mean_a = sum_a * inv_20;
        let mut site_sq = 0.0_f64;
        for &v in row {
            let d = f64::from(v) - mean_a;
            site_sq += d * d;
        }
        let site_mean_sq = site_sq * inv_20;
        u_sq_total += site_mean_sq;
        if let Some(sw) = site_weights {
            let raw_w = sw.get(i).copied().unwrap_or(0.0_f32);
            let w = if raw_w.is_finite() {
                f64::from(raw_w.max(0.0_f32))
            } else {
                0.0_f64
            };
            w_sum += w;
            w_sq_total += site_mean_sq * w;
        }
    }
    if valid_rows == 0 {
        return (rms_min_scale, false);
    }
    let mean_sq = if site_weights.is_some() && w_sum > 0.0_f64 {
        w_sq_total / w_sum
    } else {
        u_sq_total / (valid_rows as f64)
    };
    let min_scale_f64 = f64::from(rms_min_scale);
    let sigma_f64 = (mean_sq + f64::from(rms_eps)).sqrt().max(min_scale_f64);
    let has_nonzero_var = (mean_sq > 0.0_f64) && (sigma_f64 > min_scale_f64);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Positive finite RMS scale intentionally returned in f32 matching export_pvvep.py"
    )]
    (sigma_f64 as f32, has_nonzero_var)
}

/// Computes exact canonical row-centered weighted RMS scale (`INV-V50-FUSION-3`):
/// `z_c(i, a) = x(i, a) - mean_b x(i, b)`, `sigma = max(sqrt(weighted_mean(z_c^2) + rms_eps), rms_min_scale)`.
///
/// Falls back cleanly to unweighted mean across finite rows if `site_weights` is `None` or sums to `0.0`.
#[must_use]
pub fn compute_row_centered_weighted_rms_scale(
    mat: &[[f32; NUM_AA_CHANNELS]],
    rms_eps: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
) -> f32 {
    compute_row_centered_weighted_rms_scale_with_var(mat, rms_eps, rms_min_scale, site_weights).0
}

/// Computes exact per-protein WT-free centered conditional-logit RMS scale matching
/// `export_pvvep.py::numpy_pvvep07_tower_rms_scale`.
#[must_use]
pub fn compute_pvvep07_tower_rms_scale(
    tower: &Pvvep07TowerOutput,
    wt_aa_u8: &[u8],
    rms_eps: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
) -> f32 {
    if tower.seq_len == 0 {
        return rms_min_scale;
    }
    let cond = compute_pvvep07_tower_cond_logits(tower, wt_aa_u8);
    compute_row_centered_weighted_rms_scale(&cond, rms_eps, rms_min_scale, site_weights)
}

/// Parameter-free depth gate `g_p = neff / (neff + k)` with exact `g(0) == 0.0`.
#[inline]
#[must_use]
pub fn compute_v5_neff_gate(n_eff_full: f32, has_msa: bool, neff_ramp_k: f32) -> f32 {
    if !has_msa || !n_eff_full.is_finite() || n_eff_full <= 0.0_f32 {
        return 0.0_f32;
    }
    let neff = f64::from(n_eff_full);
    let k = f64::from(neff_ramp_k);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "neff / (neff + k) is strictly in (0, 1] and fits losslessly in f32"
    )]
    {
        (neff / (neff + k)) as f32
    }
}

/// Computes strictly WT-free per-residue 5-shell conservation
/// `shell_cons[i] = clamp(1.0 - H(p_bar_i) / ln(20), 0.0, 1.0)` matching
/// `constants.py::compute_evo_v4_shell_conservation_from_node_feat_numpy` bit-for-bit.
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

pub(super) fn compute_s3d_c3d_site_weights(
    seq_len: usize,
    input: &Pvvep07ProteinInput<'_>,
    fusion_afdb_pack_k: f32,
) -> (Vec<f32>, Vec<bool>) {
    let Some(s3d) = input.struct_3d else {
        return (vec![0.0_f32; seq_len], vec![false; seq_len]);
    };
    let mut valid = vec![false; seq_len];
    let mut ca = vec![[0.0_f32; 3]; seq_len];
    for i in 0..seq_len {
        let cm = s3d.coord_mask.get(i).copied().unwrap_or(false)
            && s3d.coord_n_ca_c_o.len() >= (i + 1) * 12
            && s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12]
                .iter()
                .all(|v| v.is_finite());
        if cm {
            valid[i] = true;
            let b = i * 12;
            ca[i] = [
                s3d.coord_n_ca_c_o[b + 3],
                s3d.coord_n_ca_c_o[b + 4],
                s3d.coord_n_ca_c_o[b + 5],
            ];
        }
    }

    let use_pack_gate = s3d.modality == PvvepStructureModality::AlphaFold
        && fusion_afdb_pack_k.is_finite()
        && fusion_afdb_pack_k > 0.0_f32;
    let mut non_local_contacts = if use_pack_gate {
        vec![0u32; seq_len]
    } else {
        Vec::new()
    };
    if use_pack_gate {
        for i in 0..seq_len {
            if !valid[i] {
                continue;
            }
            let ca_i = ca[i];
            let j_start = i.saturating_add(AFDB_PACK_MIN_SEQ_SEP);
            for j in j_start..seq_len {
                if valid[j] && dist_sq3(ca_i, ca[j]) <= AFDB_PACK_CUTOFF_SQ_A2 {
                    non_local_contacts[i] += 1;
                    non_local_contacts[j] += 1;
                }
            }
        }
    }

    let k_pack = f64::from(fusion_afdb_pack_k);
    let mut c_3d = Vec::with_capacity(seq_len);
    for (i, &is_valid) in valid.iter().enumerate() {
        let w = if is_valid {
            match s3d.modality {
                PvvepStructureModality::Experimental => 1.0_f32,
                PvvepStructureModality::AlphaFold => {
                    let plddt_w = s3d
                        .plddt
                        .and_then(|p_slice| p_slice.get(i).copied())
                        .map_or(1.0_f32, |raw_p| {
                            (nan_to_num(raw_p, 0.0, 100.0, 0.0) / 100.0_f32).clamp(0.0, 1.0)
                        });
                    if use_pack_gate {
                        let n_nl = f64::from(non_local_contacts[i]);
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "Packing factor n_nl / (n_nl + k_pack) is strictly in [0, 1] and fits losslessly in f32"
                        )]
                        let pack_factor = (n_nl / (n_nl + k_pack)) as f32;
                        plddt_w * pack_factor
                    } else {
                        plddt_w
                    }
                }
                PvvepStructureModality::None => 0.0_f32,
            }
        } else {
            0.0_f32
        };
        c_3d.push(w);
    }
    (c_3d, valid)
}

/// Computes `PVVEP07` 5-shell `C3dGatedAdditiveCons` per-residue fusion weights `(alpha_3d, beta_evo)`
/// with NaN-safe MSA information-content gating (`fusion_msa_ic_floor`) and AF2 IDR dual-zero guard
/// (`INV-V50-FUSION-3`).
#[must_use]
pub fn compute_v5_c3d_gated_additive_cons_weights(
    seq_len: usize,
    c_3d: &[f32],
    shell_cons: &[f32],
    has_msa_col: Option<&[bool]>,
    n_eff_full: f32,
    has_msa: bool,
    fusion_cfg: Pvvep07FusionConfig,
) -> (Vec<f32>, Vec<f32>) {
    let mut valid_cnt = 0usize;
    let mut cons_sum = 0.0_f64;
    for i in 0..seq_len {
        let is_valid = has_msa_col.map_or(has_msa, |m| m.get(i).copied().unwrap_or(false));
        if is_valid {
            let raw = shell_cons.get(i).copied().unwrap_or(0.0_f32);
            let clean = nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32);
            cons_sum += f64::from(clean);
            valid_cnt += 1;
        }
    }
    let mean_shell_cons = if valid_cnt > 0 {
        (cons_sum / (valid_cnt as f64)).clamp(0.0, 1.0)
    } else {
        0.0_f64
    };
    let ic_floor = if fusion_cfg.fusion_msa_ic_floor.is_finite() {
        f64::from(fusion_cfg.fusion_msa_ic_floor).clamp(0.0, 1.0)
    } else {
        1.0_f64
    };
    let ic_factor = mean_shell_cons.max(ic_floor).clamp(0.0, 1.0);
    let g_p = compute_v5_neff_gate(n_eff_full, has_msa, fusion_cfg.neff_ramp_k);
    let w_eff = if fusion_cfg.fusion_weight.is_finite() && fusion_cfg.fusion_weight > 0.0_f32 {
        f64::from(fusion_cfg.fusion_weight) * f64::from(g_p) * ic_factor
    } else {
        0.0_f64
    };

    if w_eff <= 0.0_f64 {
        let has_pos_c3d = (0..seq_len).any(|i| {
            c_3d.get(i)
                .copied()
                .is_some_and(|v| v.is_finite() && v > 0.0_f32)
        });
        let alpha_3d = if has_pos_c3d {
            (0..seq_len)
                .map(|i| {
                    c_3d.get(i).copied().map_or(0.0_f32, |raw| {
                        nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32)
                    })
                })
                .collect()
        } else {
            vec![1.0_f32; seq_len]
        };
        return (alpha_3d, vec![0.0_f32; seq_len]);
    }

    let denom_f64 = 1.0_f64 + w_eff;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "denom = 1 + w_eff and beta_base in (0, 1) intentionally stored in f32"
    )]
    let denom = denom_f64 as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "beta_base = w_eff / denom in (0, 1) intentionally stored in f32"
    )]
    let beta_base = (w_eff / denom_f64) as f32;
    let lam = if fusion_cfg.fusion_cons_lambda.is_finite() {
        fusion_cfg.fusion_cons_lambda.clamp(0.0_f32, 1.0_f32)
    } else {
        0.0_f32
    };
    let one_minus_lam = 1.0_f32 - lam;

    let mut alpha_3d = Vec::with_capacity(seq_len);
    let mut beta_evo = Vec::with_capacity(seq_len);
    for i in 0..seq_len {
        let c = c_3d.get(i).copied().map_or(0.0_f32, |raw| {
            nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32)
        });
        alpha_3d.push(c / denom);
        let cons = shell_cons.get(i).copied().map_or(0.0_f32, |raw| {
            nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32)
        });
        let mut b_i = beta_base * lam.mul_add(cons, one_minus_lam);
        let site_has_msa = has_msa_col.map_or(has_msa, |m| m.get(i).copied().unwrap_or(false));
        if has_msa && c == 0.0_f32 && site_has_msa && b_i <= 0.0_f32 {
            b_i = beta_base * 1.0e-3_f32;
        }
        beta_evo.push(b_i);
    }
    (alpha_3d, beta_evo)
}

fn sanitize_phys_ddg_matrix(
    seq_len: usize,
    coord_valid: &[bool],
    phys_f16: &[u16],
) -> Option<(Vec<[f32; NUM_AA_CHANNELS]>, Vec<bool>)> {
    let mut phys_mat = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    let mut site_has_phys = vec![false; seq_len];
    let mut any_phys = false;
    for i in 0..seq_len {
        if !coord_valid.get(i).copied().unwrap_or(false) {
            continue;
        }
        let base = i * NUM_AA_CHANNELS;
        let mut row_nz = false;
        for a in 0..NUM_AA_CHANNELS {
            let v = f16_bits_to_f32(phys_f16[base + a]);
            if v.is_finite() {
                phys_mat[i][a] = v;
                if v != 0.0_f32 {
                    row_nz = true;
                }
            }
        }
        if row_nz {
            site_has_phys[i] = true;
            any_phys = true;
        }
    }
    any_phys.then_some((phys_mat, site_has_phys))
}

fn renorm_pillar_and_nn_scale(
    u_mat: &mut [[f32; NUM_AA_CHANNELS]],
    site_weights: &[f32],
    a_analytical: &[f32],
    fusion_cfg: Pvvep07FusionConfig,
) -> Option<Vec<f32>> {
    let (sigma_u, has_var) = compute_row_centered_weighted_rms_scale_with_var(
        u_mat,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        Some(site_weights),
    );
    if !has_var {
        return None;
    }
    let inv_u = sigma_u.max(fusion_cfg.rms_min_scale).recip();
    for row in u_mat.iter_mut() {
        for v in row.iter_mut() {
            *v *= inv_u;
        }
    }
    Some(
        a_analytical
            .iter()
            .map(|&a| {
                let s = (1.0_f32 - a) * inv_u;
                if s.is_finite() {
                    s.max(0.0_f32)
                } else {
                    0.0_f32
                }
            })
            .collect(),
    )
}

fn build_unified_3d_pillar(
    cond_3d: &[[f32; NUM_AA_CHANNELS]],
    sigma_3d: f32,
    wt_aa_u8: &[u8],
    c_3d: &[f32],
    coord_valid: &[bool],
    input: &Pvvep07ProteinInput<'_>,
    fusion_cfg: Pvvep07FusionConfig,
) -> (Vec<[f32; NUM_AA_CHANNELS]>, Vec<f32>) {
    let seq_len = cond_3d.len();
    let de_3d = single_delta_e_from_cond_logits(cond_3d, wt_aa_u8);
    let inv_s3d = sigma_3d.max(fusion_cfg.rms_min_scale).recip();
    let mut s_3d_nn = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    for i in 0..seq_len {
        for a in 0..NUM_AA_CHANNELS {
            s_3d_nn[i][a] = de_3d[i][a] * inv_s3d;
        }
    }
    let unit_nn_scale = vec![1.0_f32; seq_len];

    let alpha_phys = if fusion_cfg.fusion_phys_ddg_alpha.is_finite() {
        fusion_cfg.fusion_phys_ddg_alpha.clamp(0.0_f32, 1.0_f32)
    } else {
        0.0_f32
    };
    let Some(phys_f16) = input
        .struct_3d_extra
        .and_then(|e| e.phys_ddg_f16)
        .filter(|s| alpha_phys > 0.0_f32 && s.len() == seq_len * NUM_AA_CHANNELS)
    else {
        return (s_3d_nn, unit_nn_scale);
    };
    let Some((phys_mat, site_has_phys)) = sanitize_phys_ddg_matrix(seq_len, coord_valid, phys_f16)
    else {
        return (s_3d_nn, unit_nn_scale);
    };

    let mut phys_weights: Vec<f32> = (0..seq_len)
        .map(|i| if site_has_phys[i] { c_3d[i] } else { 0.0_f32 })
        .collect();
    if phys_weights.iter().all(|&w| w <= 0.0_f32) {
        for (dst, &active) in phys_weights.iter_mut().zip(&site_has_phys) {
            *dst = if active { 1.0_f32 } else { 0.0_f32 };
        }
    }
    let (sigma_phys, has_phys_var) = compute_row_centered_weighted_rms_scale_with_var(
        &phys_mat,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        Some(&phys_weights),
    );
    if !has_phys_var {
        return (s_3d_nn, unit_nn_scale);
    }

    let inv_sphys = sigma_phys.max(fusion_cfg.rms_min_scale).recip();
    let mut u_3d = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    let mut a_phys_sites = vec![0.0_f32; seq_len];
    for i in 0..seq_len {
        if site_has_phys[i] {
            a_phys_sites[i] = alpha_phys;
            let one_minus_a = 1.0_f32 - alpha_phys;
            for a in 0..NUM_AA_CHANNELS {
                u_3d[i][a] =
                    one_minus_a.mul_add(s_3d_nn[i][a], alpha_phys * (phys_mat[i][a] * inv_sphys));
            }
        } else {
            u_3d[i] = s_3d_nn[i];
        }
    }
    let Some(pillar_3d_nn_scale) =
        renorm_pillar_and_nn_scale(&mut u_3d, c_3d, &a_phys_sites, fusion_cfg)
    else {
        return (s_3d_nn, unit_nn_scale);
    };
    (u_3d, pillar_3d_nn_scale)
}

fn sanitize_prod_gemme_matrix(
    seq_len: usize,
    msa: &Pvvep07EvoMsaInput<'_>,
) -> Option<(Vec<[f32; NUM_AA_CHANNELS]>, Vec<bool>)> {
    let gemme_raw = msa.prod_gemme_delta_e.filter(|g| g.len() == seq_len)?;
    let mut gemme_mat = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    let mut site_has_gemme = vec![false; seq_len];
    let mut any_gemme = false;
    for i in 0..seq_len {
        if !msa.has_msa_col.get(i).copied().unwrap_or(false) {
            continue;
        }
        let mut row_nz = false;
        for a in 0..NUM_AA_CHANNELS {
            let v = gemme_raw[i][a];
            if v.is_finite() {
                gemme_mat[i][a] = v;
                if v != 0.0_f32 {
                    row_nz = true;
                }
            }
        }
        if row_nz {
            site_has_gemme[i] = true;
            any_gemme = true;
        }
    }
    any_gemme.then_some((gemme_mat, site_has_gemme))
}

fn build_unified_msa_pillar(
    cond_evo: &[[f32; NUM_AA_CHANNELS]],
    sigma_evo: f32,
    wt_aa_u8: &[u8],
    evo_site_weights: &[f32],
    input: &Pvvep07ProteinInput<'_>,
    fusion_cfg: Pvvep07FusionConfig,
) -> (Vec<[f32; NUM_AA_CHANNELS]>, Vec<f32>) {
    let seq_len = cond_evo.len();
    let de_evo = single_delta_e_from_cond_logits(cond_evo, wt_aa_u8);
    let inv_sevo = sigma_evo.max(fusion_cfg.rms_min_scale).recip();
    let mut s_evo = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    for i in 0..seq_len {
        for a in 0..NUM_AA_CHANNELS {
            s_evo[i][a] = de_evo[i][a] * inv_sevo;
        }
    }
    let unit_nn_scale = vec![1.0_f32; seq_len];

    let alpha_max = if fusion_cfg.fusion_gemme_alpha_max.is_finite() {
        f64::from(fusion_cfg.fusion_gemme_alpha_max).clamp(0.0, 1.0)
    } else {
        0.0_f64
    };
    let Some(msa) = input
        .evo_msa
        .filter(|m| alpha_max > 0.0_f64 && m.tier_neff.is_finite() && m.tier_neff > 0.0_f32)
    else {
        return (s_evo, unit_nn_scale);
    };
    let Some((gemme_mat, site_has_gemme)) = sanitize_prod_gemme_matrix(seq_len, &msa) else {
        return (s_evo, unit_nn_scale);
    };

    let gemme_weights: Vec<f32> = site_has_gemme
        .iter()
        .map(|&active| if active { 1.0_f32 } else { 0.0_f32 })
        .collect();
    let (sigma_gemme, has_gemme_var) = compute_row_centered_weighted_rms_scale_with_var(
        &gemme_mat,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        Some(&gemme_weights),
    );
    if !has_gemme_var {
        return (s_evo, unit_nn_scale);
    }

    let neff = f64::from(msa.tier_neff);
    let neff_mid = f64::from(fusion_cfg.fusion_gemme_neff_mid).max(1.0e-12_f64);
    let depth_factor = neff / (neff + neff_mid);
    let p_gap = if fusion_cfg.fusion_gemme_gap_power.is_finite() {
        f64::from(fusion_cfg.fusion_gemme_gap_power)
    } else {
        0.0_f64
    };
    let inv_sgemme = sigma_gemme.max(fusion_cfg.rms_min_scale).recip();

    let mut u_msa = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    let mut a_gemme_sites = vec![0.0_f32; seq_len];
    for i in 0..seq_len {
        if site_has_gemme[i] {
            let g_i = msa
                .tier_scalars
                .and_then(|sc| sc.get(i * NUM_TIER_SCALAR_CHANNELS + 2).copied())
                .filter(|v| v.is_finite())
                .map_or(0.0_f64, |v| f64::from(v.clamp(0.0_f32, 1.0_f32)));
            let gap_factor = if p_gap <= 0.0_f64 {
                1.0_f64
            } else {
                (1.0_f64 - g_i).powf(p_gap)
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a_gemme is clamped to [0.0, 1.0] before casting to f32"
            )]
            let a_gemme = (alpha_max * depth_factor * gap_factor).clamp(0.0, 1.0) as f32;
            a_gemme_sites[i] = a_gemme;
            let one_minus_a = 1.0_f32 - a_gemme;
            for a in 0..NUM_AA_CHANNELS {
                u_msa[i][a] =
                    one_minus_a.mul_add(s_evo[i][a], a_gemme * (gemme_mat[i][a] * inv_sgemme));
            }
        } else {
            u_msa[i] = s_evo[i];
        }
    }

    let Some(pillar_evo_nn_scale) =
        renorm_pillar_and_nn_scale(&mut u_msa, evo_site_weights, &a_gemme_sites, fusion_cfg)
    else {
        return (s_evo, unit_nn_scale);
    };
    (u_msa, pillar_evo_nn_scale)
}

fn resolve_fused_seq_len(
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
            "at least one of Struct3dTowerV3 or EvoTowerV4",
        )),
    }
}

fn combine_unified_pillars(
    seq_len: usize,
    s_3d_tilde: Option<&[[f32; NUM_AA_CHANNELS]]>,
    s_msa_tilde: Option<&[[f32; NUM_AA_CHANNELS]]>,
    alpha_3d: &[f32],
    beta_evo: &[f32],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let mut fused_single_de = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    if let Some(s3) = s_3d_tilde {
        for i in 0..seq_len {
            let a_w = alpha_3d[i];
            if a_w == 0.0_f32 {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                fused_single_de[i][a] = a_w.mul_add(s3[i][a], fused_single_de[i][a]);
            }
        }
    }
    if let Some(sm) = s_msa_tilde {
        for i in 0..seq_len {
            let b_w = beta_evo[i];
            if b_w == 0.0_f32 {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                fused_single_de[i][a] = b_w.mul_add(sm[i][a], fused_single_de[i][a]);
            }
        }
    }
    fused_single_de
}

fn resolve_tower_fusion_weights(
    seq_len: usize,
    has_struct3d: bool,
    has_evo: bool,
    c_3d: &[f32],
    input: &Pvvep07ProteinInput<'_>,
    fusion_cfg: Pvvep07FusionConfig,
) -> (Vec<f32>, Vec<f32>) {
    match (has_struct3d, has_evo) {
        (true, false) => (vec![1.0_f32; seq_len], vec![0.0_f32; seq_len]),
        (false, true) => (vec![0.0_f32; seq_len], vec![1.0_f32; seq_len]),
        (true, true) => {
            let (has_msa, n_eff_full, has_msa_col) =
                input.evo_msa.map_or((false, 0.0_f32, None), |m| {
                    let has_any_msa = m.tier_neff.is_finite()
                        && m.tier_neff > 0.0_f32
                        && m.has_msa_col.iter().any(|&v| v);
                    (has_any_msa, m.tier_neff, Some(m.has_msa_col))
                });
            let shell_cons = compute_v5_shell_conservation(seq_len, input.evo_msa.as_ref());
            compute_v5_c3d_gated_additive_cons_weights(
                seq_len,
                c_3d,
                &shell_cons,
                has_msa_col,
                n_eff_full,
                has_msa,
                fusion_cfg,
            )
        }
        (false, false) => unreachable!(),
    }
}

/// Fuses optional `Struct3dTowerV3` (+ analytical `Phys ΔΔG`) and `EvoTowerV4` (+ analytical
/// `prod_gemme`) outputs via canonical row-centered unit-RMS 3-pillar fusion, persisting exact
/// per-pillar neural attenuation slabs `(pillar_3d_nn_scale, pillar_evo_nn_scale)` and NaN-safe
/// AF2 packing + MSA IC gating (`INV-V50-FUSION-3`, `INV-W1-POTTS-STATE-1`).
pub fn fuse_pvvep07_towers(
    struct3d: Option<Pvvep07TowerOutput>,
    evo: Option<Pvvep07TowerOutput>,
    wt_aa_u8: &[u8],
    input: &Pvvep07ProteinInput<'_>,
    fusion_cfg: Pvvep07FusionConfig,
) -> Result<Pvvep07FusedOutput, PvvepError> {
    let seq_len = resolve_fused_seq_len(struct3d.as_ref(), evo.as_ref())?;
    let (c_3d, coord_valid) =
        compute_s3d_c3d_site_weights(seq_len, input, fusion_cfg.fusion_afdb_pack_k);
    let evo_site_weights: Vec<f32> = input.evo_msa.map_or_else(
        || vec![0.0_f32; seq_len],
        |m| {
            (0..seq_len)
                .map(|i| f32::from(u8::from(m.has_msa_col.get(i).copied().unwrap_or(false))))
                .collect()
        },
    );

    let struct3d_cond_logits = struct3d
        .as_ref()
        .map(|s| compute_pvvep07_tower_cond_logits(s, wt_aa_u8));
    let evo_cond_logits = evo
        .as_ref()
        .map(|e| compute_pvvep07_tower_cond_logits(e, wt_aa_u8));

    let sigma_3d = struct3d_cond_logits.as_deref().map(|cond| {
        compute_row_centered_weighted_rms_scale(
            cond,
            fusion_cfg.rms_eps,
            fusion_cfg.rms_min_scale,
            Some(&c_3d),
        )
    });
    let sigma_evo = evo_cond_logits.as_deref().map(|cond| {
        compute_row_centered_weighted_rms_scale(
            cond,
            fusion_cfg.rms_eps,
            fusion_cfg.rms_min_scale,
            Some(&evo_site_weights),
        )
    });

    let (alpha_3d, beta_evo) = resolve_tower_fusion_weights(
        seq_len,
        struct3d.is_some(),
        evo.is_some(),
        &c_3d,
        input,
        fusion_cfg,
    );

    let (s_3d_tilde, pillar_3d_nn_scale) =
        struct3d_cond_logits.as_deref().zip(sigma_3d).map_or_else(
            || (None, vec![0.0_f32; seq_len]),
            |(cond, sig)| {
                let (tilde, scale) = build_unified_3d_pillar(
                    cond,
                    sig,
                    wt_aa_u8,
                    &c_3d,
                    &coord_valid,
                    input,
                    fusion_cfg,
                );
                (Some(tilde), scale)
            },
        );
    let (s_msa_tilde, pillar_evo_nn_scale) = evo_cond_logits.as_deref().zip(sigma_evo).map_or_else(
        || (None, vec![0.0_f32; seq_len]),
        |(cond, sig)| {
            let (tilde, scale) =
                build_unified_msa_pillar(cond, sig, wt_aa_u8, &evo_site_weights, input, fusion_cfg);
            (Some(tilde), scale)
        },
    );
    let fused_single_de = combine_unified_pillars(
        seq_len,
        s_3d_tilde.as_deref(),
        s_msa_tilde.as_deref(),
        &alpha_3d,
        &beta_evo,
    );

    Ok(Pvvep07FusedOutput {
        seq_len,
        rms_min_scale: fusion_cfg.rms_min_scale,
        indel_reg_policy: fusion_cfg.indel_reg_policy,
        default_indel_mode: fusion_cfg.default_indel_mode,
        fusion_indel_phys3d_alpha: fusion_cfg.fusion_indel_phys3d_alpha,
        s3d_potts_temp: fusion_cfg.s3d_potts_temp,
        evo_potts_temp: fusion_cfg.evo_potts_temp,
        struct3d,
        evo,
        sigma_3d,
        sigma_evo,
        alpha_3d,
        beta_evo,
        pillar_3d_nn_scale,
        pillar_evo_nn_scale,
        s_3d_tilde,
        s_msa_tilde,
        fused_single_de,
        cached_wt_aa: wt_aa_u8.to_vec(),
        struct3d_cond_logits,
        evo_cond_logits,
    })
}

fn single_delta_e_from_cond_logits(
    cond: &[[f32; NUM_AA_CHANNELS]],
    wt_aa_u8: &[u8],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let l = cond.len();
    let mut delta_e = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
    for (i, (de_row, c_row)) in delta_e.iter_mut().zip(cond).enumerate().take(l) {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wt_val = c_row[usize::from(wt_i)];
        for a in 0..NUM_AA_CHANNELS {
            de_row[a] = c_row[a] - wt_val;
        }
    }
    delta_e
}

/// Exact single-tower single-mutant `ΔE[i, a] = cond[i, a] - cond[i, wt_i]` including local
/// `J_ij` AND Global Rank-8 Hopfield mode (`delta_e[i, wt_i] == 0.0`).
#[must_use]
pub fn score_pvvep07_tower_single_delta_e(
    tower: &Pvvep07TowerOutput,
    wt_aa_u8: &[u8],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let cond = compute_pvvep07_tower_cond_logits(tower, wt_aa_u8);
    single_delta_e_from_cond_logits(&cond, wt_aa_u8)
}

/// Returns a zero-copy borrow of the precomputed hierarchical 3-pillar fused single-mutant score
/// matrix `[L, 20]` (`INV-V50-FUSION-3`).
#[inline]
#[must_use]
pub fn score_pvvep07_single_mutant(fused: &Pvvep07FusedOutput) -> &[[f32; NUM_AA_CHANNELS]] {
    &fused.fused_single_de
}

fn tower_multi_mutant_epistasis_f64(
    tower: &Pvvep07TowerOutput,
    sigma: f32,
    rms_min_scale: f32,
    weight_at: impl Fn(usize) -> f64,
    wt_aa_u8: &[u8],
    dedup: &[(usize, u8)],
) -> f64 {
    let k = tower.k_neighbors;
    let sig_eff = if sigma.is_finite() {
        sigma.max(rms_min_scale)
    } else {
        rms_min_scale
    };
    if !sig_eff.is_finite() || sig_eff <= 0.0_f32 {
        return 0.0_f64;
    }
    let inv_sigma = 1.0_f64 / f64::from(sig_eff);
    let mut epistasis = 0.0_f64;

    // Local Potts pairwise epistasis (symmetric midpoint weight w_ij = 0.5*(w_i + w_j))
    for &(pos_i, m_i_u8) in dedup {
        let w_i_u8 = wt_aa_u8.get(pos_i).copied().unwrap_or(20);
        if usize::from(w_i_u8) >= NUM_AA_CHANNELS {
            continue;
        }
        let w_i = usize::from(w_i_u8);
        let m_i = usize::from(m_i_u8);
        let alpha_i = weight_at(pos_i);
        let row_e = pos_i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let pos_j = tower.graph.nbr_idx[row_e + s] as usize;
            let Some(&(_, m_j_u8)) = dedup.iter().find(|&&(p, _)| p == pos_j) else {
                continue;
            };
            let w_j_u8 = wt_aa_u8.get(pos_j).copied().unwrap_or(20);
            if usize::from(w_j_u8) >= NUM_AA_CHANNELS {
                continue;
            }
            let w_j = usize::from(w_j_u8);
            let m_j = usize::from(m_j_u8);
            let w_ij = f64::midpoint(alpha_i, weight_at(pos_j));
            if w_ij == 0.0_f64 {
                continue;
            }
            let j_base = (row_e + s) * 400;
            let d_ep = f64::from(tower.j_ij[j_base + m_i * 20 + m_j])
                - f64::from(tower.j_ij[j_base + m_i * 20 + w_j])
                - f64::from(tower.j_ij[j_base + w_i * 20 + m_j])
                + f64::from(tower.j_ij[j_base + w_i * 20 + w_j]);
            epistasis += w_ij * (d_ep * inv_sigma);
        }
    }
    let mut total = 0.5_f64 * epistasis;

    // Exact O(|M| * R) weighted Global Hopfield pairwise epistasis:
    // sum_{p<q} 0.5*(w_p+w_q) * sum_m gamma_m * dW_p * dW_q
    // = 0.5 * sum_m gamma_m * [ (sum_p w_p dW_p)(sum_q dW_q) - sum_p w_p dW_p^2 ]
    if let Some(hop) = &tower.hopfield
        && dedup.len() >= 2
    {
        let r = hop.rank;
        let mut hop_epi = 0.0_f64;
        for m in 0..r {
            let mut dw_sum = 0.0_f64;
            let mut w_dw_sum = 0.0_f64;
            let mut w_dw_sq_sum = 0.0_f64;
            for &(pos, alt_u8) in dedup {
                let wt_u8 = wt_aa_u8.get(pos).copied().unwrap_or(20);
                if usize::from(wt_u8) >= NUM_AA_CHANNELS || usize::from(alt_u8) >= NUM_AA_CHANNELS {
                    continue;
                }
                let w_p = weight_at(pos);
                let dw = f64::from(hop.w[(pos * NUM_AA_CHANNELS + usize::from(alt_u8)) * r + m])
                    - f64::from(hop.w[(pos * NUM_AA_CHANNELS + usize::from(wt_u8)) * r + m]);
                dw_sum += dw;
                w_dw_sum += w_p * dw;
                w_dw_sq_sum += w_p * dw * dw;
            }
            hop_epi += f64::from(hop.gamma_eff[m]) * (w_dw_sum * dw_sum - w_dw_sq_sum);
        }
        total += 0.5_f64 * hop_epi * inv_sigma;
    }

    total
}

/// Exact single-tower unscaled multi-mutant `ΔE` (local `J_ij` + exact `O(|M| * R)` Global Hopfield)
/// matching `export_pvvep.py::numpy_pvvep07_multi_mutant_delta_e` bit-for-bit.
#[must_use]
pub fn score_pvvep07_tower_multi_mutant_unscaled(
    tower: &Pvvep07TowerOutput,
    wt_aa_u8: &[u8],
    mutations: &[(usize, u8)],
) -> f64 {
    if mutations.is_empty() {
        return 0.0;
    }
    let mut dedup: Vec<(usize, u8)> = Vec::with_capacity(mutations.len());
    for &(pos, aa) in mutations {
        if pos >= tower.seq_len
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
    if dedup.is_empty() {
        return 0.0;
    }
    let cond = compute_pvvep07_tower_cond_logits(tower, wt_aa_u8);
    let mut total = 0.0_f64;
    for &(pos, aa) in &dedup {
        total += f64::from(cond[pos][usize::from(aa)])
            - f64::from(cond[pos][usize::from(wt_aa_u8[pos])]);
    }
    if dedup.len() == 1 {
        return total;
    }
    total + tower_multi_mutant_epistasis_f64(tower, 1.0_f32, 1.0_f32, |_| 1.0_f64, wt_aa_u8, &dedup)
}

/// Exact fused multi-mutant Potts + Global Hopfield scorer for arbitrary `D1, D2, D3, D4, D5+`
/// edits (`INV-V50-FUSION-3`, `INV-W1-POTTS-STATE-1`): sums `fused.fused_single_de[pos][alt]`
/// plus consistently attenuated pairwise cross-terms from `J_ij^{3D}` (weighted by
/// `alpha_3d[i] * pillar_3d_nn_scale[i] / sigma_3d`) and `J_ij^{evo}` / Hopfield (weighted by
/// `beta_evo[i] * pillar_evo_nn_scale[i] / sigma_evo`), sharing one SSOT epistasis path with
/// [`Pvvep07FusedOutput::score_substitutions_decomposed`].
#[must_use]
pub fn score_pvvep07_multi_mutant(
    fused: &Pvvep07FusedOutput,
    wt_aa_u8: &[u8],
    mutations: &[(usize, u8)],
) -> f64 {
    if mutations.is_empty() {
        return 0.0;
    }
    let dedup = fused.dedup_valid_substitutions(wt_aa_u8, mutations);
    if dedup.is_empty() {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for &(pos, aa) in &dedup {
        total += f64::from(fused.fused_single_de[pos][usize::from(aa)]);
    }
    if dedup.len() == 1 {
        return total;
    }
    total + fused.masked_fused_epi_rms(wt_aa_u8, &dedup, None, None)
}
