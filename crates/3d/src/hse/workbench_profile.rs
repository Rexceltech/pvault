//! Single-Pass `CaBlockAabb`-Pruned Workbench Spatial Conservation, $8\text{ \AA}$ Gaussian
//! Biophysical Pooling, Outward-Hemisphere `SAP`, and $15\text{ \AA}$ Yukawa Debye-Hückel
//! Electrostatic Potential Engine (`pvault_3d::hse::workbench_profile`).
//!
//! Replaces both the legacy ~400-line scalar TypeScript fallback and the $O(N^2)$ main-thread
//! post-loop in `web/src/render/ribbon/spatial_conservation.ts` with a single canonical Rust
//! source of truth shared across `pvault_3d::ribbon` and `workbench-wasm`.

use super::dto::{
    HotspotQuadrant, HotspotQuadrantCounts, MAX_REPORTED_HOTSPOTS, SpatialConservationTier,
};
use super::exposure::compute_outward_sidechain_unit_vector;
use crate::nerf::{BackboneResidueAtoms, dot, sub};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use pvault_core::biophysics::{
    BLACK_MOULD_SHIFTED_HYDROPHOBICITY, KYTE_DOOLITTLE_HYDROPATHY, residue_charge_ph74,
};
use pvault_core::types::Residue;
use serde::{Deserialize, Serialize};

/// Top-ranked solvent-exposed conserved hotspot residue emitted by [`compute_workbench_spatial_profile`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkbenchHotspotItemDto {
    pub res_idx0: u16,
    pub msa_col0: Option<u16>,
    pub residue_char: char,
    pub shannon_entropy_bits: f32,
    pub contact_entropy_8a: f32,
    pub hse_up: u8,
    pub coord_8a: u8,
    pub quadrant: u8,
}

/// Complete per-residue + summary 3D spatial conservation and biophysical pooling report
/// consumed by both `pvault_3d::ribbon` (for 15-mode `1D`/`3D` coloring) and the Web Workbench HUD.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkbenchSpatialProfileReport {
    pub contact_entropy_8a: Vec<f32>,
    pub dms_delta_e_8a: Vec<f32>,
    pub sphere_kd_8a: Vec<f32>,
    pub outward_kd_8a: Vec<f32>,
    pub surface_sap_8a: Vec<f32>,
    pub surface_sap_1d: Vec<f32>,
    pub electrostatic_phi_15a: Vec<f32>,
    pub hse_up: Vec<u8>,
    pub hse_down: Vec<u8>,
    pub coord_8a: Vec<u8>,
    pub coord_10a: Vec<u8>,
    pub quadrant: Vec<u8>,
    pub quadrant_1d: Vec<u8>,
    pub morans_i_8a: Option<f32>,
    pub spatial_tier: SpatialConservationTier,
    pub mean_coord_8a: f32,
    pub mean_hse_up: f32,
    pub quadrant_counts: HotspotQuadrantCounts,
    pub top_surface_hotspots: Vec<WorkbenchHotspotItemDto>,
}

impl WorkbenchSpatialProfileReport {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            contact_entropy_8a: Vec::new(),
            dms_delta_e_8a: Vec::new(),
            sphere_kd_8a: Vec::new(),
            outward_kd_8a: Vec::new(),
            surface_sap_8a: Vec::new(),
            surface_sap_1d: Vec::new(),
            electrostatic_phi_15a: Vec::new(),
            hse_up: Vec::new(),
            hse_down: Vec::new(),
            coord_8a: Vec::new(),
            coord_10a: Vec::new(),
            quadrant: Vec::new(),
            quadrant_1d: Vec::new(),
            morans_i_8a: None,
            spatial_tier: SpatialConservationTier::InsufficientData,
            mean_coord_8a: 0.0,
            mean_hse_up: 0.0,
            quadrant_counts: HotspotQuadrantCounts {
                surface_hotspot: 0,
                buried_core: 0,
                surface_mutable: 0,
                buried_variable: 0,
            },
            top_surface_hotspots: Vec::new(),
        }
    }
}

/// Cohesive borrowed input specification for [`compute_workbench_spatial_profile`].
#[derive(Copy, Clone, Debug)]
pub struct WorkbenchSpatialProfileInput<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    pub active_residues: &'a [Residue],
    /// Per-residue Shannon entropy in bits (`0..atoms.len()`), or `None` when unaligned.
    pub shannon_entropies: Option<&'a [f32]>,
    /// Optional per-residue mask (`false` = flanking residue outside mapped MSA/domain span).
    pub mapped_mask: Option<&'a [bool]>,
    /// Optional 0-based MSA column index for each residue (`None` when unmapped).
    pub residue_to_msa_col: Option<&'a [Option<u16>]>,
    /// Optional per-residue mutational sensitivity $\Delta E$ (`PVEP` or log-odds proxy).
    pub dms_scores: Option<&'a [f32]>,
}

impl<'a> WorkbenchSpatialProfileInput<'a> {
    #[inline]
    #[must_use]
    pub const fn new(atoms: &'a [BackboneResidueAtoms], active_residues: &'a [Residue]) -> Self {
        Self {
            atoms,
            active_residues,
            shannon_entropies: None,
            mapped_mask: None,
            residue_to_msa_col: None,
            dms_scores: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_entropies(mut self, shannon_entropies: &'a [f32]) -> Self {
        self.shannon_entropies = Some(shannon_entropies);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_mapped_mask(mut self, mapped_mask: &'a [bool]) -> Self {
        self.mapped_mask = Some(mapped_mask);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_residue_to_msa_col(mut self, residue_to_msa_col: &'a [Option<u16>]) -> Self {
        self.residue_to_msa_col = Some(residue_to_msa_col);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_dms_scores(mut self, dms_scores: &'a [f32]) -> Self {
        self.dms_scores = Some(dms_scores);
        self
    }
}

struct WorkbenchPairBuffers {
    ca: Vec<[f32; 3]>,
    unit_dir: Vec<[f32; 3]>,
    raw_kd: Vec<f32>,
    raw_q: Vec<f32>,
    raw_h: Vec<f32>,
    raw_dms: Vec<f32>,
    has_h: Vec<bool>,
    phi_15a: Vec<f32>,
    hse_up: Vec<u8>,
    hse_down: Vec<u8>,
    coord_8a: Vec<u8>,
    coord_10a: Vec<u8>,
    kd_weighted_sum: Vec<f64>,
    kd_weight_sum: Vec<f64>,
    outward_kd_sum: Vec<f64>,
    outward_weight_sum: Vec<f64>,
    weighted_h_sum: Vec<f64>,
    weighted_dms_sum: Vec<f64>,
    weight_sum: Vec<f64>,
    mapped_n: usize,
    mean_h: f64,
    denom_var: f64,
    moran_w_total: f64,
    moran_num_cov: f64,
}

impl WorkbenchPairBuffers {
    fn from_input(input: &WorkbenchSpatialProfileInput<'_>) -> Self {
        let n = input.atoms.len();
        let mut ca = Vec::with_capacity(n);
        let mut unit_dir = Vec::with_capacity(n);
        let mut raw_kd = Vec::with_capacity(n);
        let mut raw_q = Vec::with_capacity(n);
        let mut raw_h = vec![0.0_f32; n];
        let mut raw_dms = vec![0.0_f32; n];
        let mut has_h = vec![false; n];
        let mut phi_15a = Vec::with_capacity(n);
        let mut kd_weighted_sum = Vec::with_capacity(n);
        let kd_weight_sum = vec![1.0_f64; n];
        let mut weighted_h_sum = vec![0.0_f64; n];
        let mut weighted_dms_sum = vec![0.0_f64; n];
        let mut weight_sum = vec![0.0_f64; n];
        let mut mapped_n = 0usize;
        let mut sum_h = 0.0_f64;

        for i in 0..n {
            ca.push(input.atoms[i].ca);
            unit_dir.push(compute_outward_sidechain_unit_vector(input.atoms, i));
            let res = input.active_residues.get(i).copied().unwrap_or(Residue::A);
            let res_idx = res.as_usize();
            let kd = if res_idx < 20 {
                KYTE_DOOLITTLE_HYDROPATHY[res_idx]
            } else {
                0.0
            };
            let q74 = residue_charge_ph74(res, i == 0, i + 1 >= n);
            raw_kd.push(kd);
            raw_q.push(q74);
            phi_15a.push(0.60 * q74);
            kd_weighted_sum.push(f64::from(kd));

            let mask_ok = input
                .mapped_mask
                .is_none_or(|m| m.get(i).copied().unwrap_or(false));
            if mask_ok
                && let Some(h_raw) = input
                    .shannon_entropies
                    .and_then(|hs| hs.get(i).copied())
                    .filter(|v| v.is_finite())
            {
                let h = h_raw.clamp(0.0, 4.321_928);
                let dms = input
                    .dms_scores
                    .and_then(|ds| ds.get(i).copied())
                    .filter(|v| v.is_finite())
                    .unwrap_or_else(|| -((4.321_928 - h) * 1.4));
                raw_h[i] = h;
                raw_dms[i] = dms;
                has_h[i] = true;
                weighted_h_sum[i] = f64::from(h);
                weighted_dms_sum[i] = f64::from(dms);
                weight_sum[i] = 1.0;
                mapped_n += 1;
                sum_h += f64::from(h);
            }
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "mapped_n <= 65535 < 2^53 is exact in IEEE-754 f64"
        )]
        let mean_h = if mapped_n > 0 {
            sum_h / (mapped_n as f64)
        } else {
            0.0
        };
        let mut denom_var = 0.0_f64;
        if mapped_n >= 3 {
            for i in 0..n {
                if has_h[i] {
                    let diff = f64::from(raw_h[i]) - mean_h;
                    denom_var += diff * diff;
                }
            }
        }

        Self {
            ca,
            unit_dir,
            raw_kd,
            raw_q,
            raw_h,
            raw_dms,
            has_h,
            phi_15a,
            hse_up: vec![0u8; n],
            hse_down: vec![0u8; n],
            coord_8a: vec![0u8; n],
            coord_10a: vec![0u8; n],
            kd_weighted_sum,
            kd_weight_sum,
            outward_kd_sum: vec![0.0_f64; n],
            outward_weight_sum: vec![0.0_f64; n],
            weighted_h_sum,
            weighted_dms_sum,
            weight_sum,
            mapped_n,
            mean_h,
            denom_var,
            moran_w_total: 0.0,
            moran_num_cov: 0.0,
        }
    }

    #[inline]
    fn eval_pair_range(&mut self, i: usize, j_range: core::ops::Range<usize>) {
        let ca_i = self.ca[i];
        let u_i = self.unit_dir[i];
        let kd_i = f64::from(self.raw_kd[i]);
        let q_i = self.raw_q[i];
        let has_h_i = self.has_h[i];
        let h_i = f64::from(self.raw_h[i]);
        let dms_i = f64::from(self.raw_dms[i]);
        let diff_i = h_i - self.mean_h;

        for j in j_range {
            let d = sub(self.ca[j], ca_i);
            let d2 = dot(d, d);
            if d2 > 225.0 || d2 <= 1e-8 {
                continue;
            }

            let q_j = self.raw_q[j];
            if q_i != 0.0 || q_j != 0.0 {
                let dist = d2.sqrt();
                let dh_screen = (4.50 * (-dist / 7.80).exp()) / dist.max(2.50);
                if q_j != 0.0 {
                    self.phi_15a[i] += q_j * dh_screen;
                }
                if q_i != 0.0 {
                    self.phi_15a[j] += q_i * dh_screen;
                }
            }

            if d2 > 100.0 {
                continue;
            }

            self.coord_10a[i] = self.coord_10a[i].saturating_add(1);
            self.coord_10a[j] = self.coord_10a[j].saturating_add(1);

            let dot_i = dot(d, u_i);
            if dot_i >= 0.0 {
                self.hse_up[i] = self.hse_up[i].saturating_add(1);
            } else {
                self.hse_down[i] = self.hse_down[i].saturating_add(1);
            }

            let dot_j = -dot(d, self.unit_dir[j]);
            if dot_j >= 0.0 {
                self.hse_up[j] = self.hse_up[j].saturating_add(1);
            } else {
                self.hse_down[j] = self.hse_down[j].saturating_add(1);
            }

            if d2 <= 64.0 {
                self.coord_8a[i] = self.coord_8a[i].saturating_add(1);
                self.coord_8a[j] = self.coord_8a[j].saturating_add(1);

                let w = f64::from((-d2 / 36.0).exp());
                let kd_j = f64::from(self.raw_kd[j]);
                self.kd_weighted_sum[i] += w * kd_j;
                self.kd_weight_sum[i] += w;
                self.kd_weighted_sum[j] += w * kd_i;
                self.kd_weight_sum[j] += w;

                if dot_i > 0.15 {
                    let w_sap = f64::from((-d2 / 20.0).exp());
                    self.outward_kd_sum[i] += w_sap * kd_j;
                    self.outward_weight_sum[i] += w_sap;
                }
                if dot_j > 0.15 {
                    let w_sap = f64::from((-d2 / 20.0).exp());
                    self.outward_kd_sum[j] += w_sap * kd_i;
                    self.outward_weight_sum[j] += w_sap;
                }

                let has_h_j = self.has_h[j];
                if has_h_i || has_h_j {
                    let h_j = f64::from(self.raw_h[j]);
                    let dms_j = f64::from(self.raw_dms[j]);
                    if has_h_j {
                        self.weighted_h_sum[i] += w * h_j;
                        self.weighted_dms_sum[i] += w * dms_j;
                        self.weight_sum[i] += w;
                    }
                    if has_h_i {
                        self.weighted_h_sum[j] += w * h_i;
                        self.weighted_dms_sum[j] += w * dms_i;
                        self.weight_sum[j] += w;
                    }
                    if has_h_i && has_h_j {
                        self.moran_w_total += 2.0 * w;
                        self.moran_num_cov += 2.0 * w * diff_i * (h_j - self.mean_h);
                    }
                }
            }
        }
    }

    fn accumulate_all_pairs(&mut self) {
        let n = self.ca.len();
        if n < CA_BLOCK_MIN_CHAIN_LEN {
            for i in 0..n {
                self.eval_pair_range(i, (i + 1)..n);
            }
            return;
        }
        let blocks = CaBlockAabb::from_points_with(&self.ca, |&p| p);
        for i in 0..n {
            let ca_i = self.ca[i];
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for (b, blk) in blocks.iter().enumerate().skip(start_blk) {
                if blk.min_dist_sq_to_point(ca_i) > 225.0 {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
                self.eval_pair_range(i, j_start..j_end);
            }
        }
    }
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Chain length <= 65535 is exact in f64 and Moran's I clamped to [-1, 1] fits in f32"
)]
fn finalize_morans_i_8a(bufs: &WorkbenchPairBuffers) -> Option<f32> {
    if bufs.mapped_n >= 3 && bufs.denom_var > 1e-6 && bufs.moran_w_total > 1e-6 {
        let raw_i =
            ((bufs.mapped_n as f64) / bufs.moran_w_total) * (bufs.moran_num_cov / bufs.denom_var);
        if raw_i.is_finite() {
            let clamped = (raw_i as f32).clamp(-1.0, 1.0);
            return Some((clamped * 1000.0).round() / 1000.0);
        }
    }
    None
}

#[derive(Copy, Clone)]
struct ResidueHotspotEval {
    idx: usize,
    has_h: bool,
    h1d: f32,
    h8a: f32,
    up: u8,
    c8: u8,
    q3d: HotspotQuadrant,
}

fn record_workbench_quadrant(
    input: &WorkbenchSpatialProfileInput<'_>,
    eval: ResidueHotspotEval,
    counts: &mut HotspotQuadrantCounts,
    top_hotspots: &mut Vec<WorkbenchHotspotItemDto>,
) {
    match eval.q3d {
        HotspotQuadrant::SurfaceHotspot => {
            counts.surface_hotspot = counts.surface_hotspot.saturating_add(1);
            if eval.has_h {
                let res_idx0 = u16::try_from(eval.idx).unwrap_or(u16::MAX);
                let msa_col0 = input
                    .residue_to_msa_col
                    .map_or(Some(res_idx0), |cols| cols.get(eval.idx).copied().flatten());
                let res_char = input
                    .active_residues
                    .get(eval.idx)
                    .copied()
                    .unwrap_or(Residue::A)
                    .to_char();
                top_hotspots.push(WorkbenchHotspotItemDto {
                    res_idx0,
                    msa_col0,
                    residue_char: res_char,
                    shannon_entropy_bits: (eval.h1d * 1000.0).round() / 1000.0,
                    contact_entropy_8a: (eval.h8a * 1000.0).round() / 1000.0,
                    hse_up: eval.up,
                    coord_8a: eval.c8,
                    quadrant: eval.q3d.as_u8(),
                });
            }
        }
        HotspotQuadrant::BuriedCore => {
            counts.buried_core = counts.buried_core.saturating_add(1);
        }
        HotspotQuadrant::SurfaceMutable => {
            counts.surface_mutable = counts.surface_mutable.saturating_add(1);
        }
        HotspotQuadrant::BuriedVariable => {
            counts.buried_variable = counts.buried_variable.saturating_add(1);
        }
    }
}

fn compute_signed_workbench_sap_8a(
    ca: &[[f32; 3]],
    active_residues: &[Residue],
    hse_up: &[u8],
) -> (Vec<f32>, Vec<f32>) {
    let n = ca.len();
    let mut exposed_bm = vec![0.0_f32; n];
    let mut sap_1d = vec![0.0_f32; n];
    let mut sap_8a = vec![0.0_f32; n];
    for i in 0..n {
        let res = active_residues.get(i).copied().unwrap_or(Residue::A);
        let idx = res.as_usize();
        let bm = if idx < 20 {
            BLACK_MOULD_SHIFTED_HYDROPHOBICITY[idx]
        } else {
            0.0
        };
        let e_i = (1.0 - f32::from(hse_up[i]) / 14.0).max(0.0);
        let eh = e_i * bm;
        exposed_bm[i] = eh;
        sap_1d[i] = 2.0 * eh;
        sap_8a[i] = eh;
    }

    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            let ca_i = ca[i];
            let eh_i = exposed_bm[i];
            for j in (i + 1)..n {
                let eh_j = exposed_bm[j];
                if eh_i != 0.0 || eh_j != 0.0 {
                    let d = sub(ca[j], ca_i);
                    if dot(d, d) <= 64.0 {
                        sap_8a[i] += eh_j;
                        sap_8a[j] += eh_i;
                    }
                }
            }
        }
    } else {
        let blocks = CaBlockAabb::from_points_with(ca, |&p| p);
        for i in 0..n {
            let ca_i = ca[i];
            let eh_i = exposed_bm[i];
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for (b, blk) in blocks.iter().enumerate().skip(start_blk) {
                if blk.min_dist_sq_to_point(ca_i) > 64.0 {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
                for j in j_start..j_end {
                    let eh_j = exposed_bm[j];
                    if eh_i != 0.0 || eh_j != 0.0 {
                        let d = sub(ca[j], ca_i);
                        if dot(d, d) <= 64.0 {
                            sap_8a[i] += eh_j;
                            sap_8a[j] += eh_i;
                        }
                    }
                }
            }
        }
    }

    for i in 0..n {
        if hse_up[i] >= 14 {
            sap_8a[i] = 0.0;
        }
    }
    (sap_8a, sap_1d)
}

/// Evaluates the complete workbench spatial conservation & biophysical pooling profile in a
/// single `CaBlockAabb`-pruned upper-triangle pass ($15.0\text{ \AA}$ outer cutoff).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Chain length <= 65535 is exact in f64 and bounded biophysical outputs fit cleanly in finite f32"
)]
pub fn compute_workbench_spatial_profile(
    input: &WorkbenchSpatialProfileInput<'_>,
) -> WorkbenchSpatialProfileReport {
    let n = input.atoms.len();
    if n == 0 {
        return WorkbenchSpatialProfileReport::empty();
    }

    let mut bufs = WorkbenchPairBuffers::from_input(input);
    bufs.accumulate_all_pairs();
    let (surface_sap_8a, surface_sap_1d) =
        compute_signed_workbench_sap_8a(&bufs.ca, input.active_residues, &bufs.hse_up);

    let morans_i_8a = finalize_morans_i_8a(&bufs);
    let spatial_tier = SpatialConservationTier::from_morans_i(morans_i_8a);

    let mut contact_entropy_8a = Vec::with_capacity(n);
    let mut dms_delta_e_8a = Vec::with_capacity(n);
    let mut sphere_kd_8a = Vec::with_capacity(n);
    let mut outward_kd_8a = Vec::with_capacity(n);
    let mut quadrant = Vec::with_capacity(n);
    let mut quadrant_1d = Vec::with_capacity(n);
    let mut quadrant_counts = HotspotQuadrantCounts::default();
    let mut top_surface_hotspots = Vec::new();
    let mut sum_coord_8a = 0u32;
    let mut sum_hse_up = 0u32;

    for i in 0..n {
        let w_sum = bufs.weight_sum[i];
        let h8a = if w_sum > 0.0 {
            ((bufs.weighted_h_sum[i] / w_sum) as f32).clamp(0.0, 4.321_928)
        } else {
            2.30
        };
        let dms8a = if w_sum > 0.0 {
            (bufs.weighted_dms_sum[i] / w_sum) as f32
        } else {
            -1.50
        };
        let kd8a = (bufs.kd_weighted_sum[i] / bufs.kd_weight_sum[i]) as f32;
        let out_kd = ((f64::from(bufs.raw_kd[i]) + bufs.outward_kd_sum[i])
            / (1.0 + bufs.outward_weight_sum[i])) as f32;

        let up = bufs.hse_up[i];
        let c8 = bufs.coord_8a[i];

        contact_entropy_8a.push(h8a);
        dms_delta_e_8a.push(dms8a);
        sphere_kd_8a.push(kd8a);
        outward_kd_8a.push(out_kd);

        let h1d = if bufs.has_h[i] { bufs.raw_h[i] } else { h8a };
        let q1d = HotspotQuadrant::classify(h1d, up);
        let q3d = HotspotQuadrant::classify_pooled(h8a, h1d, c8, up);
        quadrant_1d.push(q1d.as_u8());
        quadrant.push(q3d.as_u8());

        record_workbench_quadrant(
            input,
            ResidueHotspotEval {
                idx: i,
                has_h: bufs.has_h[i],
                h1d,
                h8a,
                up,
                c8,
                q3d,
            },
            &mut quadrant_counts,
            &mut top_surface_hotspots,
        );
        sum_coord_8a += u32::from(c8);
        sum_hse_up += u32::from(up);
    }

    top_surface_hotspots.sort_by(|a, b| {
        a.contact_entropy_8a
            .total_cmp(&b.contact_entropy_8a)
            .then_with(|| a.shannon_entropy_bits.total_cmp(&b.shannon_entropy_bits))
            .then_with(|| a.res_idx0.cmp(&b.res_idx0))
    });
    top_surface_hotspots.truncate(MAX_REPORTED_HOTSPOTS);

    let inv_n = 1.0 / (n as f32);
    WorkbenchSpatialProfileReport {
        contact_entropy_8a,
        dms_delta_e_8a,
        sphere_kd_8a,
        outward_kd_8a,
        surface_sap_8a,
        surface_sap_1d,
        electrostatic_phi_15a: bufs.phi_15a,
        hse_up: bufs.hse_up,
        hse_down: bufs.hse_down,
        coord_8a: bufs.coord_8a,
        coord_10a: bufs.coord_10a,
        quadrant,
        quadrant_1d,
        morans_i_8a,
        spatial_tier,
        mean_coord_8a: ((sum_coord_8a as f32) * inv_n * 100.0).round() / 100.0,
        mean_hse_up: ((sum_hse_up as f32) * inv_n * 100.0).round() / 100.0,
        quadrant_counts,
        top_surface_hotspots,
    }
}
