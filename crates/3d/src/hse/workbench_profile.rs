//! Single-Pass `CaBlockAabb`-Pruned Workbench Spatial Conservation, $8\text{ \AA}$ Gaussian
//! Biophysical Pooling, and Canonical `SAP-8Å` Surface Engine (`pvault_3d::hse::workbench_profile`).
//!
//! Delegates $10\text{ \AA}$ HSE / $8\text{ \AA}$ spatial entropy & Moran's $I$ accumulation to
//! [`super::exposure`] and canonical `SAP-8Å` (including globular, buried, and metal-Cys masking) to
//! [`super::sap_electrostatics`] so Web Workbench, ribbon coloring, and construct audits share one
//! biophysical source of truth.

use super::cys_metal::audit_3d_cysteines_with_mask;
use super::dto::{
    HotspotQuadrant, HotspotQuadrantCounts, HseSapInput, MAX_REPORTED_HOTSPOTS, SapComputeMode,
    SpatialConservationTier,
};
use super::exposure::{
    EntropyMappingBuffer, HseQualityMasks, accumulate_entropy_8a_pair, accumulate_hse_with_hook,
    build_hse_frames, init_entropy_mapping_with_mask, resolve_residue_entropies,
};
use super::sap_electrostatics::compute_sap_surface_only;
use crate::nerf::BackboneResidueAtoms;
use pvault_core::biophysics::KYTE_DOOLITTLE_HYDROPATHY;
use pvault_core::types::Residue;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Canonical conservation-to-DMS mutational sensitivity proxy $\Delta E_{\text{proxy}}$
/// derived from Shannon entropy `H in [0, log2(20)]` and column occupancy `in [0, 1]`.
#[inline]
#[must_use]
pub fn conservation_dms_proxy(shannon_entropy_bits: f32, occupancy: f32) -> f32 {
    if !shannon_entropy_bits.is_finite() || !occupancy.is_finite() {
        return 0.0;
    }
    let h = shannon_entropy_bits.clamp(0.0, 4.321_928);
    let occ = occupancy.clamp(0.0, 1.0);
    -((4.321_928 - h) * 1.4) * occ
}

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
    /// Opt-in gate controlling whether canonical all-atom Shrake–Rupley `SAP-8Å` runs (`INV-WD-SAP-1`).
    pub sap_mode: SapComputeMode,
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
            sap_mode: SapComputeMode::Enabled,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_sap_mode(mut self, sap_mode: SapComputeMode) -> Self {
        self.sap_mode = sap_mode;
        self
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

/// Minimum dimensionless outward-hemisphere cone cosine (`cos(theta) > 0.15`, ~`81.4 deg`).
const OUTWARD_CONE_MIN_COS: f32 = 0.15;
const OUTWARD_CONE_MIN_COS_SQ: f32 = OUTWARD_CONE_MIN_COS * OUTWARD_CONE_MIN_COS;

struct WorkbenchPoolState {
    raw_kd: Vec<f32>,
    raw_dms: Vec<f32>,
    has_dms: Vec<bool>,
    kd_weighted_sum: Vec<f64>,
    kd_weight_sum: Vec<f64>,
    outward_kd_sum: Vec<f64>,
    outward_weight_sum: Vec<f64>,
    weighted_dms_sum: Vec<f64>,
    dms_weight_sum: Vec<f64>,
    map_buf: EntropyMappingBuffer,
    moran_acc: (f64, f64),
}

impl WorkbenchPoolState {
    fn from_input(input: &WorkbenchSpatialProfileInput<'_>, active_seq: &[Residue]) -> Self {
        let n = input.atoms.len();
        let map_buf = init_entropy_mapping_with_mask(n, input.shannon_entropies, input.mapped_mask);
        let mut raw_kd = Vec::with_capacity(n);
        let mut raw_dms = vec![0.0_f32; n];
        let mut has_dms = vec![false; n];
        let mut kd_weighted_sum = Vec::with_capacity(n);
        let kd_weight_sum = vec![1.0_f64; n];
        let mut weighted_dms_sum = vec![0.0_f64; n];
        let mut dms_weight_sum = vec![0.0_f64; n];

        for i in 0..n {
            let res_idx = active_seq[i].as_usize();
            let kd = if res_idx < 20 {
                KYTE_DOOLITTLE_HYDROPATHY[res_idx]
            } else {
                0.0
            };
            raw_kd.push(kd);
            kd_weighted_sum.push(f64::from(kd));

            let mask_ok = input
                .mapped_mask
                .is_none_or(|m| m.get(i).copied().unwrap_or(false));
            if mask_ok {
                let dms_opt = input
                    .dms_scores
                    .and_then(|ds| ds.get(i).copied())
                    .filter(|v| v.is_finite())
                    .or_else(|| {
                        (map_buf.mapped_count > 0 && map_buf.has_h[i])
                            .then(|| conservation_dms_proxy(map_buf.entropies[i], 1.0))
                    });
                if let Some(dms) = dms_opt {
                    raw_dms[i] = dms;
                    has_dms[i] = true;
                    weighted_dms_sum[i] = f64::from(dms);
                    dms_weight_sum[i] = 1.0;
                }
            }
        }

        Self {
            raw_kd,
            raw_dms,
            has_dms,
            kd_weighted_sum,
            kd_weight_sum,
            outward_kd_sum: vec![0.0_f64; n],
            outward_weight_sum: vec![0.0_f64; n],
            weighted_dms_sum,
            dms_weight_sum,
            map_buf,
            moran_acc: (0.0, 0.0),
        }
    }

    #[inline]
    fn record_8a_pair(&mut self, i: usize, j: usize, d_sq: f32, dot_i: f32, dot_j: f32) {
        if self.map_buf.mapped_count > 0 {
            accumulate_entropy_8a_pair(i, j, d_sq, &mut self.map_buf, &mut self.moran_acc);
        }

        let w = f64::from((-d_sq / 36.0).exp());
        let kd_i = f64::from(self.raw_kd[i]);
        let kd_j = f64::from(self.raw_kd[j]);
        self.kd_weighted_sum[i] += w * kd_j;
        self.kd_weight_sum[i] += w;
        self.kd_weighted_sum[j] += w * kd_i;
        self.kd_weight_sum[j] += w;

        // Dimensionless outward hemisphere cone cutoff: cos(theta) = dot / d_ij > 0.15 (~81.4 deg),
        // evaluated branchlessly via squared cosine (`dot > 0 && dot^2 > 0.15^2 * d_sq`) with zero `sqrt`.
        if dot_i > 0.0 && (dot_i * dot_i) > OUTWARD_CONE_MIN_COS_SQ * d_sq {
            let w_sap = f64::from((-d_sq / 20.0).exp());
            self.outward_kd_sum[i] += w_sap * kd_j;
            self.outward_weight_sum[i] += w_sap;
        }
        if dot_j > 0.0 && (dot_j * dot_j) > OUTWARD_CONE_MIN_COS_SQ * d_sq {
            let w_sap = f64::from((-d_sq / 20.0).exp());
            self.outward_kd_sum[j] += w_sap * kd_i;
            self.outward_weight_sum[j] += w_sap;
        }

        let has_dms_i = self.has_dms[i];
        let has_dms_j = self.has_dms[j];
        if has_dms_i {
            self.weighted_dms_sum[j] += w * f64::from(self.raw_dms[i]);
            self.dms_weight_sum[j] += w;
        }
        if has_dms_j {
            self.weighted_dms_sum[i] += w * f64::from(self.raw_dms[j]);
            self.dms_weight_sum[i] += w;
        }
    }
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "mapped_count <= 65535 < 2^53 is exact in f64; clamped Moran's I in [-1, 1] narrows safely to f32"
)]
fn finalize_morans_i_8a(pool: &WorkbenchPoolState) -> Option<f32> {
    let (moran_num, moran_w_sum) = pool.moran_acc;
    if pool.map_buf.mapped_count >= 3 && moran_w_sum > 1e-6 && pool.map_buf.var_sum > 1e-6 {
        let raw_i =
            ((pool.map_buf.mapped_count as f64) / moran_w_sum) * (moran_num / pool.map_buf.var_sum);
        if raw_i.is_finite() {
            let clamped = raw_i.clamp(-1.0, 1.0) as f32;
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
    g_star_3d: f32,
    up: u8,
    c8: u8,
    q3d: HotspotQuadrant,
}

fn record_workbench_quadrant(
    input: &WorkbenchSpatialProfileInput<'_>,
    active_seq: &[Residue],
    eval: ResidueHotspotEval,
    counts: &mut HotspotQuadrantCounts,
    top_hotspots: &mut Vec<(f32, WorkbenchHotspotItemDto)>,
) {
    match eval.q3d {
        HotspotQuadrant::SurfaceHotspot => {
            counts.surface_hotspot = counts.surface_hotspot.saturating_add(1);
            if eval.has_h {
                let res_idx0 = u16::try_from(eval.idx).unwrap_or(u16::MAX);
                let msa_col0 = input
                    .residue_to_msa_col
                    .map_or(Some(res_idx0), |cols| cols.get(eval.idx).copied().flatten());
                top_hotspots.push((
                    eval.g_star_3d,
                    WorkbenchHotspotItemDto {
                        res_idx0,
                        msa_col0,
                        residue_char: active_seq[eval.idx].to_char(),
                        shannon_entropy_bits: (eval.h1d * 1000.0).round() / 1000.0,
                        contact_entropy_8a: (eval.h8a * 1000.0).round() / 1000.0,
                        hse_up: eval.up,
                        coord_8a: eval.c8,
                        quadrant: eval.q3d.as_u8(),
                    },
                ));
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

/// Evaluates the complete workbench spatial conservation & biophysical pooling profile using the
/// canonical `CaBlockAabb`-pruned [`super::exposure`] and [`super::sap_electrostatics`] kernels.
#[must_use]
pub fn compute_workbench_spatial_profile(
    input: &WorkbenchSpatialProfileInput<'_>,
) -> WorkbenchSpatialProfileReport {
    let n = input.atoms.len();
    if n == 0 {
        return WorkbenchSpatialProfileReport::empty();
    }

    let active_seq: Cow<'_, [Residue]> = if input.active_residues.len() >= n {
        Cow::Borrowed(&input.active_residues[..n])
    } else {
        let mut padded = Vec::with_capacity(n);
        padded.extend_from_slice(input.active_residues);
        padded.resize(n, Residue::A);
        Cow::Owned(padded)
    };

    let mut frames = build_hse_frames(input.atoms);
    let mut pool = WorkbenchPoolState::from_input(input, &active_seq);
    accumulate_hse_with_hook(&mut frames, |i, j, d_sq, dot_i, dot_j| {
        pool.record_8a_pair(i, j, d_sq, dot_i, dot_j);
    });

    let hse_input = HseSapInput {
        residues: Some(active_seq.as_ref()),
        sap_mode: input.sap_mode,
        ..HseSapInput::new(input.atoms)
    };
    let q_masks = HseQualityMasks::for_input(&hse_input, n);
    let cys_audit =
        audit_3d_cysteines_with_mask(&hse_input, &frames, q_masks.predicted_modeled_mask());
    let has_metal_cys = cys_audit.metal_coordinated_cysteines_count > 0;
    let sap_out = compute_sap_surface_only(
        &hse_input,
        &frames,
        &cys_audit.per_residue_state,
        has_metal_cys,
        &q_masks,
    );

    finalize_workbench_report(
        input,
        &active_seq,
        &frames,
        &pool,
        sap_out.sap_scores,
        sap_out.sap_1d_scores,
    )
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Chain length <= 65535 is exact in f64 and bounded biophysical outputs fit cleanly in finite f32"
)]
fn finalize_workbench_report(
    input: &WorkbenchSpatialProfileInput<'_>,
    active_seq: &[Residue],
    frames: &[super::exposure::ResidueHseFrame],
    pool: &WorkbenchPoolState,
    surface_sap_8a: Vec<f32>,
    surface_sap_1d: Vec<f32>,
) -> WorkbenchSpatialProfileReport {
    let n = frames.len();
    let morans_i_8a = finalize_morans_i_8a(pool);
    let spatial_tier = SpatialConservationTier::from_morans_i(morans_i_8a);

    let mut contact_entropy_8a = Vec::with_capacity(n);
    let mut dms_delta_e_8a = Vec::with_capacity(n);
    let mut sphere_kd_8a = Vec::with_capacity(n);
    let mut outward_kd_8a = Vec::with_capacity(n);
    let mut hse_up = Vec::with_capacity(n);
    let mut hse_down = Vec::with_capacity(n);
    let mut coord_8a = Vec::with_capacity(n);
    let mut coord_10a = Vec::with_capacity(n);
    let mut quadrant = Vec::with_capacity(n);
    let mut quadrant_1d = Vec::with_capacity(n);
    let mut quadrant_counts = HotspotQuadrantCounts::default();
    let mut top_surface_hotspots = Vec::new();
    let mut sum_coord_8a = 0u32;
    let mut sum_hse_up = 0u32;

    for (i, frame) in frames.iter().enumerate() {
        let exp = resolve_residue_entropies(&pool.map_buf, i);
        let (h8a, h1d, has_h) = (
            exp.contact_entropy_8a,
            exp.shannon_entropy_1d,
            exp.is_mapped,
        );
        let dms_w = pool.dms_weight_sum[i];
        let dms8a = if dms_w > 0.0 {
            (pool.weighted_dms_sum[i] / dms_w) as f32
        } else {
            -1.50
        };
        let kd8a = (pool.kd_weighted_sum[i] / pool.kd_weight_sum[i]) as f32;
        let out_kd = ((f64::from(pool.raw_kd[i]) + pool.outward_kd_sum[i])
            / (1.0 + pool.outward_weight_sum[i])) as f32;

        let (up, down, c8) = (frame.up, frame.down, frame.c8);
        hse_up.push(up);
        hse_down.push(down);
        coord_8a.push(c8);
        coord_10a.push(up.saturating_add(down));
        contact_entropy_8a.push(h8a);
        dms_delta_e_8a.push(dms8a);
        sphere_kd_8a.push(kd8a);
        outward_kd_8a.push(out_kd);

        let q1d = HotspotQuadrant::classify_getis_ord_g_star(exp.getis_ord_g_star_1d, up);
        let q3d = HotspotQuadrant::classify_getis_ord_g_star(exp.getis_ord_g_star_3d, up);
        quadrant_1d.push(q1d.as_u8());
        quadrant.push(q3d.as_u8());

        if pool.map_buf.mapped_count == 0 || has_h {
            record_workbench_quadrant(
                input,
                active_seq,
                ResidueHotspotEval {
                    idx: i,
                    has_h,
                    h1d,
                    h8a,
                    g_star_3d: exp.getis_ord_g_star_3d,
                    up,
                    c8,
                    q3d,
                },
                &mut quadrant_counts,
                &mut top_surface_hotspots,
            );
        }
        sum_coord_8a += u32::from(c8);
        sum_hse_up += u32::from(up);
    }

    top_surface_hotspots.sort_by(|(ga, a), (gb, b)| {
        gb.total_cmp(ga)
            .then_with(|| a.contact_entropy_8a.total_cmp(&b.contact_entropy_8a))
            .then_with(|| a.shannon_entropy_bits.total_cmp(&b.shannon_entropy_bits))
            .then_with(|| a.res_idx0.cmp(&b.res_idx0))
    });
    top_surface_hotspots.truncate(MAX_REPORTED_HOTSPOTS);
    let top_surface_hotspots: Vec<WorkbenchHotspotItemDto> = top_surface_hotspots
        .into_iter()
        .map(|(_, dto)| dto)
        .collect();

    let inv_n = 1.0 / (n as f32);
    WorkbenchSpatialProfileReport {
        contact_entropy_8a,
        dms_delta_e_8a,
        sphere_kd_8a,
        outward_kd_8a,
        surface_sap_8a,
        surface_sap_1d,
        hse_up,
        hse_down,
        coord_8a,
        coord_10a,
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
