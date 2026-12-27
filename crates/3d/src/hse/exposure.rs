//! Outward Sidechain Unit Vectors (`INV-HSE-HEMISPHERE-ORTHONORMAL`), `CaBlockAabb`-Pruned
//! $10.0\text{ \AA}$ Half-Sphere Exposure (`d_sq <= 100.0`, equatorial-inclusive `dot >= 0.0`
//! upper hemisphere; compact $10.0\text{ \AA}$ shell distinct from Hamelryck 2005's $13.0\text{ \AA}$
//! radius) & $8.0\text{ \AA}$ Spatial Conservation / Global Moran's $I_{8\text{\AA}}$ (clamped to
//! `[-1.0, 1.0]` for non-row-standardized Gaussian weights) Accumulators, Top-Level
//! `compute_spatial_conservation_*` Entrypoints, and 3D Secondary-Structure Core Gates
//! (`INV-COFACTOR-3D-HELIX-GATE-1`, `3D-15`).

use super::cys_metal::{CysAuditOutcome, audit_3d_cysteines_with_mask};
use super::dto::{
    HotspotQuadrant, HotspotQuadrantCounts, HotspotResidueDto, HseSapInput, MAX_REPORTED_HOTSPOTS,
    PerResidue3dQuality, ResidueExposure, ResidueSpatialHotspot, SpatialConservationSummaryDto,
    SpatialConservationTier,
};
use super::is_mask_set;
use super::sap_electrostatics::{SapSurfaceOutcome, compute_sap_surface_only};
use crate::math::{dot, normalize, orthogonal_unit_axis_checked, sub};
use crate::nerf::BackboneResidueAtoms;
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb, calc_virtual_cb};
use pvault_core::types::{
    CentroidCol1, Construct, ModelAtom, ModelAtomPos1, Residue, canonicalize_polymer_gap_runs,
};

/// Single-pass precomputed per-residue structural quality masks shared across 3D cysteine
/// auditing, `SAP-8Å` globular gating, spatial entropy pooling, and hotspot ranking
/// (`INV-LANE-A-2`, `INV-W9C-PLDDT-SMOOTH-1`).
pub(super) struct HseQualityMasks {
    predicted_modeled_mask: Option<Vec<bool>>,
    exp_z_scores: Option<Vec<f32>>,
}

impl HseQualityMasks {
    pub(super) fn for_input(input: &HseSapInput<'_>, len: usize) -> Self {
        let predicted_modeled_mask = input.quality_track.build_predicted_modeled_mask(
            input.atoms,
            input.excised_atom_mask,
            input.polymer_gap_runs,
            input.min_predicted_plddt,
        );
        let exp_z_scores = input.quality_track.exp_bfactor_z_scores(len);
        Self {
            predicted_modeled_mask,
            exp_z_scores,
        }
    }

    #[inline]
    pub(super) fn predicted_modeled_mask(&self) -> Option<&[bool]> {
        self.predicted_modeled_mask.as_deref()
    }

    /// Returns `true` iff atom `idx` belongs to the folded structural core (included by
    /// `coord_mode`, not excised by `excised_atom_mask`, smoothed-modeled at `min_predicted_plddt`
    /// on predicted structures, and not a mobile crystal loop on experimental structures).
    /// Keeps `membrane_tm_atom_mask` scoped strictly to aqueous surface alerts (`INV-LANE-A-2`).
    #[inline]
    pub(super) fn is_folded_core_atom(&self, input: &HseSapInput<'_>, idx: usize) -> bool {
        if !input.includes_atom(idx) || is_mask_set(input.excised_atom_mask, idx) {
            return false;
        }
        match input.quality_track {
            PerResidue3dQuality::Unannotated => true,
            PerResidue3dQuality::PredictedPlddt(_) => self
                .predicted_modeled_mask
                .as_deref()
                .is_none_or(|m| m.get(idx).copied().unwrap_or(false)),
            PerResidue3dQuality::ExperimentalHalfBFactor(_) => !input
                .quality_track
                .is_mobile_or_disordered_at(self.exp_z_scores.as_deref(), idx),
        }
    }

    /// Evaluates canonical Jumper et al. (2021) `pLDDT >= 70` globular quality for `SAP-8Å`:
    /// reuses the single-pass smoothed `predicted_modeled_mask` when `min_predicted_plddt >= 70`,
    /// while preserving the `>= 70` `is_globular_structured_at` floor for `min_predicted_plddt < 70`
    /// callers (`pvault-audit` globular AFDB models, `workbench-wasm`; `INV-LANE-A-2`).
    #[inline]
    pub(super) fn is_sap_globular_quality_ok(&self, input: &HseSapInput<'_>, idx: usize) -> bool {
        if input.quality_track.is_predicted() && input.min_predicted_plddt >= 70 {
            self.predicted_modeled_mask
                .as_deref()
                .is_none_or(|m| m.get(idx).copied().unwrap_or(false))
        } else {
            input
                .quality_track
                .is_globular_structured_at(self.exp_z_scores.as_deref(), idx)
        }
    }

    /// Returns `true` when at least one per-atom exclusion condition may mask atoms out of the
    /// folded core (`RefSegmentRebased`, `excised_atom_mask`, predicted `pLDDT`, or experimental B).
    #[inline]
    fn needs_folded_core_mask(&self, input: &HseSapInput<'_>) -> bool {
        matches!(
            input.coord_mode,
            super::dto::HseCoordinateMode::RefSegmentRebased { .. }
        ) || input.excised_atom_mask.is_some()
            || self.predicted_modeled_mask.is_some()
            || self.exp_z_scores.is_some()
    }
}

/// Computes the outward sidechain unit direction vector $\hat{\mathbf{u}}_i$ for residue $i$
/// (`INV-HSE-HEMISPHERE-ORTHONORMAL`, Hamelryck 2005).
///
/// Uses the explicit $\overrightarrow{C_{\alpha,i} C_{\beta,i}}$ vector when present; for Glycine
/// (`cb == ca`), reconstructs the tetrahedral virtual $C_\beta$ direction from `(N_i, Ca_i, C_i)`
/// via [`calc_virtual_cb`]; and for $C_\alpha$-only traces, uses the unit-vector bisector
/// $-(\hat{\mathbf{u}}_{i,i-1} + \hat{\mathbf{u}}_{i,i+1})$ at interior residues and an orthogonal
/// outward normal at chain termini (`3D-11`).
#[inline]
#[must_use]
pub fn compute_outward_sidechain_unit_vector(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
) -> [f32; 3] {
    let n = atoms.len();
    if n == 0 || idx >= n {
        return [0.0, 1.0, 0.0];
    }
    let atom = &atoms[idx];
    let ca = atom.ca;
    let cb_vec = sub(atom.cb, ca);
    if dot(cb_vec, cb_vec) > 1e-6 {
        return normalize(cb_vec);
    }
    let virt_cb = calc_virtual_cb(atom.n, ca, atom.c);
    let virt_vec = sub(virt_cb, ca);
    if dot(virt_vec, virt_vec) > 1e-6 {
        return normalize(virt_vec);
    }
    if n == 1 {
        return [0.0, 1.0, 0.0];
    }
    if idx > 0 && idx + 1 < n {
        let u_prev = normalize(sub(atoms[idx - 1].ca, ca));
        let u_next = normalize(sub(atoms[idx + 1].ca, ca));
        let bisector = [
            -(u_prev[0] + u_next[0]),
            -(u_prev[1] + u_next[1]),
            -(u_prev[2] + u_next[2]),
        ];
        if dot(bisector, bisector) > 1e-6 {
            return normalize(bisector);
        }
    }
    let neighbor_idx = if idx == 0 { 1 } else { idx - 1 };
    let u_bond = normalize(sub(atoms[neighbor_idx].ca, ca));
    if n >= 3 {
        let v_adj = if idx == 0 {
            sub(atoms[2].ca, atoms[1].ca)
        } else if idx == n - 1 {
            sub(atoms[n - 3].ca, atoms[n - 2].ca)
        } else {
            [0.0, 0.0, 0.0]
        };
        let proj = dot(v_adj, u_bond);
        let perp = [
            proj.mul_add(u_bond[0], -v_adj[0]),
            proj.mul_add(u_bond[1], -v_adj[1]),
            proj.mul_add(u_bond[2], -v_adj[2]),
        ];
        if dot(perp, perp) > 1e-6 {
            return normalize(perp);
        }
    }
    orthogonal_unit_axis_checked(u_bond, [0.0, 1.0, 0.0])
}

#[derive(Copy, Clone)]
pub(super) struct ResidueHseFrame {
    pub(super) ca: [f32; 3],
    pub(super) unit_dir: [f32; 3],
    pub(super) up: u8,
    pub(super) down: u8,
    pub(super) c8: u8,
}

#[inline]
pub(super) fn build_hse_frames(atoms: &[BackboneResidueAtoms]) -> Vec<ResidueHseFrame> {
    (0..atoms.len())
        .map(|i| ResidueHseFrame {
            ca: atoms[i].ca,
            unit_dir: compute_outward_sidechain_unit_vector(atoms, i),
            up: 0,
            down: 0,
            c8: 0,
        })
        .collect()
}

#[inline]
pub(super) fn accumulate_hse_span_with_hook<
    const HAS_MASK: bool,
    F: FnMut(usize, usize, f32, f32, f32),
>(
    i: usize,
    j_start: usize,
    frame_i: &mut ResidueHseFrame,
    tail_slice: &mut [ResidueHseFrame],
    excised_mask: &[bool],
    on_8a_pair: &mut F,
) {
    if !crate::math::is_finite_xyz(frame_i.ca) {
        return;
    }
    let (mut up_i, mut down_i, mut c8_i) = (frame_i.up, frame_i.down, frame_i.c8);
    for (offset, frame_j) in tail_slice.iter_mut().enumerate() {
        let j = j_start + offset;
        if HAS_MASK && is_mask_set(Some(excised_mask), j) {
            continue;
        }
        let d = sub(frame_j.ca, frame_i.ca);
        let d_sq = dot(d, d);
        if !d_sq.is_finite() || d_sq > 100.0 || d_sq <= 1e-8 {
            continue;
        }
        let dot_i = dot(d, frame_i.unit_dir);
        let up_i_inc = u8::from(dot_i >= 0.0);
        up_i = up_i.saturating_add(up_i_inc);
        down_i = down_i.saturating_add(1 - up_i_inc);
        let dot_j = -dot(d, frame_j.unit_dir);
        let up_j_inc = u8::from(dot_j >= 0.0);
        frame_j.up = frame_j.up.saturating_add(up_j_inc);
        frame_j.down = frame_j.down.saturating_add(1 - up_j_inc);
        let is_8a = u8::from(d_sq <= 64.0);
        c8_i = c8_i.saturating_add(is_8a);
        frame_j.c8 = frame_j.c8.saturating_add(is_8a);
        if d_sq <= 64.0 {
            on_8a_pair(i, j, d_sq, dot_i, dot_j);
        }
    }
    frame_i.up = up_i;
    frame_i.down = down_i;
    frame_i.c8 = c8_i;
}

#[inline]
fn accumulate_hse_impl<const HAS_MASK: bool, F: FnMut(usize, usize, f32, f32, f32)>(
    frames: &mut [ResidueHseFrame],
    m: &[bool],
    mut f: F,
) {
    let n = frames.len();
    let blocks =
        (n >= CA_BLOCK_MIN_CHAIN_LEN).then(|| CaBlockAabb::from_points_with(frames, |x| x.ca));
    for i in 0..n {
        if HAS_MASK && is_mask_set(Some(m), i) {
            continue;
        }
        let (head, tail) = frames.split_at_mut(i + 1);
        let fi = &mut head[i];
        let Some(blks) = blocks.as_deref() else {
            accumulate_hse_span_with_hook::<HAS_MASK, _>(i, i + 1, fi, tail, m, &mut f);
            continue;
        };
        if !crate::math::is_finite_xyz(fi.ca) {
            continue;
        }
        for (b, blk) in blks.iter().enumerate().skip((i + 1) / CA_BLOCK_LEN) {
            if blk.min_dist_sq_to_point(fi.ca) > 100.0 {
                continue;
            }
            let js = (b * CA_BLOCK_LEN).max(i + 1);
            let je = ((b + 1) * CA_BLOCK_LEN).min(n);
            let sub_tail = &mut tail[(js - (i + 1))..(je - (i + 1))];
            accumulate_hse_span_with_hook::<HAS_MASK, _>(i, js, fi, sub_tail, m, &mut f);
        }
    }
}

/// Evaluates $10.0\text{ \AA}$ `HSE-up`/`HSE-down` (`d_sq <= 100.0`, equatorial-inclusive `dot >= 0.0`)
/// and $8.0\text{ \AA}$ coordination counts in a single `CaBlockAabb`-pruned upper-triangle pass
/// (`HAS_MASK = false` is branch-free and 0.0 ULP bit-identical for `PVVEP08`/`PVTOPO05`).
#[inline]
pub(super) fn accumulate_hse_with_hook<F: FnMut(usize, usize, f32, f32, f32)>(
    frames: &mut [ResidueHseFrame],
    on_8a_pair: F,
) {
    accumulate_hse_impl::<false, _>(frames, &[], on_8a_pair);
}

#[inline]
pub(super) fn accumulate_hse_with_hook_for_mask<F: FnMut(usize, usize, f32, f32, f32)>(
    frames: &mut [ResidueHseFrame],
    excised_mask: Option<&[bool]>,
    on_8a_pair: F,
) {
    if let Some(m) = excised_mask.filter(|m| m.iter().take(frames.len()).any(|&b| b)) {
        accumulate_hse_impl::<true, _>(frames, m, on_8a_pair);
    } else {
        accumulate_hse_impl::<false, _>(frames, &[], on_8a_pair);
    }
}

#[inline]
pub(super) fn accumulate_hse_and_coord_8a_unmapped(frames: &mut [ResidueHseFrame]) {
    accumulate_hse_with_hook(frames, |_, _, _, _, _| {});
}

#[derive(Default)]
pub(super) struct EntropyMappingBuffer {
    pub(super) entropies: Vec<f32>,
    pub(super) has_h: Vec<bool>,
    pub(super) weighted_h_sum: Vec<f64>,
    pub(super) weight_sum: Vec<f64>,
    pub(super) weight_sq_sum: Vec<f64>,
    pub(super) mapped_count: usize,
    pub(super) mean_h: f64,
    pub(super) var_sum: f64,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Chain length mapped_count <= 65535 < 2^53 is exact in IEEE-754 f64 mantissa"
)]
pub(super) fn init_entropy_mapping_with_mask(
    n: usize,
    col_entropies: Option<&[f32]>,
    mapped_mask: Option<&[bool]>,
) -> EntropyMappingBuffer {
    let Some(col_slice) = col_entropies else {
        return EntropyMappingBuffer::default();
    };
    let mut entropies = Vec::with_capacity(n);
    let mut has_h = Vec::with_capacity(n);
    let mut weighted_h_sum = Vec::with_capacity(n);
    let mut weight_sum = Vec::with_capacity(n);
    let mut weight_sq_sum = Vec::with_capacity(n);
    let mut mapped_count = 0usize;
    let mut sum_h = 0.0f64;

    for i in 0..n {
        let mask_ok = mapped_mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
        let (h, ok, wh, w) =
            if mask_ok && let Some(raw) = col_slice.get(i).copied().filter(|h| h.is_finite()) {
                let h = raw.clamp(0.0, 4.321_928);
                let h64 = f64::from(h);
                mapped_count += 1;
                sum_h += h64;
                (h, true, h64, 1.0)
            } else {
                (2.30, false, 0.0, 0.0)
            };
        entropies.push(h);
        has_h.push(ok);
        weighted_h_sum.push(wh);
        weight_sum.push(w);
        weight_sq_sum.push(w);
    }
    let mean_h = if mapped_count > 0 {
        sum_h / (mapped_count as f64)
    } else {
        0.0
    };
    let var_sum: f64 = (0..n)
        .filter(|&i| has_h[i])
        .map(|i| {
            let diff = f64::from(entropies[i]) - mean_h;
            diff * diff
        })
        .sum();
    EntropyMappingBuffer {
        entropies,
        has_h,
        weighted_h_sum,
        weight_sum,
        weight_sq_sum,
        mapped_count,
        mean_h,
        var_sum,
    }
}

#[inline]
pub(super) fn accumulate_entropy_8a_pair(
    i: usize,
    j: usize,
    d_sq: f32,
    map_buf: &mut EntropyMappingBuffer,
    moran_acc: &mut (f64, f64),
) {
    let i_mapped = map_buf.has_h[i];
    let j_mapped = map_buf.has_h[j];
    if i_mapped || j_mapped {
        let w = f64::from((-d_sq / 36.0).exp());
        let w_sq = w * w;
        let h_i = f64::from(map_buf.entropies[i]);
        let h_j = f64::from(map_buf.entropies[j]);
        if j_mapped {
            map_buf.weighted_h_sum[i] += w * h_j;
            map_buf.weight_sum[i] += w;
            map_buf.weight_sq_sum[i] += w_sq;
        }
        if i_mapped {
            map_buf.weighted_h_sum[j] += w * h_i;
            map_buf.weight_sum[j] += w;
            map_buf.weight_sq_sum[j] += w_sq;
        }
        if i_mapped && j_mapped {
            moran_acc.0 += 2.0 * w * (h_i - map_buf.mean_h) * (h_j - map_buf.mean_h);
            moran_acc.1 += 2.0 * w;
        }
    }
}

#[inline]
pub(super) fn accumulate_hse_and_coord_8a_mapped_for_mask(
    frames: &mut [ResidueHseFrame],
    map_buf: &mut EntropyMappingBuffer,
    excised_atom_mask: Option<&[bool]>,
) -> (f64, f64) {
    let mut moran_acc = (0.0f64, 0.0f64);
    accumulate_hse_with_hook_for_mask(frames, excised_atom_mask, |i, j, d_sq, _, _| {
        accumulate_entropy_8a_pair(i, j, d_sq, map_buf, &mut moran_acc);
    });
    moran_acc
}

/// Evaluates canonical Ord & Getis (1995, *Geographical Analysis* 27:286–306) `G_i*` on residue
/// Shannon information content `I_j = log2(20) - H_j` in `f64` (`INV-HOTSPOT-GETIS-ORD-GSTAR-1`).
///
/// Returns `0.0` on degenerate/monomorphic clades ($n < 3$, $S \le 10^{-6}$, Cauchy-Schwarz
/// boundary $n\sum w_{ij}^2 - (\sum w_{ij})^2 \le 0$, or denominator $\le 10^{-12}$).
#[inline]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "mapped_count <= 65535 < 2^53 is exact in f64; finite z-score narrows safely to f32"
)]
pub(super) fn compute_getis_ord_g_star_3d(map_buf: &EntropyMappingBuffer, i: usize) -> f32 {
    let n = map_buf.mapped_count;
    if n < 3 {
        return 0.0;
    }
    let n_f64 = n as f64;
    let s = (map_buf.var_sum / n_f64).sqrt();
    if !s.is_finite() || s <= 1e-6 {
        return 0.0;
    }
    let w_sum = map_buf.weight_sum[i];
    let w_sq_sum = map_buf.weight_sq_sum[i];
    let var_w_num = n_f64.mul_add(w_sq_sum, -(w_sum * w_sum));
    if !var_w_num.is_finite() || var_w_num <= 0.0 {
        return 0.0;
    }
    let denom = s * (var_w_num / (n_f64 - 1.0)).sqrt();
    if !denom.is_finite() || denom <= 1e-12 {
        return 0.0;
    }
    let numer = map_buf.mean_h.mul_add(w_sum, -map_buf.weighted_h_sum[i]);
    let g_star = numer / denom;
    if g_star.is_finite() {
        g_star as f32
    } else {
        0.0
    }
}

/// Exact 1D specialization ($w_{ij} = \delta_{ij}$) of Ord & Getis (1995) `G_i*`:
/// `G_i*(1D) = (mean_H - H_i) / S` for mapped residues, or `0.0` when unmapped or degenerate.
#[inline]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "mapped_count <= 65535 < 2^53 is exact in f64; finite z-score narrows safely to f32"
)]
pub(super) fn compute_getis_ord_g_star_1d(map_buf: &EntropyMappingBuffer, i: usize) -> f32 {
    let n = map_buf.mapped_count;
    if n < 3 || !map_buf.has_h[i] {
        return 0.0;
    }
    let s = (map_buf.var_sum / (n as f64)).sqrt();
    if !s.is_finite() || s <= 1e-6 {
        return 0.0;
    }
    let g_star = (map_buf.mean_h - f64::from(map_buf.entropies[i])) / s;
    if g_star.is_finite() {
        g_star as f32
    } else {
        0.0
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped Shannon entropy in [0.0, 4.321928] narrows without range overflow to f32"
)]
pub(super) fn resolve_residue_entropies(
    map_buf: &EntropyMappingBuffer,
    i: usize,
) -> ResidueExposure {
    let (h8, is_mapped) = if map_buf.mapped_count == 0 {
        (2.30_f32, false)
    } else if map_buf.weight_sum[i] > 0.0 {
        (
            ((map_buf.weighted_h_sum[i] / map_buf.weight_sum[i]) as f32).clamp(0.0, 4.321_928),
            map_buf.has_h[i],
        )
    } else {
        (2.30_f32, map_buf.has_h[i])
    };
    ResidueExposure {
        contact_entropy_8a: h8,
        shannon_entropy_1d: if is_mapped { map_buf.entropies[i] } else { h8 },
        getis_ord_g_star_3d: compute_getis_ord_g_star_3d(map_buf, i),
        getis_ord_g_star_1d: compute_getis_ord_g_star_1d(map_buf, i),
        is_mapped,
    }
}

#[derive(Copy, Clone)]
struct ResidueHotspotMetrics {
    residue_num: ModelAtomPos1,
    centroid_col_1based: Option<CentroidCol1>,
    aa: Option<char>,
    hse_up: u8,
    coord_8a: u8,
    shannon_entropy_bits: f32,
    contact_entropy_8a: f32,
    getis_ord_g_star_3d: f32,
}

fn record_hotspot_quadrant_and_candidate(
    quadrant: HotspotQuadrant,
    is_mapped: bool,
    metrics: ResidueHotspotMetrics,
    qc: &mut HotspotQuadrantCounts,
    surface_hotspot_candidates: &mut Vec<(f32, HotspotResidueDto<ModelAtom>)>,
) {
    match quadrant {
        HotspotQuadrant::SurfaceHotspot => {
            qc.surface_hotspot = qc.surface_hotspot.saturating_add(1);
            if is_mapped {
                surface_hotspot_candidates.push((
                    metrics.getis_ord_g_star_3d,
                    HotspotResidueDto {
                        residue_num: metrics.residue_num,
                        centroid_col_1based: metrics.centroid_col_1based,
                        aa: metrics.aa,
                        hse_up: metrics.hse_up,
                        coord_8a: metrics.coord_8a,
                        shannon_entropy_bits: (metrics.shannon_entropy_bits * 1000.0).round()
                            / 1000.0,
                        contact_entropy_8a: (metrics.contact_entropy_8a * 1000.0).round() / 1000.0,
                    },
                ));
            }
        }
        HotspotQuadrant::BuriedCore => qc.buried_core = qc.buried_core.saturating_add(1),
        HotspotQuadrant::SurfaceMutable => {
            qc.surface_mutable = qc.surface_mutable.saturating_add(1);
        }
        HotspotQuadrant::BuriedVariable => {
            qc.buried_variable = qc.buried_variable.saturating_add(1);
        }
    }
}

fn finalize_sorted_hotspots(
    mut surface_hotspot_candidates: Vec<(f32, HotspotResidueDto<ModelAtom>)>,
) -> Vec<HotspotResidueDto<ModelAtom>> {
    surface_hotspot_candidates.sort_by(|(ga, a), (gb, b)| {
        gb.total_cmp(ga)
            .then_with(|| a.contact_entropy_8a.total_cmp(&b.contact_entropy_8a))
            .then_with(|| a.shannon_entropy_bits.total_cmp(&b.shannon_entropy_bits))
            .then_with(|| a.residue_num.cmp(&b.residue_num))
    });
    surface_hotspot_candidates.truncate(MAX_REPORTED_HOTSPOTS);
    surface_hotspot_candidates
        .into_iter()
        .map(|(_, dto)| dto)
        .collect()
}

fn update_max_sap_center(
    input: &HseSapInput<'_>,
    idx: usize,
    sap_globular: bool,
    sap_val: f32,
    max_sap_8a: &mut f32,
) {
    let excluded =
        is_mask_set(input.quaternary_interface_mask, idx) || input.is_surface_excluded_atom(idx);
    if excluded || !sap_globular {
        return;
    }
    if input
        .residues
        .and_then(|s| s.get(idx).copied())
        .is_some_and(pvault_core::is_sap_hydrophobic_patch_center)
    {
        *max_sap_8a = max_sap_8a.max(sap_val);
    }
}

#[derive(Copy, Clone)]
struct SpatialSummaryBuildCtx<'a> {
    frames: &'a [ResidueHseFrame],
    map_buf: &'a EntropyMappingBuffer,
    morans_i_8a: Option<f32>,
    input: &'a HseSapInput<'a>,
    atom_to_centroid_col: Option<&'a [Option<CentroidCol1>]>,
    sap_out: &'a SapSurfaceOutcome,
    q_masks: &'a HseQualityMasks,
}

fn build_spatial_summary_and_hotspots(
    ctx: &SpatialSummaryBuildCtx<'_>,
    cys_audit: CysAuditOutcome,
) -> (
    Vec<ResidueSpatialHotspot>,
    SpatialConservationSummaryDto<ModelAtom>,
) {
    let n = ctx.frames.len();
    let spatial_tier = SpatialConservationTier::from_morans_i(ctx.morans_i_8a);
    let mut residues = Vec::with_capacity(n);
    let mut quadrant_counts = HotspotQuadrantCounts::default();
    let mut surface_hotspot_candidates = Vec::new();
    let mut max_sap_8a = 0.0f32;
    let mut sum_coord_8a = 0u32;
    let mut sum_hse_up = 0u32;
    let mut included_count = 0u32;

    let (input, sap_out) = (ctx.input, ctx.sap_out);
    for (i, frame) in ctx.frames.iter().enumerate() {
        let residue_idx = u16::try_from(i).unwrap_or(u16::MAX);
        let (up, down, c8) = (frame.up, frame.down, frame.c8);
        let exp = resolve_residue_entropies(ctx.map_buf, i);
        let quadrant = HotspotQuadrant::classify_getis_ord_g_star(exp.getis_ord_g_star_3d, up);
        let sap_val = (sap_out.sap_scores.get(i).copied().unwrap_or(0.0) * 1000.0).round() / 1000.0;

        if let Some(residue_pos1) = input.atom_pos1_opt(i) {
            if ctx.q_masks.is_folded_core_atom(input, i) {
                if ctx.map_buf.mapped_count == 0 || exp.is_mapped {
                    let centroid_col_1based = ctx
                        .atom_to_centroid_col
                        .and_then(|cols| cols.get(i).copied().flatten());
                    let aa = input
                        .residues
                        .and_then(|seq| seq.get(i).map(|r| char::from(r.to_ascii_upper())));
                    record_hotspot_quadrant_and_candidate(
                        quadrant,
                        exp.is_mapped,
                        ResidueHotspotMetrics {
                            residue_num: residue_pos1,
                            centroid_col_1based,
                            aa,
                            hse_up: up,
                            coord_8a: c8,
                            shannon_entropy_bits: exp.shannon_entropy_1d,
                            contact_entropy_8a: exp.contact_entropy_8a,
                            getis_ord_g_star_3d: exp.getis_ord_g_star_3d,
                        },
                        &mut quadrant_counts,
                        &mut surface_hotspot_candidates,
                    );
                }
                sum_coord_8a += u32::from(c8);
                sum_hse_up += u32::from(up);
                included_count += 1;
            }
            let sap_globular = sap_out.sap_globular_flags.get(i).copied().unwrap_or(false);
            update_max_sap_center(input, i, sap_globular, sap_val, &mut max_sap_8a);
        }

        residues.push(ResidueSpatialHotspot {
            residue_idx,
            hse_up: up,
            hse_down: down,
            coord_8a: c8,
            coord_10a: up.saturating_add(down),
            shannon_entropy_bits: exp.shannon_entropy_1d,
            contact_entropy_8a: exp.contact_entropy_8a,
            quadrant,
            sap_8a: sap_val,
            cys_redox_state: cys_audit.per_residue_state.get(i).copied().flatten(),
        });
    }

    let top_surface_hotspots = finalize_sorted_hotspots(surface_hotspot_candidates);
    let summary = assemble_spatial_summary_dto(
        SpatialSummaryAssembleInput {
            morans_i_8a: ctx.morans_i_8a,
            spatial_tier,
            sum_coord_8a,
            sum_hse_up,
            included_count,
            quadrant_counts,
            top_surface_hotspots,
            max_sap_8a,
        },
        ctx.sap_out,
        cys_audit,
    );
    (residues, summary)
}

struct SpatialSummaryAssembleInput {
    morans_i_8a: Option<f32>,
    spatial_tier: SpatialConservationTier,
    sum_coord_8a: u32,
    sum_hse_up: u32,
    included_count: u32,
    quadrant_counts: HotspotQuadrantCounts,
    top_surface_hotspots: Vec<HotspotResidueDto<ModelAtom>>,
    max_sap_8a: f32,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Chain length n <= 65535 and sums <= 65535 * 255 = 16,711,425 < 2^24 are exact in IEEE-754 f32 mantissa"
)]
fn assemble_spatial_summary_dto(
    acc: SpatialSummaryAssembleInput,
    sap_out: &SapSurfaceOutcome,
    cys_audit: CysAuditOutcome,
) -> SpatialConservationSummaryDto<ModelAtom> {
    let (mean_coord_8a, mean_hse_up) = if acc.included_count > 0 {
        let inv_n = 1.0 / (acc.included_count as f32);
        (
            ((acc.sum_coord_8a as f32) * inv_n * 100.0).round() / 100.0,
            ((acc.sum_hse_up as f32) * inv_n * 100.0).round() / 100.0,
        )
    } else {
        (0.0, 0.0)
    };
    let disulfide_pairs_truncated =
        cys_audit.disulfide_pairs.len() < usize::from(cys_audit.disulfide_pairs_total_count);
    let exposed_free_cysteines_truncated = cys_audit.exposed_free_cysteines.len()
        < usize::from(cys_audit.exposed_free_cysteines_total_count);
    SpatialConservationSummaryDto {
        morans_i_8a: acc.morans_i_8a.map(|v| (v * 1000.0).round() / 1000.0),
        spatial_tier: acc.spatial_tier,
        mean_coord_8a,
        mean_hse_up,
        quadrant_counts: acc.quadrant_counts,
        top_surface_hotspots: acc.top_surface_hotspots,
        max_sap_8a: acc.max_sap_8a,
        folded_surface_residues_count: sap_out.folded_surface_residues_count,
        disulfide_pairs: cys_audit.disulfide_pairs,
        disulfide_pairs_total_count: cys_audit.disulfide_pairs_total_count,
        disulfide_pairs_truncated,
        interchain_disulfide_cysteines_count: cys_audit.interchain_disulfide_cysteines_count,
        exposed_free_cysteines: cys_audit.exposed_free_cysteines,
        exposed_free_cysteines_total_count: cys_audit.exposed_free_cysteines_total_count,
        exposed_free_cysteines_truncated,
        buried_free_cysteines_count: cys_audit.buried_free_cysteines_count,
        buried_free_cysteine_positions: cys_audit.buried_free_cysteine_positions,
        metal_coordinated_cysteines_count: cys_audit.metal_coordinated_cysteines_count,
        metal_coordinated_residues: cys_audit.metal_coordinated_residues,
        ambiguous_cryoem_disulfide_pairs: cys_audit.ambiguous_cryoem_disulfide_pairs,
        ambiguous_cryoem_disulfide_cysteines_count: cys_audit
            .ambiguous_cryoem_disulfide_cysteines_count,
        protected_interface_residues_count: sap_out.protected_interface_residues_count,
        structure_accession: None,
    }
}

/// Evaluates per-residue $8.0\text{ \AA}$ contact-averaged Shannon entropy ($\bar{H}_{8\text{\AA}}$),
/// $10.0\text{ \AA}$ Half-Sphere Exposure (`hse_up` with equatorial-inclusive `dot >= 0.0`,
/// `hse_down` with `dot < 0.0`; compact $10.0\text{ \AA}$ radius distinct from Hamelryck 2005's
/// $13.0\text{ \AA}$), 4-quadrant `HotspotQuadrant` classification, and whole-chain Global Moran's
/// $I_{8\text{\AA}}$ (clamped to `[-1.0, 1.0]` for non-row-standardized Gaussian spatial weights).
///
/// Equivalent to [`compute_spatial_conservation_hse_and_sap`] with `residues = None`.
#[must_use]
pub fn compute_spatial_conservation_and_hse(
    atoms: &[BackboneResidueAtoms],
    col_entropies: Option<&[f32]>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
    compute_spatial_conservation_hse_and_sap(atoms, None, col_entropies)
}

/// Evaluates per-residue $8.0\text{ \AA}$ contact-averaged Shannon entropy ($\bar{H}_{8\text{\AA}}$),
/// $10.0\text{ \AA}$ Half-Sphere Exposure (`hse_up`, `hse_down`), `HotspotQuadrant`, $8.0\text{ \AA}$
/// Spatial Aggregation Propensity (`SAP-8Å`), and 3D Cysteine Disulfide vs. Exposed Free-Thiol (`-SH`)
/// redox classification (`INV-CYS-DISULFIDE-EXPOSED-3D-1`).
#[must_use]
pub fn compute_spatial_conservation_hse_and_sap(
    atoms: &[BackboneResidueAtoms],
    residues: Option<&[Residue]>,
    col_entropies: Option<&[f32]>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
    compute_spatial_conservation_hse_sap_with_input(&HseSapInput {
        residues,
        col_entropies,
        ..HseSapInput::new(atoms)
    })
}

/// Evaluates per-residue 3D spatial conservation, `HSE-up`/`HSE-down`, `SAP-8Å`, 3D Cysteine redox state,
/// and quaternary interface masking (`RM-116`).
#[inline]
#[must_use]
pub fn compute_spatial_conservation_hse_sap_with_input(
    input: &HseSapInput<'_>,
) -> (
    Vec<ResidueSpatialHotspot>,
    SpatialConservationSummaryDto<Construct>,
) {
    compute_spatial_conservation_hse_sap_in(input)
}

/// Frame-generic variant of [`compute_spatial_conservation_hse_sap_with_input`] emitting
/// [`SpatialConservationSummaryDto<S>`] (`ModelAtom` prior to projection, `Canonical` on `.p3d`
/// geometry reports, or `Construct` on direct construct coordinates).
///
/// Uses a $10.0\text{ \AA}$ HSE cutoff (`d_sq <= 100.0`, equatorial-inclusive `dot >= 0.0` for
/// `hse_up`) and clamps Global Moran's $I_{8\text{\AA}}$ to `[-1.0, 1.0]` to bound spectral
/// excursions from non-row-standardized Gaussian edge weights.
#[must_use]
pub fn compute_spatial_conservation_hse_sap_in<S>(
    input: &HseSapInput<'_>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto<S>) {
    compute_spatial_conservation_hse_sap_in_with_centroid_cols(input, None)
}

/// Variant of [`compute_spatial_conservation_hse_sap_in`] accepting an optional per-atom
/// `0..atoms.len()` mapping onto 1-based cluster centroid columns (`CentroidCol1`) so
/// `top_surface_hotspots` unambiguously links structure `residue_num` to `centroid_col_1based`
/// (`INV-LANE-A-1`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Chain length mapped_count <= 65535 < 2^53 is exact in f64; clamped Moran's I in [-1, 1] narrows safely to f32"
)]
pub fn compute_spatial_conservation_hse_sap_in_with_centroid_cols<S>(
    input: &HseSapInput<'_>,
    atom_to_centroid_col: Option<&[Option<CentroidCol1>]>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto<S>) {
    let atoms = input.atoms;
    let n = atoms.len();
    if n == 0 {
        return (Vec::new(), SpatialConservationSummaryDto::empty());
    }

    let canon_gaps = canonicalize_polymer_gap_runs(input.polymer_gap_runs, n);
    let canon_input = HseSapInput {
        polymer_gap_runs: canon_gaps.as_ref(),
        ..*input
    };
    let input = &canon_input;

    let mut frames = build_hse_frames(atoms);
    let q_masks = HseQualityMasks::for_input(input, n);
    let folded_core_mask: Option<Vec<bool>> =
        (input.col_entropies.is_some() && q_masks.needs_folded_core_mask(input)).then(|| {
            (0..n)
                .map(|i| q_masks.is_folded_core_atom(input, i))
                .collect()
        });
    let mut map_buf =
        init_entropy_mapping_with_mask(n, input.col_entropies, folded_core_mask.as_deref());

    let (moran_num, moran_w_sum) = if map_buf.mapped_count == 0 {
        accumulate_hse_with_hook_for_mask(&mut frames, input.excised_atom_mask, |_, _, _, _, _| {});
        (0.0f64, 0.0f64)
    } else {
        accumulate_hse_and_coord_8a_mapped_for_mask(
            &mut frames,
            &mut map_buf,
            input.excised_atom_mask,
        )
    };

    let morans_i_8a = if map_buf.mapped_count >= 3 && moran_w_sum > 1e-6 && map_buf.var_sum > 1e-6 {
        let raw_i = ((map_buf.mapped_count as f64) / moran_w_sum) * (moran_num / map_buf.var_sum);
        raw_i.is_finite().then(|| raw_i.clamp(-1.0, 1.0) as f32)
    } else {
        None
    };

    let cys_audit = audit_3d_cysteines_with_mask(input, &frames, q_masks.predicted_modeled_mask());
    let sap_out = compute_sap_surface_only(
        input,
        &frames,
        &cys_audit.per_residue_state,
        cys_audit.metal_coordinated_cysteines_count > 0,
        &q_masks,
    );
    let (hotspots, summary) = build_spatial_summary_and_hotspots(
        &SpatialSummaryBuildCtx {
            frames: &frames,
            map_buf: &map_buf,
            morans_i_8a,
            input,
            atom_to_centroid_col,
            sap_out: &sap_out,
            q_masks: &q_masks,
        },
        cys_audit,
    );
    (hotspots, summary.reinterpret_coord_mode())
}
