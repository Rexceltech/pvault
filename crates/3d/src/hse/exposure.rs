//! Outward Sidechain Unit Vectors (`INV-HSE-HEMISPHERE-ORTHONORMAL`), `CaBlockAabb`-Pruned
//! $10.0\text{ \AA}$ Half-Sphere Exposure (`d_sq <= 100.0`, equatorial-inclusive `dot >= 0.0`
//! upper hemisphere; compact $10.0\text{ \AA}$ shell distinct from Hamelryck 2005's $13.0\text{ \AA}$
//! radius) & $8.0\text{ \AA}$ Spatial Conservation / Global Moran's $I_{8\text{\AA}}$ (clamped to
//! `[-1.0, 1.0]` for non-row-standardized Gaussian weights) Accumulators, Top-Level
//! `compute_spatial_conservation_*` Entrypoints, and 3D Secondary-Structure Core Gates
//! (`INV-COFACTOR-3D-HELIX-GATE-1`, `3D-15`).

use super::cys_metal::{CysAuditOutcome, audit_3d_cysteines};
use super::dto::{
    HotspotQuadrant, HotspotQuadrantCounts, HotspotResidueDto, HseSapInput, MAX_REPORTED_HOTSPOTS,
    ResidueExposure, ResidueSpatialHotspot, SpatialConservationSummaryDto, SpatialConservationTier,
};
use super::is_mask_set;
use super::sap_electrostatics::{SapSurfaceOutcome, compute_sap_surface_only};
use crate::math::{dist_sq, dot, normalize, orthogonal_unit_axis_checked, sub};
use crate::nerf::{BackboneResidueAtoms, has_peptide_bond_continuity};
use crate::state3di::{
    CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb, calc_virtual_cb, resolve_residue_cb,
};
use pvault_core::types::{
    Construct, ModelAtom, ModelAtomPos1, PolymerGapRun, Residue, canonicalize_polymer_gap_runs,
    has_gap_run_at_slice, polymer_sep_slice,
};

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
pub(super) fn accumulate_hse_span_with_hook<F>(
    i: usize,
    j_start: usize,
    frame_i: &mut ResidueHseFrame,
    tail_slice: &mut [ResidueHseFrame],
    on_8a_pair: &mut F,
) where
    F: FnMut(usize, usize, f32, f32, f32),
{
    if !crate::math::is_finite_xyz(frame_i.ca) {
        return;
    }
    let (mut up_i, mut down_i, mut c8_i) = (frame_i.up, frame_i.down, frame_i.c8);
    for (offset, frame_j) in tail_slice.iter_mut().enumerate() {
        let j = j_start + offset;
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

/// Evaluates $10.0\text{ \AA}$ `HSE-up`/`HSE-down` (`d_sq <= 100.0`, equatorial-inclusive `dot >= 0.0`)
/// and $8.0\text{ \AA}$ coordination counts in a single `CaBlockAabb`-pruned upper-triangle pass.
#[inline]
pub(super) fn accumulate_hse_with_hook<F>(frames: &mut [ResidueHseFrame], mut on_8a_pair: F)
where
    F: FnMut(usize, usize, f32, f32, f32),
{
    let n = frames.len();
    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            let (head, tail) = frames.split_at_mut(i + 1);
            accumulate_hse_span_with_hook(i, i + 1, &mut head[i], tail, &mut on_8a_pair);
        }
        return;
    }

    let blocks = CaBlockAabb::from_points_with(frames, |f| f.ca);
    for i in 0..n {
        let (head, tail) = frames.split_at_mut(i + 1);
        let frame_i = &mut head[i];
        if !crate::math::is_finite_xyz(frame_i.ca) {
            continue;
        }
        for (b, blk) in blocks.iter().enumerate().skip((i + 1) / CA_BLOCK_LEN) {
            if blk.min_dist_sq_to_point(frame_i.ca) > 100.0 {
                continue;
            }
            let j_start = (b * CA_BLOCK_LEN).max(i + 1);
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
            let tail_sub = &mut tail[(j_start - (i + 1))..(j_end - (i + 1))];
            accumulate_hse_span_with_hook(i, j_start, frame_i, tail_sub, &mut on_8a_pair);
        }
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
    pub(super) weighted_h_sum: Vec<f32>,
    pub(super) weight_sum: Vec<f32>,
    pub(super) mapped_count: usize,
    pub(super) mean_h: f32,
    pub(super) var_sum: f32,
}

#[cfg(test)]
#[inline]
pub(super) fn init_entropy_mapping(
    n: usize,
    col_entropies: Option<&[f32]>,
) -> EntropyMappingBuffer {
    init_entropy_mapping_with_mask(n, col_entropies, None)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Chain length mapped_count <= 65535 < 2^24 is exact in IEEE-754 f32 mantissa"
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
    let mut mapped_count = 0usize;
    let mut sum_h = 0.0f32;

    for i in 0..n {
        let mask_ok = mapped_mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
        if mask_ok && let Some(raw) = col_slice.get(i).copied().filter(|h| h.is_finite()) {
            let h = raw.clamp(0.0, 4.321_928);
            entropies.push(h);
            has_h.push(true);
            weighted_h_sum.push(h);
            weight_sum.push(1.0);
            mapped_count += 1;
            sum_h += h;
        } else {
            entropies.push(2.30);
            has_h.push(false);
            weighted_h_sum.push(0.0);
            weight_sum.push(0.0);
        }
    }
    let mean_h = if mapped_count > 0 {
        sum_h / (mapped_count as f32)
    } else {
        0.0
    };
    let var_sum: f32 = (0..n)
        .filter(|&i| has_h[i])
        .map(|i| (entropies[i] - mean_h).powi(2))
        .sum();
    EntropyMappingBuffer {
        entropies,
        has_h,
        weighted_h_sum,
        weight_sum,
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
    moran_acc: &mut (f32, f32),
) {
    let i_mapped = map_buf.has_h[i];
    let j_mapped = map_buf.has_h[j];
    if i_mapped || j_mapped {
        let w = (-d_sq / 36.0).exp();
        let h_i = map_buf.entropies[i];
        let h_j = map_buf.entropies[j];
        if j_mapped {
            map_buf.weighted_h_sum[i] += w * h_j;
            map_buf.weight_sum[i] += w;
        }
        if i_mapped {
            map_buf.weighted_h_sum[j] += w * h_i;
            map_buf.weight_sum[j] += w;
        }
        if i_mapped && j_mapped {
            moran_acc.0 += 2.0 * w * (h_i - map_buf.mean_h) * (h_j - map_buf.mean_h);
            moran_acc.1 += 2.0 * w;
        }
    }
}

#[inline]
pub(super) fn accumulate_hse_and_coord_8a_mapped(
    frames: &mut [ResidueHseFrame],
    map_buf: &mut EntropyMappingBuffer,
) -> (f32, f32) {
    let mut moran_acc = (0.0f32, 0.0f32);
    accumulate_hse_with_hook(frames, |i, j, d_sq, _, _| {
        accumulate_entropy_8a_pair(i, j, d_sq, map_buf, &mut moran_acc);
    });
    moran_acc
}

#[inline]
pub(super) fn resolve_residue_entropies(
    map_buf: &EntropyMappingBuffer,
    i: usize,
) -> ResidueExposure {
    let (h8, is_mapped) = if map_buf.mapped_count == 0 {
        (2.30, false)
    } else if map_buf.weight_sum[i] > 0.0 {
        (
            (map_buf.weighted_h_sum[i] / map_buf.weight_sum[i]).clamp(0.0, 4.321_928),
            map_buf.has_h[i],
        )
    } else {
        (2.30, map_buf.has_h[i])
    };
    ResidueExposure {
        contact_entropy_8a: h8,
        shannon_entropy_1d: if is_mapped { map_buf.entropies[i] } else { h8 },
        is_mapped,
    }
}

#[derive(Copy, Clone)]
struct ResidueHotspotMetrics {
    residue_num: ModelAtomPos1,
    hse_up: u8,
    coord_8a: u8,
    shannon_entropy_bits: f32,
    contact_entropy_8a: f32,
}

fn record_hotspot_quadrant_and_candidate(
    quadrant: HotspotQuadrant,
    is_mapped: bool,
    metrics: ResidueHotspotMetrics,
    quadrant_counts: &mut HotspotQuadrantCounts,
    surface_hotspot_candidates: &mut Vec<HotspotResidueDto<ModelAtom>>,
) {
    match quadrant {
        HotspotQuadrant::SurfaceHotspot => {
            quadrant_counts.surface_hotspot = quadrant_counts.surface_hotspot.saturating_add(1);
            if is_mapped {
                surface_hotspot_candidates.push(HotspotResidueDto {
                    residue_num: metrics.residue_num,
                    hse_up: metrics.hse_up,
                    coord_8a: metrics.coord_8a,
                    shannon_entropy_bits: (metrics.shannon_entropy_bits * 1000.0).round() / 1000.0,
                    contact_entropy_8a: (metrics.contact_entropy_8a * 1000.0).round() / 1000.0,
                });
            }
        }
        HotspotQuadrant::BuriedCore => {
            quadrant_counts.buried_core = quadrant_counts.buried_core.saturating_add(1);
        }
        HotspotQuadrant::SurfaceMutable => {
            quadrant_counts.surface_mutable = quadrant_counts.surface_mutable.saturating_add(1);
        }
        HotspotQuadrant::BuriedVariable => {
            quadrant_counts.buried_variable = quadrant_counts.buried_variable.saturating_add(1);
        }
    }
}

fn finalize_sorted_hotspots(surface_hotspot_candidates: &mut Vec<HotspotResidueDto<ModelAtom>>) {
    surface_hotspot_candidates.sort_by(|a, b| {
        a.contact_entropy_8a
            .total_cmp(&b.contact_entropy_8a)
            .then_with(|| a.shannon_entropy_bits.total_cmp(&b.shannon_entropy_bits))
            .then_with(|| a.residue_num.cmp(&b.residue_num))
    });
    surface_hotspot_candidates.truncate(MAX_REPORTED_HOTSPOTS);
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

#[expect(
    clippy::cast_precision_loss,
    reason = "Chain length n <= 65535 and sums <= 65535 * 255 = 16,711,425 < 2^24 are exact in IEEE-754 f32 mantissa"
)]
fn build_spatial_summary_and_hotspots(
    frames: &[ResidueHseFrame],
    map_buf: &EntropyMappingBuffer,
    morans_i_8a: Option<f32>,
    input: &HseSapInput<'_>,
    sap_out: &SapSurfaceOutcome,
    cys_audit: CysAuditOutcome,
) -> (
    Vec<ResidueSpatialHotspot>,
    SpatialConservationSummaryDto<ModelAtom>,
) {
    let n = frames.len();
    let spatial_tier = SpatialConservationTier::from_morans_i(morans_i_8a);
    let mut residues = Vec::with_capacity(n);
    let mut quadrant_counts = HotspotQuadrantCounts::default();
    let mut surface_hotspot_candidates = Vec::new();
    let mut max_sap_8a = 0.0f32;
    let mut sum_coord_8a = 0u32;
    let mut sum_hse_up = 0u32;
    let mut included_count = 0u32;

    for (i, frame) in frames.iter().enumerate() {
        let residue_idx = u16::try_from(i).unwrap_or(u16::MAX);
        let (up, down, c8) = (frame.up, frame.down, frame.c8);
        let exp = resolve_residue_entropies(map_buf, i);
        let quadrant = HotspotQuadrant::classify_pooled(
            exp.contact_entropy_8a,
            exp.shannon_entropy_1d,
            c8,
            up,
        );
        let sap_val = (sap_out.sap_scores.get(i).copied().unwrap_or(0.0) * 1000.0).round() / 1000.0;

        if let Some(residue_pos1) = input.atom_pos1_opt(i) {
            record_hotspot_quadrant_and_candidate(
                quadrant,
                exp.is_mapped,
                ResidueHotspotMetrics {
                    residue_num: residue_pos1,
                    hse_up: up,
                    coord_8a: c8,
                    shannon_entropy_bits: exp.shannon_entropy_1d,
                    contact_entropy_8a: exp.contact_entropy_8a,
                },
                &mut quadrant_counts,
                &mut surface_hotspot_candidates,
            );
            let sap_globular = sap_out.sap_globular_flags.get(i).copied().unwrap_or(false);
            update_max_sap_center(input, i, sap_globular, sap_val, &mut max_sap_8a);
            sum_coord_8a += u32::from(c8);
            sum_hse_up += u32::from(up);
            included_count += 1;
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

    finalize_sorted_hotspots(&mut surface_hotspot_candidates);

    let (mean_coord_8a, mean_hse_up) = if included_count > 0 {
        let inv_n = 1.0 / (included_count as f32);
        (
            ((sum_coord_8a as f32) * inv_n * 100.0).round() / 100.0,
            ((sum_hse_up as f32) * inv_n * 100.0).round() / 100.0,
        )
    } else {
        (0.0, 0.0)
    };
    let summary = SpatialConservationSummaryDto {
        morans_i_8a: morans_i_8a.map(|v| (v * 1000.0).round() / 1000.0),
        spatial_tier,
        mean_coord_8a,
        mean_hse_up,
        quadrant_counts,
        top_surface_hotspots: surface_hotspot_candidates,
        max_sap_8a,
        folded_surface_residues_count: sap_out.folded_surface_residues_count,
        disulfide_pairs: cys_audit.disulfide_pairs,
        disulfide_pairs_total_count: cys_audit.disulfide_pairs_total_count,
        interchain_disulfide_cysteines_count: cys_audit.interchain_disulfide_cysteines_count,
        exposed_free_cysteines: cys_audit.exposed_free_cysteines,
        exposed_free_cysteines_total_count: cys_audit.exposed_free_cysteines_total_count,
        buried_free_cysteines_count: cys_audit.buried_free_cysteines_count,
        metal_coordinated_cysteines_count: cys_audit.metal_coordinated_cysteines_count,
        metal_coordinated_residues: cys_audit.metal_coordinated_residues,
        ambiguous_cryoem_disulfide_pairs: cys_audit.ambiguous_cryoem_disulfide_pairs,
        ambiguous_cryoem_disulfide_cysteines_count: cys_audit
            .ambiguous_cryoem_disulfide_cysteines_count,
        protected_interface_residues_count: sap_out.protected_interface_residues_count,
        structure_accession: None,
    };

    (residues, summary)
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
#[expect(
    clippy::cast_precision_loss,
    reason = "Chain length mapped_count <= 65535 < 2^24 is exact in IEEE-754 f32 mantissa"
)]
pub fn compute_spatial_conservation_hse_sap_in<S>(
    input: &HseSapInput<'_>,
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
    let ref_segment_mask: Option<Vec<bool>> = matches!(
        input.coord_mode,
        super::dto::HseCoordinateMode::RefSegmentRebased { .. }
    )
    .then(|| (0..n).map(|i| input.includes_atom(i)).collect());
    let mut map_buf =
        init_entropy_mapping_with_mask(n, input.col_entropies, ref_segment_mask.as_deref());

    let (moran_num, moran_w_sum) = if map_buf.mapped_count == 0 {
        accumulate_hse_and_coord_8a_unmapped(&mut frames);
        (0.0f32, 0.0f32)
    } else {
        accumulate_hse_and_coord_8a_mapped(&mut frames, &mut map_buf)
    };

    let morans_i_8a = if map_buf.mapped_count >= 3 && moran_w_sum > 1e-6 && map_buf.var_sum > 1e-6 {
        let raw_i = ((map_buf.mapped_count as f32) / moran_w_sum) * (moran_num / map_buf.var_sum);
        Some(raw_i.clamp(-1.0, 1.0))
    } else {
        None
    };

    let cys_audit = audit_3d_cysteines(input, &frames);
    let sap_out = compute_sap_surface_only(
        input,
        &frames,
        &cys_audit.per_residue_state,
        cys_audit.metal_coordinated_cysteines_count > 0,
    );
    let (hotspots, summary) = build_spatial_summary_and_hotspots(
        &frames,
        &map_buf,
        morans_i_8a,
        input,
        &sap_out,
        cys_audit,
    );
    (hotspots, summary.reinterpret_coord_mode())
}

const CA_CONTIGUOUS_DIST_SQ_MAX: f32 = 4.5 * 4.5;

#[inline]
pub(super) fn is_peptide_window_contiguous(
    atoms: &[BackboneResidueAtoms],
    start: usize,
    end_inclusive: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    if gap_runs.is_empty() {
        (start..end_inclusive).all(|k| {
            dist_sq(atoms[k].ca, atoms[k + 1].ca) <= CA_CONTIGUOUS_DIST_SQ_MAX
                && has_peptide_bond_continuity(&atoms[k], &atoms[k + 1])
        })
    } else {
        (start..end_inclusive).all(|k| {
            !has_gap_run_at_slice(gap_runs, k + 1)
                && dist_sq(atoms[k].ca, atoms[k + 1].ca) <= CA_CONTIGUOUS_DIST_SQ_MAX
                && has_peptide_bond_continuity(&atoms[k], &atoms[k + 1])
        })
    }
}

#[inline]
fn is_alpha_helical_i_i4_segment_canonical(
    atoms: &[BackboneResidueAtoms],
    start_idx: usize,
    canon_gap_runs: &[PolymerGapRun],
) -> bool {
    if start_idx + 4 >= atoms.len() {
        return false;
    }
    let d3 = sub(atoms[start_idx + 3].ca, atoms[start_idx].ca);
    let d3_sq = dot(d3, d3);
    let d4 = sub(atoms[start_idx + 4].ca, atoms[start_idx].ca);
    let d4_sq = dot(d4, d4);
    (20.25..=33.64).contains(&d3_sq)
        && (25.00..=46.24).contains(&d4_sq)
        && is_peptide_window_contiguous(atoms, start_idx, start_idx + 4, canon_gap_runs)
}

/// Returns `true` if the 5-residue segment `start_idx ..= start_idx + 4` has canonical
/// $\alpha$-helical backbone $C_\alpha$ geometry ($d_{C_\alpha}(i, i+3)^2 \in [20.25, 33.64]\text{ \AA}^2$
/// and $d_{C_\alpha}(i, i+4)^2 \in [25.00, 46.24]\text{ \AA}^2$, i.e. $4.5..5.8\text{ \AA}$ and $5.0..6.8\text{ \AA}$)
/// **and** zero internal peptide breaks (`INV-COFACTOR-3D-HELIX-GATE-1`, `INV-POLYMER-SEP-AND-3DI-BREAK-BIJECTION-3`).
#[inline]
#[must_use]
pub fn is_alpha_helical_i_i4_segment(atoms: &[BackboneResidueAtoms], start_idx: usize) -> bool {
    is_alpha_helical_i_i4_segment_canonical(atoms, start_idx, &[])
}

/// Polymer-gap-aware variant of [`is_alpha_helical_i_i4_segment`].
#[inline]
#[must_use]
pub fn is_alpha_helical_i_i4_segment_with_gaps(
    atoms: &[BackboneResidueAtoms],
    start_idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    is_alpha_helical_i_i4_segment_canonical(atoms, start_idx, canon_gaps.as_ref())
}

/// Returns `true` if 0-based `idx` belongs to any overlapping 5-residue $\alpha$-helical segment.
#[inline]
#[must_use]
pub fn is_residue_in_alpha_helix_3d(atoms: &[BackboneResidueAtoms], idx: usize) -> bool {
    is_residue_in_alpha_helix_3d_with_gaps(atoms, idx, &[])
}

/// Polymer-gap-aware variant of [`is_residue_in_alpha_helix_3d`].
#[inline]
#[must_use]
pub fn is_residue_in_alpha_helix_3d_with_gaps(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    if idx >= atoms.len() {
        return false;
    }
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    let canon_slice = canon_gaps.as_ref();
    (idx.saturating_sub(4)..=idx)
        .any(|h| is_alpha_helical_i_i4_segment_canonical(atoms, h, canon_slice))
}

/// Closed residue-sequence context for Kabsch–Sander (1983) DSSP secondary-structure evaluation
/// (`INV-LANE1-DSSP-PROLINE-2`).
#[derive(Copy, Clone, Debug)]
pub enum DsspResidueContext<'a> {
    /// Residue identities are supplied; Proline (`Residue::P`) is physically excluded from
    /// backbone amide `N-H` H-bond donation (Kabsch & Sander 1983).
    WithResidues(&'a [Residue]),
    /// Backbone-only geometry without sequence identities (legacy fallback; cannot exclude Proline).
    BackboneOnly,
}

impl<'a> DsspResidueContext<'a> {
    #[inline]
    #[must_use]
    pub const fn as_option(self) -> Option<&'a [Residue]> {
        match self {
            Self::WithResidues(res) => Some(res),
            Self::BackboneOnly => None,
        }
    }
}

/// Returns `true` if residue `idx` belongs to an $\alpha$-helix or paired $\beta$-sheet secondary-structure
/// core (exact Kabsch & Sander 1983 H-bond DSSP) that must be protected from `SERp` surface-entropy
/// reduction mutagenesis (`3D-15`, Derewenda 2004/2011).
///
/// **Limitation**: Without residue identities, Proline amide `N-H` exclusion cannot be enforced.
/// Callers that hold `residues` should prefer [`is_helical_or_sheet_core_with_residues_and_gaps`]
/// (or call [`crate::dssp::compute_dssp_secondary_structure_with_gaps`] once per chain in $O(N)$ expected time).
#[inline]
#[must_use]
pub fn is_helical_or_sheet_core(atoms: &[BackboneResidueAtoms], idx: usize) -> bool {
    is_helical_or_sheet_core_canonical(atoms, DsspResidueContext::BackboneOnly, idx, &[])
}

#[inline]
pub(super) fn is_helical_or_sheet_core_canonical(
    atoms: &[BackboneResidueAtoms],
    ctx: DsspResidueContext<'_>,
    idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    if idx >= atoms.len() {
        return false;
    }
    crate::dssp::compute_dssp_secondary_structure_with_gaps(atoms, ctx.as_option(), gap_runs)
        .is_core(idx)
}

/// Polymer-gap-aware variant of [`is_helical_or_sheet_core`] (`INV-POLYMER-SEP-AND-3DI-BREAK-BIJECTION-3`).
///
/// **Limitation**: Without residue identities, Proline amide `N-H` exclusion cannot be enforced;
/// prefer [`is_helical_or_sheet_core_with_residues_and_gaps`] whenever sequence identities are available.
#[inline]
#[must_use]
pub fn is_helical_or_sheet_core_with_gaps(
    atoms: &[BackboneResidueAtoms],
    idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    is_helical_or_sheet_core_canonical(
        atoms,
        DsspResidueContext::BackboneOnly,
        idx,
        canon_gaps.as_ref(),
    )
}

/// Residue- and polymer-gap-aware Kabsch–Sander (1983) DSSP core predicate (`INV-LANE1-DSSP-PROLINE-2`),
/// passing `Some(residues)` so Proline residues never fabricate physically impossible amide `N-H`
/// hydrogen-bond donors.
#[inline]
#[must_use]
pub fn is_helical_or_sheet_core_with_residues_and_gaps(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    idx: usize,
    gap_runs: &[PolymerGapRun],
) -> bool {
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, atoms.len());
    is_helical_or_sheet_core_canonical(
        atoms,
        DsspResidueContext::WithResidues(residues),
        idx,
        canon_gaps.as_ref(),
    )
}

/// Finds the closest 0-based index of a sequence-distant 3rd divalent metal-coordinating residue
/// (`Cys, His, Asp, Glu`) when `start_idx ..= start_idx + 4` is an $\alpha$-helical `H-x(3)-H` dyad
/// (`INV-WAVE3-METAL-COORD-3D-1`, `INV-WAVE5-HX3H-3D-ONLY-1`).
#[inline]
#[must_use]
pub fn find_3d_third_metal_ligand_near_hx3h(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
) -> Option<usize> {
    find_3d_third_metal_ligand_near_hx3h_masked(atoms, residues, start_idx, None)
}

/// Construct-crop-aware variant of [`find_3d_third_metal_ligand_near_hx3h`].
#[inline]
#[must_use]
pub fn find_3d_third_metal_ligand_near_hx3h_masked(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
    excised_atom_mask: Option<&[bool]>,
) -> Option<usize> {
    find_3d_third_metal_ligand_near_hx3h_with_gaps(
        atoms,
        residues,
        start_idx,
        excised_atom_mask,
        &[],
    )
}

/// Polymer-gap-aware variant of [`find_3d_third_metal_ligand_near_hx3h_masked`].
#[must_use]
pub fn find_3d_third_metal_ligand_near_hx3h_with_gaps(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
    excised_atom_mask: Option<&[bool]>,
    gap_runs: &[PolymerGapRun],
) -> Option<usize> {
    let n = atoms.len().min(residues.len());
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, n);
    let gap_runs = canon_gaps.as_ref();
    if start_idx + 4 >= n
        || is_mask_set(excised_atom_mask, start_idx)
        || is_mask_set(excised_atom_mask, start_idx + 4)
        || !is_alpha_helical_i_i4_segment_canonical(&atoms[..n], start_idx, gap_runs)
    {
        return None;
    }
    let cb0 = resolve_residue_cb(&atoms[start_idx]);
    let cb4 = resolve_residue_cb(&atoms[start_idx + 4]);
    let mid = [
        f32::midpoint(cb0[0], cb4[0]),
        f32::midpoint(cb0[1], cb4[1]),
        f32::midpoint(cb0[2], cb4[2]),
    ];
    let mut best: Option<(usize, f32)> = None;
    for (k, &res) in residues.iter().take(n).enumerate() {
        let sep0 = polymer_sep_slice(gap_runs, k.min(start_idx), k.max(start_idx));
        let sep4 = polymer_sep_slice(gap_runs, k.min(start_idx + 4), k.max(start_idx + 4));
        if is_mask_set(excised_atom_mask, k) || sep0 < 6 || sep4 < 6 {
            continue;
        }
        if !matches!(res, Residue::C | Residue::H | Residue::D | Residue::E) {
            continue;
        }
        let cb_k = resolve_residue_cb(&atoms[k]);
        let d0 = sub(cb_k, cb0);
        let d4 = sub(cb_k, cb4);
        if dot(d0, d0).min(dot(d4, d4)) < 3.20 * 3.20 {
            continue;
        }
        let dm = sub(cb_k, mid);
        let dm_sq = dot(dm, dm);
        if dm_sq <= 8.00 * 8.00 && best.is_none_or(|(_, b_sq)| dm_sq < b_sq) {
            best = Some((k, dm_sq));
        }
    }
    best.map(|(k, _)| k)
}

/// Returns `true` if `start_idx ..= start_idx + 4` is an $\alpha$-helical `H-x(3)-H` dyad with a 3rd ligand.
#[inline]
#[must_use]
pub fn has_3d_third_metal_ligand_near_hx3h(
    atoms: &[BackboneResidueAtoms],
    residues: &[Residue],
    start_idx: usize,
) -> bool {
    find_3d_third_metal_ligand_near_hx3h(atoms, residues, start_idx).is_some()
}
