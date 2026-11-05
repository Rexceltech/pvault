//! 3D Spatial Conservation Pooling ($\bar{H}_{8\text{\AA}}$ & Global Moran's $I_{8\text{\AA}}$) and
//! Half-Sphere Exposure (`HSE-up` / `HSE-down`) × Clade Entropy 4-Quadrant Hotspot Discovery (`RM-44`).
//!
//! Operates in a single fused upper-triangle $0 \le i < j < L$ distance pass over `BackboneResidueAtoms`
//! without `sqrt()` calls in the inner neighbor loop (`INV-CONTACT-ENTROPY-WELL-DEFINED`,
//! `INV-MORANS-I-FINITE-SYMMETRIC`, `INV-HSE-HEMISPHERE-ORTHONORMAL`).

use crate::nerf::{BackboneResidueAtoms, dot, normalize, sub};
use serde::{Deserialize, Serialize};

/// Maximum number of surface hotspots emitted in `SpatialConservationSummaryDto` (`INV-5.1`).
pub const MAX_REPORTED_HOTSPOTS: usize = 8;

/// Clade Shannon entropy threshold (in bits) separating conserved (`<= 1.2`) from variable (`> 1.2`) columns.
pub const HOTSPOT_ENTROPY_THRESHOLD_BITS: f32 = 1.20;

/// Outward upper-hemisphere $10.0\text{ \AA}$ $C_\alpha$ neighbor count threshold separating
/// solvent-exposed (`<= 10`) from buried core (`> 10`) residues.
pub const HOTSPOT_HSE_UP_THRESHOLD: u8 = 10;

/// Closed 4-variant domain ADT representing the `HSE-up × Clade Entropy (H)` protein-engineering
/// quadrant (`INV-HOTSPOT-QUADRANT-ADT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotspotQuadrant {
    /// Conserved ($H \le 1.2\text{ bits}$) + Solvent-Exposed ($\text{HSE}_{\text{up}} \le 10$):
    /// active-site pocket, catalytic triad, or protein-protein interaction (PPI) binding patch (`#f43f5e`).
    SurfaceHotspot = 1,
    /// Conserved ($H \le 1.2\text{ bits}$) + Buried ($\text{HSE}_{\text{up}} > 10$):
    /// hydrophobic folding scaffold (`#6366f1`, unsafe to mutate).
    BuriedCore = 2,
    /// Variable ($H > 1.2\text{ bits}$) + Solvent-Exposed ($\text{HSE}_{\text{up}} \le 10$):
    /// safe surface target for affinity maturation, solubility, or de-immunization (`#10b981`).
    SurfaceMutable = 3,
    /// Variable ($H > 1.2\text{ bits}$) + Buried ($\text{HSE}_{\text{up}} > 10$):
    /// epistatically coupled interior packing site (`#f59e0b`).
    BuriedVariable = 4,
}

const _: () = assert!(core::mem::size_of::<HotspotQuadrant>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HotspotQuadrant>>() == 1);

impl HotspotQuadrant {
    /// Classifies a residue from its clade Shannon entropy $H$ (bits) and outward upper-hemisphere
    /// $10.0\text{ \AA}$ neighbor count $\text{HSE}_{\text{up}}$.
    #[inline]
    #[must_use]
    pub fn classify(shannon_entropy_bits: f32, hse_up: u8) -> Self {
        let is_conserved = shannon_entropy_bits <= HOTSPOT_ENTROPY_THRESHOLD_BITS;
        let is_exposed = hse_up <= HOTSPOT_HSE_UP_THRESHOLD;
        match (is_conserved, is_exposed) {
            (true, true) => Self::SurfaceHotspot,
            (true, false) => Self::BuriedCore,
            (false, true) => Self::SurfaceMutable,
            (false, false) => Self::BuriedVariable,
        }
    }

    /// Classifies a residue using its 3D-pooled $8.0\text{ \AA}$ spatial neighborhood entropy
    /// $\bar{H}_{8\text{\AA}}$ (`contact_entropy_8a`), falling back to 1D `shannon_entropy_bits`
    /// only when the residue has zero spatial neighbors in the $8.0\text{ \AA}$ sphere (`coord_8a == 0`).
    #[inline]
    #[must_use]
    pub fn classify_pooled(
        contact_entropy_8a: f32,
        shannon_entropy_bits: f32,
        coord_8a: u8,
        hse_up: u8,
    ) -> Self {
        let effective_entropy = if coord_8a > 0 && contact_entropy_8a.is_finite() {
            contact_entropy_8a
        } else {
            shannon_entropy_bits
        };
        Self::classify(effective_entropy, hse_up)
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn from_u8_lossy(raw: u8) -> Self {
        match raw {
            1 => Self::SurfaceHotspot,
            2 => Self::BuriedCore,
            4 => Self::BuriedVariable,
            _ => Self::SurfaceMutable,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SurfaceHotspot => "surface_hotspot",
            Self::BuriedCore => "buried_core",
            Self::SurfaceMutable => "surface_mutable",
            Self::BuriedVariable => "buried_variable",
        }
    }

    /// Returns the RGBA color (`[f32; 4]`) for `Mode 14: 3D Hotspot Quadrants (HSE × H)`.
    #[inline]
    #[must_use]
    pub const fn rgba(self) -> [f32; 4] {
        match self {
            // Crimson-Rose (#f43f5e)
            Self::SurfaceHotspot => [0.957, 0.247, 0.369, 1.0],
            // Royal Indigo (#6366f1)
            Self::BuriedCore => [0.388, 0.400, 0.945, 1.0],
            // Emerald-Teal (#10b981)
            Self::SurfaceMutable => [0.063, 0.725, 0.506, 1.0],
            // Warm Amber (#f59e0b)
            Self::BuriedVariable => [0.961, 0.620, 0.043, 1.0],
        }
    }
}

/// Closed 4-variant domain ADT categorizing whole-structure 3D spatial conservation clustering
/// via Global Moran's $I_{8\text{\AA}}$ (`INV-HOTSPOT-QUADRANT-ADT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialConservationTier {
    /// Strong 3D spatial clustering ($I_{8\text{\AA}} \ge +0.35$): localized active-site pocket or core.
    ClusteredPocket = 1,
    /// Moderate 3D spatial clustering ($+0.15 \le I_{8\text{\AA}} < +0.35$).
    ModerateGradient = 2,
    /// Diffuse or unclustered 3D conservation ($I_{8\text{\AA}} < +0.15$).
    DiffuseConservation = 3,
    /// Insufficient mapped residues ($N < 3$) or zero clade entropy variance ($N_{\text{seqs}} = 1$).
    InsufficientData = 4,
}

const _: () = assert!(core::mem::size_of::<SpatialConservationTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SpatialConservationTier>>() == 1);

impl SpatialConservationTier {
    #[inline]
    #[must_use]
    pub fn from_morans_i(morans_i_8a: Option<f32>) -> Self {
        let Some(val) = morans_i_8a else {
            return Self::InsufficientData;
        };
        if !val.is_finite() {
            return Self::InsufficientData;
        }
        if val >= 0.35 {
            Self::ClusteredPocket
        } else if val >= 0.15 {
            Self::ModerateGradient
        } else {
            Self::DiffuseConservation
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClusteredPocket => "clustered_pocket",
            Self::ModerateGradient => "moderate_gradient",
            Self::DiffuseConservation => "diffuse_conservation",
            Self::InsufficientData => "insufficient_data",
        }
    }
}

/// Per-residue 3D Half-Sphere Exposure (`HSE`) and $8.0\text{ \AA}$ contact-pooled conservation record.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidueSpatialHotspot {
    pub residue_idx: u16,
    pub hse_up: u8,
    pub hse_down: u8,
    pub coord_8a: u8,
    pub coord_10a: u8,
    pub shannon_entropy_bits: f32,
    pub contact_entropy_8a: f32,
    pub quadrant: HotspotQuadrant,
}

/// Aggregate residue counts across the four `HotspotQuadrant` categories.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotspotQuadrantCounts {
    pub surface_hotspot: u16,
    pub buried_core: u16,
    pub surface_mutable: u16,
    pub buried_variable: u16,
}

/// Compact wire DTO for a top-ranked `SurfaceHotspot` residue (`INV-5.1`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HotspotResidueDto {
    pub residue_idx: u16,
    pub residue_num: u16,
    pub hse_up: u8,
    pub coord_8a: u8,
    pub shannon_entropy_bits: f32,
    pub contact_entropy_8a: f32,
}

/// Whole-structure 3D spatial conservation & `HSE × H` hotspot summary DTO.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialConservationSummaryDto {
    pub morans_i_8a: Option<f32>,
    pub spatial_tier: SpatialConservationTier,
    pub mean_coord_8a: f32,
    pub mean_hse_up: f32,
    pub quadrant_counts: HotspotQuadrantCounts,
    pub top_surface_hotspots: Vec<HotspotResidueDto>,
}

/// Computes the outward sidechain unit direction vector $\hat{\mathbf{u}}_i$ for residue $i$
/// (`INV-HSE-HEMISPHERE-ORTHONORMAL`).
///
/// Uses $\text{normalize}(C_{\beta,i} - C_{\alpha,i})$ when $\|C_{\beta,i} - C_{\alpha,i}\|^2 > 10^{-4}$,
/// and falls back to the outward virtual $C_\alpha$-trace bisector for Glycine or $C_\alpha$-only traces.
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
    let ca = atoms[idx].ca;
    let cb_vec = sub(atoms[idx].cb, ca);
    if dot(cb_vec, cb_vec) > 1e-4 {
        return normalize(cb_vec);
    }
    if n == 1 {
        return [0.0, 1.0, 0.0];
    }
    let prev_ca = atoms[idx.saturating_sub(1)].ca;
    let next_ca = atoms[(idx + 1).min(n - 1)].ca;
    let v_prev = sub(prev_ca, ca);
    let v_next = sub(next_ca, ca);
    let bisector = [
        -(v_prev[0] + v_next[0]),
        -(v_prev[1] + v_next[1]),
        -(v_prev[2] + v_next[2]),
    ];
    if dot(bisector, bisector) > 1e-6 {
        normalize(bisector)
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[derive(Copy, Clone)]
struct ResidueHseFrame {
    ca: [f32; 3],
    unit_dir: [f32; 3],
    up: u8,
    down: u8,
    c8: u8,
}

#[inline]
fn accumulate_hse_and_coord_8a_unmapped(frames: &mut [ResidueHseFrame]) {
    for i in 0..frames.len() {
        let (head, tail) = frames.split_at_mut(i + 1);
        let frame_i = head[i];
        let (mut up_i, mut down_i, mut c8_i) = (frame_i.up, frame_i.down, frame_i.c8);
        for frame_j in tail {
            let d = sub(frame_j.ca, frame_i.ca);
            let d_sq = dot(d, d);
            if d_sq > 100.0 || d_sq <= 1e-8 {
                continue;
            }
            let up_i_inc = u8::from(dot(d, frame_i.unit_dir) >= 0.0);
            up_i = up_i.saturating_add(up_i_inc);
            down_i = down_i.saturating_add(1 - up_i_inc);
            let up_j_inc = u8::from(dot(d, frame_j.unit_dir) <= 0.0);
            frame_j.up = frame_j.up.saturating_add(up_j_inc);
            frame_j.down = frame_j.down.saturating_add(1 - up_j_inc);
            let is_8a = u8::from(d_sq <= 64.0);
            c8_i = c8_i.saturating_add(is_8a);
            frame_j.c8 = frame_j.c8.saturating_add(is_8a);
        }
        head[i].up = up_i;
        head[i].down = down_i;
        head[i].c8 = c8_i;
    }
}

#[inline]
fn accumulate_hse_and_coord_8a_mapped(
    frames: &mut [ResidueHseFrame],
    map_buf: &mut EntropyMappingBuffer,
) -> (f32, f32) {
    let n = frames.len();
    let (mut moran_num, mut moran_w_sum) = (0.0f32, 0.0f32);
    for i in 0..n {
        let (head, tail) = frames.split_at_mut(i + 1);
        let frame_i = head[i];
        let (h_i, dh_i, i_mapped) = (
            map_buf.entropies[i],
            map_buf.entropies[i] - map_buf.mean_h,
            map_buf.has_h[i],
        );
        let (mut up_i, mut down_i, mut c8_i) = (frame_i.up, frame_i.down, frame_i.c8);
        for (offset, frame_j) in tail.iter_mut().enumerate() {
            let j = i + 1 + offset;
            let d = sub(frame_j.ca, frame_i.ca);
            let d_sq = dot(d, d);
            if d_sq > 100.0 || d_sq <= 1e-8 {
                continue;
            }
            let up_i_inc = u8::from(dot(d, frame_i.unit_dir) >= 0.0);
            up_i = up_i.saturating_add(up_i_inc);
            down_i = down_i.saturating_add(1 - up_i_inc);
            let up_j_inc = u8::from(dot(d, frame_j.unit_dir) <= 0.0);
            frame_j.up = frame_j.up.saturating_add(up_j_inc);
            frame_j.down = frame_j.down.saturating_add(1 - up_j_inc);
            if d_sq <= 64.0 {
                c8_i = c8_i.saturating_add(1);
                frame_j.c8 = frame_j.c8.saturating_add(1);
                let j_mapped = map_buf.has_h[j];
                if i_mapped || j_mapped {
                    let w = (-d_sq / 36.0).exp();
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
                        moran_num += 2.0 * w * dh_i * (h_j - map_buf.mean_h);
                        moran_w_sum += 2.0 * w;
                    }
                }
            }
        }
        head[i].up = up_i;
        head[i].down = down_i;
        head[i].c8 = c8_i;
    }
    (moran_num, moran_w_sum)
}

/// Evaluates per-residue $8.0\text{ \AA}$ contact-averaged Shannon entropy ($\bar{H}_{8\text{\AA}}$),
/// $10.0\text{ \AA}$ Half-Sphere Exposure (`hse_up`, `hse_down`), 4-quadrant `HotspotQuadrant` classification,
/// and whole-chain Global Moran's $I_{8\text{\AA}}$ in a single fused upper-triangle pass ($0 \le i < j < L$).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Residue count L <= 65535 fits well within f32 mantissa precision"
)]
pub fn compute_spatial_conservation_and_hse(
    atoms: &[BackboneResidueAtoms],
    col_entropies: Option<&[f32]>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
    let n = atoms.len();
    if n == 0 {
        return (
            Vec::new(),
            SpatialConservationSummaryDto {
                morans_i_8a: None,
                spatial_tier: SpatialConservationTier::InsufficientData,
                mean_coord_8a: 0.0,
                mean_hse_up: 0.0,
                quadrant_counts: HotspotQuadrantCounts::default(),
                top_surface_hotspots: Vec::new(),
            },
        );
    }

    let mut frames: Vec<ResidueHseFrame> = (0..n)
        .map(|i| ResidueHseFrame {
            ca: atoms[i].ca,
            unit_dir: compute_outward_sidechain_unit_vector(atoms, i),
            up: 0,
            down: 0,
            c8: 0,
        })
        .collect();
    let mut map_buf = init_entropy_mapping(n, col_entropies);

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

    build_spatial_summary_and_hotspots(&frames, &map_buf, morans_i_8a)
}

struct EntropyMappingBuffer {
    entropies: Vec<f32>,
    has_h: Vec<bool>,
    weighted_h_sum: Vec<f32>,
    weight_sum: Vec<f32>,
    mapped_count: usize,
    mean_h: f32,
    var_sum: f32,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Residue count L <= 65535 fits well within f32 mantissa precision"
)]
fn init_entropy_mapping(n: usize, col_entropies: Option<&[f32]>) -> EntropyMappingBuffer {
    let Some(col_slice) = col_entropies else {
        return EntropyMappingBuffer {
            entropies: Vec::new(),
            has_h: Vec::new(),
            weighted_h_sum: Vec::new(),
            weight_sum: Vec::new(),
            mapped_count: 0,
            mean_h: 0.0,
            var_sum: 0.0,
        };
    };
    let mut entropies = Vec::with_capacity(n);
    let mut has_h = Vec::with_capacity(n);
    let mut weighted_h_sum = Vec::with_capacity(n);
    let mut weight_sum = Vec::with_capacity(n);
    let mut mapped_count = 0usize;
    let mut sum_h = 0.0f32;

    for i in 0..n {
        if let Some(raw) = col_slice.get(i).copied().filter(|h| h.is_finite()) {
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

#[expect(
    clippy::cast_precision_loss,
    reason = "Residue count L <= 65535 fits well within f32 mantissa precision"
)]
fn build_spatial_summary_and_hotspots(
    frames: &[ResidueHseFrame],
    map_buf: &EntropyMappingBuffer,
    morans_i_8a: Option<f32>,
) -> (Vec<ResidueSpatialHotspot>, SpatialConservationSummaryDto) {
    let n = frames.len();
    let entropies = &map_buf.entropies;
    let has_h = &map_buf.has_h;
    let weighted_h_sum = &map_buf.weighted_h_sum;
    let weight_sum = &map_buf.weight_sum;
    let spatial_tier = SpatialConservationTier::from_morans_i(morans_i_8a);
    let mut residues = Vec::with_capacity(n);
    let mut quadrant_counts = HotspotQuadrantCounts::default();
    let mut surface_hotspot_candidates = Vec::new();
    let mut sum_coord_8a = 0u32;
    let mut sum_hse_up = 0u32;

    for (i, frame) in frames.iter().enumerate() {
        let residue_idx = u16::try_from(i).unwrap_or(u16::MAX);
        let up = frame.up;
        let down = frame.down;
        let c8 = frame.c8;
        let c10 = up.saturating_add(down);
        let (h_8a, h_1d, is_mapped) = if map_buf.mapped_count == 0 {
            (2.30, 2.30, false)
        } else {
            let h8 = if weight_sum[i] > 0.0 {
                (weighted_h_sum[i] / weight_sum[i]).clamp(0.0, 4.321_928)
            } else {
                2.30
            };
            let mapped = has_h[i];
            let h1 = if mapped { entropies[i] } else { h8 };
            (h8, h1, mapped)
        };
        let quadrant = HotspotQuadrant::classify_pooled(h_8a, h_1d, c8, up);

        match quadrant {
            HotspotQuadrant::SurfaceHotspot => {
                quadrant_counts.surface_hotspot = quadrant_counts.surface_hotspot.saturating_add(1);
                if is_mapped {
                    surface_hotspot_candidates.push(HotspotResidueDto {
                        residue_idx,
                        residue_num: residue_idx.saturating_add(1),
                        hse_up: up,
                        coord_8a: c8,
                        shannon_entropy_bits: (h_1d * 1000.0).round() / 1000.0,
                        contact_entropy_8a: (h_8a * 1000.0).round() / 1000.0,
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

        sum_coord_8a += u32::from(c8);
        sum_hse_up += u32::from(up);

        residues.push(ResidueSpatialHotspot {
            residue_idx,
            hse_up: up,
            hse_down: down,
            coord_8a: c8,
            coord_10a: c10,
            shannon_entropy_bits: h_1d,
            contact_entropy_8a: h_8a,
            quadrant,
        });
    }

    surface_hotspot_candidates.sort_by(|a, b| {
        a.contact_entropy_8a
            .total_cmp(&b.contact_entropy_8a)
            .then_with(|| a.shannon_entropy_bits.total_cmp(&b.shannon_entropy_bits))
            .then_with(|| a.residue_idx.cmp(&b.residue_idx))
    });
    surface_hotspot_candidates.truncate(MAX_REPORTED_HOTSPOTS);

    let inv_n = 1.0 / (n as f32);
    let summary = SpatialConservationSummaryDto {
        morans_i_8a: morans_i_8a.map(|v| (v * 1000.0).round() / 1000.0),
        spatial_tier,
        mean_coord_8a: ((sum_coord_8a as f32) * inv_n * 100.0).round() / 100.0,
        mean_hse_up: ((sum_hse_up as f32) * inv_n * 100.0).round() / 100.0,
        quadrant_counts,
        top_surface_hotspots: surface_hotspot_candidates,
    };

    (residues, summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::synthesize_ideal_backbone;
    use pvault_core::types::Residue;
    use std::f32::consts::PI;

    #[test]
    fn test_hotspot_quadrant_uses_3d_pooled_8a_with_isolated_1d_fallback() {
        let len = 24usize;
        let seq = vec![Residue::A; len];
        let angles = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); len];
        let mut atoms = synthesize_ideal_backbone(&seq, &angles);

        // Displace the final residue far from the helix (> 50 A) so its 8A neighbor count is 0
        let last = &mut atoms[len - 1];
        for pt in [
            &mut last.n,
            &mut last.ca,
            &mut last.c,
            &mut last.o,
            &mut last.cb,
        ] {
            pt[0] += 100.0;
            pt[1] += 100.0;
            pt[2] += 100.0;
        }

        // All helix residues are conserved (H = 0.20 bits) except residue 5 which has noisy 1D H = 1.65 bits (> 1.20),
        // but its 3D 8A-pooled neighborhood entropy h_8a is < 1.20 bits.
        // Meanwhile, the isolated residue (len - 1) has coord_8a == 0 and H_1D = 0.40 bits.
        let mut entropies = vec![0.20f32; len];
        entropies[5] = 1.65;
        entropies[len - 1] = 0.40;

        let (hotspots, _) = compute_spatial_conservation_and_hse(&atoms, Some(&entropies));
        let res5 = &hotspots[5];
        assert!(res5.coord_8a > 0);
        assert!(res5.shannon_entropy_bits > HOTSPOT_ENTROPY_THRESHOLD_BITS);
        assert!(res5.contact_entropy_8a <= HOTSPOT_ENTROPY_THRESHOLD_BITS);
        assert_eq!(
            res5.quadrant,
            HotspotQuadrant::SurfaceHotspot,
            "Residue with 8A neighbors must classify using 3D-pooled h_8a rather than noisy h_1d"
        );

        let isolated = &hotspots[len - 1];
        assert_eq!(isolated.coord_8a, 0);
        assert_eq!(
            isolated.quadrant,
            HotspotQuadrant::SurfaceHotspot,
            "Isolated residue with zero 8A neighbors must fall back to 1D entropy"
        );
        assert_eq!(
            HotspotQuadrant::classify_pooled(2.10, 0.50, 0, 4),
            HotspotQuadrant::SurfaceHotspot
        );
        assert_eq!(
            HotspotQuadrant::classify_pooled(0.80, 1.90, 3, 4),
            HotspotQuadrant::SurfaceHotspot
        );
    }
}
