//! Pass 1 & Pass 2 of the In-Tree 3D `NeRF` Molecular Renderer (`pvault_3d::ribbon`).
//!
//! - **Pass 1:** Smooth Catmull-Rom 3D Cartoon Ribbon tessellator over `BackboneResidueAtoms`, oriented by
//!   the peptide plane normal `cross(ca - n, o - c)` and modulated by `SecondaryStructure` (`Helix`, `Sheet`,
//!   `Turn`, `Loop`) with zero DSSP recalculation.
//! - **Pass 2:** Ray-Marched Shader Impostor instance generators (`AtomImpostorInstance`, `BondImpostorInstance`)
//!   for backbone/sidechain ball-and-stick and spatial contact capsules.

use crate::hse::HotspotQuadrant;
use crate::nerf::{BackboneResidueAtoms, cross, dot, normalize, sub};
use crate::wire::WireColumnStat;
use pvault_core::biophysics::{
    KYTE_DOOLITTLE_HYDROPATHY, hydropathy_window_19_at, residue_charge_ph74,
};
use pvault_core::types::{CentroidPos, Residue, SecondaryStructure};
use serde::{Deserialize, Serialize};

/// 40-byte interleaved GPU vertex for the 3D Cartoon Ribbon (`#[repr(C)]`, `bytemuck::Pod`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize,
)]
pub struct RibbonVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color_rgba: [f32; 4],
    pub centroid_col: u16,
    pub secondary_structure: u8,
    pub flags: u8,
}

const _: () = assert!(core::mem::size_of::<RibbonVertex>() == 44);

/// 32-byte GPU instance attribute for a ray-marched analytical sphere impostor (`#[repr(C)]`, `bytemuck::Pod`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize,
)]
pub struct AtomImpostorInstance {
    pub center: [f32; 3],
    pub radius: f32,
    pub color_rgba: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<AtomImpostorInstance>() == 32);

/// 48-byte GPU instance attribute for a ray-marched analytical cylinder/capsule impostor (`#[repr(C)]`, `bytemuck::Pod`).
#[repr(C)]
#[derive(
    Copy, Clone, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable, Serialize, Deserialize,
)]
pub struct BondImpostorInstance {
    pub start: [f32; 3],
    pub radius: f32,
    pub end: [f32; 3],
    pub flags: u32,
    pub color_rgba: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<BondImpostorInstance>() == 48);

/// Vertex flag bit indicating a conserved clade mismatch ($H \le 0.25\text{ bits}$).
pub const VERTEX_FLAG_VIOLATED: u8 = 0x01;
/// Vertex flag bit indicating a deletion gap (`'-'`) in the active target sequence.
pub const VERTEX_FLAG_TARGET_GAP: u8 = 0x02;
/// Vertex flag bit indicating a residue substitution (`target_aa != centroid_aa`) in the active target sequence.
pub const VERTEX_FLAG_TARGET_SUB: u8 = 0x04;

/// Closed 15-variant domain ADT governing 3D Cartoon Ribbon vertex coloring (`INV-RIBBON-COLOR-ADT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RibbonColorMode {
    #[default]
    ConservationEntropy = 0,
    SecondaryStructure = 1,
    RainbowNToC = 2,
    TargetSequenceMatch = 3,
    AiConfidencePlddt = 4,
    StructuralState3Di = 5,
    HydrophobicityKd = 6,
    ShapelyAminoAcid = 7,
    HydropathyWindow19 = 8,
    ElectrostaticChargePh74 = 9,
    SurfaceAggregationPropensity = 10,
    MutationalSensitivityDms = 11,
    LocalSuperpositionLddt = 12,
    ContactEntropy8A = 13,
    HotspotQuadrantHse = 14,
}

const _: () = assert!(core::mem::size_of::<RibbonColorMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<RibbonColorMode>>() == 1);

impl RibbonColorMode {
    #[inline]
    #[must_use]
    pub const fn from_u8_lossy(raw: u8) -> Self {
        match raw {
            1 => Self::SecondaryStructure,
            2 => Self::RainbowNToC,
            3 => Self::TargetSequenceMatch,
            4 => Self::AiConfidencePlddt,
            5 => Self::StructuralState3Di,
            6 => Self::HydrophobicityKd,
            7 => Self::ShapelyAminoAcid,
            8 => Self::HydropathyWindow19,
            9 => Self::ElectrostaticChargePh74,
            10 => Self::SurfaceAggregationPropensity,
            11 => Self::MutationalSensitivityDms,
            12 => Self::LocalSuperpositionLddt,
            13 => Self::ContactEntropy8A,
            14 => Self::HotspotQuadrantHse,
            _ => Self::ConservationEntropy,
        }
    }
}

/// Complete contiguous GPU geometry payload for a 3D molecular scene.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RibbonMesh {
    pub vertices: Vec<RibbonVertex>,
    pub indices: Vec<u32>,
    pub atom_impostors: Vec<AtomImpostorInstance>,
    pub bond_impostors: Vec<BondImpostorInstance>,
}

impl RibbonMesh {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
            && self.indices.is_empty()
            && self.atom_impostors.is_empty()
            && self.bond_impostors.is_empty()
    }
}

/// Maps Shannon entropy $H(c) \in [0.0, 4.322]\text{ bits}$ and clade occupancy $\in [0.0, 1.0]$
/// to a vivid conservation color ramp:
/// - High conservation ($H \to 0$): Deep Magenta / Royal Violet (`[0.88, 0.18, 0.52, 1.0]`)
/// - Moderate conservation ($H \approx 1.8$): Cyan / Teal (`[0.16, 0.74, 0.85, 1.0]`)
/// - Hypervariable ($H \ge 3.2$): Muted Slate (`[0.42, 0.48, 0.58, 1.0]`)
#[inline]
#[must_use]
pub fn conservation_entropy_rgba(shannon_entropy_bits: f32, occupancy: f32) -> [f32; 4] {
    let max_h = 4.321_928_f32;
    let conserved_ratio =
        ((max_h - shannon_entropy_bits) / max_h).clamp(0.0, 1.0) * occupancy.clamp(0.25, 1.0);
    if conserved_ratio >= 0.5 {
        let t = (conserved_ratio - 0.5) * 2.0;
        [
            0.16 + t * (0.92 - 0.16),
            0.74 + t * (0.20 - 0.74),
            0.85 + t * (0.56 - 0.85),
            1.0,
        ]
    } else {
        let t = conserved_ratio * 2.0;
        [
            0.42 + t * (0.16 - 0.42),
            0.48 + t * (0.74 - 0.48),
            0.58 + t * (0.85 - 0.58),
            1.0,
        ]
    }
}

/// Evaluates a 3D Catmull-Rom spline at parameter `t` in `[0, 1]` across control points `p0`, `p1`, `p2`, `p3`.
#[inline]
#[must_use]
pub fn catmull_rom_point(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    t: f32,
) -> [f32; 3] {
    let t2 = t * t;
    let t3 = t2 * t;
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        out[i] = 0.5
            * ((2.0 * p1[i])
                + (-p0[i] + p2[i]) * t
                + (2.0 * p0[i] - 5.0 * p1[i] + 4.0 * p2[i] - p3[i]) * t2
                + (-p0[i] + 3.0 * p1[i] - 3.0 * p2[i] + p3[i]) * t3);
    }
    out
}

const RING_SIDES: usize = 6;
const HEX_COS_SIN: [(f32, f32); RING_SIDES] = [
    (1.0, 0.0),
    (0.5, 0.866_025_4),
    (-0.5, 0.866_025_4),
    (-1.0, 0.0),
    (-0.5, -0.866_025_4),
    (0.5, -0.866_025_4),
];

/// Cross-sectional basis for a 3D cartoon ribbon ring.
#[derive(Copy, Clone, Debug)]
enum RibbonCrossSectionBasis {
    /// Standard non-degenerate frame where `binormal` and `normal` are unit-length and mutually orthogonal.
    Orthonormal {
        binormal: [f32; 3],
        normal: [f32; 3],
    },
    /// Rare degenerate fallback when `tangent` and `normal` are collinear (`cross(tangent, normal) == [0, 0, 0]`).
    DegenerateCollinear { normal: [f32; 3] },
}

impl RibbonCrossSectionBasis {
    #[inline]
    fn from_tangent_and_normal(tangent: [f32; 3], normal: [f32; 3]) -> Self {
        let raw_binormal = cross(tangent, normal);
        let len_sq = dot(raw_binormal, raw_binormal);
        if len_sq > 1e-24 {
            let inv_len = 1.0 / len_sq.sqrt();
            Self::Orthonormal {
                binormal: [
                    raw_binormal[0] * inv_len,
                    raw_binormal[1] * inv_len,
                    raw_binormal[2] * inv_len,
                ],
                normal,
            }
        } else {
            Self::DegenerateCollinear { normal }
        }
    }

    #[inline]
    fn emit_ring_vertices(
        self,
        center: [f32; 3],
        cs: &RibbonRingCrossSection,
        style: &ResolvedResidueStyle,
        vertices: &mut Vec<RibbonVertex>,
    ) {
        let v_ss_u8 = style.secondary_structure.as_u8();
        match self {
            Self::Orthonormal { binormal, normal } => {
                for (&(cos_a, sin_a), &(w_norm, h_norm)) in
                    HEX_COS_SIN.iter().zip(cs.normal_weights.iter())
                {
                    let w_off = cos_a * cs.half_width;
                    let h_off = sin_a * cs.half_thickness;
                    let pos = [
                        center[0] + binormal[0] * w_off + normal[0] * h_off,
                        center[1] + binormal[1] * w_off + normal[1] * h_off,
                        center[2] + binormal[2] * w_off + normal[2] * h_off,
                    ];
                    let norm = [
                        binormal[0] * w_norm + normal[0] * h_norm,
                        binormal[1] * w_norm + normal[1] * h_norm,
                        binormal[2] * w_norm + normal[2] * h_norm,
                    ];
                    vertices.push(RibbonVertex {
                        position: pos,
                        normal: norm,
                        color_rgba: style.ribbon_color_rgba,
                        centroid_col: style.centroid_col,
                        secondary_structure: v_ss_u8,
                        flags: style.flags,
                    });
                }
            }
            Self::DegenerateCollinear { normal } => {
                for &(_cos_a, sin_a) in &HEX_COS_SIN {
                    let h_off = sin_a * cs.half_thickness;
                    let pos = [
                        center[0] + normal[0] * h_off,
                        center[1] + normal[1] * h_off,
                        center[2] + normal[2] * h_off,
                    ];
                    let norm = normalize([
                        normal[0] * (sin_a * cs.half_width),
                        normal[1] * (sin_a * cs.half_width),
                        normal[2] * (sin_a * cs.half_width),
                    ]);
                    vertices.push(RibbonVertex {
                        position: pos,
                        normal: norm,
                        color_rgba: style.ribbon_color_rgba,
                        centroid_col: style.centroid_col,
                        secondary_structure: v_ss_u8,
                        flags: style.flags,
                    });
                }
            }
        }
    }
}

/// Precomputed cross-section geometry and unit-ellipse normal weights (`(w_norm, h_norm)`) for a 6-sided ribbon ring.
///
/// Because `binormal` and `n_interp` form an orthonormal basis in `RibbonCrossSectionBasis::Orthonormal`,
/// $\|\hat{\mathbf{b}} w_{\text{norm}} + \hat{\mathbf{n}} h_{\text{norm}}\|_2 = \sqrt{w_{\text{norm}}^2 + h_{\text{norm}}^2} \equiv 1.0$,
/// eliminating all 6 per-vertex `normalize()` (`sqrt` + 3 divisions) calls per ring.
#[derive(Copy, Clone, Debug)]
struct RibbonRingCrossSection {
    half_width: f32,
    half_thickness: f32,
    normal_weights: [(f32, f32); RING_SIDES],
}

impl RibbonRingCrossSection {
    #[inline]
    fn from_dimensions(half_width: f32, half_thickness: f32) -> Self {
        if (half_width - half_thickness).abs() <= 1e-6 {
            return Self {
                half_width,
                half_thickness,
                normal_weights: HEX_COS_SIN,
            };
        }
        let mut normal_weights = [(0.0f32, 0.0f32); RING_SIDES];
        for (i, &(cos_a, sin_a)) in HEX_COS_SIN.iter().enumerate() {
            let wx = cos_a * half_thickness;
            let hy = sin_a * half_width;
            let inv_len = 1.0 / wx.mul_add(wx, hy * hy).sqrt().max(1e-12);
            normal_weights[i] = (wx * inv_len, hy * inv_len);
        }
        Self {
            half_width,
            half_thickness,
            normal_weights,
        }
    }
}

/// Shared styling context across all residues in a ribbon mesh.
#[derive(Copy, Clone)]
struct RibbonStyleContext<'a> {
    seq_len: usize,
    mode: RibbonColorMode,
    centroid_seq: &'a [Residue],
    col_stats: Option<&'a [WireColumnStat]>,
    violated_cols: &'a [CentroidPos],
    valid_target: Option<&'a [u8]>,
}

/// Pre-resolved piecewise-constant visual attributes for a single residue column.
#[derive(Copy, Clone, Debug)]
struct ResolvedResidueStyle {
    centroid_col: u16,
    secondary_structure: SecondaryStructure,
    is_violated: bool,
    is_target_gap: bool,
    flags: u8,
    ribbon_color_rgba: [f32; 4],
}

impl ResolvedResidueStyle {
    #[inline]
    fn resolve(r: usize, ss: SecondaryStructure, ctx: &RibbonStyleContext<'_>) -> Self {
        let centroid_col = u16::try_from(r).unwrap_or(u16::MAX);
        let is_violated = ctx
            .violated_cols
            .binary_search(&CentroidPos(centroid_col))
            .is_ok();
        let (is_target_gap, is_target_sub) =
            classify_target_column(ctx.centroid_seq, ctx.valid_target, r);
        let flags = encode_vertex_flags(is_violated, is_target_gap, is_target_sub);
        let active_res =
            resolve_active_residue(ctx.centroid_seq, ctx.valid_target, ctx.col_stats, r);
        let ribbon_color_rgba = resolve_residue_color_with_context(
            r,
            ctx.seq_len,
            ss,
            ctx.mode,
            &ResidueColorContext {
                active_res,
                centroid_seq: ctx.centroid_seq,
                col_stats: ctx.col_stats,
                flags: ResidueTargetFlags::from_bools(is_violated, is_target_gap, is_target_sub),
            },
        );
        Self {
            centroid_col,
            secondary_structure: ss,
            is_violated,
            is_target_gap,
            flags,
            ribbon_color_rgba,
        }
    }
}

/// Builds a complete 3D `RibbonMesh` (Catmull-Rom cartoon ribbon + Ca/Cb atom & bond impostors)
/// in a single linear pass over `atoms`.
#[must_use]
pub fn build_cartoon_ribbon_mesh(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    ss_per_res: &[SecondaryStructure],
    col_stats: Option<&[WireColumnStat]>,
    violated_cols: &[CentroidPos],
) -> RibbonMesh {
    build_cartoon_ribbon_mesh_with_target(seq, atoms, ss_per_res, col_stats, violated_cols, None)
}

/// Builds a complete 3D `RibbonMesh` with optional target alignment projection (`target_aligned_ascii` of length `seq.len()`).
///
/// Columns where `target_aligned_ascii[col] == b'-'` are attenuated to thin ghost coils (`0.20 Å`) and tagged with
/// [`VERTEX_FLAG_TARGET_GAP`].
#[must_use]
pub fn build_cartoon_ribbon_mesh_with_target(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    ss_per_res: &[SecondaryStructure],
    col_stats: Option<&[WireColumnStat]>,
    violated_cols: &[CentroidPos],
    target_aligned_ascii: Option<&[u8]>,
) -> RibbonMesh {
    let n = atoms.len().min(seq.len());
    if n < 2 {
        return RibbonMesh {
            vertices: Vec::new(),
            indices: Vec::new(),
            atom_impostors: Vec::new(),
            bond_impostors: Vec::new(),
        };
    }

    let style_ctx = RibbonStyleContext {
        seq_len: n,
        mode: RibbonColorMode::ConservationEntropy,
        centroid_seq: seq,
        col_stats,
        violated_cols,
        valid_target: target_aligned_ascii.filter(|t| t.len() == seq.len()),
    };
    let subdivs = 4usize;
    let total_samples = (n - 1) * subdivs + 1;
    let mut vertices = Vec::with_capacity(total_samples * RING_SIDES);

    // Pre-resolve piecewise-constant per-residue styles once for all r in 0..n.
    let residue_styles: Vec<ResolvedResidueStyle> = (0..n)
        .map(|r| {
            let ss = ss_per_res
                .get(r)
                .copied()
                .unwrap_or(SecondaryStructure::Loop);
            ResolvedResidueStyle::resolve(r, ss, &style_ctx)
        })
        .collect();

    let (atom_impostors, bond_impostors) =
        build_impostor_buffers(seq, atoms, &residue_styles, col_stats, n);

    // Precompute peptide-plane Guide Normals with sign-flip continuity so ribbon never twists 180 deg
    let normals = compute_smooth_peptide_normals(atoms);

    // Precompute constant cross-sections for Helix, Sheet, Turn/Loop, and Target-Gap rings.
    let helix_cs = RibbonRingCrossSection::from_dimensions(1.22, 0.30);
    let sheet_cs = RibbonRingCrossSection::from_dimensions(1.42, 0.32);
    let coil_cs = RibbonRingCrossSection::from_dimensions(0.36, 0.36);
    let gap_cs = RibbonRingCrossSection::from_dimensions(0.20, 0.20);

    for r in 0..(n - 1) {
        let p0 = atoms[r.saturating_sub(1)].ca;
        let p1 = atoms[r].ca;
        let p2 = atoms[r + 1].ca;
        let p3 = atoms[(r + 2).min(n - 1)].ca;

        let style_r = residue_styles[r];
        let style_next = residue_styles[r + 1];
        let ss = style_r.secondary_structure;
        let next_ss = style_next.secondary_structure;
        let is_sheet_arrow =
            ss == SecondaryStructure::Sheet && next_ss != SecondaryStructure::Sheet;
        let base_cs = match ss {
            SecondaryStructure::Helix => helix_cs,
            SecondaryStructure::Sheet => sheet_cs,
            SecondaryStructure::Turn | SecondaryStructure::Loop => coil_cs,
        };

        // Hoist chord tangent outside the subdivision loop.
        let tangent = normalize(sub(p2, p1));
        let steps = if r + 2 == n { subdivs + 1 } else { subdivs };
        for s in 0..steps {
            let t = (s as f32) / (subdivs as f32);
            let style = if t < 0.5 { style_r } else { style_next };
            let cs = if style.is_target_gap {
                gap_cs
            } else if is_sheet_arrow {
                let arrow_hw = (base_cs.half_width * 1.55) * (1.0 - t * 0.78);
                RibbonRingCrossSection::from_dimensions(arrow_hw, base_cs.half_thickness)
            } else {
                base_cs
            };

            let center = catmull_rom_point(p0, p1, p2, p3, t);
            let n_interp = normalize(lerp3(normals[r], normals[r + 1], t));
            RibbonCrossSectionBasis::from_tangent_and_normal(tangent, n_interp).emit_ring_vertices(
                center,
                &cs,
                &style,
                &mut vertices,
            );
        }
    }

    let indices = build_ribbon_ring_indices(vertices.len() / RING_SIDES);

    RibbonMesh {
        vertices,
        indices,
        atom_impostors,
        bond_impostors,
    }
}

#[inline]
fn classify_target_column(
    centroid_seq: &[Residue],
    target_aligned_ascii: Option<&[u8]>,
    col_idx: usize,
) -> (bool, bool) {
    let Some(target) = target_aligned_ascii else {
        return (false, false);
    };
    let Some(&tb) = target.get(col_idx) else {
        return (false, false);
    };
    if tb == b'-' {
        return (true, false);
    }
    let centroid_upper = centroid_seq
        .get(col_idx)
        .map_or(b'X', |r| r.to_ascii_upper());
    let target_upper = tb.to_ascii_uppercase();
    (false, target_upper != centroid_upper)
}

#[inline]
const fn encode_vertex_flags(is_violated: bool, is_target_gap: bool, is_target_sub: bool) -> u8 {
    let mut f = 0u8;
    if is_violated {
        f |= VERTEX_FLAG_VIOLATED;
    }
    if is_target_gap {
        f |= VERTEX_FLAG_TARGET_GAP;
    }
    if is_target_sub {
        f |= VERTEX_FLAG_TARGET_SUB;
    }
    f
}

fn build_ribbon_ring_indices(ring_count: usize) -> Vec<u32> {
    let sides_u32 = 6u32;
    let mut indices = Vec::with_capacity(ring_count.saturating_sub(1) * RING_SIDES * 6);
    for i in 0..ring_count.saturating_sub(1) {
        let base = u32::try_from(i * RING_SIDES).unwrap_or(0);
        let next = u32::try_from((i + 1) * RING_SIDES).unwrap_or(0);
        for k in 0..sides_u32 {
            let k_next = (k + 1) % sides_u32;
            indices.extend_from_slice(&[
                base + k,
                next + k,
                next + k_next,
                base + k,
                next + k_next,
                base + k_next,
            ]);
        }
    }
    indices
}

fn build_impostor_buffers(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    residue_styles: &[ResolvedResidueStyle],
    col_stats: Option<&[WireColumnStat]>,
    n: usize,
) -> (Vec<AtomImpostorInstance>, Vec<BondImpostorInstance>) {
    let mut atom_impostors = Vec::with_capacity(n * 2);
    let mut bond_impostors = Vec::with_capacity(n * 2);
    for (r, style) in residue_styles.iter().enumerate().take(n) {
        let is_violated = style.is_violated;
        let base_color =
            resolve_residue_color(r, style.secondary_structure, col_stats, is_violated);

        atom_impostors.push(AtomImpostorInstance {
            center: atoms[r].ca,
            radius: if is_violated { 0.85 } else { 0.52 },
            color_rgba: base_color,
        });
        if seq[r] != Residue::G {
            atom_impostors.push(AtomImpostorInstance {
                center: atoms[r].cb,
                radius: 0.44,
                color_rgba: base_color,
            });
            bond_impostors.push(BondImpostorInstance {
                start: atoms[r].ca,
                radius: 0.22,
                end: atoms[r].cb,
                flags: u32::from(is_violated),
                color_rgba: base_color,
            });
        }
        if r + 1 < n {
            bond_impostors.push(BondImpostorInstance {
                start: atoms[r].ca,
                radius: 0.28,
                end: atoms[r + 1].ca,
                flags: 0,
                color_rgba: base_color,
            });
        }
    }
    (atom_impostors, bond_impostors)
}

fn compute_smooth_peptide_normals(atoms: &[BackboneResidueAtoms]) -> Vec<[f32; 3]> {
    let mut normals = Vec::with_capacity(atoms.len());
    let mut prev = [0.0f32, 1.0, 0.0];
    for a in atoms {
        let v1 = sub(a.c, a.ca);
        let v2 = sub(a.o, a.c);
        let mut n = normalize(cross(v1, v2));
        if n[0] * prev[0] + n[1] * prev[1] + n[2] * prev[2] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        prev = n;
        normals.push(n);
    }
    normals
}

/// Updates `color_rgba` and construct-violation `flags` across an existing `RibbonMesh` in a single
/// $O(V)$ linear pass without re-running `NeRF` kinematics or Catmull-Rom spline tessellation.
pub fn recolor_ribbon_mesh_in_place(
    mesh: &mut RibbonMesh,
    seq_len: usize,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    violated_cols: &[CentroidPos],
) {
    recolor_ribbon_mesh_with_target_in_place(
        mesh,
        &[],
        seq_len,
        mode,
        col_stats,
        violated_cols,
        None,
    );
}

/// Updates `color_rgba` and target-aware `flags` (`VERTEX_FLAG_VIOLATED`, `VERTEX_FLAG_TARGET_GAP`,
/// `VERTEX_FLAG_TARGET_SUB`) across an existing `RibbonMesh` in a single $O(V)$ linear pass.
///
/// Exploits piecewise-constant 24-vertex residue runs by caching the last resolved
/// `(centroid_col, secondary_structure)` style across consecutive vertices.
pub fn recolor_ribbon_mesh_with_target_in_place(
    mesh: &mut RibbonMesh,
    centroid_seq: &[Residue],
    seq_len: usize,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    violated_cols: &[CentroidPos],
    target_aligned_ascii: Option<&[u8]>,
) {
    let style_ctx = RibbonStyleContext {
        seq_len: seq_len.max(1),
        mode,
        centroid_seq,
        col_stats,
        violated_cols,
        valid_target: target_aligned_ascii.filter(|t| t.len() == seq_len),
    };
    let mut cached: Option<(u16, u8, u8, [f32; 4])> = None;

    for v in &mut mesh.vertices {
        let ss_u2 = v.secondary_structure & 0x03;
        if let Some((c_col, c_ss, c_flags, c_rgba)) = cached
            && c_col == v.centroid_col
            && c_ss == ss_u2
        {
            v.flags = c_flags;
            v.color_rgba = c_rgba;
            continue;
        }

        let r = v.centroid_col as usize;
        let ss = SecondaryStructure::from_u2(ss_u2);
        let style = ResolvedResidueStyle::resolve(r, ss, &style_ctx);
        v.flags = style.flags;
        v.color_rgba = style.ribbon_color_rgba;
        cached = Some((v.centroid_col, ss_u2, style.flags, style.ribbon_color_rgba));
    }
}

#[inline]
fn resolve_residue_color(
    r: usize,
    ss: SecondaryStructure,
    col_stats: Option<&[WireColumnStat]>,
    is_violated: bool,
) -> [f32; 4] {
    let n = col_stats.map_or(r + 1, <[WireColumnStat]>::len).max(1);
    resolve_residue_color_with_mode(
        r,
        n,
        ss,
        RibbonColorMode::ConservationEntropy,
        col_stats,
        is_violated,
    )
}

#[inline]
fn resolve_active_residue(
    centroid_seq: &[Residue],
    target_aligned_ascii: Option<&[u8]>,
    col_stats: Option<&[WireColumnStat]>,
    col_idx: usize,
) -> Residue {
    if let Some(target) = target_aligned_ascii
        && let Some(&tb) = target.get(col_idx)
        && tb != b'-'
        && tb != b'.'
        && let Some(r) = Residue::from_ascii(tb)
    {
        return r;
    }
    if let Some(&r) = centroid_seq.get(col_idx) {
        return r;
    }
    if let Some(stats) = col_stats
        && let Some(stat) = stats.get(col_idx)
    {
        return stat.dominant_residue;
    }
    Residue::A
}

/// Packed 1-byte bitfield encoding per-residue target comparison and SDP violation flags.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ResidueTargetFlags(u8);

impl ResidueTargetFlags {
    pub const NONE: Self = Self(0);
    const VIOLATED: u8 = 1 << 0;
    const TARGET_GAP: u8 = 1 << 1;
    const TARGET_SUB: u8 = 1 << 2;

    #[inline]
    #[must_use]
    pub const fn from_bools(is_violated: bool, is_target_gap: bool, is_target_sub: bool) -> Self {
        let mut bits = 0u8;
        if is_violated {
            bits |= Self::VIOLATED;
        }
        if is_target_gap {
            bits |= Self::TARGET_GAP;
        }
        if is_target_sub {
            bits |= Self::TARGET_SUB;
        }
        Self(bits)
    }

    #[inline]
    #[must_use]
    pub const fn is_violated(self) -> bool {
        (self.0 & Self::VIOLATED) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_target_gap(self) -> bool {
        (self.0 & Self::TARGET_GAP) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_target_sub(self) -> bool {
        (self.0 & Self::TARGET_SUB) != 0
    }
}

#[derive(Copy, Clone)]
struct ResidueColorContext<'a> {
    active_res: Residue,
    centroid_seq: &'a [Residue],
    col_stats: Option<&'a [WireColumnStat]>,
    flags: ResidueTargetFlags,
}

#[inline]
#[must_use]
pub fn resolve_residue_color_with_mode(
    r: usize,
    seq_len: usize,
    ss: SecondaryStructure,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    is_violated: bool,
) -> [f32; 4] {
    resolve_residue_color_with_target(
        r,
        seq_len,
        ss,
        mode,
        col_stats,
        ResidueTargetFlags::from_bools(is_violated, false, false),
    )
}

#[inline]
#[must_use]
pub fn resolve_residue_color_with_target(
    r: usize,
    seq_len: usize,
    ss: SecondaryStructure,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    flags: ResidueTargetFlags,
) -> [f32; 4] {
    let active_res = resolve_active_residue(&[], None, col_stats, r);
    resolve_residue_color_with_context(
        r,
        seq_len,
        ss,
        mode,
        &ResidueColorContext {
            active_res,
            centroid_seq: &[],
            col_stats,
            flags,
        },
    )
}

#[inline]
fn resolve_residue_color_with_context(
    r: usize,
    seq_len: usize,
    ss: SecondaryStructure,
    mode: RibbonColorMode,
    ctx: &ResidueColorContext<'_>,
) -> [f32; 4] {
    if ctx.flags.is_violated() {
        return [1.0, 0.22, 0.18, 1.0];
    }
    if mode == RibbonColorMode::TargetSequenceMatch {
        if ctx.flags.is_target_gap() {
            return [0.32, 0.38, 0.48, 1.0];
        }
        if ctx.flags.is_target_sub() {
            return [0.96, 0.68, 0.16, 1.0];
        }
        return [0.12, 0.76, 0.70, 1.0];
    }
    let active_res = ctx.active_res;
    let centroid_seq = ctx.centroid_seq;
    let col_stats = ctx.col_stats;
    let is_target_gap = ctx.flags.is_target_gap();
    let res_idx = active_res.as_usize();
    let kd = if res_idx < 20 {
        KYTE_DOOLITTLE_HYDROPATHY[res_idx]
    } else {
        0.0
    };
    let base = match mode {
        RibbonColorMode::ConservationEntropy => {
            if let Some(stats) = col_stats
                && let Some(stat) = stats.get(r)
            {
                conservation_entropy_rgba(stat.shannon_entropy_bits, stat.occupancy)
            } else {
                secondary_structure_rgba(ss)
            }
        }
        RibbonColorMode::SecondaryStructure => secondary_structure_rgba(ss),
        RibbonColorMode::RainbowNToC => rainbow_n_to_c_rgba(r, seq_len),
        RibbonColorMode::TargetSequenceMatch => [0.12, 0.76, 0.70, 1.0],
        RibbonColorMode::AiConfidencePlddt => [0.396, 0.796, 0.953, 1.0],
        RibbonColorMode::StructuralState3Di => state_3di_rgba(res_idx),
        RibbonColorMode::HydrophobicityKd => hydrophobicity_kd_rgba(kd),
        RibbonColorMode::ShapelyAminoAcid => shapely_residue_rgba(active_res),
        RibbonColorMode::HydropathyWindow19 => {
            let kd19 = if centroid_seq.is_empty() {
                kd
            } else {
                hydropathy_window_19_at(centroid_seq, r)
            };
            hydropathy_window_19_rgba(kd19)
        }
        RibbonColorMode::ElectrostaticChargePh74 => {
            let q = residue_charge_ph74(active_res, r == 0, r + 1 == seq_len.max(1));
            electrostatic_charge_rgba(q)
        }
        RibbonColorMode::SurfaceAggregationPropensity => surface_sap_rgba(kd * 0.5),
        RibbonColorMode::MutationalSensitivityDms => {
            if let Some(stats) = col_stats
                && let Some(stat) = stats.get(r)
            {
                let h = stat.shannon_entropy_bits.clamp(0.0, 4.321_928);
                let delta_e_proxy = -((4.321_928 - h) * 1.4) * stat.occupancy.clamp(0.0, 1.0);
                dms_sensitivity_rgba(delta_e_proxy)
            } else {
                dms_sensitivity_rgba(0.0)
            }
        }
        RibbonColorMode::LocalSuperpositionLddt => [0.145, 0.451, 0.965, 1.0],
        RibbonColorMode::ContactEntropy8A => {
            if let Some(stats) = col_stats
                && let Some(stat) = stats.get(r)
            {
                contact_entropy_8a_rgba(stat.shannon_entropy_bits)
            } else {
                secondary_structure_rgba(ss)
            }
        }
        RibbonColorMode::HotspotQuadrantHse => {
            if let Some(stats) = col_stats
                && let Some(stat) = stats.get(r)
            {
                let hse_proxy = if kd >= 0.8 { 14 } else { 6 };
                let quad = HotspotQuadrant::classify(stat.shannon_entropy_bits, hse_proxy);
                hotspot_quadrant_rgba(quad)
            } else {
                hotspot_quadrant_rgba(HotspotQuadrant::SurfaceMutable)
            }
        }
    };
    if is_target_gap {
        [
            base[0] * 0.42 + 0.32 * 0.58,
            base[1] * 0.42 + 0.38 * 0.58,
            base[2] * 0.42 + 0.48 * 0.58,
            1.0,
        ]
    } else {
        base
    }
}

/// Maps $8.0\text{ \AA}$ contact-averaged Shannon entropy $\bar{H}_{8\text{\AA}} \in [0.35, 2.35]\text{ bits}$
/// to a 5-stop high-contrast color ramp (`INV-CONTACT-ENTROPY-WELL-DEFINED`):
/// - $\le 0.45\text{ bits}$: Deep conserved magenta-rose (`#e11d48`)
/// - $0.85\text{ bits}$: Vivid violet (`#7c3aed`)
/// - $1.30\text{ bits}$: Cyan-teal (`#06b6d4`)
/// - $1.80\text{ bits}$: Slate-blue (`#64748b`)
/// - $\ge 2.30\text{ bits}$: Muted hypervariable slate (`#475569`)
#[inline]
#[must_use]
pub fn contact_entropy_8a_rgba(h_8a: f32) -> [f32; 4] {
    let h = if h_8a.is_finite() { h_8a } else { 2.30 };
    if h <= 0.45 {
        [0.882, 0.114, 0.282, 1.0]
    } else if h <= 0.85 {
        let t = ((h - 0.45) / 0.40).clamp(0.0, 1.0);
        [
            0.882 + (0.486 - 0.882) * t,
            0.114 + (0.227 - 0.114) * t,
            0.282 + (0.929 - 0.282) * t,
            1.0,
        ]
    } else if h <= 1.30 {
        let t = ((h - 0.85) / 0.45).clamp(0.0, 1.0);
        [
            0.486 + (0.024 - 0.486) * t,
            0.227 + (0.714 - 0.227) * t,
            0.929 + (0.831 - 0.929) * t,
            1.0,
        ]
    } else if h <= 1.80 {
        let t = ((h - 1.30) / 0.50).clamp(0.0, 1.0);
        [
            0.024 + (0.392 - 0.024) * t,
            0.714 + (0.455 - 0.714) * t,
            0.831 + (0.545 - 0.831) * t,
            1.0,
        ]
    } else {
        let t = ((h - 1.80) / 0.50).clamp(0.0, 1.0);
        [
            0.392 + (0.278 - 0.392) * t,
            0.455 + (0.333 - 0.455) * t,
            0.545 + (0.412 - 0.545) * t,
            1.0,
        ]
    }
}

/// Maps a 4-quadrant `HotspotQuadrant` (`HSE × H`) classification to its discrete RGBA color (`Mode 14`).
#[inline]
#[must_use]
pub const fn hotspot_quadrant_rgba(quadrant: HotspotQuadrant) -> [f32; 4] {
    quadrant.rgba()
}

/// Maps Kyte-Doolittle hydropathy (`[-4.5, +4.5]`) to RGBA:
/// hydrophilic blue (`#3498db`) at `-4.5` -> neutral white (`#f8fafc`) at `0.0` -> hydrophobic crimson (`#e74c3c`) at `+4.5`.
#[inline]
#[must_use]
pub fn hydrophobicity_kd_rgba(kd: f32) -> [f32; 4] {
    let norm = (kd / 4.5).clamp(-1.0, 1.0);
    if norm < 0.0 {
        let t = 1.0 + norm;
        [
            0.204 + (0.973 - 0.204) * t,
            0.596 + (0.980 - 0.596) * t,
            0.859 + (0.988 - 0.859) * t,
            1.0,
        ]
    } else {
        let t = norm;
        [
            0.973 + (0.906 - 0.973) * t,
            0.980 + (0.298 - 0.980) * t,
            0.988 + (0.235 - 0.988) * t,
            1.0,
        ]
    }
}

/// Maps 19-residue sliding-window Kyte-Doolittle hydropathy (`[-1.6, +1.6]`) to high-contrast RGBA:
/// soluble hydrophilic deep blue (`#1e5dec`) at `<= -1.4` -> sky cyan (`#38a8f5`) at `-0.5` ->
/// amphipathic slate-teal (`#8cb8d1`) at `0.0` -> hydrophobic core amber (`#f59e0b`) at `+0.6` ->
/// transmembrane helix crimson-orange (`#e83625`) at `>= +1.6`.
#[inline]
#[must_use]
pub fn hydropathy_window_19_rgba(kd19: f32) -> [f32; 4] {
    if kd19 <= -0.5 {
        let t = ((kd19 + 1.4) / 0.9).clamp(0.0, 1.0);
        [
            0.118 + (0.220 - 0.118) * t,
            0.365 + (0.659 - 0.365) * t,
            0.925 + (0.961 - 0.925) * t,
            1.0,
        ]
    } else if kd19 < 0.0 {
        let t = ((kd19 + 0.5) / 0.5).clamp(0.0, 1.0);
        [
            0.220 + (0.549 - 0.220) * t,
            0.659 + (0.722 - 0.659) * t,
            0.961 + (0.820 - 0.961) * t,
            1.0,
        ]
    } else if kd19 < 0.6 {
        let t = (kd19 / 0.6).clamp(0.0, 1.0);
        [
            0.549 + (0.961 - 0.549) * t,
            0.722 + (0.620 - 0.722) * t,
            0.820 + (0.043 - 0.820) * t,
            1.0,
        ]
    } else {
        let t = ((kd19 - 0.6) / 1.0).clamp(0.0, 1.0);
        [
            0.961 + (0.910 - 0.961) * t,
            0.620 + (0.212 - 0.620) * t,
            0.043 + (0.145 - 0.043) * t,
            1.0,
        ]
    }
}

/// Maps Henderson-Hasselbalch partial charge at pH 7.4 (`[-1.0, +1.0]`) to Poisson-Boltzmann RGBA:
/// acidic red (`#ef4444`) at `-1.0` -> neutral white (`#f8fafc`) at `0.0` -> basic blue (`#2563eb`) at `+1.0`.
#[inline]
#[must_use]
pub fn electrostatic_charge_rgba(charge: f32) -> [f32; 4] {
    let norm = charge.clamp(-1.0, 1.0);
    if norm < 0.0 {
        let t = 1.0 + norm;
        [
            0.937 + (0.973 - 0.937) * t,
            0.267 + (0.980 - 0.267) * t,
            0.267 + (0.988 - 0.267) * t,
            1.0,
        ]
    } else {
        let t = norm;
        [
            0.973 + (0.145 - 0.973) * t,
            0.980 + (0.388 - 0.980) * t,
            0.988 + (0.922 - 0.988) * t,
            1.0,
        ]
    }
}

/// Maps 3D Spatial Aggregation Propensity (`SAP = exposure * KD` in `[-2.5, +2.5]`) to RGBA:
/// exposed hydrophilic sky-blue (`#0ea5e9`) -> buried/neutral slate-white (`#f8fafc`) -> exposed hydrophobic amber-red (`#ea580c`).
#[inline]
#[must_use]
pub fn surface_sap_rgba(sap: f32) -> [f32; 4] {
    let norm = (sap / 2.5).clamp(-1.0, 1.0);
    if norm < 0.0 {
        let t = 1.0 + norm;
        [
            0.055 + (0.973 - 0.055) * t,
            0.647 + (0.980 - 0.647) * t,
            0.914 + (0.988 - 0.914) * t,
            1.0,
        ]
    } else {
        let t = norm;
        [
            0.973 + (0.918 - 0.973) * t,
            0.980 + (0.345 - 0.980) * t,
            0.988 + (0.047 - 0.988) * t,
            1.0,
        ]
    }
}

/// Maps mutational log-odds sensitivity (`ΔE` in `[-6.0, +1.0]`) to RGBA:
/// deleterious/intolerant crimson (`#e11d48`) at `<= -4.5` -> neutral white (`#f8fafc`) at `0.0` -> tolerant teal (`#14b8a6`) at `>= +0.5`.
#[inline]
#[must_use]
pub fn dms_sensitivity_rgba(delta_e: f32) -> [f32; 4] {
    if delta_e < 0.0 {
        let t = (-delta_e / 4.5).clamp(0.0, 1.0);
        [
            0.973 + (0.882 - 0.973) * t,
            0.980 + (0.114 - 0.980) * t,
            0.988 + (0.282 - 0.988) * t,
            1.0,
        ]
    } else {
        let t = (delta_e / 1.5).clamp(0.0, 1.0);
        [
            0.973 + (0.078 - 0.973) * t,
            0.980 + (0.722 - 0.980) * t,
            0.988 + (0.651 - 0.988) * t,
            1.0,
        ]
    }
}

#[inline]
const fn shapely_residue_rgba(res: Residue) -> [f32; 4] {
    match res {
        Residue::D | Residue::E => [0.902, 0.039, 0.039, 1.0],
        Residue::C | Residue::M => [0.902, 0.902, 0.0, 1.0],
        Residue::K | Residue::R => [0.078, 0.353, 1.0, 1.0],
        Residue::S | Residue::T => [0.980, 0.588, 0.0, 1.0],
        Residue::F | Residue::Y => [0.196, 0.196, 0.667, 1.0],
        Residue::N | Residue::Q => [0.0, 0.863, 0.863, 1.0],
        Residue::G => [0.922, 0.922, 0.922, 1.0],
        Residue::L | Residue::V | Residue::I => [0.059, 0.510, 0.059, 1.0],
        Residue::A => [0.784, 0.784, 0.784, 1.0],
        Residue::W => [0.706, 0.353, 0.706, 1.0],
        Residue::H => [0.510, 0.510, 0.824, 1.0],
        Residue::P => [0.863, 0.588, 0.510, 1.0],
        _ => [0.650, 0.720, 0.820, 1.0],
    }
}

#[inline]
fn state_3di_rgba(code: usize) -> [f32; 4] {
    let hue = ((code % 20) * 18) as f32;
    let sector = hue / 60.0;
    let chroma = 0.76_f32;
    let mid = chroma * (1.0 - ((sector % 2.0) - 1.0).abs());
    let (red, green, blue) = if sector < 1.0 {
        (chroma, mid, 0.0)
    } else if sector < 2.0 {
        (mid, chroma, 0.0)
    } else if sector < 3.0 {
        (0.0, chroma, mid)
    } else if sector < 4.0 {
        (0.0, mid, chroma)
    } else if sector < 5.0 {
        (mid, 0.0, chroma)
    } else {
        (chroma, 0.0, mid)
    };
    [red + 0.2, green + 0.2, blue + 0.2, 1.0]
}

#[inline]
const fn secondary_structure_rgba(ss: SecondaryStructure) -> [f32; 4] {
    match ss {
        SecondaryStructure::Helix => [0.90, 0.28, 0.55, 1.0],
        SecondaryStructure::Sheet => [0.95, 0.78, 0.20, 1.0],
        SecondaryStructure::Turn => [0.25, 0.78, 0.65, 1.0],
        SecondaryStructure::Loop => [0.62, 0.68, 0.76, 1.0],
    }
}

#[inline]
fn rainbow_n_to_c_rgba(r: usize, seq_len: usize) -> [f32; 4] {
    let denom = seq_len.saturating_sub(1).max(1) as f32;
    let t = (r as f32 / denom).clamp(0.0, 1.0);
    if t < 0.25 {
        let u = t * 4.0;
        [0.18, 0.35 + u * 0.55, 0.95, 1.0]
    } else if t < 0.50 {
        let u = (t - 0.25) * 4.0;
        [0.18 + u * 0.20, 0.90, 0.95 - u * 0.65, 1.0]
    } else if t < 0.75 {
        let u = (t - 0.50) * 4.0;
        [0.38 + u * 0.58, 0.90 - u * 0.12, 0.30 - u * 0.15, 1.0]
    } else {
        let u = (t - 0.75) * 4.0;
        [0.96, 0.78 - u * 0.54, 0.15 + u * 0.10, 1.0]
    }
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}
