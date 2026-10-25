//! Pass 1 & Pass 2 of the In-Tree 3D `NeRF` Molecular Renderer (`pvault_3d::ribbon`).
//!
//! - **Pass 1:** Smooth Catmull-Rom 3D Cartoon Ribbon tessellator over `BackboneResidueAtoms`, oriented by
//!   the peptide plane normal `cross(ca - n, o - c)` and modulated by `SecondaryStructure` (`Helix`, `Sheet`,
//!   `Turn`, `Loop`) with zero DSSP recalculation.
//! - **Pass 2:** Ray-Marched Shader Impostor instance generators (`AtomImpostorInstance`, `BondImpostorInstance`)
//!   for backbone/sidechain ball-and-stick and spatial contact capsules.

use crate::nerf::{BackboneResidueAtoms, cross, dot, normalize, sub};
use crate::wire::WireColumnStat;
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

/// Closed domain ADT governing 3D Cartoon Ribbon vertex coloring.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RibbonColorMode {
    #[default]
    ConservationEntropy = 0,
    SecondaryStructure = 1,
    RainbowNToC = 2,
    TargetSequenceMatch = 3,
}

impl RibbonColorMode {
    #[inline]
    #[must_use]
    pub const fn from_u8_lossy(raw: u8) -> Self {
        match raw {
            1 => Self::SecondaryStructure,
            2 => Self::RainbowNToC,
            3 => Self::TargetSequenceMatch,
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
        let ribbon_color_rgba = resolve_residue_color_with_target(
            r,
            ctx.seq_len,
            ss,
            ctx.mode,
            ctx.col_stats,
            is_violated,
            is_target_gap,
            is_target_sub,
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
#[must_use]
pub fn resolve_residue_color_with_mode(
    r: usize,
    seq_len: usize,
    ss: SecondaryStructure,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    is_violated: bool,
) -> [f32; 4] {
    resolve_residue_color_with_target(r, seq_len, ss, mode, col_stats, is_violated, false, false)
}

#[inline]
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates 4-mode color ramp alongside conserved violation, target deletion gap, and target substitution flags"
)]
pub fn resolve_residue_color_with_target(
    r: usize,
    seq_len: usize,
    ss: SecondaryStructure,
    mode: RibbonColorMode,
    col_stats: Option<&[WireColumnStat]>,
    is_violated: bool,
    is_target_gap: bool,
    is_target_sub: bool,
) -> [f32; 4] {
    if is_violated {
        return [1.0, 0.22, 0.18, 1.0];
    }
    if mode == RibbonColorMode::TargetSequenceMatch {
        if is_target_gap {
            return [0.32, 0.38, 0.48, 1.0];
        }
        if is_target_sub {
            return [0.96, 0.68, 0.16, 1.0];
        }
        return [0.12, 0.76, 0.70, 1.0];
    }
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
