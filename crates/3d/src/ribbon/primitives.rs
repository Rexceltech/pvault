//! 3D Representation Mesh Primitives: Uniform Cubic B-Spline Cartoon Ribbon, All-Atom Licorice
//! Sticks, Bondi VDW Spacefill Spheres, and Opaque Inner $C_\alpha$ Trace + Gaussian Molecular
//! Surface (`pvault_3d::ribbon::primitives`).

use super::coloring::{
    ResolvedResidueStyle, RibbonStyleContext, resolve_residue_color_with_mode,
    resolve_styled_vertex_rgba,
};
use super::{
    AtomImpostorInstance, BondImpostorInstance, RibbonColorMode, RibbonVertex, SplineSample,
    TargetColumnClass, cubic_bspline_sample, encode_dynamic_vertex_flags,
};
use crate::math::orthogonal_unit_axis;
use crate::nerf::{BackboneResidueAtoms, cross, dist_sq, dot, normalize, sub};
use crate::sidechain::{
    AtomElement, PlacedHeavyAtom, ReconstructedChainAtoms, VertexHeteroatomTag,
};
use crate::surface::{SurfaceResidueStyle, append_gaussian_molecular_surface};
use core::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};
use pvault_core::types::{Residue, SecondaryStructure};
use pvault_core::wire::WireColumnStat;

/// Subdivisions per residue along the uniform cubic B-spline cartoon ribbon (`INV-RIBBON-1`).
pub(super) const CARTOON_SUBDIVS: usize = 8;
/// Split-normal vertices per cartoon cross-section ring (`4` broad-face + `8` side-bevel vertices).
pub(super) const PROFILE_VERTS_PER_RING: usize = 12;
/// Quad strips around the cross-section perimeter (matching 8 unique ring perimeter stations).
const PROFILE_STRIP_EDGES: [(u32, u32); 8] = [
    (0, 1),
    (2, 3),
    (3, 4),
    (4, 5),
    (6, 7),
    (8, 9),
    (9, 10),
    (10, 11),
];
/// Indices into a 12-vertex ring giving the 8 unique perimeter positions in canonical order for caps.
const CAP_PERIMETER_INDICES: [usize; 8] = [0, 1, 3, 4, 6, 7, 9, 10];
/// Maximum squared $C_\alpha - C_\alpha$ distance (`25.0 Å²` = `5.0 Å`) treated as a contiguous
/// covalent peptide link in Cartoon ribbon splines and $C_\alpha$ cylinder impostors
/// (`INV-RIBBON-CHAIN-BREAK-SPLIT-1`).
pub const MAX_CONTIGUOUS_CA_BOND_SQ_ANG: f32 = 25.0;

const COS_22_5: f32 = 0.923_879_5;
const SIN_22_5: f32 = 0.382_683_44;
const FLAT_SIDE_EDGE_B: f32 = 0.96;
const FLAT_SIDE_EDGE_N: f32 = 0.28;

const LICORICE_MAIN_RADIUS: f32 = 0.25;
const LICORICE_SIDE_RADIUS: f32 = 0.21;
const CA_BRIDGE_RADIUS: f32 = 0.18;
/// Canonical radius (`0.30 Å`) of the opaque inner $C_\alpha$ trace inside `Surface` mode.
pub const SURFACE_INNER_TRACE_RADIUS: f32 = 0.30;
const GHOST_GAP_SPHERE_RADIUS: f32 = 0.95;

/// Structured endpoint for appending an opaque split-colored $C_\alpha$ inner-trace cylinder.
#[derive(Copy, Clone, Debug)]
pub struct CaTraceEndpoint {
    pub pos: [f32; 3],
    pub model_atom_idx: u16,
    pub ao_byte: u8,
    pub color_rgba: [f32; 4],
    pub flags: u8,
}

/// Appends a 10-sided split-colored $C_\alpha$ trace cylinder (`SURFACE_INNER_TRACE_RADIUS`)
/// between two endpoints, sharing the canonical cylinder primitive across single- and multi-chain
/// `Surface` builders.
pub fn append_ca_trace_cylinder(
    end_a: CaTraceEndpoint,
    end_b: CaTraceEndpoint,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let ep_a = CylinderEndpoint {
        pos: end_a.pos,
        rgba: end_a.color_rgba,
        col_idx: end_a.model_atom_idx,
        ao_byte: end_a.ao_byte,
        flags: end_a.flags,
    };
    let ep_b = CylinderEndpoint {
        pos: end_b.pos,
        rgba: end_b.color_rgba,
        col_idx: end_b.model_atom_idx,
        ao_byte: end_b.ao_byte,
        flags: end_b.flags,
    };
    append_split_cylinder(
        &ep_a,
        &ep_b,
        SURFACE_INNER_TRACE_RADIUS,
        10,
        vertices,
        indices,
    );
}

#[derive(Copy, Clone)]
pub(super) struct CylinderEndpoint {
    pub(super) pos: [f32; 3],
    pub(super) rgba: [f32; 4],
    pub(super) col_idx: u16,
    pub(super) ao_byte: u8,
    pub(super) flags: u8,
}

#[derive(Copy, Clone)]
pub(super) struct SphereSpec {
    pub(super) center: [f32; 3],
    pub(super) radius: f32,
    pub(super) rgba: [f32; 4],
    pub(super) col_idx: u16,
    pub(super) ao_byte: u8,
    pub(super) flags: u8,
    pub(super) lat_bands: usize,
    pub(super) lon_bands: usize,
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn neg3(a: [f32; 3]) -> [f32; 3] {
    [-a[0], -a[1], -a[2]]
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn smoothstep01(x: f32) -> f32 {
    let u = x.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn wrap_angle_pi(angle: f32) -> f32 {
    let mut a = (angle + PI).rem_euclid(TAU) - PI;
    if a <= -PI {
        a += TAU;
    }
    a
}

#[inline]
fn norm2(x: f32, y: f32) -> (f32, f32) {
    let inv = 1.0 / x.hypot(y).max(1e-12);
    (x * inv, y * inv)
}

/// Guaranteed right-handed unit orthonormal frame (`|T|=|N|=|B|=1`, `T × N = B`, `det = +1`).
#[derive(Copy, Clone, Debug)]
struct OrthonormalFrame {
    tangent: [f32; 3],
    normal: [f32; 3],
    binormal: [f32; 3],
}

impl OrthonormalFrame {
    /// Constructs a unit right-handed orthonormal triad by rotating an already-orthonormal
    /// Bishop reference basis `(tangent, u, v)` (where `tangent × u = v`) by roll angle `theta`.
    #[inline]
    fn from_bishop_roll(tangent: [f32; 3], u: [f32; 3], v: [f32; 3], theta: f32) -> Self {
        let (sin_th, cos_th) = theta.sin_cos();
        let normal = add3(scale3(u, cos_th), scale3(v, sin_th));
        let binormal = sub(scale3(v, cos_th), scale3(u, sin_th));
        Self {
            tangent,
            normal,
            binormal,
        }
    }
}

/// Continuous cartoon cross-section parameters (`flatness = 0.0` round octagon, `1.0` flat beveled ribbon).
#[derive(Copy, Clone, Debug, PartialEq)]
struct RibbonProfileParams {
    half_width: f32,
    half_thickness: f32,
    flatness: f32,
}

/// Precomputed 12-vertex split-normal cross-section offsets and unit normal weights.
#[derive(Copy, Clone, Debug)]
struct RingLayout {
    offsets: [(f32, f32); PROFILE_VERTS_PER_RING],
    normals: [(f32, f32); PROFILE_VERTS_PER_RING],
}

impl RibbonProfileParams {
    const HELIX: Self = Self {
        half_width: 1.22,
        half_thickness: 0.30,
        flatness: 1.0,
    };
    const SHEET: Self = Self {
        half_width: 1.42,
        half_thickness: 0.32,
        flatness: 1.0,
    };
    const COIL: Self = Self {
        half_width: 0.36,
        half_thickness: 0.36,
        flatness: 0.0,
    };
    const GAP: Self = Self {
        half_width: 0.20,
        half_thickness: 0.20,
        flatness: 0.0,
    };

    #[inline]
    const fn for_style(style: ResolvedResidueStyle) -> Self {
        if style.is_target_gap {
            Self::GAP
        } else {
            match style.secondary_structure {
                SecondaryStructure::Helix => Self::HELIX,
                SecondaryStructure::Sheet => Self::SHEET,
                SecondaryStructure::Turn | SecondaryStructure::Loop => Self::COIL,
            }
        }
    }

    #[inline]
    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            half_width: lerp_f32(self.half_width, other.half_width, t),
            half_thickness: lerp_f32(self.half_thickness, other.half_thickness, t),
            flatness: lerp_f32(self.flatness, other.flatness, t),
        }
    }

    /// Computes the 12 split-normal cross-section offsets `(b_off, n_off)` and unit normal weights
    /// `(b_norm, n_norm)` for this profile.
    #[inline]
    fn ring_layout(self) -> RingLayout {
        let hw = self.half_width.max(0.05);
        let ht = self.half_thickness.max(0.05);
        let f = self.flatness.clamp(0.0, 1.0);

        let bevel = (0.55 * ht).min(0.45 * hw);
        let w_in = lerp_f32(hw * SIN_22_5, (hw - bevel).max(0.05 * hw), f);
        let h_top = lerp_f32(ht * COS_22_5, ht, f);
        let hw_edge = lerp_f32(hw * COS_22_5, hw, f);
        let h_mid = lerp_f32(ht * SIN_22_5, bevel, f);

        let offsets = [
            // Broad top face (0..2)
            (w_in, h_top),
            (-w_in, h_top),
            // Left beveled side edge (2..6)
            (-w_in, h_top),
            (-hw_edge, h_mid),
            (-hw_edge, -h_mid),
            (-w_in, -h_top),
            // Broad bottom face (6..8)
            (-w_in, -h_top),
            (w_in, -h_top),
            // Right beveled side edge (8..12)
            (w_in, -h_top),
            (hw_edge, -h_mid),
            (hw_edge, h_mid),
            (w_in, h_top),
        ];

        let top_r = norm2(lerp_f32(SIN_22_5, 0.0, f), lerp_f32(COS_22_5, 1.0, f));
        let top_l = (-top_r.0, top_r.1);
        let bot_l = (-top_r.0, -top_r.1);
        let bot_r = (top_r.0, -top_r.1);

        let bev_ul = norm2(
            lerp_f32(-SIN_22_5, -FRAC_1_SQRT_2, f),
            lerp_f32(COS_22_5, FRAC_1_SQRT_2, f),
        );
        let bev_ll = (bev_ul.0, -bev_ul.1);
        let bev_lr = (-bev_ul.0, -bev_ul.1);
        let bev_ur = (-bev_ul.0, bev_ul.1);

        let side_ul = norm2(
            lerp_f32(-COS_22_5, -FLAT_SIDE_EDGE_B, f),
            lerp_f32(SIN_22_5, FLAT_SIDE_EDGE_N, f),
        );
        let side_ll = (side_ul.0, -side_ul.1);
        let side_lr = (-side_ul.0, -side_ul.1);
        let side_ur = (-side_ul.0, side_ul.1);

        let normals = [
            top_r, top_l, bev_ul, side_ul, side_ll, bev_ll, bot_l, bot_r, bev_lr, side_lr, side_ur,
            bev_ur,
        ];
        RingLayout { offsets, normals }
    }
}

#[derive(Default)]
struct CartoonScratch {
    samples: Vec<SplineSample>,
    tangents: Vec<[f32; 3]>,
    bishop_u: Vec<[f32; 3]>,
    bishop_v: Vec<[f32; 3]>,
    owner_ss: Vec<SecondaryStructure>,
    is_arrow_step: Vec<bool>,
    step_r: Vec<usize>,
    step_t: Vec<f32>,
    sheet_normals: Vec<Option<[f32; 3]>>,
    anchor_theta: Vec<Option<f32>>,
    theta: Vec<f32>,
    theta_tmp: Vec<f32>,
    frames: Vec<OrthonormalFrame>,
    profiles: Vec<RibbonProfileParams>,
    styles: Vec<ResolvedResidueStyle>,
}

impl CartoonScratch {
    fn clear_and_reserve(&mut self, seg_n: usize, sample_count: usize) {
        self.samples.clear();
        self.samples.reserve(sample_count);
        self.tangents.clear();
        self.tangents.reserve(sample_count);
        self.bishop_u.clear();
        self.bishop_u.reserve(sample_count);
        self.bishop_v.clear();
        self.bishop_v.reserve(sample_count);
        self.owner_ss.clear();
        self.owner_ss.reserve(sample_count);
        self.is_arrow_step.clear();
        self.is_arrow_step.reserve(sample_count);
        self.step_r.clear();
        self.step_r.reserve(sample_count);
        self.step_t.clear();
        self.step_t.reserve(sample_count);
        self.sheet_normals.clear();
        self.sheet_normals.resize(seg_n, None);
        self.anchor_theta.clear();
        self.anchor_theta.resize(sample_count, None);
        self.theta.clear();
        self.theta.resize(sample_count, 0.0);
        self.theta_tmp.clear();
        self.theta_tmp.resize(sample_count, 0.0);
        self.frames.clear();
        self.frames.reserve(sample_count);
        self.profiles.clear();
        self.profiles.reserve(sample_count);
        self.styles.clear();
        self.styles.reserve(sample_count);
    }
}

#[inline]
fn profile_for_step(
    style_r: ResolvedResidueStyle,
    style_next: ResolvedResidueStyle,
    is_sheet_arrow: bool,
    t: f32,
) -> RibbonProfileParams {
    let cs_r = RibbonProfileParams::for_style(style_r);
    let cs_next = RibbonProfileParams::for_style(style_next);
    if is_sheet_arrow {
        let peak_hw = cs_r.half_width * 1.55;
        let hw = if t <= 0.125 {
            lerp_f32(cs_r.half_width, peak_hw, t / 0.125)
        } else {
            lerp_f32(peak_hw, cs_next.half_width, (t - 0.125) / 0.875)
        };
        let tip_ease = smoothstep01((t - 0.625) / 0.375);
        return RibbonProfileParams {
            half_width: hw,
            half_thickness: lerp_f32(cs_r.half_thickness, cs_next.half_thickness, tip_ease),
            flatness: lerp_f32(cs_r.flatness, cs_next.flatness, tip_ease),
        };
    }
    if style_r.secondary_structure == style_next.secondary_structure
        && style_r.is_target_gap == style_next.is_target_gap
    {
        return cs_r;
    }
    // 4-substep smoothstep transition centered at the residue boundary t = 0.5 (t in [0.25, 0.75]).
    let ease = smoothstep01((t - 0.25) / 0.5);
    cs_r.lerp(cs_next, ease)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "CARTOON_SUBDIVS = 8 and step index s <= 8 are exact in f32"
)]
fn sample_segment_bspline(
    seg_atoms: &[BackboneResidueAtoms],
    seg_styles: &[ResolvedResidueStyle],
    scratch: &mut CartoonScratch,
) {
    let seg_n = seg_atoms.len();
    let sample_count = (seg_n - 1) * CARTOON_SUBDIVS + 1;
    scratch.clear_and_reserve(seg_n, sample_count);

    let mut prev_tangent = [1.0f32, 0.0, 0.0];
    for r in 0..(seg_n - 1) {
        let p1 = seg_atoms[r].ca;
        let p2 = seg_atoms[r + 1].ca;
        let p0 = if r == 0 {
            sub(scale3(p1, 2.0), p2)
        } else {
            seg_atoms[r - 1].ca
        };
        let p3 = if r + 2 < seg_n {
            seg_atoms[r + 2].ca
        } else {
            sub(scale3(p2, 2.0), p1)
        };
        let chord = sub(p2, p1);
        let style_r = seg_styles[r];
        let style_next = seg_styles[r + 1];
        let is_arrow = !style_r.is_target_gap
            && style_r.secondary_structure == SecondaryStructure::Sheet
            && (style_next.secondary_structure != SecondaryStructure::Sheet
                || style_next.is_target_gap);
        let steps = if r + 2 == seg_n {
            CARTOON_SUBDIVS + 1
        } else {
            CARTOON_SUBDIVS
        };

        for s in 0..steps {
            let t = (s as f32) / (CARTOON_SUBDIVS as f32);
            let sample = cubic_bspline_sample(p0, p1, p2, p3, t);
            let tangent = if dot(sample.first_deriv, sample.first_deriv) > 1e-12 {
                normalize(sample.first_deriv)
            } else if dot(chord, chord) > 1e-12 {
                normalize(chord)
            } else {
                prev_tangent
            };
            prev_tangent = tangent;

            let style = if t < 0.5 { style_r } else { style_next };
            let owner_ss = if is_arrow && t < 1.0 {
                SecondaryStructure::Sheet
            } else {
                style.secondary_structure
            };
            scratch.samples.push(sample);
            scratch.tangents.push(tangent);
            scratch.owner_ss.push(owner_ss);
            scratch.is_arrow_step.push(is_arrow);
            scratch.step_r.push(r);
            scratch.step_t.push(t);
            scratch
                .profiles
                .push(profile_for_step(style_r, style_next, is_arrow, t));
            scratch.styles.push(style);
        }
    }
}

fn compute_bishop_reference_frames(scratch: &mut CartoonScratch) {
    let m = scratch.tangents.len();
    if m == 0 {
        return;
    }
    let t0 = scratch.tangents[0];
    let u0 = orthogonal_unit_axis(t0);
    let v0 = normalize(cross(t0, u0));
    scratch.bishop_u.push(u0);
    scratch.bishop_v.push(v0);

    for k in 1..m {
        let t_prev = scratch.tangents[k - 1];
        let t_curr = scratch.tangents[k];
        let u_prev = scratch.bishop_u[k - 1];
        let c = dot(t_prev, t_curr);
        let u_transported = if 1.0 + c > 1e-6 {
            let factor = dot(u_prev, t_curr) / (1.0 + c);
            sub(u_prev, scale3(add3(t_prev, t_curr), factor))
        } else {
            // Exact pi-rotation of u_prev around v_prev for antiparallel 180-deg hairpin steps.
            neg3(u_prev)
        };
        let u_ortho = sub(u_transported, scale3(t_curr, dot(u_transported, t_curr)));
        let u_curr = if dot(u_ortho, u_ortho) > 1e-12 {
            normalize(u_ortho)
        } else {
            orthogonal_unit_axis(t_curr)
        };
        let v_curr = normalize(cross(t_curr, u_curr));
        scratch.bishop_u.push(u_curr);
        scratch.bishop_v.push(v_curr);
    }
}

fn compute_sheet_run_normals(
    seg_atoms: &[BackboneResidueAtoms],
    seg_styles: &[ResolvedResidueStyle],
    sheet_normals: &mut [Option<[f32; 3]>],
) {
    let seg_n = seg_atoms.len();
    let mut prev_valid: Option<[f32; 3]> = None;
    for r in 0..seg_n {
        if seg_styles[r].secondary_structure != SecondaryStructure::Sheet {
            prev_valid = None;
            sheet_normals[r] = None;
            continue;
        }
        let a = &seg_atoms[r];
        let raw = cross(sub(a.c, a.ca), sub(a.o, a.c));
        let len_sq = dot(raw, raw);
        if !len_sq.is_finite() || len_sq < 1e-12 {
            sheet_normals[r] = None;
            continue;
        }
        let mut n = scale3(raw, 1.0 / len_sq.sqrt());
        if let Some(prev) = prev_valid
            && dot(n, prev) < 0.0
        {
            n = neg3(n);
        }
        prev_valid = Some(n);
        sheet_normals[r] = Some(n);
    }
}

fn compute_anchored_roll_angles(seg_styles: &[ResolvedResidueStyle], scratch: &mut CartoonScratch) {
    let m = scratch.samples.len();
    for k in 0..m {
        let t_vec = scratch.tangents[k];
        let u_vec = scratch.bishop_u[k];
        let v_vec = scratch.bishop_v[k];
        let ss = scratch.owner_ss[k];

        let target_opt = match ss {
            SecondaryStructure::Helix => Some(neg3(scratch.samples[k].second_deriv)),
            SecondaryStructure::Sheet => {
                let r = scratch.step_r[k];
                let t = scratch.step_t[k];
                let both_sheet = seg_styles[r].secondary_structure == SecondaryStructure::Sheet
                    && seg_styles[r + 1].secondary_structure == SecondaryStructure::Sheet;
                if both_sheet {
                    match (scratch.sheet_normals[r], scratch.sheet_normals[r + 1]) {
                        (Some(nr), Some(nr1)) => Some(lerp3(nr, nr1, t)),
                        (Some(nr), None) => Some(nr),
                        (None, Some(nr1)) => Some(nr1),
                        (None, None) => None,
                    }
                } else if scratch.is_arrow_step[k] || t < 0.5 {
                    scratch.sheet_normals[r]
                } else {
                    scratch.sheet_normals[r + 1]
                }
            }
            SecondaryStructure::Loop | SecondaryStructure::Turn => None,
        };

        let Some(raw_tgt) = target_opt else {
            continue;
        };
        let proj = sub(raw_tgt, scale3(t_vec, dot(raw_tgt, t_vec)));
        let proj_len_sq = dot(proj, proj);
        if !proj_len_sq.is_finite() || proj_len_sq < 1e-8 {
            continue;
        }
        let tgt = scale3(proj, 1.0 / proj_len_sq.sqrt());
        let roll = dot(tgt, v_vec).atan2(dot(tgt, u_vec));
        if roll.is_finite() {
            scratch.anchor_theta[k] = Some(roll);
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Unanchored gap length is bounded by protein chain samples and precision loss is negligible for roll interpolation"
)]
fn unwrap_and_fill_roll_angles(scratch: &mut CartoonScratch) {
    let m = scratch.anchor_theta.len();
    // Stages 2b & 2c: Bishop-basis Sheet run sign selection + anchor-first continuous unwrapping.
    let mut prev_unwrapped: Option<f32> = None;
    let mut sheet_run_decided = false;
    let mut sheet_run_flip = false;
    for k in 0..m {
        let is_sheet = scratch.owner_ss[k] == SecondaryStructure::Sheet;
        if !is_sheet {
            sheet_run_decided = false;
            sheet_run_flip = false;
        }
        let Some(raw_th) = scratch.anchor_theta[k] else {
            continue;
        };
        if is_sheet && !sheet_run_decided {
            sheet_run_decided = true;
            if let Some(prev) = prev_unwrapped
                && wrap_angle_pi(raw_th - prev).abs() > FRAC_PI_2
            {
                sheet_run_flip = true;
            }
        }
        let adjusted = if is_sheet && sheet_run_flip {
            raw_th + PI
        } else {
            raw_th
        };
        let unwrapped = match prev_unwrapped {
            None => adjusted,
            Some(prev) => prev + wrap_angle_pi(adjusted - prev),
        };
        scratch.anchor_theta[k] = Some(unwrapped);
        prev_unwrapped = Some(unwrapped);
    }

    // Stage 2d: Interpolate unanchored runs across already-unwrapped bounding anchors.
    let first_anchor = scratch.anchor_theta.iter().position(Option::is_some);
    let Some(first_idx) = first_anchor else {
        scratch.theta.fill(0.0);
        return;
    };
    let first_val = scratch.anchor_theta[first_idx].unwrap_or(0.0);
    scratch.theta[..=first_idx].fill(first_val);

    let mut left_idx = first_idx;
    let mut left_val = first_val;
    for k in (first_idx + 1)..m {
        let Some(right_val) = scratch.anchor_theta[k] else {
            continue;
        };
        scratch.theta[k] = right_val;
        if k > left_idx + 1 {
            let span = (k - left_idx) as f32;
            for (offset, slot) in scratch.theta[(left_idx + 1)..k].iter_mut().enumerate() {
                let u = ((offset + 1) as f32) / span;
                *slot = lerp_f32(left_val, right_val, smoothstep01(u));
            }
        }
        left_idx = k;
        left_val = right_val;
    }
    if left_idx + 1 < m {
        scratch.theta[(left_idx + 1)..m].fill(left_val);
    }

    // Smooth direct Helix <-> Sheet transitions (+/- 3 substeps) on the continuous unwrapped array.
    smooth_direct_helix_sheet_boundaries(scratch);
}

fn smooth_direct_helix_sheet_boundaries(scratch: &mut CartoonScratch) {
    let m = scratch.theta.len();
    if m < 3 {
        return;
    }
    let mut has_direct_boundary = false;
    for k in 1..m {
        let pair = (scratch.owner_ss[k - 1], scratch.owner_ss[k]);
        if matches!(
            pair,
            (SecondaryStructure::Helix, SecondaryStructure::Sheet)
                | (SecondaryStructure::Sheet, SecondaryStructure::Helix)
        ) {
            has_direct_boundary = true;
            break;
        }
    }
    if !has_direct_boundary {
        return;
    }
    for _pass in 0..3 {
        scratch.theta_tmp.copy_from_slice(&scratch.theta);
        for k in 1..m {
            let pair = (scratch.owner_ss[k - 1], scratch.owner_ss[k]);
            if !matches!(
                pair,
                (SecondaryStructure::Helix, SecondaryStructure::Sheet)
                    | (SecondaryStructure::Sheet, SecondaryStructure::Helix)
            ) {
                continue;
            }
            let lo = k.saturating_sub(3).max(1);
            let hi = (k + 3).min(m - 2);
            for j in lo..=hi {
                scratch.theta_tmp[j] = 0.25 * scratch.theta[j - 1]
                    + 0.50 * scratch.theta[j]
                    + 0.25 * scratch.theta[j + 1];
            }
        }
        scratch.theta.copy_from_slice(&scratch.theta_tmp);
    }
}

fn reconstruct_orthonormal_frames(scratch: &mut CartoonScratch) {
    let m = scratch.tangents.len();
    for k in 0..m {
        scratch.frames.push(OrthonormalFrame::from_bishop_roll(
            scratch.tangents[k],
            scratch.bishop_u[k],
            scratch.bishop_v[k],
            scratch.theta[k],
        ));
    }
}

fn emit_end_cap(
    center: [f32; 3],
    ring_start: usize,
    cap_normal: [f32; 3],
    style: ResolvedResidueStyle,
    flip_winding: bool,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let Ok(center_idx) = u32::try_from(vertices.len()) else {
        return;
    };
    vertices.push(RibbonVertex {
        position: center,
        normal: cap_normal,
        color_rgba: style.ribbon_color_rgba,
        model_atom_idx: style.model_atom_idx,
        ao_byte: 0,
        flags: style.dynamic_flags,
    });
    let Ok(rim_base) = u32::try_from(vertices.len()) else {
        return;
    };
    for &perim_offset in &CAP_PERIMETER_INDICES {
        let pos = vertices[ring_start + perim_offset].position;
        vertices.push(RibbonVertex {
            position: pos,
            normal: cap_normal,
            color_rgba: style.ribbon_color_rgba,
            model_atom_idx: style.model_atom_idx,
            ao_byte: 0,
            flags: style.dynamic_flags,
        });
    }
    let rim_count = 8u32;
    for i in 0..rim_count {
        let next_i = (i + 1) % rim_count;
        if flip_winding {
            indices.extend_from_slice(&[center_idx, rim_base + next_i, rim_base + i]);
        } else {
            indices.extend_from_slice(&[center_idx, rim_base + i, rim_base + next_i]);
        }
    }
}

fn emit_cartoon_segment_mesh(
    scratch: &CartoonScratch,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let m = scratch.samples.len();
    if m < 2 {
        return;
    }
    // Upfront u32 vertex index bounds check (m rings * 12 + 2 caps * 9 vertices).
    let expected_verts = m * PROFILE_VERTS_PER_RING + 18;
    if u32::try_from(vertices.len().saturating_add(expected_verts)).is_err() {
        return;
    }

    let seg_start_vert = vertices.len();
    let mut cached_profile = scratch.profiles[0];
    let mut layout = cached_profile.ring_layout();
    for k in 0..m {
        let center = scratch.samples[k].position;
        let frame = scratch.frames[k];
        let style = scratch.styles[k];
        let prof = scratch.profiles[k];
        if prof != cached_profile {
            cached_profile = prof;
            layout = prof.ring_layout();
        }
        for (&(w_off, h_off), &(w_norm, h_norm)) in layout.offsets.iter().zip(layout.normals.iter())
        {
            let pos = [
                center[0] + frame.binormal[0] * w_off + frame.normal[0] * h_off,
                center[1] + frame.binormal[1] * w_off + frame.normal[1] * h_off,
                center[2] + frame.binormal[2] * w_off + frame.normal[2] * h_off,
            ];
            let norm = [
                frame.binormal[0] * w_norm + frame.normal[0] * h_norm,
                frame.binormal[1] * w_norm + frame.normal[1] * h_norm,
                frame.binormal[2] * w_norm + frame.normal[2] * h_norm,
            ];
            vertices.push(RibbonVertex {
                position: pos,
                normal: norm,
                color_rgba: style.ribbon_color_rgba,
                model_atom_idx: style.model_atom_idx,
                ao_byte: 0,
                flags: style.dynamic_flags,
            });
        }
    }

    let stride_u32 = u32::try_from(PROFILE_VERTS_PER_RING).unwrap_or(12);
    let Ok(seg_base_u32) = u32::try_from(seg_start_vert) else {
        return;
    };
    for i in 0..(m - 1) {
        let Ok(i_u32) = u32::try_from(i) else {
            break;
        };
        let base = seg_base_u32 + i_u32 * stride_u32;
        let next = base + stride_u32;
        let mut ring_tris = [0u32; 48];
        for (edge_idx, &(k, k_next)) in PROFILE_STRIP_EDGES.iter().enumerate() {
            let off = edge_idx * 6;
            ring_tris[off] = base + k;
            ring_tris[off + 1] = next + k;
            ring_tris[off + 2] = next + k_next;
            ring_tris[off + 3] = base + k;
            ring_tris[off + 4] = next + k_next;
            ring_tris[off + 5] = base + k_next;
        }
        indices.extend_from_slice(&ring_tris);
    }

    // Closed outward-CCW end-caps for start (normal = -T[0]) and end (normal = +T[m-1]).
    emit_end_cap(
        scratch.samples[0].position,
        seg_start_vert,
        neg3(scratch.frames[0].tangent),
        scratch.styles[0],
        false,
        vertices,
        indices,
    );
    emit_end_cap(
        scratch.samples[m - 1].position,
        seg_start_vert + (m - 1) * PROFILE_VERTS_PER_RING,
        scratch.frames[m - 1].tangent,
        scratch.styles[m - 1],
        true,
        vertices,
        indices,
    );
}

fn append_contiguous_cartoon_segment(
    seg_atoms: &[BackboneResidueAtoms],
    seg_styles: &[ResolvedResidueStyle],
    scratch: &mut CartoonScratch,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let seg_n = seg_styles.len().min(seg_atoms.len());
    if seg_n < 2 {
        return;
    }
    let atoms_slice = &seg_atoms[..seg_n];
    let styles_slice = &seg_styles[..seg_n];
    sample_segment_bspline(atoms_slice, styles_slice, scratch);
    compute_bishop_reference_frames(scratch);
    compute_sheet_run_normals(atoms_slice, styles_slice, &mut scratch.sheet_normals);
    compute_anchored_roll_angles(styles_slice, scratch);
    unwrap_and_fill_roll_angles(scratch);
    reconstruct_orthonormal_frames(scratch);
    emit_cartoon_segment_mesh(scratch, vertices, indices);
}

pub(super) fn append_bspline_cartoon_ribbon(
    atoms: &[BackboneResidueAtoms],
    residue_styles: &[ResolvedResidueStyle],
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let n = residue_styles.len().min(atoms.len());
    if n < 2 {
        return;
    }
    let total_samples = (n - 1) * CARTOON_SUBDIVS + 1;
    vertices.reserve(total_samples * PROFILE_VERTS_PER_RING + 18);
    indices.reserve(total_samples.saturating_sub(1) * PROFILE_STRIP_EDGES.len() * 6 + 48);

    let mut scratch = CartoonScratch::default();
    let mut seg_start = 0usize;
    while seg_start < n {
        let mut seg_end = seg_start + 1;
        while seg_end < n
            && dist_sq(atoms[seg_end - 1].ca, atoms[seg_end].ca) <= MAX_CONTIGUOUS_CA_BOND_SQ_ANG
        {
            seg_end += 1;
        }
        if seg_end - seg_start >= 2 {
            append_contiguous_cartoon_segment(
                &atoms[seg_start..seg_end],
                &residue_styles[seg_start..seg_end],
                &mut scratch,
                vertices,
                indices,
            );
        }
        seg_start = seg_end;
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Low-poly sphere band indices <= 16 are exact in f32"
)]
pub(super) fn append_low_poly_sphere(
    spec: &SphereSpec,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let lat_bands = spec.lat_bands.max(4);
    let lon_bands = spec.lon_bands.max(6);
    let verts_needed = (lat_bands + 1) * (lon_bands + 1);
    let indices_needed = lat_bands * lon_bands * 6;
    let start_vert = vertices.len();
    vertices.reserve(verts_needed);
    indices.reserve(indices_needed);

    for lat in 0..=lat_bands {
        let theta = ((lat as f32) * PI) / (lat_bands as f32);
        let (sin_theta, cos_theta) = theta.sin_cos();
        for lon in 0..=lon_bands {
            let phi = ((lon as f32) * 2.0 * PI) / (lon_bands as f32);
            let (sin_phi, cos_phi) = phi.sin_cos();
            let nx = cos_phi * sin_theta;
            let ny = cos_theta;
            let nz = sin_phi * sin_theta;
            vertices.push(RibbonVertex {
                position: [
                    spec.center[0] + spec.radius * nx,
                    spec.center[1] + spec.radius * ny,
                    spec.center[2] + spec.radius * nz,
                ],
                normal: [nx, ny, nz],
                color_rgba: spec.rgba,
                model_atom_idx: spec.col_idx,
                ao_byte: spec.ao_byte,
                flags: spec.flags,
            });
        }
    }

    let stride = lon_bands + 1;
    for lat in 0..lat_bands {
        for lon in 0..lon_bands {
            let first = u32::try_from(start_vert + lat * stride + lon).unwrap_or(0);
            let second = first + u32::try_from(stride).unwrap_or(0);
            if lat > 0 {
                indices.extend_from_slice(&[first, first + 1, second]);
            }
            if lat + 1 < lat_bands {
                indices.extend_from_slice(&[second, first + 1, second + 1]);
            }
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Cylinder side count <= 16 is exact in f32"
)]
pub(super) fn append_split_cylinder(
    end_a: &CylinderEndpoint,
    end_b: &CylinderEndpoint,
    radius: f32,
    sides: usize,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let diff = sub(end_b.pos, end_a.pos);
    let len_sq = dot(diff, diff);
    if len_sq < 1e-8 || !len_sq.is_finite() {
        return;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    let tangent = [diff[0] * inv_len, diff[1] * inv_len, diff[2] * inv_len];
    let up_ref = if tangent[1].abs() > 0.9 {
        [1.0_f32, 0.0, 0.0]
    } else {
        [0.0_f32, 1.0, 0.0]
    };
    let binorm = normalize(cross(tangent, up_ref));
    let norm_axis = normalize(cross(binorm, tangent));
    let mid_pos = [
        f32::midpoint(end_a.pos[0], end_b.pos[0]),
        f32::midpoint(end_a.pos[1], end_b.pos[1]),
        f32::midpoint(end_a.pos[2], end_b.pos[2]),
    ];

    let n_sides = sides.max(6);
    vertices.reserve(n_sides * 4);
    indices.reserve(n_sides * 12);

    let emit_ring = |verts: &mut Vec<RibbonVertex>, center: [f32; 3], ep: &CylinderEndpoint| {
        let base = verts.len();
        for s in 0..n_sides {
            let ang = ((s as f32) * 2.0 * PI) / (n_sides as f32);
            let (si, co) = ang.sin_cos();
            let nx = binorm[0].mul_add(co, norm_axis[0] * si);
            let ny = binorm[1].mul_add(co, norm_axis[1] * si);
            let nz = binorm[2].mul_add(co, norm_axis[2] * si);
            verts.push(RibbonVertex {
                position: [
                    center[0] + nx * radius,
                    center[1] + ny * radius,
                    center[2] + nz * radius,
                ],
                normal: [nx, ny, nz],
                color_rgba: ep.rgba,
                model_atom_idx: ep.col_idx,
                ao_byte: ep.ao_byte,
                flags: ep.flags,
            });
        }
        base
    };

    let ring0 = emit_ring(vertices, end_a.pos, end_a);
    let ring_mid_a = emit_ring(vertices, mid_pos, end_a);
    let ring_mid_b = emit_ring(vertices, mid_pos, end_b);
    let ring1 = emit_ring(vertices, end_b.pos, end_b);

    let sides_u32 = u32::try_from(n_sides).unwrap_or(6);
    for (r_start, r_end) in [(ring0, ring_mid_a), (ring_mid_b, ring1)] {
        let base_s = u32::try_from(r_start).unwrap_or(0);
        let base_e = u32::try_from(r_end).unwrap_or(0);
        for s in 0..sides_u32 {
            let s_next = (s + 1) % sides_u32;
            indices.extend_from_slice(&[
                base_s + s,
                base_e + s,
                base_e + s_next,
                base_s + s,
                base_e + s_next,
                base_s + s_next,
            ]);
        }
    }
}

#[inline]
fn atom_licorice_joint_radius(atom: &PlacedHeavyAtom) -> f32 {
    if atom.is_main_chain {
        if atom.cif_name == "O" {
            LICORICE_SIDE_RADIUS * 1.05
        } else {
            LICORICE_MAIN_RADIUS
        }
    } else if atom.element == AtomElement::Carbon {
        LICORICE_SIDE_RADIUS
    } else {
        (LICORICE_SIDE_RADIUS * 1.18).min(0.28)
    }
}

#[inline]
fn resolve_atom_endpoint(
    atom: &PlacedHeavyAtom,
    ctx: &RibbonStyleContext<'_>,
) -> (CylinderEndpoint, TargetColumnClass) {
    let r = usize::from(atom.col_idx);
    let is_violated = ctx.is_atom_violated(atom.col_idx);
    let target_class = ctx.classify_target_at(r);
    let dyn_flags = encode_dynamic_vertex_flags(is_violated, target_class);
    let flags = dyn_flags | atom.hetero_tag.to_flags_nibble();
    let rgba = resolve_styled_vertex_rgba(
        r,
        atom.ao_byte,
        atom.hetero_tag,
        false,
        is_violated,
        target_class,
        ctx,
    );
    (
        CylinderEndpoint {
            pos: atom.pos,
            rgba,
            col_idx: atom.col_idx,
            ao_byte: atom.ao_byte,
            flags,
        },
        target_class,
    )
}

/// Appends IUPAC all-atom licorice sticks across all residues (`Stick` mode) or a selected subset
/// (`Cartoon` focus + violated sidechains).
pub(super) fn append_licorice_sticks_for_chain(
    chain_atoms: &ReconstructedChainAtoms,
    residue_filter: Option<&[bool]>,
    include_inter_residue_bonds: bool,
    ctx: &RibbonStyleContext<'_>,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let m = chain_atoms.atoms.len();
    if m == 0 {
        return;
    }

    let mut endpoints = Vec::with_capacity(m);
    let mut atom_emitted = vec![false; m];

    for (idx, atom) in chain_atoms.atoms.iter().enumerate() {
        let r = usize::from(atom.col_idx);
        let selected = residue_filter.is_none_or(|mask| mask.get(r).copied().unwrap_or(false));
        let (ep, target_class) = resolve_atom_endpoint(atom, ctx);
        let skip_sidechain_on_gap = target_class == TargetColumnClass::Gap && !atom.is_main_chain;
        if selected && !skip_sidechain_on_gap {
            atom_emitted[idx] = true;
            append_low_poly_sphere(
                &SphereSpec {
                    center: atom.pos,
                    radius: atom_licorice_joint_radius(atom),
                    rgba: ep.rgba,
                    col_idx: ep.col_idx,
                    ao_byte: ep.ao_byte,
                    flags: ep.flags,
                    lat_bands: 8,
                    lon_bands: 10,
                },
                vertices,
                indices,
            );
        }
        endpoints.push(ep);
    }

    for bond in &chain_atoms.bonds {
        let ia = bond.atom_a as usize;
        let ib = bond.atom_b as usize;
        if ia >= m || ib >= m || !atom_emitted[ia] || !atom_emitted[ib] {
            continue;
        }
        let atom_a = &chain_atoms.atoms[ia];
        let atom_b = &chain_atoms.atoms[ib];
        let inter_residue = atom_a.col_idx != atom_b.col_idx;
        if inter_residue && !include_inter_residue_bonds {
            continue;
        }
        let radius = if bond.is_ca_trace_bridge {
            CA_BRIDGE_RADIUS
        } else if bond.is_main_chain && atom_a.cif_name != "O" && atom_b.cif_name != "O" {
            LICORICE_MAIN_RADIUS
        } else {
            LICORICE_SIDE_RADIUS
        };
        let sides = if bond.is_ca_trace_bridge { 8 } else { 10 };
        append_split_cylinder(
            &endpoints[ia],
            &endpoints[ib],
            radius,
            sides,
            vertices,
            indices,
        );
    }
}

/// Appends Bondi van der Waals CPK spacefill spheres (`Sphere` mode).
pub(super) fn append_vdw_spheres_for_chain(
    chain_atoms: &ReconstructedChainAtoms,
    ctx: &RibbonStyleContext<'_>,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    for atom in &chain_atoms.atoms {
        let r = usize::from(atom.col_idx);
        let target_class = ctx.classify_target_at(r);
        let is_gap = target_class == TargetColumnClass::Gap;
        if is_gap && atom.cif_name != "CA" {
            continue;
        }
        let is_violated = ctx.is_atom_violated(atom.col_idx);
        let dyn_flags = encode_dynamic_vertex_flags(is_violated, target_class);
        let hetero = if is_gap {
            VertexHeteroatomTag::NoneOrCarbon
        } else {
            atom.hetero_tag
        };
        let rgba = resolve_styled_vertex_rgba(
            r,
            atom.ao_byte,
            hetero,
            false,
            is_violated,
            target_class,
            ctx,
        );
        append_low_poly_sphere(
            &SphereSpec {
                center: atom.pos,
                radius: if is_gap {
                    GHOST_GAP_SPHERE_RADIUS
                } else {
                    atom.vdw_radius
                },
                rgba,
                col_idx: atom.col_idx,
                ao_byte: atom.ao_byte,
                flags: dyn_flags | hetero.to_flags_nibble(),
                lat_bands: 10,
                lon_bands: 14,
            },
            vertices,
            indices,
        );
    }
}

/// Appends the `0.30 Å` opaque inner $C_\alpha$ trace (`0..opaque_index_count`) followed by the
/// translucent (`alpha = 0.86`, `VERTEX_FLAG_SURFACE`) Gaussian molecular surface (`Surface` mode).
pub(super) fn build_surface_with_inner_trace(
    atoms: &[BackboneResidueAtoms],
    chain_atoms: &ReconstructedChainAtoms,
    ctx: &RibbonStyleContext<'_>,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) -> u32 {
    let n = atoms.len();
    let mut ca_endpoints = Vec::with_capacity(n);
    let mut surface_styles = Vec::with_capacity(n);

    for (r, bb) in atoms.iter().enumerate() {
        let col_u16 = u16::try_from(r).unwrap_or(u16::MAX);
        let ao_byte = chain_atoms
            .residue_ca_ao_bytes
            .get(r)
            .copied()
            .unwrap_or(255);
        let is_violated = ctx.is_atom_violated(col_u16);
        let target_class = ctx.classify_target_at(r);
        let dyn_flags = encode_dynamic_vertex_flags(is_violated, target_class);
        let trace_rgba = resolve_styled_vertex_rgba(
            r,
            ao_byte,
            VertexHeteroatomTag::NoneOrCarbon,
            false,
            is_violated,
            target_class,
            ctx,
        );
        ca_endpoints.push(CylinderEndpoint {
            pos: bb.ca,
            rgba: trace_rgba,
            col_idx: col_u16,
            ao_byte,
            flags: dyn_flags,
        });
        surface_styles.push(SurfaceResidueStyle {
            rgb: [trace_rgba[0], trace_rgba[1], trace_rgba[2]],
            dynamic_flags: dyn_flags,
        });
    }

    for r in 0..n.saturating_sub(1) {
        if dist_sq(ca_endpoints[r].pos, ca_endpoints[r + 1].pos) < 64.0 {
            append_split_cylinder(
                &ca_endpoints[r],
                &ca_endpoints[r + 1],
                SURFACE_INNER_TRACE_RADIUS,
                10,
                vertices,
                indices,
            );
        }
    }
    let opaque_index_count = u32::try_from(indices.len()).unwrap_or(u32::MAX);

    let sap_basis: Option<Vec<f32>> = (ctx.mode == RibbonColorMode::SurfaceAggregationPropensity)
        .then(|| (0..n).map(|r| ctx.sap_ao_bm_basis(r)).collect());

    let filtered_atoms: Vec<PlacedHeavyAtom>;
    let surface_atom_slice: &[PlacedHeavyAtom] = if ctx.valid_target.is_some() {
        filtered_atoms = chain_atoms
            .atoms
            .iter()
            .copied()
            .filter(|a| {
                let r = usize::from(a.col_idx);
                ctx.classify_target_at(r) != TargetColumnClass::Gap || a.is_main_chain
            })
            .collect();
        &filtered_atoms
    } else {
        &chain_atoms.atoms
    };

    append_gaussian_molecular_surface(
        surface_atom_slice,
        &surface_styles,
        sap_basis.as_deref(),
        vertices,
        indices,
    );

    opaque_index_count
}

pub(super) fn build_impostor_buffers(
    seq: &[Residue],
    atoms: &[BackboneResidueAtoms],
    residue_styles: &[ResolvedResidueStyle],
    col_stats: Option<&[WireColumnStat]>,
    n: usize,
) -> (Vec<AtomImpostorInstance>, Vec<BondImpostorInstance>) {
    let len_stat = col_stats.map_or(n, <[WireColumnStat]>::len).max(1);
    let mut atom_impostors = Vec::with_capacity(n * 2);
    let mut bond_impostors = Vec::with_capacity(n * 2);
    for (r, style) in residue_styles.iter().enumerate().take(n) {
        let is_violated = style.is_violated;
        let base_color = resolve_residue_color_with_mode(
            r,
            len_stat,
            style.secondary_structure,
            RibbonColorMode::ConservationEntropy,
            col_stats,
            is_violated,
        );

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
        if r + 1 < n && dist_sq(atoms[r].ca, atoms[r + 1].ca) <= MAX_CONTIGUOUS_CA_BOND_SQ_ANG {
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
