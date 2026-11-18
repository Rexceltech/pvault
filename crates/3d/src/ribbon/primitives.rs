//! 3D Representation Mesh Primitives: Catmull-Rom Peptide Ribbon, All-Atom Licorice Sticks,
//! Bondi VDW Spacefill Spheres, and Opaque Inner $C_\alpha$ Trace + Gaussian Molecular Surface
//! (`pvault_3d::ribbon::primitives`).

use super::coloring::{
    ResolvedResidueStyle, RibbonStyleContext, resolve_residue_color_with_mode,
    resolve_styled_vertex_rgba,
};
use super::{
    AtomImpostorInstance, BondImpostorInstance, RibbonColorMode, RibbonVertex, TargetColumnClass,
    catmull_rom_point, encode_dynamic_vertex_flags,
};
use crate::nerf::{BackboneResidueAtoms, cross, dist_sq, dot, normalize, sub};
use crate::sidechain::{
    AtomElement, PlacedHeavyAtom, ReconstructedChainAtoms, VertexHeteroatomTag,
};
use crate::surface::{SurfaceResidueStyle, append_gaussian_molecular_surface};
use core::f32::consts::PI;
use pvault_core::types::{Residue, SecondaryStructure};
use pvault_core::wire::WireColumnStat;

pub(super) const RING_SIDES: usize = 6;
/// Maximum squared $C_\alpha - C_\alpha$ distance (`25.0 Å²` = `5.0 Å`) treated as a contiguous
/// covalent peptide link in Cartoon ribbon splines and $C_\alpha$ cylinder impostors
/// (`INV-RIBBON-CHAIN-BREAK-SPLIT-1`).
pub const MAX_CONTIGUOUS_CA_BOND_SQ_ANG: f32 = 25.0;
const HEX_COS_SIN: [(f32, f32); RING_SIDES] = [
    (1.0, 0.0),
    (0.5, 0.866_025_4),
    (-0.5, 0.866_025_4),
    (-1.0, 0.0),
    (-0.5, -0.866_025_4),
    (0.5, -0.866_025_4),
];

const LICORICE_MAIN_RADIUS: f32 = 0.25;
const LICORICE_SIDE_RADIUS: f32 = 0.21;
const CA_BRIDGE_RADIUS: f32 = 0.18;
const SURFACE_INNER_TRACE_RADIUS: f32 = 0.30;
const GHOST_GAP_SPHERE_RADIUS: f32 = 0.95;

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

#[derive(Copy, Clone, Debug)]
enum RibbonCrossSectionBasis {
    Orthonormal {
        binormal: [f32; 3],
        normal: [f32; 3],
    },
    DegenerateCollinear {
        normal: [f32; 3],
    },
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
                        model_atom_idx: style.model_atom_idx,
                        ao_byte: 0,
                        flags: style.dynamic_flags,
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
                        model_atom_idx: style.model_atom_idx,
                        ao_byte: 0,
                        flags: style.dynamic_flags,
                    });
                }
            }
        }
    }
}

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

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[derive(Copy, Clone, Debug)]
struct CartoonCrossSections {
    helix: RibbonRingCrossSection,
    sheet: RibbonRingCrossSection,
    coil: RibbonRingCrossSection,
    gap: RibbonRingCrossSection,
}

impl CartoonCrossSections {
    #[inline]
    fn canonical() -> Self {
        Self {
            helix: RibbonRingCrossSection::from_dimensions(1.22, 0.30),
            sheet: RibbonRingCrossSection::from_dimensions(1.42, 0.32),
            coil: RibbonRingCrossSection::from_dimensions(0.36, 0.36),
            gap: RibbonRingCrossSection::from_dimensions(0.20, 0.20),
        }
    }
}

fn compute_smooth_peptide_normals_into(
    atoms: &[BackboneResidueAtoms],
    normals: &mut Vec<[f32; 3]>,
) {
    normals.clear();
    normals.reserve(atoms.len());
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
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Small subdivision step index s <= 4 is exact in f32"
)]
fn append_contiguous_cartoon_segment(
    seg_atoms: &[BackboneResidueAtoms],
    seg_styles: &[ResolvedResidueStyle],
    cross_sections: &CartoonCrossSections,
    normals_buf: &mut Vec<[f32; 3]>,
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let seg_n = seg_styles.len().min(seg_atoms.len());
    if seg_n < 2 {
        return;
    }
    let subdivs = 4usize;
    let seg_start_vert = vertices.len();
    compute_smooth_peptide_normals_into(&seg_atoms[..seg_n], normals_buf);

    for r in 0..(seg_n - 1) {
        let p0 = seg_atoms[r.saturating_sub(1)].ca;
        let p1 = seg_atoms[r].ca;
        let p2 = seg_atoms[r + 1].ca;
        let p3 = seg_atoms[(r + 2).min(seg_n - 1)].ca;

        let style_r = seg_styles[r];
        let style_next = seg_styles[r + 1];
        let ss = style_r.secondary_structure;
        let next_ss = style_next.secondary_structure;
        let is_sheet_arrow =
            ss == SecondaryStructure::Sheet && next_ss != SecondaryStructure::Sheet;
        let base_cs = match ss {
            SecondaryStructure::Helix => cross_sections.helix,
            SecondaryStructure::Sheet => cross_sections.sheet,
            SecondaryStructure::Turn | SecondaryStructure::Loop => cross_sections.coil,
        };

        let tangent = normalize(sub(p2, p1));
        let steps = if r + 2 == seg_n { subdivs + 1 } else { subdivs };
        for s in 0..steps {
            let t = (s as f32) / (subdivs as f32);
            let style = if t < 0.5 { style_r } else { style_next };
            let cs = if style.is_target_gap {
                cross_sections.gap
            } else if is_sheet_arrow {
                let arrow_hw = (base_cs.half_width * 1.55) * (1.0 - t * 0.78);
                RibbonRingCrossSection::from_dimensions(arrow_hw, base_cs.half_thickness)
            } else {
                base_cs
            };

            let center = catmull_rom_point(p0, p1, p2, p3, t);
            let n_interp = normalize(lerp3(normals_buf[r], normals_buf[r + 1], t));
            RibbonCrossSectionBasis::from_tangent_and_normal(tangent, n_interp)
                .emit_ring_vertices(center, &cs, &style, vertices);
        }
    }

    let ring_count = (vertices.len() - seg_start_vert) / RING_SIDES;
    let sides_u32 = 6u32;
    for i in 0..ring_count.saturating_sub(1) {
        let base = u32::try_from(seg_start_vert + i * RING_SIDES).unwrap_or(0);
        let next = u32::try_from(seg_start_vert + (i + 1) * RING_SIDES).unwrap_or(0);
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
}

pub(super) fn append_catmull_rom_cartoon_ribbon(
    atoms: &[BackboneResidueAtoms],
    residue_styles: &[ResolvedResidueStyle],
    vertices: &mut Vec<RibbonVertex>,
    indices: &mut Vec<u32>,
) {
    let n = residue_styles.len().min(atoms.len());
    if n < 2 {
        return;
    }
    let subdivs = 4usize;
    let total_samples = (n - 1) * subdivs + 1;
    vertices.reserve(total_samples * RING_SIDES);
    indices.reserve(total_samples.saturating_sub(1) * RING_SIDES * 6);

    let cross_sections = CartoonCrossSections::canonical();
    let mut normals_buf = Vec::with_capacity(n);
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
                &cross_sections,
                &mut normals_buf,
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
            indices.extend_from_slice(&[first, first + 1, second, second, first + 1, second + 1]);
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
