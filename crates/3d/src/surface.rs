//! Bounded 3D Gaussian Molecular Surface Scalar-Field Evaluator & 256-Case Marching Cubes
//! Iso-Surface Polygonizer (`pvault_3d::surface`, `INV-VOL-GRID-BOUND-1`).
//!
//! Uses `pvault_core::simd::splat_gaussian_density_row` (`x86_64 AVX2`, `aarch64 NEON`,
//! `wasm32 simd128`, or safe scalar fallback) so `pvault_3d` remains 100% safe Rust
//! (`unsafe_code = "deny"`).

use crate::ribbon::{
    RibbonVertex, VERTEX_FLAG_SURFACE, VERTEX_FLAG_TARGET_GAP, VERTEX_FLAG_VIOLATED,
};
use crate::sidechain::PlacedHeavyAtom;
use pvault_core::simd::{GaussianRowSplatParams, splat_gaussian_density_row};

/// Maximum voxel count along each axis (`72^3 = 373,248` voxels, `INV-VOL-GRID-BOUND-1`).
pub const MAX_SURFACE_GRID_AXIS: usize = 72;
/// Minimum voxel count along each axis.
pub const MIN_SURFACE_GRID_AXIS: usize = 8;
/// Surface translucent alpha (`0.86`) used in the 2-pass WebGL2 depth-prepass + blend draw.
pub const SURFACE_SHELL_ALPHA: f32 = 0.86;

const BOUNDING_BOX_PAD_ANG: f32 = 4.2;
const MIN_GRID_PITCH_ANG: f32 = 1.30;
const BLOBBINESS_BETA: f32 = 2.25;
const PROBE_SMOOTHING_ANG: f32 = 0.42;
const CUTOFF_MULTIPLIER: f32 = 2.15;
const ISO_LEVEL: f32 = 1.0;

/// Per-residue surface color & dynamic flag payload passed into [`append_gaussian_molecular_surface`].
#[derive(Copy, Clone, Debug)]
pub struct SurfaceResidueStyle {
    pub rgb: [f32; 3],
    /// Low-nibble dynamic flags (`VERTEX_FLAG_VIOLATED | VERTEX_FLAG_TARGET_GAP | VERTEX_FLAG_TARGET_SUB`).
    pub dynamic_flags: u8,
}

#[derive(Copy, Clone)]
struct VolumeGridSpec {
    min_pt: [f32; 3],
    step: f32,
    inv_step: f32,
    nx: usize,
    ny: usize,
    nz: usize,
    slice_stride: usize,
}

impl VolumeGridSpec {
    fn from_atoms(atoms: &[PlacedHeavyAtom]) -> Option<Self> {
        let mut min_pt = [f32::INFINITY; 3];
        let mut max_pt = [f32::NEG_INFINITY; 3];
        for atom in atoms {
            for axis in 0..3 {
                let v = atom.pos[axis];
                if v.is_finite() {
                    min_pt[axis] = min_pt[axis].min(v);
                    max_pt[axis] = max_pt[axis].max(v);
                }
            }
        }
        if !min_pt[0].is_finite() {
            return None;
        }
        for axis in 0..3 {
            min_pt[axis] -= BOUNDING_BOX_PAD_ANG;
            max_pt[axis] += BOUNDING_BOX_PAD_ANG;
        }

        let span_x = (max_pt[0] - min_pt[0]).max(4.0);
        let span_y = (max_pt[1] - min_pt[1]).max(4.0);
        let span_z = (max_pt[2] - min_pt[2]).max(4.0);
        let max_span = span_x.max(span_y).max(span_z);

        let step = (max_span / 68.0).max(MIN_GRID_PITCH_ANG);
        let inv_step = 1.0 / step;
        let axis_dim = |span: f32| -> usize {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "span >= 4.0 and inv_step > 0.0 yield a positive finite ceiling clamped to [8, 72]"
            )]
            let raw = ((span * inv_step).ceil() as usize) + 1;
            raw.clamp(MIN_SURFACE_GRID_AXIS, MAX_SURFACE_GRID_AXIS)
        };
        let nx = axis_dim(span_x);
        let ny = axis_dim(span_y);
        let nz = axis_dim(span_z);
        Some(Self {
            min_pt,
            step,
            inv_step,
            nx,
            ny,
            nz,
            slice_stride: nx * ny,
        })
    }
}

/// Evaluates the bounded 3D Gaussian scalar field over `atoms` (`<= 72^3` voxels) and appends
/// the Marching Cubes iso-surface (`rho = 1.0`) directly into `(out_vertices, out_indices)` with
/// global 2-slice Z-ring edge vertex deduplication.
pub fn append_gaussian_molecular_surface(
    atoms: &[PlacedHeavyAtom],
    residue_styles: &[SurfaceResidueStyle],
    sap_ao_modulate: Option<&[f32]>,
    out_vertices: &mut Vec<RibbonVertex>,
    out_indices: &mut Vec<u32>,
) {
    if atoms.is_empty() || residue_styles.is_empty() {
        return;
    }
    let Some(grid) = VolumeGridSpec::from_atoms(atoms) else {
        return;
    };
    let total_voxels = grid.slice_stride * grid.nz;
    let mut density = vec![0.0_f32; total_voxels];
    let mut best_contrib = vec![0.0_f32; total_voxels];
    let mut nearest_atom = vec![0u32; total_voxels];

    splat_all_atoms_into_grid(
        atoms,
        &grid,
        &mut density,
        &mut best_contrib,
        &mut nearest_atom,
    );
    let field = MarchingCubesField {
        atoms,
        residue_styles,
        sap_ao_modulate,
        grid: &grid,
        density: &density,
        nearest_atom: &nearest_atom,
    };
    polygonize_marching_cubes(&field, out_vertices, out_indices);
}

fn splat_all_atoms_into_grid(
    atoms: &[PlacedHeavyAtom],
    grid: &VolumeGridSpec,
    density: &mut [f32],
    best_contrib: &mut [f32],
    nearest_atom: &mut [u32],
) {
    let clamp_lo = |coord: f32, cutoff: f32, min_c: f32| -> usize {
        let raw = ((coord - cutoff - min_c) * grid.inv_step).floor();
        if !raw.is_finite() || raw <= 0.0 {
            0
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "positive finite voxel floor bounded below grid axis cap"
            )]
            let idx = raw as usize;
            idx
        }
    };
    let clamp_hi = |coord: f32, cutoff: f32, min_c: f32, axis_len: usize| -> usize {
        let raw = ((coord + cutoff - min_c) * grid.inv_step).ceil();
        if !raw.is_finite() || raw <= 0.0 {
            0
        } else {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "positive finite voxel ceil clamped to axis_len - 1"
            )]
            let idx = (raw as usize).min(axis_len - 1);
            idx
        }
    };

    for (atom_idx, atom) in atoms.iter().enumerate() {
        let [ax, ay, az] = atom.pos;
        if !ax.is_finite() || !ay.is_finite() || !az.is_finite() {
            continue;
        }
        let r_eff = atom.vdw_radius + PROBE_SMOOTHING_ANG;
        let cutoff = CUTOFF_MULTIPLIER * r_eff;
        let cutoff2 = cutoff * cutoff;
        let inv_r_eff2_beta = BLOBBINESS_BETA / (r_eff * r_eff);

        let ix0 = clamp_lo(ax, cutoff, grid.min_pt[0]).min(grid.nx - 1);
        let ix1 = clamp_hi(ax, cutoff, grid.min_pt[0], grid.nx);
        let iy0 = clamp_lo(ay, cutoff, grid.min_pt[1]).min(grid.ny - 1);
        let iy1 = clamp_hi(ay, cutoff, grid.min_pt[1], grid.ny);
        let iz0 = clamp_lo(az, cutoff, grid.min_pt[2]).min(grid.nz - 1);
        let iz1 = clamp_hi(az, cutoff, grid.min_pt[2], grid.nz);
        if ix0 > ix1 || iy0 > iy1 || iz0 > iz1 {
            continue;
        }

        #[expect(clippy::cast_precision_loss, reason = "ix0 <= 71 is exact in f32")]
        let dx0 = grid.min_pt[0] + (ix0 as f32) * grid.step - ax;
        let atom_u32 = u32::try_from(atom_idx).unwrap_or(0);

        for iz in iz0..=iz1 {
            #[expect(clippy::cast_precision_loss, reason = "iz <= 71 is exact in f32")]
            let dz = grid.min_pt[2] + (iz as f32) * grid.step - az;
            let dz2 = dz * dz;
            if dz2 > cutoff2 {
                continue;
            }
            let z_off = iz * grid.slice_stride;
            for iy in iy0..=iy1 {
                #[expect(clippy::cast_precision_loss, reason = "iy <= 71 is exact in f32")]
                let dy = grid.min_pt[1] + (iy as f32) * grid.step - ay;
                let r2_yz = dz2 + (dy * dy);
                if r2_yz > cutoff2 {
                    continue;
                }
                let row_start = z_off + (iy * grid.nx) + ix0;
                let row_end = z_off + (iy * grid.nx) + ix1 + 1;
                splat_gaussian_density_row(
                    GaussianRowSplatParams {
                        dx0,
                        step: grid.step,
                        r2_yz,
                        cutoff2,
                        inv_r_eff2_beta,
                        beta: BLOBBINESS_BETA,
                        atom_index: atom_u32,
                    },
                    &mut density[row_start..row_end],
                    &mut best_contrib[row_start..row_end],
                    &mut nearest_atom[row_start..row_end],
                );
            }
        }
    }
}

#[inline]
fn sample_neg_grad(
    grid: &VolumeGridSpec,
    density: &[f32],
    ix: usize,
    iy: usize,
    iz: usize,
) -> [f32; 3] {
    let x_prev = ix.saturating_sub(1);
    let x_next = (ix + 1).min(grid.nx - 1);
    let y_prev = iy.saturating_sub(1);
    let y_next = (iy + 1).min(grid.ny - 1);
    let z_prev = iz.saturating_sub(1);
    let z_next = (iz + 1).min(grid.nz - 1);

    let base_z = iz * grid.slice_stride;
    let base_y = iy * grid.nx;
    [
        density[base_z + base_y + x_prev] - density[base_z + base_y + x_next],
        density[base_z + (y_prev * grid.nx) + ix] - density[base_z + (y_next * grid.nx) + ix],
        density[(z_prev * grid.slice_stride) + base_y + ix]
            - density[(z_next * grid.slice_stride) + base_y + ix],
    ]
}

#[inline]
fn safe_normalize_up(v: [f32; 3]) -> [f32; 3] {
    let n2 = v[0].mul_add(v[0], v[1].mul_add(v[1], v[2] * v[2]));
    if n2 > 1e-12 && n2.is_finite() {
        let inv = 1.0 / n2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

struct MarchingCubesField<'a> {
    atoms: &'a [PlacedHeavyAtom],
    residue_styles: &'a [SurfaceResidueStyle],
    sap_ao_modulate: Option<&'a [f32]>,
    grid: &'a VolumeGridSpec,
    density: &'a [f32],
    nearest_atom: &'a [u32],
}

fn polygonize_marching_cubes(
    field: &MarchingCubesField<'_>,
    out_vertices: &mut Vec<RibbonVertex>,
    out_indices: &mut Vec<u32>,
) {
    let grid = field.grid;
    let density = field.density;
    // 2-slice Z-ring canonical edge cache: 2 * 3 * slice_stride u32 vertex indices (<= 124 KiB)
    let ring_slice_len = 3 * grid.slice_stride;
    let mut edge_ring = vec![u32::MAX; 2 * ring_slice_len];
    let mut edge_v_indices = [0u32; 12];

    for iz in 0..(grid.nz - 1) {
        let next_ring_base = ((iz + 1) & 1) * ring_slice_len;
        edge_ring[next_ring_base..(next_ring_base + ring_slice_len)].fill(u32::MAX);

        for iy in 0..(grid.ny - 1) {
            for ix in 0..(grid.nx - 1) {
                let mut corner_vals = [0.0_f32; 8];
                let mut cube_index = 0usize;
                for (c, &(ox, oy, oz)) in MC_CORNER_OFFSETS.iter().enumerate() {
                    let v_idx = ((iz + oz) * grid.slice_stride) + ((iy + oy) * grid.nx) + (ix + ox);
                    let val = density[v_idx];
                    corner_vals[c] = val;
                    if val >= ISO_LEVEL {
                        cube_index |= 1usize << c;
                    }
                }
                let tri_row = &MC_TRI_TABLE[cube_index];
                if tri_row[0] < 0 {
                    continue;
                }

                let mut used_mask = 0u16;
                for &edge_i8 in tri_row {
                    if edge_i8 < 0 {
                        break;
                    }
                    used_mask |= 1u16 << (edge_i8.cast_unsigned());
                }

                for edge in 0..12usize {
                    if (used_mask & (1u16 << edge)) == 0 {
                        continue;
                    }
                    let spec = MC_CANONICAL_EDGES[edge];
                    let ax = ix + spec.ox;
                    let ay = iy + spec.oy;
                    let az = iz + spec.oz;
                    let ring_slot = ((az & 1) * ring_slice_len)
                        + (spec.axis * grid.slice_stride)
                        + (ay * grid.nx)
                        + ax;
                    let cached = edge_ring[ring_slot];
                    if cached != u32::MAX {
                        edge_v_indices[edge] = cached;
                        continue;
                    }

                    let vertex = interpolate_canonical_edge_vertex(field, [ax, ay, az], spec.axis);
                    let v_idx = u32::try_from(out_vertices.len()).unwrap_or(u32::MAX);
                    out_vertices.push(vertex);
                    edge_ring[ring_slot] = v_idx;
                    edge_v_indices[edge] = v_idx;
                }

                let mut t = 0usize;
                while t + 2 < 16 && tri_row[t] >= 0 {
                    // Emit outward-CCW winding aligned with `-grad(density)` outward normals
                    // (matching `Cartoon`, `Stick`, and `Sphere` so `gl_FrontFacing` is positive).
                    out_indices.push(edge_v_indices[tri_row[t].cast_unsigned() as usize]);
                    out_indices.push(edge_v_indices[tri_row[t + 2].cast_unsigned() as usize]);
                    out_indices.push(edge_v_indices[tri_row[t + 1].cast_unsigned() as usize]);
                    t += 3;
                }
            }
        }
    }
}

fn interpolate_canonical_edge_vertex(
    field: &MarchingCubesField<'_>,
    anchor: [usize; 3],
    axis: usize,
) -> RibbonVertex {
    let grid = field.grid;
    let density = field.density;
    let [x0, y0, z0] = anchor;
    let [x1, y1, z1] = match axis {
        0 => [x0 + 1, y0, z0],
        1 => [x0, y0 + 1, z0],
        _ => [x0, y0, z0 + 1],
    };
    let vi0 = (z0 * grid.slice_stride) + (y0 * grid.nx) + x0;
    let vi1 = (z1 * grid.slice_stride) + (y1 * grid.nx) + x1;
    let v0 = density[vi0];
    let v1 = density[vi1];
    let denom = v1 - v0;
    let mu = if denom.abs() > 1e-6 {
        ((ISO_LEVEL - v0) / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };

    #[expect(
        clippy::cast_precision_loss,
        reason = "grid coordinates <= 72 are exact in f32"
    )]
    let pos = [
        grid.min_pt[0] + ((x0 as f32) + mu * ((x1 - x0) as f32)) * grid.step,
        grid.min_pt[1] + ((y0 as f32) + mu * ((y1 - y0) as f32)) * grid.step,
        grid.min_pt[2] + ((z0 as f32) + mu * ((z1 - z0) as f32)) * grid.step,
    ];
    let g0 = sample_neg_grad(grid, density, x0, y0, z0);
    let g1 = sample_neg_grad(grid, density, x1, y1, z1);
    let normal = safe_normalize_up([
        g0[0] + mu * (g1[0] - g0[0]),
        g0[1] + mu * (g1[1] - g0[1]),
        g0[2] + mu * (g1[2] - g0[2]),
    ]);

    let chosen_vi = if mu < 0.5 { vi0 } else { vi1 };
    let atom_idx = (field.nearest_atom[chosen_vi] as usize).min(field.atoms.len() - 1);
    let atom = &field.atoms[atom_idx];
    let col_usize = usize::from(atom.col_idx).min(field.residue_styles.len() - 1);
    let style = &field.residue_styles[col_usize];
    let rgb = if (style.dynamic_flags & VERTEX_FLAG_VIOLATED) != 0 {
        [1.0, 0.22, 0.18]
    } else if let Some(sap_ao_basis) = field.sap_ao_modulate {
        let base_kd = sap_ao_basis.get(col_usize).copied().unwrap_or(0.0);
        let raw_rgb = crate::ribbon::sap_score_with_ao_to_rgb(base_kd, atom.ao_byte);
        if (style.dynamic_flags & VERTEX_FLAG_TARGET_GAP) != 0 {
            [
                raw_rgb[0].mul_add(0.42, 0.32 * 0.58),
                raw_rgb[1].mul_add(0.42, 0.38 * 0.58),
                raw_rgb[2].mul_add(0.42, 0.48 * 0.58),
            ]
        } else {
            raw_rgb
        }
    } else {
        style.rgb
    };

    RibbonVertex {
        position: pos,
        normal,
        color_rgba: [rgb[0], rgb[1], rgb[2], SURFACE_SHELL_ALPHA],
        model_atom_idx: atom.col_idx,
        ao_byte: atom.ao_byte,
        flags: style.dynamic_flags | VERTEX_FLAG_SURFACE,
    }
}

#[derive(Copy, Clone)]
struct CanonicalEdgeSpec {
    ox: usize,
    oy: usize,
    oz: usize,
    axis: usize,
}

const MC_CORNER_OFFSETS: [(usize, usize, usize); 8] = [
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
];

const MC_CANONICAL_EDGES: [CanonicalEdgeSpec; 12] = [
    CanonicalEdgeSpec {
        ox: 0,
        oy: 0,
        oz: 0,
        axis: 0,
    }, // 0: 0-1
    CanonicalEdgeSpec {
        ox: 1,
        oy: 0,
        oz: 0,
        axis: 1,
    }, // 1: 1-2
    CanonicalEdgeSpec {
        ox: 0,
        oy: 1,
        oz: 0,
        axis: 0,
    }, // 2: 3-2
    CanonicalEdgeSpec {
        ox: 0,
        oy: 0,
        oz: 0,
        axis: 1,
    }, // 3: 0-3
    CanonicalEdgeSpec {
        ox: 0,
        oy: 0,
        oz: 1,
        axis: 0,
    }, // 4: 4-5
    CanonicalEdgeSpec {
        ox: 1,
        oy: 0,
        oz: 1,
        axis: 1,
    }, // 5: 5-6
    CanonicalEdgeSpec {
        ox: 0,
        oy: 1,
        oz: 1,
        axis: 0,
    }, // 6: 7-6
    CanonicalEdgeSpec {
        ox: 0,
        oy: 0,
        oz: 1,
        axis: 1,
    }, // 7: 4-7
    CanonicalEdgeSpec {
        ox: 0,
        oy: 0,
        oz: 0,
        axis: 2,
    }, // 8: 0-4
    CanonicalEdgeSpec {
        ox: 1,
        oy: 0,
        oz: 0,
        axis: 2,
    }, // 9: 1-5
    CanonicalEdgeSpec {
        ox: 1,
        oy: 1,
        oz: 0,
        axis: 2,
    }, // 10: 2-6
    CanonicalEdgeSpec {
        ox: 0,
        oy: 1,
        oz: 0,
        axis: 2,
    }, // 11: 3-7
];

/// Canonical 256-entry Lorensen & Cline / Bourke Marching Cubes triangle table (`-1` terminated).
#[rustfmt::skip]
const MC_TRI_TABLE: [[i8; 16]; 256] = [
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1],
    [3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1],
    [3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1],
    [3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1],
    [9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
    [2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1],
    [8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
    [4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1],
    [3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1],
    [1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1],
    [4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1],
    [4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
    [5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1],
    [2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1],
    [9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
    [0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
    [2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1],
    [10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1],
    [5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1],
    [5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1],
    [9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1],
    [1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1],
    [10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1],
    [8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1],
    [2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1],
    [7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1],
    [2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1],
    [11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1],
    [5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1],
    [11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1],
    [11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1],
    [9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1],
    [2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1],
    [6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1],
    [3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1],
    [6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
    [10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1],
    [6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1],
    [8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1],
    [7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1],
    [3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
    [5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1],
    [0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1],
    [9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1],
    [8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1],
    [5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1],
    [0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1],
    [6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1],
    [10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1],
    [10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1],
    [8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1],
    [1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1],
    [0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1],
    [10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1],
    [3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1],
    [6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1],
    [9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1],
    [8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1],
    [3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1],
    [6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1],
    [0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1],
    [10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1],
    [10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1],
    [2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1],
    [7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1],
    [7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1],
    [2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1],
    [1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1],
    [11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1],
    [8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1],
    [0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1],
    [7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
    [10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
    [2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
    [6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1],
    [7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1],
    [2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1],
    [1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1],
    [10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1],
    [10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1],
    [0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1],
    [7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1],
    [6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1],
    [8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1],
    [9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1],
    [6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1],
    [4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1],
    [10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1],
    [8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1],
    [0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1],
    [1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1],
    [8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1],
    [10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1],
    [4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1],
    [10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
    [5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
    [11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1],
    [9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
    [6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1],
    [7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1],
    [3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1],
    [7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1],
    [3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1],
    [6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1],
    [9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1],
    [1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1],
    [4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1],
    [7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1],
    [6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1],
    [3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1],
    [0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1],
    [6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1],
    [0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1],
    [11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1],
    [6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1],
    [5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1],
    [9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1],
    [1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1],
    [1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1],
    [10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1],
    [0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1],
    [5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1],
    [10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1],
    [11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1],
    [9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1],
    [7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1],
    [2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1],
    [8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1],
    [9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1],
    [9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1],
    [1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1],
    [9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1],
    [9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1],
    [5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1],
    [0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1],
    [10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1],
    [2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1],
    [0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1],
    [0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1],
    [9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1],
    [5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1],
    [3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1],
    [5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1],
    [8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1],
    [0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1],
    [9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1],
    [0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1],
    [1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1],
    [3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1],
    [4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1],
    [9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1],
    [11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1],
    [11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1],
    [2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1],
    [9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1],
    [3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1],
    [1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1],
    [4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1],
    [4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1],
    [0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1],
    [3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1],
    [3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1],
    [0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1],
    [9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1],
    [1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nerf::{dot, sub};
    use crate::sidechain::{AtomElement, VertexHeteroatomTag};

    #[test]
    fn test_single_atom_gaussian_surface_outward_normals_and_manifold_dedup() {
        let atom = PlacedHeavyAtom {
            pos: [10.0, -4.0, 7.5],
            pdb_label: " CA ",
            cif_name: "CA",
            element: AtomElement::Carbon,
            hetero_tag: VertexHeteroatomTag::NoneOrCarbon,
            vdw_radius: 1.70,
            col_idx: 0,
            is_main_chain: true,
            ao_byte: 200,
        };
        let styles = [SurfaceResidueStyle {
            rgb: [0.25, 0.75, 0.90],
            dynamic_flags: 0,
        }];
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        append_gaussian_molecular_surface(&[atom], &styles, None, &mut verts, &mut indices);

        assert!(!verts.is_empty());
        assert_eq!(indices.len() % 3, 0);
        // Deduplication ensures substantially fewer vertices than raw 3 * num_triangles
        assert!(verts.len() * 2 < indices.len());

        for v in &verts {
            assert_eq!(v.flags & VERTEX_FLAG_SURFACE, VERTEX_FLAG_SURFACE);
            assert!((v.color_rgba[3] - SURFACE_SHELL_ALPHA).abs() < 1e-6);
            assert_eq!(v.ao_byte, 200);
            let radial = sub(v.position, atom.pos);
            let r_dist = dot(radial, radial).sqrt();
            // Iso-level rho=1.0 for single atom sits near r_eff = 1.70 + 0.42 = 2.12 A
            assert!(
                (1.6..=2.7).contains(&r_dist),
                "Expected iso-surface radius near 2.12 A, got {r_dist}"
            );
            assert!(
                dot(v.normal, radial) > 0.0,
                "Expected outward normal dot(n, v - center) > 0"
            );
        }

        // Verify outward-CCW triangle winding aligns with outward vertex normals.
        for &tri in indices.as_chunks::<3>().0 {
            let v0 = verts[tri[0] as usize];
            let v1 = verts[tri[1] as usize];
            let v2 = verts[tri[2] as usize];
            let geo =
                crate::nerf::cross(sub(v1.position, v0.position), sub(v2.position, v0.position));
            if dot(geo, geo) < 1e-12 {
                continue;
            }
            let avg_n = [
                v0.normal[0] + v1.normal[0] + v2.normal[0],
                v0.normal[1] + v1.normal[1] + v2.normal[1],
                v0.normal[2] + v1.normal[2] + v2.normal[2],
            ];
            assert!(
                dot(geo, avg_n) > 0.0,
                "Marching Cubes triangle must have outward-CCW winding aligned with vertex normals"
            );
        }
    }
}
