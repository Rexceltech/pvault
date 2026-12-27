//! Branch B: Decoupled Two-Stage $\beta$-Barrel Outer-Membrane Protein (`β-OMP`) Detector
//! with AABB-Pruned Sheet-Component Isolation, Lumen-Immune Radially-Outward Scoring,
//! Odd-Stranded Closure-Seam Tolerance (`VDAC`/`Tom40`), and Inside-Out Polarity Validation
//! (`INV-3D-MEMBRANE-SLAB-1`, `INV-3D-MEMBRANE-SLAB-PERF-2`).

use super::scoring::{
    AROMATIC_BELT_HALF_BAND_A, COARSE_BETA_HEMI_DIRS, ProjectedSample, SlabSweepScratch,
    SlabWindow1d, dot_f64, generate_fibonacci_hemisphere, insert_separated_candidate,
    normalize_f64, orthonormal_tangent_basis_f64, refine_normal_tangent_plane,
    sweep_1d_slab_window,
};
use super::{MembraneSlabClass, MembraneSlabResult, MembraneSlabSpan, PreparedSlabChain};
use crate::hse::SURFACE_LIABILITY_HSE_UP_MAX;
use crate::math::jacobi_eigenvectors_sym3x3;
use core::f64::consts::TAU;
use pvault_core::types::{Residue, SecondaryStructure};

/// Minimum structured `DSSP::Sheet` residues required to activate Branch B.
pub(crate) const MIN_CHAIN_SHEET_AA: usize = 48;

/// Coarse outer-membrane half-thicknesses (`11, 13, 15 Å`) swept at `2.0 Å` bin resolution.
const BETA_COARSE_HALF_THICKNESSES_A: [usize; 3] = [11, 13, 15];

/// Fine outer-membrane hydrophobic core half-thicknesses (`11..=16 Å`, i.e. `22..=32 Å`;
/// bacterial/mitochondrial OMs cluster around `22–26 Å`, Lomize et al. 2012/2022 PPM 3.0).
const BETA_FINE_HALF_THICKNESSES_A: [usize; 6] = [11, 12, 13, 14, 15, 16];

/// Minimum contiguous structured `DSSP::Sheet` residues in a strand segment.
const MIN_STRAND_LEN_AA: usize = 5;

/// Inter-strand $C_\alpha$ contact cutoff (`8.0 Å`, `64.0 Å²`) for β-sheet component clustering.
const SHEET_CONTACT_CUTOFF_A: f64 = 8.0;
const SHEET_CONTACT_CUTOFF_SQ_A2: f64 = SHEET_CONTACT_CUTOFF_A * SHEET_CONTACT_CUTOFF_A;

/// Minimum β-strands in a connected sheet component to qualify for barrel evaluation.
const MIN_COMPONENT_STRANDS: usize = 6;

/// Minimum traversing β-strands in a validated monomeric β-barrel (admits 8-stranded `OmpA`/`OmpX`
/// even if 1 strand is partially shortened by DSSP while excluding small 4–6 stranded open sheets).
const MIN_BARREL_TRAVERSING_STRANDS: usize = 7;

/// Minimum axial traversal along the barrel axis (`>= 11.0 Å`) per traversing β-strand.
const MIN_BETA_AXIAL_SPAN_A: f64 = 11.0;

/// Maximum acute tilt angle (`< 65 deg`) accommodating β-barrel shear numbers $S \in [8, 28]$.
const MAX_BETA_TILT_DEG: f64 = 65.0;

/// Padding (`±4.0 Å`) around `[z_center - h, z_center + h]` when collecting traversing β-strands.
const SLAB_STRAND_COLLECT_PAD_A: f64 = 4.0;

/// Maximum axial distance (`h + 5.0 Å`) of a traversing strand midpoint from `z_center`.
const SLAB_STRAND_MIDPOINT_PAD_A: f64 = 5.0;

/// Cylindrical ring geometry bounds for closed/curved β-barrels (`R in [5.0, 40.0] Å`,
/// radial CV `<= 0.55`, largest azimuthal gap `<= 160 deg` => azimuthal coverage `>= 200 deg`).
const MIN_RING_RADIUS_A: f64 = 5.0;
const MAX_RING_RADIUS_A: f64 = 40.0;
const MAX_RING_RADIUS_CV: f64 = 0.55;
const MAX_AZIMUTHAL_GAP_RAD: f64 = 160.0 * (core::f64::consts::PI / 180.0);

/// Minimum fraction (`70%`) of cyclically adjacent ring-ordered strand pairs that are antiparallel,
/// admitting the mandatory single parallel closure seam on odd-stranded `VDAC`/`Tom40` (`18/19`).
const MIN_ANTIPARALLEL_RING_PCT: usize = 70;

/// Inside-out amphipathic β-barrel sidechain polarity thresholds (`Wimley 2003`; `Schulz 2002`),
/// calibrated on dimensionless single-phase sums of the White & Wimley (1999) octanol and
/// Wimley & White (1996) POPC-interface scales (`INV-W1B-SLAB-DISJOINT-1`). Each traversing
/// β-strand exposes ~4–6 outward lipid-facing residues across the 22–32 Å outer membrane core,
/// requiring a net hydrophobic outward face (`mean_out >= 0.35`), inside-out polarity contrast
/// (`mean_out - mean_in >= 0.50`), and a per-strand lipid exposure score floor
/// (`>= 1.45`/strand, excluding large hydrophilic β-propellers).
const MIN_OUTWARD_SC_ATOMS: usize = 16;
const MIN_INWARD_SC_ATOMS: usize = 10;
const MIN_OUTWARD_MEAN_SCORE: f32 = 0.35;
const MIN_POLARITY_CONTRAST_SCORE: f32 = 0.50;
const MIN_BETA_SLAB_SCORE: f32 = 9.6;
const MIN_BETA_SCORE_PER_STRAND: f32 = 1.45;
/// Inner boundary margin (`1.5 Å` inside `half_h`) where outward interfacial aromatic girdle
/// residues (`W, F, Y`) receive their single-phase transfer maximum `max(core_e, aro_e)`
/// (promoting `Tyr` from octanol `0.71` to POPC-interface `0.94` with zero double-counting).
const BETA_INNER_GIRDLE_MARGIN_A: f64 = 1.5;

const TOP_COARSE_CANDIDATES: usize = 3;
const COARSE_BASIN_SEP_COS: f64 = 0.85;

#[derive(Copy, Clone, Debug)]
struct SheetStrand {
    start0: usize,
    end0: usize,
    axis: [f64; 3],
    aabb_min: [f64; 3],
    aabb_max: [f64; 3],
}

#[derive(Copy, Clone, Debug)]
struct TraversingStrand {
    start0: usize,
    in_slab_start0: usize,
    in_slab_end0: usize,
    centroid: [f64; 3],
    axis: [f64; 3],
    axial_span_a: f64,
    tilt_deg: f64,
    azimuth_rad: f64,
}

fn extract_sheet_strands(chain: &PreparedSlabChain) -> Vec<SheetStrand> {
    let mut strands = Vec::new();
    let mut i = 0usize;
    while i < chain.n {
        if !chain.atoms[i].valid_structured || chain.atoms[i].ss != SecondaryStructure::Sheet {
            i += 1;
            continue;
        }
        let s0 = i;
        let mut e0 = i + 1;
        i += 1;
        while i < chain.n {
            if chain.atoms[i].valid_structured
                && chain.atoms[i].ss == SecondaryStructure::Sheet
                && chain.atoms[i].cont_prev
            {
                e0 = i + 1;
                i += 1;
                continue;
            }
            // Bridge strictly a single polymer-continuous 1-aa β-bulge interruption between
            // Sheet atoms (never 2-aa β-hairpin turns, which would fuse antiparallel strands).
            if i + 1 < chain.n
                && chain.atoms[i].valid_structured
                && chain.atoms[i].cont_prev
                && chain.atoms[i].ss != SecondaryStructure::Helix
                && chain.atoms[i + 1].valid_structured
                && chain.atoms[i + 1].cont_prev
                && chain.atoms[i + 1].ss == SecondaryStructure::Sheet
            {
                e0 = i + 2;
                i += 2;
            } else {
                break;
            }
        }
        if e0 - s0 < MIN_STRAND_LEN_AA {
            continue;
        }
        let mut aabb_min = [f64::INFINITY; 3];
        let mut aabb_max = [f64::NEG_INFINITY; 3];
        for atom in chain.atoms.get(s0..e0).into_iter().flatten() {
            let p = atom.ca_rel;
            for d in 0..3 {
                aabb_min[d] = aabb_min[d].min(p[d]);
                aabb_max[d] = aabb_max[d].max(p[d]);
            }
        }
        let p_first = chain.atoms[s0].ca_rel;
        let p_last = chain.atoms[e0 - 1].ca_rel;
        let Some(axis) = normalize_f64([
            p_last[0] - p_first[0],
            p_last[1] - p_first[1],
            p_last[2] - p_first[2],
        ]) else {
            continue;
        };
        strands.push(SheetStrand {
            start0: s0,
            end0: e0,
            axis,
            aabb_min,
            aabb_max,
        });
    }
    strands
}

#[inline]
fn strands_aabb_overlap(a: &SheetStrand, b: &SheetStrand, pad: f64) -> bool {
    a.aabb_min[0] - pad <= b.aabb_max[0]
        && a.aabb_max[0] + pad >= b.aabb_min[0]
        && a.aabb_min[1] - pad <= b.aabb_max[1]
        && a.aabb_max[1] + pad >= b.aabb_min[1]
        && a.aabb_min[2] - pad <= b.aabb_max[2]
        && a.aabb_max[2] + pad >= b.aabb_min[2]
}

fn strands_within_sheet_contact(
    chain: &PreparedSlabChain,
    a: &SheetStrand,
    b: &SheetStrand,
) -> bool {
    if !strands_aabb_overlap(a, b, SHEET_CONTACT_CUTOFF_A) {
        return false;
    }
    for pi in chain
        .atoms
        .get(a.start0..a.end0)
        .into_iter()
        .flatten()
        .map(|atom| atom.ca_rel)
    {
        for pj in chain
            .atoms
            .get(b.start0..b.end0)
            .into_iter()
            .flatten()
            .map(|atom| atom.ca_rel)
        {
            let dx = pi[0] - pj[0];
            let dy = pi[1] - pj[1];
            let dz = pi[2] - pj[2];
            if dx * dx + dy * dy + dz * dz <= SHEET_CONTACT_CUTOFF_SQ_A2 {
                return true;
            }
        }
    }
    false
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Partitions `strands` into connected β-sheet components in flat 1D buffers (`comp_offsets`,
/// `comp_strand_indices`) with zero `Vec<Vec<T>>` fragmentation (`INV-3D-MEMBRANE-SLAB-1`).
fn partition_sheet_components(
    chain: &PreparedSlabChain,
    strands: &[SheetStrand],
) -> (Vec<usize>, Vec<usize>) {
    let m = strands.len();
    let mut parent: Vec<usize> = (0..m).collect();
    for i in 0..m {
        for j in (i + 1)..m {
            let ri = uf_find(&mut parent, i);
            let rj = uf_find(&mut parent, j);
            if ri != rj && strands_within_sheet_contact(chain, &strands[i], &strands[j]) {
                parent[rj] = ri;
            }
        }
    }
    let mut root_to_comp = vec![usize::MAX; m];
    let mut comp_counts = Vec::new();
    let mut strand_comp = vec![0usize; m];
    for (i, slot) in strand_comp.iter_mut().enumerate() {
        let r = uf_find(&mut parent, i);
        let cid = if root_to_comp[r] == usize::MAX {
            let next = comp_counts.len();
            root_to_comp[r] = next;
            comp_counts.push(0usize);
            next
        } else {
            root_to_comp[r]
        };
        *slot = cid;
        comp_counts[cid] += 1;
    }

    let mut offsets = Vec::with_capacity(comp_counts.len() + 1);
    offsets.push(0usize);
    for &cnt in &comp_counts {
        offsets.push(offsets.last().copied().unwrap_or(0) + cnt);
    }
    let mut cursor = offsets[..comp_counts.len()].to_vec();
    let mut indices = vec![0usize; m];
    for (s_idx, &cid) in strand_comp.iter().enumerate() {
        indices[cursor[cid]] = s_idx;
        cursor[cid] += 1;
    }
    (offsets, indices)
}

#[inline]
fn radial_in_plane(point: [f64; 3], origin: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    let d = [
        point[0] - origin[0],
        point[1] - origin[1],
        point[2] - origin[2],
    ];
    let axial = dot_f64(d, normal);
    [
        d[0] - axial * normal[0],
        d[1] - axial * normal[1],
        d[2] - axial * normal[2],
    ]
}

#[derive(Copy, Clone)]
struct BetaComponentCtx<'a> {
    chain: &'a PreparedSlabChain,
    strands: &'a [SheetStrand],
    comp_strands: &'a [usize],
    comp_centroid: [f64; 3],
}

/// Stage 1 dimensionless orientation-weighted scoring of a β-sheet component along candidate axis
/// `normal`: precomputes each sheet atom's outward radial sign **once per normal** relative to
/// `comp_centroid` so inward aqueous-lumen residues contribute `0.0` (eliminating wide-pore lumen
/// cancellation), multiplies positive outward terms (`> 0`) by strand-axis tilt alignment
/// `|st.axis · normal|` while leaving negative polar penalties (`<= 0`) unweighted so sideways
/// slabs across narrow 8-stranded barrels cannot outscore the true barrel axis, and sweeps
/// `(z_0, h)` via the shared bounded `sweep_1d_slab_window` kernel.
#[expect(
    clippy::cast_possible_truncation,
    reason = "strand-axis alignment cosine in [0, 1] fits accurately in f32"
)]
fn eval_component_plane(
    ctx: BetaComponentCtx<'_>,
    normal: [f64; 3],
    half_thicknesses_a: &[usize],
    bin_width_a: f64,
    scratch: &mut SlabSweepScratch,
) -> SlabWindow1d {
    scratch.samples.clear();
    for &s_idx in ctx.comp_strands {
        let st = ctx.strands[s_idx];
        let align_w = dot_f64(st.axis, normal).abs().clamp(0.0, 1.0) as f32;
        for idx in st.start0..st.end0 {
            let a = &ctx.chain.atoms[idx];
            if !a.valid_structured || a.hse_up > SURFACE_LIABILITY_HSE_UP_MAX {
                continue;
            }
            let r_perp = radial_in_plane(a.ca_rel, ctx.comp_centroid, normal);
            if dot_f64(r_perp, a.sc_dir) <= 0.0 {
                continue;
            }
            let z = dot_f64(a.ca_rel, normal);
            if z.is_finite() {
                let core_e = if a.core_e > 0.0 {
                    a.core_e * align_w
                } else {
                    a.core_e
                };
                let aro_e = if a.aro_e > 0.0 {
                    a.aro_e * align_w
                } else {
                    a.aro_e
                };
                scratch.samples.push(ProjectedSample { z, core_e, aro_e });
            }
        }
    }
    sweep_1d_slab_window(scratch, half_thicknesses_a, bin_width_a)
}

#[inline]
fn eval_component_coarse_plane(
    ctx: BetaComponentCtx<'_>,
    normal: [f64; 3],
    scratch: &mut SlabSweepScratch,
) -> SlabWindow1d {
    eval_component_plane(ctx, normal, &BETA_COARSE_HALF_THICKNESSES_A, 2.0, scratch)
}

#[inline]
fn eval_component_fine_plane(
    ctx: BetaComponentCtx<'_>,
    normal: [f64; 3],
    scratch: &mut SlabSweepScratch,
) -> SlabWindow1d {
    eval_component_plane(ctx, normal, &BETA_FINE_HALF_THICKNESSES_A, 1.0, scratch)
}

fn collect_component_traversing_strands(
    chain: &PreparedSlabChain,
    strands: &[SheetStrand],
    comp_strands: &[usize],
    normal: [f64; 3],
    win: SlabWindow1d,
) -> Vec<TraversingStrand> {
    let half_h = f64::from(win.half_thickness_a);
    let z_lo = win.z_center_rel - half_h - SLAB_STRAND_COLLECT_PAD_A;
    let z_hi = win.z_center_rel + half_h + SLAB_STRAND_COLLECT_PAD_A;
    let mut out = Vec::with_capacity(comp_strands.len());

    for &s_idx in comp_strands {
        let st = strands[s_idx];
        let mut in_s = usize::MAX;
        let mut in_e = 0usize;
        let mut in_cnt = 0usize;
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        let mut sum = [0.0_f64; 3];
        for (idx, atom) in chain.atoms.iter().enumerate().take(st.end0).skip(st.start0) {
            let p = atom.ca_rel;
            let z = dot_f64(p, normal);
            if z.is_finite() && z >= z_lo && z <= z_hi {
                if in_s == usize::MAX {
                    in_s = idx;
                }
                in_e = idx + 1;
                in_cnt += 1;
                z_min = z_min.min(z);
                z_max = z_max.max(z);
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
            }
        }
        if in_cnt < MIN_STRAND_LEN_AA {
            continue;
        }
        let axial_span_a = z_max - z_min;
        if !axial_span_a.is_finite() || axial_span_a < MIN_BETA_AXIAL_SPAN_A {
            continue;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "in_cnt <= 256 fits exactly in IEEE-754 f64 mantissa"
        )]
        let inv_cnt = 1.0 / (in_cnt as f64);
        let centroid = [sum[0] * inv_cnt, sum[1] * inv_cnt, sum[2] * inv_cnt];
        if (dot_f64(centroid, normal) - win.z_center_rel).abs()
            > half_h + SLAB_STRAND_MIDPOINT_PAD_A
        {
            continue;
        }
        let p_first = chain.atoms[in_s].ca_rel;
        let p_last = chain.atoms[in_e - 1].ca_rel;
        let Some(axis) = normalize_f64([
            p_last[0] - p_first[0],
            p_last[1] - p_first[1],
            p_last[2] - p_first[2],
        ]) else {
            continue;
        };
        let tilt_deg = dot_f64(axis, normal)
            .abs()
            .clamp(0.0, 1.0)
            .acos()
            .to_degrees();
        if !tilt_deg.is_finite() || tilt_deg >= MAX_BETA_TILT_DEG {
            continue;
        }
        out.push(TraversingStrand {
            start0: st.start0,
            in_slab_start0: in_s,
            in_slab_end0: in_e,
            centroid,
            axis,
            axial_span_a,
            tilt_deg,
            azimuth_rad: 0.0,
        });
    }
    out
}

#[expect(
    clippy::cast_precision_loss,
    reason = "ring atom count <= 65535 fits exactly in IEEE-754 f64 mantissa"
)]
fn compute_traversing_ring_centroid(
    chain: &PreparedSlabChain,
    traversing: &[TraversingStrand],
) -> Option<([f64; 3], usize)> {
    let mut ring_sum = [0.0_f64; 3];
    let mut ring_atoms = 0usize;
    for st in traversing {
        for atom in chain
            .atoms
            .get(st.in_slab_start0..st.in_slab_end0)
            .into_iter()
            .flatten()
        {
            let p = atom.ca_rel;
            ring_sum[0] += p[0];
            ring_sum[1] += p[1];
            ring_sum[2] += p[2];
            ring_atoms += 1;
        }
    }
    if ring_atoms == 0 {
        return None;
    }
    let inv_ring = 1.0 / (ring_atoms as f64);
    Some((
        [
            ring_sum[0] * inv_ring,
            ring_sum[1] * inv_ring,
            ring_sum[2] * inv_ring,
        ],
        ring_atoms,
    ))
}

/// Removes interior cork/plug-domain β-strands sitting inside the central lumen of wide
/// TonB-dependent / 12–26 stranded β-barrels (`FhuA`, `BtuB`, `FepA`, `LptD`) whose radial
/// distance from the barrel axis falls strictly below `50%` of the 75th-percentile barrel-wall
/// radius (`r_cent < 0.50 * r_p75`).
fn strip_interior_plug_strands(
    traversing: &mut Vec<TraversingStrand>,
    c_ring: [f64; 3],
    normal: [f64; 3],
) {
    if traversing.len() < 10 {
        return;
    }
    let mut radii: Vec<f64> = traversing
        .iter()
        .map(|st| {
            let r_perp = radial_in_plane(st.centroid, c_ring, normal);
            dot_f64(r_perp, r_perp).sqrt()
        })
        .filter(|r| r.is_finite())
        .collect();
    if radii.len() < 10 {
        return;
    }
    radii.sort_by(f64::total_cmp);
    let r_p75 = radii[(radii.len() * 3) / 4];
    if r_p75 < 10.0 {
        return;
    }
    let min_wall_r = 0.50 * r_p75;
    let wall_cnt = traversing
        .iter()
        .filter(|st| {
            let r_perp = radial_in_plane(st.centroid, c_ring, normal);
            dot_f64(r_perp, r_perp).sqrt() >= min_wall_r
        })
        .count();
    if wall_cnt >= MIN_BARREL_TRAVERSING_STRANDS && wall_cnt < traversing.len() {
        traversing.retain(|st| {
            let r_perp = radial_in_plane(st.centroid, c_ring, normal);
            dot_f64(r_perp, r_perp).sqrt() >= min_wall_r
        });
    }
}

/// Validates closed/curved cylindrical ring geometry and `>= 70%` odd-seam-tolerant antiparallel
/// cyclic strand alternation around the in-slab ring centroid `c_ring`.
#[expect(
    clippy::cast_precision_loss,
    reason = "ring atom and strand counts <= 65535 fit exactly in IEEE-754 f64 mantissa"
)]
fn validate_ring_geometry_and_centroid(
    chain: &PreparedSlabChain,
    traversing: &mut Vec<TraversingStrand>,
    normal: [f64; 3],
) -> Option<[f64; 3]> {
    let (initial_c_ring, _) = compute_traversing_ring_centroid(chain, traversing)?;
    strip_interior_plug_strands(traversing, initial_c_ring, normal);
    if traversing.len() < MIN_BARREL_TRAVERSING_STRANDS {
        return None;
    }
    let (c_ring, ring_atoms) = compute_traversing_ring_centroid(chain, traversing)?;
    let inv_ring = 1.0 / (ring_atoms as f64);

    let (e1, e2) = orthonormal_tangent_basis_f64(normal);
    // Compute true barrel cylinder radius `mean_r` and radial CV over individual in-slab Ca atoms
    // (avoiding chord/arc foreshortening of sheared strand centroids on compact 8-stranded barrels,
    // Murzin, Lesk & Chothia 1994), while using strand centroids for cyclic azimuthal ordering.
    let mut atom_r_sum = 0.0_f64;
    let mut atom_r_sq_sum = 0.0_f64;
    for st in traversing.iter_mut() {
        for atom in chain
            .atoms
            .get(st.in_slab_start0..st.in_slab_end0)
            .into_iter()
            .flatten()
        {
            let r_atom_perp = radial_in_plane(atom.ca_rel, c_ring, normal);
            let r_atom = dot_f64(r_atom_perp, r_atom_perp).sqrt();
            if !r_atom.is_finite() {
                return None;
            }
            atom_r_sum += r_atom;
            atom_r_sq_sum += r_atom * r_atom;
        }
        let r_perp = radial_in_plane(st.centroid, c_ring, normal);
        let r_cent = dot_f64(r_perp, r_perp).sqrt();
        if !r_cent.is_finite() || r_cent < 1.0 {
            return None;
        }
        st.azimuth_rad = dot_f64(r_perp, e2).atan2(dot_f64(r_perp, e1));
    }
    let k = traversing.len();
    let mean_r = atom_r_sum * inv_ring;
    let var_r = (atom_r_sq_sum * inv_ring - mean_r * mean_r).max(0.0);
    let cv_r = var_r.sqrt() / mean_r.max(1e-6);
    if mean_r < MIN_RING_RADIUS_A || mean_r > MAX_RING_RADIUS_A || cv_r > MAX_RING_RADIUS_CV {
        return None;
    }

    traversing.sort_by(|a, b| {
        a.azimuth_rad
            .total_cmp(&b.azimuth_rad)
            .then_with(|| a.start0.cmp(&b.start0))
    });
    let mut max_gap = 0.0_f64;
    let mut antiparallel_pairs = 0usize;
    for idx in 0..k {
        let cur = traversing[idx];
        let nxt = traversing[(idx + 1) % k];
        let mut gap = nxt.azimuth_rad - cur.azimuth_rad;
        if idx + 1 == k {
            gap += TAU;
        }
        if gap > max_gap {
            max_gap = gap;
        }
        if dot_f64(cur.axis, normal) * dot_f64(nxt.axis, normal) < 0.0 {
            antiparallel_pairs += 1;
        }
    }
    if max_gap > MAX_AZIMUTHAL_GAP_RAD
        || antiparallel_pairs.saturating_mul(100) < k.saturating_mul(MIN_ANTIPARALLEL_RING_PCT)
    {
        return None;
    }
    Some(c_ring)
}

/// Stage 2 exact validation of a refined β-barrel candidate plane using the in-slab ring centroid
/// `c_ring` strictly over traversing `DSSP::Sheet` atoms, exact axial-removed radial vectors
/// `r_perp`, closed-ring geometry, `>= 70%` odd-seam-tolerant antiparallel alternation, and
/// inside-out amphipathic sidechain polarity (`INV-3D-MEMBRANE-SLAB-1`).
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "atom counts <= 65535 and angles/distances fit accurately in f32/f64"
)]
fn validate_beta_barrel_plane(
    chain: &PreparedSlabChain,
    strands: &[SheetStrand],
    comp_strands: &[usize],
    normal: [f64; 3],
    win: SlabWindow1d,
) -> Option<MembraneSlabResult> {
    let mut traversing =
        collect_component_traversing_strands(chain, strands, comp_strands, normal, win);
    if traversing.len() < MIN_BARREL_TRAVERSING_STRANDS {
        return None;
    }
    let c_ring = validate_ring_geometry_and_centroid(chain, &mut traversing, normal)?;
    let ring_z_center = dot_f64(c_ring, normal);
    if !ring_z_center.is_finite() {
        return None;
    }

    let half_h = f64::from(win.half_thickness_a);
    let mut out_e_sum = 0.0_f32;
    let mut out_cnt = 0usize;
    let mut in_e_sum = 0.0_f32;
    let mut in_cnt = 0usize;
    let mut total_slab_e = 0.0_f32;
    let mut spans = Vec::with_capacity(traversing.len());

    for st in &traversing {
        let mut span_out_e = 0.0_f32;
        for a in chain
            .atoms
            .get(st.in_slab_start0..st.in_slab_end0)
            .into_iter()
            .flatten()
        {
            let r_perp = radial_in_plane(a.ca_rel, c_ring, normal);
            let r_len = dot_f64(r_perp, r_perp).sqrt();
            if r_len <= 1e-4 {
                continue;
            }
            let radial_cos = dot_f64(r_perp, a.sc_dir) / r_len;
            let z_abs = (dot_f64(a.ca_rel, normal) - ring_z_center).abs();
            if radial_cos > 0.15 && a.hse_up <= SURFACE_LIABILITY_HSE_UP_MAX {
                if z_abs <= half_h + 1e-4 {
                    // Single-phase transfer energy: strictly never sums `core_e + aro_e`.
                    // Outward aromatic girdle residues (`W, F, Y`, Wimley–White / Ulmschneider
                    // aromatic belt) sitting in the inner interfacial rim `[half_h - 1.5, half_h]`
                    // take `max(core_e, aro_e)` (promoting `Tyr` `0.71 -> 0.94`), while all
                    // non-aromatic residues (including Cysteine `0.02` vs. `aro_e = 0.24`) keep
                    // exact `core_e` (`INV-W1B-SLAB-DISJOINT-1`, `D5-M1`).
                    let is_aromatic_girdle = matches!(a.res, Residue::W | Residue::F | Residue::Y);
                    let single_phase_e = if z_abs >= half_h - BETA_INNER_GIRDLE_MARGIN_A
                        && is_aromatic_girdle
                        && a.aro_e > 0.0
                    {
                        a.core_e.max(a.aro_e)
                    } else {
                        a.core_e
                    };
                    out_e_sum += single_phase_e;
                    out_cnt += 1;
                    span_out_e += single_phase_e;
                    total_slab_e += single_phase_e;
                } else if z_abs <= half_h + AROMATIC_BELT_HALF_BAND_A + 1e-4 {
                    total_slab_e += a.aro_e;
                    span_out_e += a.aro_e;
                }
            } else if radial_cos < -0.15 && z_abs <= half_h + 1e-4 {
                in_e_sum += a.core_e;
                in_cnt += 1;
            }
        }
        let s1 = u16::try_from(st.in_slab_start0 + 1).ok()?;
        let e1 = u16::try_from(st.in_slab_end0).ok()?;
        spans.push(MembraneSlabSpan {
            start_1based: s1,
            end_1based: e1,
            secondary_structure: SecondaryStructure::Sheet,
            axial_span_a: st.axial_span_a as f32,
            tilt_deg: st.tilt_deg as f32,
            lipid_exposure_score: span_out_e,
        });
    }

    if out_cnt < MIN_OUTWARD_SC_ATOMS || in_cnt < MIN_INWARD_SC_ATOMS {
        return None;
    }
    let mean_out = out_e_sum / (out_cnt as f32);
    let mean_in = in_e_sum / (in_cnt as f32);
    let min_strand_score = MIN_BETA_SCORE_PER_STRAND * (spans.len() as f32);
    if mean_out < MIN_OUTWARD_MEAN_SCORE
        || (mean_out - mean_in) < MIN_POLARITY_CONTRAST_SCORE
        || total_slab_e < MIN_BETA_SLAB_SCORE.max(min_strand_score)
    {
        return None;
    }

    spans.sort_by_key(|s| (s.start_1based, s.end_1based));
    Some(MembraneSlabResult {
        class: MembraneSlabClass::BetaOmp,
        normal,
        z_center_a: dot_f64(chain.centroid, normal) + ring_z_center,
        half_thickness_a: win.half_thickness_a,
        slab_orientation_score: total_slab_e,
        spans,
    })
}

fn refine_and_validate_beta_candidates(
    ctx: BetaComponentCtx<'_>,
    top: Vec<([f64; 3], SlabWindow1d)>,
    principal_axis: Option<[f64; 3]>,
    scratch: &mut SlabSweepScratch,
) -> Option<MembraneSlabResult> {
    // Rank validated barrel candidates by alignment-weighted fine slab score first (matching Stage 1
    // SO(3) orientation selection and preventing tilted planes from outscoring the true barrel axis),
    // and snap on flat plateaus to the exact SO(3)-equivariant strand-orientation principal axis.
    let mut best: Option<(f32, MembraneSlabResult)> = None;
    for (seed_n, seed_w) in top {
        let (ref_n, _) = refine_normal_tangent_plane(seed_n, seed_w, |n| {
            eval_component_coarse_plane(ctx, n, scratch)
        });
        let fine_w = eval_component_fine_plane(ctx, ref_n, scratch);
        if let Some(res) =
            validate_beta_barrel_plane(ctx.chain, ctx.strands, ctx.comp_strands, ref_n, fine_w)
            && best
                .as_ref()
                .is_none_or(|(b_score, _)| fine_w.score > *b_score + 1e-6)
        {
            best = Some((fine_w.score, res));
        }
    }
    if let Some(eig_n) = principal_axis {
        let eig_w = eval_component_fine_plane(ctx, eig_n, scratch);
        if let Some(eig_res) =
            validate_beta_barrel_plane(ctx.chain, ctx.strands, ctx.comp_strands, eig_n, eig_w)
            && best
                .as_ref()
                .is_none_or(|(b_score, _)| eig_w.score + 1e-3 >= *b_score)
        {
            best = Some((eig_w.score, eig_res));
        }
    }
    best.map(|(_, res)| res)
}

fn evaluate_beta_component(
    chain: &PreparedSlabChain,
    strands: &[SheetStrand],
    comp_strands: &[usize],
    hemi_dirs: &[[f64; 3]],
    scratch: &mut SlabSweepScratch,
) -> Option<MembraneSlabResult> {
    const MIN_STRAND_DIAG_SQ: f64 = MIN_BETA_AXIAL_SPAN_A * MIN_BETA_AXIAL_SPAN_A - 0.1;
    if comp_strands.len() < MIN_BARREL_TRAVERSING_STRANDS {
        return None;
    }
    let long_in_comp = comp_strands
        .iter()
        .filter(|&&s_idx| {
            let st = strands[s_idx];
            let dx = st.aabb_max[0] - st.aabb_min[0];
            let dy = st.aabb_max[1] - st.aabb_min[1];
            let dz = st.aabb_max[2] - st.aabb_min[2];
            dx * dx + dy * dy + dz * dz >= MIN_STRAND_DIAG_SQ
        })
        .count();
    if long_in_comp < MIN_BARREL_TRAVERSING_STRANDS {
        return None;
    }
    let mut total_aa = 0usize;
    let mut sum = [0.0_f64; 3];
    let mut tensor = [[0.0_f64; 3]; 3];
    for &s_idx in comp_strands {
        let st = strands[s_idx];
        for atom in chain.atoms.get(st.start0..st.end0).into_iter().flatten() {
            let p = atom.ca_rel;
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
            total_aa += 1;
        }
        for (row, &ar) in tensor.iter_mut().zip(&st.axis) {
            for (cell, &ac) in row.iter_mut().zip(&st.axis) {
                *cell += ar * ac;
            }
        }
    }
    if total_aa < MIN_CHAIN_SHEET_AA {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "total_aa <= 65535 fits exactly in IEEE-754 f64 mantissa"
    )]
    let inv_aa = 1.0 / (total_aa as f64);
    let comp_centroid = [sum[0] * inv_aa, sum[1] * inv_aa, sum[2] * inv_aa];
    let ctx = BetaComponentCtx {
        chain,
        strands,
        comp_strands,
        comp_centroid,
    };

    let mut top = Vec::with_capacity(TOP_COARSE_CANDIDATES);
    let principal_axis = jacobi_eigenvectors_sym3x3(tensor).map(|(_, eig_axes)| {
        for eig_n in eig_axes {
            let win = eval_component_coarse_plane(ctx, eig_n, scratch);
            if win.score > 0.0 {
                insert_separated_candidate(
                    &mut top,
                    TOP_COARSE_CANDIDATES,
                    COARSE_BASIN_SEP_COS,
                    eig_n,
                    win,
                );
            }
        }
        eig_axes[0]
    });
    for &n in hemi_dirs {
        let win = eval_component_coarse_plane(ctx, n, scratch);
        if win.score > 0.0 {
            insert_separated_candidate(
                &mut top,
                TOP_COARSE_CANDIDATES,
                COARSE_BASIN_SEP_COS,
                n,
                win,
            );
        }
    }
    top.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    refine_and_validate_beta_candidates(ctx, top, principal_axis, scratch)
}

/// Executes Branch B (decoupled AABB-pruned β-sheet component isolation + two-stage lumen-immune
/// radially outward β-barrel detection).
pub(crate) fn detect_beta_omp_slab(
    chain: &PreparedSlabChain,
    scratch: &mut SlabSweepScratch,
) -> Option<MembraneSlabResult> {
    if !chain.beta_possible || chain.sheet_count < MIN_CHAIN_SHEET_AA {
        return None;
    }
    let strands = extract_sheet_strands(chain);
    if strands.len() < MIN_COMPONENT_STRANDS {
        return None;
    }
    let (comp_offsets, comp_indices) = partition_sheet_components(chain, &strands);
    let mut hemi_dirs = Vec::with_capacity(COARSE_BETA_HEMI_DIRS);
    generate_fibonacci_hemisphere(COARSE_BETA_HEMI_DIRS, &mut hemi_dirs);

    let mut best: Option<MembraneSlabResult> = None;
    for c_idx in 0..comp_offsets.len().saturating_sub(1) {
        let slice = &comp_indices[comp_offsets[c_idx]..comp_offsets[c_idx + 1]];
        if let Some(res) = evaluate_beta_component(chain, &strands, slice, &hemi_dirs, scratch)
            && best
                .as_ref()
                .is_none_or(|b| res.slab_orientation_score > b.slab_orientation_score + 1e-6)
        {
            best = Some(res);
        }
    }
    best
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::membrane_slab::SlabAtom;
    use crate::membrane_slab::scoring::{interface_transfer_energy_kcal, transfer_energy_kcal};
    use pvault_core::types::Residue;

    #[test]
    fn a6_eval_component_plane_preserves_negative_ww96_interfacial_penalties_at_low_align_w() {
        let make_atom = |z: f64, res: Residue| SlabAtom {
            valid_structured: true,
            ca_rel: [10.0, 0.0, z],
            sc_dir: [1.0, 0.0, 0.0],
            local_axis: [0.0, 0.0, 1.0],
            ss: SecondaryStructure::Sheet,
            hse_up: 4,
            res,
            core_e: transfer_energy_kcal(res),
            aro_e: interface_transfer_energy_kcal(res),
            is_charged: matches!(res, Residue::D | Residue::E | Residue::K | Residue::R),
            cont_prev: true,
        };
        // Strand runs along Z: an orthogonal normal along Y gives align_w = |Z · Y| = 0.0,
        // while a tilted normal at 60 deg gives align_w = 0.5.
        let atoms = vec![
            make_atom(-12.0, Residue::W), // positive WW96 aro_e (+1.85)
            make_atom(-6.0, Residue::E),  // negative WW96 aro_e (-2.02)
            make_atom(0.0, Residue::D),   // negative WW96 aro_e (-1.23)
            make_atom(6.0, Residue::K),   // negative WW96 aro_e (-0.99)
            make_atom(12.0, Residue::R),  // negative WW96 aro_e (-0.81)
        ];
        let chain = PreparedSlabChain {
            n: atoms.len(),
            centroid: [0.0; 3],
            sp_cleavage_end0: 0,
            atoms,
            exterior_indices: (0..5).collect(),
            helix_count: 0,
            sheet_count: 5,
            alpha_possible: false,
            beta_possible: true,
        };
        let strands = [SheetStrand {
            start0: 0,
            end0: 5,
            axis: [0.0, 0.0, 1.0],
            aabb_min: [10.0, 0.0, -12.0],
            aabb_max: [10.0, 0.0, 12.0],
        }];
        let comp_strands = [0usize];
        let ctx = BetaComponentCtx {
            chain: &chain,
            strands: &strands,
            comp_strands: &comp_strands,
            comp_centroid: [0.0, 0.0, 0.0],
        };
        let mut scratch = SlabSweepScratch::default();

        // Orthogonal candidate plane (align_w == 0.0): positive Trp aro_e & core_e damp to 0.0,
        // whereas all four charged polar residues (E/D/K/R) keep full undamped negative aro_e.
        let _ = eval_component_plane(ctx, [0.0, 1.0, 0.0], &[10], 2.0, &mut scratch);
        assert_eq!(scratch.samples.len(), 5);
        assert!(
            scratch.samples[0].aro_e.abs() <= 1e-6,
            "positive Trp aro_e must damp to 0 at align_w=0, got {}",
            scratch.samples[0].aro_e
        );
        for (idx, res) in [
            (1, Residue::E),
            (2, Residue::D),
            (3, Residue::K),
            (4, Residue::R),
        ] {
            let expected = interface_transfer_energy_kcal(res);
            assert!(
                (scratch.samples[idx].aro_e - expected).abs() <= 1e-6,
                "negative {res:?} WW96 aro_e must stay undamped at align_w=0: got {}, expected {expected}",
                scratch.samples[idx].aro_e
            );
        }

        // Half-aligned plane (align_w == 0.5): positive Trp aro_e scales by 0.5, negative E/D/K/R stay exact.
        let half_normal = [0.0, 0.75_f64.sqrt(), 0.5];
        let _ = eval_component_plane(ctx, half_normal, &[10], 2.0, &mut scratch);
        assert!(
            (scratch.samples[0].aro_e - interface_transfer_energy_kcal(Residue::W) * 0.5).abs()
                <= 1e-5
        );
        assert!(
            (scratch.samples[1].aro_e - interface_transfer_energy_kcal(Residue::E)).abs() <= 1e-6
        );
    }

    fn build_rim_test_barrel(rim_res: Residue) -> (PreparedSlabChain, Vec<SheetStrand>) {
        let zs = [-11.2, -7.4, -3.7, 0.0, 3.7, 7.4, 11.2];
        let mut atoms = Vec::with_capacity(8 * zs.len());
        let mut exterior_indices = Vec::with_capacity(8 * zs.len());
        let mut strands = Vec::with_capacity(8);
        for s in 0..8usize {
            let theta = (s as f64) * TAU / 8.0;
            let dir_z = if s % 2 == 0 { 1.0 } else { -1.0 };
            let rad = [theta.cos(), theta.sin(), 0.0];
            let start0 = atoms.len();
            for (k, &z_base) in zs.iter().enumerate() {
                let is_outward = k % 2 == 0; // k=0,2,4,6 outward (rim at k=0,6; core L at k=2,4)
                let res = if !is_outward {
                    Residue::N
                } else if k == 0 || k == 6 {
                    rim_res
                } else {
                    Residue::L
                };
                exterior_indices.push(atoms.len());
                atoms.push(SlabAtom {
                    valid_structured: true,
                    ca_rel: [10.0 * rad[0], 10.0 * rad[1], z_base * dir_z],
                    sc_dir: if is_outward {
                        rad
                    } else {
                        [-rad[0], -rad[1], 0.0]
                    },
                    local_axis: [0.0, 0.0, dir_z],
                    ss: SecondaryStructure::Sheet,
                    hse_up: 4,
                    res,
                    core_e: transfer_energy_kcal(res),
                    aro_e: interface_transfer_energy_kcal(res),
                    is_charged: false,
                    cont_prev: k > 0,
                });
            }
            let p0 = atoms[start0].ca_rel;
            strands.push(SheetStrand {
                start0,
                end0: start0 + zs.len(),
                axis: [0.0, 0.0, dir_z],
                aabb_min: [p0[0], p0[1], -11.2],
                aabb_max: [p0[0], p0[1], 11.2],
            });
        }
        let n = atoms.len();
        let chain = PreparedSlabChain {
            n,
            centroid: [0.0; 3],
            sp_cleavage_end0: 0,
            atoms,
            exterior_indices,
            helix_count: 0,
            sheet_count: n,
            alpha_possible: false,
            beta_possible: true,
        };
        (chain, strands)
    }

    #[test]
    fn d5_m1_beta_barrel_inner_rim_aromatic_bonus_restricts_to_wfy_not_cys() {
        let win = SlabWindow1d {
            z_center_rel: 0.0,
            half_thickness_a: 12.0,
            score: 10.0,
        };
        let comp: Vec<usize> = (0..8).collect();

        // 1. Outward rim Cysteine (16 rim atoms + 16 core Leu): must use core_e = 0.02 (NOT aro_e = 0.24).
        let (cys_chain, cys_strands) = build_rim_test_barrel(Residue::C);
        let cys_res =
            validate_beta_barrel_plane(&cys_chain, &cys_strands, &comp, [0.0, 0.0, 1.0], win)
                .expect("Cys rim barrel validates");
        let expected_cys_total =
            16.0 * transfer_energy_kcal(Residue::L) + 16.0 * transfer_energy_kcal(Residue::C);
        assert!(
            (cys_res.slab_orientation_score - expected_cys_total).abs() < 1e-4,
            "Cys at inner rim must use core_e=0.02 (total {expected_cys_total}), got {}",
            cys_res.slab_orientation_score
        );

        // 2. Outward rim {W, F, Y} (16 rim atoms + 16 core Leu): must receive max(core_e, aro_e).
        for aro_res in [Residue::W, Residue::F, Residue::Y] {
            let (aro_chain, aro_strands) = build_rim_test_barrel(aro_res);
            let res =
                validate_beta_barrel_plane(&aro_chain, &aro_strands, &comp, [0.0, 0.0, 1.0], win)
                    .expect("aromatic rim barrel validates");
            let expected = 16.0 * transfer_energy_kcal(Residue::L)
                + 16.0 * transfer_energy_kcal(aro_res).max(interface_transfer_energy_kcal(aro_res));
            assert!(
                (res.slab_orientation_score - expected).abs() < 1e-4,
                "{aro_res:?} at inner rim must receive aromatic bonus (total {expected}), got {}",
                res.slab_orientation_score
            );
        }
    }
}
