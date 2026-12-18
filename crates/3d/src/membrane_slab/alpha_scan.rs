//! Branch A: Deterministic $\alpha$-Helical Transmembrane Bilayer Slab Scanner (inspired by
//! `TMDET` / `PPM 3.0`) with Multi-Scale Normal Refinement, AABB-Pruned Bundle-Packing Admission,
//! and Protruding Single-Pass Bitopic TM Detection (`INV-3D-MEMBRANE-SLAB-1`,
//! `INV-3D-MEMBRANE-SLAB-PERF-2`).
//!
//! Uses a dimensionless orientation-weighted hydrophobic-slab objective: favorable hydrophobic and
//! interfacial residue terms (`> 0`) are weighted by helix-axis tilt alignment
//! $|\hat{\mathbf{a}}_i \cdot \mathbf{n}|$ (and `0.25` for non-helix exterior residues), while
//! polar/charged penalties (`<= 0`) remain unweighted (`1.0`).

use super::scoring::{
    COARSE_ALPHA_HEMI_DIRS, ProjectedSample, SlabSweepScratch, SlabWindow1d, dot_f64,
    generate_fibonacci_hemisphere, insert_separated_candidate, normalize_f64,
    refine_normal_tangent_plane, sweep_1d_slab_window,
};
use super::{MembraneSlabClass, MembraneSlabResult, MembraneSlabSpan, PreparedSlabChain};
use crate::hse::SURFACE_LIABILITY_HSE_UP_MAX;
use crate::math::jacobi_eigenvectors_sym3x3;
use pvault_core::types::SecondaryStructure;

/// Coarse hydrophobic core half-thicknesses (`12, 16 Å`) swept at `2.0 Å` bin resolution.
const ALPHA_COARSE_HALF_THICKNESSES_A: [usize; 2] = [12, 16];

/// Fine hydrophobic core half-thicknesses (`11..=17 Å`, i.e., `22..=34 Å` bilayer thickness)
/// evaluated at `1.0 Å` resolution on refined candidate normals.
const ALPHA_FINE_HALF_THICKNESSES_A: [usize; 7] = [11, 12, 13, 14, 15, 16, 17];

/// Maximum number of angularly separated coarse normals refined to `< 0.6 deg`.
const TOP_COARSE_CANDIDATES: usize = 2;

/// Minimum cosine separation (`cos(32 deg) ~= 0.848`) between distinct coarse normal basins.
const COARSE_BASIN_SEP_COS: f64 = 0.85;

/// Minimum structured `DSSP::Helix` residues required to run Branch A.
pub(crate) const MIN_CHAIN_HELIX_AA: usize = 12;

/// Minimum contiguous helical residues in a slab-traversing α-TM span.
const MIN_ALPHA_SPAN_HELIX_AA: usize = 12;

/// Maximum internal proline/glycine helix kink bridged strictly inside the bilayer slab.
const MAX_INTERNAL_KINK_AA: usize = 2;

/// Minimum axial traversal along the bilayer normal (`>= 15.0 Å`, `INV-3D-MEMBRANE-SLAB-1`).
const MIN_ALPHA_AXIAL_SPAN_A: f64 = 15.0;

/// Maximum acute tilt angle (`< 60 deg`) between helix axis and bilayer normal.
const MAX_ALPHA_TILT_DEG: f64 = 60.0;

/// Padding (`±4.0 Å`) around `[z_center - h, z_center + h]` when collecting traversing helix runs.
const SLAB_HELIX_COLLECT_PAD_A: f64 = 4.0;

/// Maximum axial distance (`h + 5.0 Å`) of a helix midpoint from `z_center`.
const SLAB_HELIX_MIDPOINT_PAD_A: f64 = 5.0;

/// Minimum dimensionless lipid-exposure score (sum of White & Wimley 1999 octanol weights) for a
/// helix to seed a multi-pass α-TM bundle (empirical admission cutoff scaled for the
/// whole-residue peptide-bond baseline).
const MIN_SEED_HELIX_LIPID_SCORE: f32 = 3.5;

/// Minimum mean exterior lipid-exposure score per residue (White & Wimley 1999 octanol scale)
/// for a lipid-confirmed seed helix.
const MIN_SEED_HELIX_MEAN_EXT_SCORE: f32 = 0.25;

/// Minimum dimensionless orientation-weighted whole-slab objective score for a confirmed
/// multi-pass α-TM bundle.
const MIN_MULTIPASS_SLAB_SCORE: f32 = 8.0;

/// Minimum sum of seed helix lipid-exposure scores for a confirmed multi-pass bundle.
const MIN_MULTIPASS_SEED_SUM_SCORE: f32 = 8.0;

/// Minimum dimensionless orientation-weighted whole-slab objective score for a global single-pass
/// α-TM helix.
const MIN_SINGLE_PASS_SLAB_SCORE: f32 = 5.0;

/// Minimum dimensionless exterior lipid-exposure score for a global single-pass α-TM helix.
const MIN_SINGLE_PASS_LIPID_SCORE: f32 = 6.5;

/// Minimum mean exterior lipid-exposure score per residue for a single-pass α-TM helix.
const MIN_SINGLE_PASS_MEAN_EXT_SCORE: f32 = 0.40;

/// Minimum axial traversal (`>= 18.0 Å`) for a single-pass α-TM helix.
const MIN_SINGLE_PASS_AXIAL_SPAN_A: f64 = 18.0;

/// Minimum length (`>= 15 aa`) for a single-pass α-TM helix.
const MIN_SINGLE_PASS_LEN_AA: usize = 15;

/// Strict protruding single-pass TM fallback constants (for bitopic Type-I/II receptors whose
/// flexible linker places a large soluble ectodomain in the same z-band as TM1 or whose helix
/// continues smoothly into a hydrophilic juxtamembrane cytoplasmic helix), calibrated on the
/// dimensionless White & Wimley (1999) octanol exposure score scale.
const PROTRUDING_TM_MIN_LEN_AA: usize = 14;
const PROTRUDING_TM_TARGET_WIN_AA: usize = 19;
const PROTRUDING_TM_MIN_AXIAL_A: f64 = 17.5;
const PROTRUDING_TM_MAX_HSE_UP: u8 = 10;
const PROTRUDING_TM_MIN_EXPOSED_PCT: usize = 75;
const PROTRUDING_TM_MIN_LIPID_SCORE: f32 = 7.5;
const PROTRUDING_TM_MIN_MEAN_SCORE: f32 = 0.45;

/// Inter-helix $C_\alpha$ packing contact cutoff (`12.0 Å`, `144.0 Å²`) and minimum contact count
/// for transitive bundle-packing admission of polar/pore helices in confirmed multi-pass bundles.
const BUNDLE_PACK_CUTOFF_A: f64 = 12.0;
const BUNDLE_PACK_CUTOFF_SQ_A2: f64 = BUNDLE_PACK_CUTOFF_A * BUNDLE_PACK_CUTOFF_A;
const BUNDLE_PACK_MIN_CONTACTS: usize = 3;

#[derive(Clone, Debug)]
struct AlphaHelixCandidate {
    start0: usize,
    end0: usize,
    axis: [f64; 3],
    axial_span_a: f64,
    lipid_exposure_score: f32,
    mean_ext_e: f32,
    ext_count: usize,
    core_charged_ext_count: usize,
    aabb_min: [f64; 3],
    aabb_max: [f64; 3],
    is_seed: bool,
}

/// Compact contiguous L1-hot representation of exterior structured atoms for Branch A normal scans.
#[derive(Copy, Clone, Debug)]
struct ExteriorAlphaAtom {
    ca_rel: [f32; 3],
    local_axis: [f32; 3],
    core_e: f32,
    aro_e: f32,
    is_helix: bool,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "centered coordinates relative to f64 centroid and unit axes fit accurately in f32"
)]
fn build_exterior_alpha_atoms(chain: &PreparedSlabChain) -> Vec<ExteriorAlphaAtom> {
    let mut out = Vec::with_capacity(chain.exterior_indices.len());
    for &idx in &chain.exterior_indices {
        // Exclude cleavable N-terminal signal-peptide residues from slab scoring so secreted
        // proteins with protruding AFDB signal-peptide helices never falsely trigger AlphaTm.
        if idx < chain.sp_cleavage_end0 {
            continue;
        }
        let atom = &chain.atoms[idx];
        let is_helix = atom.ss == SecondaryStructure::Helix;
        let (core_e, aro_e) = if is_helix {
            (atom.core_e, atom.aro_e)
        } else {
            let c_e = if atom.core_e > 0.0 {
                atom.core_e * 0.25
            } else {
                atom.core_e
            };
            let a_e = if atom.aro_e > 0.0 {
                atom.aro_e * 0.25
            } else {
                atom.aro_e
            };
            (c_e, a_e)
        };
        out.push(ExteriorAlphaAtom {
            ca_rel: [
                atom.ca_rel[0] as f32,
                atom.ca_rel[1] as f32,
                atom.ca_rel[2] as f32,
            ],
            local_axis: [
                atom.local_axis[0] as f32,
                atom.local_axis[1] as f32,
                atom.local_axis[2] as f32,
            ],
            core_e,
            aro_e,
            is_helix,
        });
    }
    out
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "unit normal components in [-1, 1] fit accurately in f32 for inner projection loop"
)]
fn eval_alpha_plane_with_grid(
    ext_atoms: &[ExteriorAlphaAtom],
    normal: [f64; 3],
    half_thicknesses_a: &[usize],
    bin_width_a: f64,
    scratch: &mut SlabSweepScratch,
) -> SlabWindow1d {
    let nx = normal[0] as f32;
    let ny = normal[1] as f32;
    let nz = normal[2] as f32;
    scratch.samples.clear();
    for atom in ext_atoms {
        let z = atom.ca_rel[0].mul_add(nx, atom.ca_rel[1].mul_add(ny, atom.ca_rel[2] * nz));
        if !z.is_finite() {
            continue;
        }
        let (core_e, aro_e) = if atom.is_helix {
            let align_w = atom.local_axis[0]
                .mul_add(nx, atom.local_axis[1].mul_add(ny, atom.local_axis[2] * nz))
                .abs()
                .clamp(0.0, 1.0);
            let c_e = if atom.core_e > 0.0 {
                atom.core_e * align_w
            } else {
                atom.core_e
            };
            let a_e = if atom.aro_e > 0.0 {
                atom.aro_e * align_w
            } else {
                atom.aro_e
            };
            (c_e, a_e)
        } else {
            (atom.core_e, atom.aro_e)
        };
        scratch.samples.push(ProjectedSample {
            z: f64::from(z),
            core_e,
            aro_e,
        });
    }
    sweep_1d_slab_window(scratch, half_thicknesses_a, bin_width_a)
}

#[inline]
fn eval_alpha_plane_coarse(
    ext_atoms: &[ExteriorAlphaAtom],
    normal: [f64; 3],
    scratch: &mut SlabSweepScratch,
) -> SlabWindow1d {
    eval_alpha_plane_with_grid(
        ext_atoms,
        normal,
        &ALPHA_COARSE_HALF_THICKNESSES_A,
        2.0,
        scratch,
    )
}

#[inline]
fn eval_alpha_plane_fine(
    ext_atoms: &[ExteriorAlphaAtom],
    normal: [f64; 3],
    scratch: &mut SlabSweepScratch,
) -> SlabWindow1d {
    eval_alpha_plane_with_grid(
        ext_atoms,
        normal,
        &ALPHA_FINE_HALF_THICKNESSES_A,
        1.0,
        scratch,
    )
}

#[derive(Copy, Clone, Debug)]
struct HelixAxisBounds {
    centroid: [f64; 3],
    axis: [f64; 3],
    aabb_min: [f64; 3],
    aabb_max: [f64; 3],
}

fn helix_axis_and_bounds(
    chain: &PreparedSlabChain,
    start0: usize,
    end0: usize,
) -> Option<HelixAxisBounds> {
    let len = end0.saturating_sub(start0);
    if len < 6 {
        return None;
    }
    let cap = len.min(4);
    let mut head = [0.0_f64; 3];
    let mut tail = [0.0_f64; 3];
    let mut aabb_min = [f64::INFINITY; 3];
    let mut aabb_max = [f64::NEG_INFINITY; 3];
    let mut sum = [0.0_f64; 3];
    let mut cnt = 0usize;

    for (idx, atom) in chain.atoms.iter().enumerate().take(end0).skip(start0) {
        let p = atom.ca_rel;
        if !atom.valid_structured {
            continue;
        }
        cnt += 1;
        for d in 0..3 {
            sum[d] += p[d];
            aabb_min[d] = aabb_min[d].min(p[d]);
            aabb_max[d] = aabb_max[d].max(p[d]);
        }
        if idx < start0 + cap {
            for d in 0..3 {
                head[d] += p[d];
            }
        }
        if idx + cap >= end0 {
            for d in 0..3 {
                tail[d] += p[d];
            }
        }
    }
    if cnt < 6 {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "cap <= 4 and helix cnt <= 256 fit exactly in IEEE-754 f64 mantissa"
    )]
    let inv_cap = 1.0 / (cap as f64);
    #[expect(
        clippy::cast_precision_loss,
        reason = "helix cnt <= 65535 fits exactly in IEEE-754 f64 mantissa"
    )]
    let inv_cnt = 1.0 / (cnt as f64);
    let centroid = [sum[0] * inv_cnt, sum[1] * inv_cnt, sum[2] * inv_cnt];
    let diff = [
        (tail[0] - head[0]) * inv_cap,
        (tail[1] - head[1]) * inv_cap,
        (tail[2] - head[2]) * inv_cap,
    ];
    let axis = normalize_f64(diff)?;
    Some(HelixAxisBounds {
        centroid,
        axis,
        aabb_min,
        aabb_max,
    })
}

fn collect_traversing_helix_candidates(
    chain: &PreparedSlabChain,
    normal: [f64; 3],
    win: SlabWindow1d,
) -> Vec<AlphaHelixCandidate> {
    let half_h = f64::from(win.half_thickness_a);
    let z_lo = win.z_center_rel - half_h - SLAB_HELIX_COLLECT_PAD_A;
    let z_hi = win.z_center_rel + half_h + SLAB_HELIX_COLLECT_PAD_A;
    let in_slab = |idx: usize| -> bool {
        let a = &chain.atoms[idx];
        if !a.valid_structured {
            return false;
        }
        let z = dot_f64(a.ca_rel, normal);
        z.is_finite() && z >= z_lo && z <= z_hi
    };
    let is_slab_helix = |idx: usize| {
        idx >= chain.sp_cleavage_end0
            && in_slab(idx)
            && chain.atoms[idx].ss == SecondaryStructure::Helix
    };

    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < chain.n {
        if !is_slab_helix(i) {
            i += 1;
            continue;
        }
        let run_start = i;
        let mut run_end = i + 1;
        i += 1;
        while i < chain.n {
            if is_slab_helix(i) && chain.atoms[i].cont_prev {
                run_end = i + 1;
                i += 1;
                continue;
            }
            let mut bridged = None;
            for k in 1..=MAX_INTERNAL_KINK_AA {
                let target = i + k;
                if target >= chain.n {
                    break;
                }
                let ok_bridge = (i..=target).all(|pos| in_slab(pos) && chain.atoms[pos].cont_prev);
                if !ok_bridge {
                    break;
                }
                if is_slab_helix(target) {
                    bridged = Some(target);
                    break;
                }
            }
            if let Some(target) = bridged {
                run_end = target + 1;
                i = target + 1;
            } else {
                break;
            }
        }
        if let Some(cand) = evaluate_helix_run(chain, run_start, run_end, normal, win) {
            runs.push(cand);
        }
    }
    runs
}

#[expect(
    clippy::cast_precision_loss,
    reason = "ext_count <= 65535 fits exactly in f32 mantissa"
)]
fn evaluate_helix_run(
    chain: &PreparedSlabChain,
    start0: usize,
    end0: usize,
    normal: [f64; 3],
    win: SlabWindow1d,
) -> Option<AlphaHelixCandidate> {
    let mut helix_aa = 0usize;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut lipid_e = 0.0_f32;
    let mut ext_count = 0usize;
    let mut core_charged_ext_count = 0usize;

    let core_s = start0 + 2;
    let core_e = end0.saturating_sub(2);
    for (idx, a) in chain.atoms.iter().enumerate().take(end0).skip(start0) {
        if !a.valid_structured {
            return None;
        }
        if a.ss == SecondaryStructure::Helix {
            helix_aa += 1;
        }
        let z = dot_f64(a.ca_rel, normal);
        if !z.is_finite() {
            return None;
        }
        z_min = z_min.min(z);
        z_max = z_max.max(z);
        if a.hse_up <= SURFACE_LIABILITY_HSE_UP_MAX {
            lipid_e += a.core_e;
            ext_count += 1;
            if idx >= core_s && idx < core_e && a.is_charged {
                core_charged_ext_count += 1;
            }
        }
    }
    if helix_aa < MIN_ALPHA_SPAN_HELIX_AA {
        return None;
    }
    let axial_span_a = z_max - z_min;
    if !axial_span_a.is_finite() || axial_span_a < MIN_ALPHA_AXIAL_SPAN_A {
        return None;
    }
    let bounds = helix_axis_and_bounds(chain, start0, end0)?;
    let mid_z = dot_f64(bounds.centroid, normal);
    if (mid_z - win.z_center_rel).abs()
        > f64::from(win.half_thickness_a) + SLAB_HELIX_MIDPOINT_PAD_A
    {
        return None;
    }
    let cos_tilt = dot_f64(bounds.axis, normal).abs().clamp(0.0, 1.0);
    let tilt_deg = cos_tilt.acos().to_degrees();
    if !tilt_deg.is_finite() || tilt_deg >= MAX_ALPHA_TILT_DEG {
        return None;
    }
    let mean_ext_e = if ext_count > 0 {
        lipid_e / (ext_count as f32)
    } else {
        0.0
    };
    let is_seed =
        lipid_e >= MIN_SEED_HELIX_LIPID_SCORE && mean_ext_e >= MIN_SEED_HELIX_MEAN_EXT_SCORE;
    Some(AlphaHelixCandidate {
        start0,
        end0,
        axis: bounds.axis,
        axial_span_a,
        lipid_exposure_score: lipid_e,
        mean_ext_e,
        ext_count,
        core_charged_ext_count,
        aabb_min: bounds.aabb_min,
        aabb_max: bounds.aabb_max,
        is_seed,
    })
}

#[inline]
fn aabbs_within_pad(
    min_a: [f64; 3],
    max_a: [f64; 3],
    min_b: [f64; 3],
    max_b: [f64; 3],
    pad: f64,
) -> bool {
    min_a[0] - pad <= max_b[0]
        && max_a[0] + pad >= min_b[0]
        && min_a[1] - pad <= max_b[1]
        && max_a[1] + pad >= min_b[1]
        && min_a[2] - pad <= max_b[2]
        && max_a[2] + pad >= min_b[2]
}

fn helices_pack_in_bundle(
    chain: &PreparedSlabChain,
    a: &AlphaHelixCandidate,
    b: &AlphaHelixCandidate,
) -> bool {
    if !aabbs_within_pad(
        a.aabb_min,
        a.aabb_max,
        b.aabb_min,
        b.aabb_max,
        BUNDLE_PACK_CUTOFF_A,
    ) {
        return false;
    }
    let mut contacts = 0usize;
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
            if dx * dx + dy * dy + dz * dz <= BUNDLE_PACK_CUTOFF_SQ_A2 {
                contacts += 1;
                if contacts >= BUNDLE_PACK_MIN_CONTACTS {
                    return true;
                }
            }
        }
    }
    false
}

fn bundle_principal_axis(
    candidates: &[AlphaHelixCandidate],
    admitted: &[bool],
) -> Option<[f64; 3]> {
    let mut tensor = [[0.0_f64; 3]; 3];
    let mut cnt = 0usize;
    for (idx, c) in candidates.iter().enumerate() {
        if !admitted[idx] {
            continue;
        }
        cnt += 1;
        for (row, &ar) in tensor.iter_mut().zip(&c.axis) {
            for (cell, &ac) in row.iter_mut().zip(&c.axis) {
                *cell += ar * ac;
            }
        }
    }
    if cnt == 0 {
        return None;
    }
    jacobi_eigenvectors_sym3x3(tensor).map(|(_, vecs)| vecs[0])
}

fn admit_alpha_spans(
    chain: &PreparedSlabChain,
    ext_atoms: &[ExteriorAlphaAtom],
    normal: [f64; 3],
    win: SlabWindow1d,
    scratch: &mut SlabSweepScratch,
) -> Option<MembraneSlabResult> {
    let candidates = collect_traversing_helix_candidates(chain, normal, win);
    if candidates.is_empty() {
        return None;
    }

    let mut admitted = vec![false; candidates.len()];
    let mut queue = Vec::with_capacity(candidates.len());
    let mut seed_sum_e = 0.0_f32;
    for (idx, c) in candidates.iter().enumerate() {
        if c.is_seed {
            admitted[idx] = true;
            queue.push(idx);
            seed_sum_e += c.lipid_exposure_score;
        }
    }
    if queue.is_empty() {
        return None;
    }

    // Transitive AABB-pruned bundle-packing BFS rescues polar GPCR TM7 and buried ion-channel
    // pore helices once the lipid-confirmed TM bundle core exists (`INV-3D-MEMBRANE-SLAB-1`).
    let mut head = 0usize;
    while head < queue.len() {
        let cur = queue[head];
        head += 1;
        for nxt in 0..candidates.len() {
            if !admitted[nxt] && helices_pack_in_bundle(chain, &candidates[cur], &candidates[nxt]) {
                admitted[nxt] = true;
                queue.push(nxt);
            }
        }
    }

    let admitted_count = admitted.iter().filter(|&&b| b).count();
    if admitted_count >= 2 {
        if win.score < MIN_MULTIPASS_SLAB_SCORE || seed_sum_e < MIN_MULTIPASS_SEED_SUM_SCORE {
            return None;
        }
    } else {
        let sole = candidates
            .iter()
            .enumerate()
            .find(|&(i, _)| admitted[i])
            .map(|(_, c)| c)?;
        let span_len = sole.end0.saturating_sub(sole.start0);
        let ext_ok = sole.ext_count.saturating_mul(100) >= span_len.saturating_mul(65);
        if win.score < MIN_SINGLE_PASS_SLAB_SCORE
            || span_len < MIN_SINGLE_PASS_LEN_AA
            || sole.axial_span_a < MIN_SINGLE_PASS_AXIAL_SPAN_A
            || !ext_ok
            || sole.lipid_exposure_score < MIN_SINGLE_PASS_LIPID_SCORE
            || sole.mean_ext_e < MIN_SINGLE_PASS_MEAN_EXT_SCORE
            || sole.core_charged_ext_count > 1
        {
            return None;
        }
    }

    // On flat discrete-histogram plateaus, snap to the exact SO(3)-equivariant principal axis of
    // the admitted TM helices whenever it achieves equivalent or better slab orientation score.
    let mut final_normal = normal;
    let mut final_win = win;
    if let Some(bundle_n) = bundle_principal_axis(&candidates, &admitted) {
        let bundle_w = eval_alpha_plane_fine(ext_atoms, bundle_n, scratch);
        if bundle_w.score + 1e-3 >= win.score {
            final_normal = bundle_n;
            final_win = bundle_w;
        }
    }

    let mut spans = Vec::with_capacity(admitted_count);
    for (idx, c) in candidates.iter().enumerate() {
        if !admitted[idx] {
            continue;
        }
        let s1 = u16::try_from(c.start0 + 1).ok()?;
        let e1 = u16::try_from(c.end0).ok()?;
        let tilt_deg = dot_f64(c.axis, final_normal)
            .abs()
            .clamp(0.0, 1.0)
            .acos()
            .to_degrees();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "axial_span_a <= 500 A and tilt_deg in [0, 90] fit accurately in f32"
        )]
        spans.push(MembraneSlabSpan {
            start_1based: s1,
            end_1based: e1,
            secondary_structure: SecondaryStructure::Helix,
            axial_span_a: c.axial_span_a as f32,
            tilt_deg: tilt_deg as f32,
            lipid_exposure_score: c.lipid_exposure_score,
        });
    }
    spans.sort_by_key(|s| (s.start_1based, s.end_1based));
    Some(MembraneSlabResult {
        class: MembraneSlabClass::AlphaTm,
        normal: final_normal,
        z_center_a: dot_f64(chain.centroid, final_normal) + final_win.z_center_rel,
        half_thickness_a: final_win.half_thickness_a,
        slab_orientation_score: final_win.score,
        spans,
    })
}

/// Evaluates a single candidate sub-window `[w_s0..w_e0)` inside a continuous protruding α-helix.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "window length <= 25 and axial span <= 100 A fit accurately in f32"
)]
fn score_protruding_helix_window(
    chain: &PreparedSlabChain,
    w_s0: usize,
    w_e0: usize,
) -> Option<MembraneSlabResult> {
    let len = w_e0 - w_s0;
    let mut protruding_cnt = 0usize;
    let mut lipid_e = 0.0_f32;
    let mut ext_cnt = 0usize;
    let mut core_charged = 0usize;
    for (idx, a) in chain.atoms.iter().enumerate().take(w_e0).skip(w_s0) {
        if a.hse_up <= PROTRUDING_TM_MAX_HSE_UP {
            protruding_cnt += 1;
        }
        if a.hse_up <= SURFACE_LIABILITY_HSE_UP_MAX {
            lipid_e += a.core_e;
            ext_cnt += 1;
            if idx >= w_s0 + 2 && idx + 2 < w_e0 && a.is_charged {
                core_charged += 1;
            }
        }
    }
    let max_charged = usize::from(len >= 16);
    if protruding_cnt.saturating_mul(100) < len.saturating_mul(PROTRUDING_TM_MIN_EXPOSED_PCT)
        || ext_cnt == 0
        || lipid_e < PROTRUDING_TM_MIN_LIPID_SCORE
        || (lipid_e / (ext_cnt as f32)) < PROTRUDING_TM_MIN_MEAN_SCORE
        || core_charged > max_charged
    {
        return None;
    }
    let bounds = helix_axis_and_bounds(chain, w_s0, w_e0)?;
    let axis = bounds.axis;
    let centroid = bounds.centroid;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for atom in chain.atoms.get(w_s0..w_e0).into_iter().flatten() {
        let z = dot_f64(atom.ca_rel, axis);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
    }
    let axial_span = z_max - z_min;
    if !axial_span.is_finite() || axial_span < PROTRUDING_TM_MIN_AXIAL_A {
        return None;
    }
    let (Ok(s1), Ok(e1)) = (u16::try_from(w_s0 + 1), u16::try_from(w_e0)) else {
        return None;
    };
    let half_h = ((axial_span * 0.5) as f32).clamp(11.0, 17.0);
    Some(MembraneSlabResult {
        class: MembraneSlabClass::AlphaTm,
        normal: axis,
        z_center_a: dot_f64(chain.centroid, axis) + dot_f64(centroid, axis),
        half_thickness_a: half_h,
        slab_orientation_score: lipid_e,
        spans: vec![MembraneSlabSpan {
            start_1based: s1,
            end_1based: e1,
            secondary_structure: SecondaryStructure::Helix,
            axial_span_a: axial_span as f32,
            tilt_deg: 0.0,
            lipid_exposure_score: lipid_e,
        }],
    })
}

/// Detects an isolated protruding single-pass hydrophobic TM helix (e.g., bitopic Type-I/II
/// receptor on an AFDB flexible linker whose soluble ectodomain sits in the same global z-band,
/// or whose TM helix extends seamlessly into a hydrophilic cytoplasmic juxtamembrane helix).
fn detect_protruding_single_pass_tm(chain: &PreparedSlabChain) -> Option<MembraneSlabResult> {
    let mut best: Option<MembraneSlabResult> = None;
    let mut i = chain.sp_cleavage_end0;
    while i < chain.n {
        if !chain.atoms[i].valid_structured || chain.atoms[i].ss != SecondaryStructure::Helix {
            i += 1;
            continue;
        }
        let s0 = i;
        let mut e0 = i + 1;
        i += 1;
        while i < chain.n
            && chain.atoms[i].valid_structured
            && chain.atoms[i].ss == SecondaryStructure::Helix
            && chain.atoms[i].cont_prev
        {
            e0 = i + 1;
            i += 1;
        }
        let len = e0 - s0;
        if len < PROTRUDING_TM_MIN_LEN_AA {
            continue;
        }
        let win_len = len.min(PROTRUDING_TM_TARGET_WIN_AA);
        for w_s0 in s0..=(e0 - win_len) {
            if let Some(cand) = score_protruding_helix_window(chain, w_s0, w_s0 + win_len)
                && best
                    .as_ref()
                    .is_none_or(|b| cand.slab_orientation_score > b.slab_orientation_score + 1e-6)
            {
                best = Some(cand);
            }
        }
    }
    best
}

/// Executes Branch A ($\alpha$-TM Fibonacci-hemisphere scan + multi-scale local refinement +
/// bundle-packing admission + protruding single-pass bitopic fallback).
pub(crate) fn detect_alpha_tm_slab(
    chain: &PreparedSlabChain,
    scratch: &mut SlabSweepScratch,
) -> Option<MembraneSlabResult> {
    if !chain.alpha_possible
        || chain.helix_count < MIN_CHAIN_HELIX_AA
        || chain.exterior_indices.is_empty()
    {
        return None;
    }

    let ext_atoms = build_exterior_alpha_atoms(chain);
    let mut dirs = Vec::with_capacity(COARSE_ALPHA_HEMI_DIRS);
    generate_fibonacci_hemisphere(COARSE_ALPHA_HEMI_DIRS, &mut dirs);

    let mut top = Vec::with_capacity(TOP_COARSE_CANDIDATES);
    for &n in &dirs {
        let win = eval_alpha_plane_coarse(&ext_atoms, n, scratch);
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

    let mut best: Option<MembraneSlabResult> = None;
    for (seed_n, seed_w) in top {
        let (ref_n, _) = refine_normal_tangent_plane(seed_n, seed_w, |n| {
            eval_alpha_plane_coarse(&ext_atoms, n, scratch)
        });
        let fine_w = eval_alpha_plane_fine(&ext_atoms, ref_n, scratch);
        if let Some(res) = admit_alpha_spans(chain, &ext_atoms, ref_n, fine_w, scratch)
            && best
                .as_ref()
                .is_none_or(|b| res.slab_orientation_score > b.slab_orientation_score + 1e-6)
        {
            best = Some(res);
        }
    }

    best.or_else(|| detect_protruding_single_pass_tm(chain))
}
