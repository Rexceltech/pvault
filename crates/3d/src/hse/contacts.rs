//! `CaBlockAabb`-Accelerated 3D Long-Range Tertiary Contact Anchoring (`RM-116` Wave 6) and
//! `ESCOTT` / `JET2` / Mezei (2003) 3D Surface Geometry Priors (`RM-156`,
//! `INV-3D-ESCOTT-PATCH-CV-1`): $12.0\text{ \AA}$ Circular Variance (`CV_i`), $8.0\text{ \AA}$
//! Surface-Only Conserved Patch Clustering (`PC_i`), and Experimental Long-Coil Reliability Tracks.
//!
//! Computes $O(L)$-expected spatial neighborhood predicates over reconstructed backbone
//! `C_alpha` traces without $O(L^2)$ unpruned pairwise distance loops or `Vec<Vec<T>>` churn.

use super::dto::{
    PerResidue3dQuality, ResidueEvolutionaryPrior, ResidueSpatialHotspot,
    SURFACE_LIABILITY_HSE_UP_MAX, compute_experimental_bfactor_z_scores,
};
use super::exposure::{ResidueHseFrame, accumulate_hse_and_coord_8a_unmapped, build_hse_frames};
use super::is_mask_set;
use crate::dssp::compute_dssp_coil_run_lengths_with_gaps;
use crate::math::{dot, sub};
use crate::nerf::{BackboneResidueAtoms, dist_sq};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use pvault_core::epistasis::{
    ADAPTIVE_FUSION_LONG_COIL_MIN_LEN, OptionalUnitQ8, SiteFusionReliability, SiteMembraneContext,
    SiteStructuralConfidence,
};
use pvault_core::types::{
    PolymerGapRun, Residue, canonicalize_polymer_gap_runs, polymer_sep_slice,
};

/// Canonical Mezei (2003) / `JET2` (Laine & Carbone 2015) / `ESCOTT` (Tekpinar et al. 2024)
/// $C_\alpha$ neighborhood radius (`12.0 Å`) for Circular Variance (`CV_i` in `[0, 1]`).
pub const CIRCULAR_VARIANCE_CUTOFF_A: f32 = 12.0;

/// Squared $12.0\text{ \AA}$ Circular Variance cutoff (`144.0 Å²`).
const CIRCULAR_VARIANCE_CUTOFF_SQ_A2: f32 = CIRCULAR_VARIANCE_CUTOFF_A * CIRCULAR_VARIANCE_CUTOFF_A;

/// Canonical $8.0\text{ \AA}$ $C_\alpha$ radius for surface-only 3D conserved patch clustering
/// (`PC_i`, Laine & Carbone 2015 `JET2`; Tekpinar et al. 2024 `ESCOTT`).
pub const CONSERVED_PATCH_CUTOFF_A: f32 = 8.0;

/// Squared $8.0\text{ \AA}$ conserved surface patch cutoff (`64.0 Å²`).
const CONSERVED_PATCH_CUTOFF_SQ_A2: f32 = CONSERVED_PATCH_CUTOFF_A * CONSERVED_PATCH_CUTOFF_A;

/// Minimum distinct mapped surface neighbors (`>= 2`, i.e., a $\ge 3$-residue 3D surface cluster
/// including self, matching `JET2` seed clusters) required before `PROSS`/`SERp` rescue locks an
/// unmodeled conserved surface binding/functional patch (`INV-3D-ESCOTT-PATCH-CV-1`).
pub const CONSERVED_SURFACE_PATCH_MIN_NEIGHBORS: u8 = 2;

/// Minimum $8.0\text{ \AA}$ surface-only patch conservation (`0.82`, matching normalized Shannon
/// `1 - 0.78 / log2(20) = 0.820`, strictly below `SERp`'s `0.80 bits` individual-column mutability
/// floor so mutable `60%/40%` binary columns are never falsely locked while obligate conserved
/// surface patches are protected on deep clades `Neff >= 20.0`, `INV-3D-ESCOTT-PATCH-CV-1`).
pub const CONSERVED_SURFACE_PATCH_PROTECTION_THRESHOLD: f32 = 0.82;

/// Minimum effective clade depth (`Neff >= 20.0`, matching `MIN_PROSS_MSA_NEFF`) required before
/// `mark_conserved_surface_patch_protected_priors` locks unmodeled conserved surface patches.
pub const CONSERVED_SURFACE_PATCH_RESCUE_MIN_NEFF: f32 = 20.0;

/// Minimum column non-gap occupancy (`>= 0.50`) enforced uniformly across `T_JET` and Shannon
/// conservation inside `mark_conserved_surface_patch_protected_priors`.
const CONSERVED_SURFACE_PATCH_MIN_OCC: f32 = 0.50;

/// Maximum Shannon entropy over 20 canonical amino acids (`log2(20)` bits).
const LOG2_20_BITS: f32 = 4.321_928_f32;

/// Per-atom $8.0\text{ \AA}$ surface-only 3D conserved patch clustering output (`8 B`, `Copy`,
/// `INV-3D-ESCOTT-PATCH-CV-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct SurfacePatchScore {
    /// Gaussian-RBF ($w_{ij} = \exp(-d_{ij}^2 / 36.0)$) surface-only conserved patch score
    /// (`PC_i` in `[0.0, 1.0]`); `0.0` when buried (`hse_up > 12`), unmapped, or lacking any
    /// mapped surface neighbor within $8.0\text{ \AA}$.
    pub patch_conservation: f32,
    /// Saturating count of distinct mapped surface neighbors $j \ne i$ within $8.0\text{ \AA}$.
    pub surface_neighbors: u8,
}

const _: () = assert!(core::mem::size_of::<SurfacePatchScore>() == 8);

impl SurfacePatchScore {
    /// Zero / excluded surface patch sentinel.
    pub const ZERO: Self = Self {
        patch_conservation: 0.0,
        surface_neighbors: 0,
    };
}

/// Cohesive borrowed input descriptor for [`build_site_fusion_reliability_track`]
/// (`INV-DMS-ADAPTIVE-MSA-MPNN-1`, `INV-3D-ESCOTT-PATCH-CV-1`).
#[derive(Copy, Clone, Debug)]
pub struct SiteFusionTrackInput<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    /// **Native 3D template sequence** (never query-overlaid MPNN conditioning residues) for exact
    /// physical crystal-backbone Kabsch–Sander DSSP Proline amide-H exclusion on experimental
    /// templates lacking `pLDDT`.
    pub residues: Option<&'a [Residue]>,
    /// Canonical or raw polymer gap runs splitting experimental DSSP coil segments across breaks.
    pub gap_runs: &'a [PolymerGapRun],
    pub quality: PerResidue3dQuality<'a>,
    pub tm_atom_mask: Option<&'a [bool]>,
    /// Optional occupancy-gated per-atom evolutionary conservation (`len == atoms.len()`, finite
    /// `[0.0, 1.0]` for qualifying mapped MSA atoms and `f32::NAN` for unmapped/low-occupancy atoms).
    pub atom_conservation: Option<&'a [f32]>,
}

impl<'a> SiteFusionTrackInput<'a> {
    /// Constructs a minimal input carrying only backbone atoms and quality provenance.
    #[inline]
    #[must_use]
    pub const fn new(atoms: &'a [BackboneResidueAtoms], quality: PerResidue3dQuality<'a>) -> Self {
        Self {
            atoms,
            residues: None,
            gap_runs: &[],
            quality,
            tm_atom_mask: None,
            atom_conservation: None,
        }
    }
}

#[inline]
const fn is_finite_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

/// Returns a per-atom boolean mask (`len == atoms.len()`) marking structured (non-disordered,
/// non-mobile) atoms that form at least one long-range tertiary $C_\alpha - C_\alpha$ contact
/// strictly closer than `cutoff_a` Angstroms ($d_{C_\alpha}(i, j) < \text{cutoff\_a}$) at
/// polymer sequence separation $\ge \text{min\_seq\_sep}$ (`|i - j| >= 12` for auto-crop anchoring).
///
/// Residues flagged as low-confidence/mobile by [`PerResidue3dQuality::is_mobile_or_disordered_at`]
/// (`PredictedPlddt < 50` or mobile crystal loop `z > 3.5 && B >= 80.0 Å²`) cannot serve as
/// either endpoint of a tertiary anchor contact, preventing `AlphaFold2` floating spaghetti tails
/// from self-anchoring or collision-anchoring against the folded domain while preserving packed
/// moderate-confidence (`50 <= pLDDT < 70`), crystallographic, and NMR loops.
#[must_use]
pub fn compute_long_range_ca_contact_mask(
    atoms: &[BackboneResidueAtoms],
    gap_runs: &[PolymerGapRun],
    quality_track: PerResidue3dQuality<'_>,
    min_seq_sep: usize,
    cutoff_a: f32,
) -> Vec<bool> {
    let n = atoms.len();
    let mut anchored = vec![false; n];
    if n < 2 || cutoff_a <= 0.0 || !cutoff_a.is_finite() {
        return anchored;
    }
    let cutoff_sq = cutoff_a * cutoff_a;
    let canon_gaps = canonicalize_polymer_gap_runs(gap_runs, n);
    let gaps = canon_gaps.as_ref();
    let exp_z = match quality_track {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let structured: Vec<bool> = (0..n)
        .map(|idx| {
            is_finite_xyz(atoms[idx].ca) && quality_track.is_structured_at(exp_z.as_deref(), idx)
        })
        .collect();

    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            if !structured[i] {
                continue;
            }
            let ca_i = atoms[i].ca;
            for j in (i + 1)..n {
                if structured[j]
                    && polymer_sep_slice(gaps, i, j) >= min_seq_sep
                    && dist_sq(ca_i, atoms[j].ca) < cutoff_sq
                {
                    anchored[i] = true;
                    anchored[j] = true;
                }
            }
        }
        return anchored;
    }

    let ca_blocks = CaBlockAabb::from_points_with(atoms, |a| a.ca);
    for i in 0..n {
        if !structured[i] {
            continue;
        }
        let ca_i = atoms[i].ca;
        let start_blk = (i + 1) / CA_BLOCK_LEN;
        for (b, blk) in ca_blocks.iter().enumerate().skip(start_blk) {
            if blk.min_dist_sq_to_point(ca_i) >= cutoff_sq {
                continue;
            }
            let j_start = (b * CA_BLOCK_LEN).max(i + 1);
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
            if polymer_sep_slice(gaps, i, j_end.saturating_sub(1)) < min_seq_sep {
                continue;
            }
            for j in j_start..j_end {
                if structured[j]
                    && polymer_sep_slice(gaps, i, j) >= min_seq_sep
                    && dist_sq(ca_i, atoms[j].ca) < cutoff_sq
                {
                    anchored[i] = true;
                    anchored[j] = true;
                }
            }
        }
    }
    anchored
}

/// Computes per-residue Hamelryck (2005) $10.0\text{ \AA}$ upper-hemisphere $C_\alpha$ neighbor
/// counts (`hse_up`) in a single `CaBlockAabb`-pruned upper-triangle pass with zero entropy,
/// Moran's $I$, or hotspot DTO allocations (`INV-DMS-ADAPTIVE-MSA-MPNN-1`).
#[must_use]
pub fn compute_hse_up_counts(atoms: &[BackboneResidueAtoms]) -> Vec<u8> {
    if atoms.is_empty() {
        return Vec::new();
    }
    let mut frames = build_hse_frames(atoms);
    accumulate_hse_and_coord_8a_unmapped(&mut frames);
    frames.into_iter().map(|f| f.up).collect()
}

struct CvAccumSlice<'a> {
    sum_i: &'a mut [f64; 3],
    cnt_i: &'a mut u32,
    tail_sums: &'a mut [[f64; 3]],
    tail_cnts: &'a mut [u32],
}

#[inline]
fn accumulate_hse_and_cv_span(
    frame_i: &mut ResidueHseFrame,
    tail_frames: &mut [ResidueHseFrame],
    cv: &mut CvAccumSlice<'_>,
) {
    if !is_finite_xyz(frame_i.ca) {
        return;
    }
    let mut up_i = frame_i.up;
    let mut s_i = *cv.sum_i;
    let mut c_i = *cv.cnt_i;
    for (idx, frame_j) in tail_frames.iter_mut().enumerate() {
        if !is_finite_xyz(frame_j.ca) {
            continue;
        }
        let d = sub(frame_j.ca, frame_i.ca);
        let d_sq = dot(d, d);
        if d_sq > CIRCULAR_VARIANCE_CUTOFF_SQ_A2 || d_sq <= 1e-8 || !d_sq.is_finite() {
            continue;
        }
        let inv_d = 1.0_f64 / f64::from(d_sq).sqrt();
        let ux = f64::from(d[0]) * inv_d;
        let uy = f64::from(d[1]) * inv_d;
        let uz = f64::from(d[2]) * inv_d;
        s_i[0] += ux;
        s_i[1] += uy;
        s_i[2] += uz;
        c_i = c_i.saturating_add(1);
        let sj = &mut cv.tail_sums[idx];
        sj[0] -= ux;
        sj[1] -= uy;
        sj[2] -= uz;
        cv.tail_cnts[idx] = cv.tail_cnts[idx].saturating_add(1);

        if d_sq <= 100.0 {
            let dot_i = dot(d, frame_i.unit_dir);
            up_i = up_i.saturating_add(u8::from(dot_i >= 0.0));
            let dot_j = -dot(d, frame_j.unit_dir);
            frame_j.up = frame_j.up.saturating_add(u8::from(dot_j >= 0.0));
        }
    }
    frame_i.up = up_i;
    *cv.sum_i = s_i;
    *cv.cnt_i = c_i;
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Clamped Circular Variance in [0.0, 1.0] fits exactly in IEEE-754 f32"
)]
fn finalize_circular_variance(cv_sums: &[[f64; 3]], cv_cnts: &[u32]) -> Vec<f32> {
    cv_sums
        .iter()
        .zip(cv_cnts.iter())
        .map(|(&s, &cnt)| {
            if cnt == 0 {
                return 0.0_f32;
            }
            let norm = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt() / f64::from(cnt);
            if norm.is_finite() {
                (1.0 - norm).clamp(0.0, 1.0) as f32
            } else {
                0.0_f32
            }
        })
        .collect()
}

/// Computes per-residue Hamelryck (2005) $10.0\text{ \AA}$ `HSE-up` counts and Mezei (2003) /
/// `JET2` (Laine & Carbone 2015) / `ESCOTT` (Tekpinar et al. 2024) $12.0\text{ \AA}$ $SE(3)$-invariant
/// Circular Variance (`CV_i` in `[0, 1]`) in a single `CaBlockAabb`-pruned upper-triangle pass
/// (`INV-3D-ESCOTT-PATCH-CV-1`).
///
/// Fails closed to `CV_i = 0.0` for isolated atoms (`n_i == 0`), coincident pairs (`d^2 <= 1e-8`),
/// or non-finite coordinates.
#[must_use]
pub fn compute_hse_and_circular_variance(atoms: &[BackboneResidueAtoms]) -> (Vec<u8>, Vec<f32>) {
    let n = atoms.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut frames = build_hse_frames(atoms);
    let mut cv_sums = vec![[0.0_f64; 3]; n];
    let mut cv_cnts = vec![0u32; n];

    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            let (f_head, f_tail) = frames.split_at_mut(i + 1);
            let (s_head, s_tail) = cv_sums.split_at_mut(i + 1);
            let (c_head, c_tail) = cv_cnts.split_at_mut(i + 1);
            accumulate_hse_and_cv_span(
                &mut f_head[i],
                f_tail,
                &mut CvAccumSlice {
                    sum_i: &mut s_head[i],
                    cnt_i: &mut c_head[i],
                    tail_sums: s_tail,
                    tail_cnts: c_tail,
                },
            );
        }
    } else {
        let blocks = CaBlockAabb::from_points_with(&frames, |f| f.ca);
        for i in 0..n {
            let (f_head, f_tail) = frames.split_at_mut(i + 1);
            let (s_head, s_tail) = cv_sums.split_at_mut(i + 1);
            let (c_head, c_tail) = cv_cnts.split_at_mut(i + 1);
            let frame_i = &mut f_head[i];
            if !is_finite_xyz(frame_i.ca) {
                continue;
            }
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for (b, blk) in blocks.iter().enumerate().skip(start_blk) {
                if blk.min_dist_sq_to_point(frame_i.ca) > CIRCULAR_VARIANCE_CUTOFF_SQ_A2 {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
                let rel_start = j_start - (i + 1);
                let rel_end = j_end - (i + 1);
                accumulate_hse_and_cv_span(
                    frame_i,
                    &mut f_tail[rel_start..rel_end],
                    &mut CvAccumSlice {
                        sum_i: &mut s_head[i],
                        cnt_i: &mut c_head[i],
                        tail_sums: &mut s_tail[rel_start..rel_end],
                        tail_cnts: &mut c_tail[rel_start..rel_end],
                    },
                );
            }
        }
    }

    let hse_up = frames.into_iter().map(|f| f.up).collect();
    let cv = finalize_circular_variance(&cv_sums, &cv_cnts);
    (hse_up, cv)
}

/// Computes per-residue Mezei (2003) / `ESCOTT` $12.0\text{ \AA}$ $SE(3)$-invariant Circular
/// Variance (`CV_i` in `[0, 1]`, `INV-3D-ESCOTT-PATCH-CV-1`).
#[must_use]
pub fn compute_circular_variance(atoms: &[BackboneResidueAtoms]) -> Vec<f32> {
    compute_hse_and_circular_variance(atoms).1
}

struct SurfacePatchAccum {
    w_cons_sum: Vec<f64>,
    w_sum: Vec<f64>,
    surf_neighbors: Vec<u8>,
}

#[inline]
fn accumulate_surface_patch_pair(
    i: usize,
    j: usize,
    d_sq: f32,
    clamped_cons: &[f64],
    acc: &mut SurfacePatchAccum,
) {
    if d_sq > CONSERVED_PATCH_CUTOFF_SQ_A2 || d_sq <= 1e-8 || !d_sq.is_finite() {
        return;
    }
    let w = (-f64::from(d_sq) / 36.0).exp();
    acc.w_cons_sum[i] += w * clamped_cons[j];
    acc.w_sum[i] += w;
    acc.surf_neighbors[i] = acc.surf_neighbors[i].saturating_add(1);
    acc.w_cons_sum[j] += w * clamped_cons[i];
    acc.w_sum[j] += w;
    acc.surf_neighbors[j] = acc.surf_neighbors[j].saturating_add(1);
}

/// Computes $8.0\text{ \AA}$ surface-only 3D conserved patch scores (`PC_i`, Laine & Carbone 2015
/// `JET2`; Tekpinar et al. 2024 `ESCOTT`; `INV-3D-ESCOTT-PATCH-CV-1`) in a single
/// `CaBlockAabb`-pruned upper-triangle pass strictly over mapped exposed surface residues
/// (`hse_up[k] <= SURFACE_LIABILITY_HSE_UP_MAX` and finite `atom_conservation[k]`).
///
/// Buried hydrophobic cores (`hse_up > 12`) and unmapped / low-occupancy atoms (`f32::NAN`) are
/// excluded as both sources and targets, preventing core conservation bleed and sparse-loop
/// zero-dilution. Isolated surface atoms (`surface_neighbors == 0`) fail closed to `0.0`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Weighted conservation ratio in [0.0, 1.0] fits cleanly in IEEE-754 f32"
)]
pub fn compute_conserved_surface_patch_scores(
    atoms: &[BackboneResidueAtoms],
    hse_up: &[u8],
    atom_conservation: &[f32],
) -> Vec<SurfacePatchScore> {
    let total = atoms.len();
    let n = total.min(hse_up.len()).min(atom_conservation.len());
    if total == 0 {
        return Vec::new();
    }
    let mut out = vec![SurfacePatchScore::ZERO; total];
    if n < 2 {
        return out;
    }

    let mut is_surf_mapped = vec![false; n];
    let mut clamped_cons = vec![0.0_f64; n];
    let mut acc = SurfacePatchAccum {
        w_cons_sum: vec![0.0_f64; n],
        w_sum: vec![0.0_f64; n],
        surf_neighbors: vec![0u8; n],
    };
    let mut surf_count = 0usize;
    for i in 0..n {
        let c_raw = atom_conservation[i];
        if hse_up[i] <= SURFACE_LIABILITY_HSE_UP_MAX
            && c_raw.is_finite()
            && is_finite_xyz(atoms[i].ca)
        {
            let c = f64::from(c_raw.clamp(0.0, 1.0));
            is_surf_mapped[i] = true;
            clamped_cons[i] = c;
            acc.w_cons_sum[i] = c;
            acc.w_sum[i] = 1.0;
            surf_count += 1;
        }
    }
    if surf_count < 2 {
        return out;
    }

    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            if !is_surf_mapped[i] {
                continue;
            }
            let ca_i = atoms[i].ca;
            for j in (i + 1)..n {
                if is_surf_mapped[j] {
                    let d_sq = dist_sq(ca_i, atoms[j].ca);
                    accumulate_surface_patch_pair(i, j, d_sq, &clamped_cons, &mut acc);
                }
            }
        }
    } else {
        let blocks = CaBlockAabb::from_points_with(&atoms[..n], |a| a.ca);
        for i in 0..n {
            if !is_surf_mapped[i] {
                continue;
            }
            let ca_i = atoms[i].ca;
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for (b, blk) in blocks.iter().enumerate().skip(start_blk) {
                if blk.min_dist_sq_to_point(ca_i) > CONSERVED_PATCH_CUTOFF_SQ_A2 {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
                for j in j_start..j_end {
                    if is_surf_mapped[j] {
                        let d_sq = dist_sq(ca_i, atoms[j].ca);
                        accumulate_surface_patch_pair(i, j, d_sq, &clamped_cons, &mut acc);
                    }
                }
            }
        }
    }

    for i in 0..n {
        if is_surf_mapped[i] && acc.surf_neighbors[i] > 0 && acc.w_sum[i] > 0.0 {
            out[i] = SurfacePatchScore {
                patch_conservation: (acc.w_cons_sum[i] / acc.w_sum[i]).clamp(0.0, 1.0) as f32,
                surface_neighbors: acc.surf_neighbors[i],
            };
        }
    }
    out
}

/// Overlays $8.0\text{ \AA}$ surface-only conserved patch scores (`PC_i`) onto an already-built
/// per-atom [`SiteFusionReliability`] track (reusing its cached `hse_up` without repeating Pass 1
/// or DSSP; `INV-3D-ESCOTT-PATCH-CV-1`).
pub fn overlay_conserved_surface_patch_onto_reliability(
    atoms: &[BackboneResidueAtoms],
    atom_conservation: &[f32],
    rel: &mut [SiteFusionReliability],
) {
    let n = atoms.len().min(atom_conservation.len()).min(rel.len());
    if n < 2 {
        return;
    }
    let hse_up: Vec<u8> = rel[..n].iter().map(|s| s.hse_up).collect();
    let patch_scores =
        compute_conserved_surface_patch_scores(&atoms[..n], &hse_up, &atom_conservation[..n]);
    for (slot, score) in rel[..n].iter_mut().zip(patch_scores) {
        slot.patch_conservation = if score.surface_neighbors >= 1 {
            OptionalUnitQ8::from_unit_f32(score.patch_conservation)
        } else {
            OptionalUnitQ8::NONE
        };
    }
}

/// Protects exposed surface residues belonging to genuine multi-residue ($\ge 3$-residue) $8.0\text{ \AA}$
/// conserved 3D functional/binding surface patches (`PC_i >= 0.82`) inside `priors` (`is_protected_site = true`)
/// strictly on deep clades (`clade_neff >= 20.0`, `sampled_rows >= 5`), guarding `PROSS` and `SERp`
/// against mutating unmodeled protein–protein or ligand interfaces on monomeric crystals
/// (`INV-3D-ESCOTT-PATCH-CV-1`).
///
/// Enforces the Uniform Outer Occupancy Gate (`prior.has_msa_coverage && prior.occupancy >= 0.50`)
/// before selecting `prior.t_jet` vs. normalized Shannon conservation, returning the number of
/// newly protected residues.
pub fn mark_conserved_surface_patch_protected_priors(
    atoms: &[BackboneResidueAtoms],
    hotspots: &[ResidueSpatialHotspot],
    priors: &mut [ResidueEvolutionaryPrior],
    clade_neff: f32,
    sampled_rows: u16,
) -> usize {
    if !clade_neff.is_finite()
        || clade_neff < CONSERVED_SURFACE_PATCH_RESCUE_MIN_NEFF
        || sampled_rows < 5
    {
        return 0;
    }
    let n = atoms.len().min(hotspots.len()).min(priors.len());
    if n < 3 {
        return 0;
    }
    let mut hse_up = Vec::with_capacity(n);
    let mut atom_cons = Vec::with_capacity(n);
    for i in 0..n {
        hse_up.push(hotspots[i].hse_up);
        let prior = &priors[i];
        let cons = if !prior.has_msa_coverage
            || !prior.occupancy.is_finite()
            || prior.occupancy < CONSERVED_SURFACE_PATCH_MIN_OCC
        {
            f32::NAN
        } else if let Some(t_jet) = prior.t_jet.get() {
            t_jet
        } else if prior.shannon_entropy_bits.is_finite() {
            (1.0 - prior.shannon_entropy_bits / LOG2_20_BITS).clamp(0.0, 1.0)
        } else {
            f32::NAN
        };
        atom_cons.push(cons);
    }

    let scores = compute_conserved_surface_patch_scores(&atoms[..n], &hse_up, &atom_cons);
    let mut newly_protected = 0usize;
    for i in 0..n {
        if hotspots[i].hse_up <= SURFACE_LIABILITY_HSE_UP_MAX
            && scores[i].surface_neighbors >= CONSERVED_SURFACE_PATCH_MIN_NEIGHBORS
            && scores[i].patch_conservation >= CONSERVED_SURFACE_PATCH_PROTECTION_THRESHOLD
            && !priors[i].is_protected_site
        {
            priors[i].is_protected_site = true;
            newly_protected += 1;
        }
    }
    newly_protected
}

/// Canonical `PV3DASM2` Biological Assembly 1 inter-chain oligomeric interface cutoff (`8.0 Å`
/// $C_\alpha - C_\alpha$ or $C_\beta - C_\beta$; `INV-MPNN-SITE-GATE-MULTINOISE-1`).
pub const OLIGOMER_INTERFACE_CONTACT_CUTOFF_A: f32 = 8.0;

#[inline]
fn resolve_interface_cb(atom: &BackboneResidueAtoms) -> [f32; 3] {
    if is_finite_xyz(atom.cb) {
        atom.cb
    } else {
        crate::mpnn::dauparas_virtual_cb(atom)
    }
}

/// Marks every residue `i` in `self_atoms` that forms at least one inter-chain contact
/// (`d(Ca_i, Ca_j) <= cutoff_a` OR `d(Cb_i, Cb_j) <= cutoff_a`) with `partner_atoms` into
/// `mask_out`, returning `true` iff any contact is detected (`INV-MPNN-SITE-GATE-MULTINOISE-1`).
///
/// Uses **dual `CaBlockAabb`s** (one over partner `Ca`, one over partner resolved `Cb`, each
/// pruned with a `1e-5` FMA safety margin) so valid $d(C_\beta, C_\beta) \le 8.0\text{ \AA}$
/// contacts with $d(C_\alpha, C_\alpha) \in (8.0, 12.0]\text{ \AA}$ are never falsely pruned
/// while retaining $O(L)$ expected-time complexity. Non-finite coordinates fail closed.
pub fn mark_interchain_interface_contacts(
    self_atoms: &[BackboneResidueAtoms],
    partner_atoms: &[BackboneResidueAtoms],
    cutoff_a: f32,
    mask_out: &mut [bool],
) -> bool {
    let n_self = self_atoms.len().min(mask_out.len());
    let n_partner = partner_atoms.len();
    if n_self == 0 || n_partner == 0 || !cutoff_a.is_finite() || cutoff_a <= 0.0 {
        return false;
    }
    let cutoff_sq = cutoff_a * cutoff_a;
    let prune_sq = cutoff_sq.mul_add(1.0 + 1e-5, 1e-5);

    let partner_cb: Vec<[f32; 3]> = partner_atoms.iter().map(resolve_interface_cb).collect();
    let use_aabb = n_partner >= CA_BLOCK_MIN_CHAIN_LEN;
    let ca_blocks = use_aabb.then(|| CaBlockAabb::from_points_with(partner_atoms, |a| a.ca));
    let cb_blocks = use_aabb.then(|| CaBlockAabb::from_points_with(&partner_cb, |&p| p));

    let mut any_marked = false;
    for (i, self_atom) in self_atoms.iter().enumerate().take(n_self) {
        if mask_out[i] {
            any_marked = true;
            continue;
        }
        let s_ca = self_atom.ca;
        let s_cb = resolve_interface_cb(self_atom);
        let s_ca_ok = is_finite_xyz(s_ca);
        let s_cb_ok = is_finite_xyz(s_cb);
        if !s_ca_ok && !s_cb_ok {
            continue;
        }
        let mut hit = false;
        if let (Some(p_ca_blks), Some(p_cb_blks)) = (ca_blocks.as_deref(), cb_blocks.as_deref()) {
            for (b_idx, (ca_blk, cb_blk)) in p_ca_blks.iter().zip(p_cb_blks).enumerate() {
                let ca_may_hit = s_ca_ok && ca_blk.min_dist_sq_to_point(s_ca) <= prune_sq;
                let cb_may_hit = s_cb_ok && cb_blk.min_dist_sq_to_point(s_cb) <= prune_sq;
                if !ca_may_hit && !cb_may_hit {
                    continue;
                }
                let j_lo = b_idx * CA_BLOCK_LEN;
                let j_hi = (j_lo + CA_BLOCK_LEN).min(n_partner);
                for j in j_lo..j_hi {
                    if (ca_may_hit && dist_sq(s_ca, partner_atoms[j].ca) <= cutoff_sq)
                        || (cb_may_hit && dist_sq(s_cb, partner_cb[j]) <= cutoff_sq)
                    {
                        hit = true;
                        break;
                    }
                }
                if hit {
                    break;
                }
            }
        } else {
            for j in 0..n_partner {
                if (s_ca_ok && dist_sq(s_ca, partner_atoms[j].ca) <= cutoff_sq)
                    || (s_cb_ok && dist_sq(s_cb, partner_cb[j]) <= cutoff_sq)
                {
                    hit = true;
                    break;
                }
            }
        }
        if hit {
            mask_out[i] = true;
            any_marked = true;
        }
    }
    any_marked
}

/// Computes exact per-residue minimum inter-chain backbone contact distance
/// $\min(d_{C_\alpha}, d_{C_\beta}) \le \text{cutoff\_a}$ in rounded tenths of Å (`u16`) into
/// `min_tenths_out` (`None` when $> \text{cutoff\_a}$), returning `true` iff any contact is found
/// (`INV-AUDIT-STAGE-SSOT-3`, `RM-171`).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Non-negative distance <= cutoff_a * 10 fits cleanly in u16"
)]
pub fn compute_interchain_interface_min_dist_tenths(
    self_atoms: &[BackboneResidueAtoms],
    partner_atoms: &[BackboneResidueAtoms],
    cutoff_a: f32,
    min_tenths_out: &mut [Option<u16>],
) -> bool {
    let n_self = self_atoms.len().min(min_tenths_out.len());
    let n_partner = partner_atoms.len();
    if n_self == 0 || n_partner == 0 || !cutoff_a.is_finite() || cutoff_a <= 0.0 {
        return false;
    }
    let cutoff_sq = cutoff_a * cutoff_a;
    let prune_sq = cutoff_sq.mul_add(1.0 + 1e-5, 1e-5);

    let partner_cb: Vec<[f32; 3]> = partner_atoms.iter().map(resolve_interface_cb).collect();
    let use_aabb = n_partner >= CA_BLOCK_MIN_CHAIN_LEN;
    let ca_blocks = use_aabb.then(|| CaBlockAabb::from_points_with(partner_atoms, |a| a.ca));
    let cb_blocks = use_aabb.then(|| CaBlockAabb::from_points_with(&partner_cb, |&p| p));

    let mut any_hit = false;
    for (i, self_atom) in self_atoms.iter().enumerate().take(n_self) {
        let s_ca = self_atom.ca;
        let s_cb = resolve_interface_cb(self_atom);
        let s_ca_ok = is_finite_xyz(s_ca);
        let s_cb_ok = is_finite_xyz(s_cb);
        if !s_ca_ok && !s_cb_ok {
            continue;
        }
        let mut best_sq = f32::INFINITY;
        if let (Some(p_ca_blks), Some(p_cb_blks)) = (ca_blocks.as_deref(), cb_blocks.as_deref()) {
            for (b_idx, (ca_blk, cb_blk)) in p_ca_blks.iter().zip(p_cb_blks).enumerate() {
                let ca_may_hit = s_ca_ok && ca_blk.min_dist_sq_to_point(s_ca) <= prune_sq;
                let cb_may_hit = s_cb_ok && cb_blk.min_dist_sq_to_point(s_cb) <= prune_sq;
                if !ca_may_hit && !cb_may_hit {
                    continue;
                }
                let j_lo = b_idx * CA_BLOCK_LEN;
                let j_hi = (j_lo + CA_BLOCK_LEN).min(n_partner);
                for j in j_lo..j_hi {
                    if ca_may_hit {
                        let d2 = dist_sq(s_ca, partner_atoms[j].ca);
                        if d2 <= cutoff_sq && d2 < best_sq {
                            best_sq = d2;
                        }
                    }
                    if cb_may_hit {
                        let d2 = dist_sq(s_cb, partner_cb[j]);
                        if d2 <= cutoff_sq && d2 < best_sq {
                            best_sq = d2;
                        }
                    }
                }
            }
        } else {
            for j in 0..n_partner {
                if s_ca_ok {
                    let d2 = dist_sq(s_ca, partner_atoms[j].ca);
                    if d2 <= cutoff_sq && d2 < best_sq {
                        best_sq = d2;
                    }
                }
                if s_cb_ok {
                    let d2 = dist_sq(s_cb, partner_cb[j]);
                    if d2 <= cutoff_sq && d2 < best_sq {
                        best_sq = d2;
                    }
                }
            }
        }
        if best_sq <= cutoff_sq {
            let tenths = (best_sq.sqrt() * 10.0)
                .round()
                .clamp(0.0, f32::from(u16::MAX)) as u16;
            min_tenths_out[i] = Some(tenths);
            any_hit = true;
        }
    }
    any_hit
}

/// Overlays a per-atom `PV3DASM2` Biological Assembly 1 oligomeric interface boolean mask onto an existing
/// [`SiteFusionReliability`] slice via idempotent lattice join (`with_oligomer_interface`),
/// preserving any transmembrane $\alpha$-helix provenance (`INV-MPNN-SITE-GATE-MULTINOISE-1`).
pub fn overlay_oligomeric_interface_onto_reliability(
    interface_mask: &[bool],
    reliability: &mut [SiteFusionReliability],
) {
    for (slot, &is_iface) in reliability.iter_mut().zip(interface_mask) {
        if is_iface {
            slot.membrane = slot.membrane.with_oligomer_interface();
        }
    }
}

/// Builds the canonical per-atom [`SiteFusionReliability`] track (`6 B/atom`, aligned 1:1 with
/// `inp.atoms`) from fused `10.0 Å` `HSE-up` + `12.0 Å` Circular Variance (`CV_i`), optional
/// `8.0 Å` surface-only conserved patch (`PC_i`), modality-pure [`PerResidue3dQuality`] +
/// experimental `> 5 aa` Kabsch–Sander DSSP long-coil fallback, and optional transmembrane helix
/// mask (`INV-DMS-ADAPTIVE-MSA-MPNN-1`, `INV-3D-ESCOTT-PATCH-CV-1`).
#[must_use]
pub fn build_site_fusion_reliability_track(
    inp: &SiteFusionTrackInput<'_>,
) -> Vec<SiteFusionReliability> {
    let n = inp.atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let (hse_up, circular_variance) = compute_hse_and_circular_variance(inp.atoms);
    let patch_scores = inp
        .atom_conservation
        .map(|cons| compute_conserved_surface_patch_scores(inp.atoms, &hse_up, cons));
    let exp_z = match inp.quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let exp_coil_lens = match inp.quality {
        PerResidue3dQuality::PredictedPlddt(_) => None,
        PerResidue3dQuality::ExperimentalHalfBFactor(_) | PerResidue3dQuality::Unannotated => Some(
            compute_dssp_coil_run_lengths_with_gaps(inp.atoms, inp.residues, inp.gap_runs),
        ),
    };

    (0..n)
        .map(|idx| {
            let coil_len = exp_coil_lens
                .as_deref()
                .and_then(|lens| lens.get(idx).copied())
                .unwrap_or(0);
            let confidence = match inp.quality {
                PerResidue3dQuality::PredictedPlddt(ps) => {
                    let raw_q = ps.get(idx).copied().unwrap_or(u8::MAX);
                    SiteStructuralConfidence::PredictedPlddt(raw_q)
                }
                PerResidue3dQuality::ExperimentalHalfBFactor(_) => {
                    if inp
                        .quality
                        .is_mobile_or_disordered_at(exp_z.as_deref(), idx)
                    {
                        SiteStructuralConfidence::ExperimentalMobile
                    } else if coil_len > u16::from(ADAPTIVE_FUSION_LONG_COIL_MIN_LEN) {
                        SiteStructuralConfidence::ExperimentalLongCoil(
                            u8::try_from(coil_len).unwrap_or(u8::MAX),
                        )
                    } else {
                        SiteStructuralConfidence::ExperimentalOrdered
                    }
                }
                PerResidue3dQuality::Unannotated => {
                    if coil_len > u16::from(ADAPTIVE_FUSION_LONG_COIL_MIN_LEN) {
                        SiteStructuralConfidence::ExperimentalLongCoil(
                            u8::try_from(coil_len).unwrap_or(u8::MAX),
                        )
                    } else {
                        SiteStructuralConfidence::ExperimentalOrdered
                    }
                }
            };
            let membrane = if is_mask_set(inp.tm_atom_mask, idx) {
                SiteMembraneContext::TRANSMEMBRANE_HELIX
            } else {
                SiteMembraneContext::SOLUBLE
            };
            let patch_conservation = patch_scores
                .as_deref()
                .and_then(|scores| scores.get(idx).copied())
                .filter(|s| s.surface_neighbors >= 1)
                .map_or(OptionalUnitQ8::NONE, |s| {
                    OptionalUnitQ8::from_unit_f32(s.patch_conservation)
                });
            SiteFusionReliability {
                hse_up: hse_up[idx],
                confidence,
                membrane,
                circular_variance: OptionalUnitQ8::from_unit_f32(circular_variance[idx]),
                patch_conservation,
            }
        })
        .collect()
}
