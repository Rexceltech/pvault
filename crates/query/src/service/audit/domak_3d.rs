//! Contiguous-Plateau Modality-Aware DOMAK 3D Multi-Globule Segmentation
//! (`Siddiqui & Barton, Protein Sci. 1995`, `RM-116` Wave 6).
//!
//! Segments unannotated multi-domain constructs (`.pdom < 2` domains) into non-overlapping
//! 1-based construct domain spans (`Pos1<Construct>`) using `CaBlockAabb`-accelerated $8.0\text{ \AA}$
//! $C_\alpha$ contact prefix sums over `PerResidue3dQuality::is_globular_structured_at` atoms
//! mapped via [`AtomConstructProjection`].

use super::super::discovery::PrecomputedCluster3d;
use super::projection::AtomConstructProjection;
use pvault_3d::nerf::{BackboneResidueAtoms, dist_sq};
use pvault_3d::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use pvault_3d::{
    PerResidue3dQuality, compute_experimental_bfactor_z_scores, is_helical_or_sheet_core_with_gaps,
};
use pvault_core::types::{ConstructPos1, canonicalize_polymer_gap_runs};

const MIN_DOMAK_MAPPED_ATOMS: usize = 220;
const MIN_DOMAK_GLOBULE_ATOMS: usize = 80;
const DOMAK_CA_CUTOFF_A: f32 = 8.0;
const DOMAK_MIN_SEQ_SEP: usize = 5;
const DOMAK_MAX_INTER_CONTACTS: u32 = 8;
const DOMAK_MIN_SPLIT_SCORE: f64 = 25.0;
const DOMAK_NEAR_PEAK_FRAC: f64 = 0.98;
const DOMAK_CORE_MIN_COORD_8A: u16 = 6;
const MIN_LINKER_CONNECTOR_AA: u16 = 4;
const MAX_LINKER_CONNECTOR_AA: u16 = 60;

#[derive(Copy, Clone)]
struct MappedGlobularAtom {
    ca: [f32; 3],
    construct_pos1: ConstructPos1,
    is_ss_core_candidate: bool,
}

#[derive(Copy, Clone)]
struct CandidateDomakCut {
    cut_idx: usize,
    peak_score: f64,
}

/// Segments a construct into $\ge 2$ ordered 1-based domain spans (`[start_1based, end_1based]`)
/// via contiguous-plateau DOMAK $C_\alpha$ contact profiling when `.pdom` annotations are absent.
/// Returns `Vec::new()` (abstaining cleanly) whenever `< 2` domains qualify.
#[must_use]
pub(super) fn segment_construct_domains_domak_3d(
    p3d_ctx: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    construct_len: usize,
) -> Vec<[u16; 2]> {
    let mapped = collect_mapped_globular_atoms(p3d_ctx, proj, construct_len);
    let n = mapped.len();
    if n < MIN_DOMAK_MAPPED_ATOMS {
        return Vec::new();
    }
    let (end_hist, start_hist, coord_8a, total_contacts) =
        compute_domak_contact_histograms(&mapped);
    if total_contacts == 0 {
        return Vec::new();
    }
    let cuts = select_non_overlapping_domak_cuts(n, &end_hist, &start_hist, total_contacts);
    if cuts.is_empty() {
        return Vec::new();
    }
    project_domak_cuts_to_construct_domains(&mapped, &coord_8a, &cuts, construct_len)
}

fn collect_mapped_globular_atoms(
    p3d_ctx: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    construct_len: usize,
) -> Vec<MappedGlobularAtom> {
    let atoms: &[BackboneResidueAtoms] = &p3d_ctx.atoms0;
    let n_atoms = atoms.len();
    if n_atoms < MIN_DOMAK_MAPPED_ATOMS || construct_len < MIN_DOMAK_MAPPED_ATOMS {
        return Vec::new();
    }
    let quality = p3d_ctx.quality_track();
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, n_atoms))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let canon_gaps =
        canonicalize_polymer_gap_runs(&p3d_ctx.resolved_3d.ensemble.state0.gap_runs, n_atoms);
    let gaps = canon_gaps.as_ref();

    let mut out = Vec::with_capacity(n_atoms);
    let mut prev_c1 = 0u16;
    for (a_idx, atom) in atoms.iter().enumerate() {
        if !atom.ca.iter().all(|c| c.is_finite())
            || !quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
        {
            continue;
        }
        let Some(c0) = proj.atom_to_construct.get(a_idx).copied().flatten() else {
            continue;
        };
        if c0 >= construct_len {
            continue;
        }
        let Some(c1) = u16::try_from(c0 + 1).ok().and_then(ConstructPos1::new) else {
            continue;
        };
        if c1.get() <= prev_c1 {
            continue;
        }
        prev_c1 = c1.get();
        let is_ss_core_candidate = is_helical_or_sheet_core_with_gaps(atoms, a_idx, gaps);
        out.push(MappedGlobularAtom {
            ca: atom.ca,
            construct_pos1: c1,
            is_ss_core_candidate,
        });
    }
    out
}

fn compute_domak_contact_histograms(
    mapped: &[MappedGlobularAtom],
) -> (Vec<u32>, Vec<u32>, Vec<u16>, u32) {
    let n = mapped.len();
    let mut end_hist = vec![0u32; n];
    let mut start_hist = vec![0u32; n];
    let mut coord_8a = vec![0u16; n];
    let mut total_contacts = 0u32;
    let cutoff_sq = DOMAK_CA_CUTOFF_A * DOMAK_CA_CUTOFF_A;

    if n < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..n {
            let ca_i = mapped[i].ca;
            for j in (i + 1)..n {
                if dist_sq(ca_i, mapped[j].ca) <= cutoff_sq {
                    coord_8a[i] = coord_8a[i].saturating_add(1);
                    coord_8a[j] = coord_8a[j].saturating_add(1);
                    if j - i >= DOMAK_MIN_SEQ_SEP {
                        start_hist[i] += 1;
                        end_hist[j] += 1;
                        total_contacts += 1;
                    }
                }
            }
        }
        return (end_hist, start_hist, coord_8a, total_contacts);
    }

    let ca_blocks = CaBlockAabb::from_points_with(mapped, |m| m.ca);
    for i in 0..n {
        let ca_i = mapped[i].ca;
        let start_blk = (i + 1) / CA_BLOCK_LEN;
        for (b, blk) in ca_blocks.iter().enumerate().skip(start_blk) {
            if blk.min_dist_sq_to_point(ca_i) > cutoff_sq {
                continue;
            }
            let j_start = (b * CA_BLOCK_LEN).max(i + 1);
            let j_end = ((b + 1) * CA_BLOCK_LEN).min(n);
            for j in j_start..j_end {
                if dist_sq(ca_i, mapped[j].ca) <= cutoff_sq {
                    coord_8a[i] = coord_8a[i].saturating_add(1);
                    coord_8a[j] = coord_8a[j].saturating_add(1);
                    if j - i >= DOMAK_MIN_SEQ_SEP {
                        start_hist[i] += 1;
                        end_hist[j] += 1;
                        total_contacts += 1;
                    }
                }
            }
        }
    }
    (end_hist, start_hist, coord_8a, total_contacts)
}

fn select_non_overlapping_domak_cuts(
    n: usize,
    end_hist: &[u32],
    start_hist: &[u32],
    total_contacts: u32,
) -> Vec<usize> {
    if n < 2 * MIN_DOMAK_GLOBULE_ATOMS {
        return Vec::new();
    }
    let mut prefix_aa = vec![0u32; n + 1];
    for idx in 0..n {
        prefix_aa[idx + 1] = prefix_aa[idx] + end_hist[idx];
    }
    let mut suffix_bb = vec![0u32; n + 1];
    for idx in (0..n).rev() {
        suffix_bb[idx] = suffix_bb[idx + 1] + start_hist[idx];
    }

    let k_lo = MIN_DOMAK_GLOBULE_ATOMS;
    let k_hi = n - MIN_DOMAK_GLOBULE_ATOMS;
    let mut scores = vec![0.0f64; n];
    let mut n_ab_vec = vec![u32::MAX; n];
    let mut valid = vec![false; n];
    for k in k_lo..=k_hi {
        let n_aa = prefix_aa[k];
        let n_bb = suffix_bb[k];
        let n_ab = total_contacts.saturating_sub(n_aa + n_bb);
        let eff_ab = f64::from(n_ab.max(1));
        let s_k = (f64::from(n_aa) * f64::from(n_bb)) / (eff_ab * eff_ab);
        scores[k] = s_k;
        n_ab_vec[k] = n_ab;
        valid[k] = n_ab <= DOMAK_MAX_INTER_CONTACTS && s_k >= DOMAK_MIN_SPLIT_SCORE;
    }

    let mut interval_peaks: Vec<CandidateDomakCut> = Vec::new();
    let mut cursor = k_lo;
    while cursor <= k_hi {
        if !valid[cursor] {
            cursor += 1;
            continue;
        }
        let run_start = cursor;
        while cursor <= k_hi && valid[cursor] {
            cursor += 1;
        }
        let run_end = cursor - 1;
        if let Some(cand) = select_contiguous_run_cut(run_start, run_end, &scores, &n_ab_vec) {
            interval_peaks.push(cand);
        }
    }

    interval_peaks.sort_by(|a, b| {
        b.peak_score
            .total_cmp(&a.peak_score)
            .then_with(|| a.cut_idx.cmp(&b.cut_idx))
    });

    let mut accepted: Vec<usize> = Vec::new();
    for cand in interval_peaks {
        if accepted
            .iter()
            .all(|&prev| prev.abs_diff(cand.cut_idx) >= MIN_DOMAK_GLOBULE_ATOMS)
        {
            accepted.push(cand.cut_idx);
        }
    }
    accepted.sort_unstable();
    accepted
}

fn select_contiguous_run_cut(
    run_start: usize,
    run_end: usize,
    scores: &[f64],
    n_ab_vec: &[u32],
) -> Option<CandidateDomakCut> {
    let max_s = scores[run_start..=run_end]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_s.is_finite() {
        return None;
    }
    let near_peak_floor = DOMAK_NEAR_PEAK_FRAC * max_s;
    let min_ab = (run_start..=run_end)
        .filter(|&k| scores[k] >= near_peak_floor)
        .map(|k| n_ab_vec[k])
        .min()?;

    let mut best_subrun: Option<(f64, usize, usize, usize)> = None;
    let mut k = run_start;
    while k <= run_end {
        let in_p_min = scores[k] >= near_peak_floor && n_ab_vec[k] == min_ab;
        if !in_p_min {
            k += 1;
            continue;
        }
        let a = k;
        let mut sub_max_s = scores[k];
        while k <= run_end && scores[k] >= near_peak_floor && n_ab_vec[k] == min_ab {
            sub_max_s = sub_max_s.max(scores[k]);
            k += 1;
        }
        let b = k - 1;
        let width = b - a + 1;
        let replace = match best_subrun {
            None => true,
            Some((prev_s, prev_w, prev_a, _)) => sub_max_s
                .total_cmp(&prev_s)
                .then_with(|| width.cmp(&prev_w))
                .then_with(|| prev_a.cmp(&a))
                .is_gt(),
        };
        if replace {
            best_subrun = Some((sub_max_s, width, a, b));
        }
    }
    let (_, _, a_r, b_r) = best_subrun?;
    let cut_idx = usize::midpoint(a_r, b_r);
    Some(CandidateDomakCut {
        cut_idx,
        peak_score: max_s,
    })
}

fn project_domak_cuts_to_construct_domains(
    mapped: &[MappedGlobularAtom],
    coord_8a: &[u16],
    cuts: &[usize],
    construct_len: usize,
) -> Vec<[u16; 2]> {
    let n = mapped.len();
    let Ok(max_c1) = u16::try_from(construct_len) else {
        return Vec::new();
    };
    let is_core_anchor: Vec<bool> = (0..n)
        .map(|idx| mapped[idx].is_ss_core_candidate && coord_8a[idx] >= DOMAK_CORE_MIN_COORD_8A)
        .collect();

    // Resolve valid projected connector boundaries `(left_domain_end_1b, right_domain_start_1b)` per cut.
    let mut valid_boundaries: Vec<(u16, u16)> = Vec::with_capacity(cuts.len());
    for (cut_pos, &k_star) in cuts.iter().enumerate() {
        let seg_lo = if cut_pos == 0 { 0 } else { cuts[cut_pos - 1] };
        let seg_hi = cuts.get(cut_pos + 1).copied().unwrap_or(n);
        if k_star <= seg_lo || k_star >= seg_hi {
            continue;
        }
        let left_m = (seg_lo..k_star)
            .rev()
            .find(|&m| is_core_anchor[m])
            .unwrap_or(k_star - 1);
        let right_m = (k_star..seg_hi)
            .find(|&m| is_core_anchor[m])
            .unwrap_or(k_star);

        let mut left_end_1b = mapped[left_m].construct_pos1.get();
        let mut right_start_1b = mapped[right_m].construct_pos1.get();
        if right_start_1b <= left_end_1b {
            continue;
        }
        let conn_len = right_start_1b - left_end_1b - 1;
        if conn_len > MAX_LINKER_CONNECTOR_AA {
            continue;
        }
        if conn_len < MIN_LINKER_CONNECTOR_AA {
            let deficit = MIN_LINKER_CONNECTOR_AA - conn_len;
            let trim_left = deficit / 2;
            let trim_right = deficit - trim_left;
            left_end_1b = left_end_1b.saturating_sub(trim_left);
            right_start_1b = right_start_1b.saturating_add(trim_right);
        }
        if left_end_1b >= 1 && right_start_1b <= max_c1 && left_end_1b < right_start_1b {
            valid_boundaries.push((left_end_1b, right_start_1b));
        }
    }

    if valid_boundaries.is_empty() {
        return Vec::new();
    }

    let first_c1 = mapped.first().map_or(1, |m| m.construct_pos1.get());
    let last_c1 = mapped.last().map_or(max_c1, |m| m.construct_pos1.get());
    let mut domains: Vec<[u16; 2]> = Vec::with_capacity(valid_boundaries.len() + 1);
    let mut cur_start = first_c1;
    for &(left_end, right_start) in &valid_boundaries {
        if left_end < cur_start {
            return Vec::new();
        }
        domains.push([cur_start, left_end]);
        cur_start = right_start;
    }
    if last_c1 >= cur_start {
        domains.push([cur_start, last_c1]);
    }
    if domains.len() < 2 {
        Vec::new()
    } else {
        domains
    }
}
