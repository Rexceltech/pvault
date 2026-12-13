//! `SAP-8Å` Backbone `HSE-up` Hydrophobic-Exposure Proxy (inspired by Chennamsetty et al., 2009
//! *PNAS* 106:11937 and Black & Mould, 1991) for 3D ribbon coloring, opt-in `PROSS` / `SERp`
//! surface rescue, and Quaternary 3D Interface Masking.
//!
//! **Approximation Note**: Unlike Chennamsetty et al. (2009)'s all-atom sidechain SASA formulation
//! (evaluated over `R = 5 Å` or `10 Å`), `.p3d` torsion frames store backbone + $C_\beta$ atoms, so
//! this module computes a residue-level backbone proxy summing `max(0, 1 - HSE_up / 14.0) * h_BM`
//! over an `8.0 Å` $C_\alpha$ neighborhood. Numeric thresholds below are calibrated on this proxy
//! scale rather than Chennamsetty/Lauer all-atom SAP units.

use super::cys_metal::audit_3d_cysteines;
use super::dto::{CysRedoxState, HseSapInput, SURFACE_LIABILITY_HSE_UP_MAX};
use super::exposure::{
    ResidueHseFrame, accumulate_hse_and_coord_8a_unmapped, build_hse_frames,
    is_peptide_window_contiguous,
};
use super::is_mask_set;
use crate::nerf::{BackboneResidueAtoms, dot, sub};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};
use pvault_core::BLACK_MOULD_SHIFTED_HYDROPHOBICITY;

/// Locally calibrated extreme `SAP-8Å` (`HSE-up` backbone-proxy) hydrophobic patch warning
/// threshold (`1.65`) for folded globular soluble chains (`INV-T1-2`).
///
/// Note: Calibrated specifically on the `8.0 Å` $C_\alpha$ / `HSE-up` backbone-proxy scale
/// (distinct from Chennamsetty et al. 2009 / Lauer et al. 2012 all-atom SASA SAP, whose per-residue
/// scores are typically `< 0.5`).
pub const EXTREME_SAP_8A_WARNING_THRESHOLD: f32 = 1.65;

/// Maximum bilateral contiguous stem walk (`<= 10` peptide-bonded residues in each direction,
/// covering canonical $\beta$-hairpins and antibody CDR-H3 loops up to ~19 residues) verifying
/// that a protruding loop/hairpin/CDR tip (`5 <= coord_10a < 10`) is anchored on BOTH N- and
/// C-terminal stems into a `GlobularPacked` (`coord_10a >= 10`) fold (`INV-LANE1-PROSS-SAP-4`).
const LOOP_TIP_BILATERAL_STEM_WINDOW: usize = 10;
/// Minimum `coord_10a` (`up + down`) required for a protruding loop tip to be considered
/// structured enough for `SapGlobularStatus::AnchoredLoopTip`.
const LOOP_TIP_MIN_COORD_10A: u8 = 5;
/// Exact conservative Euclidean triangle-inequality AABB padding (`11.2 Å >= 8.0 + 2 * 1.54 Å`,
/// Engh & Huber 1991 max `R(CA-CB) = 1.54 Å` + crystal dispersion margin) ensuring no opposing
/// inter-chain pair with `d_cb <= 8.0 Å` is falsely pruned (`INV-LANE1-PROSS-SAP-4`).
const INTERCHAIN_CA_AABB_PAD_A: f32 = 11.2;

/// Closed 1-byte globular anchoring classification governing `SAP-8Å` eligibility
/// (`INV-LANE1-PROSS-SAP-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SapGlobularStatus {
    /// Excluded by dipole/topology/interface mask, quality floor, or unanchored terminal tail/stub.
    Excluded = 0,
    /// Standard globular fold packing (`coord_10a >= 10`).
    GlobularPacked = 1,
    /// Protruding structured loop/hairpin/CDR tip (`5 <= coord_10a < 10`) continuously anchored on
    /// BOTH N- and C-terminal peptide stems into a `GlobularPacked` core (`<= 10` residues/side).
    AnchoredLoopTip = 2,
}

const _: () = assert!(core::mem::size_of::<SapGlobularStatus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SapGlobularStatus>>() == 1);

impl SapGlobularStatus {
    #[inline]
    #[must_use]
    pub const fn is_eligible(self) -> bool {
        !matches!(self, Self::Excluded)
    }
}

pub(super) struct SapSurfaceOutcome {
    pub(super) sap_scores: Vec<f32>,
    pub(super) sap_globular_flags: Vec<bool>,
    pub(super) folded_surface_residues_count: u16,
    pub(super) protected_interface_residues_count: u16,
}

/// Untruncated per-residue 3D `SAP-8Å`, `HSE-up`, globular-surface flags, and cysteine redox
/// state profile for downstream surface-hydrophobicity and cysteine evaluations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SurfaceSapProfile {
    pub sap_scores: Vec<f32>,
    pub hse_up: Vec<u8>,
    pub cys_states: Vec<Option<CysRedoxState>>,
    pub sap_globular_flags: Vec<bool>,
}

/// Evaluates the untruncated per-residue `SAP-8Å`, `HSE-up`, cysteine redox state, and globular
/// surface flags via [`compute_sap_surface_only`] (zero Debye-Hückel / `PROPKA-lite`).
#[must_use]
pub fn compute_surface_sap_profile(input: &HseSapInput<'_>) -> SurfaceSapProfile {
    let n = input.atoms.len();
    if n == 0 {
        return SurfaceSapProfile::default();
    }
    let canon_gaps = pvault_core::types::canonicalize_polymer_gap_runs(input.polymer_gap_runs, n);
    let canon_input = HseSapInput {
        polymer_gap_runs: &canon_gaps,
        ..*input
    };
    let mut frames = build_hse_frames(canon_input.atoms);
    accumulate_hse_and_coord_8a_unmapped(&mut frames);
    let cys_audit = audit_3d_cysteines(&canon_input, &frames);
    let has_metal_cys = cys_audit.metal_coordinated_cysteines_count > 0;
    let sap = compute_sap_surface_only(
        &canon_input,
        &frames,
        &cys_audit.per_residue_state,
        has_metal_cys,
    );
    SurfaceSapProfile {
        sap_scores: sap.sap_scores,
        hse_up: frames.iter().map(|f| f.up).collect(),
        cys_states: cys_audit.per_residue_state,
        sap_globular_flags: sap.sap_globular_flags,
    }
}

#[inline]
pub(super) fn exposed_hydro_for_residue(aa_idx: usize, hse_up: u8) -> f32 {
    if aa_idx >= 20 {
        return 0.0;
    }
    let exposure = (1.0 - f32::from(hse_up) / 14.0).max(0.0);
    exposure * BLACK_MOULD_SHIFTED_HYDROPHOBICITY[aa_idx]
}

fn clear_masked_sap_scores(
    sap: &mut [f32],
    frames: &[ResidueHseFrame],
    sap_globular_flags: &[bool],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) {
    for (i, s) in sap.iter_mut().enumerate() {
        if !sap_globular_flags.get(i).copied().unwrap_or(false)
            || frames[i].up >= 14
            || (has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated))
        {
            *s = 0.0;
        }
    }
}

fn is_bilaterally_stem_anchored(
    input: &HseSapInput<'_>,
    globular_packed: &[bool],
    idx: usize,
) -> bool {
    let len = globular_packed.len();
    let mut n_anchored = false;
    let n_min = idx.saturating_sub(LOOP_TIP_BILATERAL_STEM_WINDOW);
    let mut k = idx;
    while k > n_min {
        if !is_peptide_window_contiguous(input.atoms, k - 1, k, input.polymer_gap_runs) {
            break;
        }
        k -= 1;
        if globular_packed[k] {
            n_anchored = true;
            break;
        }
    }
    if !n_anchored {
        return false;
    }
    let c_max = (idx + LOOP_TIP_BILATERAL_STEM_WINDOW).min(len.saturating_sub(1));
    let mut k = idx;
    while k < c_max {
        if !is_peptide_window_contiguous(input.atoms, k, k + 1, input.polymer_gap_runs) {
            break;
        }
        k += 1;
        if globular_packed[k] {
            return true;
        }
    }
    false
}

fn classify_sap_globular_statuses(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
    exp_z_scores: Option<&[f32]>,
    len: usize,
) -> Vec<SapGlobularStatus> {
    let mut statuses = vec![SapGlobularStatus::Excluded; len];
    let mut globular_packed = vec![false; len];
    let mut candidate_tips = Vec::new();
    let mut any_packed = false;

    for i in 0..len {
        let is_surface_excluded = input.is_surface_excluded_atom(i);
        let is_interface = is_mask_set(input.quaternary_interface_mask, i);
        if is_surface_excluded
            || is_interface
            || !input
                .quality_track
                .is_globular_structured_at(exp_z_scores, i)
        {
            continue;
        }
        let coord_10a = frames[i].up.saturating_add(frames[i].down);
        if coord_10a >= 10 {
            statuses[i] = SapGlobularStatus::GlobularPacked;
            globular_packed[i] = true;
            any_packed = true;
        } else if coord_10a >= LOOP_TIP_MIN_COORD_10A {
            candidate_tips.push(i);
        }
    }

    if !any_packed || candidate_tips.is_empty() {
        return statuses;
    }

    for &i in &candidate_tips {
        if is_bilaterally_stem_anchored(input, &globular_packed, i) {
            statuses[i] = SapGlobularStatus::AnchoredLoopTip;
        }
    }

    statuses
}

/// Fast SAP-8Å-only hot-path kernel invoked by `compute_spatial_conservation_hse_sap_in`,
/// `compute_workbench_spatial_profile`, and `compute_surface_sap_profile`.
pub(super) fn compute_sap_surface_only(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) -> SapSurfaceOutcome {
    let n = frames.len();
    let protected_interface_residues_count = input.quaternary_interface_mask.map_or(0u16, |m| {
        u16::try_from(
            m.iter()
                .take(n)
                .enumerate()
                .filter(|&(i, &b)| b && input.includes_atom(i))
                .count(),
        )
        .unwrap_or(u16::MAX)
    });
    let Some(seq) = input.residues.filter(|s| !s.is_empty() && n > 0) else {
        return SapSurfaceOutcome {
            sap_scores: vec![0.0f32; n],
            sap_globular_flags: vec![false; n],
            folded_surface_residues_count: 0,
            protected_interface_residues_count,
        };
    };
    let len = n.min(seq.len());
    let mut sap = vec![0.0f32; n];
    let mut exposed_hydro = vec![0.0f32; len];
    let mut sap_globular_flags = vec![false; n];
    let mut folded_surface_residues_count = 0u16;
    let exp_z_scores = input.quality_track.exp_bfactor_z_scores(len);

    let statuses = classify_sap_globular_statuses(input, frames, exp_z_scores.as_deref(), len);
    for i in 0..len {
        let is_metal_cys = has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated);
        let sap_globular = statuses[i].is_eligible();
        sap_globular_flags[i] = sap_globular;
        if sap_globular {
            if frames[i].up <= SURFACE_LIABILITY_HSE_UP_MAX {
                folded_surface_residues_count = folded_surface_residues_count.saturating_add(1);
            }
            if !is_metal_cys {
                exposed_hydro[i] = exposed_hydro_for_residue(seq[i].as_usize(), frames[i].up);
            }
        }
        sap[i] = exposed_hydro[i];
    }

    accumulate_sap_only_pairs(&frames[..len], &exposed_hydro, &mut sap[..len]);
    clear_masked_sap_scores(
        &mut sap[..len],
        &frames[..len],
        &sap_globular_flags[..len],
        cys_states,
        has_metal_cys,
    );
    SapSurfaceOutcome {
        sap_scores: sap,
        sap_globular_flags,
        folded_surface_residues_count,
        protected_interface_residues_count,
    }
}

#[inline]
fn eval_sap_only_span(
    i: usize,
    j_range: core::ops::Range<usize>,
    frames: &[ResidueHseFrame],
    exposed_hydro: &[f32],
    sap: &mut [f32],
) {
    let ca_i = frames[i].ca;
    let eh_i = exposed_hydro[i];
    for j in j_range {
        let eh_j = exposed_hydro[j];
        if eh_i != 0.0 || eh_j != 0.0 {
            let d_ca = sub(frames[j].ca, ca_i);
            if dot(d_ca, d_ca) <= 64.0 {
                sap[i] += eh_j;
                sap[j] += eh_i;
            }
        }
    }
}

#[inline]
fn accumulate_sap_only_pairs(frames: &[ResidueHseFrame], exposed_hydro: &[f32], sap: &mut [f32]) {
    let len = exposed_hydro.len();
    if len < CA_BLOCK_MIN_CHAIN_LEN {
        for i in 0..len {
            eval_sap_only_span(i, (i + 1)..len, frames, exposed_hydro, sap);
        }
    } else {
        let ca_blocks = CaBlockAabb::from_points_with(frames, |f| f.ca);
        for i in 0..len {
            let ca_i = frames[i].ca;
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for (b, blk) in ca_blocks.iter().enumerate().skip(start_blk) {
                if blk.min_dist_sq_to_point(ca_i) > 64.0 {
                    continue;
                }
                let j_start = (b * CA_BLOCK_LEN).max(i + 1);
                let j_end = ((b + 1) * CA_BLOCK_LEN).min(len);
                eval_sap_only_span(i, j_start..j_end, frames, exposed_hydro, sap);
            }
        }
    }
}

/// Marks inter-chain 3D quaternary contact residues (`d_Ca <= 10.0 Å` or `d_Cb <= 8.0 Å`)
/// between two chains `atoms_a` and `atoms_b` that share a co-crystallized complex coordinate frame (`RM-116`).
pub fn mark_interchain_3d_interface_pair(
    atoms_a: &[BackboneResidueAtoms],
    mask_a: &mut [bool],
    atoms_b: &[BackboneResidueAtoms],
    mask_b: &mut [bool],
) {
    let len_a = atoms_a.len().min(mask_a.len());
    let len_b = atoms_b.len().min(mask_b.len());
    if len_a == 0 || len_b == 0 {
        return;
    }

    let mut min_a = [f32::INFINITY; 3];
    let mut max_a = [f32::NEG_INFINITY; 3];
    for a in &atoms_a[..len_a] {
        for k in 0..3 {
            min_a[k] = min_a[k].min(a.ca[k]);
            max_a[k] = max_a[k].max(a.ca[k]);
        }
    }
    let mut min_b = [f32::INFINITY; 3];
    let mut max_b = [f32::NEG_INFINITY; 3];
    for b in &atoms_b[..len_b] {
        for k in 0..3 {
            min_b[k] = min_b[k].min(b.ca[k]);
            max_b[k] = max_b[k].max(b.ca[k]);
        }
    }
    for k in 0..3 {
        if max_a[k] + INTERCHAIN_CA_AABB_PAD_A < min_b[k]
            || max_b[k] + INTERCHAIN_CA_AABB_PAD_A < min_a[k]
        {
            return;
        }
    }

    for i in 0..len_a {
        let ca_i = atoms_a[i].ca;
        let cb_i = atoms_a[i].cb;
        for j in 0..len_b {
            let d_ca = sub(atoms_b[j].ca, ca_i);
            let ca_sq = dot(d_ca, d_ca);
            if ca_sq <= 100.0 {
                mask_a[i] = true;
                mask_b[j] = true;
                continue;
            }
            let d_cb = sub(atoms_b[j].cb, cb_i);
            if dot(d_cb, d_cb) <= 64.0 {
                mask_a[i] = true;
                mask_b[j] = true;
            }
        }
    }
}
