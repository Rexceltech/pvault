//! Surface Aggregation Propensity (`SAP-8Å`) Eligibility, Profile Wrappers, and Quaternary
//! 3D Interface Masking (`INV-WD-SAP-1`, `INV-WD-SAP-2`, `INV-LANE1-PROSS-SAP-4`).
//!
//! Delegates all-atom Shrake–Rupley (1973) SASA and Chennamsetty et al. (2009) *PNAS* 106:11937
//! spatial aggregation propensity kernels to [`super::shrake_rupley`].

use super::backbone_geom::is_peptide_window_contiguous;
use super::cys_metal::audit_3d_cysteines_with_mask;
use super::dto::{CysRedoxState, HseSapInput, SURFACE_LIABILITY_HSE_UP_MAX, SapComputeMode};
use super::exposure::{
    HseQualityMasks, ResidueHseFrame, accumulate_hse_with_hook_for_mask, build_hse_frames,
};
use super::is_mask_set;
use super::shrake_rupley::AllAtomSapArena;
pub use super::shrake_rupley::{
    AllAtomChainInput, AllAtomComplexSap, SapRadiusMode, compute_all_atom_sap_complex,
    gly_x_gly_sidechain_saa_ref_a2,
};
use crate::nerf::{BackboneResidueAtoms, dot, sub};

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
    pub(super) sap_1d_scores: Vec<f32>,
    pub(super) sap_globular_flags: Vec<bool>,
    pub(super) folded_surface_residues_count: u16,
    pub(super) protected_interface_residues_count: u16,
}

/// Lightweight cysteine redox + `HSE-up` profile evaluated with zero Shrake–Rupley SASA overhead
/// (`INV-WD-SAP-1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CysRedoxProfile {
    pub hse_up: Vec<u8>,
    pub cys_states: Vec<Option<CysRedoxState>>,
}

/// Evaluates per-residue `HSE-up` and 3D cysteine redox states (`Disulfide`, `MetalCoordinated`,
/// `ExposedFreeThiol`, `BuriedFreeThiol`) without executing all-atom Shrake–Rupley `SAP-8Å`
/// (`INV-WD-SAP-1`).
#[must_use]
pub fn compute_cys_redox_profile(input: &HseSapInput<'_>) -> CysRedoxProfile {
    let n = input.atoms.len();
    if n == 0 {
        return CysRedoxProfile::default();
    }
    let canon_gaps = pvault_core::types::canonicalize_polymer_gap_runs(input.polymer_gap_runs, n);
    let canon_input = HseSapInput {
        polymer_gap_runs: &canon_gaps,
        sap_mode: SapComputeMode::Disabled,
        ..*input
    };
    let mut frames = build_hse_frames(canon_input.atoms);
    accumulate_hse_with_hook_for_mask(
        &mut frames,
        canon_input.excised_atom_mask,
        |_, _, _, _, _| {},
    );
    let predicted_modeled_mask = canon_input.quality_track.build_predicted_modeled_mask(
        canon_input.atoms,
        canon_input.excised_atom_mask,
        canon_input.polymer_gap_runs,
        canon_input.min_predicted_plddt,
    );
    let cys_audit =
        audit_3d_cysteines_with_mask(&canon_input, &frames, predicted_modeled_mask.as_deref());
    CysRedoxProfile {
        hse_up: frames.iter().map(|f| f.up).collect(),
        cys_states: cys_audit.per_residue_state,
    }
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

/// Evaluates the untruncated per-residue canonical all-atom Shrake–Rupley `SAP-8Å`, `HSE-up`,
/// cysteine redox state, and globular surface flags via [`compute_sap_surface_only`].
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
    accumulate_hse_with_hook_for_mask(
        &mut frames,
        canon_input.excised_atom_mask,
        |_, _, _, _, _| {},
    );
    let q_masks = HseQualityMasks::for_input(&canon_input, n);
    let cys_audit =
        audit_3d_cysteines_with_mask(&canon_input, &frames, q_masks.predicted_modeled_mask());
    let has_metal_cys = cys_audit.metal_coordinated_cysteines_count > 0;
    let sap = compute_sap_surface_only(
        &canon_input,
        &frames,
        &cys_audit.per_residue_state,
        has_metal_cys,
        &q_masks,
    );
    SurfaceSapProfile {
        sap_scores: sap.sap_scores,
        hse_up: frames.iter().map(|f| f.up).collect(),
        cys_states: cys_audit.per_residue_state,
        sap_globular_flags: sap.sap_globular_flags,
    }
}

fn clear_masked_sap_scores(
    sap: &mut [f32],
    sap_globular_flags: &[bool],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
) {
    for (i, s) in sap.iter_mut().enumerate() {
        if !sap_globular_flags.get(i).copied().unwrap_or(false)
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
    q_masks: &HseQualityMasks,
    len: usize,
) -> Vec<SapGlobularStatus> {
    let mut statuses = vec![SapGlobularStatus::Excluded; len];
    let mut globular_packed = vec![false; len];
    let mut candidate_tips = Vec::new();
    let mut any_packed = false;

    for i in 0..len {
        let is_surface_excluded = input.is_surface_excluded_atom(i);
        let is_interface = is_mask_set(input.quaternary_interface_mask, i);
        if is_surface_excluded || is_interface || !q_masks.is_sap_globular_quality_ok(input, i) {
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

/// Canonical Chennamsetty (2009) all-atom Shrake–Rupley `SAP-8Å` kernel invoked by
/// `compute_spatial_conservation_hse_sap_in`, `compute_workbench_spatial_profile`, and
/// `compute_surface_sap_profile` (`INV-WD-SAP-1`, `INV-WD-SAP-2`).
pub(super) fn compute_sap_surface_only(
    input: &HseSapInput<'_>,
    frames: &[ResidueHseFrame],
    cys_states: &[Option<CysRedoxState>],
    has_metal_cys: bool,
    q_masks: &HseQualityMasks,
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
            sap_1d_scores: vec![0.0f32; n],
            sap_globular_flags: vec![false; n],
            folded_surface_residues_count: 0,
            protected_interface_residues_count,
        };
    };
    let len = n.min(seq.len());
    let mut sap_globular_flags = vec![false; n];
    let mut folded_surface_residues_count = 0u16;

    let statuses = classify_sap_globular_statuses(input, frames, q_masks, len);
    let mut residue_allowed = vec![false; len];
    for i in 0..len {
        let is_metal_cys = has_metal_cys && cys_states[i] == Some(CysRedoxState::MetalCoordinated);
        let sap_globular = statuses[i].is_eligible();
        sap_globular_flags[i] = sap_globular;
        if sap_globular {
            if frames[i].up <= SURFACE_LIABILITY_HSE_UP_MAX {
                folded_surface_residues_count = folded_surface_residues_count.saturating_add(1);
            }
            if !is_metal_cys {
                residue_allowed[i] = true;
            }
        }
    }

    if input.sap_mode == SapComputeMode::Disabled {
        return SapSurfaceOutcome {
            sap_scores: vec![0.0f32; n],
            sap_1d_scores: vec![0.0f32; n],
            sap_globular_flags,
            folded_surface_residues_count,
            protected_interface_residues_count,
        };
    }

    let arena = AllAtomSapArena::from_chains(&[AllAtomChainInput {
        atoms: &input.atoms[..len],
        residues: &seq[..len],
        chi_frame: input.chi_frame,
        native_residues: input.native_residues,
        excised_mask: input.excised_atom_mask,
    }]);
    let sasa_a2 = arena.compute_sidechain_sasa_a2(None);
    let (sc_weights, active_sc_indices, mut sap_1d_scores) =
        arena.compute_sidechain_weights_filtered(&sasa_a2, Some(&residue_allowed));
    let mut sap = Vec::with_capacity(n);
    arena.eval_residue_sap_at_radius_into(
        &sc_weights,
        &active_sc_indices,
        SapRadiusMode::R8A,
        &mut sap,
    );
    sap.resize(n, 0.0f32);
    sap_1d_scores.resize(n, 0.0f32);
    clear_masked_sap_scores(
        &mut sap[..len],
        &sap_globular_flags[..len],
        cys_states,
        has_metal_cys,
    );
    SapSurfaceOutcome {
        sap_scores: sap,
        sap_1d_scores,
        sap_globular_flags,
        folded_surface_residues_count,
        protected_interface_residues_count,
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
