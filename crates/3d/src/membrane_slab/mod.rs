//! Deterministic 3D Lipid-Bilayer Membrane-Plane Slab Detector (`RM-177` / `E48`,
//! `INV-3D-MEMBRANE-SLAB-1`, `INV-3D-MEMBRANE-SLAB-PERF-2`).
//!
//! Implements a `#![deny(unsafe_code)]`, `wasm32`-clean, $SE(3)$-invariant 3D bilayer-plane
//! classifier **inspired by** `Tusnády et al. 2005` (`TMDET`) and `Lomize et al. 2022` (`PPM 3.0`)
//! over existing [`BackboneResidueAtoms`] (`Cα`/`Cβ`), Kabsch–Sander `DSSP` secondary structure,
//! Hamelryck `HSE-up <= 12` exterior exposure, and modality-pure [`PerResidue3dQuality`] gating.
//!
//! ## Scoring Semantics (Dimensionless Orientation-Weighted Objective — Not Physical $\Delta G$)
//! Per-residue input weights are drawn verbatim from the White & Wimley (1999) whole-residue
//! octanol scale and the Wimley & White (1996) POPC-interface scale, **but** the resulting slab
//! objective (`slab_orientation_score`) and span totals (`lipid_exposure_score`) are
//! **dimensionless orientation-weighted scores**, not physical water-to-membrane transfer free
//! energies ($\Delta G_{\text{transfer}}$ in `kcal/mol`):
//! - During normal scanning, favorable hydrophobic/interfacial residue terms (`> 0`) are
//!   multiplied by helix/strand tilt alignment $|\hat{\mathbf{a}}_i \cdot \mathbf{n}|$ (and
//!   `0.25` for non-helix exterior residues in Branch A), whereas polar/charged penalties
//!   (`<= 0`) remain unweighted (`1.0`) to penalize polar faces regardless of tilt.
//! - The objective omits continuous-dielectric solvation profiles, Born/dipole electrostatics,
//!   and explicit hydrogen-bond desolvation terms from Lomize `PPM 3.0`.
//!
//! - **Branch A (`AlphaTm`)**: deterministic Fibonacci-hemisphere scan + multi-scale local
//!   refinement + AABB-pruned multi-pass bundle-packing admission + protruding single-pass TM
//!   detection.
//! - **Branch B (`BetaOmp`)**: decoupled AABB-pruned β-sheet component isolation + two-stage
//!   lumen-immune radially outward lipid-belt scoring + odd-stranded closure-seam tolerance
//!   (`VDAC`/`Tom40`) + inside-out amphipathic polarity validation.

mod alpha_scan;
mod beta_barrel;
mod scoring;
#[cfg(test)]
mod tests;

use self::alpha_scan::{MIN_CHAIN_HELIX_AA, detect_alpha_tm_slab};
use self::beta_barrel::{MIN_CHAIN_SHEET_AA, detect_beta_omp_slab};
use self::scoring::{
    SlabSweepScratch, dot_f64, interface_transfer_energy_kcal, is_charged_residue, normalize_f64,
    transfer_energy_kcal,
};
use crate::dssp::compute_dssp_secondary_structure_with_gaps;
use crate::hse::{
    PerResidue3dQuality, SURFACE_LIABILITY_HSE_UP_MAX, compute_hse_up_counts,
    compute_outward_sidechain_unit_vector,
};
use crate::math::dist_sq;
use crate::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX};
use pvault_core::biophysics::{
    TopologySpanKind, compute_soluble_core_crop_with_anchors, count_tm_helices_19,
};
use pvault_core::types::{
    PolymerGapRun, PolypeptideSlice, Residue, SecondaryStructure, canonicalize_polymer_gap_runs,
    has_gap_run_at_slice,
};
use std::borrow::Cow;

/// Number of juxtamembrane residues flanking each TM helix cap labeled as
/// [`MembraneResidueLabel::Interface`] (`4 aa` ≈ `5.5–6.0 Å` phospholipid headgroup interface zone;
/// White & Wimley 1999; Lomize et al. 2012).
pub const MEMBRANE_INTERFACE_FLANK_RESIDUES: usize = 4;

/// Closed 3-variant per-residue transmembrane environment label (`0 = Soluble`, `1 = Interface`,
/// `2 = Buried`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MembraneResidueLabel {
    /// Aqueous / soluble / non-membrane residue (class index `0`).
    #[default]
    Soluble = 0,
    /// Membrane-water phospholipid headgroup interface residue (class index `1`).
    Interface = 1,
    /// Hydrophobic lipid-bilayer transmembrane core residue (class index `2`).
    Buried = 2,
}

const _: () = assert!(core::mem::size_of::<MembraneResidueLabel>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MembraneResidueLabel>>() == 1);

impl MembraneResidueLabel {
    /// Returns the canonical one-hot class index in `0..3`.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Idempotent precedence join (`Buried > Interface > Soluble`).
    #[inline]
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }
}

/// Phospholipid headgroup interface zone padding (`4.0 Å`) outside the hydrophobic core
/// `[z_center - half_thickness, z_center + half_thickness]` (`INV-3D-MEMBRANE-SLAB-1`).
pub const MEMBRANE_SLAB_INTERFACE_PAD_A: f64 = 4.0;

/// Closed 1-byte niche-optimized classification of a 3D protein chain's membrane bilayer topology
/// (`INV-3D-MEMBRANE-SLAB-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MembraneSlabClass {
    /// No lipid-bilayer-spanning hydrophobic belt or amphipathic β-barrel detected.
    #[default]
    Soluble = 0,
    /// $\ge 1$ slab-traversing $\alpha$-helical transmembrane span(s).
    AlphaTm = 1,
    /// Closed/curved amphipathic monomeric outer-membrane $\beta$-barrel.
    BetaOmp = 2,
}

const _: () = assert!(core::mem::size_of::<MembraneSlabClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MembraneSlabClass>>() == 1);

impl MembraneSlabClass {
    /// Returns `true` iff `self` is [`Self::AlphaTm`].
    #[inline]
    #[must_use]
    pub const fn is_alpha_tm(self) -> bool {
        matches!(self, Self::AlphaTm)
    }

    /// Returns `true` iff `self` is [`Self::BetaOmp`].
    #[inline]
    #[must_use]
    pub const fn is_beta_omp(self) -> bool {
        matches!(self, Self::BetaOmp)
    }
}

/// A single bilayer-traversing secondary-structure segment detected by [`detect_membrane_slab`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MembraneSlabSpan {
    /// 1-based inclusive start atom index in the input `atoms` slice (`1..=end_1based`).
    pub start_1based: u16,
    /// 1-based inclusive end atom index in the input `atoms` slice.
    pub end_1based: u16,
    /// Secondary structure class (`Helix` for `AlphaTm`, `Sheet` for `BetaOmp`).
    pub secondary_structure: SecondaryStructure,
    /// Projected axial traversal along bilayer normal (`max(n·Ca) - min(n·Ca)`) in Å.
    pub axial_span_a: f32,
    /// Acute angle (degrees, `[0, 90]`) between the segment axis and bilayer normal $\mathbf{n}$.
    pub tilt_deg: f32,
    /// Dimensionless sum of lipid-facing residue exposure terms across the span (derived from
    /// White & Wimley 1999 / Wimley & White 1996 per-residue scales; positive = lipid-favorable;
    /// may be $\le 0$ on bundle-packed polar/pore helices; not a physical transfer $\Delta G$).
    pub lipid_exposure_score: f32,
}

/// Cohesive borrowed input descriptor for [`detect_membrane_slab`] (`INV-3D-MEMBRANE-SLAB-1`).
#[derive(Copy, Clone, Debug)]
pub struct MembraneSlabInput<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    pub residues: &'a [Residue],
    pub gap_runs: &'a [PolymerGapRun],
    pub quality: PerResidue3dQuality<'a>,
    /// Optional precomputed Kabsch–Sander DSSP states (`len >= min(atoms.len(), residues.len())`).
    pub dssp_states: Option<&'a [SecondaryStructure]>,
    /// Optional precomputed Hamelryck `HSE-up` counts (`len >= min(atoms.len(), residues.len())`).
    pub hse_up: Option<&'a [u8]>,
    /// Optional explicit N-terminal signal-peptide cleavage end index (0-based exclusive) supplied
    /// strictly by callers that know whether `residues` begins at intact precursor `Met1` (`A6`).
    /// Defaults to `None` (`0`) so N-truncated 3D structures never trigger hidden 1D SP scans.
    pub sp_cleavage_end0: Option<usize>,
}

impl<'a> MembraneSlabInput<'a> {
    /// Constructs a minimal input computing DSSP and `HSE-up` lazily on demand.
    #[inline]
    #[must_use]
    pub const fn new(
        atoms: &'a [BackboneResidueAtoms],
        residues: &'a [Residue],
        gap_runs: &'a [PolymerGapRun],
        quality: PerResidue3dQuality<'a>,
    ) -> Self {
        Self {
            atoms,
            residues,
            gap_runs,
            quality,
            dssp_states: None,
            hse_up: None,
            sp_cleavage_end0: None,
        }
    }
}

/// Complete deterministic 3D membrane-plane slab detection result (`INV-3D-MEMBRANE-SLAB-1`).
#[derive(Clone, Debug, PartialEq)]
pub struct MembraneSlabResult {
    pub class: MembraneSlabClass,
    /// Unit bilayer normal $\|\mathbf{n}\|_2 = 1.0$ (`[0.0, 0.0, 1.0]` when `Soluble`).
    pub normal: [f64; 3],
    /// Bilayer midplane projection $\mathbf{n}\cdot\mathbf{r}_0$ in original world coordinates (`Å`).
    pub z_center_a: f64,
    /// Fitted hydrophobic core half-thickness $h \in [11.0, 17.0]\text{ \AA}$ (`0.0` when `Soluble`).
    pub half_thickness_a: f32,
    /// Winning dimensionless orientation-weighted hydrophobic-slab + interfacial aromatic belt
    /// objective score (not a physical transfer $\Delta G$ in `kcal/mol`).
    pub slab_orientation_score: f32,
    /// Sorted, non-overlapping bilayer-traversing spans (`empty` when `Soluble`).
    pub spans: Vec<MembraneSlabSpan>,
}

impl Default for MembraneSlabResult {
    fn default() -> Self {
        Self::soluble()
    }
}

impl MembraneSlabResult {
    /// Canonical soluble (non-membrane) result.
    #[inline]
    #[must_use]
    pub const fn soluble() -> Self {
        Self {
            class: MembraneSlabClass::Soluble,
            normal: [0.0, 0.0, 1.0],
            z_center_a: 0.0,
            half_thickness_a: 0.0,
            slab_orientation_score: 0.0,
            spans: Vec::new(),
        }
    }

    /// Projects this 3D lipid-bilayer slab onto per-atom membrane environment labels
    /// (`Buried` for `|z - z_center| <= half_thickness`, `Interface` for
    /// `half_thickness < |z - z_center| <= half_thickness + 4.0 Å`, `Soluble` outside), returning
    /// `None` when `self.class == Soluble` or zero modeled atoms fall in the hydrophobic core
    /// (`RM-177` / `INV-3D-MEMBRANE-SLAB-1`).
    #[must_use]
    pub fn to_atom_membrane_labels(
        &self,
        atoms: &[BackboneResidueAtoms],
    ) -> Option<Vec<MembraneResidueLabel>> {
        if self.class == MembraneSlabClass::Soluble
            || atoms.is_empty()
            || !self.half_thickness_a.is_finite()
            || self.half_thickness_a <= 0.0
            || !self.z_center_a.is_finite()
            || !self.normal.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let h = f64::from(self.half_thickness_a);
        let iface_hi = h + MEMBRANE_SLAB_INTERFACE_PAD_A;
        let mut labels = vec![MembraneResidueLabel::Soluble; atoms.len()];
        let mut any_buried = false;
        for (idx, atom) in atoms.iter().enumerate() {
            if !is_finite_xyz_f32(atom.ca) {
                continue;
            }
            let z = dot_f64(
                [
                    f64::from(atom.ca[0]),
                    f64::from(atom.ca[1]),
                    f64::from(atom.ca[2]),
                ],
                self.normal,
            );
            let dz = (z - self.z_center_a).abs();
            if dz <= h {
                labels[idx] = MembraneResidueLabel::Buried;
                any_buried = true;
            } else if dz <= iface_hi {
                labels[idx] = MembraneResidueLabel::Interface;
            }
        }
        any_buried.then_some(labels)
    }
}

/// Canonical Single Source of Truth constructing per-atom 3-class [`MembraneResidueLabel`]s
/// (`0 = Soluble`, `1 = Interface`, `2 = Buried`) from 1D Hessa TM helix spans projected onto
/// modeled 3D atoms (`Buried > Interface > Soluble`).
#[must_use]
pub fn build_atom_membrane_labels(
    ref_residues: &[Residue],
    ref_to_atom: &[Option<usize>],
    n_atoms: usize,
) -> Option<Vec<MembraneResidueLabel>> {
    if ref_residues.is_empty() || n_atoms == 0 {
        return None;
    }
    let slice = PolypeptideSlice::full_length(ref_residues);
    if count_tm_helices_19(slice) == 0 {
        return None;
    }
    let crop = compute_soluble_core_crop_with_anchors(slice, &[]);
    let seq_len = ref_residues.len();
    let mut seq_labels = vec![MembraneResidueLabel::Soluble; seq_len];
    let mut any_seq_tm = false;

    for ts in &crop.topology_spans {
        if ts.kind != TopologySpanKind::TransmembraneHelix {
            continue;
        }
        let s0 = usize::from(ts.span.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(ts.span.end_1based()).min(seq_len);
        if e0 <= s0 {
            continue;
        }
        any_seq_tm = true;
        let n_flank_start = s0.saturating_sub(MEMBRANE_INTERFACE_FLANK_RESIDUES);
        seq_labels[n_flank_start..s0].fill(MembraneResidueLabel::Interface);
        let c_flank_end = e0
            .saturating_add(MEMBRANE_INTERFACE_FLANK_RESIDUES)
            .min(seq_len);
        seq_labels[e0..c_flank_end].fill(MembraneResidueLabel::Interface);
    }
    if !any_seq_tm {
        return None;
    }

    for ts in &crop.topology_spans {
        if ts.kind != TopologySpanKind::TransmembraneHelix {
            continue;
        }
        let s0 = usize::from(ts.span.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(ts.span.end_1based()).min(seq_len);
        if e0 > s0 {
            seq_labels[s0..e0].fill(MembraneResidueLabel::Buried);
        }
    }

    let mut atom_labels = vec![MembraneResidueLabel::Soluble; n_atoms];
    let mut any_buried_atom = false;
    for (r_idx, &label) in seq_labels.iter().enumerate() {
        if label == MembraneResidueLabel::Soluble {
            continue;
        }
        if let Some(atom_idx) = ref_to_atom.get(r_idx).copied().flatten()
            && atom_idx < n_atoms
        {
            atom_labels[atom_idx] = atom_labels[atom_idx].join(label);
            if label == MembraneResidueLabel::Buried {
                any_buried_atom = true;
            }
        }
    }
    any_buried_atom.then_some(atom_labels)
}

/// Constructs per-atom 3-class [`MembraneResidueLabel`]s (`0 = Soluble`, `1 = Interface`,
/// `2 = Buried`) directly from a 3D [`MembraneSlabResult`] (`RM-177` / `INV-3D-MEMBRANE-SLAB-1`).
#[must_use]
pub fn build_atom_membrane_labels_from_slab(
    atoms: &[BackboneResidueAtoms],
    slab: &MembraneSlabResult,
) -> Option<Vec<MembraneResidueLabel>> {
    slab.to_atom_membrane_labels(atoms)
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct SlabAtom {
    pub(crate) valid_structured: bool,
    pub(crate) ca_rel: [f64; 3],
    pub(crate) sc_dir: [f64; 3],
    pub(crate) local_axis: [f64; 3],
    pub(crate) ss: SecondaryStructure,
    pub(crate) hse_up: u8,
    pub(crate) res: Residue,
    pub(crate) core_e: f32,
    pub(crate) aro_e: f32,
    pub(crate) is_charged: bool,
    pub(crate) cont_prev: bool,
}

const _: () = assert!(core::mem::size_of::<SlabAtom>() == 88);

pub(crate) struct PreparedSlabChain {
    pub(crate) n: usize,
    pub(crate) centroid: [f64; 3],
    pub(crate) sp_cleavage_end0: usize,
    pub(crate) atoms: Vec<SlabAtom>,
    pub(crate) exterior_indices: Vec<usize>,
    pub(crate) helix_count: usize,
    pub(crate) sheet_count: usize,
    pub(crate) alpha_possible: bool,
    pub(crate) beta_possible: bool,
}

use crate::math::is_finite_xyz as is_finite_xyz_f32;

fn compute_structured_mask_and_centroid(
    atoms_slice: &[BackboneResidueAtoms],
    quality: PerResidue3dQuality<'_>,
) -> Option<(Vec<bool>, [f64; 3], usize)> {
    let n = atoms_slice.len();
    let exp_z = quality.exp_bfactor_z_scores(n);
    let mut valid_mask = vec![false; n];
    let mut sum = [0.0_f64; 3];
    let mut valid_cnt = 0usize;
    for (i, atom) in atoms_slice.iter().enumerate() {
        let ca = atom.ca;
        if is_finite_xyz_f32(ca) && quality.is_globular_structured_at(exp_z.as_deref(), i) {
            valid_mask[i] = true;
            sum[0] += f64::from(ca[0]);
            sum[1] += f64::from(ca[1]);
            sum[2] += f64::from(ca[2]);
            valid_cnt += 1;
        }
    }
    if valid_cnt < MIN_CHAIN_HELIX_AA {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "valid_cnt <= 65535 fits exactly in IEEE-754 f64 mantissa"
    )]
    let inv_cnt = 1.0 / (valid_cnt as f64);
    let centroid = [sum[0] * inv_cnt, sum[1] * inv_cnt, sum[2] * inv_cnt];
    centroid
        .iter()
        .all(|v| v.is_finite())
        .then_some((valid_mask, centroid, valid_cnt))
}

#[inline]
fn is_polymer_continuous_with_prev(
    atoms_slice: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    idx: usize,
) -> bool {
    if idx == 0 || has_gap_run_at_slice(canon_gaps, idx) {
        return false;
    }
    let prev = &atoms_slice[idx - 1];
    let curr = &atoms_slice[idx];
    is_finite_xyz_f32(prev.c)
        && is_finite_xyz_f32(curr.n)
        && dist_sq(prev.c, curr.n) <= PEPTIDE_BREAK_C_N_DIST_SQ_MAX
}

/// Exact Cauchy-Schwarz + positive-score upper-bound prefilter for Branch A (`AlphaTm`):
/// returns `true` only if at least one maximal post-SP kink-bridged (`<= 2 aa`) structured
/// `DSSP::Helix` run can mathematically satisfy `helix_aa >= 12`, `axial_span >= 15.0 Å`, and
/// `lipid_exposure_score >= 3.5` (White & Wimley 1999 octanol scale sum) along some unit normal $\mathbf{n} \in S^2$.
fn has_possible_alpha_seed_run(
    atoms_slice: &[BackboneResidueAtoms],
    residues_slice: &[Residue],
    valid_mask: &[bool],
    dssp: &[SecondaryStructure],
    cont_prev: &[bool],
    sp_cleavage_end0: usize,
) -> bool {
    const MIN_DIAG_SQ: f64 = 15.0 * 15.0 - 0.1;
    const MIN_POS_E: f32 = 3.49;
    let n = atoms_slice.len();
    let is_helix = |idx: usize| {
        idx >= sp_cleavage_end0 && valid_mask[idx] && dssp[idx] == SecondaryStructure::Helix
    };
    let mut i = sp_cleavage_end0;
    while i < n {
        if !is_helix(i) {
            i += 1;
            continue;
        }
        let s0 = i;
        let mut e0 = i + 1;
        i += 1;
        while i < n {
            if is_helix(i) && cont_prev[i] {
                e0 = i + 1;
                i += 1;
                continue;
            }
            let mut bridged = None;
            for k in 1..=2usize {
                let target = i + k;
                if target >= n {
                    break;
                }
                if !(i..=target).all(|pos| valid_mask[pos] && cont_prev[pos]) {
                    break;
                }
                if is_helix(target) {
                    bridged = Some(target);
                    break;
                }
            }
            if let Some(target) = bridged {
                e0 = target + 1;
                i = target + 1;
            } else {
                break;
            }
        }
        let mut helix_aa = 0usize;
        let mut pos_e = 0.0_f32;
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for idx in s0..e0 {
            if dssp[idx] == SecondaryStructure::Helix {
                helix_aa += 1;
            }
            pos_e += transfer_energy_kcal(residues_slice[idx]).max(0.0);
            let ca = atoms_slice[idx].ca;
            for d in 0..3 {
                let v = f64::from(ca[d]);
                bmin[d] = bmin[d].min(v);
                bmax[d] = bmax[d].max(v);
            }
        }
        let dx = bmax[0] - bmin[0];
        let dy = bmax[1] - bmin[1];
        let dz = bmax[2] - bmin[2];
        if helix_aa >= MIN_CHAIN_HELIX_AA
            && pos_e >= MIN_POS_E
            && dx * dx + dy * dy + dz * dz >= MIN_DIAG_SQ
        {
            return true;
        }
    }
    false
}

/// Exact Cauchy-Schwarz upper-bound prefilter for Branch B (`BetaOmp`): returns `true` only if at
/// least `7` structured `DSSP::Sheet` strands (`>= 5 aa`, 1-aa β-bulge bridging) have 3D AABB
/// diagonal `>= 11.0 Å`, which is mathematically required for `>= 7` traversing strands along any
/// unit barrel axis $\mathbf{n} \in S^2$.
fn has_possible_beta_barrel_strands(
    atoms_slice: &[BackboneResidueAtoms],
    valid_mask: &[bool],
    dssp: &[SecondaryStructure],
    cont_prev: &[bool],
) -> bool {
    const MIN_DIAG_SQ: f64 = 11.0 * 11.0 - 0.1;
    let n = atoms_slice.len();
    let mut long_strands = 0usize;
    let mut i = 0usize;
    while i < n {
        if !valid_mask[i] || dssp[i] != SecondaryStructure::Sheet {
            i += 1;
            continue;
        }
        let s0 = i;
        let mut e0 = i + 1;
        i += 1;
        while i < n {
            if valid_mask[i] && dssp[i] == SecondaryStructure::Sheet && cont_prev[i] {
                e0 = i + 1;
                i += 1;
            } else if i + 1 < n
                && valid_mask[i]
                && valid_mask[i + 1]
                && dssp[i] != SecondaryStructure::Helix
                && dssp[i + 1] == SecondaryStructure::Sheet
                && cont_prev[i]
                && cont_prev[i + 1]
            {
                e0 = i + 2;
                i += 2;
            } else {
                break;
            }
        }
        if e0 - s0 < 5 {
            continue;
        }
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for atom in &atoms_slice[s0..e0] {
            for d in 0..3 {
                let v = f64::from(atom.ca[d]);
                bmin[d] = bmin[d].min(v);
                bmax[d] = bmax[d].max(v);
            }
        }
        let dx = bmax[0] - bmin[0];
        let dy = bmax[1] - bmin[1];
        let dz = bmax[2] - bmin[2];
        if dx * dx + dy * dy + dz * dz >= MIN_DIAG_SQ {
            long_strands += 1;
            if long_strands >= 7 {
                return true;
            }
        }
    }
    false
}

struct SlabAtomBuildCtx<'a> {
    atoms: &'a [BackboneResidueAtoms],
    residues: &'a [Residue],
    valid_mask: &'a [bool],
    dssp: &'a [SecondaryStructure],
    hse_up: &'a [u8],
    cont_prev: &'a [bool],
    centroid: [f64; 3],
    valid_cnt: usize,
}

fn build_slab_atoms_and_exterior(ctx: &SlabAtomBuildCtx<'_>) -> (Vec<SlabAtom>, Vec<usize>) {
    let n = ctx.atoms.len();
    let mut slab_atoms = Vec::with_capacity(n);
    let mut exterior_indices = Vec::with_capacity(ctx.valid_cnt);
    for i in 0..n {
        let valid_structured = ctx.valid_mask[i];
        let ca = ctx.atoms[i].ca;
        let ca_rel = if valid_structured {
            [
                f64::from(ca[0]) - ctx.centroid[0],
                f64::from(ca[1]) - ctx.centroid[1],
                f64::from(ca[2]) - ctx.centroid[2],
            ]
        } else {
            [0.0; 3]
        };
        let sc_dir = if valid_structured {
            let raw = compute_outward_sidechain_unit_vector(ctx.atoms, i);
            normalize_f64([f64::from(raw[0]), f64::from(raw[1]), f64::from(raw[2])])
                .unwrap_or([0.0; 3])
        } else {
            [0.0; 3]
        };
        let res = ctx.residues[i];
        let hse_up = ctx.hse_up[i];
        if valid_structured && hse_up <= SURFACE_LIABILITY_HSE_UP_MAX {
            exterior_indices.push(i);
        }
        slab_atoms.push(SlabAtom {
            valid_structured,
            ca_rel,
            sc_dir,
            local_axis: [0.0; 3],
            ss: ctx.dssp[i],
            hse_up,
            res,
            core_e: transfer_energy_kcal(res),
            aro_e: interface_transfer_energy_kcal(res),
            is_charged: is_charged_residue(res),
            cont_prev: ctx.cont_prev[i],
        });
    }
    populate_local_backbone_axes(&mut slab_atoms);
    (slab_atoms, exterior_indices)
}

fn prepare_slab_chain(input: &MembraneSlabInput<'_>) -> Option<PreparedSlabChain> {
    let n = input.atoms.len().min(input.residues.len());
    if n < MIN_CHAIN_HELIX_AA {
        return None;
    }
    let atoms_slice = &input.atoms[..n];
    let residues_slice = &input.residues[..n];
    let (valid_mask, centroid, valid_cnt) =
        compute_structured_mask_and_centroid(atoms_slice, input.quality)?;
    let canon_gaps = canonicalize_polymer_gap_runs(input.gap_runs, n);

    let dssp_cow: Cow<'_, [SecondaryStructure]> = match input.dssp_states {
        Some(pre) if pre.len() >= n => Cow::Borrowed(&pre[..n]),
        _ => Cow::Owned(
            compute_dssp_secondary_structure_with_gaps(
                atoms_slice,
                Some(residues_slice),
                canon_gaps.as_ref(),
            )
            .states,
        ),
    };
    let (mut helix_count, mut sheet_count) = (0usize, 0usize);
    for i in 0..n {
        if valid_mask[i] {
            match dssp_cow[i] {
                SecondaryStructure::Helix => helix_count += 1,
                SecondaryStructure::Sheet => sheet_count += 1,
                SecondaryStructure::Turn | SecondaryStructure::Loop => {}
            }
        }
    }
    if helix_count < MIN_CHAIN_HELIX_AA && sheet_count < MIN_CHAIN_SHEET_AA {
        return None;
    }

    let cont_prev: Vec<bool> = (0..n)
        .map(|i| is_polymer_continuous_with_prev(atoms_slice, canon_gaps.as_ref(), i))
        .collect();
    // Respect caller-supplied N-terminal signal-peptide cleavage end index (`None` => `0`) rather
    // than silently calling 1D `SignalP-HMM` on potentially N-truncated 3D slices (`A6`).
    let sp_cleavage_end0 = input.sp_cleavage_end0.unwrap_or(0).min(n);

    let alpha_possible = helix_count >= MIN_CHAIN_HELIX_AA
        && has_possible_alpha_seed_run(
            atoms_slice,
            residues_slice,
            &valid_mask,
            &dssp_cow,
            &cont_prev,
            sp_cleavage_end0,
        );
    let beta_possible = sheet_count >= MIN_CHAIN_SHEET_AA
        && has_possible_beta_barrel_strands(atoms_slice, &valid_mask, &dssp_cow, &cont_prev);
    if !alpha_possible && !beta_possible {
        return None;
    }

    let hse_cow: Cow<'_, [u8]> = match input.hse_up {
        Some(pre) if pre.len() >= n => Cow::Borrowed(&pre[..n]),
        _ => Cow::Owned(compute_hse_up_counts(atoms_slice)),
    };
    let (slab_atoms, exterior_indices) = build_slab_atoms_and_exterior(&SlabAtomBuildCtx {
        atoms: atoms_slice,
        residues: residues_slice,
        valid_mask: &valid_mask,
        dssp: &dssp_cow,
        hse_up: &hse_cow,
        cont_prev: &cont_prev,
        centroid,
        valid_cnt,
    });

    Some(PreparedSlabChain {
        n,
        centroid,
        sp_cleavage_end0,
        atoms: slab_atoms,
        exterior_indices,
        helix_count,
        sheet_count,
        alpha_possible,
        beta_possible,
    })
}

fn populate_local_backbone_axes(slab_atoms: &mut [SlabAtom]) {
    let n = slab_atoms.len();
    for i in 0..n {
        if !slab_atoms[i].valid_structured {
            continue;
        }
        let mut lo = i;
        while lo > i.saturating_sub(2)
            && slab_atoms[lo].cont_prev
            && slab_atoms[lo - 1].valid_structured
        {
            lo -= 1;
        }
        let mut hi = i;
        while hi < (i + 2).min(n - 1)
            && slab_atoms[hi + 1].cont_prev
            && slab_atoms[hi + 1].valid_structured
        {
            hi += 1;
        }
        if hi > lo {
            let p_lo = slab_atoms[lo].ca_rel;
            let p_hi = slab_atoms[hi].ca_rel;
            slab_atoms[i].local_axis =
                normalize_f64([p_hi[0] - p_lo[0], p_hi[1] - p_lo[1], p_hi[2] - p_lo[2]])
                    .unwrap_or([0.0; 3]);
        }
    }
}

fn span_residue_total(spans: &[MembraneSlabSpan]) -> usize {
    spans
        .iter()
        .map(|s| usize::from(s.end_1based.saturating_sub(s.start_1based)) + 1)
        .sum()
}

/// Detects whether a 3D protein chain forms a transmembrane $\alpha$-helical bundle/single-pass
/// helix (`AlphaTm`), an outer-membrane $\beta$-barrel (`BetaOmp`), or a soluble fold (`Soluble`)
/// (`RM-177` / `E48`, `INV-3D-MEMBRANE-SLAB-1`, `INV-3D-MEMBRANE-SLAB-PERF-2`).
#[must_use]
pub fn detect_membrane_slab(input: &MembraneSlabInput<'_>) -> MembraneSlabResult {
    let Some(chain) = prepare_slab_chain(input) else {
        return MembraneSlabResult::soluble();
    };
    let mut scratch = SlabSweepScratch::default();
    let alpha_res = detect_alpha_tm_slab(&chain, &mut scratch);
    let beta_res = detect_beta_omp_slab(&chain, &mut scratch);

    match (alpha_res, beta_res) {
        (None, None) => MembraneSlabResult::soluble(),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (Some(a), Some(b)) => {
            // Deterministic arbitration: a verified closed >= 8-stranded β-barrel (or a β-barrel
            // with strictly more slab residues and >= slab orientation score) takes precedence over a minor
            // hydrophobic plug/leader helix; otherwise predominantly α-helical bundles win.
            let beta_wins = b.spans.len() >= 8
                || (span_residue_total(&b.spans) > span_residue_total(&a.spans)
                    && b.slab_orientation_score >= a.slab_orientation_score);
            if beta_wins { b } else { a }
        }
    }
}
