//! Modality-pure per-residue 3D coordinate quality track (`PerResidue3dQuality`), Carugo &
//! Argos (1997) within-chain normalized $B'$-factor $z$-scores (`RM-120`, `INV-W7-2`), and the
//! shared two-pass morphological predicted-`pLDDT` smoother (`INV-W9C-PLDDT-SMOOTH-1`).

use crate::nerf::BackboneResidueAtoms;
use pvault_core::types::{PolymerGapRun, canonicalize_polymer_gap_runs};
use std::borrow::Cow;

/// Maximum contiguous strictly-interior predicted-model low-`pLDDT` dip (`<= 2 aa`) flanked on
/// BOTH sides by modeled residues that is closed before flicker bridging (`INV-W9C-PLDDT-SMOOTH-1`;
/// morphological closing prevents isolated 1–2 residue single-turn/beta-bulge confidence dips inside
/// folded domains from masking genuine structured residues or falsely merging adjacent short dips).
pub const MAX_PREDICTED_PLDDT_DIP_CLOSE_AA: usize = 2;

/// Maximum contiguous strictly-interior predicted-model `pLDDT` flicker run (`<= 3 aa`) flanked on
/// BOTH sides by remaining unmodeled finite low-`pLDDT` residues that is bridged into the enclosing
/// disordered span (`INV-W7-3`, `INV-W9C-PLDDT-SMOOTH-1`; morphological opening prevents 1–3 aa
/// sub-helical-turn local confidence flickers from fragmenting continuous intrinsically disordered
/// regions).
pub const MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA: usize = 3;

/// Modality-pure per-residue 3D coordinate quality track (`RM-120`, `INV-P3D-PER-RESIDUE-CONFIDENCE`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PerResidue3dQuality<'a> {
    /// Unannotated structure (e.g. Solution NMR ensemble or coordinate-only model).
    #[default]
    Unannotated,
    /// Predicted structure per-residue `pLDDT` (`0..=100`, higher = more confident; `< 50` = disordered).
    PredictedPlddt(&'a [u8]),
    /// Experimental structure per-residue crystallographic / cryo-EM `0.5 Å²` half-step $B$-factor
    /// (`0` = unannotated/zero-occupancy residue; `1..=255` = `0.5..=127.5 Å²`, higher = more mobile).
    ExperimentalHalfBFactor(&'a [u8]),
}

impl<'a> PerResidue3dQuality<'a> {
    /// Constructs a modality-pure quality track directly from `AnchoredTorsionFrame::quality_q`
    /// (`Vec::new()` maps cleanly to [`Self::Unannotated`]).
    #[inline]
    #[must_use]
    pub const fn from_quality_q(is_experimental: bool, quality_q: &'a [u8]) -> Self {
        if quality_q.is_empty() {
            Self::Unannotated
        } else if is_experimental {
            Self::ExperimentalHalfBFactor(quality_q)
        } else {
            Self::PredictedPlddt(quality_q)
        }
    }

    /// Returns `true` when this quality track originates from a predicted 3D model (`pLDDT`).
    #[inline]
    #[must_use]
    pub const fn is_predicted(self) -> bool {
        matches!(self, Self::PredictedPlddt(_))
    }

    /// Returns the decoded `0..=100` `pLDDT` score at `idx` iff `self` is [`Self::PredictedPlddt`]
    /// and the stored byte is a valid non-sentinel `pLDDT` (`<= 100`). Returns `None` for
    /// `Unannotated`, `ExperimentalHalfBFactor`, out-of-bounds indices, and `> 100` sentinels.
    #[inline]
    #[must_use]
    pub fn decoded_predicted_plddt_at(self, idx: usize) -> Option<u8> {
        match self {
            Self::PredictedPlddt(ps) => ps
                .get(idx)
                .and_then(|&raw| pvault_core::types::decode_predicted_plddt_q(raw)),
            Self::Unannotated | Self::ExperimentalHalfBFactor(_) => None,
        }
    }

    /// Returns `true` when residue `idx` meets or exceeds `min_plddt` on predicted structures,
    /// failing safe to `true` on `Unannotated`, `ExperimentalHalfBFactor`, out-of-bounds indices,
    /// or `> 100` unannotated sentinels (`INV-W7-2`).
    #[inline]
    #[must_use]
    pub fn is_predicted_modeled_at(self, idx: usize, min_plddt: u8) -> bool {
        self.decoded_predicted_plddt_at(idx)
            .is_none_or(|p| p >= min_plddt)
    }

    /// Returns `true` strictly when `self` is [`Self::PredictedPlddt`] and residue `idx` has a
    /// valid decoded `pLDDT < min_plddt` (disordered/unmodeled predicted coordinate under the
    /// active `DisorderOverlayPolicy` floor, e.g., `50` on compact globular models or `70` on
    /// `NonGlobularExtended` predicted chains per Piovesan et al. 2022). Always returns `false` on
    /// `ExperimentalHalfBFactor`, `Unannotated`, out-of-bounds indices, and `> 100` sentinels
    /// (`INV-W7-2`).
    #[inline]
    #[must_use]
    pub fn is_predicted_below_plddt_at(self, idx: usize, min_plddt: u8) -> bool {
        self.decoded_predicted_plddt_at(idx)
            .is_some_and(|p| p < min_plddt)
    }

    /// Returns `true` strictly when `self` is [`Self::PredictedPlddt`] and residue `idx` has a
    /// valid decoded `pLDDT < 50` (disordered predicted coordinate). Always returns `false` on
    /// `ExperimentalHalfBFactor`, `Unannotated`, out-of-bounds indices, and `> 100` sentinels
    /// (`INV-W7-2`).
    #[inline]
    #[must_use]
    pub fn is_predicted_low_plddt_at(self, idx: usize) -> bool {
        self.is_predicted_below_plddt_at(idx, 50)
    }

    /// Returns `true` when residue `idx` is explicitly annotated as low-confidence/disordered
    /// (`PredictedPlddt < 50`) or mobile crystal loop (`z > 3.5 && B >= 80.0 Å²`).
    #[inline]
    #[must_use]
    pub fn is_mobile_or_disordered_at(self, exp_z_scores: Option<&[f32]>, idx: usize) -> bool {
        match self {
            Self::Unannotated => false,
            Self::PredictedPlddt(_) => self.is_predicted_low_plddt_at(idx),
            Self::ExperimentalHalfBFactor(qs) => {
                let q = qs.get(idx).copied().unwrap_or(0);
                if q == 0 {
                    false
                } else {
                    let b_ang = f32::from(q) * 0.5;
                    let z = exp_z_scores
                        .and_then(|zs| zs.get(idx).copied())
                        .unwrap_or(0.0);
                    z > 3.5 && b_ang >= 80.0
                }
            }
        }
    }

    /// Returns `true` when residue `idx` is structured (`PredictedPlddt >= 50`, non-mobile
    /// `ExperimentalHalfBFactor`, or `Unannotated`).
    #[inline]
    #[must_use]
    pub fn is_structured_at(self, exp_z_scores: Option<&[f32]>, idx: usize) -> bool {
        !self.is_mobile_or_disordered_at(exp_z_scores, idx)
    }

    /// Returns `true` when residue `idx` belongs to a high-confidence globular fold
    /// (`PredictedPlddt >= 70`, non-mobile `ExperimentalHalfBFactor` excluding `z > 3.5 && B >= 80.0 Å²`,
    /// or `Unannotated` experimental NMR backbone) for multi-globule DOMAK 3D segmentation.
    #[inline]
    #[must_use]
    pub fn is_globular_structured_at(self, exp_z_scores: Option<&[f32]>, idx: usize) -> bool {
        match self {
            Self::Unannotated => true,
            Self::PredictedPlddt(ps) => ps.get(idx).copied().is_none_or(|p| p >= 70),
            Self::ExperimentalHalfBFactor(_) => !self.is_mobile_or_disordered_at(exp_z_scores, idx),
        }
    }

    /// Computes Carugo & Argos (1997) within-chain normalized $B'$-factor $z$-scores over `len`
    /// residues iff `self` is [`Self::ExperimentalHalfBFactor`], returning `None` for
    /// [`Self::Unannotated`] and [`Self::PredictedPlddt`].
    #[inline]
    #[must_use]
    pub fn exp_bfactor_z_scores(self, len: usize) -> Option<Vec<f32>> {
        match self {
            Self::ExperimentalHalfBFactor(qs) => {
                Some(compute_experimental_bfactor_z_scores(qs, len))
            }
            Self::Unannotated | Self::PredictedPlddt(_) => None,
        }
    }

    /// Builds the smoothed per-atom predicted-`pLDDT` modeled mask over `atoms` iff `self` is
    /// [`Self::PredictedPlddt`], returning `None` (zero heap allocation) for [`Self::Unannotated`]
    /// and [`Self::ExperimentalHalfBFactor`] (`INV-W9C-PLDDT-SMOOTH-1`).
    ///
    /// Respects `excised_atom_mask`, non-finite $C_\alpha$ coordinates, and `polymer_gap_runs`
    /// boundaries so morphological closing/bridging never crosses cleavage borders, corrupt atoms,
    /// or chain breaks.
    #[must_use]
    pub fn build_predicted_modeled_mask(
        self,
        atoms: &[BackboneResidueAtoms],
        excised_atom_mask: Option<&[bool]>,
        polymer_gap_runs: &[PolymerGapRun],
        min_plddt: u8,
    ) -> Option<Vec<bool>> {
        if !self.is_predicted() {
            return None;
        }
        let n = atoms.len();
        let mut modeled = vec![false; n];
        if n == 0 {
            return Some(modeled);
        }
        let mut low_plddt_finite = vec![false; n];
        for (i, atom) in atoms.iter().enumerate() {
            if excised_atom_mask
                .and_then(|m| m.get(i))
                .copied()
                .unwrap_or(false)
                || !atom.ca.iter().all(|v| v.is_finite())
            {
                continue;
            }
            if self.is_predicted_modeled_at(i, min_plddt) {
                modeled[i] = true;
            } else {
                low_plddt_finite[i] = true;
            }
        }
        let canon_gaps = canonicalize_polymer_gap_runs(polymer_gap_runs, n);
        let mut seg_start = 0usize;
        for gap in canon_gaps.as_ref() {
            let seg_end = usize::from(gap.atom_idx).min(n);
            if seg_start < seg_end {
                smooth_predicted_plddt_modeled_mask(
                    &mut modeled,
                    &low_plddt_finite,
                    seg_start,
                    seg_end,
                );
            }
            seg_start = seg_end.max(seg_start);
        }
        if seg_start < n {
            smooth_predicted_plddt_modeled_mask(&mut modeled, &low_plddt_finite, seg_start, n);
        }
        Some(modeled)
    }
}

/// Shared two-pass $O(N)$ morphological predicted-`pLDDT` mask smoother over `modeled[start..end]`
/// (`INV-W9C-PLDDT-SMOOTH-1`, `INV-W7-3`):
/// 1. **Pass 1 (Non-Cascading Dip Closing, `<= 2 aa`)**: Closes strictly interior `1..=2 aa` runs
///    of `!modeled` whose positions are all finite low-`pLDDT` (`low_plddt_finite[k] == true`),
///    strictly flanked on BOTH sides within `[start..end)` by `modeled == true`, AND where at
///    least one **original** (pre-Pass-1, non-cascading) flanking modeled run has length
///    `> MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA` (`>= 4 aa`). Requiring genuine folded flank support
///    prevents noisy IDR flickers (`<= 3 aa` modeled runs separated by `1..=2 aa` dips) from
///    fusing into false folded spans while still closing isolated interior and domain-edge dips
///    bounded by genuine secondary-structure/folded segments.
/// 2. **Pass 2 (Flicker Bridging, `<= 3 aa`)**: Bridges strictly interior `1..=3 aa` runs of
///    `modeled == true` strictly flanked on BOTH sides within `[start..end)` by remaining unmodeled
///    finite low-`pLDDT` residues (`!modeled && low_plddt_finite`).
///
/// Never closes or bridges across terminal boundaries (`start`/`end`), non-finite `NaN`/`Inf`
/// atoms, unmapped gaps, or excised residues (where `low_plddt_finite == false`).
pub fn smooth_predicted_plddt_modeled_mask(
    modeled: &mut [bool],
    low_plddt_finite: &[bool],
    start: usize,
    end: usize,
) {
    let clamped_end = end.min(modeled.len()).min(low_plddt_finite.len());
    let clamped_start = start.min(clamped_end);

    // Pass 1: non-cascading close of strictly interior 1..=2 aa finite low-pLDDT dips with
    // >= 4 aa original folded flank support on at least one side.
    let mut i = clamped_start;
    let mut prev_orig_modeled_len = 0usize;
    while i < clamped_end {
        if modeled[i] {
            let run_start = i;
            while i < clamped_end && modeled[i] {
                i += 1;
            }
            prev_orig_modeled_len = i - run_start;
            continue;
        }
        let run_start = i;
        let mut all_low_finite = true;
        while i < clamped_end && !modeled[i] {
            if !low_plddt_finite[i] {
                all_low_finite = false;
            }
            i += 1;
        }
        let run_end = i;
        let run_len = run_end - run_start;
        if all_low_finite
            && run_len <= MAX_PREDICTED_PLDDT_DIP_CLOSE_AA
            && prev_orig_modeled_len > 0
            && run_end < clamped_end
            && modeled[run_end]
        {
            let mut k = run_end;
            while k < clamped_end && modeled[k] {
                k += 1;
            }
            let next_orig_modeled_len = k - run_end;
            if prev_orig_modeled_len > MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA
                || next_orig_modeled_len > MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA
            {
                modeled[run_start..run_end].fill(true);
            }
            prev_orig_modeled_len = next_orig_modeled_len;
            i = k;
        } else {
            prev_orig_modeled_len = 0;
        }
    }

    // Pass 2: bridge strictly interior 1..=3 aa modeled flickers flanked by remaining finite
    // low-pLDDT residues (`INV-W7-3`).
    let mut j = clamped_start;
    while j < clamped_end {
        if !modeled[j] {
            j += 1;
            continue;
        }
        let run_start = j;
        while j < clamped_end && modeled[j] {
            j += 1;
        }
        let run_end = j;
        let run_len = run_end - run_start;
        if run_len <= MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA
            && run_start > clamped_start
            && run_end < clamped_end
            && !modeled[run_start - 1]
            && low_plddt_finite[run_start - 1]
            && !modeled[run_end]
            && low_plddt_finite[run_end]
        {
            modeled[run_start..run_end].fill(false);
        }
    }
}

/// Computes Carugo & Argos (1997) within-chain normalized $B'$-factor $z$-scores
/// (`z_i = (B_i - mu_B) / sigma_B`) strictly over the positive subset (`q_i >= 1`,
/// `B_i = 0.5 * q_i` in square angstroms).
///
/// Guards against short or artificially flat temperature-factor chains (`pos_count < 10` or
/// `sigma_B < 1.0` square angstroms) by returning `0.0` across all residues, and assigns `z_i = 0.0`
/// to unannotated/zero-occupancy `q_i == 0` residues.
#[must_use]
pub fn compute_experimental_bfactor_z_scores(half_bfactors: &[u8], len: usize) -> Vec<f32> {
    let mut z_scores = vec![0.0_f32; len];
    let limit = len.min(half_bfactors.len());
    let mut sum_b = 0.0_f64;
    let mut pos_count = 0usize;
    for &q in &half_bfactors[..limit] {
        if q >= 1 {
            sum_b += f64::from(q) * 0.5;
            pos_count += 1;
        }
    }
    if pos_count < 10 {
        return z_scores;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "Chain length pos_count <= 65535 < 2^53 is exact in IEEE-754 f64 mantissa"
    )]
    let inv_n = 1.0 / (pos_count as f64);
    let mean_b = sum_b * inv_n;
    let mut var_sum = 0.0_f64;
    for &q in &half_bfactors[..limit] {
        if q >= 1 {
            let diff = f64::from(q) * 0.5 - mean_b;
            var_sum += diff * diff;
        }
    }
    let std_b = (var_sum * inv_n).sqrt();
    if std_b < 1.0 {
        return z_scores;
    }
    let inv_std = 1.0 / std_b;
    for (z_out, &q) in z_scores[..limit].iter_mut().zip(&half_bfactors[..limit]) {
        if q >= 1 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "q in 1..=255 gives B_i in 0.5..=127.5 and std_b >= 1.0, so |z_i| <= 127.0 fits cleanly in finite f32"
            )]
            {
                *z_out = ((f64::from(q) * 0.5 - mean_b) * inv_std) as f32;
            }
        }
    }
    z_scores
}

/// Masks predicted-structure residues with decoded `pLDDT < 50` (Jumper et al. 2021 disorder
/// threshold, matching `unmodeled_3d_spans`) to non-finite coordinates while preserving exact
/// slice length and residue indexing (`INV-PREDICTED-PARTNER-PLDDT-GUARD-2`).
///
/// Zero-allocation (`Cow::Borrowed`) on experimental structures (`ExperimentalHalfBFactor`),
/// unannotated models (`Unannotated`), and predicted chains with zero `pLDDT < 50` residues.
/// Missing/unannotated sentinel bytes (`> 100`, e.g. `255`) and out-of-bounds indices fail safe
/// to retained coordinates.
#[must_use]
pub fn mask_low_plddt_backbone_atoms<'a>(
    atoms: &'a [BackboneResidueAtoms],
    quality: PerResidue3dQuality<'_>,
) -> Cow<'a, [BackboneResidueAtoms]> {
    if !quality.is_predicted()
        || !(0..atoms.len()).any(|idx| quality.is_predicted_low_plddt_at(idx))
    {
        return Cow::Borrowed(atoms);
    }
    let mut masked = atoms.to_vec();
    for (idx, atom) in masked.iter_mut().enumerate() {
        if quality.is_predicted_low_plddt_at(idx) {
            atom.n = [f32::NAN; 3];
            atom.ca = [f32::NAN; 3];
            atom.c = [f32::NAN; 3];
            atom.o = [f32::NAN; 3];
            atom.cb = [f32::NAN; 3];
        }
    }
    Cow::Owned(masked)
}

/// Canonical Q3 secondary-structure character (`'H'` helix, `'E'` sheet, `'C'` coil/turn).
#[inline]
#[must_use]
pub const fn dssp_q3_char(state: pvault_core::types::SecondaryStructure) -> char {
    match state {
        pvault_core::types::SecondaryStructure::Helix => 'H',
        pvault_core::types::SecondaryStructure::Sheet => 'E',
        pvault_core::types::SecondaryStructure::Turn
        | pvault_core::types::SecondaryStructure::Loop => 'C',
    }
}

/// Formats compact, deterministic per-residue 3D structural context (`"core,E,pLDDT=96"`,
/// `"surf,H,B=18.5"`, `"bnd,C"`) from exact already-computed `HSE-up`, Kabsch–Sander DSSP Q3,
/// and modality-pure [`PerResidue3dQuality`] (`INV-W2A-SCI-EXACTNESS-5`).
#[must_use]
pub fn format_residue_site_context(
    hse_up: u8,
    dssp: pvault_core::types::SecondaryStructure,
    quality: PerResidue3dQuality<'_>,
    atom_idx: usize,
) -> String {
    use core::fmt::Write as _;
    use pvault_core::epistasis::ResidueBurialClass;

    let burial = match ResidueBurialClass::from_hse_up(u16::from(hse_up)) {
        ResidueBurialClass::Surface => "surf",
        ResidueBurialClass::Boundary => "bnd",
        ResidueBurialClass::Core => "core",
    };
    let ss = dssp_q3_char(dssp);
    let mut out = String::with_capacity(20);
    let _ = write!(out, "{burial},{ss}");
    match quality {
        PerResidue3dQuality::Unannotated => {}
        PerResidue3dQuality::PredictedPlddt(_) => {
            if let Some(plddt) = quality.decoded_predicted_plddt_at(atom_idx) {
                let _ = write!(out, ",pLDDT={plddt}");
            }
        }
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            if let Some(&q) = qs.get(atom_idx)
                && q > 0
            {
                let b_factor = f32::from(q) * 0.5;
                let _ = write!(out, ",B={b_factor:.1}");
            }
        }
    }
    out
}
