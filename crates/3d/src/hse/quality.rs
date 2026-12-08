//! Modality-pure per-residue 3D coordinate quality track (`PerResidue3dQuality`) and Carugo &
//! Argos (1997) within-chain normalized $B'$-factor $z$-scores (`RM-120`, `INV-W7-2`).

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
    /// active `DisorderOverlayPolicy` floor, e.g., `50` on globular models or `70` on
    /// `NonGlobularExtended` AFDB chains like `Tau P10636`). Always returns `false` on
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
