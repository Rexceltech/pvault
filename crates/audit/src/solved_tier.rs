//! Single Source of Truth for Experimental PDB Solved-Template Tier Classification
//! (`pvault_audit::solved_tier`, `INV-W9-SOLVED-TIER-BIDIR-4`).
//!
//! Consolidates all monomer, multimer, Phase-B catalog, and Stage-5 novelty `AlreadySolved`
//! thresholds into one pure bidirectional rule:
//! - Strictly experimental PDB (`is_experimental == true`)
//! - `pct_id_1d >= 95`
//! - `cov_query_pct >= 80`
//! - `cov_target_pct >= 80`

/// Cohesive 3-byte bidirectional sequence-identity and coverage metrics for a template alignment.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct TemplateCoverageMetrics {
    pub(crate) pct_id_1d: u8,
    pub(crate) cov_query_pct: u8,
    pub(crate) cov_target_pct: u8,
}

impl TemplateCoverageMetrics {
    /// Constructs a new [`TemplateCoverageMetrics`] clamping all percentages to `0..=100`.
    #[inline]
    #[must_use]
    pub(crate) const fn new(pct_id_1d: u8, cov_query_pct: u8, cov_target_pct: u8) -> Self {
        Self {
            pct_id_1d: if pct_id_1d > 100 { 100 } else { pct_id_1d },
            cov_query_pct: if cov_query_pct > 100 {
                100
            } else {
                cov_query_pct
            },
            cov_target_pct: if cov_target_pct > 100 {
                100
            } else {
                cov_target_pct
            },
        }
    }

    /// Builds bidirectional coverage metrics directly from a [`pvault_query::service::P3dStructuralSearchHitDto`].
    #[inline]
    #[must_use]
    pub(crate) const fn from_p3d_hit(
        hit: &pvault_query::service::P3dStructuralSearchHitDto,
    ) -> Self {
        Self::new(hit.pct_id_1d, hit.cov_query, hit.cov_target)
    }
}

/// Closed 1-byte experimental PDB solved-status tier (`INV-W9-SOLVED-TIER-BIDIR-4`).
///
/// Ordered so [`Self::AlreadySolved`] (`0`) strictly outranks [`Self::HomologTemplateKnown`] (`1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum SolvedTemplateTier {
    /// Experimental PDB match meeting all three bidirectional exact-solved bars:
    /// `pct_id_1d >= 95 && cov_query_pct >= 80 && cov_target_pct >= 80`.
    AlreadySolved = 0,
    /// Experimental homolog or partial-coverage template below the bidirectional solved bar.
    HomologTemplateKnown = 1,
}

const _: () = assert!(core::mem::size_of::<SolvedTemplateTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SolvedTemplateTier>>() == 1);

impl SolvedTemplateTier {
    /// Minimum aligned 1D identity (`95%`) required for [`Self::AlreadySolved`].
    pub(crate) const MIN_PCT_ID_1D: u8 = 95;
    /// Minimum query coverage (`80%`) required for [`Self::AlreadySolved`].
    pub(crate) const MIN_COV_QUERY_PCT: u8 = 80;
    /// Minimum template target coverage (`80%`) required for [`Self::AlreadySolved`].
    pub(crate) const MIN_COV_TARGET_PCT: u8 = 80;

    /// Classifies an experimental vs. non-experimental template alignment into [`Self`].
    #[inline]
    #[must_use]
    pub(crate) const fn classify(is_experimental: bool, metrics: TemplateCoverageMetrics) -> Self {
        if is_experimental
            && metrics.pct_id_1d >= Self::MIN_PCT_ID_1D
            && metrics.cov_query_pct >= Self::MIN_COV_QUERY_PCT
            && metrics.cov_target_pct >= Self::MIN_COV_TARGET_PCT
        {
            Self::AlreadySolved
        } else {
            Self::HomologTemplateKnown
        }
    }

    /// Convenience classifier for callers that have already verified `is_experimental == true`.
    #[inline]
    #[must_use]
    pub(crate) const fn classify_experimental(metrics: TemplateCoverageMetrics) -> Self {
        Self::classify(true, metrics)
    }

    /// Returns `true` iff this tier is [`Self::AlreadySolved`].
    #[inline]
    #[must_use]
    pub(crate) const fn is_already_solved(self) -> bool {
        matches!(self, Self::AlreadySolved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solved_template_tier_enforces_bidirectional_95_80_80_rule() {
        let exact = TemplateCoverageMetrics::new(95, 80, 80);
        assert_eq!(
            SolvedTemplateTier::classify(true, exact),
            SolvedTemplateTier::AlreadySolved
        );
        // Predicted structure never qualifies as AlreadySolved.
        assert_eq!(
            SolvedTemplateTier::classify(false, TemplateCoverageMetrics::new(100, 100, 100)),
            SolvedTemplateTier::HomologTemplateKnown
        );
        // 88% ID rat 4MT2 for human MT2 -> HomologTemplateKnown.
        assert_eq!(
            SolvedTemplateTier::classify(true, TemplateCoverageMetrics::new(88, 100, 100)),
            SolvedTemplateTier::HomologTemplateKnown
        );
        // 36% target cov 4QK3 for CA2 1..98 -> HomologTemplateKnown.
        assert_eq!(
            SolvedTemplateTier::classify(true, TemplateCoverageMetrics::new(100, 96, 36)),
            SolvedTemplateTier::HomologTemplateKnown
        );
        // 79% query cov -> HomologTemplateKnown.
        assert_eq!(
            SolvedTemplateTier::classify(true, TemplateCoverageMetrics::new(100, 79, 100)),
            SolvedTemplateTier::HomologTemplateKnown
        );
        assert!(SolvedTemplateTier::AlreadySolved < SolvedTemplateTier::HomologTemplateKnown);
    }
}
