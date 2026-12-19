//! Single Source of Truth for Experimental PDB Solved-Template Tier Classification
//! (`pvault_audit::solved_tier`, `INV-W9-SOLVED-TIER-BIDIR-4`, `INV-W15A-EXACT-100-SOLVED-3`).
//!
//! Consolidates all monomer, multimer, Phase-B catalog, and Stage-5 novelty `AlreadySolved`
//! thresholds into one pure bidirectional rule:
//! - Strictly experimental PDB (`is_experimental == true`)
//! - Exact `100%` sequence identity over the aligned span (`pct_id_1d == 100`, zero mismatches,
//!   zero internal alignment gaps, zero ambiguous `X` matches)
//! - `cov_query_pct >= 80`
//! - `cov_target_pct >= 80`
//!
//! Separately exposes [`MonomerFullCoverageTier`] (`ExactSolved100 < HighIdFullCoverage95 < OtherHomolog`)
//! so `95–99%`-ID full-length experimental monomer templates still outrank `< 80%`-coverage partial
//! crystal fragments during template selection without elevating `novelty_status` to `AlreadySolved`.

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

    /// Computes exact non-rounding 1D percent identity from a
    /// [`pvault_query::service::P3dStructuralSearchHitDto`] (`INV-W15A-EXACT-100-SOLVED-3`).
    ///
    /// Guarantees `<= 99` whenever `mismatches_1d > 0`, `gap_opens > 0`, or (`aln_len > 0` and
    /// `matches_1d < aln_len`), ensuring a single substitution (e.g. `259/260 = 99.6%`) or
    /// internal indel can never round to `100` and falsely trigger `AlreadySolved`.
    #[inline]
    #[must_use]
    pub(crate) const fn exact_hit_pct_id_1d(
        hit: &pvault_query::service::P3dStructuralSearchHitDto,
    ) -> u8 {
        let clamped = if hit.pct_id_1d > 100 {
            100
        } else {
            hit.pct_id_1d
        };
        let has_imperfection = hit.mismatches_1d > 0
            || hit.gap_opens > 0
            || (hit.aln_len > 0 && (hit.matches_1d as u32) < hit.aln_len);
        let bounded = if hit.aln_len > 0 {
            let gapped = pvault_core::search::align_dp::gapped_alignment_pct_id(
                hit.matches_1d as usize,
                hit.aln_len as usize,
            );
            if gapped < clamped { gapped } else { clamped }
        } else {
            clamped
        };
        if has_imperfection && bounded >= 100 {
            99
        } else {
            bounded
        }
    }

    /// Builds bidirectional coverage metrics directly from a [`pvault_query::service::P3dStructuralSearchHitDto`].
    #[inline]
    #[must_use]
    pub(crate) const fn from_p3d_hit(
        hit: &pvault_query::service::P3dStructuralSearchHitDto,
    ) -> Self {
        Self::new(
            Self::exact_hit_pct_id_1d(hit),
            hit.cov_query,
            hit.cov_target,
        )
    }
}

/// Closed 1-byte experimental PDB solved-status tier (`INV-W9-SOLVED-TIER-BIDIR-4`,
/// `INV-W15A-EXACT-100-SOLVED-3`).
///
/// Ordered so [`Self::AlreadySolved`] (`0`) strictly outranks [`Self::HomologTemplateKnown`] (`1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum SolvedTemplateTier {
    /// Experimental PDB match meeting all three bidirectional exact-solved bars:
    /// exact `pct_id_1d == 100` (zero mismatches/gaps/X), `cov_query_pct >= 80`, `cov_target_pct >= 80`.
    AlreadySolved = 0,
    /// Experimental homolog, mutant (`< 100%` ID), or partial-coverage template below the exact-solved bar.
    HomologTemplateKnown = 1,
}

const _: () = assert!(core::mem::size_of::<SolvedTemplateTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SolvedTemplateTier>>() == 1);

impl SolvedTemplateTier {
    /// Exact aligned 1D identity (`100%`, zero mismatches/gaps) required for [`Self::AlreadySolved`].
    pub(crate) const MIN_PCT_ID_1D: u8 = 100;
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

/// Closed 1-byte monomer template coverage-promotion tier (`INV-W15A-EXACT-100-SOLVED-3`).
///
/// Decouples full-length high-identity (`95–99%`) monomer template ranking & Phase-C coverage
/// promotion over partial (`< 80%`) crystal fragments from exact `100%` [`SolvedTemplateTier::AlreadySolved`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MonomerFullCoverageTier {
    /// Exact `100%` ID, `>= 80%` bidirectional coverage experimental PDB (1:1 with `AlreadySolved`).
    ExactSolved100 = 1,
    /// High-identity (`95..=99%` ID), `>= 80%` bidirectional coverage experimental PDB
    /// (`HomologTemplateKnown` for novelty, still promoted over `< 80%`-cov partial fragments).
    HighIdFullCoverage95 = 2,
    /// All other experimental homologs or partial-coverage templates.
    OtherHomolog = 3,
}

const _: () = assert!(core::mem::size_of::<MonomerFullCoverageTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MonomerFullCoverageTier>>() == 1);

impl MonomerFullCoverageTier {
    /// Minimum 1D identity (`95%`) for high-identity full-length monomer coverage promotion.
    pub(crate) const HIGH_ID_FULL_COVERAGE_MIN_PCT_ID: u8 = 95;

    /// Classifies an experimental monomer alignment into [`Self`].
    #[inline]
    #[must_use]
    pub(crate) const fn classify_experimental(metrics: TemplateCoverageMetrics) -> Self {
        if metrics.cov_query_pct >= SolvedTemplateTier::MIN_COV_QUERY_PCT
            && metrics.cov_target_pct >= SolvedTemplateTier::MIN_COV_TARGET_PCT
        {
            if metrics.pct_id_1d >= SolvedTemplateTier::MIN_PCT_ID_1D {
                Self::ExactSolved100
            } else if metrics.pct_id_1d >= Self::HIGH_ID_FULL_COVERAGE_MIN_PCT_ID {
                Self::HighIdFullCoverage95
            } else {
                Self::OtherHomolog
            }
        } else {
            Self::OtherHomolog
        }
    }

    /// Returns `true` iff this monomer template meets full-length high-identity promotion (`>= 95%`,
    /// `>= 80%` bidirectional coverage).
    #[inline]
    #[must_use]
    pub(crate) const fn is_full_coverage_high_id(self) -> bool {
        matches!(self, Self::ExactSolved100 | Self::HighIdFullCoverage95)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solved_template_tier_enforces_exact_100_80_80_rule() {
        let exact = TemplateCoverageMetrics::new(100, 80, 80);
        assert_eq!(
            SolvedTemplateTier::classify(true, exact),
            SolvedTemplateTier::AlreadySolved
        );
        assert_eq!(
            MonomerFullCoverageTier::classify_experimental(exact),
            MonomerFullCoverageTier::ExactSolved100
        );
        // 95-99% mutant NEVER qualifies as AlreadySolved, while retaining HighIdFullCoverage95 promotion.
        for pct in [95u8, 98, 99] {
            let mutant = TemplateCoverageMetrics::new(pct, 100, 100);
            assert_eq!(
                SolvedTemplateTier::classify(true, mutant),
                SolvedTemplateTier::HomologTemplateKnown
            );
            assert_eq!(
                MonomerFullCoverageTier::classify_experimental(mutant),
                MonomerFullCoverageTier::HighIdFullCoverage95
            );
        }
        // Predicted structure never qualifies as AlreadySolved.
        assert_eq!(
            SolvedTemplateTier::classify(false, TemplateCoverageMetrics::new(100, 100, 100)),
            SolvedTemplateTier::HomologTemplateKnown
        );
        // 88% ID rat 4MT2 for human MT2 -> HomologTemplateKnown + OtherHomolog.
        let rat = TemplateCoverageMetrics::new(88, 100, 100);
        assert_eq!(
            SolvedTemplateTier::classify(true, rat),
            SolvedTemplateTier::HomologTemplateKnown
        );
        assert_eq!(
            MonomerFullCoverageTier::classify_experimental(rat),
            MonomerFullCoverageTier::OtherHomolog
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
        assert!(
            MonomerFullCoverageTier::ExactSolved100 < MonomerFullCoverageTier::HighIdFullCoverage95
        );
        assert!(
            MonomerFullCoverageTier::HighIdFullCoverage95 < MonomerFullCoverageTier::OtherHomolog
        );
    }

    #[test]
    fn exact_hit_pct_id_1d_never_rounds_single_substitution_or_gap_to_100() {
        let mut hit = crate::tests::fixtures::make_pdb_hit(1, "2FOU_A", 260);
        hit.pct_id_1d = 100;
        hit.cov_query = 100;
        hit.cov_target = 100;
        // Single point mutation on 260-aa protein (`259/260 = 99.615%`) even if upstream rounded pct_id_1d to 100:
        hit.aln_len = 260;
        hit.matches_1d = 259;
        hit.mismatches_1d = 1;
        hit.gap_opens = 0;
        let m_sub = TemplateCoverageMetrics::from_p3d_hit(&hit);
        assert_eq!(m_sub.pct_id_1d, 99);
        assert_eq!(
            SolvedTemplateTier::classify_experimental(m_sub),
            SolvedTemplateTier::HomologTemplateKnown
        );

        // Single substitution on 300-aa protein (`299/300 = 99.667%`) must stay 99, never 100.
        hit.aln_len = 300;
        hit.matches_1d = 299;
        hit.mismatches_1d = 1;
        assert_eq!(TemplateCoverageMetrics::exact_hit_pct_id_1d(&hit), 99);

        // Internal 3-aa deletion (`CA2 del94-96`: 257 matches over 260 gapped columns, 1 gap open) -> <= 98.
        hit.aln_len = 260;
        hit.matches_1d = 257;
        hit.mismatches_1d = 0;
        hit.gap_opens = 1;
        let m_del = TemplateCoverageMetrics::from_p3d_hit(&hit);
        assert_eq!(m_del.pct_id_1d, 98);
        assert_eq!(
            SolvedTemplateTier::classify_experimental(m_del),
            SolvedTemplateTier::HomologTemplateKnown
        );

        // Exact 260/260 match with 0 mismatches & 0 gaps -> 100 -> AlreadySolved.
        hit.aln_len = 260;
        hit.matches_1d = 260;
        hit.mismatches_1d = 0;
        hit.gap_opens = 0;
        let m_exact = TemplateCoverageMetrics::from_p3d_hit(&hit);
        assert_eq!(m_exact.pct_id_1d, 100);
        assert_eq!(
            SolvedTemplateTier::classify_experimental(m_exact),
            SolvedTemplateTier::AlreadySolved
        );
    }
}
