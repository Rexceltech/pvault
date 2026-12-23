//! Exhaustive Evaluation Outcome ADTs (`pvault_audit::chain_eval::outcomes`).
//!
//! Closed, exhaustive ADTs that make contradictory audit states unrepresentable at compile time
//! (`INV-W0-3`, `INV-W0-4`, `INV-W3-1`).

use super::domain_cover::fitness_guards::{InternalConservationDefect, TradeoffConservationSignal};
use crate::cys_partition::RedoxCxxcScope;
use crate::dto::ChainSurfaceAuditDto;
use crate::linkers_orthologs::ChainVaultAnnotations;
use crate::surface_and_rescue::CLADE_MIN_NEFF;
#[cfg(test)]
use pvault_3d::GlobularFoldAuthority;
use pvault_core::biophysics::ConstructCompartmentIntent;
#[cfg(test)]
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, CleavageMatureProfileDto, DetectedTerminalTagDto, TerminalTagKind,
};
use pvault_core::epistasis::{ConstructFitnessSummary, PairwiseIndelIdentity};
use pvault_core::types::{CentroidCol0, ConstructPos1, ConstructSpan1, Residue};
use pvault_query::reader::CladeConservationProfile;

/// Stack-`Copy` per-chain Bayesian glass-box posterior evidence carrier threaded from
/// `chain_eval/` into `diagnostics/` (`RM-128` Phase 2B, `INV-AUDIT-BAYESIAN-CALIBRATION-1`,
/// `INV-PVTOPO-NTERM-SSOT`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct ChainBayesianEvidence {
    /// Probabilistic N-terminal SP/TM1 evidence with explicit predictor provenance strictly when
    /// evaluated under `Predicted`/`NeuralPredicted` provenance without upstream deterministic
    /// `.pdom`/3D-disulfide or cytoplasmic SP retraction (`None` for `Curated` or retracted SPs).
    pub(crate) nterm_topology: Option<pvault_core::biophysics::NtermTopologyEvidence>,
    /// Governing N-terminal & TM topology predictor provenance (`Pvtopo01V3` whenever the spine
    /// evaluated `PVTOPO01 v2`, else `SignalpHmm`) driving Stage-4 diagnostic prose.
    pub(crate) topology_predictor_source: pvault_core::biophysics::NtermEvidenceSource,
    /// Strongest retained transmembrane helix posterior on this chain (incorporating Hessa
    /// `ΔG_app`, multi-pass cooperative stabilization, and any 3D lipid-belt/globular-domain terms).
    pub(crate) strongest_tm_helix: Option<pvault_core::biophysics::TmHelixPosterior>,
}

/// Closed Stage-3 3D structural regime finalized once after Stage 3.1/3.2 and consumed by Stage-4
/// positive-precondition `Pass` gating (`INV-AUDIT-STAGE-SSOT-4`).
#[cfg(test)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum Structural3dRegime {
    #[default]
    UnmodeledNo3d,
    AllDisordered3d,
    SeveredGlobularCore,
    IntactFolded3d {
        folded_surface_residues: u16,
        authority: GlobularFoldAuthority,
    },
}

#[cfg(test)]
impl Structural3dRegime {
    /// Derives [`Self`] once from Stage-3 surface audit, domain completeness, and fold authority.
    ///
    /// Checks `domain_completeness.is_truncated()` **strictly before** `!has_surface_audit` so
    /// apo/no-3D `.pdom`-truncated constructs still resolve to [`Self::SeveredGlobularCore`]
    /// rather than [`Self::UnmodeledNo3d`].
    #[must_use]
    pub(crate) const fn resolve(
        has_surface_audit: bool,
        folded_surface_residues: u16,
        domain_completeness: DomainCompleteness,
        fold_authority: Option<GlobularFoldAuthority>,
    ) -> Self {
        if domain_completeness.is_truncated() {
            return Self::SeveredGlobularCore;
        }
        if !has_surface_audit {
            return Self::UnmodeledNo3d;
        }
        let authority = match fold_authority {
            Some(a) => a,
            None => GlobularFoldAuthority::GlobularCompact,
        };
        if folded_surface_residues == 0
            || matches!(authority, GlobularFoldAuthority::NonGlobularExtended)
        {
            Self::AllDisordered3d
        } else {
            Self::IntactFolded3d {
                folded_surface_residues,
                authority,
            }
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn is_intact_folded_with_surface(self) -> bool {
        matches!(
            self,
            Self::IntactFolded3d {
                folded_surface_residues: 1..,
                ..
            }
        )
    }
}

/// Closed 1-byte evaluation bounds selector for raw 3D surface/cysteine audits
/// (`INV-AUDIT-STAGE-SSOT-2`), shared across BOTH `surface_and_rescue.rs` entry points so raw
/// `surface_audit` NEVER evaluates an internal TM-sliced tail.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SurfaceEvalBounds {
    /// Evaluate the full submitted construct span (`1..=seq_len`).
    #[default]
    FullSubmitted = 0,
    /// Evaluate strictly the mature post-signal-peptide span (`(sp_end + 1)..=seq_len`) when a
    /// cleaved native N-terminal secretory signal peptide is present.
    MaturePostSp = 1,
}

const _: () = assert!(core::mem::size_of::<SurfaceEvalBounds>() == 1);

impl SurfaceEvalBounds {
    #[inline]
    #[must_use]
    pub(crate) const fn from_has_signal_peptide(has_signal_peptide: bool) -> Self {
        if has_signal_peptide {
            Self::MaturePostSp
        } else {
            Self::FullSubmitted
        }
    }
}

/// Closed 1-byte severity verdict for scored evolutionary mutational `ΔE` fitness
/// (`INV-W3-1`, `INV-W4A-3`, Hopf et al. 2017).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum FitnessVerdict {
    /// Finite `delta_e_total >= -1.0` without buried-core/ultraconserved deletion, or non-finite sentinel.
    #[default]
    NeutralOrBeneficial = 0,
    /// Negative `delta_e_total < -1.0` without verified parent-anchored destructive evidence
    /// (natural ortholog conservative drift; lockstep `effect_class == None`, 0 warnings).
    DeleteriousInfo = 1,
    /// Deleterious mutational fitness under verified parent anchoring or ultraconserved/buried-core
    /// defect (`effect_class.is_some_and(MutationalEffectClass::is_deleterious)`); emits
    /// `EVOLUTIONARY_FITNESS_DESTABILIZING` (`Warning`).
    DeleteriousWarning = 2,
}

const _: () = assert!(core::mem::size_of::<FitnessVerdict>() == 1);
const _: () = assert!(core::mem::size_of::<Option<FitnessVerdict>>() == 1);

impl FitnessVerdict {
    /// Derives the lockstep [`Self`] verdict from a finalized [`ConstructFitnessSummary`]
    /// (`INV-W4A-3`).
    #[inline]
    #[must_use]
    pub(crate) fn from_evaluated_summary(summary: &ConstructFitnessSummary) -> Self {
        if !summary.delta_e_total.is_finite() {
            return Self::NeutralOrBeneficial;
        }
        if summary
            .effect_class
            .is_some_and(pvault_core::epistasis::MutationalEffectClass::is_deleterious)
        {
            Self::DeleteriousWarning
        } else if summary.delta_e_total < -1.0 {
            Self::DeleteriousInfo
        } else {
            Self::NeutralOrBeneficial
        }
    }
}

/// Closed 1-byte discriminator explaining why a clade evaluation abstained into
/// [`CladeEvalOutcome::ShallowClade`] (`INV-W4A-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ShallowCladeReason {
    /// Singleton or low-diversity clade (`aligned_homologs < 2`, non-finite `Neff`, or `Neff <= 1.5`).
    #[default]
    SingletonOrLowNeff = 0,
    /// Low-identity twilight-zone hit (`aligned_pct_id < 40.0%`; Rost 1999 / Sander & Schneider 1991)
    /// lacking uniform deep clade support (`aligned_neff < 5.0 || aligned_homologs < 5`).
    TwilightZoneShallowClade = 1,
    /// Engineered / synthetic construct cluster (`TaxId 32630`/`32644`/`28384` or `.pvtax`
    /// synthetic descendants) lacking natural homologous clades (`INV-4`, `Gap 2.5`).
    SyntheticOrEngineeredCluster = 2,
}

const _: () = assert!(core::mem::size_of::<ShallowCladeReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ShallowCladeReason>>() == 1);

/// Closed 8-byte domain completeness ADT (`INV-W3-1`, `INV-2`).
///
/// Primary authority is Phase 0B `PVDOM23` canonical Pfam length bounds (`TruncatedPdom`),
/// complemented by an interior DSSP secondary-structure deletion check (`InteriorSseDeletion`)
/// and a strictly monotonic DOMAK-partitioned template coverage fallback (`TruncatedTemplateFallback`)
/// strictly when `.pdom` canonical bounds are absent.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum DomainCompleteness {
    Complete,
    TruncatedPdom {
        mapped_aa: u16,
        family_p10_aa: u16,
        family_p50_aa: u16,
        /// `true` when the truncation fired against a near-exact (`>= 85%` identity) canonical
        /// reference sequence (e.g., `GFP 1..120` vs `P42212` `PF01353`), where Pfam fragment
        /// `p10` values must NOT excuse a severed core against `family_p50_aa`.
        near_exact: bool,
    },
    InteriorSseDeletion {
        deleted_ss_aa: u16,
        deleted_run_aa: u16,
    },
    TruncatedTemplateFallback {
        retained_aa: u16,
        domain_aa: u16,
    },
    #[default]
    NotApplicable,
}

const _: () = assert!(core::mem::size_of::<DomainCompleteness>() <= 8);

impl DomainCompleteness {
    /// Returns `true` iff any truncation/deletion regime was detected.
    #[inline]
    #[must_use]
    pub(crate) const fn is_truncated(self) -> bool {
        matches!(
            self,
            Self::TruncatedPdom { .. }
                | Self::InteriorSseDeletion { .. }
                | Self::TruncatedTemplateFallback { .. }
        )
    }

    /// Returns `true` iff this truncation represents a severe globular domain excision warranting
    /// `TRUNCATED_GLOBULAR_DOMAIN` conflict emission and `structure_3d: "partial"` coverage
    /// downgrade (`INV-W8-8`).
    ///
    /// Guards `TruncatedPdom` against natural shorter isoforms sitting near the family's natural
    /// 10th-percentile length (`mapped_aa >= 85% * family_p10_aa`, e.g., wild-type `KINB3_ARATH`
    /// `106 aa` vs `p10 = 114 aa` in a bimodal `114..289 aa` `SnRK1` beta cluster), while firing
    /// cleanly on genuinely severed cores (`GFP 1..120`, `InteriorSseDeletion`,
    /// `TruncatedTemplateFallback`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_severe_globular_truncation(self) -> bool {
        match self {
            Self::InteriorSseDeletion { .. } | Self::TruncatedTemplateFallback { .. } => true,
            Self::TruncatedPdom {
                mapped_aa,
                family_p10_aa,
                family_p50_aa,
                near_exact,
            } => {
                if near_exact {
                    (mapped_aa as usize).saturating_mul(100)
                        < (family_p50_aa as usize).saturating_mul(80)
                } else if family_p10_aa > 0 {
                    (mapped_aa as usize).saturating_mul(100)
                        < (family_p10_aa as usize).saturating_mul(85)
                } else {
                    (mapped_aa as usize).saturating_mul(100)
                        < (family_p50_aa as usize).saturating_mul(70)
                }
            }
            Self::Complete | Self::NotApplicable => false,
        }
    }
}

/// Proof token attesting that clade evolutionary depth meets the uniform floor
/// (`neff.is_finite() && neff >= CLADE_MIN_NEFF (5.0) && sampled_rows >= 5`) required before
/// trusting evolutionary conservation, twilight-zone matching, and `SERp` signals (`INV-W3-1`,
/// `INV-W4A-7`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct DeepCladeEvidence {
    neff: f32,
    sampled_rows: usize,
}

const _: () = assert!(core::mem::size_of::<DeepCladeEvidence>() <= 16);

impl DeepCladeEvidence {
    /// Minimum sampled homolog rows required alongside `CLADE_MIN_NEFF` (`5.0`).
    pub(crate) const MIN_SAMPLED_ROWS: usize = 5;

    /// Constructs a [`Self`] proof token strictly when `neff.is_finite() && neff >= 5.0` and
    /// `sampled_rows >= 5`.
    #[inline]
    #[must_use]
    pub(crate) fn try_new(neff: f32, sampled_rows: usize) -> Option<Self> {
        if neff.is_finite() && neff >= CLADE_MIN_NEFF && sampled_rows >= Self::MIN_SAMPLED_ROWS {
            Some(Self { neff, sampled_rows })
        } else {
            None
        }
    }
}

/// Closed 1-byte authority level of a [`ReferenceAnchor`] (`INV-P0-1-VEP-TEMPLATE-AUTHORITY-1`).
///
/// Strictly separates user-supplied explicit wild-type `parent` anchors from explicit cluster pins
/// and unanchored clade/template references so a `.p3d` [`ReferenceAnchor::StructureTemplate`]
/// can never carry `ExplicitParent` authority or format as `"Parent-anchored"` at compile time.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum AnchorAuthority {
    /// User explicitly supplied `--parent` / `parent`.
    ExplicitParent = 1,
    /// User explicitly supplied `--cluster-id` / `--family`, backed by an MSA cluster reference.
    ExplicitCluster = 2,
    /// Auto-matched clade centroid/member or `.p3d` structural template without an explicit parent.
    Unanchored = 3,
}

const _: () = assert!(core::mem::size_of::<AnchorAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AnchorAuthority>>() == 1);

/// Closed provenance of the evolutionary or structural reference sequence used for mutational `ΔE`
/// fitness scoring and coverage/identity abstention diagnostics (`INV-P0-2-FITNESS-LOCKSTEP-SORT`,
/// `INV-P2-1-ANCHOR-TRUTHFULNESS`, `INV-PR3-ANCHOR-COMPILE-TIME-1`,
/// `INV-P0-1-MPNN-TEMPLATE-AUTHORITY-1`).
///
/// Strictly separates user-supplied explicit WT parents, exact vault members, cluster centroids,
/// matched cluster members so `Pvvep3dOnly` (explicit-parent anchored) never prints
/// `"cluster centroid"` or cites `"Hopf et al., 2017"` at compile time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReferenceAnchor {
    /// User-supplied wild-type `parent` (vault accession, `.p3d` chain accession, or raw/FASTA seq).
    ExplicitParent { label: String },
    /// Exact match to a wild-type member inside the active vault cluster.
    ExactVaultMember {
        accession: Option<String>,
        centroid_acc: Option<String>,
        explicit_cluster: bool,
    },
    /// Explicit `--cluster-id` / `--family` cluster centroid.
    ExplicitClusterCentroid { centroid_acc: Option<String> },
    /// Auto-matched clade cluster centroid (unanchored query).
    AutoClusterCentroid { centroid_acc: Option<String> },
    /// Non-exact high-identity member inside a cluster whose centroid may be distinct.
    MatchedClusterMember {
        member_acc: Option<String>,
        centroid_acc: Option<String>,
        explicit_cluster: bool,
    },
}

impl ReferenceAnchor {
    #[inline]
    #[must_use]
    pub(crate) const fn authority(&self) -> AnchorAuthority {
        match self {
            Self::ExplicitParent { .. } => AnchorAuthority::ExplicitParent,
            Self::ExplicitClusterCentroid { .. } => AnchorAuthority::ExplicitCluster,
            Self::AutoClusterCentroid { .. } => AnchorAuthority::Unanchored,
            Self::ExactVaultMember {
                explicit_cluster, ..
            }
            | Self::MatchedClusterMember {
                explicit_cluster, ..
            } => {
                if *explicit_cluster {
                    AnchorAuthority::ExplicitCluster
                } else {
                    AnchorAuthority::Unanchored
                }
            }
        }
    }

    #[inline]
    #[must_use]
    fn centroid_accession(&self) -> Option<&str> {
        match self {
            Self::ExplicitParent { .. } => None,
            Self::ExplicitClusterCentroid { centroid_acc }
            | Self::AutoClusterCentroid { centroid_acc }
            | Self::ExactVaultMember { centroid_acc, .. }
            | Self::MatchedClusterMember { centroid_acc, .. } => {
                centroid_acc.as_deref().filter(|s| !s.is_empty())
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn format_score_reference_label(&self) -> String {
        match self {
            Self::ExplicitParent { label } => {
                let trimmed = label.trim();
                if trimmed.is_empty() {
                    "explicit parent".to_owned()
                } else {
                    format!("parent '{trimmed}'")
                }
            }
            Self::ExplicitClusterCentroid { centroid_acc }
            | Self::AutoClusterCentroid { centroid_acc } => {
                format_acc_label("cluster centroid", centroid_acc.as_deref())
            }
            Self::ExactVaultMember {
                accession,
                centroid_acc,
                ..
            }
            | Self::MatchedClusterMember {
                member_acc: accession,
                centroid_acc,
                ..
            } => {
                if let Some(m) = accession.as_deref().filter(|s| !s.is_empty()) {
                    let is_same_as_centroid = centroid_acc
                        .as_deref()
                        .is_some_and(|c| c.eq_ignore_ascii_case(m));
                    if is_same_as_centroid {
                        format!("cluster centroid '{m}'")
                    } else {
                        format!("cluster member '{m}'")
                    }
                } else {
                    format_acc_label("cluster centroid", centroid_acc.as_deref())
                }
            }
        }
    }

    /// Formats the reference label for `AbstainedLowCoverage` (`INV-P2-1-ANCHOR-TRUTHFULNESS`,
    /// `INV-PR3-ANCHOR-COMPILE-TIME-1`). Never mislabels a `.p3d` template or non-centroid matched
    /// member as the cluster centroid.
    #[inline]
    #[must_use]
    pub(crate) fn format_coverage_centroid_label(&self) -> String {
        match self {
            Self::ExplicitParent { .. } => self.format_score_reference_label(),
            Self::ExactVaultMember {
                accession: Some(m), ..
            }
            | Self::MatchedClusterMember {
                member_acc: Some(m),
                ..
            } if !m.is_empty()
                && !self
                    .centroid_accession()
                    .is_some_and(|c| c.eq_ignore_ascii_case(m)) =>
            {
                let centroid_label =
                    format_acc_label("cluster centroid", self.centroid_accession());
                format!("{centroid_label} (matched member '{m}')")
            }
            _ => format_acc_label("cluster centroid", self.centroid_accession()),
        }
    }
}

fn format_acc_label(noun: &str, acc: Option<&str>) -> String {
    acc.filter(|s| !s.is_empty())
        .map_or_else(|| noun.to_owned(), |a| format!("{noun} '{a}'"))
}

/// Closed cause of an explicit user-supplied `parent` homology mismatch
/// (`SYN-6`, `INV-W1B-5`, `INV-AUDIT-WRITEONLY-SINK-1`), formatted strictly inside
/// `diagnostics::surface_and_evolution` as `Warning: PARENT_HOMOLOGY_MISMATCH`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ExplicitParentMismatchKind {
    /// Clade/MSA evaluation abstained on `< 90.0%` aligned identity to `reference`.
    LowAlignedIdentity {
        aligned_pct_id: f32,
        reference: ReferenceAnchor,
    },
    /// Pairwise indel-consistent alignment to the explicit `parent` had adequate overlap (`>= 50%`
    /// and `>= min(25, min_len)`) but `< 90.0%` identity.
    PairwiseLowIdentity { parent_label: String, pct_id: f32 },
    /// Pairwise indel-consistent alignment to the explicit `parent` fell below the `50.0%` /
    /// `min(25, min_len)`-aa overlap floor.
    PairwiseLowOverlap {
        parent_label: String,
        aligned: usize,
        min_len: usize,
        min_aligned_cols: usize,
        pct_id: f32,
    },
}

/// Explicit reason why deep-homology evolutionary MSA VEP abstained and fell back to 3D-only
/// (`pvvep_3d_only`), ensuring an explicit `EPISTASIS_FITNESS_SKIPPED` entry is emitted rather
/// than silently dropping evolutionary scoring (`INV-W12-UNANCHORED-AND-VEP-HONESTY-6`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum EvoTo3dFallbackReason {
    LowAlignedIdentity {
        aligned_pct_id: f32,
        ref_label: String,
    },
    LowAlignedCoverage {
        aligned_cov_pct: f32,
        ref_label: String,
    },
}

/// Exact `>= 80%` identity predicate over two equal-length non-empty residue slices
/// (`exact * 5 >= len * 4`), shared as SSOT across expressed-leader retention and terminal-tag
/// viewport clamping.
#[inline]
#[must_use]
pub(crate) fn slices_match_at_least_80_pct(a: &[Residue], b: &[Residue]) -> bool {
    if a.is_empty() || a.len() != b.len() {
        return false;
    }
    let exact = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    exact.saturating_mul(5) >= a.len().saturating_mul(4)
}

/// Closed 1-byte SSOT classification of whether an expressed construct retained an active
/// Stage-1-cleaved N-terminal sorting leader or host-compatible canonical recombinant expression
/// leader relative to its explicit parent (`RCA-1`, shared across `fitness_guards`, `stage2_eval`,
/// and `pvvep`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ExpressedLeaderRetention {
    /// Expressed construct did not retain a cleaved native parent N-terminal prefix or a
    /// host-compatible canonical recombinant expression leader (`mat_s0 == 0`, host-incompatible
    /// canonical leader whose cleavage was withheld, cleavage-blocked native SP, or non-leader
    /// purification tag).
    #[default]
    Absent = 0,
    /// Stage 1 cleaved an N-terminal prefix (`mat_s0 > 0`) matching the explicit parent's
    /// N-terminal prefix at `>= 80%` identity.
    RetainedNative = 1,
    /// Stage 1 cleaved a host-compatible canonical recombinant expression leader (`pelB`, `OmpA`,
    /// `IgK`, `MFα`, etc.; `!leader.is_incompatible_with_host(host)`).
    RetainedCompatibleCanonical = 2,
}

const _: () = assert!(core::mem::size_of::<ExpressedLeaderRetention>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ExpressedLeaderRetention>>() == 1);

impl ExpressedLeaderRetention {
    #[inline]
    #[must_use]
    pub(crate) const fn is_retained(self) -> bool {
        matches!(
            self,
            Self::RetainedNative | Self::RetainedCompatibleCanonical
        )
    }
}

/// Cohesive Stage-1 N-/C-terminal cleavage & canonical-leader context threaded into explicit-parent
/// Stage-2 slice-boundary and conservation-guard resolution (`RCA-1`).
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct ExpressedLeaderContext<'a> {
    pub(crate) n_cleaved: &'a [Residue],
    pub(crate) c_cleaved: &'a [Residue],
    pub(crate) compatible_canonical_leader: bool,
    pub(crate) bifurcated_expressed_compatible_canonical_leader: bool,
}

impl ExpressedLeaderContext<'_> {
    /// Returns the length of `c_cleaved` when it matches the explicit parent's C-terminal suffix
    /// at `>= 80%` identity (so verbatim cleaved C-tags on a tagged parent are not counted as
    /// omitted parent C-terminal residues).
    #[inline]
    #[must_use]
    pub(crate) fn retained_parent_c_tail_len(self, parent_residues: &[Residue]) -> usize {
        let c_len = self.c_cleaved.len();
        if c_len == 0 || c_len >= parent_residues.len() {
            return 0;
        }
        let suffix_start = parent_residues.len() - c_len;
        if slices_match_at_least_80_pct(self.c_cleaved, &parent_residues[suffix_start..]) {
            c_len
        } else {
            0
        }
    }
}

/// Resolved Stage-1 N-terminal leader retention state and exact parent-frame cleaved prefix end
/// (`0` unless `retention == ExpressedLeaderRetention::RetainedNative`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResolvedExpressedLeader {
    pub(crate) retention: ExpressedLeaderRetention,
    pub(crate) native_parent_cleaved_end0: usize,
}

impl ResolvedExpressedLeader {
    /// Minimum cleaved-prefix length (`6 aa`) for exact full-prefix matches on `6..=9 aa`
    /// N-terminally tagged parents (`His6`, `FLAG`, `Strep-II`, `HA`) when `excised_leader_end0`
    /// is absent, rejecting `1..=5 aa` scars.
    const MIN_EXACT_PREFIX_TAG_LEN: usize = 6;
    /// Minimum native leader length (`10 aa`) for strict-suffix matching when `excised_leader_end0`
    /// is absent, rejecting accidental `1..=9 aa` tag-tail/`Met1` coincidences.
    const MIN_SUFFIX_NATIVE_LEADER_LEN: usize = 10;

    /// Single-source resolver evaluating Native prefix/suffix matching strictly before
    /// canonical-leader fallback so canonical-leader WT parents (`OmpA`, `HSA`, `pelB`, `MFα`)
    /// always resolve to [`ExpressedLeaderRetention::RetainedNative`] with exact
    /// `native_parent_cleaved_end0` even when `excised_leader_end0` is `None`.
    #[must_use]
    pub(crate) fn resolve(
        ctx: ExpressedLeaderContext<'_>,
        parent_residues: &[Residue],
        aln_p_lo: usize,
        excised_leader_end0: Option<usize>,
    ) -> Self {
        if let Some(native_end0) = Self::match_native_cleaved_prefix(
            ctx.n_cleaved,
            parent_residues,
            aln_p_lo,
            excised_leader_end0,
        ) {
            return Self {
                retention: ExpressedLeaderRetention::RetainedNative,
                native_parent_cleaved_end0: native_end0,
            };
        }
        if ctx.compatible_canonical_leader
            && (!ctx.n_cleaved.is_empty() || ctx.bifurcated_expressed_compatible_canonical_leader)
        {
            return Self {
                retention: ExpressedLeaderRetention::RetainedCompatibleCanonical,
                native_parent_cleaved_end0: 0,
            };
        }
        Self::default()
    }

    fn match_native_cleaved_prefix(
        n_cleaved: &[Residue],
        parent: &[Residue],
        aln_p_lo: usize,
        excised_leader_end0: Option<usize>,
    ) -> Option<usize> {
        let n_len = n_cleaved.len();
        let p_len = parent.len();
        if n_len == 0 || p_len == 0 {
            return None;
        }
        let min_suffix_len = excised_leader_end0.map_or(Self::MIN_SUFFIX_NATIVE_LEADER_LEN, |le| {
            le.saturating_sub(2).max(1)
        });

        // Priority 1A: Full cleaved-prefix match when `excised_leader_end0` is absent
        // (`n_len >= 6 && n_len <= aln_p_lo`), preserving `6..=9 aa` tagged parents and
        // canonical-leader WT parents while rejecting `His6-TEV + Met1-deleted` (`n_len > aln_p_lo`).
        if excised_leader_end0.is_none()
            && n_len >= Self::MIN_EXACT_PREFIX_TAG_LEN
            && n_len <= aln_p_lo
            && n_len <= p_len
            && slices_match_at_least_80_pct(n_cleaved, &parent[..n_len])
        {
            return Some(n_len);
        }

        // Priority 1B: Exact `aln_p_lo` prefix-or-suffix match (handles WT SP, `+1..2 aa`
        // Stage-1 cleavage jitter / repeat-boundary shifts, and `His6-TEV + native SP`).
        if aln_p_lo >= min_suffix_len && aln_p_lo <= n_len && aln_p_lo <= p_len {
            let target = &parent[..aln_p_lo];
            let prefix_ok = n_len <= aln_p_lo.saturating_add(2)
                && slices_match_at_least_80_pct(&n_cleaved[..aln_p_lo], target);
            let suffix_ok = slices_match_at_least_80_pct(&n_cleaved[n_len - aln_p_lo..], target);
            if prefix_ok || suffix_ok {
                return Some(aln_p_lo);
            }
        }

        // Priority 2: `excised_leader_end0 == Some(le)` prefix-or-suffix match (handles WT SP
        // and `His6-TEV + WT SP` followed by post-SP mature deletions or `-1..-2 aa` jitter).
        if let Some(le) = excised_leader_end0
            && n_len >= min_suffix_len
        {
            let k = le.min(n_len).min(p_len);
            if k >= min_suffix_len && aln_p_lo >= k.saturating_sub(2) {
                let target = &parent[..k];
                let prefix_ok = n_len <= le.saturating_add(2)
                    && slices_match_at_least_80_pct(&n_cleaved[..k], target);
                let suffix_ok = slices_match_at_least_80_pct(&n_cleaved[n_len - k..], target);
                if prefix_ok || suffix_ok {
                    return Some(k);
                }
            }
        }
        None
    }
}

/// 4-byte stack-`Copy` record of non-leader, non-retained-tag parent residues omitted by Stage-2
/// construct-vs-parent glocal cropping (internal-only, 0 wire bytes; `RCA-2`).
///
/// Strictly invariant under downstream 3D-template domain narrowing (`restrict_parent_slice_to_3d_domain`)
/// so partial crystal coverage on an untruncated construct never inflates `omitted_*_aa`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExplicitParentGlocalCrop {
    pub(crate) omitted_n_aa: u16,
    pub(crate) omitted_c_aa: u16,
}

const _: () = assert!(core::mem::size_of::<ExplicitParentGlocalCrop>() == 4);

impl ExplicitParentGlocalCrop {
    /// Minimum non-leader glocal crop length (`30 aa`, matching `STAGE2_SHORT_OVERHANG_RETENTION_CAP_AA`
    /// and `GLOCAL_OVERHANG_TRIM_LEN`) eligible for post-Stage-3 severed-domain abstention.
    pub(crate) const MIN_SEVERE_CROP_AA: u16 = 30;

    #[inline]
    #[must_use]
    pub(crate) fn from_counts(omitted_n_aa: usize, omitted_c_aa: usize) -> Self {
        Self {
            omitted_n_aa: u16::try_from(omitted_n_aa).unwrap_or(u16::MAX),
            omitted_c_aa: u16::try_from(omitted_c_aa).unwrap_or(u16::MAX),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_severe_non_leader_crop(self) -> bool {
        self.omitted_n_aa >= Self::MIN_SEVERE_CROP_AA
            || self.omitted_c_aa >= Self::MIN_SEVERE_CROP_AA
    }

    #[inline]
    #[must_use]
    pub(crate) const fn merge(self, other: Self) -> Self {
        Self {
            omitted_n_aa: if self.omitted_n_aa >= other.omitted_n_aa {
                self.omitted_n_aa
            } else {
                other.omitted_n_aa
            },
            omitted_c_aa: if self.omitted_c_aa >= other.omitted_c_aa {
                self.omitted_c_aa
            } else {
                other.omitted_c_aa
            },
        }
    }
}

/// Terminal-inclusive global edit statistics derived from a post-crop glocal
/// [`PairwiseIndelIdentity`] (`RCA-1`, upholding `exact_matches + total_edits == total_alignment_cols`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct GlobalIndelEditStats {
    pub(crate) mutated_positions: u16,
    pub(crate) exact_matches: usize,
    pub(crate) total_alignment_cols: usize,
}

impl GlobalIndelEditStats {
    #[inline]
    #[must_use]
    pub(crate) fn from_pairwise(
        query_len: usize,
        ref_len: usize,
        pair_id: PairwiseIndelIdentity,
    ) -> Self {
        let aligned = usize::from(pair_id.aligned_positions);
        let exact = usize::from(pair_id.exact_matches).min(aligned);
        let subs = aligned.saturating_sub(exact);
        let total_del = ref_len.saturating_sub(aligned);
        let total_ins = query_len.saturating_sub(aligned);
        let total_edits = subs.saturating_add(total_del).saturating_add(total_ins);
        let total_alignment_cols = aligned.saturating_add(total_del).saturating_add(total_ins);
        let mutated_positions = u16::try_from(total_edits).unwrap_or(u16::MAX);
        Self {
            mutated_positions,
            exact_matches: exact,
            total_alignment_cols,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn pct_id_rounded_1dp(self) -> f32 {
        if self.total_alignment_cols == 0 {
            0.0
        } else {
            #[expect(
                clippy::cast_precision_loss,
                reason = "protein construct alignment column counts are <= MAX_SEQ_LEN (32768), well within exact f32 mantissa (2^24)"
            )]
            let pct = (self.exact_matches as f32) * 100.0 / (self.total_alignment_cols as f32);
            ((pct.clamp(0.0, 100.0)) * 10.0).round() / 10.0
        }
    }
}

/// Exhaustive outcome of evolutionary or 3D structural mutational `ΔE` fitness evaluation.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum FitnessEvalOutcome {
    Scored {
        summary: Box<ConstructFitnessSummary>,
        verdict: FitnessVerdict,
        reference: ReferenceAnchor,
        /// Exact aligned mature-cargo column count backing `summary` (internal; 0 wire bytes),
        /// used by [`Self::for_cropped_span`] for non-inflating post-crop coverage projection
        /// (`INV-PR4-FITNESS-SCOPE-1`).
        aligned_cols_in_mature: u16,
        /// Exact unblended MSA independent `ΔE` (bits/nats) preserved across the Stage-2 -> Stage-4
        /// seam alongside `unblended_msa_total` so Evo/MSA chromophore-abstention fallback restores
        /// exact `delta_e_indep + delta_e_epistatic == delta_e_total` (`INV-W11B-GFP-TRIAD-GUARD-4`).
        unblended_msa_indep: Option<f32>,
        /// Exact unblended MSA `ΔE` (bits/nats) preserved across the Stage-2 -> Stage-4 seam so
        /// Stage-4 structural-guard reconciliation passes raw evolutionary intolerance under
        /// `PvvepDual3dEvo` rather than blended `delta_e_indep + delta_e_epistatic` (internal;
        /// 0 wire bytes; `INV-W11-DISCORDANT-3D-STABILIZING-8`).
        unblended_msa_total: Option<f32>,
        /// Stage-2 structural guard flags (e.g., `UNMODELED_3D_GAP`) preserved across the
        /// Stage-2 -> Stage-4 seam so Stage-4 reclassification never drops unmodeled-3D gaps
        /// (internal; 0 wire bytes; `INV-W11-DISCORDANT-3D-STABILIZING-8`).
        stage2_guards: pvault_core::epistasis::EffectClassStructuralGuards,
        /// Present strictly when deep-homology evolutionary MSA VEP abstained and fell back to
        /// `pvvep_3d_only` (`INV-W12-UNANCHORED-AND-VEP-HONESTY-6`).
        evo_fallback_skip: Option<EvoTo3dFallbackReason>,
    },
    /// Explicit user-supplied `parent` failed the `>= 90.0%` identity or `>= 50%` overlap homology
    /// contract (`SYN-6`, `INV-W1B-5`, `INV-AUDIT-WRITEONLY-SINK-1`).
    ExplicitParentMismatch(ExplicitParentMismatchKind),
    AbstainedLowIdentity {
        aligned_pct_id: f32,
        reference: ReferenceAnchor,
    },
    AbstainedLowCoverage {
        aligned_cov_pct: f32,
        reference: ReferenceAnchor,
    },
    AbstainedShallowClade {
        neff: f32,
        aligned_pct_id: f32,
        reason: ShallowCladeReason,
    },
    /// Unanchored single-sequence query without explicit `parent` or `cluster_id`: mutational
    /// `ΔE` fitness scoring unconditionally abstains (`INV-W15A-EXPLICIT-ANCHOR-VEP-2`).
    AbstainedUnanchored,
    /// All parent-relative mutations lie strictly outside the aligned MSA / 3D scored span
    /// (zero scored in-domain mutations), so emitting `ΔE = 0.0 / nearly_neutral` would be
    /// misleading (`INV-1`, `COH-FITNESS-UNSCORED-ZERO-1`).
    AbstainedParentMutationsOutsideDomain {
        unscored_positions: Vec<ConstructPos1>,
        reference: ReferenceAnchor,
    },
    /// Explicit-parent alignment omitted a `>= 30 aa` non-leader N- or C-terminal segment that
    /// severed a mapped globular domain (`TRUNCATED_GLOBULAR_DOMAIN`) and/or physically excised a
    /// metal/catalytic active site (`EXCISED_METAL_OR_CATALYTIC_SITE`); abstains rather than
    /// returning a misleading glocal-cropped `ΔE = 0.0 / nearly_neutral` (`RCA-2`).
    AbstainedTruncatedDomain {
        omitted_n_aa: u16,
        omitted_c_aa: u16,
        severed_globular_domain: bool,
        excised_active_site_count: u16,
        reference: ReferenceAnchor,
    },
    #[default]
    NotApplicable,
}

impl FitnessEvalOutcome {
    /// Constructs a [`Self::Scored`] outcome with its calibrated [`FitnessVerdict`] (`INV-W4A-3`),
    /// explicit [`ReferenceAnchor`] provenance (`INV-P0-2-FITNESS-LOCKSTEP-SORT`), and exact
    /// mature-cargo aligned column count (`INV-PR4-FITNESS-SCOPE-1`).
    #[inline]
    #[must_use]
    pub(crate) fn scored_with_aligned_cols(
        summary: ConstructFitnessSummary,
        reference: ReferenceAnchor,
        aligned_cols_in_mature: u16,
    ) -> Self {
        let is_3d_only =
            summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly);
        let unblended_msa_indep =
            (!is_3d_only && summary.delta_e_indep.is_finite()).then_some(summary.delta_e_indep);
        let unblended_msa_total = (!is_3d_only && summary.delta_e_indep.is_finite()).then(|| {
            let epi = if summary.delta_e_epistatic.is_finite() {
                summary.delta_e_epistatic
            } else {
                0.0
            };
            summary.delta_e_indep + epi
        });
        Self::scored_with_stage2_provenance(
            summary,
            reference,
            aligned_cols_in_mature,
            unblended_msa_indep,
            unblended_msa_total,
            pvault_core::epistasis::EffectClassStructuralGuards::EMPTY,
        )
    }

    /// Constructs a [`Self::Scored`] outcome preserving Stage-2's unblended MSA `ΔE` (indep +
    /// total) and `EffectClassStructuralGuards` across the Stage-2 -> Stage-4 seam
    /// (`INV-W11-DISCORDANT-3D-STABILIZING-8`, `INV-W11B-GFP-TRIAD-GUARD-4`).
    #[inline]
    #[must_use]
    pub(crate) fn scored_with_stage2_provenance(
        summary: ConstructFitnessSummary,
        reference: ReferenceAnchor,
        aligned_cols_in_mature: u16,
        unblended_msa_indep: Option<f32>,
        unblended_msa_total: Option<f32>,
        stage2_guards: pvault_core::epistasis::EffectClassStructuralGuards,
    ) -> Self {
        let verdict = FitnessVerdict::from_evaluated_summary(&summary);
        Self::Scored {
            summary: Box::new(summary),
            verdict,
            reference,
            aligned_cols_in_mature,
            unblended_msa_indep,
            unblended_msa_total,
            stage2_guards,
            evo_fallback_skip: None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn scored(&self) -> Option<&ConstructFitnessSummary> {
        match self {
            Self::Scored { summary, .. } => Some(summary.as_ref()),
            Self::ExplicitParentMismatch(_)
            | Self::AbstainedLowIdentity { .. }
            | Self::AbstainedLowCoverage { .. }
            | Self::AbstainedShallowClade { .. }
            | Self::AbstainedUnanchored
            | Self::AbstainedParentMutationsOutsideDomain { .. }
            | Self::AbstainedTruncatedDomain { .. }
            | Self::NotApplicable => None,
        }
    }
}

/// Fail-closed, mutually exclusive clade conservation outcome (`INV-W0-3`, `INV-W4A-7`,
/// `INV-W3-RW12-NEFF-2`, `INV-SCI-EXTERNAL-ORACLE-1`).
///
/// Violations and audited evolutionary depth (`neff >= 1.0`, finite) live strictly inside
/// [`Self::Audited`], making both `UnalignedMismatch + ULTRACONSERVED_VIOLATION` and
/// `Audited + n_eff == 0.0` unrepresentable at compile time. Mutational `ΔE` fitness lives in
/// the single unified [`FitnessEvalOutcome`] channel on `ChainHomologyStage2`.
#[derive(Clone, Debug, Default)]
pub(crate) enum CladeEvalOutcome {
    #[default]
    NoCluster,
    EmptyWhereFilter,
    UnalignedMismatch,
    /// User-explicit `--cluster-id`/`--family` pin failed the Karlin–Altschul homology admission
    /// gate against the submitted construct (`INV-AUDIT-ADT-TRUST-3`).
    UnrelatedExplicitPin(crate::search_seed::ExplicitClusterPinMismatch),
    ShallowClade {
        cluster_homologs: usize,
        neff: f32,
        aligned_pct_id: f32,
        reason: ShallowCladeReason,
    },
    Audited {
        cluster_homologs: usize,
        neff: f32,
        aligned_pct_id: f32,
        /// Honest expressed/eval-frame 1-based span actually aligned to the clade MSA (`P0-4`).
        aligned_span: Option<ConstructSpan1>,
        /// Uncovered non-tag globular flanks (`>= 45 aa`) that remained unaligned after bounded
        /// iterative search (`P0-4`), emitted as `UNAUDITED_UNALIGNED_SEGMENT` observation.
        unaudited_segments: Vec<ConstructSpan1>,
        /// Internal-only Stage 2 conservation guardrail signal powering `STABILITY_FUNCTION_TRADEOFF`.
        tradeoff_signal: TradeoffConservationSignal,
    },
}

/// Alignment and clade-depth summary passed into [`CladeEvalOutcome::from_alignment`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct CladeAlignmentStats {
    pub(crate) aligned_cols: usize,
    pub(crate) aligned_pct_id: f32,
    pub(crate) cluster_homologs: usize,
    pub(crate) aligned_homologs: usize,
    pub(crate) aligned_neff: f32,
}

impl CladeEvalOutcome {
    pub(crate) const MIN_ALIGNED_IDENTITY_PCT: f32 = 15.0;
    pub(crate) const TWILIGHT_ZONE_DEEP_CLADE_ID_PCT: f32 = 40.0;

    #[inline]
    #[must_use]
    pub(crate) fn sanitize_aligned_neff(raw_neff: f32) -> f32 {
        if raw_neff.is_finite() {
            raw_neff.max(1.0)
        } else {
            1.0
        }
    }

    /// Classifies whether an alignment's clade depth is statistically insufficient for
    /// conservation/fitness inference (`INV-W1C-CLADE-SYMMETRIC-ABSTENTION-6`).
    ///
    /// Evaluated symmetrically strictly BEFORE inspecting defects so underpowered or twilight
    /// clades never promote noisy alerts to `CladeEvalOutcome::Audited`.
    #[inline]
    #[must_use]
    fn classify_shallow_clade_reason(
        aligned_homologs: usize,
        raw_neff: f32,
        aligned_pct_id: f32,
    ) -> Option<ShallowCladeReason> {
        if aligned_homologs < 2 || !raw_neff.is_finite() || raw_neff <= 1.5 {
            Some(ShallowCladeReason::SingletonOrLowNeff)
        } else if aligned_pct_id < Self::TWILIGHT_ZONE_DEEP_CLADE_ID_PCT
            && DeepCladeEvidence::try_new(Self::sanitize_aligned_neff(raw_neff), aligned_homologs)
                .is_none()
        {
            Some(ShallowCladeReason::TwilightZoneShallowClade)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn cluster_homologs(&self) -> Option<usize> {
        match self {
            Self::Audited {
                cluster_homologs, ..
            }
            | Self::ShallowClade {
                cluster_homologs, ..
            } => Some(*cluster_homologs),
            Self::NoCluster
            | Self::EmptyWhereFilter
            | Self::UnalignedMismatch { .. }
            | Self::UnrelatedExplicitPin(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn neff(&self) -> Option<f32> {
        match self {
            Self::Audited { neff, .. } | Self::ShallowClade { neff, .. } => {
                Some(Self::sanitize_aligned_neff(*neff))
            }
            Self::NoCluster
            | Self::EmptyWhereFilter
            | Self::UnalignedMismatch { .. }
            | Self::UnrelatedExplicitPin(_) => None,
        }
    }

    #[must_use]
    pub(crate) fn from_alignment(
        stats: CladeAlignmentStats,
        defects: &[InternalConservationDefect],
    ) -> Self {
        if stats.aligned_cols == 0
            || !stats.aligned_pct_id.is_finite()
            || stats.aligned_pct_id < Self::MIN_ALIGNED_IDENTITY_PCT
        {
            Self::UnalignedMismatch
        } else if let Some(reason) = Self::classify_shallow_clade_reason(
            stats.aligned_homologs,
            stats.aligned_neff,
            stats.aligned_pct_id,
        ) {
            Self::ShallowClade {
                cluster_homologs: stats.cluster_homologs.max(stats.aligned_homologs),
                neff: Self::sanitize_aligned_neff(stats.aligned_neff),
                aligned_pct_id: stats.aligned_pct_id,
                reason,
            }
        } else {
            let safe_neff = Self::sanitize_aligned_neff(stats.aligned_neff);
            let tradeoff_signal = TradeoffConservationSignal::from_sorted_defects(defects);
            Self::Audited {
                cluster_homologs: stats.cluster_homologs.max(stats.aligned_homologs),
                neff: safe_neff,
                aligned_pct_id: stats.aligned_pct_id,
                aligned_span: None,
                unaudited_segments: Vec::new(),
                tradeoff_signal,
            }
        }
    }

    #[must_use]
    pub(crate) fn reconcile_msa_fitness(
        &self,
        msa_fitness: FitnessEvalOutcome,
    ) -> FitnessEvalOutcome {
        match self {
            Self::Audited {
                neff,
                aligned_pct_id,
                ..
            } => {
                if matches!(msa_fitness, FitnessEvalOutcome::AbstainedUnanchored) {
                    return FitnessEvalOutcome::AbstainedUnanchored;
                }
                let safe_neff = Self::sanitize_aligned_neff(*neff);
                if safe_neff <= 1.5 {
                    FitnessEvalOutcome::AbstainedShallowClade {
                        neff: safe_neff,
                        aligned_pct_id: *aligned_pct_id,
                        reason: ShallowCladeReason::SingletonOrLowNeff,
                    }
                } else {
                    msa_fitness
                }
            }
            Self::ShallowClade {
                neff,
                aligned_pct_id,
                reason,
                ..
            } => {
                if matches!(msa_fitness, FitnessEvalOutcome::AbstainedUnanchored) {
                    FitnessEvalOutcome::AbstainedUnanchored
                } else {
                    FitnessEvalOutcome::AbstainedShallowClade {
                        neff: Self::sanitize_aligned_neff(*neff),
                        aligned_pct_id: *aligned_pct_id,
                        reason: *reason,
                    }
                }
            }
            Self::NoCluster
            | Self::EmptyWhereFilter
            | Self::UnalignedMismatch { .. }
            | Self::UnrelatedExplicitPin(_) => FitnessEvalOutcome::NotApplicable,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn tradeoff_conservation_signal(&self) -> TradeoffConservationSignal {
        match self {
            Self::Audited {
                tradeoff_signal, ..
            } => *tradeoff_signal,
            Self::NoCluster
            | Self::EmptyWhereFilter
            | Self::UnalignedMismatch { .. }
            | Self::UnrelatedExplicitPin(_)
            | Self::ShallowClade { .. } => TradeoffConservationSignal::None,
        }
    }

    /// Returns `true` strictly for aligned clade outcomes (`Audited` or `ShallowClade`) that
    /// actually aligned the construct to homologous sequences (`INV-W5B-ALIGNED-CLADE-COVERAGE-8`).
    ///
    /// Returns `false` for `NoCluster`, `EmptyWhereFilter`, `UnalignedMismatch`, and
    /// `UnrelatedExplicitPin`, ensuring unrelated cluster metadata/profiles are never read into
    /// `(homolog_count, neff)` or `EvidenceCoverageDto::homology`.
    #[inline]
    #[must_use]
    pub(crate) const fn is_aligned_clade(&self) -> bool {
        matches!(self, Self::Audited { .. } | Self::ShallowClade { .. })
    }
}

/// Boxed payload carried strictly by [`ResolvedClusterAnchor::MatchedCluster`] so the closed
/// Stage-2 handoff enum stays compact with zero `large_enum_variant` bloat.
pub(crate) struct MatchedClusterAnchorState {
    pub(crate) annotations: ChainVaultAnnotations,
    pub(crate) raw_cofactor_hints: Vec<String>,
    pub(crate) clade_outcome: CladeEvalOutcome,
    pub(crate) clade_profile: Option<CladeConservationProfile>,
    pub(crate) aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
    pub(crate) hoisted_tuple: Option<super::HoistedEpistasisTuple>,
}

/// Cohesive construction inputs for [`ResolvedClusterAnchor::resolve`] (`INV-P0-3-STAGE2-ANCHOR-SSOT-1`).
pub(crate) struct ResolvedClusterAnchorSpec {
    pub(crate) annotations: ChainVaultAnnotations,
    pub(crate) raw_cofactor_hints: Vec<String>,
    pub(crate) clade_outcome: CladeEvalOutcome,
    pub(crate) clade_profile: Option<CladeConservationProfile>,
    pub(crate) aligned_query_cols: Option<Vec<Option<CentroidCol0>>>,
    pub(crate) hoisted_tuple: Option<super::HoistedEpistasisTuple>,
    pub(crate) is_explicitly_anchored: bool,
}

/// Closed Stage-2 cluster-anchor SSOT handed off to Stages 3 and 4 (`INV-P0-3-STAGE2-ANCHOR-SSOT-1`).
///
/// Replaces decoupled Stage-1 `annotations`/`raw_cofactor_hints` + Stage-2 `hoisted_tuple` +
/// Stage-4 retroactive `clear_unanchored_unaligned_annotations`. Demotes unanchored
/// `UnalignedMismatch` to [`Self::UnmatchedOrphan`] inside Stage 2, making leaked `cluster_id`,
/// `hoisted_tuple`, fabricated orphan DMS, cluster-derived `cofactors[]`, `backup_orthologs[]`,
/// and missing `ORPHAN_UNVERIFIED_NOVEL_FOLD` unrepresentable at compile time.
pub(crate) enum ResolvedClusterAnchor {
    /// Unmatched orphan construct (no homologous cluster, empty `WHERE`, or unanchored
    /// `UnalignedMismatch` demoted in Stage 2). Carries zero `hoisted_tuple`, `clade_profile`,
    /// `aligned_query_cols`, or cluster-derived `raw_cofactor_hints`.
    UnmatchedOrphan {
        annotations: ChainVaultAnnotations,
        clade_outcome: CladeEvalOutcome,
    },
    /// Explicitly pinned cluster failed the Stage-0 homology gate (`CLUSTER_HOMOLOGY_MISMATCH`).
    UnrelatedExplicitPin {
        annotations: ChainVaultAnnotations,
        clade_outcome: CladeEvalOutcome,
    },
    /// Valid aligned cluster match or explicitly anchored cluster.
    MatchedCluster(Box<MatchedClusterAnchorState>),
}

fn clear_cluster_identity_annotations(annotations: &mut ChainVaultAnnotations) {
    annotations.cluster_id = None;
    annotations.family_name = None;
    annotations.matched_seq_id = None;
    annotations.matched_accession = None;
}

impl ResolvedClusterAnchor {
    /// Resolves Stage-1 cluster metadata and Stage-2 clade evaluation into a single authoritative
    /// [`Self`] handoff (`INV-P0-3-STAGE2-ANCHOR-SSOT-1`).
    #[must_use]
    pub(crate) fn resolve(spec: ResolvedClusterAnchorSpec) -> Self {
        let ResolvedClusterAnchorSpec {
            mut annotations,
            raw_cofactor_hints,
            clade_outcome,
            clade_profile,
            aligned_query_cols,
            hoisted_tuple,
            is_explicitly_anchored,
        } = spec;
        match clade_outcome {
            CladeEvalOutcome::UnrelatedExplicitPin(_) => {
                clear_cluster_identity_annotations(&mut annotations);
                Self::UnrelatedExplicitPin {
                    annotations,
                    clade_outcome,
                }
            }
            CladeEvalOutcome::NoCluster | CladeEvalOutcome::EmptyWhereFilter => {
                clear_cluster_identity_annotations(&mut annotations);
                Self::UnmatchedOrphan {
                    annotations,
                    clade_outcome,
                }
            }
            CladeEvalOutcome::UnalignedMismatch if !is_explicitly_anchored => {
                clear_cluster_identity_annotations(&mut annotations);
                annotations.compartment_hints.clear();
                Self::UnmatchedOrphan {
                    annotations,
                    clade_outcome: CladeEvalOutcome::NoCluster,
                }
            }
            CladeEvalOutcome::UnalignedMismatch => {
                Self::MatchedCluster(Box::new(MatchedClusterAnchorState {
                    annotations,
                    raw_cofactor_hints,
                    clade_outcome,
                    clade_profile: None,
                    aligned_query_cols: None,
                    hoisted_tuple: None,
                }))
            }
            other => Self::MatchedCluster(Box::new(MatchedClusterAnchorState {
                annotations,
                raw_cofactor_hints,
                clade_outcome: other,
                clade_profile,
                aligned_query_cols,
                hoisted_tuple,
            })),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_unmatched_orphan(&self) -> bool {
        matches!(self, Self::UnmatchedOrphan { .. })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_matched_cluster(&self) -> bool {
        matches!(self, Self::MatchedCluster(_))
    }

    #[inline]
    #[must_use]
    pub(crate) fn annotations(&self) -> &ChainVaultAnnotations {
        match self {
            Self::UnmatchedOrphan { annotations, .. }
            | Self::UnrelatedExplicitPin { annotations, .. } => annotations,
            Self::MatchedCluster(state) => &state.annotations,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn annotations_mut(&mut self) -> &mut ChainVaultAnnotations {
        match self {
            Self::UnmatchedOrphan { annotations, .. }
            | Self::UnrelatedExplicitPin { annotations, .. } => annotations,
            Self::MatchedCluster(state) => &mut state.annotations,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn take_annotations(&mut self) -> ChainVaultAnnotations {
        std::mem::take(self.annotations_mut())
    }

    #[inline]
    #[must_use]
    pub(crate) fn take_raw_cofactor_hints(&mut self) -> Vec<String> {
        match self {
            Self::UnmatchedOrphan { .. } | Self::UnrelatedExplicitPin { .. } => Vec::new(),
            Self::MatchedCluster(state) => std::mem::take(&mut state.raw_cofactor_hints),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn clade_outcome(&self) -> &CladeEvalOutcome {
        match self {
            Self::UnmatchedOrphan { clade_outcome, .. }
            | Self::UnrelatedExplicitPin { clade_outcome, .. } => clade_outcome,
            Self::MatchedCluster(state) => &state.clade_outcome,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn clade_outcome_mut(&mut self) -> &mut CladeEvalOutcome {
        match self {
            Self::UnmatchedOrphan { clade_outcome, .. }
            | Self::UnrelatedExplicitPin { clade_outcome, .. } => clade_outcome,
            Self::MatchedCluster(state) => &mut state.clade_outcome,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn clade_profile(&self) -> Option<&CladeConservationProfile> {
        match self {
            Self::MatchedCluster(state) => state.clade_profile.as_ref(),
            Self::UnmatchedOrphan { .. } | Self::UnrelatedExplicitPin { .. } => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn aligned_query_cols(&self) -> Option<&[Option<CentroidCol0>]> {
        match self {
            Self::MatchedCluster(state) => state.aligned_query_cols.as_deref(),
            Self::UnmatchedOrphan { .. } | Self::UnrelatedExplicitPin { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn take_aligned_query_cols(&mut self) -> Option<Vec<Option<CentroidCol0>>> {
        match self {
            Self::MatchedCluster(state) => state.aligned_query_cols.take(),
            Self::UnmatchedOrphan { .. } | Self::UnrelatedExplicitPin { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn set_aligned_query_cols(&mut self, cols: Option<Vec<Option<CentroidCol0>>>) {
        if let Self::MatchedCluster(state) = self {
            state.aligned_query_cols = cols;
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn hoisted_tuple(&self) -> Option<&super::HoistedEpistasisTuple> {
        match self {
            Self::MatchedCluster(state) => state.hoisted_tuple.as_ref(),
            Self::UnmatchedOrphan { .. } | Self::UnrelatedExplicitPin { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn take_hoisted_tuple(&mut self) -> Option<super::HoistedEpistasisTuple> {
        match self {
            Self::MatchedCluster(state) => state.hoisted_tuple.take(),
            Self::UnmatchedOrphan { .. } | Self::UnrelatedExplicitPin { .. } => None,
        }
    }
}

/// Closed 1-byte inter-chain 3D disulfide evaluation coverage state (`INV-S3B-DOMAK-FURIN-LINKER-MULTIMER-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum InterchainDisulfideCoverage {
    /// Monomer query or cysteine-free chain (`cys_count == 0`) where inter-chain disulfides cannot occur.
    #[default]
    MonomerNotApplicable = 1,
    /// Multimer chain mapped into at least one shared multi-chain 3D biological assembly with a partner chain.
    CoComplexEvaluated = 2,
    /// Cysteine-bearing multimer chain (`cys_count > 0`) whose partner chains lack a shared 3D co-complex template.
    MultimerNoCoComplexTemplate = 3,
}

const _: () = assert!(core::mem::size_of::<InterchainDisulfideCoverage>() == 1);
const _: () = assert!(core::mem::size_of::<Option<InterchainDisulfideCoverage>>() == 1);

impl InterchainDisulfideCoverage {
    #[inline]
    #[must_use]
    pub(crate) const fn resolve(
        stoichiometry: super::ComplexStoichiometryKind,
        slice_cys_count: u16,
        has_shared_3d_co_complex: bool,
    ) -> Self {
        if !stoichiometry.is_multimer() || slice_cys_count == 0 {
            Self::MonomerNotApplicable
        } else if has_shared_3d_co_complex {
            Self::CoComplexEvaluated
        } else {
            Self::MultimerNoCoComplexTemplate
        }
    }
}

/// Closed 1-byte guard for `ODD_CYSTEINE_COUNT_SECRETED` when a secreted chain is evaluated on a
/// monomeric 3D template whose unmodeled cysteines reside in an Ig-constant/hinge region or
/// unmodeled terminal/flexible loop (`RW-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum UnmodeledSecretedCysGuard {
    #[default]
    None = 0,
    MonomericIgOrUnmodeledLoop = 1,
}

const _: () = assert!(core::mem::size_of::<UnmodeledSecretedCysGuard>() == 1);
const _: () = assert!(core::mem::size_of::<Option<UnmodeledSecretedCysGuard>>() == 1);

/// Cohesive borrowed input context for [`SurfaceCysEval::from_resolved_disulfide_state`].
#[derive(Copy, Clone)]
pub(crate) struct SurfaceCysEvalContext<'a> {
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) interchain_disulfide_coverage: InterchainDisulfideCoverage,
    pub(crate) unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard,
    pub(crate) sidechain_guard: crate::structural_model::SidechainGuardState,
    pub(crate) excised_disulfide_partners:
        &'a [crate::structural_model::ExcisedDisulfidePartnerEntry],
    /// Disjoint 3D/1D accounting state of a prokaryotic `Sec/SPII` lipobox `+1` `Cys` inside the
    /// post-SP mature span (`INV-W7-11`, `INV-1B-5`).
    pub(crate) lipobox_cys_status: LipoboxMatureCysStatus,
    /// Domain-span-scoped redox-fold policy shared with [`crate::cys_partition::Cysteine3dPartition`]
    /// (`A3`, `INV-W9B-5`).
    pub(crate) redox_scope: &'a RedoxCxxcScope,
    /// Disjoint cysteine count abstained in the `> 2.20 Å` cryo-EM disulfide twilight zone
    /// (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`), already included inside `surf.abstained_free_cysteines_count`.
    pub(crate) ambiguous_cryoem_disulfide_cys_count: u16,
}

/// Closed 1-byte disjoint accounting state for a prokaryotic `Sec/SPII` lipobox `+1` `Cys`
/// (`INV-W7-11`, `INV-1B-5`), guaranteeing exact cysteine-partition conservation across
/// 3D-modeled free/abstained, unmodeled, and bonded cysteines without double-subtraction.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum LipoboxMatureCysStatus {
    /// No prokaryotic `Sec/SPII` lipobox `+1` `Cys` in the post-SP mature span, OR the lipobox
    /// `Cys` is already bonded in `metal_coordinated_residues`, `interchain_disulfide_mask`, or
    /// 3D `disulfide_pairs`.
    #[default]
    AbsentOrAlreadyBonded = 0,
    /// Lipobox `+1` `Cys` lies in the post-SP mature span, is not bonded, and is NOT audited in
    /// 3D (including when `surface_audit.is_none()`).
    UnmodeledIn3d = 1,
    /// Lipobox `+1` `Cys` lies in the post-SP mature span, is not bonded, and IS already counted
    /// inside `accounted_3d_cys` (as exposed/buried/abstained free Cys).
    ModeledFreeIn3d = 2,
}

const _: () = {
    assert!(core::mem::size_of::<LipoboxMatureCysStatus>() == 1);
    assert!(core::mem::size_of::<Option<LipoboxMatureCysStatus>>() == 1);
};

impl LipoboxMatureCysStatus {
    #[inline]
    #[must_use]
    pub(crate) const fn unmodeled_count(self) -> usize {
        match self {
            Self::UnmodeledIn3d => 1,
            Self::AbsentOrAlreadyBonded | Self::ModeledFreeIn3d => 0,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn modeled_free_count(self) -> usize {
        match self {
            Self::ModeledFreeIn3d => 1,
            Self::AbsentOrAlreadyBonded | Self::UnmodeledIn3d => 0,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn non_bonded_count_u16(self) -> u16 {
        match self {
            Self::AbsentOrAlreadyBonded => 0,
            Self::UnmodeledIn3d | Self::ModeledFreeIn3d => 1,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn non_bonded_count(self) -> usize {
        self.non_bonded_count_u16() as usize
    }
}

/// Single-authority 3D surface & cysteine redox evaluation outcome (`INV-W0-4`,
/// `INV-D2-DISULFIDE-METAL-PRECEDENCE-1`, `INV-W3-5`, `INV-W7-9`, `INV-W7-11`).
#[derive(Clone, Debug, Default)]
pub(crate) enum SurfaceCysEval {
    #[default]
    Skipped,
    Audited {
        exposed_free_cys_total_count: u16,
        unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard,
        disulfide_pairs_total_count: u16,
        structural_disulfide_pairs_count: u16,
        catalytic_cxxc_pairs_count: u16,
        structural_disulfide_pairs: Vec<pvault_3d::DisulfideCysPairDto>,
        interchain_disulfide_cys_count: u16,
        metal_coordinated_cys_count: u16,
        buried_free_cys_count: u16,
        abstained_free_cys_count: u16,
        ambiguous_cryoem_disulfide_cys_count: u16,
        lipobox_cys_status: LipoboxMatureCysStatus,
        sidechain_guard: crate::structural_model::SidechainGuardState,
        disulfide_in_cytosolic_actionable: bool,
        interchain_disulfide_coverage: InterchainDisulfideCoverage,
        excised_disulfide_partners: Vec<crate::structural_model::ExcisedDisulfidePartnerEntry>,
    },
}

/// Single-authority per-chain disulfide redox and counting state (`INV-W1-REDOX-SSOT-1`).
///
/// Factual 3D disulfide telemetry state resolved from `surface_audit` for structural and
/// compartment diagnostics (`DISULFIDE_IN_CYTOSOLIC`, `EXCISED_DISULFIDE_PARTNER`,
/// `ODD_CYSTEINE_COUNT_SECRETED`, `INV-W15A-REDUCED-TIER1-PHYSICS-1`).
///
/// Tier-1 exact physics (`exact_mass`, `mature_a280_molar`, `mature_mw_da`, `buffer_audit`) is
/// strictly reduced sequence physics and never reads disulfide counts from this struct.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResolvedDisulfideState {
    pub(crate) has_3d_surface: bool,
    pub(crate) disulfide_pairs_total_count: u16,
    pub(crate) unshown_overflow: u16,
    /// Raw 3D inter-chain disulfide cysteine count for structural/compartment diagnostics.
    pub(crate) raw_interchain_disulfide_cys_count: u16,
    /// Overflow-preserving `Some(structural_pairs + interchain_cys)` derived from
    /// `RedoxCxxcPolicy`-governed `catalytic_cxxc_pairs_count` for compartment conflict
    /// classification (`None` when `!has_3d_surface`, `A3`, `INV-W9B-5`).
    pub(crate) oxidizing_3d_disulfides: Option<u16>,
}

impl ResolvedDisulfideState {
    /// Computes overflow-preserving `Some((total - catalytic_cxxc) + interchain_cys)` from a 3D
    /// surface audit (`None` when absent), serving as the single canonical counter shared by
    /// [`Self::from_surface`] and wire-level compartment conflict adapters (`A3`, `INV-W9B-5`).
    #[must_use]
    pub(crate) fn oxidizing_3d_disulfides_from_surface(
        surface_audit: Option<&ChainSurfaceAuditDto>,
    ) -> Option<u16> {
        let surf = surface_audit?;
        let shown_len_u16 = u16::try_from(surf.disulfide_pairs.len()).unwrap_or(u16::MAX);
        let total = surf.disulfide_pairs_total_count.max(shown_len_u16);
        let catalytic = surf.catalytic_cxxc_pairs_count.min(total);
        let structural_total = total.saturating_sub(catalytic);
        Some(structural_total.saturating_add(surf.interchain_disulfide_cysteines_count))
    }

    /// Resolves factual 3D disulfide structural telemetry from `surface_audit`
    /// (`INV-W15A-REDUCED-TIER1-PHYSICS-1`).
    #[must_use]
    pub(crate) fn from_surface(surface_audit: Option<&ChainSurfaceAuditDto>) -> Self {
        let Some(surf) = surface_audit else {
            return Self::default();
        };
        let shown_len_u16 = u16::try_from(surf.disulfide_pairs.len()).unwrap_or(u16::MAX);
        let disulfide_pairs_total_count = surf.disulfide_pairs_total_count.max(shown_len_u16);
        let unshown_overflow = disulfide_pairs_total_count.saturating_sub(shown_len_u16);
        let raw_interchain_disulfide_cys_count = surf.interchain_disulfide_cysteines_count;
        let oxidizing_3d_disulfides = Self::oxidizing_3d_disulfides_from_surface(Some(surf));
        Self {
            has_3d_surface: true,
            disulfide_pairs_total_count,
            unshown_overflow,
            raw_interchain_disulfide_cys_count,
            oxidizing_3d_disulfides,
        }
    }

    /// Projects domain-scoped redox-fold catalytic `CxxC` / flavoprotein `CxxxxC` filtering onto
    /// shown 3D disulfide pairs using [`RedoxCxxcScope`] while preserving `self.unshown_overflow`
    /// (`> 16` pairs) (`A3`, `INV-W9B-5`).
    #[must_use]
    pub(crate) fn classify_structural_pairs(
        self,
        surf: &ChainSurfaceAuditDto,
        redox_scope: &RedoxCxxcScope,
    ) -> (u16, Vec<pvault_3d::DisulfideCysPairDto>) {
        let mut structural_disulfide_pairs = Vec::new();
        for pair in &surf.disulfide_pairs {
            if !redox_scope.is_catalytic_pair(pair.res_i_1based, pair.res_j_1based) {
                structural_disulfide_pairs.push(*pair);
            }
        }
        let structural_in_vec = u16::try_from(structural_disulfide_pairs.len()).unwrap_or(u16::MAX);
        let structural_disulfide_pairs_count =
            structural_in_vec.saturating_add(self.unshown_overflow);
        (structural_disulfide_pairs_count, structural_disulfide_pairs)
    }
}

impl SurfaceCysEval {
    #[must_use]
    pub(crate) fn from_resolved_disulfide_state(
        surf: Option<&ChainSurfaceAuditDto>,
        disulfide_state: ResolvedDisulfideState,
        ctx: &SurfaceCysEvalContext<'_>,
    ) -> Self {
        let Some(s) = surf else {
            return Self::Skipped;
        };
        let exposed_free_cys_total_count = s
            .exposed_free_cysteines_total_count
            .max(u16::try_from(s.exposed_free_cysteines.len()).unwrap_or(u16::MAX));
        let (structural_disulfide_pairs_count, structural_disulfide_pairs) =
            disulfide_state.classify_structural_pairs(s, ctx.redox_scope);
        let interchain_disulfide_cys_count = disulfide_state.raw_interchain_disulfide_cys_count;
        // INV-W9-CYS-DISJOINT-5: `Cysteine3dPartition` classifies Fe-S, PF00131 metallothionein,
        // and soft-thiolate metal-cage cysteines into `MetalCoordinated` strictly BEFORE
        // `IntrachainDisulfide`, so every remaining structural disulfide or interchain disulfide
        // under Cytosolic intent unconditionally triggers `DISULFIDE_IN_CYTOSOLIC` (retiring
        // blanket `!has_fes && !has_soft_thiolate_metal_cage` suppressions).
        let catalytic_cxxc_pairs_count = if s.catalytic_cxxc_pairs_count > 0 {
            s.catalytic_cxxc_pairs_count
                .min(disulfide_state.disulfide_pairs_total_count)
        } else {
            disulfide_state
                .disulfide_pairs_total_count
                .saturating_sub(structural_disulfide_pairs_count)
        };
        let effective_structural_ss = disulfide_state
            .disulfide_pairs_total_count
            .saturating_sub(catalytic_cxxc_pairs_count);
        let disulfide_in_cytosolic_actionable = (effective_structural_ss > 0
            || interchain_disulfide_cys_count > 0)
            && ctx.intent == ConstructCompartmentIntent::Cytosolic;
        let abstained_free_cys = s
            .abstained_free_cysteines_count
            .max(ctx.sidechain_guard.abstained_free_cys());
        Self::Audited {
            exposed_free_cys_total_count,
            unmodeled_secreted_cys_guard: ctx.unmodeled_secreted_cys_guard,
            disulfide_pairs_total_count: disulfide_state.disulfide_pairs_total_count,
            structural_disulfide_pairs_count: effective_structural_ss,
            catalytic_cxxc_pairs_count,
            structural_disulfide_pairs,
            interchain_disulfide_cys_count,
            metal_coordinated_cys_count: s.metal_coordinated_cysteines_count,
            buried_free_cys_count: s.buried_free_cysteines_count,
            abstained_free_cys_count: abstained_free_cys,
            ambiguous_cryoem_disulfide_cys_count: ctx.ambiguous_cryoem_disulfide_cys_count,
            lipobox_cys_status: ctx.lipobox_cys_status,
            sidechain_guard: ctx.sidechain_guard,
            disulfide_in_cytosolic_actionable,
            interchain_disulfide_coverage: ctx.interchain_disulfide_coverage,
            excised_disulfide_partners: ctx.excised_disulfide_partners.to_vec(),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_surface_audit_with_context(
        surf: Option<&ChainSurfaceAuditDto>,
        ctx: &SurfaceCysEvalContext<'_>,
    ) -> Self {
        let state = ResolvedDisulfideState::from_surface(surf);
        Self::from_resolved_disulfide_state(surf, state, ctx)
    }
}

/// Closed 1-byte classification distinguishing structural long-range disulfide bridges from
/// redox-active catalytic dithiols (`size_of::<Option<DisulfideClass>>() == 1`):
/// - [`Self::CatalyticVicinalCxxC`]: vicinal `C-x-x-C` (`|i - j| == 3`, thioredoxin/DsbA/Grx).
/// - [`Self::CatalyticFlavoproteinCxxxxC`]: Class I pyridine nucleotide-disulfide oxidoreductase
///   `C-x(4)-C` (`|i - j| == 5`, e.g. glutathione reductase `CVNVGC`, Pai & Schulz 1983,
///   *J. Biol. Chem.* 258(3):1752–1757; Argyrou & Blanchard 2004,
///   *Prog. Nucleic Acid Res. Mol. Biol.* 78:89–142), strictly gated on flavoprotein context.
#[cfg(test)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DisulfideClass {
    /// Non-catalytic structural covalent disulfide bridge.
    Structural = 0,
    /// Vicinal `C-x-x-C` catalytic/redox-active disulfide (`|i - j| == 3`).
    CatalyticVicinalCxxC = 1,
    /// Flavoprotein / pyridine nucleotide-disulfide oxidoreductase catalytic `C-x(4)-C` redox
    /// dithiol (`|i - j| == 5`; Pai & Schulz 1983 / Argyrou & Blanchard 2004).
    CatalyticFlavoproteinCxxxxC = 2,
}

#[cfg(test)]
const _: () = assert!(core::mem::size_of::<DisulfideClass>() == 1);
#[cfg(test)]
const _: () = assert!(core::mem::size_of::<Option<DisulfideClass>>() == 1);

/// Closed 1-byte enzymatic redox context gating [`DisulfideClass::CatalyticFlavoproteinCxxxxC`]
/// so arbitrary `|i - j| == 5` structural disulfides in non-flavoprotein folds (knottins, toxins,
/// EGF domains) remain classified as [`DisulfideClass::Structural`]
/// (`size_of::<Option<DisulfideRedoxContext>>() == 1`).
#[cfg(test)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum DisulfideRedoxContext {
    /// Standard non-flavoprotein fold (`|i - j| == 5` classifies as `Structural`).
    #[default]
    Standard = 0,
    /// Verified flavoprotein / pyridine nucleotide-disulfide oxidoreductase context
    /// (`|i - j| == 5` classifies as `CatalyticFlavoproteinCxxxxC`).
    FlavoproteinOxidoreductase = 1,
}

#[cfg(test)]
const _: () = assert!(core::mem::size_of::<DisulfideRedoxContext>() == 1);
#[cfg(test)]
const _: () = assert!(core::mem::size_of::<Option<DisulfideRedoxContext>>() == 1);

/// Classifies an intra-chain 1-based cysteine disulfide pair `(res_i_1based, res_j_1based)` under
/// explicit [`DisulfideRedoxContext`]:
/// - [`DisulfideClass::CatalyticVicinalCxxC`] when `|res_j - res_i| == 3`
/// - [`DisulfideClass::CatalyticFlavoproteinCxxxxC`] when `|res_j - res_i| == 5` and
///   `redox_ctx == DisulfideRedoxContext::FlavoproteinOxidoreductase`
/// - [`DisulfideClass::Structural`] otherwise.
///
/// Strictly order-invariant and overflow-free across all `u16` inputs.
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) const fn classify_disulfide_pair_with_context(
    res_i_1based: u16,
    res_j_1based: u16,
    redox_ctx: DisulfideRedoxContext,
) -> DisulfideClass {
    match res_j_1based.abs_diff(res_i_1based) {
        3 => DisulfideClass::CatalyticVicinalCxxC,
        5 if matches!(redox_ctx, DisulfideRedoxContext::FlavoproteinOxidoreductase) => {
            DisulfideClass::CatalyticFlavoproteinCxxxxC
        }
        _ => DisulfideClass::Structural,
    }
}

/// Closed 4-variant classification of engineered synthetic purification/fusion tag cassettes on a
/// construct chain, strictly filtering out biological [`TerminalTagKind::SignalPeptide`] leaders
/// and endogenous `"Signal peptidase I"` cleavage so native secretory leaders never classify as
/// affinity tags.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TagCassetteOutcome {
    /// No engineered affinity/epitope/fusion tags and no synthetic protease cleavage cassette.
    NoSyntheticTags,
    /// Engineered synthetic protease cleavage site present without blocked `P1' == Pro` sites.
    CleavableSyntheticTag {
        synthetic_tags: Vec<DetectedTerminalTagDto>,
        protease_site: String,
    },
    /// One or more engineered synthetic tags present with neither a synthetic protease cleavage
    /// site nor a blocked protease site (covalently retained on the mature polypeptide).
    RetainedSyntheticTag {
        synthetic_tags: Vec<DetectedTerminalTagDto>,
    },
    /// Bare tag-only expression cassette (e.g., 20-aa pET28a `MGSSHHHHHHSSGLVPRGSH`) carrying a
    /// recognizable protease motif with `< MIN_MATURE_CORE_LEN` downstream cargo (`P1-9`).
    BareTagCassette {
        synthetic_tags: Vec<DetectedTerminalTagDto>,
        protease_site: String,
    },
    /// At least one terminal synthetic protease recognition site is sterically blocked (e.g., `P1' == Pro`);
    /// fails closed with precedence over cleavable/retained states so broken cleavage is never masked.
    BlockedCleavageTag {
        synthetic_tags: Vec<DetectedTerminalTagDto>,
        blocked_sites: Vec<BlockedProteaseSiteDto>,
    },
}

#[cfg(test)]
impl TagCassetteOutcome {
    /// Derives [`Self`] deterministically from `profile`, filtering out
    /// [`TerminalTagKind::SignalPeptide`] and endogenous `"Signal peptidase I"` cleavage.
    #[must_use]
    pub(crate) fn from_cleavage_profile(profile: &CleavageMatureProfileDto) -> Self {
        let synthetic_tags: Vec<DetectedTerminalTagDto> = profile
            .detected_tags
            .iter()
            .copied()
            .filter(|tag| tag.kind != TerminalTagKind::SignalPeptide)
            .collect();
        if !profile.blocked_protease_sites.is_empty() {
            return Self::BlockedCleavageTag {
                synthetic_tags,
                blocked_sites: profile.blocked_protease_sites.clone(),
            };
        }
        let n_synth = profile
            .n_protease_site
            .as_deref()
            .map(str::trim)
            .filter(|ps| !ps.is_empty() && !ps.eq_ignore_ascii_case("Signal peptidase I"));
        let c_synth = profile
            .c_protease_site
            .as_deref()
            .map(str::trim)
            .filter(|ps| !ps.is_empty());
        let synthetic_protease = match (n_synth, c_synth) {
            (Some(n), Some(c)) => Some(format!("{n} + C-term {c}")),
            (Some(n), None) => Some(n.to_owned()),
            (None, Some(c)) => Some(format!("C-term {c}")),
            (None, None) => None,
        };
        if let Some(ps) = synthetic_protease {
            Self::CleavableSyntheticTag {
                synthetic_tags,
                protease_site: ps,
            }
        } else if let Some(bare_ps) = profile
            .bare_cassette_protease_site
            .as_deref()
            .map(str::trim)
            .filter(|ps| !ps.is_empty())
        {
            Self::BareTagCassette {
                synthetic_tags,
                protease_site: bare_ps.to_owned(),
            }
        } else if !synthetic_tags.is_empty() {
            Self::RetainedSyntheticTag { synthetic_tags }
        } else {
            Self::NoSyntheticTags
        }
    }
}

/// Closed 1-byte vault evolutionary-depth classification computed once in Stage 0/1 and passed
/// through `MultimerPairingContext`, `AuditedSlice`, and batch/DMS retry hints
/// (`INV-W3B-VAULT-AWARE-HINT-4`, `INV-AUDIT-STAGE-SSOT-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum VaultDepthClass {
    #[default]
    CuratedReference = 0,
    DeepHomologOrMetagenomic = 1,
}

const _: () = assert!(core::mem::size_of::<VaultDepthClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VaultDepthClass>>() == 1);

impl VaultDepthClass {
    /// Classifies an explicit vault name/path after stripping directory prefixes and `.pvault`
    /// suffixes so parent directory segments never trigger false positives. Returns `None` when
    /// `vault_name` is absent or blank (allowing Stage-0 metadata fallback).
    #[must_use]
    pub(crate) fn classify_name(vault_name: Option<&str>) -> Option<Self> {
        let raw = vault_name.map(str::trim).filter(|s| !s.is_empty())?;
        let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
        let stem = base
            .strip_suffix(".pvault")
            .or_else(|| base.strip_suffix(".PVAULT"))
            .unwrap_or(base)
            .to_ascii_lowercase();
        let is_deep = stem.contains("uniref")
            || stem.contains("env")
            || stem.contains("mgnify")
            || stem.contains("bfd");
        Some(if is_deep {
            Self::DeepHomologOrMetagenomic
        } else {
            Self::CuratedReference
        })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_deep(self) -> bool {
        matches!(self, Self::DeepHomologOrMetagenomic)
    }

    /// Standalone remediation sentence for shallow/missing clade batch/DMS skips
    /// (`INV-W3B-VAULT-AWARE-HINT-4`).
    #[must_use]
    pub(crate) fn format_deeper_vault_retry_hint(self, vault_name: Option<&str>) -> String {
        let vault = vault_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("active vault");
        if self.is_deep() {
            format!(
                "No deeper homologs exist in '{vault}'; supply an explicit multi-sequence cluster_id if an evolutionary family is known."
            )
        } else {
            "Retry against a deeper sequence vault (e.g. 'uniref30_2601') or supply an explicit multi-sequence cluster_id.".to_owned()
        }
    }
}

/// Closed Stage-3 posterior SP-cleaved N-terminal cysteine calibration adjustment passed into
/// `diagnostics::surface_and_evolution` (`INV-S2A-3`, `INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum SpCleavedCysAdjustment {
    #[default]
    None,
    ExcludeOddSpCleaved,
    SoftenedAmbiguousSpBand {
        evidence: Option<pvault_core::biophysics::CalibratedDiagnosticEvidence>,
    },
    AttachEvidence(pvault_core::biophysics::CalibratedDiagnosticEvidence),
}

/// Cohesive stack-`Copy` 1D biophysical context passed from `chain_eval` into Stage-4 diagnostics
/// (`INV-W4B-CROP-INTENT-1`, `INV-W4B-SEG-GATE-5`, `INV-AUDIT-STAGE-SSOT-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct OneDDiagnosticsContext {
    pub(crate) mature_post_sp_gravy: Option<f32>,
    pub(crate) mature_post_sp_len: Option<u16>,
    pub(crate) protein_sol_outcome: Option<pvault_core::biophysics::ProteinSolEvalOutcome>,
    pub(crate) tract_hazards: super::biology::TractHazards,
}

/// Closed 1-byte classifier of optional suite extensions attached to an audit request
/// (`INV-AUDIT-STAGE-SSOT-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum AuditSuiteRequest {
    #[default]
    StandardOnly = 0,
    BatchOnly = 1,
    DmsOnly = 2,
    BatchAndDms = 3,
}

const _: () = assert!(core::mem::size_of::<AuditSuiteRequest>() == 1);

impl AuditSuiteRequest {
    #[inline]
    #[must_use]
    pub(crate) const fn from_flags(has_batch: bool, has_dms: bool) -> Self {
        match (has_batch, has_dms) {
            (false, false) => Self::StandardOnly,
            (true, false) => Self::BatchOnly,
            (false, true) => Self::DmsOnly,
            (true, true) => Self::BatchAndDms,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_batch(self) -> bool {
        matches!(self, Self::BatchOnly | Self::BatchAndDms)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_dms(self) -> bool {
        matches!(self, Self::DmsOnly | Self::BatchAndDms)
    }
}

/// Closed 1-byte compartment-hint authority governing `SIGNAL_PEPTIDE_IN_CYTOSOLIC` remediation
/// and `DISULFIDE_IN_CYTOSOLIC` cytosolic-authority retention (`INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`,
/// `INV-S3A-CYTO-SS-ACTION-7`).
///
/// Preserves de novo 1D `signalp_hmm` predictions untouched while preventing curated organelle
/// (mitochondrial/chloroplast transit peptide mTP/cTP) or pure-cytoplasmic hints — absent
/// oxidizing/secretory hints and absent engineered canonical recombinant leaders — from advising
/// switching compartment intent to `Secreted`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CytosolicSpCompartmentGuidance {
    OrganelleTransitPeptideCandidate = 1,
    PureCytoplasmicHint = 2,
    SecretoryOrUnannotated = 3,
}

const _: () = assert!(core::mem::size_of::<CytosolicSpCompartmentGuidance>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CytosolicSpCompartmentGuidance>>() == 1);

impl CytosolicSpCompartmentGuidance {
    #[must_use]
    pub(crate) fn classify(
        chain: &crate::dto::ChainViabilityDto,
        preparsed_flags: super::biology::CompartmentHintFlags,
    ) -> Self {
        let has_canonical_secretory_leader = chain
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.canonical_leader)
            .is_some();
        if has_canonical_secretory_leader {
            return Self::SecretoryOrUnannotated;
        }
        let flags = if preparsed_flags.is_non_empty() {
            preparsed_flags
        } else {
            super::biology::CompartmentHintFlags::from_hint_strings(&chain.compartment_hints)
        };
        if !flags.is_non_empty() || flags.has_oxidizing_or_secretory_hint() {
            return Self::SecretoryOrUnannotated;
        }
        if flags.has_explicit_organelle_hint() {
            Self::OrganelleTransitPeptideCandidate
        } else {
            let is_pure_cyto = if preparsed_flags.is_non_empty() {
                crate::linkers_orthologs::CompartmentHintClass::from_flags(preparsed_flags)
                    == crate::linkers_orthologs::CompartmentHintClass::PureCytoplasmic
            } else {
                crate::linkers_orthologs::is_pure_cytoplasm_compartment_hint(
                    &chain.compartment_hints,
                )
            };
            if is_pure_cyto {
                Self::PureCytoplasmicHint
            } else {
                Self::SecretoryOrUnannotated
            }
        }
    }
}

/// Closed 1-byte one-click action policy for `DISULFIDE_IN_CYTOSOLIC` (`INV-S3A-CYTO-SS-ACTION-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DisulfideCytosolicActionPolicy {
    SwitchToMembrane = 1,
    SuppressActionMembraneOrOmp = 2,
    SuppressActionCytosolicAuthority = 3,
    SwitchToSecreted = 4,
}

const _: () = assert!(core::mem::size_of::<DisulfideCytosolicActionPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideCytosolicActionPolicy>>() == 1);

impl DisulfideCytosolicActionPolicy {
    #[must_use]
    pub(crate) fn classify(
        chain: &crate::dto::ChainViabilityDto,
        biology: super::biology::ChainBiologyClass,
    ) -> Self {
        if chain.tm_helices >= 2 {
            return Self::SwitchToMembrane;
        }
        if chain.tm_helices == 1 || biology.topology.is_outer_membrane_beta_barrel() {
            return Self::SuppressActionMembraneOrOmp;
        }
        let has_cytosolic_only_authority =
            match CytosolicSpCompartmentGuidance::classify(chain, biology.compartment_flags) {
                CytosolicSpCompartmentGuidance::OrganelleTransitPeptideCandidate
                | CytosolicSpCompartmentGuidance::PureCytoplasmicHint => true,
                CytosolicSpCompartmentGuidance::SecretoryOrUnannotated => {
                    !biology.signal_peptide.is_active()
                        && matches!(
                            crate::multimer::classify_chain_conflict_compartment(chain),
                            crate::multimer::ChainConflictCompartment::PureIntracellular
                        )
                }
            };
        if has_cytosolic_only_authority {
            Self::SuppressActionCytosolicAuthority
        } else {
            Self::SwitchToSecreted
        }
    }
}

/// Closed 2-variant parity outcome for secreted odd-cysteine detection (`INV-1B-5`, `INV-W7-11`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SecretedOddCysParity {
    /// One or more mature cysteines lie in unmodeled 3D regions and leave odd unmodeled parity.
    Unmodeled {
        accounted_3d_cys: usize,
        unmodeled_cys: usize,
    },
    /// Every mature cysteine is modeled in 3D (`unmodeled_cys == 0`) with trusted high-resolution
    /// sidechains and no monomeric-Ig / unverified-multimer abstention, yet disjoint unaccounted
    /// Cys parity (`post_sp - metal - lipobox - interchain`) is odd (e.g., `P00698 C24A` 7 Cys:
    /// 3 disulfides + 1 buried free thiol).
    FullyModeledUnpaired {
        unaccounted_cys: usize,
        disulfide_pairs_total: usize,
        free_cys_3d: usize,
    },
}

impl SurfaceCysEval {
    /// Evaluates secreted odd-cysteine parity across both unmodeled-Cys (`unmodeled_cys > 0`) and
    /// fully-modeled (`unmodeled_cys == 0`) regimes (`INV-1B-5`, `INV-W7-11`).
    #[must_use]
    pub(crate) fn evaluate_secreted_odd_cys_parity(
        &self,
        intent: ConstructCompartmentIntent,
        post_sp_cys_count: u16,
    ) -> Option<SecretedOddCysParity> {
        if intent != ConstructCompartmentIntent::Secreted {
            return None;
        }
        let Self::Audited {
            exposed_free_cys_total_count,
            unmodeled_secreted_cys_guard,
            disulfide_pairs_total_count,
            interchain_disulfide_cys_count,
            metal_coordinated_cys_count,
            buried_free_cys_count,
            abstained_free_cys_count,
            ambiguous_cryoem_disulfide_cys_count,
            lipobox_cys_status,
            sidechain_guard,
            interchain_disulfide_coverage,
            ..
        } = self
        else {
            return None;
        };
        let lipo_unmodeled = lipobox_cys_status.unmodeled_count();
        let lipo_modeled_free = lipobox_cys_status.modeled_free_count();
        let lipo_non_bonded = lipobox_cys_status.non_bonded_count();
        let inter_cys = usize::from(*interchain_disulfide_cys_count);
        let metal_cys = usize::from(*metal_coordinated_cys_count);
        let bonded_3d_cys = usize::from(*disulfide_pairs_total_count)
            .saturating_mul(2)
            .saturating_add(inter_cys)
            .saturating_add(metal_cys);
        let free_3d_cys = usize::from(*exposed_free_cys_total_count)
            .saturating_add(usize::from(*buried_free_cys_count));
        // INV-W12-DISULFIDE-SSOT-TWILIGHT-3: single disjoint abstained count (already includes
        // cryo-EM twilight cysteines from `Cysteine3dPartition`); never double-add
        // `ambiguous_cryoem_disulfide_cys_count`.
        let abstained_3d_cys =
            usize::from((*abstained_free_cys_count).max(sidechain_guard.abstained_free_cys()));
        let accounted_3d_cys = bonded_3d_cys
            .saturating_add(free_3d_cys)
            .saturating_add(abstained_3d_cys);
        let post_sp_total = usize::from(post_sp_cys_count);
        let unmodeled_cys = post_sp_total
            .saturating_sub(accounted_3d_cys)
            .saturating_sub(lipo_unmodeled);
        let unaccounted_cys = post_sp_total
            .saturating_sub(metal_cys)
            .saturating_sub(lipo_non_bonded)
            .saturating_sub(inter_cys);
        if unmodeled_cys > 0 {
            let unpaired_or_unmodeled_cys = post_sp_total
                .saturating_sub(bonded_3d_cys)
                .saturating_sub(lipo_non_bonded);
            return (unmodeled_cys % 2 == 1 && unpaired_or_unmodeled_cys % 2 == 1).then_some(
                SecretedOddCysParity::Unmodeled {
                    accounted_3d_cys,
                    unmodeled_cys,
                },
            );
        }
        // INV-W7-11: Full-3D (`unmodeled_cys == 0`) odd mature Cys parity under Secreted intent,
        // respecting `INV-1B-5` low-res abstention, cryo-EM twilight abstention, multimer
        // co-complex coverage, and monomeric Ig guard (catches `P00698 C24A` while abstaining on
        // `Lpp P69776`, Fab, and low-res/twilight models).
        if unaccounted_cys % 2 == 1
            && !sidechain_guard.is_guarded()
            && *ambiguous_cryoem_disulfide_cys_count == 0
            && *interchain_disulfide_coverage
                != InterchainDisulfideCoverage::MultimerNoCoComplexTemplate
            && *unmodeled_secreted_cys_guard == UnmodeledSecretedCysGuard::None
        {
            return Some(SecretedOddCysParity::FullyModeledUnpaired {
                unaccounted_cys,
                disulfide_pairs_total: usize::from(*disulfide_pairs_total_count),
                free_cys_3d: free_3d_cys.saturating_sub(lipo_modeled_free),
            });
        }
        None
    }
}

/// Returns `true` iff inter-chain structural disulfide verification is biochemically applicable
/// for a cysteine-bearing multimer chain lacking a shared 3D co-complex template
/// (`INV-W3C-HYGIENE-TOTALITY-3`).
///
/// Reducing cytosolic compartments do not form structural inter-chain disulfide bridges;
/// misconfigured secreted proteins under `Cytosolic` intent are handled by dedicated leader and
/// compartment conflict checks rather than emitting spurious `SURFACE_3D_SKIPPED`.
#[inline]
#[must_use]
pub(crate) const fn requires_interchain_disulfide_verification(
    intent: ConstructCompartmentIntent,
) -> bool {
    !matches!(intent, ConstructCompartmentIntent::Cytosolic)
}

/// Minimum positive apo-backbone 3D structural stabilization (`> +0.5 * LOG2_E ≈ +0.7213` bits,
/// equivalent to `+0.5` nats) required alongside an active conserved column violation to trigger
/// `STABILITY_FUNCTION_TRADEOFF` (`INV-A3-TRADEOFF-DIAG-2`).
const STABILITY_FUNCTION_TRADEOFF_MIN_STRUCT3D_BITS: f32 = 0.5 * core::f32::consts::LOG2_E;
/// Minimum positive `Pvvep3dOnly` fused `delta_e_total` (`> +0.5` bits) required alongside an
/// active conserved column violation to trigger `STABILITY_FUNCTION_TRADEOFF`.
const STABILITY_FUNCTION_TRADEOFF_MIN_VEP3D_BITS: f32 = 0.5;

/// Closed unit-safe apo-backbone stabilization signal in bits triggering `STABILITY_FUNCTION_TRADEOFF`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum TradeoffStabilitySignal {
    Struct3dBits(f32),
    Vep3dOnlyBits(f32),
}

impl TradeoffStabilitySignal {
    #[inline]
    #[must_use]
    pub(crate) fn from_summary(
        summary: &pvault_core::epistasis::ConstructFitnessSummary,
    ) -> Option<Self> {
        if summary.mutated_positions == 0
            || matches!(
                summary.fitness_source,
                Some(
                    pvault_core::epistasis::FitnessSource::AnalyticalMsaFallback
                        | pvault_core::epistasis::FitnessSource::PvvepEvoOnly
                )
            )
        {
            return None;
        }
        if let Some(ddg) = summary
            .struct3d_delta_e
            .filter(|v| v.is_finite() && *v > STABILITY_FUNCTION_TRADEOFF_MIN_STRUCT3D_BITS)
        {
            return Some(Self::Struct3dBits(ddg));
        }
        if summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly)
            && summary.delta_e_total.is_finite()
            && summary.delta_e_total > STABILITY_FUNCTION_TRADEOFF_MIN_VEP3D_BITS
        {
            return Some(Self::Vep3dOnlyBits(summary.delta_e_total));
        }
        None
    }

    #[must_use]
    pub(crate) fn format_ddg(self) -> String {
        match self {
            Self::Struct3dBits(v) | Self::Vep3dOnlyBits(v) => format!("{v:+.2} bits"),
        }
    }
}

/// Closed 1-byte policy governing zero-TM, non-OMP chains under `Membrane` intent across BOTH
/// monomer (`diagnostics::one_d_and_topology`) and multimer Stage-4 (`diagnostics::multimer`)
/// emission (`INV-W8-10`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum MembraneZeroTmPolicy {
    /// Non-eukaryotic construct carrying a prokaryotic `Sec/SPII` lipobox (`[LVI][ASTVI][GAS]C`):
    /// lipid-anchored to bacterial outer/inner membrane; abstain from `NO_TM_IN_MEMBRANE_INTENT`.
    AbstainProkaryoticLipobox = 1,
    /// Zero-TM protein with extracellular/secretory/periplasm/outer-membrane/GPI cues (e.g.
    /// GPI-anchored `CD59 P13987`): emit `NO_TM_IN_MEMBRANE_INTENT` with `SwitchIntent(Secreted)`.
    ConflictSwitchToSecreted = 2,
    /// Soluble cytosolic protein with zero secretory or prokaryotic lipobox cues:
    /// emit `NO_TM_IN_MEMBRANE_INTENT` with `SwitchIntent(Cytosolic)`.
    #[default]
    ConflictSwitchToCytosolic = 3,
}

const _: () = assert!(core::mem::size_of::<MembraneZeroTmPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MembraneZeroTmPolicy>>() == 1);

impl MembraneZeroTmPolicy {
    /// Classifies a zero-TM, non-OMP chain deterministically from taxonomic kingdom, expressed
    /// sequence, active Sec/SPI signal peptide, verified 3D disulfide pairs, compartment hints,
    /// and optional `PVTOPO01 v2` `Sec/SPII` lipoprotein prediction.
    #[inline]
    #[must_use]
    pub(crate) fn classify(
        kingdom: super::biology::TaxonomicKingdom,
        expressed_residues: &[pvault_core::types::Residue],
        has_signal_peptide: bool,
        has_verified_3d_disulfides: bool,
        compartment_flags: super::biology::CompartmentHintFlags,
        pvtopo_sec_spii: bool,
    ) -> Self {
        let has_canonical_leader =
            pvault_core::biophysics::detect_canonical_expression_leader_with_core(
                expressed_residues,
            )
            .is_some();
        let lipobox_guard = super::pvtopo::lipobox_guard_mode_for_kingdom(kingdom);
        if !kingdom.is_eukaryotic()
            && !has_canonical_leader
            && (pvtopo_sec_spii
                || pvault_core::biophysics::detect_prokaryotic_lipobox_cys_pos1_residues_with_guard(
                    expressed_residues,
                    lipobox_guard,
                )
                .is_some())
        {
            return Self::AbstainProkaryoticLipobox;
        }
        if has_signal_peptide
            || has_verified_3d_disulfides
            || compartment_flags.is_extracellular_or_secretory_anchor_cue()
        {
            return Self::ConflictSwitchToSecreted;
        }
        Self::ConflictSwitchToCytosolic
    }
}

/// Deferred Stage-3 -> Stage-4 multimer odd-unmodeled-cysteine payload (`INV-W8-9`,
/// `INV-AUDIT-WRITEONLY-SINK-1`): held on [`crate::ChainEvaluatedSummary`] without writing to
/// [`crate::diagnostics::DiagnosticSink`] until Stage-4 `diagnostics::multimer` resolves
/// covalent and `>= 80%`-ID shared-assembly inter-chain Cys parity conservation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PendingMultimerOddCysSecreted {
    pub(crate) unmodeled_cys_count: u16,
    pub(crate) observation: crate::dto::AuditObservationDto,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vault_depth_class_ssot_distinguishes_deep_stems_and_guards_directory_paths() {
        for deep in [
            "uniref30_2601",
            "uniref30_2601.pvault",
            "/data/uniref50.PVAULT",
            "colabfold_envdb_2023.pvault",
            "mgnify_2024",
            "bfd_cluster",
            "metagenomic_env.pvault",
        ] {
            assert_eq!(
                VaultDepthClass::classify_name(Some(deep)),
                Some(VaultDepthClass::DeepHomologOrMetagenomic),
                "expected DeepHomologOrMetagenomic for {deep}"
            );
        }
        for blank in ["", "   "] {
            assert_eq!(
                VaultDepthClass::classify_name(Some(blank)),
                None,
                "expected None for blank {blank:?}"
            );
        }
        for std_name in [
            "sprot2503",
            "sprot2503.pvault",
            "pfam_a.pvault",
            "/env/data/sprot2503.pvault",
            "/data/uniref30/sprot2503.pvault",
            "/srv/envdb/pfam_a.pvault",
        ] {
            assert_eq!(
                VaultDepthClass::classify_name(Some(std_name)),
                Some(VaultDepthClass::CuratedReference),
                "expected CuratedReference for {std_name}"
            );
        }
        assert_eq!(VaultDepthClass::classify_name(None), None);
    }

    #[test]
    fn symmetric_clade_abstention_ignores_defects_on_shallow_and_twilight_clades() {
        use crate::chain_eval::domain_cover::fitness_guards::InternalDefectKind;

        let noisy_defect = InternalConservationDefect {
            centroid_col_1based: 42,
            shannon_entropy_bits: 0.0,
            in_cofactor_contact: false,
            defect_kind: InternalDefectKind::Substituted,
            query_pos_1based: pvault_core::types::ConstructPos1::new(42),
            severity_tier: pvault_query::reader::ViolationSeverityTier::UltraconservedError,
            domain_cluster_id: None,
        };

        // 1. Low-diversity clade (`neff <= 1.5`) MUST abstain identically with and without defects.
        let low_neff = CladeAlignmentStats {
            aligned_cols: 120,
            aligned_pct_id: 85.0,
            cluster_homologs: 6,
            aligned_homologs: 6,
            aligned_neff: 1.5,
        };
        let clean_low = CladeEvalOutcome::from_alignment(low_neff, &[]);
        let defect_low = CladeEvalOutcome::from_alignment(low_neff, &[noisy_defect]);
        for outcome in [&clean_low, &defect_low] {
            assert!(matches!(
                outcome,
                CladeEvalOutcome::ShallowClade {
                    reason: ShallowCladeReason::SingletonOrLowNeff,
                    ..
                }
            ));
            assert!(matches!(
                outcome.reconcile_msa_fitness(FitnessEvalOutcome::NotApplicable),
                FitnessEvalOutcome::AbstainedShallowClade {
                    reason: ShallowCladeReason::SingletonOrLowNeff,
                    ..
                }
            ));
        }

        // 2. Twilight-zone shallow clade (`aligned_pct_id < 40.0`, `aligned_homologs < 5`, `neff < 5.0`)
        //    MUST abstain symmetrically even when an UltraconservedError defect fires.
        let twilight = CladeAlignmentStats {
            aligned_cols: 120,
            aligned_pct_id: 22.0,
            cluster_homologs: 2,
            aligned_homologs: 2,
            aligned_neff: 1.8,
        };
        let clean_tw = CladeEvalOutcome::from_alignment(twilight, &[]);
        let defect_tw = CladeEvalOutcome::from_alignment(twilight, &[noisy_defect]);
        for outcome in [&clean_tw, &defect_tw] {
            assert!(matches!(
                outcome,
                CladeEvalOutcome::ShallowClade {
                    reason: ShallowCladeReason::TwilightZoneShallowClade,
                    ..
                }
            ));
            assert!(matches!(
                outcome.reconcile_msa_fitness(FitnessEvalOutcome::NotApplicable),
                FitnessEvalOutcome::AbstainedShallowClade {
                    reason: ShallowCladeReason::TwilightZoneShallowClade,
                    ..
                }
            ));
        }
    }
}
