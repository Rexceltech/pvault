//! Exhaustive Evaluation Outcome ADTs (`pvault_audit::chain_eval::outcomes`).
//!
//! Replaces flat `Option`/`Vec` bags in `ChainEvolutionaryAnd3dExtras` and `ChainDiagnosticsInput`
//! with closed, exhaustive ADTs that make contradictory audit states unrepresentable at compile
//! time (`INV-W0-3`, `INV-W0-4`, `INV-W3-1`):
//! - [`CropReason`], [`CropAbstentionReason`], [`CropDecision`]
//! - [`FitnessVerdict`], [`FitnessEvalOutcome`]
//! - [`DomainCompleteness`]
//! - [`DeepCladeEvidence`]
//! - [`CladeEvalOutcome`]
//! - [`RescueTrackOutcome`]
//! - [`SurfaceCysEval`]
//! - [`LinkerEvalOutcome`]

use crate::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, CofactorAnnotationDto, ConstructColumnViolationDto,
    ConstructDomainSpanDto,
};
use crate::linkers_orthologs::ChainVaultAnnotations;
use crate::rescue::MIN_PROSS_MSA_NEFF;
use crate::surface_and_rescue::CLADE_MIN_NEFF;
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, CleavageMatureProfileDto, ConstructCompartmentIntent,
    DetectedTerminalTagDto, InterDomainLinkerAuditDto, SolubleCoreCropDto, TerminalTagKind,
    TopologySpanKind,
};
use pvault_core::epistasis::ConstructFitnessSummary;
use pvault_core::types::{CentroidCol0, CofactorClass, ConstructPos1, ConstructSpan1, Residue};
use pvault_query::reader::CladeConservationProfile;
use pvault_query::service::ConstructRescueReportDto;

/// Stack-`Copy` per-chain Bayesian glass-box posterior evidence carrier threaded from
/// `chain_eval/` into `diagnostics/` (`RM-128` Phase 2B, `INV-AUDIT-BAYESIAN-CALIBRATION-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct ChainBayesianEvidence {
    /// Probabilistic `SP-vs-TM1` posterior strictly when evaluated under `Predicted` provenance
    /// without upstream deterministic `.pdom`/3D-disulfide or cytoplasmic SP retraction (`None` for
    /// `Curated` or retracted SPs).
    pub(crate) sp_vs_tm1: Option<pvault_core::biophysics::NTermSpVsTm1Posterior>,
    /// Strongest retained transmembrane helix posterior on this chain (incorporating Hessa
    /// `ΔG_app`, multi-pass cooperative stabilization, and any 3D lipid-belt/globular-domain terms).
    pub(crate) strongest_tm_helix: Option<pvault_core::biophysics::TmHelixPosterior>,
}

/// Closed 1-byte classification of why soluble-core cropping trimmed terminal overhang(s)
/// (`INV-W3-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CropReason {
    SignalPeptideOnly = 0,
    DisorderedOverhang = 1,
    TransmembraneAnchor = 2,
    MixedOverhang = 3,
}

const _: () = assert!(core::mem::size_of::<CropReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CropReason>>() == 1);

/// Closed 1-byte classification of every Stage-3 soluble-core crop abstention cause
/// (`INV-AUDIT-STAGE-SSOT-2`, `INV-AUDIT-STAGE-SSOT-6`), replacing free-text `Cow<'static, str>`
/// strings in internal Stage-3 → Stage-4 handoffs.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CropAbstentionKind {
    NoLinked3d = 0,
    LacksFoldedCore30 = 1,
    MultiPassMembraneUnpartitionable = 2,
    Type1LacksIntracellularCore = 3,
    BisectsIntactDomain = 4,
    AllIdr = 5,
    MsaConservedMotifAnchor = 6,
    Moderate3dConfidenceOverhang = 7,
    CoreAnchorWithinMinTrim = 8,
    PartialCrystalUnmodeledOverhang = 9,
}

const _: () = assert!(core::mem::size_of::<CropAbstentionKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CropAbstentionKind>>() == 1);

/// Closed Stage-3 3D structural regime finalized once after Stage 3.1/3.2 and consumed by Stage-4
/// positive-precondition `Pass` gating (`INV-AUDIT-STAGE-SSOT-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum Structural3dRegime {
    #[default]
    UnmodeledNo3d,
    AllDisordered3d,
    SeveredGlobularCore,
    IntactFolded3d {
        folded_surface_residues: u16,
        authority: crate::crop_3d::GlobularFoldAuthority,
    },
}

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
        fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    ) -> Self {
        if domain_completeness.is_truncated() {
            return Self::SeveredGlobularCore;
        }
        if !has_surface_audit {
            return Self::UnmodeledNo3d;
        }
        let authority = match fold_authority {
            Some(a) => a,
            None => crate::crop_3d::GlobularFoldAuthority::GlobularCompact,
        };
        if folded_surface_residues == 0
            || matches!(
                authority,
                crate::crop_3d::GlobularFoldAuthority::NonGlobularExtended
            )
        {
            Self::AllDisordered3d
        } else {
            Self::IntactFolded3d {
                folded_surface_residues,
                authority,
            }
        }
    }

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

    #[inline]
    #[must_use]
    pub(crate) const fn is_severed_globular_core(self) -> bool {
        matches!(self, Self::SeveredGlobularCore)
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

/// Structured abstention reason payload when soluble-core cropping abstains (`INV-W3-1`,
/// `INV-AUDIT-STAGE-SSOT-2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CropAbstentionReason {
    pub(crate) kind: CropAbstentionKind,
    pub(crate) message: String,
    pub(crate) span: Option<ConstructSpan1>,
}

impl CropAbstentionReason {
    #[inline]
    #[must_use]
    pub(crate) fn new(
        kind: CropAbstentionKind,
        message: impl Into<String>,
        span: Option<ConstructSpan1>,
    ) -> Self {
        Self {
            kind,
            message: message.into(),
            span,
        }
    }

    #[inline]
    #[must_use]
    fn into_parts(self) -> (CropAbstentionKind, String, Option<ConstructSpan1>) {
        (self.kind, self.message, self.span)
    }
}

/// Exhaustive soluble-core cropping outcome replacing flat `crop_applied: bool` + `Option<&str>`
/// flags across `chain_eval/` and `diagnostics/` (`INV-W3-1`, `INV-AUDIT-STAGE-SSOT-2`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum CropDecision {
    #[default]
    NotNeeded,
    Abstained {
        kind: CropAbstentionKind,
        reason: String,
        span: Option<ConstructSpan1>,
    },
    Recommended {
        span: ConstructSpan1,
        reason: CropReason,
        preserve_native_sp_in_variant: bool,
        emit_variant: bool,
    },
}

impl CropDecision {
    /// Builds an [`Self::Abstained`] decision from a structured [`CropAbstentionReason`].
    #[inline]
    #[must_use]
    pub(crate) fn abstained(abstention: CropAbstentionReason) -> Self {
        let (kind, reason, span) = abstention.into_parts();
        Self::Abstained { kind, reason, span }
    }

    /// Derives a closed [`Self`] from the evaluated [`SolubleCoreCropDto`] and optional typed
    /// abstention. Fails closed to [`Self::NotNeeded`] when `crop.crop_applied` is set without a
    /// valid `recommended_span`.
    #[must_use]
    pub(crate) fn from_crop_dto(
        crop: &SolubleCoreCropDto,
        abstention: Option<(CropAbstentionKind, &str)>,
    ) -> Self {
        if let Some((kind, reason)) = abstention {
            return Self::abstained(CropAbstentionReason::new(
                kind,
                reason,
                crop.longest_idr_span(),
            ));
        }
        if crop.crop_applied
            && let Some(span) = crop.recommended_span
        {
            let reason = classify_crop_reason(crop, span);
            return Self::Recommended {
                span,
                reason,
                preserve_native_sp_in_variant: false,
                emit_variant: true,
            };
        }
        Self::NotNeeded
    }

    #[inline]
    #[must_use]
    pub(crate) fn abstention_reason(&self) -> Option<&str> {
        match self {
            Self::Abstained { reason, .. } => Some(reason.as_str()),
            Self::NotNeeded | Self::Recommended { .. } => None,
        }
    }

    /// Returns `true` iff cropping abstained because a multi-pass transmembrane protein is
    /// unpartitionable under a non-`Membrane` expression intent (`INV-AUDIT-STAGE-SSOT-2`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_multipass_unpartitionable(&self) -> bool {
        matches!(
            self,
            Self::Abstained {
                kind: CropAbstentionKind::MultiPassMembraneUnpartitionable,
                ..
            }
        )
    }
}

fn classify_crop_reason(crop: &SolubleCoreCropDto, rec_span: ConstructSpan1) -> CropReason {
    let rs = rec_span.start_1based();
    let re = rec_span.end_1based();
    let mut excised_sp_end = crop
        .signal_peptide_cleavage_pos
        .filter(|sp| sp.get() < rs)
        .map_or(0, pvault_core::types::ConstructPos1::get);
    let mut trims_n_tm = false;
    let mut trims_c_tm = false;
    for ts in &crop.topology_spans {
        match ts.kind {
            TopologySpanKind::SignalPeptide if ts.span.end_1based() < rs => {
                excised_sp_end = excised_sp_end.max(ts.span.end_1based());
            }
            TopologySpanKind::TransmembraneHelix => {
                if ts.span.end_1based() < rs {
                    trims_n_tm = true;
                }
                if ts.span.start_1based() > re {
                    trims_c_tm = true;
                }
            }
            TopologySpanKind::SignalPeptide
            | TopologySpanKind::LowComplexityIdr
            | TopologySpanKind::CoiledCoil => {}
        }
    }
    let trims_sp = excised_sp_end > 0;
    let trims_tm = trims_n_tm || trims_c_tm;
    let mut trims_idr = false;
    for ts in &crop.topology_spans {
        if ts.kind == TopologySpanKind::LowComplexityIdr
            && (ts.span.end_1based() > re
                || (ts.span.start_1based() < rs && rs > excised_sp_end.saturating_add(1)))
        {
            trims_idr = true;
        }
    }
    let trims_extra_n = if trims_sp {
        rs > excised_sp_end.saturating_add(1) && !trims_n_tm
    } else {
        (crop.trimmed_n_term_residues > 0 || rs > 1) && !trims_n_tm
    };
    let trims_extra_c = crop.trimmed_c_term_residues > 0 && !trims_c_tm;
    let trims_overhang = trims_idr || trims_extra_n || trims_extra_c;
    match (trims_sp, trims_tm, trims_overhang) {
        (true, false, false) => CropReason::SignalPeptideOnly,
        (false, true, false) => CropReason::TransmembraneAnchor,
        (false, false, _) => CropReason::DisorderedOverhang,
        _ => CropReason::MixedOverhang,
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

/// Proof token attesting that clade evolutionary depth meets Goldenzweig et al. (2016)
/// *Mol. Cell* 63:337–346 PROSS depth (`neff >= MIN_PROSS_MSA_NEFF (20.0) && sampled_rows >= 5`)
/// without synthetic 3Di pseudocount blending (`INV-S3B-PROSS-DEPTH-AND-REBASE-1`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ProssDeepCladeEvidence {
    neff: f32,
    sampled_rows: usize,
}

const _: () = assert!(core::mem::size_of::<ProssDeepCladeEvidence>() <= 16);

impl ProssDeepCladeEvidence {
    #[inline]
    #[must_use]
    pub(crate) fn try_new(neff: f32, sampled_rows: usize) -> Option<Self> {
        if neff.is_finite()
            && neff >= MIN_PROSS_MSA_NEFF
            && sampled_rows >= DeepCladeEvidence::MIN_SAMPLED_ROWS
        {
            Some(Self { neff, sampled_rows })
        } else {
            None
        }
    }
}

/// Closed 1-byte abstention reason for pre-4-layer soluble core cropping (`INV-S3B-COMPARTMENT-TOPOLOGY-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SolubleCropAbstentionReason {
    /// Type-I (`SP + 1 TM`) receptor audited under `Cytosolic` intent whose post-TM1 intracellular
    /// segment lacks a folded `>= 40 aa` core; abstains instead of leaking the extracellular ectodomain.
    NoFoldedCytosolicCore = 1,
}

const _: () = assert!(core::mem::size_of::<SolubleCropAbstentionReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SolubleCropAbstentionReason>>() == 1);

impl SolubleCropAbstentionReason {
    #[inline]
    #[must_use]
    pub(crate) const fn as_message(self) -> &'static str {
        match self {
            Self::NoFoldedCytosolicCore => {
                "Type I single-pass transmembrane receptor lacks a folded >= 40 aa intracellular cytosolic core; soluble-core cropping abstained to avoid proposing the extracellular ectodomain under Cytosolic intent (switch to Secreted intent for the ectodomain or Membrane intent)."
            }
        }
    }
}

/// Closed 1-byte authority level of a [`ReferenceAnchor`] (`INV-P0-1-MPNN-TEMPLATE-AUTHORITY-1`).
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
/// matched cluster members, and `.p3d` structural templates so `Mpnn3dOnly` can never print
/// `"cluster centroid"`, cite `"Hopf et al., 2017"`, or format a `.p3d` template as
/// `"Parent-anchored"` at compile time.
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
    /// `.p3d` 3D structural template backing `Mpnn3dOnly` when no explicit `parent` was supplied.
    StructureTemplate { template_acc: Option<String> },
}

impl ReferenceAnchor {
    #[inline]
    #[must_use]
    pub(crate) const fn authority(&self) -> AnchorAuthority {
        match self {
            Self::ExplicitParent { .. } => AnchorAuthority::ExplicitParent,
            Self::ExplicitClusterCentroid { .. } => AnchorAuthority::ExplicitCluster,
            Self::AutoClusterCentroid { .. } | Self::StructureTemplate { .. } => {
                AnchorAuthority::Unanchored
            }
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
    pub(crate) const fn is_structure_template(&self) -> bool {
        matches!(self, Self::StructureTemplate { .. })
    }

    #[inline]
    #[must_use]
    fn centroid_accession(&self) -> Option<&str> {
        match self {
            Self::ExplicitParent { .. } | Self::StructureTemplate { .. } => None,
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
            Self::StructureTemplate { template_acc, .. } => {
                format_acc_label("3D template", template_acc.as_deref())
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
            Self::ExplicitParent { .. } | Self::StructureTemplate { .. } => {
                self.format_score_reference_label()
            }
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
    /// Unanchored query matched a high-identity (`>= 90%`) cluster centroid/member or `.p3d`
    /// template without explicit parent anchoring or confirmed destabilizing defect; raw
    /// ortholog-to-reference `ΔE` is retired to avoid scoring natural divergence or crystal
    /// engineering mutations as user-introduced defects.
    AbstainedUnanchoredOrtholog {
        aligned_pct_id: f32,
        reference: ReferenceAnchor,
    },
    /// All parent-relative mutations lie strictly outside the aligned MSA / 3D scored span
    /// (zero scored in-domain mutations), so emitting `ΔE = 0.0 / nearly_neutral` would be
    /// misleading (`INV-1`, `COH-FITNESS-UNSCORED-ZERO-1`).
    AbstainedParentMutationsOutsideDomain {
        unscored_positions: Vec<ConstructPos1>,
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
        let verdict = FitnessVerdict::from_evaluated_summary(&summary);
        Self::Scored {
            summary: Box::new(summary),
            verdict,
            reference,
            aligned_cols_in_mature,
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
            | Self::AbstainedUnanchoredOrtholog { .. }
            | Self::AbstainedParentMutationsOutsideDomain { .. }
            | Self::NotApplicable => None,
        }
    }

    /// Returns `true` iff this outcome originated from standalone 3D `Mpnn3dOnly` scoring or a
    /// `ReferenceAnchor::StructureTemplate` (`INV-PR3-ANCHOR-COMPILE-TIME-1`).
    #[inline]
    #[must_use]
    pub(crate) fn is_mpnn_3d_only(&self) -> bool {
        match self {
            Self::Scored {
                summary, reference, ..
            } => {
                summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly)
                    || reference.is_structure_template()
            }
            Self::AbstainedLowIdentity { reference, .. }
            | Self::AbstainedLowCoverage { reference, .. }
            | Self::AbstainedUnanchoredOrtholog { reference, .. }
            | Self::AbstainedParentMutationsOutsideDomain { reference, .. } => {
                reference.is_structure_template()
            }
            Self::ExplicitParentMismatch(_)
            | Self::AbstainedShallowClade { .. }
            | Self::NotApplicable => false,
        }
    }

    /// Returns `true` iff this fitness outcome is anchored to an explicit user-supplied parent
    /// sequence (`RW-8` / `INV-3`).
    #[inline]
    #[must_use]
    pub(crate) fn is_explicit_parent_anchored(&self) -> bool {
        match self {
            Self::ExplicitParentMismatch(_) => true,
            Self::Scored { reference, .. }
            | Self::AbstainedLowIdentity { reference, .. }
            | Self::AbstainedLowCoverage { reference, .. }
            | Self::AbstainedUnanchoredOrtholog { reference, .. }
            | Self::AbstainedParentMutationsOutsideDomain { reference, .. } => {
                matches!(reference, ReferenceAnchor::ExplicitParent { .. })
            }
            Self::AbstainedShallowClade { .. } | Self::NotApplicable => false,
        }
    }

    /// Projects [`Self`] onto a `CroppedCore` span (`rec_span`), degrading non-`Mpnn3dOnly`
    /// outcomes lockstep to [`Self::AbstainedShallowClade`] whenever the cropped clade degraded to
    /// [`CladeEvalOutcome::ShallowClade`].
    #[must_use]
    pub(crate) fn for_cropped_span_with_clade(
        &self,
        rec_span: ConstructSpan1,
        cropped_clade: &CladeEvalOutcome,
    ) -> Self {
        if matches!(self, Self::ExplicitParentMismatch(_)) {
            return self.clone();
        }
        if !self.is_mpnn_3d_only()
            && let CladeEvalOutcome::ShallowClade {
                neff,
                aligned_pct_id,
                reason,
                ..
            } = cropped_clade
        {
            return Self::AbstainedShallowClade {
                neff: *neff,
                aligned_pct_id: *aligned_pct_id,
                reason: *reason,
            };
        }
        self.for_cropped_span(rec_span)
    }

    /// Projects [`Self`] onto a `CroppedCore` span (`rec_span`) without inflating coverage across
    /// internal gaps or leaking excised `unscored_out_of_domain_positions` (`INV-PR4-FITNESS-SCOPE-1`).
    #[must_use]
    pub(crate) fn for_cropped_span(&self, rec_span: ConstructSpan1) -> Self {
        if let Self::AbstainedParentMutationsOutsideDomain {
            unscored_positions,
            reference,
        } = self
        {
            let rs = rec_span.start_1based();
            let re = rec_span.end_1based();
            let retained: Vec<ConstructPos1> = unscored_positions
                .iter()
                .copied()
                .filter(|p| {
                    let v = p.get();
                    v >= rs && v <= re
                })
                .collect();
            return if retained.is_empty() {
                Self::NotApplicable
            } else {
                Self::AbstainedParentMutationsOutsideDomain {
                    unscored_positions: retained,
                    reference: reference.clone(),
                }
            };
        }
        let Self::Scored {
            summary,
            verdict,
            reference,
            aligned_cols_in_mature,
        } = self
        else {
            return self.clone();
        };
        let Some(pvault_core::epistasis::FitnessScope::DomainScoped { scored_span, .. }) =
            summary.fitness_scope
        else {
            return self.clone();
        };
        let rs = rec_span.start_1based();
        let re = rec_span.end_1based();
        let Some(clipped_span) = ConstructSpan1::from_raw_1based(
            scored_span.start_1based().max(rs),
            scored_span.end_1based().min(re),
        ) else {
            return Self::NotApplicable;
        };
        let trimmed_from_scored = clipped_span
            .start_1based()
            .saturating_sub(scored_span.start_1based())
            .saturating_add(
                scored_span
                    .end_1based()
                    .saturating_sub(clipped_span.end_1based()),
            );
        let base_aligned = if *aligned_cols_in_mature > 0 {
            *aligned_cols_in_mature
        } else {
            scored_span.len_u16()
        };
        let cropped_aligned_cols = base_aligned
            .saturating_sub(trimmed_from_scored)
            .min(clipped_span.len_u16());
        let glocal_min = pvault_core::epistasis::GLOCAL_MIN_DOMAIN_LEN;
        if clipped_span.len_u16() < glocal_min || cropped_aligned_cols < glocal_min {
            return Self::NotApplicable;
        }
        let cs = clipped_span.start_1based();
        let ce = clipped_span.end_1based();
        let filtered_unscored: Vec<ConstructPos1> = summary
            .unscored_out_of_domain_positions
            .iter()
            .copied()
            .filter(|p| {
                let v = p.get();
                v >= rs && v <= re && (v < cs || v > ce)
            })
            .collect();
        let cropped_cov_pct = ((f32::from(cropped_aligned_cols) * 100.0
            / f32::from(rec_span.len_u16().max(1)))
        .clamp(0.1, 100.0)
            * 10.0)
            .round()
            / 10.0;
        let next_scope = if filtered_unscored.is_empty() && cropped_cov_pct >= 75.0 {
            pvault_core::epistasis::FitnessScope::WholeCargo
        } else {
            pvault_core::epistasis::FitnessScope::DomainScoped {
                scored_span: clipped_span,
                cargo_coverage_pct: cropped_cov_pct,
            }
        };
        let mut updated = summary.as_ref().clone();
        updated.fitness_scope = Some(next_scope);
        updated.unscored_out_of_domain_positions = filtered_unscored;
        Self::Scored {
            summary: Box::new(updated),
            verdict: *verdict,
            reference: reference.clone(),
            aligned_cols_in_mature: cropped_aligned_cols,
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
    UnalignedMismatch {
        aligned_cols: usize,
        aligned_pct_id: f32,
    },
    /// User-explicit `--cluster-id`/`--family` pin failed the Karlin–Altschul homology admission
    /// gate against the submitted construct (`INV-AUDIT-ADT-TRUST-3`).
    UnrelatedExplicitPin(crate::search_seed::ExplicitClusterPinMismatch),
    ShallowClade {
        cluster_homologs: usize,
        aligned_homologs: usize,
        neff: f32,
        aligned_pct_id: f32,
        reason: ShallowCladeReason,
    },
    Audited {
        cluster_homologs: usize,
        aligned_homologs: usize,
        aligned_cols: u16,
        neff: f32,
        aligned_pct_id: f32,
        /// Honest expressed/eval-frame 1-based span actually aligned to the clade MSA (`P0-4`).
        aligned_span: Option<ConstructSpan1>,
        /// Uncovered non-tag globular flanks (`>= 45 aa`) that remained unaligned after bounded
        /// iterative search (`P0-4`), emitted as `Info: UNAUDITED_UNALIGNED_SEGMENT`.
        unaudited_segments: Vec<ConstructSpan1>,
        violations: Vec<ConstructColumnViolationDto>,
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
    /// Safe structural homology floor (`40.0%`; Rost 1999 twilight zone / Sander & Schneider 1991)
    /// below which zero-violation clade conservation requires [`DeepCladeEvidence`]
    /// (`neff >= 5.0 && aligned_homologs >= 5`, `INV-W4A-7`).
    pub(crate) const TWILIGHT_ZONE_DEEP_CLADE_ID_PCT: f32 = 40.0;

    /// Clamps any non-empty aligned clade's effective depth to a finite value `>= 1.0`
    /// (`INV-W3-RW12-NEFF-2`: since the weighted sum of any non-empty alignment is `>= 1.0`, an audited
    /// or shallow aligned clade can never carry `neff == 0.0` or `NaN`).
    #[inline]
    #[must_use]
    pub(crate) fn sanitize_aligned_neff(raw_neff: f32) -> f32 {
        if raw_neff.is_finite() {
            raw_neff.max(1.0)
        } else {
            1.0
        }
    }

    /// Evaluates whether a zero-violation clade fails closed into [`Self::ShallowClade`] and
    /// returns the exact [`ShallowCladeReason`]. Shared identically by [`Self::from_alignment`]
    /// and [`Self::for_cropped_span`] (`INV-W4A-7`).
    #[inline]
    #[must_use]
    fn classify_zero_violation_shallow_reason(
        aligned_homologs: usize,
        neff: f32,
        aligned_pct_id: f32,
    ) -> Option<ShallowCladeReason> {
        if aligned_homologs < 2 || !neff.is_finite() || neff <= 1.5 {
            Some(ShallowCladeReason::SingletonOrLowNeff)
        } else if aligned_pct_id < Self::TWILIGHT_ZONE_DEEP_CLADE_ID_PCT
            && DeepCladeEvidence::try_new(neff, aligned_homologs).is_none()
        {
            Some(ShallowCladeReason::TwilightZoneShallowClade)
        } else {
            None
        }
    }

    /// Single-authority evaluated clade sequence count (`INV-W3C-HOMOLOG-NEFF-PARITY-1`),
    /// returning `Some(cluster_homologs)` for [`Self::Audited`] and [`Self::ShallowClade`] and
    /// `None` otherwise so `ChainViabilityDto.homolog_count` matches the exact clade set that
    /// produced `neff`.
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

    /// Single-authority effective clade depth (`INV-W3-RW12-NEFF-2`), returning `Some(neff >= 1.0)`
    /// for [`Self::Audited`] and [`Self::ShallowClade`] and `None` otherwise.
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

    /// Builds [`Self`] from alignment statistics, discarding any raw violations whenever the chain
    /// fails the `15.0%` identity / non-empty alignment gate (`UnalignedMismatch`) or is a
    /// singleton (`aligned_homologs < 2`).
    ///
    /// For multi-sequence low-diversity (`neff <= 1.5`) or low-identity twilight-zone
    /// shallow clades (`aligned_pct_id < 40.0%` and `DeepCladeEvidence::try_new == None`),
    /// zero-violation queries fail closed into [`Self::ShallowClade`] (never emitting a false-green
    /// `CLADE_CONSERVATION_PASS`), while explicit conserved-column violations stay [`Self::Audited`]
    /// with a guaranteed finite `neff >= 1.0` (`INV-W3-RW12-NEFF-2`).
    #[must_use]
    pub(crate) fn from_alignment(
        stats: CladeAlignmentStats,
        violations: Vec<ConstructColumnViolationDto>,
    ) -> Self {
        if stats.aligned_cols == 0
            || !stats.aligned_pct_id.is_finite()
            || stats.aligned_pct_id < Self::MIN_ALIGNED_IDENTITY_PCT
        {
            Self::UnalignedMismatch {
                aligned_cols: stats.aligned_cols,
                aligned_pct_id: if stats.aligned_pct_id.is_finite() {
                    stats.aligned_pct_id
                } else {
                    0.0
                },
            }
        } else if stats.aligned_homologs < 2 || !stats.aligned_neff.is_finite() {
            Self::ShallowClade {
                cluster_homologs: stats.cluster_homologs.max(stats.aligned_homologs),
                aligned_homologs: stats.aligned_homologs,
                neff: Self::sanitize_aligned_neff(stats.aligned_neff),
                aligned_pct_id: stats.aligned_pct_id,
                reason: ShallowCladeReason::SingletonOrLowNeff,
            }
        } else {
            let safe_neff = Self::sanitize_aligned_neff(stats.aligned_neff);
            if violations.is_empty()
                && let Some(reason) = Self::classify_zero_violation_shallow_reason(
                    stats.aligned_homologs,
                    safe_neff,
                    stats.aligned_pct_id,
                )
            {
                Self::ShallowClade {
                    cluster_homologs: stats.cluster_homologs.max(stats.aligned_homologs),
                    aligned_homologs: stats.aligned_homologs,
                    neff: safe_neff,
                    aligned_pct_id: stats.aligned_pct_id,
                    reason,
                }
            } else {
                Self::Audited {
                    cluster_homologs: stats.cluster_homologs.max(stats.aligned_homologs),
                    aligned_homologs: stats.aligned_homologs,
                    aligned_cols: u16::try_from(stats.aligned_cols).unwrap_or(u16::MAX),
                    neff: safe_neff,
                    aligned_pct_id: stats.aligned_pct_id,
                    aligned_span: None,
                    unaudited_segments: Vec::new(),
                    violations,
                }
            }
        }
    }

    /// Reconciles an MSA-origin [`FitnessEvalOutcome`] against the finalized [`CladeEvalOutcome`]
    /// so `ShallowClade` / `neff <= 1.5` clades always map to
    /// [`FitnessEvalOutcome::AbstainedShallowClade`] and `NoCluster`/`UnalignedMismatch`/
    /// `EmptyWhereFilter` map to [`FitnessEvalOutcome::NotApplicable`].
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
            } => FitnessEvalOutcome::AbstainedShallowClade {
                neff: Self::sanitize_aligned_neff(*neff),
                aligned_pct_id: *aligned_pct_id,
                reason: *reason,
            },
            Self::NoCluster
            | Self::EmptyWhereFilter
            | Self::UnalignedMismatch { .. }
            | Self::UnrelatedExplicitPin(_) => FitnessEvalOutcome::NotApplicable,
        }
    }

    /// Returns `true` iff any clade violation on this chain was actually escalated to a blocking
    /// `UltraconservedError` or a `ConservativeWarning` at a 3D-verified cofactor-contact site
    /// (never `CladeDivergenceInfo`, preventing self-contradictory `EPISTASIS_FITNESS_SKIPPED`
    /// prose claiming a confirmed violation was reported above).
    #[inline]
    #[must_use]
    pub(crate) fn has_confirmed_active_site_defect(&self) -> bool {
        self.violations().iter().any(|v| {
            v.severity_tier == pvault_query::reader::ViolationSeverityTier::UltraconservedError
                || (v.severity_tier
                    == pvault_query::reader::ViolationSeverityTier::ConservativeWarning
                    && v.in_cofactor_contact)
        })
    }

    /// Returns `true` iff any clade violation on this chain was escalated to
    /// `UltraconservedError` or `ConservativeWarning` (including cofactor-contact violations,
    /// excluding `CladeDivergenceInfo`; `INV-A3-TRADEOFF-DIAG-2`).
    #[inline]
    #[must_use]
    pub(crate) fn has_escalated_conservation_violation(&self) -> bool {
        self.violations().iter().any(|v| {
            matches!(
                v.severity_tier,
                pvault_query::reader::ViolationSeverityTier::UltraconservedError
                    | pvault_query::reader::ViolationSeverityTier::ConservativeWarning
            )
        })
    }

    #[must_use]
    pub(crate) fn violations(&self) -> &[ConstructColumnViolationDto] {
        match self {
            Self::Audited { violations, .. } => violations.as_slice(),
            Self::NoCluster
            | Self::EmptyWhereFilter
            | Self::UnalignedMismatch { .. }
            | Self::UnrelatedExplicitPin(_)
            | Self::ShallowClade { .. } => &[],
        }
    }

    /// Projects [`Self`] onto a `CroppedCore` span, filtering `Audited.violations` to `span`.
    /// If cropping removes all violations from a low-diversity (`neff <= 1.5`) or
    /// twilight-zone shallow (`aligned_pct_id < 40.0%`, `DeepCladeEvidence == None`) cluster,
    /// degrades to [`Self::ShallowClade`] so `CroppedCore` never emits a false-green PASS
    /// (`INV-W4A-7`).
    #[must_use]
    pub(crate) fn for_cropped_span(&self, span: ConstructSpan1) -> Self {
        let cs = span.start_1based();
        let ce = span.end_1based();
        match self {
            Self::Audited {
                cluster_homologs,
                aligned_homologs,
                aligned_cols,
                neff,
                aligned_pct_id,
                aligned_span,
                unaudited_segments,
                violations,
            } => {
                let safe_neff = Self::sanitize_aligned_neff(*neff);
                let cropped_violations: Vec<_> = violations
                    .iter()
                    .filter(|v| {
                        v.query_pos_1based
                            .is_none_or(|p| p.get() >= cs && p.get() <= ce)
                    })
                    .cloned()
                    .collect();
                let cropped_aligned_span = aligned_span.and_then(|sp| sp.intersect(span));
                let cropped_aligned_cols = match (aligned_span, cropped_aligned_span) {
                    (Some(_), Some(c)) => (*aligned_cols).min(c.len_u16()),
                    (Some(_), None) => 0,
                    (None, _) => (*aligned_cols).min(span.len_u16()),
                };
                let cropped_unaudited: Vec<_> = unaudited_segments
                    .iter()
                    .filter_map(|&sp| {
                        let clipped = sp.intersect(span)?;
                        (usize::from(clipped.len_u16()) >= 45).then_some(clipped)
                    })
                    .collect();
                if cropped_violations.is_empty()
                    && let Some(reason) = Self::classify_zero_violation_shallow_reason(
                        *aligned_homologs,
                        safe_neff,
                        *aligned_pct_id,
                    )
                {
                    Self::ShallowClade {
                        cluster_homologs: (*cluster_homologs).max(*aligned_homologs),
                        aligned_homologs: *aligned_homologs,
                        neff: safe_neff,
                        aligned_pct_id: *aligned_pct_id,
                        reason,
                    }
                } else {
                    Self::Audited {
                        cluster_homologs: *cluster_homologs,
                        aligned_homologs: *aligned_homologs,
                        aligned_cols: cropped_aligned_cols,
                        neff: safe_neff,
                        aligned_pct_id: *aligned_pct_id,
                        aligned_span: cropped_aligned_span,
                        unaudited_segments: cropped_unaudited,
                        violations: cropped_violations,
                    }
                }
            }
            other => other.clone(),
        }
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
            CladeEvalOutcome::UnalignedMismatch { .. } if !is_explicitly_anchored => {
                clear_cluster_identity_annotations(&mut annotations);
                annotations.compartment_hints.clear();
                Self::UnmatchedOrphan {
                    annotations,
                    clade_outcome: CladeEvalOutcome::NoCluster,
                }
            }
            CladeEvalOutcome::UnalignedMismatch { .. } => {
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

/// Closed outcome ADT for a single mutagenic rescue track (`PROSS` or `SERp`).
///
/// Enforces the non-empty [`Self::Proposed`] invariant through [`Self::from_proposals`] and
/// [`Self::from_optional_abstention`] so silent empty rescue vectors cannot occur (`INV-W0-3`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum RescueTrackOutcome<T, R> {
    #[default]
    NotRequested,
    Skipped(R),
    NoneNeeded,
    Proposed(Vec<T>),
}

impl<T, R> RescueTrackOutcome<T, R> {
    /// Maps an empty proposal list to [`Self::NoneNeeded`] and a non-empty list to
    /// [`Self::Proposed`].
    #[must_use]
    pub(crate) fn from_proposals(items: Vec<T>) -> Self {
        if items.is_empty() {
            Self::NoneNeeded
        } else {
            Self::Proposed(items)
        }
    }

    /// Resolves an optional abstention reason first; otherwise delegates to [`Self::from_proposals`].
    #[must_use]
    pub(crate) fn from_optional_abstention(items: Vec<T>, abstention: Option<R>) -> Self {
        match abstention {
            Some(reason) => Self::Skipped(reason),
            None => Self::from_proposals(items),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_skipped(&self) -> bool {
        matches!(self, Self::Skipped(_))
    }

    #[inline]
    #[must_use]
    pub(crate) fn proposals(&self) -> &[T] {
        match self {
            Self::Proposed(items) => items.as_slice(),
            Self::NotRequested | Self::Skipped(_) | Self::NoneNeeded => &[],
        }
    }
}

/// Companion non-mutagenic metadata carried alongside `pross_outcome` and `serp_outcome` so
/// `ConstructRescueReportDto` is materialized from a single source of truth.
#[derive(Clone, Debug)]
pub(crate) struct RescueReportMeta {
    pub(crate) rescue_note: Option<String>,
    pub(crate) pross_rescue_source: Option<pvault_3d::ProssRescueSource>,
}

/// Materializes the wire [`ConstructRescueReportDto`] directly from `pross_outcome`,
/// `serp_outcome`, and `meta`.
#[must_use]
pub(super) fn materialize_construct_rescue_dto(
    pross_outcome: &RescueTrackOutcome<
        pvault_3d::ProssRescueMutationDto,
        crate::rescue::ProssRescueAbstention,
    >,
    serp_outcome: &RescueTrackOutcome<pvault_3d::SerpPatchDto, crate::rescue::SerpRescueAbstention>,
    meta: Option<&RescueReportMeta>,
) -> Option<ConstructRescueReportDto> {
    let meta = meta?;
    let pross_rescue_mutations = pross_outcome.proposals().to_vec();
    let pross_rescue_source = (!pross_rescue_mutations.is_empty())
        .then_some(meta.pross_rescue_source)
        .flatten();
    Some(ConstructRescueReportDto {
        pross_rescue_mutations,
        pross_rescue_source,
        serp_patches: serp_outcome.proposals().to_vec(),
        rescue_note: meta.rescue_note.clone(),
    })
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

/// Closed 1-byte classifier of why a solvent-exposed free cysteine is protected under the
/// universal secreted-monomer cysteine invariant (`RW-1`, `size_of::<Option<Self>>() == 1`),
/// preventing `Cys -> Ser/Ala` mutation advice and `cys_scrubbed` mutations regardless of
/// `SingleCopy` vs `MultiCopy`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MonomericSecretedCysGuardReason {
    /// Single-copy `FullIgHeavy` (`H1` / `H1L1`) canonical core-hinge `C-x(2)-C` HC–HC disulfide
    /// cysteine (advises full `H2L2` stoichiometry submission instead of `Ser/Ala` mutation).
    IgGCoreHingeSingleCopy = 1,
    /// `Secreted`-intent cysteine on a monomeric template residing in an Ig-constant fold
    /// (`PF07654` / `C1-set` + `<= 8 aa` C-terminal interchain tail) or `IgG` hinge motif
    /// (`CPPCP` / `is_igg_core_hinge_cys`), regardless of `SingleCopy` vs `MultiCopy`.
    IgConstantOrHingeMonomeric = 2,
    /// `Secreted`-intent cysteine on a monomeric predicted template whose modeled residue has
    /// decoded `pLDDT < 70` (low-confidence flexible/interchain loop).
    LowPlddtLoopMonomeric = 3,
}

const _: () = assert!(core::mem::size_of::<MonomericSecretedCysGuardReason>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MonomericSecretedCysGuardReason>>() == 1);

/// Protected solvent-exposed cysteine entry paired with its closed [`MonomericSecretedCysGuardReason`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProtectedMonomericSecretedCys {
    pub(crate) pos: ConstructPos1,
    pub(crate) reason: MonomericSecretedCysGuardReason,
}

/// Closed 1-byte guard governing `ODD_CYSTEINE_COUNT_SECRETED` remediation when unmodeled
/// secreted cysteines reside on a monomeric template (`RW-1`, `size_of::<Option<Self>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum UnmodeledSecretedCysGuard {
    /// Standard unmodeled secreted cysteine parity warning.
    #[default]
    None = 0,
    /// Unmodeled secreted cysteine(s) on a monomeric Ig-constant/hinge or unmodeled-loop template:
    /// emit `Info` quaternary/loop verification guidance rather than `Cys -> Ser/Ala` mutation.
    MonomericIgOrUnmodeledLoop = 1,
}

const _: () = assert!(core::mem::size_of::<UnmodeledSecretedCysGuard>() == 1);
const _: () = assert!(core::mem::size_of::<Option<UnmodeledSecretedCysGuard>>() == 1);

/// Cohesive borrowed input context for [`SurfaceCysEval::from_surface_audit_with_context`]
/// (`RW-1`, `RW-3`, `RW-7`), avoiding positional multi-argument / multi-boolean proliferation.
#[derive(Copy, Clone)]
pub(crate) struct SurfaceCysEvalContext<'a> {
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) cofactors: &'a [CofactorAnnotationDto],
    pub(crate) interchain_disulfide_coverage: InterchainDisulfideCoverage,
    pub(crate) ig_class: super::biology::IgBiologyClass,
    pub(crate) copy_stoichiometry: super::biology::ChainCopyStoichiometry,
    pub(crate) expressed_residues: &'a [Residue],
    pub(crate) putative_lowres_conserved_disulfides:
        &'a [crate::surface_and_rescue::PutativeConservedDisulfidePair],
    /// Active 1-based slice bounds (`None` on full-length raw views; `Some(rec_span)` on
    /// `post_crop` views) used to filter `putative_lowres_conserved_disulfides` strictly to
    /// pairs whose both endpoints reside within the active slice.
    pub(crate) active_slice_span: Option<ConstructSpan1>,
    /// Sorted 1-based exposed free Cys positions modeled on a monomeric domain/template (used on
    /// composite chains where one sibling domain is co-complex experimental while another is
    /// monomeric; when `interchain_disulfide_coverage != CoComplexEvaluated`, all positions are
    /// monomeric automatically).
    pub(crate) monomeric_exposed_cys_1based: &'a [ConstructPos1],
    /// Sorted 1-based exposed free Cys positions whose modeled predicted-template residue has
    /// decoded `pLDDT < 70` (`RW-1`).
    pub(crate) low_plddt_exposed_cys_1based: &'a [ConstructPos1],
    /// Sorted `PF07654` / `C1-set` Ig-constant domain spans on this chain (`RW-1`).
    pub(crate) ig_constant_spans: &'a [ConstructSpan1],
    /// Monomeric-template unmodeled-loop/Ig-constant guard for `ODD_CYSTEINE_COUNT_SECRETED` (`RW-1`).
    pub(crate) unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard,
}

/// Single-authority 3D surface & cysteine redox evaluation outcome (`INV-W0-4`,
/// `INV-D2-DISULFIDE-METAL-PRECEDENCE-1`, `INV-S3B-DOMAK-FURIN-LINKER-MULTIMER-4`,
/// `RW-1`, `RW-3`, `RW-7`).
///
/// Separates actionable exposed free cysteines from membrane/intent-suppressed exposed free
/// cysteines, tags universal secreted-monomer protected cysteines (low-pLDDT `< 70` loop,
/// `PF07654` Ig-constant/tail, or `CPPCP`/`IgG` hinge across `SingleCopy` and `MultiCopy`) so
/// neither diagnostics nor `cys_scrubbed` advise `Cys -> Ser/Ala`, and precomputes cytosolic
/// disulfide actionability strictly outside `diagnostics/`.
#[derive(Clone, Debug, Default)]
pub(crate) enum SurfaceCysEval {
    #[default]
    Skipped,
    Audited {
        actionable_exposed_free_cys: Vec<pvault_3d::ExposedFreeCysDto>,
        actionable_exposed_free_cys_total_count: u16,
        suppressed_exposed_free_cys_count: u16,
        /// Unique `ExposedFreeThiol` endpoints suppressed by `putative_lowres_conserved_disulfides`
        /// (strictly disjoint from `suppressed_exposed_free_cys_count` membrane suppression; `0`
        /// under `Membrane` intent; `1` for Exposed+Buried, `2` for Exposed+Exposed).
        putative_disulfide_suppressed_exposed_count: u16,
        /// Putative conserved intrachain disulfide pairs in the active slice on lower-resolution
        /// (`> 2.2 Å`) or homolog (`< 98%` ID) templates (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`).
        putative_lowres_conserved_disulfides:
            Vec<crate::surface_and_rescue::PutativeConservedDisulfidePair>,
        /// Subset of `actionable_exposed_free_cys` protected from `Cys -> Ser/Ala` mutation under
        /// `RW-1` (monomeric low-pLDDT `< 70` loops, Ig-constant `PF07654` + tail, and `IgG` hinge
        /// `CPPCP` across both `SingleCopy` and `MultiCopy`).
        protected_monomeric_secreted_cys: Vec<ProtectedMonomericSecretedCys>,
        /// Monomeric-template unmodeled-loop/Ig-constant guard for `ODD_CYSTEINE_COUNT_SECRETED`.
        unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard,
        disulfide_pairs_total_count: u16,
        /// Structural intra-chain disulfide pairs (excluding catalytic `C-x-x-C` and verified
        /// flavoprotein `C-x(4)-C` dithiols), plus any untruncated overflow beyond the 16-entry
        /// `disulfide_pairs` DTO counted conservatively as structural.
        structural_disulfide_pairs_count: u16,
        /// Exact pre-classified structural intra-chain disulfide pairs (excluding catalytic
        /// `C-x-x-C` and verified flavoprotein `C-x(4)-C` dithiols) for zero-reclassification
        /// Stage-4 diagnostic rendering (`INV-AUDIT-WRITEONLY-SINK-1`).
        structural_disulfide_pairs: Vec<pvault_3d::DisulfideCysPairDto>,
        interchain_disulfide_cys_count: u16,
        metal_coordinated_cys_count: u16,
        buried_free_cys_count: u16,
        disulfide_in_cytosolic_actionable: bool,
        interchain_disulfide_coverage: InterchainDisulfideCoverage,
    },
}

/// Returns `true` iff a single `'/'`-delimited prosthetic metal label token denotes a soft $d^{10}$
/// `Zn`/`Cd`/`Cu` (including dinuclear `CUA`) or explicit mononuclear `Fe`-thiolate center
/// (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1`), intentionally excluding generic non-thiolate `"iron"`
/// prose (e.g., `"non-heme iron"`, `"di-iron"`).
fn token_is_soft_thiolate_metal(tok: &str, class: CofactorClass) -> bool {
    use super::holo_propagate::{CanonicalCofactorGroup, canonical_cofactor_chemical_group};

    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return false;
    }
    if matches!(
        canonical_cofactor_chemical_group(trimmed, class),
        Some(CanonicalCofactorGroup::Zinc | CanonicalCofactorGroup::Copper)
    ) {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    matches!(lower.as_str(), "cd" | "cua" | "fe" | "fe2")
        || lower.contains("cd2+")
        || lower.contains("cadmium")
        || lower.contains("fe2+")
        || lower.contains("fe3+")
        || lower.contains("fe(2+)")
        || lower.contains("rubredoxin")
}

/// Exempts soft $d^{10}$ `Zn`/`Cd`/`Cu` and mononuclear `Fe`-thiolate cages from oxidizing
/// `SHuffle`/`Origami` recommendations (`INV-D2-DISULFIDE-METAL-PRECEDENCE-1`).
fn has_soft_thiolate_metal_cage(
    cofactors: &[CofactorAnnotationDto],
    surf: &ChainSurfaceAuditDto,
) -> bool {
    if surf.metal_coordinated_cysteines_count >= 3 {
        return true;
    }
    surf.metal_coordinated_cysteines_count >= 2
        && cofactors.iter().any(|cf| {
            cf.cofactor_class == CofactorClass::ProstheticMetalOrRedox
                && cf
                    .label
                    .split('/')
                    .any(|tok| token_is_soft_thiolate_metal(tok, cf.cofactor_class))
        })
}

/// Returns `true` iff `cofactors` contains a flavin prosthetic cofactor (`FAD`, `FMN`, or
/// `"flavin"`) via canonical chemical-group matching (`RW-7`).
#[inline]
fn has_flavin_prosthetic_cofactor(cofactors: &[CofactorAnnotationDto]) -> bool {
    cofactors.iter().any(|cf| {
        super::holo_propagate::canonical_cofactor_chemical_group(&cf.label, cf.cofactor_class)
            == Some(super::holo_propagate::CanonicalCofactorGroup::Flavin)
    })
}

/// Returns `true` iff `cofactors` contains a pyridine nucleotide cofactor (`NAD`, `NAP`, `NAI`,
/// `NDP`, or `"NAD(P)"`) via canonical chemical-group matching (`RW-7`).
#[inline]
fn has_nad_cofactor(cofactors: &[CofactorAnnotationDto]) -> bool {
    cofactors.iter().any(|cf| {
        super::holo_propagate::canonical_cofactor_chemical_group(&cf.label, cf.cofactor_class)
            == Some(super::holo_propagate::CanonicalCofactorGroup::Nad)
    })
}

/// Returns `true` iff `residues` at `[min(i,j)..=max(i,j)]` (`|i - j| == 5`) matches the canonical
/// Class I pyridine nucleotide-disulfide oxidoreductase active-site hexapeptide
/// `C-[VLI]-N-[VLI]-G-C` (PROSITE `PS00076`; Pai & Schulz 1983, *J. Biol. Chem.* 258:1752–1757;
/// Argyrou & Blanchard 2004, *Prog. Nucleic Acid Res. Mol. Biol.* 78:89–142).
#[inline]
fn matches_class1_oxidoreductase_cxxxxc_hexapeptide(
    residues: &[Residue],
    res_i_1based: u16,
    res_j_1based: u16,
) -> bool {
    if res_i_1based.abs_diff(res_j_1based) != 5 {
        return false;
    }
    let lo1 = res_i_1based.min(res_j_1based);
    let Some(lo0) = usize::from(lo1).checked_sub(1) else {
        return false;
    };
    let Some(win) = residues.get(lo0..=lo0 + 5) else {
        return false;
    };
    win[0] == Residue::C
        && matches!(win[1], Residue::V | Residue::L | Residue::I)
        && win[2] == Residue::N
        && matches!(win[3], Residue::V | Residue::L | Residue::I)
        && win[4] == Residue::G
        && win[5] == Residue::C
}

#[inline]
fn resolve_pair_disulfide_redox_context(
    has_flavin: bool,
    has_nad: bool,
    expressed_residues: &[Residue],
    res_i_1based: u16,
    res_j_1based: u16,
) -> DisulfideRedoxContext {
    if has_flavin
        || (has_nad
            && matches_class1_oxidoreductase_cxxxxc_hexapeptide(
                expressed_residues,
                res_i_1based,
                res_j_1based,
            ))
    {
        DisulfideRedoxContext::FlavoproteinOxidoreductase
    } else {
        DisulfideRedoxContext::Standard
    }
}

/// Maximum C-terminal overhang past a `PF07654` (`C1-set`) Pfam domain span that still encompasses
/// canonical Ig CL/CH1 interchain disulfide cysteines (e.g., kappa `GEC214`, lambda `PTECS`, CH1
/// `SCDKTHTC`).
const IG_CONSTANT_CTERM_INTERCHAIN_TAIL_AA: u16 = 8;

pub(crate) use pvault_core::biophysics::immunoglobulin::is_cppcp_or_igg_hinge_cys;

/// Returns `true` iff `pos_1based` falls within a `PF07654` (`C1-set`) Ig-constant domain span or
/// its `<= 8 aa` C-terminal interchain disulfide tail (`RW-1`).
#[inline]
#[must_use]
pub(crate) fn is_in_ig_constant_or_tail(
    ig_constant_spans: &[ConstructSpan1],
    pos_1based: ConstructPos1,
) -> bool {
    let p = pos_1based.get();
    ig_constant_spans.iter().any(|sp| {
        p >= sp.start_1based()
            && p <= sp
                .end_1based()
                .saturating_add(IG_CONSTANT_CTERM_INTERCHAIN_TAIL_AA)
    })
}

fn collect_protected_monomeric_secreted_cys(
    actionable_exposed_free_cys: &[pvault_3d::ExposedFreeCysDto],
    ctx: &SurfaceCysEvalContext<'_>,
) -> Vec<ProtectedMonomericSecretedCys> {
    if ctx.intent == ConstructCompartmentIntent::Membrane {
        return Vec::new();
    }
    let single_copy_full_hc = ctx.ig_class.is_full_ig_heavy()
        && ctx.copy_stoichiometry == super::biology::ChainCopyStoichiometry::SingleCopy;
    let whole_chain_monomeric =
        ctx.interchain_disulfide_coverage != InterchainDisulfideCoverage::CoComplexEvaluated;

    let mut protected = Vec::new();
    for c in actionable_exposed_free_cys {
        let pos = c.residue_1based;
        if single_copy_full_hc
            && crate::linkers_orthologs::is_igg_core_hinge_cys(ctx.expressed_residues, pos)
        {
            protected.push(ProtectedMonomericSecretedCys {
                pos,
                reason: MonomericSecretedCysGuardReason::IgGCoreHingeSingleCopy,
            });
            continue;
        }
        if ctx.intent != ConstructCompartmentIntent::Secreted {
            continue;
        }
        let is_monomeric =
            whole_chain_monomeric || ctx.monomeric_exposed_cys_1based.binary_search(&pos).is_ok();
        if !is_monomeric {
            continue;
        }
        if is_cppcp_or_igg_hinge_cys(ctx.expressed_residues, pos)
            || is_in_ig_constant_or_tail(ctx.ig_constant_spans, pos)
        {
            protected.push(ProtectedMonomericSecretedCys {
                pos,
                reason: MonomericSecretedCysGuardReason::IgConstantOrHingeMonomeric,
            });
        } else if ctx.low_plddt_exposed_cys_1based.binary_search(&pos).is_ok() {
            protected.push(ProtectedMonomericSecretedCys {
                pos,
                reason: MonomericSecretedCysGuardReason::LowPlddtLoopMonomeric,
            });
        }
    }
    protected
}

struct PartitionedExposedFreeCys {
    actionable: Vec<pvault_3d::ExposedFreeCysDto>,
    actionable_total_count: u16,
    suppressed_count: u16,
    putative_suppressed_count: u16,
    active_putative: Vec<crate::surface_and_rescue::PutativeConservedDisulfidePair>,
}

fn partition_exposed_free_cys(
    s: &ChainSurfaceAuditDto,
    ctx: &SurfaceCysEvalContext<'_>,
) -> PartitionedExposedFreeCys {
    let total_exposed = s
        .exposed_free_cysteines_total_count
        .max(u16::try_from(s.exposed_free_cysteines.len()).unwrap_or(u16::MAX));
    if ctx.intent == ConstructCompartmentIntent::Membrane {
        // Under Membrane intent all `total_exposed` Cys are already membrane-suppressed;
        // keep `putative_suppressed_count = 0` so handshake-lemma parity never double-counts
        // suppressed endpoints (`INV-3D-PUTATIVE-CONSERVED-DISULFIDE-LOWRES-2`).
        return PartitionedExposedFreeCys {
            actionable: Vec::new(),
            actionable_total_count: 0,
            suppressed_count: total_exposed,
            putative_suppressed_count: 0,
            active_putative: Vec::new(),
        };
    }
    let active_putative: Vec<crate::surface_and_rescue::PutativeConservedDisulfidePair> = ctx
        .putative_lowres_conserved_disulfides
        .iter()
        .copied()
        .filter(|pair| {
            ctx.active_slice_span.is_none_or(|span| {
                span.contains(pair.res_i_1based) && span.contains(pair.res_j_1based)
            })
        })
        .collect();
    let mut putative_exposed_endpoints: Vec<ConstructPos1> =
        Vec::with_capacity(active_putative.len().saturating_mul(2));
    for pair in &active_putative {
        if pair.res_i_exposed {
            putative_exposed_endpoints.push(pair.res_i_1based);
        }
        if pair.res_j_exposed {
            putative_exposed_endpoints.push(pair.res_j_1based);
        }
    }
    putative_exposed_endpoints.sort_unstable();
    putative_exposed_endpoints.dedup();
    let putative_suppressed_exposed = u16::try_from(putative_exposed_endpoints.len())
        .unwrap_or(u16::MAX)
        .min(total_exposed);
    let actionable: Vec<pvault_3d::ExposedFreeCysDto> = s
        .exposed_free_cysteines
        .iter()
        .copied()
        .filter(|c| {
            !active_putative
                .iter()
                .any(|pair| pair.contains(c.residue_1based))
        })
        .collect();
    let filtered_len_u16 = u16::try_from(actionable.len()).unwrap_or(u16::MAX);
    let actionable_total_count = total_exposed
        .saturating_sub(putative_suppressed_exposed)
        .max(filtered_len_u16);
    PartitionedExposedFreeCys {
        actionable,
        actionable_total_count,
        suppressed_count: 0,
        putative_suppressed_count: total_exposed.saturating_sub(actionable_total_count),
        active_putative,
    }
}

impl SurfaceCysEval {
    /// Derives [`Self`] in expressed coordinates from the active `surface_audit` and cohesive
    /// [`SurfaceCysEvalContext`] (`RW-3`, `RW-7`).
    #[must_use]
    pub(crate) fn from_surface_audit_with_context(
        surf: Option<&ChainSurfaceAuditDto>,
        ctx: &SurfaceCysEvalContext<'_>,
    ) -> Self {
        let Some(s) = surf else {
            return Self::Skipped;
        };
        let exposed = partition_exposed_free_cys(s, ctx);
        let protected_monomeric_secreted_cys =
            collect_protected_monomeric_secreted_cys(&exposed.actionable, ctx);
        let pairs_len_u16 = u16::try_from(s.disulfide_pairs.len()).unwrap_or(u16::MAX);
        let disulfide_pairs_total_count = s.disulfide_pairs_total_count.max(pairs_len_u16);
        let has_flavin = has_flavin_prosthetic_cofactor(ctx.cofactors);
        let has_nad = has_nad_cofactor(ctx.cofactors);
        let mut structural_disulfide_pairs = Vec::new();
        for pair in &s.disulfide_pairs {
            let redox_ctx = resolve_pair_disulfide_redox_context(
                has_flavin,
                has_nad,
                ctx.expressed_residues,
                pair.res_i_1based.get(),
                pair.res_j_1based.get(),
            );
            if matches!(
                classify_disulfide_pair_with_context(
                    pair.res_i_1based.get(),
                    pair.res_j_1based.get(),
                    redox_ctx,
                ),
                DisulfideClass::Structural
            ) {
                structural_disulfide_pairs.push(*pair);
            }
        }
        let structural_in_vec = u16::try_from(structural_disulfide_pairs.len()).unwrap_or(u16::MAX);
        // Fail closed on DTO truncation (> 16 disulfide pairs): unshown pairs are counted as structural.
        let unshown_overflow = disulfide_pairs_total_count.saturating_sub(pairs_len_u16);
        let structural_disulfide_pairs_count = structural_in_vec.saturating_add(unshown_overflow);
        let interchain_disulfide_cys_count = s.interchain_disulfide_cysteines_count;
        let has_fes = ctx
            .cofactors
            .iter()
            .any(crate::dto::CofactorAnnotationDto::is_actionable_o2_labile_fes);
        let disulfide_in_cytosolic_actionable = (structural_disulfide_pairs_count > 0
            || interchain_disulfide_cys_count > 0)
            && ctx.intent == ConstructCompartmentIntent::Cytosolic
            && !has_fes
            && !has_soft_thiolate_metal_cage(ctx.cofactors, s);
        Self::Audited {
            actionable_exposed_free_cys: exposed.actionable,
            actionable_exposed_free_cys_total_count: exposed.actionable_total_count,
            suppressed_exposed_free_cys_count: exposed.suppressed_count,
            putative_disulfide_suppressed_exposed_count: exposed.putative_suppressed_count,
            putative_lowres_conserved_disulfides: exposed.active_putative,
            protected_monomeric_secreted_cys,
            unmodeled_secreted_cys_guard: ctx.unmodeled_secreted_cys_guard,
            disulfide_pairs_total_count,
            structural_disulfide_pairs_count,
            structural_disulfide_pairs,
            interchain_disulfide_cys_count,
            metal_coordinated_cys_count: s.metal_coordinated_cysteines_count,
            buried_free_cys_count: s.buried_free_cysteines_count,
            disulfide_in_cytosolic_actionable,
            interchain_disulfide_coverage: ctx.interchain_disulfide_coverage,
        }
    }
}

/// Exhaustive outcome ADT for inter-domain linker auditing (`INV-W0-4`).
///
/// Distinguishes adjacent/overlapping domain pairs (`max_gap_aa < 4`) from multi-domain chains
/// that have a gap `>= 4 aa` whose candidate linkers were filtered out by target-core/3D boundary
/// or length (`4..=60 aa`) rules.
#[derive(Clone, Debug, Default)]
pub(crate) enum LinkerEvalOutcome {
    #[default]
    Unannotated,
    SingleDomain {
        label: String,
        span: ConstructSpan1,
    },
    AdjacentOrOverlapping {
        domain_count: usize,
    },
    FilteredOut {
        domain_count: usize,
        max_gap_aa: u16,
    },
    Audited(Vec<InterDomainLinkerAuditDto>),
}

impl LinkerEvalOutcome {
    const MIN_INTER_DOMAIN_GAP_AA: u16 = 4;

    /// Builds [`Self`] from resolved domains and surviving inter-domain linkers using
    /// permutation-invariant sorted span gap calculation.
    #[must_use]
    pub(crate) fn from_domains_and_linkers(
        domains: &[ConstructDomainSpanDto],
        linkers: Vec<InterDomainLinkerAuditDto>,
    ) -> Self {
        if !linkers.is_empty() {
            return Self::Audited(linkers);
        }
        match domains {
            [] => Self::Unannotated,
            [single] => Self::SingleDomain {
                label: single.label.clone(),
                span: single.span,
            },
            many => {
                let mut spans: Vec<ConstructSpan1> = many.iter().map(|d| d.span).collect();
                spans.sort_unstable_by_key(|s| (s.start_1based(), s.end_1based()));
                let mut running_max_end = spans[0].end_1based();
                let mut max_gap_aa = 0u16;
                for span in &spans[1..] {
                    let gap = span
                        .start_1based()
                        .saturating_sub(running_max_end.saturating_add(1));
                    max_gap_aa = max_gap_aa.max(gap);
                    running_max_end = running_max_end.max(span.end_1based());
                }
                if max_gap_aa >= Self::MIN_INTER_DOMAIN_GAP_AA {
                    Self::FilteredOut {
                        domain_count: many.len(),
                        max_gap_aa,
                    }
                } else {
                    Self::AdjacentOrOverlapping {
                        domain_count: many.len(),
                    }
                }
            }
        }
    }
}

/// Closed 1-byte classification distinguishing structural long-range disulfide bridges from
/// redox-active catalytic dithiols (`size_of::<Option<DisulfideClass>>() == 1`):
/// - [`Self::CatalyticVicinalCxxC`]: vicinal `C-x-x-C` (`|i - j| == 3`, thioredoxin/DsbA/Grx).
/// - [`Self::CatalyticFlavoproteinCxxxxC`]: Class I pyridine nucleotide-disulfide oxidoreductase
///   `C-x(4)-C` (`|i - j| == 5`, e.g. glutathione reductase `CVNVGC`, Pai & Schulz 1983,
///   *J. Biol. Chem.* 258(3):1752–1757; Argyrou & Blanchard 2004,
///   *Prog. Nucleic Acid Res. Mol. Biol.* 78:89–142), strictly gated on flavoprotein context.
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

const _: () = assert!(core::mem::size_of::<DisulfideClass>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideClass>>() == 1);

/// Closed 1-byte enzymatic redox context gating [`DisulfideClass::CatalyticFlavoproteinCxxxxC`]
/// so arbitrary `|i - j| == 5` structural disulfides in non-flavoprotein folds (knottins, toxins,
/// EGF domains) remain classified as [`DisulfideClass::Structural`]
/// (`size_of::<Option<DisulfideRedoxContext>>() == 1`).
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

const _: () = assert!(core::mem::size_of::<DisulfideRedoxContext>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideRedoxContext>>() == 1);

/// Classifies an intra-chain 1-based cysteine disulfide pair `(res_i_1based, res_j_1based)` under
/// explicit [`DisulfideRedoxContext`]:
/// - [`DisulfideClass::CatalyticVicinalCxxC`] when `|res_j - res_i| == 3`
/// - [`DisulfideClass::CatalyticFlavoproteinCxxxxC`] when `|res_j - res_i| == 5` and
///   `redox_ctx == DisulfideRedoxContext::FlavoproteinOxidoreductase`
/// - [`DisulfideClass::Structural`] otherwise.
///
/// Strictly order-invariant and overflow-free across all `u16` inputs.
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

    /// Concise trailing retry clause shared across PROSS/SERp rescue skip messages
    /// (`INV-W3B-VAULT-AWARE-HINT-4`).
    #[inline]
    #[must_use]
    pub(crate) const fn deeper_vault_retry_clause(self) -> &'static str {
        if self.is_deep() {
            ""
        } else {
            "; retry against a deeper homologous vault (e.g. 'uniref30_2601')"
        }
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

/// Closed 1-byte bitmask of uniform report-level opt-out `Skipped` diagnostics collapsed from
/// per-chain slices into one complex-scoped emission on multi-chain reports (`INV-W1C-7`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ComplexOptOutCollapseMask(u8);

const _: () = assert!(core::mem::size_of::<ComplexOptOutCollapseMask>() == 1);

impl ComplexOptOutCollapseMask {
    const PROSS_RESCUE: u8 = 0x01;
    const SECRETED_NGLYC: u8 = 0x02;
    const CYTOSOLIC_PROTEIN_SOL: u8 = 0x04;
    const N_DEGRON: u8 = 0x08;
    const DEFER_ORGANELLE_SKIP: u8 = 0x10;

    pub(crate) const NONE: Self = Self(0);

    #[inline]
    #[must_use]
    pub(crate) fn from_prepared_and_policy(
        prepared: &[super::frames::PreparedChainState],
        non_dup_count: usize,
        policy: crate::dto::AuditPolicyContext,
    ) -> Self {
        if non_dup_count < 2
            || prepared
                .iter()
                .any(super::frames::PreparedChainState::is_short_circuit)
        {
            return Self::NONE;
        }
        let mut bits = Self::DEFER_ORGANELLE_SKIP;
        if !policy.include_rescue {
            bits |= Self::PROSS_RESCUE;
        }
        if policy.intent == ConstructCompartmentIntent::Cytosolic
            || !policy.effective_host.has_eukaryotic_er_ost()
        {
            bits |= Self::SECRETED_NGLYC;
        }
        if !policy.runs_ecoli_protein_sol() {
            bits |= Self::CYTOSOLIC_PROTEIN_SOL;
        }
        if policy.intent == ConstructCompartmentIntent::Secreted {
            bits |= Self::N_DEGRON;
        }
        Self(bits)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn collapses_pross_rescue(self) -> bool {
        (self.0 & Self::PROSS_RESCUE) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn collapses_secreted_nglyc(self) -> bool {
        (self.0 & Self::SECRETED_NGLYC) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn collapses_cytosolic_protein_sol(self) -> bool {
        (self.0 & Self::CYTOSOLIC_PROTEIN_SOL) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn collapses_n_degron(self) -> bool {
        (self.0 & Self::N_DEGRON) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn defers_organelle_skip(self) -> bool {
        (self.0 & Self::DEFER_ORGANELLE_SKIP) != 0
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

/// Closed slice identity replacing raw `(is_cropped_slice, raw_has_native_leading_sp)` pairs
/// across `diagnostics_view`, `diagnostics`, `crop_3d`, and `TerminalArchitecture` (`INV-W4-1`,
/// `INV-SEAM-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum SliceKind {
    #[default]
    FullConstruct,
    CroppedCore {
        crop_span: ConstructSpan1,
        raw_has_native_leading_sp: bool,
    },
}

impl SliceKind {
    #[inline]
    #[must_use]
    pub(crate) const fn is_cropped(self) -> bool {
        matches!(self, Self::CroppedCore { .. })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn crop_span(self) -> Option<ConstructSpan1> {
        match self {
            Self::FullConstruct => None,
            Self::CroppedCore { crop_span, .. } => Some(crop_span),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn suppresses_missing_sp(self) -> bool {
        matches!(
            self,
            Self::CroppedCore {
                raw_has_native_leading_sp: true,
                ..
            }
        )
    }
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

/// Closed outcome ADT separating 3D `SAP-8Å` abstention from folded globular soluble pass vs.
/// extreme-patch warning (carrying the finite `max_sap_8a` directly to eliminate double unwraps;
/// `INV-AUDIT-GRAVY-UNMODELED-LONG-6`, `INV-AUDIT-ORTHOLOG-RESCUE-GATE-7`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum HydrophobicSurface3dOutcome {
    Abstained,
    Pass,
    Warning(f32),
}

/// Minimum mature polypeptide length (`>= 50 aa`) required to emit 1D Kyte–Doolittle
/// `POSITIVE_GRAVY_HYDROPHOBIC` or `GLOBULAR_ORDER_AND_HYDROPATHY_PASS`
/// (`INV-AUDIT-GRAVY-UNMODELED-LONG-6`).
const MIN_GRAVY_DIAGNOSTIC_MATURE_LEN: usize = 50;

#[inline]
fn effective_gravy_mature_len(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    one_d_ctx: OneDDiagnosticsContext,
) -> usize {
    if intent == ConstructCompartmentIntent::Secreted
        && let Some(post_sp_len) = one_d_ctx.mature_post_sp_len
    {
        usize::from(post_sp_len)
    } else {
        chain
            .cleavage_profile
            .as_ref()
            .map_or(chain.seq_len, |cp| usize::from(cp.mature_len))
    }
}

#[inline]
fn effective_eval_gravy(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    one_d_ctx: OneDDiagnosticsContext,
) -> Option<f32> {
    if intent == ConstructCompartmentIntent::Secreted {
        one_d_ctx.mature_post_sp_gravy.or(chain.gravy)
    } else {
        chain.gravy
    }
}

/// Single-authority predicate for non-Membrane chains governing `POSITIVE_GRAVY_HYDROPHOBIC`
/// emission (`INV-AUDIT-GRAVY-UNMODELED-LONG-6`): active strictly with
/// `effective_mature_len >= 50`, NO 3D structural surface coverage (`surface_audit.is_none()`),
/// and finite `eval_gravy >= +0.10`.
#[inline]
fn active_non_membrane_positive_gravy(
    chain: &ChainViabilityDto,
    intent: ConstructCompartmentIntent,
    one_d_ctx: OneDDiagnosticsContext,
) -> Option<f32> {
    if chain.surface_audit.is_some()
        || effective_gravy_mature_len(chain, intent, one_d_ctx) < MIN_GRAVY_DIAGNOSTIC_MATURE_LEN
    {
        return None;
    }
    effective_eval_gravy(chain, intent, one_d_ctx).filter(|g| g.is_finite() && *g >= 0.10)
}

/// Cohesive borrowed input for Stage-1 pre-evaluation of [`PositiveGravyOutcome`] inside
/// `chain_eval/` (`INV-AUDIT-WRITEONLY-SINK-1`, `INV-AUDIT-GRAVY-UNMODELED-LONG-6`).
#[derive(Copy, Clone)]
pub(crate) struct PositiveGravyEvalInput<'a> {
    pub(crate) chain: &'a ChainViabilityDto,
    pub(crate) policy: crate::dto::AuditPolicyContext,
    pub(crate) biology: super::biology::ChainBiologyClass,
    pub(crate) structural_regime: Structural3dRegime,
    pub(crate) one_d_ctx: OneDDiagnosticsContext,
}

/// Closed 8-byte outcome ADT pre-evaluating non-membrane positive GRAVY warning vs.
/// `GLOBULAR_ORDER_AND_HYDROPATHY_PASS` in `chain_eval/` so Stage-4 `diagnostics/` performs
/// 100% pure rendering (`INV-AUDIT-WRITEONLY-SINK-1`, `INV-AUDIT-GRAVY-UNMODELED-LONG-6`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) enum PositiveGravyOutcome {
    #[default]
    Abstained,
    PositiveGravyWarning {
        eval_gravy: f32,
    },
    GlobularOrderAndHydropathyPass,
}

const _: () = assert!(core::mem::size_of::<PositiveGravyOutcome>() <= 8);

impl PositiveGravyOutcome {
    /// Pre-evaluates [`Self`] with exact precedence: `Membrane` abstains, then unmodeled
    /// `>= 50 aa` finite `eval_gravy >= +0.10` takes precedence over IDR/low-complexity checks,
    /// and remaining `>= 50 aa` ordered non-homopolymer chains pass via 3D `SAP-8Å` or 1D GRAVY.
    #[must_use]
    pub(crate) fn evaluate(input: &PositiveGravyEvalInput<'_>) -> Self {
        let intent = input.policy.intent;
        if intent == ConstructCompartmentIntent::Membrane {
            return Self::Abstained;
        }
        if let Some(eval_gravy) =
            active_non_membrane_positive_gravy(input.chain, intent, input.one_d_ctx)
        {
            return Self::PositiveGravyWarning { eval_gravy };
        }
        let is_low_complexity_homopolymer =
            super::biology::LowComplexityPresentation::from_complexity(input.biology.complexity)
                .is_some()
                || input.one_d_ctx.tract_hazards.aromatic_run_span.is_some();
        if effective_gravy_mature_len(input.chain, intent, input.one_d_ctx)
            < MIN_GRAVY_DIAGNOSTIC_MATURE_LEN
            || input.chain.longest_idr >= 50
            || is_low_complexity_homopolymer
        {
            return Self::Abstained;
        }
        let hydropathy_pass = if input.chain.surface_audit.is_some() {
            evaluate_hydrophobic_surface_3d_outcome(
                input.chain,
                input.policy,
                input.biology,
                input.structural_regime,
            ) == HydrophobicSurface3dOutcome::Pass
        } else {
            input.chain.tm_helices == 0
                && !input.biology.topology.is_multi_pass_tm()
                && !input.biology.topology.is_outer_membrane_beta_barrel()
                && !input.structural_regime.is_severed_globular_core()
                && effective_eval_gravy(input.chain, intent, input.one_d_ctx)
                    .is_some_and(|g| g.is_finite() && g < 0.10)
        };
        if hydropathy_pass {
            Self::GlobularOrderAndHydropathyPass
        } else {
            Self::Abstained
        }
    }
}

/// Single-authority 3D `SAP-8Å` hydrophobic surface evaluator (`INV-T1-5`,
/// `INV-AUDIT-GRAVY-UNMODELED-LONG-6`, `INV-AUDIT-ORTHOLOG-RESCUE-GATE-7`).
#[inline]
#[must_use]
pub(crate) fn evaluate_hydrophobic_surface_3d_outcome(
    chain: &crate::dto::ChainViabilityDto,
    policy: crate::dto::AuditPolicyContext,
    biology: super::biology::ChainBiologyClass,
    structural_regime: Structural3dRegime,
) -> HydrophobicSurface3dOutcome {
    if policy.intent == ConstructCompartmentIntent::Membrane
        || biology.topology.is_outer_membrane_beta_barrel()
        || biology.topology.is_multi_pass_tm()
        || chain.tm_helices > 0
        || !structural_regime.is_intact_folded_with_surface()
    {
        return HydrophobicSurface3dOutcome::Abstained;
    }
    let Some(surf) = chain.surface_audit.as_ref() else {
        return HydrophobicSurface3dOutcome::Abstained;
    };
    if !surf.max_sap_8a.is_finite() {
        return HydrophobicSurface3dOutcome::Abstained;
    }
    if surf.max_sap_8a >= pvault_3d::EXTREME_SAP_8A_WARNING_THRESHOLD {
        HydrophobicSurface3dOutcome::Warning(surf.max_sap_8a)
    } else {
        HydrophobicSurface3dOutcome::Pass
    }
}

/// Closed applicability-domain outcome for cytosolic *E. coli* `Protein-Sol` diagnostics
/// (`INV-PR3-RW15-CYTOSOLIC-MEMBRANE-RECONCILE-7`, `INV-AUDIT-RETIRE-PSOL-MODERATE-4`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum ProteinSolAuditOutcome {
    SkippedNonCytosolicIntent(ConstructCompartmentIntent),
    SkippedNonEcoliHost(pvault_core::biophysics::EffectiveExpressionHost),
    SkippedOuterMembraneBetaBarrel,
    SkippedLowComplexity(super::biology::LowComplexityPresentation),
    SkippedSegLowComplexity { shannon_entropy_bits: f32 },
    SkippedTooShortCanonical { canonical_len: u16 },
    SkippedMultiPassTm { tm_helices: u8 },
    SkippedTmPresent { tm_helices: u8 },
    SkippedTooShortMature { mature_len: u16 },
    NonFiniteAbstain,
    LowSolubility { score: f32 },
    Pass,
}

/// Single-authority applicability and threshold evaluator for cytosolic `Protein-Sol` diagnostics.
#[must_use]
pub(crate) fn evaluate_protein_sol_audit_outcome(
    chain: &crate::dto::ChainViabilityDto,
    policy: crate::dto::AuditPolicyContext,
    biology: super::biology::ChainBiologyClass,
    crop_decision: &CropDecision,
    protein_sol_outcome: Option<pvault_core::biophysics::ProteinSolEvalOutcome>,
) -> ProteinSolAuditOutcome {
    use pvault_core::biophysics::{PROTEIN_SOL_LOW_THRESHOLD, ProteinSolEvalOutcome};

    if policy.intent != ConstructCompartmentIntent::Cytosolic {
        return ProteinSolAuditOutcome::SkippedNonCytosolicIntent(policy.intent);
    }
    if !policy.effective_host.is_ecoli() {
        return ProteinSolAuditOutcome::SkippedNonEcoliHost(policy.effective_host);
    }
    if biology.topology.is_outer_membrane_beta_barrel() {
        return ProteinSolAuditOutcome::SkippedOuterMembraneBetaBarrel;
    }
    if let Some(low_cx) =
        super::biology::LowComplexityPresentation::from_complexity(biology.complexity)
    {
        return ProteinSolAuditOutcome::SkippedLowComplexity(low_cx);
    }
    match protein_sol_outcome {
        Some(ProteinSolEvalOutcome::SkippedLowComplexity {
            shannon_entropy_bits,
        }) => {
            return ProteinSolAuditOutcome::SkippedSegLowComplexity {
                shannon_entropy_bits,
            };
        }
        Some(ProteinSolEvalOutcome::SkippedTooShort { canonical_len }) => {
            return ProteinSolAuditOutcome::SkippedTooShortCanonical { canonical_len };
        }
        None | Some(ProteinSolEvalOutcome::Scored(_)) => {}
    }
    if crop_decision.is_multipass_unpartitionable() || biology.topology.is_multi_pass_tm() {
        return ProteinSolAuditOutcome::SkippedMultiPassTm {
            tm_helices: chain.tm_helices,
        };
    }
    if chain.tm_helices >= 1 {
        return ProteinSolAuditOutcome::SkippedTmPresent {
            tm_helices: chain.tm_helices,
        };
    }
    let Some(score) = chain.protein_sol_score else {
        return ProteinSolAuditOutcome::SkippedTooShortMature {
            mature_len: chain
                .cleavage_profile
                .as_ref()
                .map_or(0, |cp| cp.mature_len),
        };
    };
    if !score.is_finite() {
        return ProteinSolAuditOutcome::NonFiniteAbstain;
    }
    if score < PROTEIN_SOL_LOW_THRESHOLD {
        ProteinSolAuditOutcome::LowSolubility { score }
    } else {
        ProteinSolAuditOutcome::Pass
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
        let has_cytosolic_only_authority = !biology.signal_peptide.is_active()
            && (crate::linkers_orthologs::is_pure_cytoplasm_compartment_hint(
                &chain.compartment_hints,
            ) || matches!(
                crate::multimer::classify_chain_conflict_compartment(chain),
                crate::multimer::ChainConflictCompartment::PureIntracellular
            ));
        if has_cytosolic_only_authority {
            Self::SuppressActionCytosolicAuthority
        } else {
            Self::SwitchToSecreted
        }
    }
}

/// Exact handshake-lemma covalent cysteine parity audit for unmodeled secreted cysteines
/// (`INV-1B-5`), shared by Stage-3 lazy SP-Cys calibration and Stage-4 diagnostic emission.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct UnmodeledOddCysParity {
    pub(crate) accounted_3d_cys: usize,
    pub(crate) unmodeled_cys: usize,
}

impl SurfaceCysEval {
    /// Evaluates handshake-lemma unmodeled odd-cysteine parity for `Secreted` intent (`INV-1B-5`).
    /// Returns `Some(UnmodeledOddCysParity)` iff `intent == Secreted` and an odd unmodeled thiol
    /// remains unaccounted for in 3D.
    #[must_use]
    pub(crate) fn evaluate_unmodeled_odd_cys_parity(
        &self,
        intent: ConstructCompartmentIntent,
        post_sp_cys_count: u16,
    ) -> Option<UnmodeledOddCysParity> {
        if intent != ConstructCompartmentIntent::Secreted {
            return None;
        }
        let Self::Audited {
            actionable_exposed_free_cys,
            actionable_exposed_free_cys_total_count,
            suppressed_exposed_free_cys_count,
            putative_disulfide_suppressed_exposed_count,
            disulfide_pairs_total_count,
            interchain_disulfide_cys_count,
            metal_coordinated_cys_count,
            buried_free_cys_count,
            ..
        } = self
        else {
            return None;
        };
        let bonded_3d_cys = usize::from(*disulfide_pairs_total_count)
            .saturating_mul(2)
            .saturating_add(usize::from(*interchain_disulfide_cys_count))
            .saturating_add(usize::from(*metal_coordinated_cys_count));
        let exposed_free_total = usize::from(*actionable_exposed_free_cys_total_count)
            .max(actionable_exposed_free_cys.len())
            .saturating_add(usize::from(*suppressed_exposed_free_cys_count))
            .saturating_add(usize::from(*putative_disulfide_suppressed_exposed_count));
        let accounted_3d_cys = bonded_3d_cys
            .saturating_add(exposed_free_total)
            .saturating_add(usize::from(*buried_free_cys_count));
        let post_sp_total = usize::from(post_sp_cys_count);
        let unmodeled_cys = post_sp_total.saturating_sub(accounted_3d_cys);
        let unpaired_or_unmodeled_cys = post_sp_total.saturating_sub(bonded_3d_cys);
        (unmodeled_cys > 0 && unmodeled_cys % 2 == 1 && unpaired_or_unmodeled_cys % 2 == 1)
            .then_some(UnmodeledOddCysParity {
                accounted_3d_cys,
                unmodeled_cys,
            })
    }
}

/// Returns `true` iff inter-chain structural disulfide verification is biochemically applicable
/// for a cysteine-bearing multimer chain lacking a shared 3D co-complex template
/// (`INV-W3C-HYGIENE-TOTALITY-3`).
#[inline]
#[must_use]
pub(crate) const fn requires_interchain_disulfide_verification(
    intent: ConstructCompartmentIntent,
    biology: super::biology::ChainBiologyClass,
) -> bool {
    !matches!(intent, ConstructCompartmentIntent::Cytosolic)
        || biology.signal_peptide.cleavage_pos().is_some()
        || !matches!(biology.ig_class, super::biology::IgBiologyClass::None)
        || biology.compartment_flags.has_oxidizing_or_secretory_hint()
}

/// Minimum positive apo-backbone stabilization (`> +0.5`) required alongside an active conserved
/// column violation to trigger `STABILITY_FUNCTION_TRADEOFF` (`INV-A3-TRADEOFF-DIAG-2`).
const STABILITY_FUNCTION_TRADEOFF_MIN_DDG: f32 = 0.5;

/// Closed unit-safe apo-backbone stabilization signal triggering `STABILITY_FUNCTION_TRADEOFF`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum TradeoffStabilitySignal {
    MpnnNats(f32),
    Mpnn3dOnlyBits(f32),
}

impl TradeoffStabilitySignal {
    #[inline]
    #[must_use]
    pub(crate) fn from_summary(
        summary: &pvault_core::epistasis::ConstructFitnessSummary,
    ) -> Option<Self> {
        if summary.mutated_positions == 0
            || summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::MsaOnly)
        {
            return None;
        }
        if let Some(ddg) = summary
            .mpnn_3d_delta_e
            .filter(|v| v.is_finite() && *v > STABILITY_FUNCTION_TRADEOFF_MIN_DDG)
        {
            return Some(Self::MpnnNats(ddg));
        }
        if summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly)
            && summary.delta_e_total.is_finite()
            && summary.delta_e_total > STABILITY_FUNCTION_TRADEOFF_MIN_DDG
        {
            return Some(Self::Mpnn3dOnlyBits(summary.delta_e_total));
        }
        None
    }

    #[must_use]
    pub(crate) fn format_ddg(self) -> String {
        match self {
            Self::MpnnNats(v) => format!("{v:+.2} nats"),
            Self::Mpnn3dOnlyBits(v) => format!("{v:+.2} bits"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dto::{CofactorAnnotationDto, CofactorProvenance};
    use pvault_core::types::CofactorClass;

    fn mk_cofactor(label: &str, cofactor_class: CofactorClass) -> CofactorAnnotationDto {
        CofactorAnnotationDto {
            label: label.to_owned(),
            cofactor_class,
            provenance: CofactorProvenance::PdbHolo,
            verified_3d: false,
            binding_span: None,
            chain_ids: Vec::new(),
            bayesian_posterior: None,
            pdb_holo_occupancy: None,
            fe_s_ligation_support: crate::dto::FeSLigationSupport::default(),
        }
    }

    #[test]
    fn soft_thiolate_metal_cage_parity_and_negative_controls() {
        let surf_2 = crate::tests::fixtures::make_surface_audit(0, 2);
        let surf_1 = crate::tests::fixtures::make_surface_audit(0, 1);
        let surf_3 = crate::tests::fixtures::make_surface_audit(0, 3);
        assert!(has_soft_thiolate_metal_cage(&[], &surf_3));
        assert!(!has_soft_thiolate_metal_cage(
            &[mk_cofactor("ZN", CofactorClass::ProstheticMetalOrRedox)],
            &surf_1
        ));
        for pos in [
            "ZN",
            "Zn(2+)",
            "CD",
            "CU",
            "CUA",
            "FE",
            "Fe2+/Fe3+",
            "Cu+/Cu2+",
            "Zn2+/Cu2+",
            "rubredoxin",
        ] {
            let c = [mk_cofactor(pos, CofactorClass::ProstheticMetalOrRedox)];
            assert!(
                has_soft_thiolate_metal_cage(&c, &surf_2),
                "expected soft-thiolate metal match for {pos}"
            );
        }
        // Non-ProstheticMetalOrRedox class must be rejected even for ZN.
        let transient_zn = [mk_cofactor("ZN", CofactorClass::FoldingEssentialLigand)];
        assert!(!has_soft_thiolate_metal_cage(&transient_zn, &surf_2));

        // Non-thiolate metals and generic non-heme/di-iron must be rejected.
        for neg in ["non-heme iron", "di-iron", "iron", "MG", "CA", "MN", "ATP"] {
            let c = [mk_cofactor(neg, CofactorClass::ProstheticMetalOrRedox)];
            assert!(
                !has_soft_thiolate_metal_cage(&c, &surf_2),
                "unexpected soft-thiolate match for {neg}"
            );
        }
    }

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
    fn positive_gravy_outcome_enforces_precedence_nan_secreted_override_and_3d_gate() {
        use crate::chain_eval::biology::{
            ChainBiologyClass, SequenceComplexityClass, TractHazards,
        };
        use crate::dto::AuditPolicyContext;

        let mut base = crate::tests::fixtures::test_stub_chain(1, "gravy_test", 120);
        base.gravy = Some(0.25);
        base.longest_idr = 60;
        let cyto = AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic);
        let mem = AuditPolicyContext::for_intent(ConstructCompartmentIntent::Membrane);
        let sec = AuditPolicyContext::for_intent(ConstructCompartmentIntent::Secreted);
        let normal_bio = ChainBiologyClass::default();

        // 1. Membrane always abstains.
        assert_eq!(
            PositiveGravyOutcome::evaluate(&PositiveGravyEvalInput {
                chain: &base,
                policy: mem,
                biology: normal_bio,
                structural_regime: Structural3dRegime::UnmodeledNo3d,
                one_d_ctx: OneDDiagnosticsContext::default(),
            }),
            PositiveGravyOutcome::Abstained
        );

        // 2. Positive GRAVY >= +0.10 takes precedence even when longest_idr >= 50 and low-complexity.
        let mut low_cx_bio = normal_bio;
        low_cx_bio.complexity = SequenceComplexityClass::LowComplexity {
            shannon_entropy_milli_bits: Some(400),
        };
        assert_eq!(
            PositiveGravyOutcome::evaluate(&PositiveGravyEvalInput {
                chain: &base,
                policy: cyto,
                biology: low_cx_bio,
                structural_regime: Structural3dRegime::UnmodeledNo3d,
                one_d_ctx: OneDDiagnosticsContext {
                    tract_hazards: TractHazards {
                        aromatic_run_span: ConstructSpan1::from_raw_1based(10, 25),
                        ..TractHazards::default()
                    },
                    ..OneDDiagnosticsContext::default()
                },
            }),
            PositiveGravyOutcome::PositiveGravyWarning { eval_gravy: 0.25 }
        );

        // 3. Non-finite GRAVY abstains (neither warning nor pass).
        let mut nan_chain = base.clone();
        nan_chain.gravy = Some(f32::NAN);
        nan_chain.longest_idr = 0;
        assert_eq!(
            PositiveGravyOutcome::evaluate(&PositiveGravyEvalInput {
                chain: &nan_chain,
                policy: cyto,
                biology: normal_bio,
                structural_regime: Structural3dRegime::UnmodeledNo3d,
                one_d_ctx: OneDDiagnosticsContext::default(),
            }),
            PositiveGravyOutcome::Abstained
        );

        // 4. Short mature length (< 50 aa) abstains under Secreted post-SP length override.
        assert_eq!(
            PositiveGravyOutcome::evaluate(&PositiveGravyEvalInput {
                chain: &base,
                policy: sec,
                biology: normal_bio,
                structural_regime: Structural3dRegime::UnmodeledNo3d,
                one_d_ctx: OneDDiagnosticsContext {
                    mature_post_sp_gravy: Some(0.45),
                    mature_post_sp_len: Some(49),
                    ..OneDDiagnosticsContext::default()
                },
            }),
            PositiveGravyOutcome::Abstained
        );

        // 5. Ordered 1D soluble chain with Secreted post-SP GRAVY < 0.10 passes.
        let mut ordered = base;
        ordered.longest_idr = 0;
        assert_eq!(
            PositiveGravyOutcome::evaluate(&PositiveGravyEvalInput {
                chain: &ordered,
                policy: sec,
                biology: normal_bio,
                structural_regime: Structural3dRegime::UnmodeledNo3d,
                one_d_ctx: OneDDiagnosticsContext {
                    mature_post_sp_gravy: Some(-0.20),
                    mature_post_sp_len: Some(90),
                    ..OneDDiagnosticsContext::default()
                },
            }),
            PositiveGravyOutcome::GlobularOrderAndHydropathyPass
        );
    }
}
