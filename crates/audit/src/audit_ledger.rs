//! Epistemic Audit Ledger, Scope, Template Caveats & Hard `skipped[]` Bijection Reducer
//! (`pvault_audit::audit_ledger`, `INV-W9-LEDGER-DERIVED-1`, `INV-W9-SKIPPED-BIJECTION-2`,
//! `INV-W9C-MULTIMER-LEDGER-2`, `INV-W9C-TEMPLATE-CAVEATS-SSOT-3`).
//!
//! Computes `audit_scope`, the 8-key (+ optional `quaternary_and_assembly` on multimers)
//! `audit_checks` ledger, `template_caveats`, `detected_conflicts`, `partial_checks`, and
//! `not_evaluated_checks` in one deterministic post-assembly pass across every report exit path
//! (normal, multimer, batch, 1D-only, empty, short-circuit).

use crate::diagnostics::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
use crate::dto::{ConstructAuditReportDto, SkippedCheckDto};
use serde::{Deserialize, Serialize};

/// Closed 1-byte top-level execution scope of a construct audit report (`INV-W9-LEDGER-DERIVED-1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AuditScope {
    /// Full single-chain monomer construct audit with vault homology/3D pipeline.
    #[default]
    #[serde(rename = "single_construct_full")]
    SingleConstructFull = 1,
    /// Full multi-chain (`>= 2` chains) construct audit with vault homology/3D + quaternary pipeline.
    #[serde(rename = "multimer_construct_full")]
    MultimerConstructFull = 2,
    /// Batch variant leaderboard evaluation (`batch_leaderboard` rows scored for fitness only).
    #[serde(rename = "batch_fitness_only")]
    BatchFitnessOnly = 3,
    /// 1D biophysics-only pass (`10..=15 aa` short peptide or no-vault 1D evaluation).
    #[serde(rename = "1d_biophysics_only")]
    OneDBiophysicsOnly = 4,
    /// Early-exit Stage-0 abort (`AMBIGUOUS_RESIDUE_SEQUENCE`, empty/invalid/nucleotide/stop/`< 10 aa`)
    /// where zero chains reached 1D cleavage/topology or downstream stages.
    #[serde(rename = "aborted_ambiguous_input")]
    AbortedAmbiguousInput = 5,
}

const _: () = assert!(core::mem::size_of::<AuditScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditScope>>() == 1);

impl AuditScope {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleConstructFull => "single_construct_full",
            Self::MultimerConstructFull => "multimer_construct_full",
            Self::BatchFitnessOnly => "batch_fitness_only",
            Self::OneDBiophysicsOnly => "1d_biophysics_only",
            Self::AbortedAmbiguousInput => "aborted_ambiguous_input",
        }
    }
}

/// Closed 1-byte enumeration of the 8 always-present modalities plus optional multimer
/// `QuaternaryAndAssembly` in [`AuditChecksLedgerDto`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AuditCheckModality {
    InputAndTranslation = 1,
    LeaderAndHost = 2,
    CleavageAndProteases = 3,
    TopologyAndFold = 4,
    #[serde(rename = "disulfides_and_surface_3d")]
    DisulfidesAndSurface3d = 5,
    CofactorsAndMetals = 6,
    BufferAndPi = 7,
    MutationalFitness = 8,
    QuaternaryAndAssembly = 9,
}

const _: () = assert!(core::mem::size_of::<AuditCheckModality>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditCheckModality>>() == 1);

impl AuditCheckModality {
    pub const CORE_EIGHT: [Self; 8] = [
        Self::InputAndTranslation,
        Self::LeaderAndHost,
        Self::CleavageAndProteases,
        Self::TopologyAndFold,
        Self::DisulfidesAndSurface3d,
        Self::CofactorsAndMetals,
        Self::BufferAndPi,
        Self::MutationalFitness,
    ];

    pub const ALL: [Self; 9] = [
        Self::InputAndTranslation,
        Self::LeaderAndHost,
        Self::CleavageAndProteases,
        Self::TopologyAndFold,
        Self::DisulfidesAndSurface3d,
        Self::CofactorsAndMetals,
        Self::BufferAndPi,
        Self::MutationalFitness,
        Self::QuaternaryAndAssembly,
    ];

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputAndTranslation => "input_and_translation",
            Self::LeaderAndHost => "leader_and_host",
            Self::CleavageAndProteases => "cleavage_and_proteases",
            Self::TopologyAndFold => "topology_and_fold",
            Self::DisulfidesAndSurface3d => "disulfides_and_surface_3d",
            Self::CofactorsAndMetals => "cofactors_and_metals",
            Self::BufferAndPi => "buffer_and_pi",
            Self::MutationalFitness => "mutational_fitness",
            Self::QuaternaryAndAssembly => "quaternary_and_assembly",
        }
    }
}

/// Closed 1-byte 5-state epistemic check status (`INV-W9-LEDGER-DERIVED-1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AuditCheckStatus {
    /// Modality ran completely with zero modeled conflicts, observations, or construct-specific skips.
    #[default]
    NoModeledFlags = 1,
    /// Modality ran completely and emitted factual observation(s) with zero conflicts or skips.
    Observation = 2,
    /// Modality detected one or more deterministic construct conflicts (never masked by skips/caveats).
    Conflict = 3,
    /// Modality ran partially (construct-specific template caveat, mixed-multimer partial skip,
    /// PVVEP length limit or bypass with analytical MSA scored, or DNA optimization skipped after sequence validation).
    Partial = 4,
    /// Modality was not evaluated (omitted `host`, missing 3D template, apo cofactor skip, orphan,
    /// or Stage-0 early-exit abort).
    NotEvaluated = 5,
}

const _: () = assert!(core::mem::size_of::<AuditCheckStatus>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditCheckStatus>>() == 1);

impl AuditCheckStatus {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoModeledFlags => "no_modeled_flags",
            Self::Observation => "observation",
            Self::Conflict => "conflict",
            Self::Partial => "partial",
            Self::NotEvaluated => "not_evaluated",
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_unchecked(self) -> bool {
        matches!(self, Self::Partial | Self::NotEvaluated)
    }
}

/// Epistemic check ledger: 8 always-present core keys + optional `quaternary_and_assembly` on
/// multimers (`chains.len() >= 2`, omitted on monomers; `INV-W9-LEDGER-DERIVED-1`,
/// `INV-W9C-MULTIMER-LEDGER-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AuditChecksLedgerDto {
    pub input_and_translation: AuditCheckStatus,
    pub leader_and_host: AuditCheckStatus,
    pub cleavage_and_proteases: AuditCheckStatus,
    pub topology_and_fold: AuditCheckStatus,
    pub disulfides_and_surface_3d: AuditCheckStatus,
    pub cofactors_and_metals: AuditCheckStatus,
    pub buffer_and_pi: AuditCheckStatus,
    pub mutational_fitness: AuditCheckStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quaternary_and_assembly: Option<AuditCheckStatus>,
}

const _: () = assert!(core::mem::size_of::<AuditChecksLedgerDto>() == 9);

impl AuditChecksLedgerDto {
    #[inline]
    #[must_use]
    pub const fn get(self, modality: AuditCheckModality) -> Option<AuditCheckStatus> {
        match modality {
            AuditCheckModality::InputAndTranslation => Some(self.input_and_translation),
            AuditCheckModality::LeaderAndHost => Some(self.leader_and_host),
            AuditCheckModality::CleavageAndProteases => Some(self.cleavage_and_proteases),
            AuditCheckModality::TopologyAndFold => Some(self.topology_and_fold),
            AuditCheckModality::DisulfidesAndSurface3d => Some(self.disulfides_and_surface_3d),
            AuditCheckModality::CofactorsAndMetals => Some(self.cofactors_and_metals),
            AuditCheckModality::BufferAndPi => Some(self.buffer_and_pi),
            AuditCheckModality::MutationalFitness => Some(self.mutational_fitness),
            AuditCheckModality::QuaternaryAndAssembly => self.quaternary_and_assembly,
        }
    }

    #[inline]
    pub fn set(&mut self, modality: AuditCheckModality, status: AuditCheckStatus) {
        match modality {
            AuditCheckModality::InputAndTranslation => self.input_and_translation = status,
            AuditCheckModality::LeaderAndHost => self.leader_and_host = status,
            AuditCheckModality::CleavageAndProteases => self.cleavage_and_proteases = status,
            AuditCheckModality::TopologyAndFold => self.topology_and_fold = status,
            AuditCheckModality::DisulfidesAndSurface3d => self.disulfides_and_surface_3d = status,
            AuditCheckModality::CofactorsAndMetals => self.cofactors_and_metals = status,
            AuditCheckModality::BufferAndPi => self.buffer_and_pi = status,
            AuditCheckModality::MutationalFitness => self.mutational_fitness = status,
            AuditCheckModality::QuaternaryAndAssembly => {
                self.quaternary_and_assembly = Some(status);
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn partial_checks(self) -> usize {
        AuditCheckModality::ALL
            .into_iter()
            .filter(|&m| self.get(m) == Some(AuditCheckStatus::Partial))
            .count()
    }

    #[inline]
    #[must_use]
    pub fn not_evaluated_checks(self) -> usize {
        AuditCheckModality::ALL
            .into_iter()
            .filter(|&m| self.get(m) == Some(AuditCheckStatus::NotEvaluated))
            .count()
    }

    #[must_use]
    pub fn unchecked_modalities(self) -> Vec<AuditCheckModality> {
        AuditCheckModality::ALL
            .into_iter()
            .filter(|&m| self.get(m).is_some_and(AuditCheckStatus::is_unchecked))
            .collect()
    }
}

/// Closed 1-byte construct-specific 3D template caveat derived directly from
/// [`crate::structural_model::Domain3dModality`], multimer Assembly-1 partner context, and
/// rolled-up 3D coverage (`INV-W9C-TEMPLATE-CAVEATS-SSOT-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TemplateCaveatKind {
    /// Predicted apo model (`AFDB`/`ESMFold`/`Boltz`): no crystallographic holo ligands.
    ApoPredictedTemplate = 1,
    /// Experimental NMR ensemble (`resolution == None/0`): solution/bound conformation without X-ray resolution.
    NmrOrBoundStateTemplate = 2,
    /// Experimental heteromeric Biological Assembly 1 template audited without its native partner chain(s).
    ComplexInterfacePartnerAbsent = 3,
    /// Experimental template exceeding `3.50 Å` (`SidechainAuthority::AbstainLowRes`; Pintilie et al. 2020).
    LowResolutionSidechainsUnresolved = 4,
    /// Construct or complex has partial 3D coverage (`evidence_coverage.structure_3d == Partial`).
    #[serde(rename = "partial_3d_coverage")]
    Partial3dCoverage = 5,
    /// Experimental `> 2.20 Å` template contains convergent Cys pair(s) in the cryo-EM twilight
    /// envelope (`2.50..=5.15 Å` `Cβ`), accounted in `abstained_free_cysteines_count`
    /// (`INV-W12-DISULFIDE-SSOT-TWILIGHT-3`).
    CryoEmDisulfideTwilightAmbiguous = 6,
}

const _: () = assert!(core::mem::size_of::<TemplateCaveatKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemplateCaveatKind>>() == 1);

impl TemplateCaveatKind {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ApoPredictedTemplate => "apo_predicted_template",
            Self::NmrOrBoundStateTemplate => "nmr_or_bound_state_template",
            Self::ComplexInterfacePartnerAbsent => "complex_interface_partner_absent",
            Self::LowResolutionSidechainsUnresolved => "low_resolution_sidechains_unresolved",
            Self::Partial3dCoverage => "partial_3d_coverage",
            Self::CryoEmDisulfideTwilightAmbiguous => "cryo_em_disulfide_twilight_ambiguous",
        }
    }
}

/// Total compile-time mapping from every [`AuditConflictCode`] to its owning [`AuditCheckModality`].
#[inline]
#[must_use]
pub(crate) const fn conflict_ledger_modality(code: AuditConflictCode) -> AuditCheckModality {
    use AuditCheckModality as M;
    use AuditConflictCode as C;
    match code {
        C::DnaMissingStartCodon
        | C::DnaSynthesisHazardUnresolved
        | C::EmptySequence
        | C::InternalStopCodon
        | C::InvalidSequenceInput
        | C::NoForwardStartCodon
        | C::NucleotideLikeSequence
        | C::PyrrolysineUagRecodingRisk
        | C::SelenocysteineUgaStopRisk => M::InputAndTranslation,

        C::HostExpressionIncompatibility
        | C::MisorderedTagBeforeSignalPeptide
        | C::OrganelleTransitPeptideInCytosolic
        | C::SecretedSignalPeptideDeleted
        | C::SignalPeptideCleavageBlocked
        | C::SignalPeptideInCytosolic => M::LeaderAndHost,

        C::BlockedProteaseCleavageSite
        | C::EndogenousProteaseCleavageSite
        | C::InternalTagProteaseCollision => M::CleavageAndProteases,

        C::NoTmInMembraneIntent
        | C::OmpBetaBarrelInCytosolic
        | C::OmpBetaBarrelInSecreted
        | C::TmAnchorInSecreted
        | C::TmInCytosolic
        | C::TruncatedGlobularDomain => M::TopologyAndFold,

        C::DisulfideInCytosolic | C::ExcisedDisulfidePartner => M::DisulfidesAndSurface3d,

        C::ExcisedMetalOrCatalyticSite => M::CofactorsAndMetals,

        C::ActiveSiteDisruption => M::MutationalFitness,

        C::MultimerCompartmentConflict => M::QuaternaryAndAssembly,
    }
}

/// Total compile-time mapping from every [`AuditObservationCode`] to its owning [`AuditCheckModality`].
#[inline]
#[must_use]
pub(crate) const fn observation_ledger_modality(code: AuditObservationCode) -> AuditCheckModality {
    use AuditCheckModality as M;
    use AuditObservationCode as O;
    match code {
        O::AlignmentGapsStripped
        | O::AltStartCodonUsed
        | O::AmbiguousResidueDetected
        | O::AmbiguousResidueSequence
        | O::AuditInputTruncatedWarn
        | O::DnaBiologicalConflictCaveat
        | O::DuplicateChainHeader
        | O::FastaColonSeparatorIgnored
        | O::InternalWhitespaceStripped
        | O::NonIupacCharactersStripped
        | O::ParentDomainSliceOffset
        | O::PartialDnaOrfCoverage
        | O::ReverseStrandOrfSelected
        | O::TooShortPeptide => M::InputAndTranslation,

        O::OrganelleLeaderCleavageWithheld => M::LeaderAndHost,

        O::MissingInitiatorMet | O::NativeAutoproteolyticMotif | O::NeoNtermPyroglutamate => {
            M::CleavageAndProteases
        }

        O::LocalizationMotifDiscordance
        | O::LongUnmodeledOrDisordered3d
        | O::LowComplexityHomopolymer
        | O::OrphanUnverifiedNovelFold
        | O::OuterMembraneBetaBarrelDetected
        | O::PdbAlreadySolved
        | O::PdbHomologTemplateAvailable => M::TopologyAndFold,

        O::ExposedFreeCysteine3d
        | O::MultidomainComposite3dProjection
        | O::NativeCytosolicDisulfide => M::DisulfidesAndSurface3d,

        O::CofactorBufferStabilityHint
        | O::CofactorSubstrateNote
        | O::CofactorSupplementationHint
        | O::FeSClusterO2LabileWarn
        | O::LigandContactDisrupted => M::CofactorsAndMetals,

        O::ComplexBufferPhMismatch | O::IsoelectricCrashPh74 => M::BufferAndPi,

        O::BatchDeleteriousVariantsSummary
        | O::BatchHeterogeneousFamiliesWarn
        | O::ClusterHomologyMismatch
        | O::DmsWindowUnaligned
        | O::EvolutionaryFitnessDestabilizing
        | O::ParentHomologyMismatch
        | O::StabilityFunctionTradeoff
        | O::UnauditedUnalignedSegment
        | O::WhereFilterEmpty => M::MutationalFitness,

        O::MultimerZeroPairedSpecies | O::ParalogousSubunitCompetition => M::QuaternaryAndAssembly,
    }
}

/// Total compile-time bijection from every [`AuditSkippedCode`] to its owning
/// [`AuditCheckModality`] (`INV-W9B-1`, `INV-W9C-MULTIMER-LEDGER-2`).
#[inline]
#[must_use]
pub(crate) const fn skipped_ledger_modality(code: AuditSkippedCode) -> AuditCheckModality {
    use AuditCheckModality as M;
    use AuditSkippedCode as S;
    match code {
        S::DnaOptimizationSkipped => M::InputAndTranslation,
        S::HostCompatibilitySkipped | S::NativeLeaderHostUnmodeled | S::NonSecSpiLeaderSkipped => {
            M::LeaderAndHost
        }
        S::CleavageCheckSkipped => M::CleavageAndProteases,
        S::TopologyCheckSkipped | S::TopoDisabledByFlagSkipped | S::PdbNoveltySkipped => {
            M::TopologyAndFold
        }
        S::Surface3dSkipped | S::TemplateCaveatSkipped => M::DisulfidesAndSurface3d,
        S::CofactorCheckSkipped => M::CofactorsAndMetals,
        S::BufferCheckSkipped => M::BufferAndPi,
        S::BatchRankingSkipped
        | S::DmsSkipped
        | S::EpistasisFitnessSkipped
        | S::ParentMutationsOutsideScoredDomainSkipped
        | S::ShortPeptideHomologySkipped
        | S::VepDisabledByFlagSkipped
        | S::VepLengthLimitSkipped => M::MutationalFitness,
        S::HomomerCoevolutionSkipped | S::MultimerPairingSkipped => M::QuaternaryAndAssembly,
    }
}

/// Fail-closed 1-byte per-chain cofactor verification authority for chains carrying
/// [`TemplateCaveatKind::ApoPredictedTemplate`] (`INV-W11-APO-PDB-COFACTOR-6`,
/// `INV-W9C-MULTIMER-LEDGER-2`).
///
/// Defaults fail-closed to [`Self::UnverifiedApoTemplate`] (retaining `COFACTOR_CHECK_SKIPPED`).
/// [`Self::AllApoChainsVerifiedPdbHolo`] is constructed strictly when at least one evaluated chain
/// carries `ApoPredictedTemplate` AND every such chain has a non-empty `cofactors` list where all
/// entries satisfy `c.verified_3d && c.provenance == CofactorProvenance::PdbHolo`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ApoPredictedCofactorAuthority {
    #[default]
    UnverifiedApoTemplate = 1,
    AllApoChainsVerifiedPdbHolo = 2,
}

const _: () = assert!(core::mem::size_of::<ApoPredictedCofactorAuthority>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ApoPredictedCofactorAuthority>>() == 1);

impl ApoPredictedCofactorAuthority {
    /// Derives universal per-chain verification authority from evaluated chain summaries
    /// (`INV-W11-APO-PDB-COFACTOR-6`).
    #[must_use]
    pub(crate) fn from_chain_summaries(summaries: &[crate::ChainEvaluatedSummary]) -> Self {
        let mut saw_apo_chain = false;
        for summary in summaries {
            if !summary
                .template_caveats
                .contains(&TemplateCaveatKind::ApoPredictedTemplate)
            {
                continue;
            }
            saw_apo_chain = true;
            let mut has_bio_cofactor = false;
            let mut all_bio_verified_pdb_holo = true;
            for c in &summary.cofactors {
                if !c.tier.is_biological_cofactor() {
                    continue;
                }
                has_bio_cofactor = true;
                if !c.verified_3d
                    || c.provenance != crate::dto::CofactorProvenance::PdbHolo
                    || !c.tier.is_vetted_holo()
                {
                    all_bio_verified_pdb_holo = false;
                    break;
                }
            }
            if !has_bio_cofactor || !all_bio_verified_pdb_holo {
                return Self::UnverifiedApoTemplate;
            }
        }
        if saw_apo_chain {
            Self::AllApoChainsVerifiedPdbHolo
        } else {
            Self::UnverifiedApoTemplate
        }
    }
}

/// Cohesive execution context fed into [`finalize_epistemic_ledger`] at the end of report assembly.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct EpistemicLedgerContext {
    pub(crate) scope: AuditScope,
    /// Number of chains that reached 1D cleavage/topology (`ShortPeptide1d | FullProtein`).
    pub(crate) valid_1d_chain_count: usize,
    /// `true` iff at least one chain/domain holds experimental holo or apo-negative cofactor authority.
    pub(crate) any_experimental_cofactor_authority: bool,
    /// Fail-closed per-chain verification authority for `ApoPredictedTemplate` chains
    /// (`INV-W11-APO-PDB-COFACTOR-6`).
    pub(crate) apo_predicted_cofactor_authority: ApoPredictedCofactorAuthority,
}

fn ensure_skipped_present(
    skipped: &mut Vec<SkippedCheckDto>,
    code: AuditSkippedCode,
    reason: &str,
) {
    if !skipped.iter().any(|s| s.code == code) {
        skipped.push(SkippedCheckDto::for_complex(code, reason));
    }
}

fn ensure_aborted_downstream_skips(skipped: &mut Vec<SkippedCheckDto>) {
    ensure_skipped_present(
        skipped,
        AuditSkippedCode::HostCompatibilitySkipped,
        "Construct input aborted during Stage-0 validation; expression-host leader and compatibility checks skipped.",
    );
    ensure_skipped_present(
        skipped,
        AuditSkippedCode::CleavageCheckSkipped,
        "Construct input aborted during Stage-0 validation; protease cleavage and termini checks skipped.",
    );
    ensure_skipped_present(
        skipped,
        AuditSkippedCode::TopologyCheckSkipped,
        "Construct input aborted during Stage-0 validation; 1D/3D topology and domain fold checks skipped.",
    );
    ensure_skipped_present(
        skipped,
        AuditSkippedCode::Surface3dSkipped,
        "Construct input aborted during Stage-0 validation; 3D disulfide and surface accessibility checks skipped.",
    );
    ensure_skipped_present(
        skipped,
        AuditSkippedCode::CofactorCheckSkipped,
        "Construct input aborted during Stage-0 validation; 3D holo cofactor and metal coordination checks skipped.",
    );
    ensure_skipped_present(
        skipped,
        AuditSkippedCode::BufferCheckSkipped,
        "Construct input aborted during Stage-0 validation; 1D isoelectric point and buffer solubility checks skipped.",
    );
    ensure_skipped_present(
        skipped,
        AuditSkippedCode::EpistasisFitnessSkipped,
        "Construct input aborted during Stage-0 validation; homology search and evolutionary fitness scoring skipped.",
    );
}

fn ensure_batch_fitness_deleterious_summary(report: &mut ConstructAuditReportDto) {
    use pvault_core::epistasis::{BatchVariantStatus, MutationalEffectClass};

    if report
        .observations
        .iter()
        .any(|o| o.code == AuditObservationCode::BatchDeleteriousVariantsSummary)
    {
        return;
    }
    let Some(rows) = report.batch_leaderboard.as_deref() else {
        return;
    };
    let mut flagged_count = 0usize;
    let mut active_site_count = 0usize;
    let mut ss_break_count = 0usize;
    let mut ptm_gap_count = 0usize;
    for row in rows {
        if row.status != BatchVariantStatus::Scored {
            continue;
        }
        let is_active_site = row.effect_class == Some(MutationalEffectClass::ActiveSiteDisruption);
        let is_ptm = row.effect_class == Some(MutationalEffectClass::CovalentPtmGap);
        let is_flagged = row.breaks_3d_disulfide
            || is_ptm
            || row.effect_class.is_some_and(|ec| {
                ec.is_deleterious() || ec == MutationalEffectClass::MsaDisfavoredUnmodeled3d
            });
        if is_flagged {
            flagged_count += 1;
            if is_active_site {
                active_site_count += 1;
            }
            if row.breaks_3d_disulfide {
                ss_break_count += 1;
            }
            if is_ptm {
                ptm_gap_count += 1;
            }
        }
    }
    if flagged_count == 0 {
        return;
    }
    let mut qualifiers: Vec<String> = Vec::new();
    if active_site_count > 0 {
        qualifiers.push(format!("{active_site_count} active-site disruption"));
    }
    if ss_break_count > 0 {
        qualifiers.push(format!("{ss_break_count} 3D disulfide break"));
    }
    if ptm_gap_count > 0 {
        qualifiers.push(format!(
            "{ptm_gap_count} covalent PTM/chromophore disruption"
        ));
    }
    let suffix = if qualifiers.is_empty() {
        String::new()
    } else {
        format!(" ({})", qualifiers.join(", "))
    };
    report
        .observations
        .push(crate::dto::AuditObservationDto::for_complex(
            AuditObservationCode::BatchDeleteriousVariantsSummary,
            format!(
                "Batch variant leaderboard flagged {flagged_count} deleterious/disruptive variant(s){suffix}; inspect `batch_leaderboard` for per-variant scores and effect classes."
            ),
        ));
}

fn ensure_template_caveat_skips(
    caveats: &[TemplateCaveatKind],
    has_cofactors: bool,
    has_excised_metal_or_catalytic_conflict: bool,
    apo_cofactor_authority: ApoPredictedCofactorAuthority,
    skipped: &mut Vec<SkippedCheckDto>,
) {
    let mut has_surface_skip = skipped
        .iter()
        .any(|s| s.code == AuditSkippedCode::Surface3dSkipped);
    for &c in caveats {
        match c {
            TemplateCaveatKind::ApoPredictedTemplate => {
                if !has_excised_metal_or_catalytic_conflict
                    && apo_cofactor_authority
                        != ApoPredictedCofactorAuthority::AllApoChainsVerifiedPdbHolo
                    && !skipped
                        .iter()
                        .any(|s| s.code == AuditSkippedCode::CofactorCheckSkipped)
                {
                    let msg = if has_cofactors {
                        "Resolved 3D template is an apo predicted model (no crystallographic holo ligands); cofactor audit is partial (1D/geometry annotations unverified in experimental holo 3D)."
                    } else {
                        "Resolved 3D template is an apo predicted model with no experimental holo-3D ligand or prosthetic metal/redox motif detected; transient NTP/Mg2+ or catalytic cofactor sites (e.g., Walker-A / nucleases) require an experimental holo structure to evaluate."
                    };
                    skipped.push(SkippedCheckDto::for_complex(
                        AuditSkippedCode::CofactorCheckSkipped,
                        msg,
                    ));
                }
            }
            TemplateCaveatKind::LowResolutionSidechainsUnresolved => {
                if !has_surface_skip {
                    skipped.push(SkippedCheckDto::for_complex(
                        AuditSkippedCode::Surface3dSkipped,
                        "Low-resolution experimental template (> 3.50 Å): sidechain rotamers are unresolved; 3D free-thiol exposure classification skipped.",
                    ));
                    has_surface_skip = true;
                }
            }
            TemplateCaveatKind::NmrOrBoundStateTemplate
            | TemplateCaveatKind::ComplexInterfacePartnerAbsent
            | TemplateCaveatKind::Partial3dCoverage
            | TemplateCaveatKind::CryoEmDisulfideTwilightAmbiguous => {}
        }
    }
    if !caveats.is_empty() && !has_surface_skip {
        let joined = caveats
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        ensure_skipped_present(
            skipped,
            AuditSkippedCode::TemplateCaveatSkipped,
            &format!(
                "3D surface/disulfide evaluation is partial due to construct template caveat(s): {joined}."
            ),
        );
    }
}

fn resolve_mutational_fitness_skipped_status(report: &ConstructAuditReportDto) -> AuditCheckStatus {
    use AuditCheckModality as M;
    use AuditCheckStatus as St;
    use AuditSkippedCode as S;

    let any_chain_has_fitness = report.chains.iter().any(|c| c.construct_fitness.is_some());
    let has_batch = report.batch_leaderboard.is_some();
    let has_dms = report.dms_window.is_some();
    let has_homolog = report
        .chains
        .iter()
        .any(|c| c.homolog_count > 0 && c.identical_to_chain_id.is_none());

    let is_partial = report
        .skipped
        .iter()
        .filter(|s| skipped_ledger_modality(s.code) == M::MutationalFitness)
        .any(|s| match s.code {
            S::ParentMutationsOutsideScoredDomainSkipped => true,
            S::VepLengthLimitSkipped | S::VepDisabledByFlagSkipped => {
                any_chain_has_fitness || has_batch || has_dms
            }
            S::EpistasisFitnessSkipped => {
                any_chain_has_fitness || has_batch || has_dms || has_homolog
            }
            S::BatchRankingSkipped => any_chain_has_fitness || has_dms,
            S::DmsSkipped => any_chain_has_fitness || has_batch,
            S::ShortPeptideHomologySkipped => any_chain_has_fitness || has_homolog,
            _ => false,
        });
    if is_partial {
        St::Partial
    } else {
        St::NotEvaluated
    }
}

fn resolve_skipped_modality_status(
    modality: AuditCheckModality,
    report: &ConstructAuditReportDto,
    ctx: EpistemicLedgerContext,
) -> AuditCheckStatus {
    use AuditCheckModality as M;
    use AuditCheckStatus as St;
    use AuditSkippedCode as S;

    let has_any_valid_1d = ctx.valid_1d_chain_count > 0;
    match modality {
        M::InputAndTranslation => St::Partial,
        M::LeaderAndHost => {
            let has_host_skip = report
                .skipped
                .iter()
                .any(|s| s.code == S::HostCompatibilitySkipped);
            if has_host_skip && (report.host.is_none() || !has_any_valid_1d) {
                St::NotEvaluated
            } else {
                St::Partial
            }
        }
        M::CleavageAndProteases | M::TopologyAndFold => {
            if has_any_valid_1d {
                St::Partial
            } else {
                St::NotEvaluated
            }
        }
        M::BufferAndPi => {
            if report.chains.iter().any(|c| c.buffer_audit.is_some()) {
                St::Partial
            } else {
                St::NotEvaluated
            }
        }
        M::DisulfidesAndSurface3d => {
            if report.chains.iter().any(|c| c.surface_audit.is_some())
                || report.evidence_coverage.structure_3d
                    == crate::dto::Structure3dCoverageTier::Partial
            {
                St::Partial
            } else {
                St::NotEvaluated
            }
        }
        M::CofactorsAndMetals => {
            if report
                .cofactors
                .iter()
                .any(|c| c.tier.is_biological_cofactor())
                || ctx.any_experimental_cofactor_authority
            {
                St::Partial
            } else {
                St::NotEvaluated
            }
        }
        M::MutationalFitness => resolve_mutational_fitness_skipped_status(report),
        M::QuaternaryAndAssembly => {
            if ctx.valid_1d_chain_count >= 2 {
                St::Partial
            } else {
                St::NotEvaluated
            }
        }
    }
}

fn format_grouped_skipped_chain_prefix(chain_ids: &[u32], all_unique_chain_ids: &[u32]) -> String {
    if all_unique_chain_ids.len() >= 2 && chain_ids == all_unique_chain_ids {
        return format!("All {} unique chains", chain_ids.len());
    }
    let formatted = crate::diagnostics::format_offending_chain_ids(chain_ids);
    let mut chars = formatted.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

/// Deterministically rolls up identical `(code, reason)` chain-scoped `skipped[]` rows across
/// `>= 2` unique non-zero chains into one compact [`SkippedCheckDto::for_chains`] row while
/// preserving single-chain skips (`chain_id: Some(k)`, `chain_ids: []`), complex-wide skips, and
/// idempotency across repeated calls (`INV-W9-SKIPPED-BIJECTION-2`).
fn collapse_repeated_chain_skipped_checks(report: &mut ConstructAuditReportDto) {
    if report.skipped.len() < 2 {
        return;
    }
    let mut all_unique_chain_ids: Vec<u32> = report
        .chains
        .iter()
        .filter(|c| c.identical_to_chain_id.is_none() && c.chain_id > 0)
        .map(|c| c.chain_id)
        .collect();
    all_unique_chain_ids.sort_unstable();
    all_unique_chain_ids.dedup();

    let mut groups: std::collections::BTreeMap<(AuditSkippedCode, String), Vec<u32>> =
        std::collections::BTreeMap::new();
    let mut passthrough: Vec<SkippedCheckDto> = Vec::new();
    for item in report.skipped.drain(..) {
        if let Some(cid) = item.chain_id
            && item.chain_ids.is_empty()
            && cid > 0
        {
            groups
                .entry((item.code, item.reason))
                .or_default()
                .push(cid);
        } else {
            passthrough.push(item);
        }
    }
    let mut out = passthrough;
    for ((code, reason), mut cids) in groups {
        cids.sort_unstable();
        cids.dedup();
        match cids.as_slice() {
            [] => {}
            &[single_cid] => out.push(SkippedCheckDto::for_chain(single_cid, code, reason)),
            _ => {
                let prefix = format_grouped_skipped_chain_prefix(&cids, &all_unique_chain_ids);
                out.push(SkippedCheckDto::for_chains(
                    cids,
                    code,
                    format!("{prefix}: {reason}"),
                ));
            }
        }
    }
    crate::fasta_input::sort_and_dedup_skipped_slice(&mut out);
    report.skipped = out;
}

fn reduce_modality_status(
    modality: AuditCheckModality,
    report: &ConstructAuditReportDto,
    ctx: EpistemicLedgerContext,
) -> AuditCheckStatus {
    if report
        .conflicts
        .iter()
        .any(|c| conflict_ledger_modality(c.code) == modality)
    {
        return AuditCheckStatus::Conflict;
    }
    if report
        .skipped
        .iter()
        .any(|s| skipped_ledger_modality(s.code) == modality)
    {
        return resolve_skipped_modality_status(modality, report, ctx);
    }
    if report
        .observations
        .iter()
        .any(|o| observation_ledger_modality(o.code) == modality)
    {
        AuditCheckStatus::Observation
    } else {
        AuditCheckStatus::NoModeledFlags
    }
}

/// Finalizes `audit_scope`, `template_caveats`, `skipped[]` witnesses, the `audit_checks`
/// ledger (8 core keys + optional `quaternary_and_assembly` on multimers), and all paired summary
/// counters in a single post-assembly reducer pass (`INV-W9-LEDGER-DERIVED-1`,
/// `INV-W9-SKIPPED-BIJECTION-2`, `INV-W9C-MULTIMER-LEDGER-2`, `INV-W9C-TEMPLATE-CAVEATS-SSOT-3`,
/// `INV-W10-2`).
///
/// Precedence in `reduce_modality_status` is strictly `Conflict > Skipped (Partial/NotEvaluated) >
/// Observation > NoModeledFlags`: every `Partial` or `NotEvaluated` modality has `>= 1` matching
/// `skipped[]` witness, while a `Conflict` modality may additionally carry `skipped[]` caveats
/// (`skipped_count >= partial_checks + not_evaluated_checks`).
pub(crate) fn finalize_epistemic_ledger(
    report: &mut ConstructAuditReportDto,
    mut template_caveats: Vec<TemplateCaveatKind>,
    ctx: EpistemicLedgerContext,
) {
    report.audit_scope = ctx.scope;

    // Roll up per-chain & report-level `evidence_coverage` strictly BEFORE partial-3D caveat
    // population, skip synthesis, and ledger computation (`A8 #4`, `INV-W9B-1`), keeping
    // normalization idempotent across all exit paths.
    crate::fasta_input::rollup_report_evidence_coverage(report);

    if ctx.scope == AuditScope::AbortedAmbiguousInput {
        ensure_aborted_downstream_skips(&mut report.skipped);
    }
    if ctx.scope == AuditScope::BatchFitnessOnly {
        ensure_batch_fitness_deleterious_summary(report);
    }
    let is_multimer = report.chains.len() >= 2;
    if is_multimer && ctx.valid_1d_chain_count < 2 {
        ensure_skipped_present(
            &mut report.skipped,
            AuditSkippedCode::MultimerPairingSkipped,
            "Fewer than 2 chains passed Stage-0 sequence validation; quaternary assembly and multimer pairing checks skipped.",
        );
    }

    let has_surface_skip = report
        .skipped
        .iter()
        .any(|s| s.code == AuditSkippedCode::Surface3dSkipped);
    let has_partial_3d_coverage = report.evidence_coverage.structure_3d
        == crate::dto::Structure3dCoverageTier::Partial
        || report.chains.iter().any(|c| {
            c.evidence_coverage.structure_3d == crate::dto::Structure3dCoverageTier::Partial
        });
    if has_partial_3d_coverage && !has_surface_skip {
        template_caveats.push(TemplateCaveatKind::Partial3dCoverage);
    }
    template_caveats.sort_unstable();
    template_caveats.dedup();
    report.template_caveats = template_caveats;

    let has_excised_or_disrupted_ligand = report
        .conflicts
        .iter()
        .any(|c| c.code == AuditConflictCode::ExcisedMetalOrCatalyticSite)
        || report
            .observations
            .iter()
            .any(|o| o.code == AuditObservationCode::LigandContactDisrupted);
    let has_biological_cofactors = report
        .cofactors
        .iter()
        .any(|c| c.tier.is_biological_cofactor());
    ensure_template_caveat_skips(
        &report.template_caveats,
        has_biological_cofactors,
        has_excised_or_disrupted_ligand,
        ctx.apo_predicted_cofactor_authority,
        &mut report.skipped,
    );
    collapse_repeated_chain_skipped_checks(report);

    let mut ledger = AuditChecksLedgerDto::default();
    for modality in AuditCheckModality::CORE_EIGHT {
        ledger.set(modality, reduce_modality_status(modality, report, ctx));
    }
    if is_multimer {
        ledger.set(
            AuditCheckModality::QuaternaryAndAssembly,
            reduce_modality_status(AuditCheckModality::QuaternaryAndAssembly, report, ctx),
        );
    }

    report.audit_checks = ledger;
    report.detected_conflicts = report.conflicts.len();
    report.observation_count = report.observations.len();
    report.skipped_count = report.skipped.len();
    report.partial_checks = ledger.partial_checks();
    report.not_evaluated_checks = ledger.not_evaluated_checks();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_enums_serde_wire_strings_match_as_str_and_ledger_keys() {
        let monomer_obj = serde_json::to_value(AuditChecksLedgerDto::default())
            .expect("serialize monomer ledger")
            .as_object()
            .expect("monomer ledger must serialize as JSON object")
            .clone();
        assert_eq!(monomer_obj.len(), AuditCheckModality::CORE_EIGHT.len());
        assert!(
            !monomer_obj.contains_key(AuditCheckModality::QuaternaryAndAssembly.as_str()),
            "monomer ledger must omit quaternary_and_assembly"
        );
        for modality in AuditCheckModality::CORE_EIGHT {
            assert!(
                monomer_obj.contains_key(modality.as_str()),
                "AuditChecksLedgerDto missing serialized key '{}'",
                modality.as_str()
            );
        }

        let multimer_ledger = AuditChecksLedgerDto {
            quaternary_and_assembly: Some(AuditCheckStatus::NoModeledFlags),
            ..AuditChecksLedgerDto::default()
        };
        let multimer_obj = serde_json::to_value(multimer_ledger)
            .expect("serialize multimer ledger")
            .as_object()
            .expect("multimer ledger must serialize as JSON object")
            .clone();
        assert_eq!(multimer_obj.len(), AuditCheckModality::ALL.len());
        for modality in AuditCheckModality::ALL {
            let wire = serde_json::to_value(modality).expect("serialize modality");
            assert_eq!(
                wire,
                serde_json::Value::String(modality.as_str().to_owned()),
                "AuditCheckModality::{modality:?} serde wire mismatch"
            );
            assert!(
                multimer_obj.contains_key(modality.as_str()),
                "Multimer AuditChecksLedgerDto missing serialized key '{}'",
                modality.as_str()
            );
        }
        for scope in [
            AuditScope::SingleConstructFull,
            AuditScope::MultimerConstructFull,
            AuditScope::BatchFitnessOnly,
            AuditScope::OneDBiophysicsOnly,
            AuditScope::AbortedAmbiguousInput,
        ] {
            assert_eq!(
                serde_json::to_value(scope).expect("serialize scope"),
                serde_json::Value::String(scope.as_str().to_owned())
            );
        }
        for status in [
            AuditCheckStatus::NoModeledFlags,
            AuditCheckStatus::Observation,
            AuditCheckStatus::Conflict,
            AuditCheckStatus::Partial,
            AuditCheckStatus::NotEvaluated,
        ] {
            assert_eq!(
                serde_json::to_value(status).expect("serialize status"),
                serde_json::Value::String(status.as_str().to_owned())
            );
        }
        for caveat in [
            TemplateCaveatKind::ApoPredictedTemplate,
            TemplateCaveatKind::NmrOrBoundStateTemplate,
            TemplateCaveatKind::ComplexInterfacePartnerAbsent,
            TemplateCaveatKind::LowResolutionSidechainsUnresolved,
            TemplateCaveatKind::Partial3dCoverage,
            TemplateCaveatKind::CryoEmDisulfideTwilightAmbiguous,
        ] {
            assert_eq!(
                serde_json::to_value(caveat).expect("serialize caveat"),
                serde_json::Value::String(caveat.as_str().to_owned())
            );
        }
    }
}
