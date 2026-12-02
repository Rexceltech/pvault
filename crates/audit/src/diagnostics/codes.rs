//! Closed Compile-Time Diagnostic Code Registries (`pvault_audit::diagnostics::codes`).
//!
//! Splits construct audit diagnostic codes into three strictly disjoint 1-byte `#[repr(u8)]`
//! closed enums (`INV-AUDIT-STAGE-SSOT-4`, `INV-SEAM-1`):
//! - [`AuditIssueCode`]: actionable `Error` / `Warning` / `Info` findings in `issues[]` and
//!   `post_crop.resolved_codes`.
//! - [`AuditPassCode`]: positive-precondition passing checks in `checks.passed` and
//!   `checks.chain_passed[].codes`.
//! - [`AuditSkippedCode`]: abstained checks in `checks.skipped[].code` (every variant ends in
//!   `*_SKIPPED`).
//!
//! Variants and `WIRE_NAMES` within each registry are ordered in strict lexicographical ASCII
//! byte order so `as_str` is an $O(1)$ table lookup and `from_str_token` is an $O(\log N)$
//! zero-allocation binary search.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

macro_rules! impl_closed_code_enum {
    ($ty:ident, $schema_name:literal, $schema_id:literal, $expecting:literal) => {
        const _: () = assert!(core::mem::size_of::<$ty>() == 1);
        const _: () = assert!(core::mem::size_of::<Option<$ty>>() == 1);

        impl $ty {
            /// Canonical wire JSON `code` string for this variant ($O(1)$ table lookup).
            #[inline]
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                Self::WIRE_NAMES[self as usize]
            }

            /// Parses a canonical wire JSON `code` string ($O(\log N)$ zero-allocation binary search).
            #[inline]
            #[must_use]
            pub fn from_str_token(raw: &str) -> Option<Self> {
                Self::WIRE_NAMES
                    .binary_search(&raw)
                    .ok()
                    .map(|idx| Self::ALL[idx])
            }
        }

        impl std::fmt::Display for $ty {
            #[inline]
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl AsRef<str> for $ty {
            #[inline]
            fn as_ref(&self) -> &str {
                self.as_str()
            }
        }

        impl Serialize for $ty {
            #[inline]
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct CodeVisitor;

                impl serde::de::Visitor<'_> for CodeVisitor {
                    type Value = $ty;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str($expecting)
                    }

                    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                        $ty::from_str_token(v)
                            .ok_or_else(|| E::unknown_variant(v, &$ty::WIRE_NAMES))
                    }
                }

                deserializer.deserialize_str(CodeVisitor)
            }
        }

        #[cfg(feature = "schema")]
        impl schemars::JsonSchema for $ty {
            fn schema_name() -> std::borrow::Cow<'static, str> {
                std::borrow::Cow::Borrowed($schema_name)
            }

            fn schema_id() -> std::borrow::Cow<'static, str> {
                std::borrow::Cow::Borrowed($schema_id)
            }

            fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
                schemars::json_schema!({
                    "type": "string",
                    "enum": Self::WIRE_NAMES.as_slice()
                })
            }
        }
    };
}

/// Closed 1-byte evaluation-scope tag declaring whether an [`AuditIssueCode`] is re-evaluated on
/// `SliceKind::CroppedCore` (and therefore eligible to appear in `post_crop.resolved_codes` when
/// absent after cropping) or is a raw/input/complex-only invariant that must NEVER be falsely
/// marked resolved by post-crop deduplication (`INV-T1-10`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PostCropEvalScope {
    /// Re-evaluated on `SliceKind::CroppedCore`: absence post-crop proves the crop resolved the issue.
    ReEvaluatedOnCrop = 1,
    /// Emitted only on raw/input/complex/novelty/suite phases (not re-evaluated on `CroppedCore`):
    /// absence on `CroppedCore` must NEVER fabricate a `post_crop.resolved_codes` entry.
    RawOnlyInvariant = 2,
}

const _: () = assert!(core::mem::size_of::<PostCropEvalScope>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PostCropEvalScope>>() == 1);

/// Closed 1-byte registry of actionable `Error` / `Warning` / `Info` issue codes emitted in
/// [`crate::dto::ConstructAuditReportDto::issues`] and [`crate::dto::PostCropDeltaDto::resolved_codes`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuditIssueCode {
    AlignmentGapsStripped = 0,
    AmbiguousResidueDetected = 1,
    AmbiguousResidueSequence = 2,
    AuditInputTruncatedWarn = 3,
    BareAffinityTagCassette = 4,
    BatchHeterogeneousFamiliesWarn = 5,
    BlockedProteaseCleavageSite = 6,
    ClusterHomologyMismatch = 7,
    CofactorBufferStabilityHint = 8,
    CofactorSmallMoleculeLigandNote = 9,
    CofactorSubstrateNote = 10,
    CofactorSupplementationHint = 11,
    ComplexBufferPhConflict = 12,
    ConservedCladeDivergenceInfo = 13,
    ConservedColumnViolation = 14,
    CropDisruptsOligomerInterface = 15,
    CropExcisesFunctionalMotif = 16,
    CysteineRedoxRisk = 17,
    CytosolicExpressionSolubilityLow = 18,
    CytosolicExpressionSolubilityModerate = 19,
    DisulfideInCytosolic = 20,
    DmsEpistasisNoActivePairs = 21,
    DmsWindowUnaligned = 22,
    DnaSynthesisHazardUnresolved = 23,
    DuplicateChainHeader = 24,
    EmptySequence = 25,
    EndogenousProteaseCleavageSite = 26,
    EvolutionaryFitnessDestabilizing = 27,
    ExposedFreeCysteine3d = 28,
    FastaColonSeparatorIgnored = 29,
    FeSClusterO2LabileWarn = 30,
    HostExpressionIncompatibility = 31,
    HydrophobicSurfacePatch3d = 32,
    InternalStopCodon = 33,
    InterDomainLinkerLiability = 34,
    InvalidSequenceInput = 35,
    IsoelectricCrashPh74 = 36,
    LongDisorderedSegment = 37,
    LowComplexityHomopolymer = 38,
    MisorderedTagBeforeSignalPeptide = 39,
    MissingInitiatorMet = 40,
    MissingSignalPeptideInSecreted = 41,
    MultidomainComposite3dProjection = 42,
    MultimerCompartmentConflict = 43,
    MultimerZeroPairedSpecies = 44,
    NeoNtermPyroglutamate = 45,
    NonIupacCharactersStripped = 46,
    NoTmInMembraneIntent = 47,
    NucleotideLikeSequence = 48,
    NDegronHalfLifeRisk = 49,
    OddCysteineCountSecreted = 50,
    OmpBetaBarrelInCytosolic = 51,
    OmpBetaBarrelInSecreted = 52,
    OrganelleTargetingSignalDetected = 53,
    OrphanUnverifiedNovelFold = 54,
    ParalogousSubunitCompetition = 55,
    ParentHomologyMismatch = 56,
    PdbAlreadySolved = 57,
    PdbHomologTemplateAvailable = 58,
    PdbNativeHomooligomerInfo = 59,
    PolyGlnAmyloidRisk = 60,
    PositiveGravyHydrophobic = 61,
    ProssRescueNoneNeeded = 62,
    PutativeConservedDisulfideLowres = 63,
    PyrrolysineUagRecodingRisk = 64,
    SecretedNGlycosylation = 65,
    SelenocysteineUgaStopRisk = 66,
    SignalPeptideInCytosolic = 67,
    SolubleCoreCropAvailable = 68,
    SolubleOrthologRescueAvailable = 69,
    StabilityFunctionTradeoff = 70,
    TerminalBoundaryCap = 71,
    TmAnchorInSecreted = 72,
    TmInCytosolic = 73,
    TooShortPeptide = 74,
    TruncatedGlobularDomain = 75,
    UltraconservedViolation = 76,
    UnauditedUnalignedSegment = 77,
    WhereFilterEmpty = 78,
}

impl AuditIssueCode {
    /// Complete ordered table of every [`AuditIssueCode`] variant aligned 1-to-1 with its
    /// `#[repr(u8)]` discriminant and [`Self::WIRE_NAMES`].
    pub const ALL: [Self; 79] = [
        Self::AlignmentGapsStripped,
        Self::AmbiguousResidueDetected,
        Self::AmbiguousResidueSequence,
        Self::AuditInputTruncatedWarn,
        Self::BareAffinityTagCassette,
        Self::BatchHeterogeneousFamiliesWarn,
        Self::BlockedProteaseCleavageSite,
        Self::ClusterHomologyMismatch,
        Self::CofactorBufferStabilityHint,
        Self::CofactorSmallMoleculeLigandNote,
        Self::CofactorSubstrateNote,
        Self::CofactorSupplementationHint,
        Self::ComplexBufferPhConflict,
        Self::ConservedCladeDivergenceInfo,
        Self::ConservedColumnViolation,
        Self::CropDisruptsOligomerInterface,
        Self::CropExcisesFunctionalMotif,
        Self::CysteineRedoxRisk,
        Self::CytosolicExpressionSolubilityLow,
        Self::CytosolicExpressionSolubilityModerate,
        Self::DisulfideInCytosolic,
        Self::DmsEpistasisNoActivePairs,
        Self::DmsWindowUnaligned,
        Self::DnaSynthesisHazardUnresolved,
        Self::DuplicateChainHeader,
        Self::EmptySequence,
        Self::EndogenousProteaseCleavageSite,
        Self::EvolutionaryFitnessDestabilizing,
        Self::ExposedFreeCysteine3d,
        Self::FastaColonSeparatorIgnored,
        Self::FeSClusterO2LabileWarn,
        Self::HostExpressionIncompatibility,
        Self::HydrophobicSurfacePatch3d,
        Self::InternalStopCodon,
        Self::InterDomainLinkerLiability,
        Self::InvalidSequenceInput,
        Self::IsoelectricCrashPh74,
        Self::LongDisorderedSegment,
        Self::LowComplexityHomopolymer,
        Self::MisorderedTagBeforeSignalPeptide,
        Self::MissingInitiatorMet,
        Self::MissingSignalPeptideInSecreted,
        Self::MultidomainComposite3dProjection,
        Self::MultimerCompartmentConflict,
        Self::MultimerZeroPairedSpecies,
        Self::NeoNtermPyroglutamate,
        Self::NonIupacCharactersStripped,
        Self::NoTmInMembraneIntent,
        Self::NucleotideLikeSequence,
        Self::NDegronHalfLifeRisk,
        Self::OddCysteineCountSecreted,
        Self::OmpBetaBarrelInCytosolic,
        Self::OmpBetaBarrelInSecreted,
        Self::OrganelleTargetingSignalDetected,
        Self::OrphanUnverifiedNovelFold,
        Self::ParalogousSubunitCompetition,
        Self::ParentHomologyMismatch,
        Self::PdbAlreadySolved,
        Self::PdbHomologTemplateAvailable,
        Self::PdbNativeHomooligomerInfo,
        Self::PolyGlnAmyloidRisk,
        Self::PositiveGravyHydrophobic,
        Self::ProssRescueNoneNeeded,
        Self::PutativeConservedDisulfideLowres,
        Self::PyrrolysineUagRecodingRisk,
        Self::SecretedNGlycosylation,
        Self::SelenocysteineUgaStopRisk,
        Self::SignalPeptideInCytosolic,
        Self::SolubleCoreCropAvailable,
        Self::SolubleOrthologRescueAvailable,
        Self::StabilityFunctionTradeoff,
        Self::TerminalBoundaryCap,
        Self::TmAnchorInSecreted,
        Self::TmInCytosolic,
        Self::TooShortPeptide,
        Self::TruncatedGlobularDomain,
        Self::UltraconservedViolation,
        Self::UnauditedUnalignedSegment,
        Self::WhereFilterEmpty,
    ];

    /// Strictly sorted canonical wire JSON `code` strings indexed by `AuditIssueCode as usize`.
    pub const WIRE_NAMES: [&'static str; 79] = [
        "ALIGNMENT_GAPS_STRIPPED",
        "AMBIGUOUS_RESIDUE_DETECTED",
        "AMBIGUOUS_RESIDUE_SEQUENCE",
        "AUDIT_INPUT_TRUNCATED_WARN",
        "BARE_AFFINITY_TAG_CASSETTE",
        "BATCH_HETEROGENEOUS_FAMILIES_WARN",
        "BLOCKED_PROTEASE_CLEAVAGE_SITE",
        "CLUSTER_HOMOLOGY_MISMATCH",
        "COFACTOR_BUFFER_STABILITY_HINT",
        "COFACTOR_SMALL_MOLECULE_LIGAND_NOTE",
        "COFACTOR_SUBSTRATE_NOTE",
        "COFACTOR_SUPPLEMENTATION_HINT",
        "COMPLEX_BUFFER_PH_CONFLICT",
        "CONSERVED_CLADE_DIVERGENCE_INFO",
        "CONSERVED_COLUMN_VIOLATION",
        "CROP_DISRUPTS_OLIGOMER_INTERFACE",
        "CROP_EXCISES_FUNCTIONAL_MOTIF",
        "CYSTEINE_REDOX_RISK",
        "CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW",
        "CYTOSOLIC_EXPRESSION_SOLUBILITY_MODERATE",
        "DISULFIDE_IN_CYTOSOLIC",
        "DMS_EPISTASIS_NO_ACTIVE_PAIRS",
        "DMS_WINDOW_UNALIGNED",
        "DNA_SYNTHESIS_HAZARD_UNRESOLVED",
        "DUPLICATE_CHAIN_HEADER",
        "EMPTY_SEQUENCE",
        "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE",
        "EVOLUTIONARY_FITNESS_DESTABILIZING",
        "EXPOSED_FREE_CYSTEINE_3D",
        "FASTA_COLON_SEPARATOR_IGNORED",
        "FE_S_CLUSTER_O2_LABILE_WARN",
        "HOST_EXPRESSION_INCOMPATIBILITY",
        "HYDROPHOBIC_SURFACE_PATCH_3D",
        "INTERNAL_STOP_CODON",
        "INTER_DOMAIN_LINKER_LIABILITY",
        "INVALID_SEQUENCE_INPUT",
        "ISOELECTRIC_CRASH_PH74",
        "LONG_DISORDERED_SEGMENT",
        "LOW_COMPLEXITY_HOMOPOLYMER",
        "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE",
        "MISSING_INITIATOR_MET",
        "MISSING_SIGNAL_PEPTIDE_IN_SECRETED",
        "MULTIDOMAIN_COMPOSITE_3D_PROJECTION",
        "MULTIMER_COMPARTMENT_CONFLICT",
        "MULTIMER_ZERO_PAIRED_SPECIES",
        "NEO_NTERM_PYROGLUTAMATE",
        "NON_IUPAC_CHARACTERS_STRIPPED",
        "NO_TM_IN_MEMBRANE_INTENT",
        "NUCLEOTIDE_LIKE_SEQUENCE",
        "N_DEGRON_HALF_LIFE_RISK",
        "ODD_CYSTEINE_COUNT_SECRETED",
        "OMP_BETA_BARREL_IN_CYTOSOLIC",
        "OMP_BETA_BARREL_IN_SECRETED",
        "ORGANELLE_TARGETING_SIGNAL_DETECTED",
        "ORPHAN_UNVERIFIED_NOVEL_FOLD",
        "PARALOGOUS_SUBUNIT_COMPETITION",
        "PARENT_HOMOLOGY_MISMATCH",
        "PDB_ALREADY_SOLVED",
        "PDB_HOMOLOG_TEMPLATE_AVAILABLE",
        "PDB_NATIVE_HOMOOLIGOMER_INFO",
        "POLY_GLN_AMYLOID_RISK",
        "POSITIVE_GRAVY_HYDROPHOBIC",
        "PROSS_RESCUE_NONE_NEEDED",
        "PUTATIVE_CONSERVED_DISULFIDE_LOWRES",
        "PYRROLYSINE_UAG_RECODING_RISK",
        "SECRETED_N_GLYCOSYLATION",
        "SELENOCYSTEINE_UGA_STOP_RISK",
        "SIGNAL_PEPTIDE_IN_CYTOSOLIC",
        "SOLUBLE_CORE_CROP_AVAILABLE",
        "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE",
        "STABILITY_FUNCTION_TRADEOFF",
        "TERMINAL_BOUNDARY_CAP",
        "TM_ANCHOR_IN_SECRETED",
        "TM_IN_CYTOSOLIC",
        "TOO_SHORT_PEPTIDE",
        "TRUNCATED_GLOBULAR_DOMAIN",
        "ULTRACONSERVED_VIOLATION",
        "UNAUDITED_UNALIGNED_SEGMENT",
        "WHERE_FILTER_EMPTY",
    ];

    /// Exhaustive compile-time classification (no `_` wildcard) declaring whether this code is
    /// re-evaluated on `SliceKind::CroppedCore` (`PostCropEvalScope::ReEvaluatedOnCrop`) or is a
    /// raw/input/complex-only invariant (`PostCropEvalScope::RawOnlyInvariant`, `INV-T1-10`).
    #[inline]
    #[must_use]
    pub const fn post_crop_scope(self) -> PostCropEvalScope {
        match self {
            Self::BareAffinityTagCassette
            | Self::BlockedProteaseCleavageSite
            | Self::ClusterHomologyMismatch
            | Self::ComplexBufferPhConflict
            | Self::ConservedCladeDivergenceInfo
            | Self::ConservedColumnViolation
            | Self::CysteineRedoxRisk
            | Self::CytosolicExpressionSolubilityLow
            | Self::CytosolicExpressionSolubilityModerate
            | Self::DisulfideInCytosolic
            | Self::EndogenousProteaseCleavageSite
            | Self::EvolutionaryFitnessDestabilizing
            | Self::ExposedFreeCysteine3d
            | Self::HostExpressionIncompatibility
            | Self::HydrophobicSurfacePatch3d
            | Self::InterDomainLinkerLiability
            | Self::IsoelectricCrashPh74
            | Self::LongDisorderedSegment
            | Self::LowComplexityHomopolymer
            | Self::MisorderedTagBeforeSignalPeptide
            | Self::MissingInitiatorMet
            | Self::MissingSignalPeptideInSecreted
            | Self::MultidomainComposite3dProjection
            | Self::NeoNtermPyroglutamate
            | Self::NoTmInMembraneIntent
            | Self::NDegronHalfLifeRisk
            | Self::OddCysteineCountSecreted
            | Self::OmpBetaBarrelInCytosolic
            | Self::OmpBetaBarrelInSecreted
            | Self::OrganelleTargetingSignalDetected
            | Self::OrphanUnverifiedNovelFold
            | Self::ParentHomologyMismatch
            | Self::PolyGlnAmyloidRisk
            | Self::PositiveGravyHydrophobic
            | Self::ProssRescueNoneNeeded
            | Self::PutativeConservedDisulfideLowres
            | Self::PyrrolysineUagRecodingRisk
            | Self::SecretedNGlycosylation
            | Self::SelenocysteineUgaStopRisk
            | Self::SignalPeptideInCytosolic
            | Self::SolubleOrthologRescueAvailable
            | Self::StabilityFunctionTradeoff
            | Self::TmAnchorInSecreted
            | Self::TmInCytosolic
            | Self::TooShortPeptide
            | Self::TruncatedGlobularDomain
            | Self::UltraconservedViolation
            | Self::UnauditedUnalignedSegment => PostCropEvalScope::ReEvaluatedOnCrop,
            Self::AlignmentGapsStripped
            | Self::AmbiguousResidueDetected
            | Self::AmbiguousResidueSequence
            | Self::AuditInputTruncatedWarn
            | Self::BatchHeterogeneousFamiliesWarn
            | Self::CofactorBufferStabilityHint
            | Self::CofactorSmallMoleculeLigandNote
            | Self::CofactorSubstrateNote
            | Self::CofactorSupplementationHint
            | Self::CropDisruptsOligomerInterface
            | Self::CropExcisesFunctionalMotif
            | Self::DmsEpistasisNoActivePairs
            | Self::DmsWindowUnaligned
            | Self::DnaSynthesisHazardUnresolved
            | Self::DuplicateChainHeader
            | Self::EmptySequence
            | Self::FastaColonSeparatorIgnored
            | Self::FeSClusterO2LabileWarn
            | Self::InternalStopCodon
            | Self::InvalidSequenceInput
            | Self::MultimerCompartmentConflict
            | Self::MultimerZeroPairedSpecies
            | Self::NonIupacCharactersStripped
            | Self::NucleotideLikeSequence
            | Self::ParalogousSubunitCompetition
            | Self::PdbAlreadySolved
            | Self::PdbHomologTemplateAvailable
            | Self::PdbNativeHomooligomerInfo
            | Self::SolubleCoreCropAvailable
            | Self::TerminalBoundaryCap
            | Self::WhereFilterEmpty => PostCropEvalScope::RawOnlyInvariant,
        }
    }
}

impl_closed_code_enum!(
    AuditIssueCode,
    "AuditIssueCode",
    "pvault_audit::AuditIssueCode",
    "a canonical SCREAMING_SNAKE_CASE AuditIssueCode token"
);

/// Closed 1-byte registry of positive-precondition passing check codes emitted in
/// [`crate::dto::AuditChecksSummaryDto::passed`] and [`crate::dto::ChainPassedChecksDto::codes`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuditPassCode {
    BufferSolubilityPh74Pass = 0,
    CladeConservationPass = 1,
    CleavableTagDetected = 2,
    ComplexBufferPhPass = 3,
    Cysteine1dCountPass = 4,
    CytosolicExpressionSolubilityPass = 5,
    CytosolicSolubleTopologyPass = 6,
    GlobularOrderAndHydropathyPass = 7,
    InterDomainLinkerPass = 8,
    NTermHalfLifePass = 9,
    OmpBetaBarrelTopologyConfirmed = 10,
    PdbNovelTargetPass = 11,
    ProssSerpRescueNoneNeeded = 12,
    RetainedAffinityTagDetected = 13,
    SecretedEctodomainTopologyPass = 14,
    SecretedNglycPass = 15,
    SignalPeptideDetected = 16,
    Surface3dAndCysPass = 17,
    TerminalBoundaryCapPass = 18,
    TmTopologyConfirmed = 19,
}

impl AuditPassCode {
    /// Complete ordered table of every [`AuditPassCode`] variant aligned 1-to-1 with its
    /// `#[repr(u8)]` discriminant and [`Self::WIRE_NAMES`].
    pub const ALL: [Self; 20] = [
        Self::BufferSolubilityPh74Pass,
        Self::CladeConservationPass,
        Self::CleavableTagDetected,
        Self::ComplexBufferPhPass,
        Self::Cysteine1dCountPass,
        Self::CytosolicExpressionSolubilityPass,
        Self::CytosolicSolubleTopologyPass,
        Self::GlobularOrderAndHydropathyPass,
        Self::InterDomainLinkerPass,
        Self::NTermHalfLifePass,
        Self::OmpBetaBarrelTopologyConfirmed,
        Self::PdbNovelTargetPass,
        Self::ProssSerpRescueNoneNeeded,
        Self::RetainedAffinityTagDetected,
        Self::SecretedEctodomainTopologyPass,
        Self::SecretedNglycPass,
        Self::SignalPeptideDetected,
        Self::Surface3dAndCysPass,
        Self::TerminalBoundaryCapPass,
        Self::TmTopologyConfirmed,
    ];

    /// Strictly sorted canonical wire JSON `code` strings indexed by `AuditPassCode as usize`.
    pub const WIRE_NAMES: [&'static str; 20] = [
        "BUFFER_SOLUBILITY_PH74_PASS",
        "CLADE_CONSERVATION_PASS",
        "CLEAVABLE_TAG_DETECTED",
        "COMPLEX_BUFFER_PH_PASS",
        "CYSTEINE_1D_COUNT_PASS",
        "CYTOSOLIC_EXPRESSION_SOLUBILITY_PASS",
        "CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS",
        "GLOBULAR_ORDER_AND_HYDROPATHY_PASS",
        "INTER_DOMAIN_LINKER_PASS",
        "N_TERM_HALF_LIFE_PASS",
        "OMP_BETA_BARREL_TOPOLOGY_CONFIRMED",
        "PDB_NOVEL_TARGET_PASS",
        "PROSS_SERP_RESCUE_NONE_NEEDED",
        "RETAINED_AFFINITY_TAG_DETECTED",
        "SECRETED_ECTODOMAIN_TOPOLOGY_PASS",
        "SECRETED_NGLYC_PASS",
        "SIGNAL_PEPTIDE_DETECTED",
        "SURFACE_3D_AND_CYS_PASS",
        "TERMINAL_BOUNDARY_CAP_PASS",
        "TM_TOPOLOGY_CONFIRMED",
    ];

    /// Returns `true` for presence-only `Pass` codes that emit no replacement row when cropping
    /// excises the terminal tag cassette or N-terminal signal peptide (`INV-W1C-2`).
    #[inline]
    #[must_use]
    pub const fn is_presence_only_pass(self) -> bool {
        matches!(
            self,
            Self::CleavableTagDetected
                | Self::RetainedAffinityTagDetected
                | Self::SignalPeptideDetected
        )
    }
}

impl_closed_code_enum!(
    AuditPassCode,
    "AuditPassCode",
    "pvault_audit::AuditPassCode",
    "a canonical SCREAMING_SNAKE_CASE AuditPassCode token"
);

/// Closed 1-byte registry of skipped-check abstention codes emitted in
/// [`crate::dto::SkippedCheckDto::code`] (every variant ends in `*_SKIPPED`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuditSkippedCode {
    BatchRankingSkipped = 0,
    CladeConservationSkipped = 1,
    CofactorCheckSkipped = 2,
    CytosolicExpressionSolubilitySkipped = 3,
    DmsSkipped = 4,
    EpistasisFitnessSkipped = 5,
    HomomerCoevolutionSkipped = 6,
    InterDomainLinkerSkipped = 7,
    MultimerPairingSkipped = 8,
    NDegronSkipped = 9,
    OrganelleTargetingCheckSkipped = 10,
    ParentMutationsOutsideScoredDomainSkipped = 11,
    PdbNoveltySkipped = 12,
    ProssRescueSkipped = 13,
    SecretedNglycSkipped = 14,
    SerpRescueSkipped = 15,
    ShortPeptideHomologySkipped = 16,
    SolubleCoreCropSkipped = 17,
    Surface3dSkipped = 18,
    TerminalBoundaryCapSkipped = 19,
}

impl AuditSkippedCode {
    /// Complete ordered table of every [`AuditSkippedCode`] variant aligned 1-to-1 with its
    /// `#[repr(u8)]` discriminant and [`Self::WIRE_NAMES`].
    pub const ALL: [Self; 20] = [
        Self::BatchRankingSkipped,
        Self::CladeConservationSkipped,
        Self::CofactorCheckSkipped,
        Self::CytosolicExpressionSolubilitySkipped,
        Self::DmsSkipped,
        Self::EpistasisFitnessSkipped,
        Self::HomomerCoevolutionSkipped,
        Self::InterDomainLinkerSkipped,
        Self::MultimerPairingSkipped,
        Self::NDegronSkipped,
        Self::OrganelleTargetingCheckSkipped,
        Self::ParentMutationsOutsideScoredDomainSkipped,
        Self::PdbNoveltySkipped,
        Self::ProssRescueSkipped,
        Self::SecretedNglycSkipped,
        Self::SerpRescueSkipped,
        Self::ShortPeptideHomologySkipped,
        Self::SolubleCoreCropSkipped,
        Self::Surface3dSkipped,
        Self::TerminalBoundaryCapSkipped,
    ];

    /// Strictly sorted canonical wire JSON `code` strings indexed by `AuditSkippedCode as usize`.
    pub const WIRE_NAMES: [&'static str; 20] = [
        "BATCH_RANKING_SKIPPED",
        "CLADE_CONSERVATION_SKIPPED",
        "COFACTOR_CHECK_SKIPPED",
        "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED",
        "DMS_SKIPPED",
        "EPISTASIS_FITNESS_SKIPPED",
        "HOMOMER_COEVOLUTION_SKIPPED",
        "INTER_DOMAIN_LINKER_SKIPPED",
        "MULTIMER_PAIRING_SKIPPED",
        "N_DEGRON_SKIPPED",
        "ORGANELLE_TARGETING_CHECK_SKIPPED",
        "PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN_SKIPPED",
        "PDB_NOVELTY_SKIPPED",
        "PROSS_RESCUE_SKIPPED",
        "SECRETED_NGLYC_SKIPPED",
        "SERP_RESCUE_SKIPPED",
        "SHORT_PEPTIDE_HOMOLOGY_SKIPPED",
        "SOLUBLE_CORE_CROP_SKIPPED",
        "SURFACE_3D_SKIPPED",
        "TERMINAL_BOUNDARY_CAP_SKIPPED",
    ];
}

impl_closed_code_enum!(
    AuditSkippedCode,
    "AuditSkippedCode",
    "pvault_audit::AuditSkippedCode",
    "a canonical SCREAMING_SNAKE_CASE AuditSkippedCode token"
);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn code_registries_are_sorted_disjoint_and_roundtrip() {
        assert!(AuditIssueCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
        assert!(AuditPassCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
        assert!(AuditSkippedCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));

        let mut seen = HashSet::new();
        for code in AuditIssueCode::ALL {
            assert_eq!(AuditIssueCode::from_str_token(code.as_str()), Some(code));
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
        for code in AuditPassCode::ALL {
            assert_eq!(AuditPassCode::from_str_token(code.as_str()), Some(code));
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
        for code in AuditSkippedCode::ALL {
            assert_eq!(AuditSkippedCode::from_str_token(code.as_str()), Some(code));
            assert!(
                code.as_str().ends_with("_SKIPPED"),
                "skipped code {} must end in _SKIPPED",
                code.as_str()
            );
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
    }
}
