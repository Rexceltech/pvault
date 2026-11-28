//! Closed Compile-Time Diagnostic Code Registry (`pvault_audit::diagnostics::codes`).
//!
//! Replaces raw `&str` diagnostic codes across `pvault-audit`, MCP, CLI, REST/Web, and Python SDK
//! with a single 1-byte `#[repr(u8)]` closed enum (`INV-W3-1`, `INV-SEAM-1`) preserving exact wire
//! JSON `code` strings while eliminating dangling cross-references and string-matched post-crop
//! deduplication.
//!
//! Variants and [`AuditDiagnosticCode::WIRE_NAMES`] are ordered in exact lexicographical ASCII
//! byte order so `as_str` is an $O(1)$ table lookup and `from_str_token` is an $O(\log N)$ binary
//! search with zero heap allocations.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Closed 1-byte registry covering every diagnostic code emitted in `pvault-audit`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuditDiagnosticCode {
    AlignmentGapsStripped = 0,
    AmbiguousResidueDetected = 1,
    AmbiguousResidueSequence = 2,
    AuditInputTruncatedWarn = 3,
    BatchHeterogeneousFamiliesWarn = 4,
    BatchRankingSkipped = 5,
    BlockedProteaseCleavageSite = 6,
    BufferSolubilityPh74Pass = 7,
    CladeConservationPass = 8,
    CladeConservationSkipped = 9,
    CleavableTagDetected = 10,
    CofactorBufferStabilityHint = 11,
    CofactorCheckSkipped = 12,
    CofactorSmallMoleculeLigandNote = 13,
    CofactorSubstrateNote = 14,
    CofactorSupplementationHint = 15,
    ComplexBufferPhConflict = 16,
    ComplexBufferPhNarrowWindow = 17,
    ComplexBufferPhPass = 18,
    ConservedCladeDivergenceInfo = 19,
    ConservedColumnViolation = 20,
    CropDisruptsOligomerInterface = 21,
    CropExcisesFunctionalMotif = 22,
    Cysteine1dCountPass = 23,
    CysteineRedoxRisk = 24,
    CytosolicExpressionSolubilityLow = 25,
    CytosolicExpressionSolubilityModerate = 26,
    CytosolicExpressionSolubilityPass = 27,
    CytosolicExpressionSolubilitySkipped = 28,
    CytosolicSolubleTopologyPass = 29,
    DisulfideInCytosolic = 30,
    DmsEpistasisNoActivePairs = 31,
    DmsSkipped = 32,
    DmsWindowUnaligned = 33,
    DnaSynthesisHazardUnresolved = 34,
    DuplicateChainHeader = 35,
    EmptySequence = 36,
    EndogenousProteaseCleavageSite = 37,
    EpistasisFitnessSkipped = 38,
    EvolutionaryFitnessDestabilizing = 39,
    ExposedFreeCysteine3d = 40,
    FastaColonSeparatorIgnored = 41,
    FeSClusterO2LabileWarn = 42,
    GlobularOrderAndHydropathyPass = 43,
    HomomerCoevolutionSkipped = 44,
    InternalStopCodon = 45,
    InterDomainLinkerLiability = 46,
    InterDomainLinkerPass = 47,
    InterDomainLinkerSkipped = 48,
    InvalidSequenceInput = 49,
    IsoelectricCrashPh74 = 50,
    LongDisorderedSegment = 51,
    LowComplexityHomopolymer = 52,
    LowNetChargePh74 = 53,
    MisorderedTagBeforeSignalPeptide = 54,
    MissingInitiatorMet = 55,
    MissingSignalPeptideInSecreted = 56,
    MultidomainComposite3dProjection = 57,
    MultimerCompartmentConflict = 58,
    MultimerPairingSkipped = 59,
    MultimerSpeciesPairing = 60,
    MultimerZeroPairedSpecies = 61,
    NeoNtermPyroglutamate = 62,
    NonIupacCharactersStripped = 63,
    NoTmInMembraneIntent = 64,
    NucleotideLikeSequence = 65,
    NDegronHalfLifeRisk = 66,
    NDegronSkipped = 67,
    NTermHalfLifePass = 68,
    OddCysteineCountSecreted = 69,
    OmpBetaBarrelInCytosolic = 70,
    OmpBetaBarrelInSecreted = 71,
    OmpBetaBarrelTopologyConfirmed = 72,
    OrganelleTargetingSignalDetected = 73,
    ParalogousSubunitCompetition = 74,
    ParentMutationsOutsideScoredDomain = 75,
    PdbAlreadySolved = 76,
    PdbHomologTemplateAvailable = 77,
    PdbNativeHomooligomerInfo = 78,
    PdbNoveltySkipped = 79,
    PdbNovelTargetPass = 80,
    PolyGlnAmyloidRisk = 81,
    PositiveGravyHydrophobic = 82,
    ProssRescueNoneNeeded = 83,
    ProssRescueSkipped = 84,
    ProssSerpRescueNoneNeeded = 85,
    PutativeConservedDisulfideLowres = 86,
    PyrrolysineUagRecodingRisk = 87,
    RetainedAffinityTagDetected = 88,
    SecretedEctodomainTopologyPass = 89,
    SecretedNglycPass = 90,
    SecretedNglycSkipped = 91,
    SecretedNglycStericallyFiltered = 92,
    SecretedNGlycosylation = 93,
    SelenocysteineUgaStopRisk = 94,
    SerpRescueSkipped = 95,
    ShortPeptideHomologySkipped = 96,
    SignalPeptideDetected = 97,
    SignalPeptideInCytosolic = 98,
    SolubleCoreCropAvailable = 99,
    SolubleCoreCropSkipped = 100,
    SolubleOrthologRescueAvailable = 101,
    StabilityFunctionTradeoff = 102,
    Surface3dAndCysPass = 103,
    Surface3dSkipped = 104,
    TerminalBoundaryCap = 105,
    TerminalBoundaryCapPass = 106,
    TerminalBoundaryCapSkipped = 107,
    TmAnchorInSecreted = 108,
    TmInCytosolic = 109,
    TmTopologyConfirmed = 110,
    TooShortPeptide = 111,
    TruncatedGlobularDomain = 112,
    UltraconservedViolation = 113,
    UnauditedUnalignedSegment = 114,
    WhereFilterEmpty = 115,
}

const _: () = assert!(core::mem::size_of::<AuditDiagnosticCode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditDiagnosticCode>>() == 1);

impl AuditDiagnosticCode {
    /// Complete ordered table of every [`AuditDiagnosticCode`] variant aligned 1-to-1 with its
    /// `#[repr(u8)]` discriminant and [`Self::WIRE_NAMES`].
    pub const ALL: [Self; 116] = [
        Self::AlignmentGapsStripped,
        Self::AmbiguousResidueDetected,
        Self::AmbiguousResidueSequence,
        Self::AuditInputTruncatedWarn,
        Self::BatchHeterogeneousFamiliesWarn,
        Self::BatchRankingSkipped,
        Self::BlockedProteaseCleavageSite,
        Self::BufferSolubilityPh74Pass,
        Self::CladeConservationPass,
        Self::CladeConservationSkipped,
        Self::CleavableTagDetected,
        Self::CofactorBufferStabilityHint,
        Self::CofactorCheckSkipped,
        Self::CofactorSmallMoleculeLigandNote,
        Self::CofactorSubstrateNote,
        Self::CofactorSupplementationHint,
        Self::ComplexBufferPhConflict,
        Self::ComplexBufferPhNarrowWindow,
        Self::ComplexBufferPhPass,
        Self::ConservedCladeDivergenceInfo,
        Self::ConservedColumnViolation,
        Self::CropDisruptsOligomerInterface,
        Self::CropExcisesFunctionalMotif,
        Self::Cysteine1dCountPass,
        Self::CysteineRedoxRisk,
        Self::CytosolicExpressionSolubilityLow,
        Self::CytosolicExpressionSolubilityModerate,
        Self::CytosolicExpressionSolubilityPass,
        Self::CytosolicExpressionSolubilitySkipped,
        Self::CytosolicSolubleTopologyPass,
        Self::DisulfideInCytosolic,
        Self::DmsEpistasisNoActivePairs,
        Self::DmsSkipped,
        Self::DmsWindowUnaligned,
        Self::DnaSynthesisHazardUnresolved,
        Self::DuplicateChainHeader,
        Self::EmptySequence,
        Self::EndogenousProteaseCleavageSite,
        Self::EpistasisFitnessSkipped,
        Self::EvolutionaryFitnessDestabilizing,
        Self::ExposedFreeCysteine3d,
        Self::FastaColonSeparatorIgnored,
        Self::FeSClusterO2LabileWarn,
        Self::GlobularOrderAndHydropathyPass,
        Self::HomomerCoevolutionSkipped,
        Self::InternalStopCodon,
        Self::InterDomainLinkerLiability,
        Self::InterDomainLinkerPass,
        Self::InterDomainLinkerSkipped,
        Self::InvalidSequenceInput,
        Self::IsoelectricCrashPh74,
        Self::LongDisorderedSegment,
        Self::LowComplexityHomopolymer,
        Self::LowNetChargePh74,
        Self::MisorderedTagBeforeSignalPeptide,
        Self::MissingInitiatorMet,
        Self::MissingSignalPeptideInSecreted,
        Self::MultidomainComposite3dProjection,
        Self::MultimerCompartmentConflict,
        Self::MultimerPairingSkipped,
        Self::MultimerSpeciesPairing,
        Self::MultimerZeroPairedSpecies,
        Self::NeoNtermPyroglutamate,
        Self::NonIupacCharactersStripped,
        Self::NoTmInMembraneIntent,
        Self::NucleotideLikeSequence,
        Self::NDegronHalfLifeRisk,
        Self::NDegronSkipped,
        Self::NTermHalfLifePass,
        Self::OddCysteineCountSecreted,
        Self::OmpBetaBarrelInCytosolic,
        Self::OmpBetaBarrelInSecreted,
        Self::OmpBetaBarrelTopologyConfirmed,
        Self::OrganelleTargetingSignalDetected,
        Self::ParalogousSubunitCompetition,
        Self::ParentMutationsOutsideScoredDomain,
        Self::PdbAlreadySolved,
        Self::PdbHomologTemplateAvailable,
        Self::PdbNativeHomooligomerInfo,
        Self::PdbNoveltySkipped,
        Self::PdbNovelTargetPass,
        Self::PolyGlnAmyloidRisk,
        Self::PositiveGravyHydrophobic,
        Self::ProssRescueNoneNeeded,
        Self::ProssRescueSkipped,
        Self::ProssSerpRescueNoneNeeded,
        Self::PutativeConservedDisulfideLowres,
        Self::PyrrolysineUagRecodingRisk,
        Self::RetainedAffinityTagDetected,
        Self::SecretedEctodomainTopologyPass,
        Self::SecretedNglycPass,
        Self::SecretedNglycSkipped,
        Self::SecretedNglycStericallyFiltered,
        Self::SecretedNGlycosylation,
        Self::SelenocysteineUgaStopRisk,
        Self::SerpRescueSkipped,
        Self::ShortPeptideHomologySkipped,
        Self::SignalPeptideDetected,
        Self::SignalPeptideInCytosolic,
        Self::SolubleCoreCropAvailable,
        Self::SolubleCoreCropSkipped,
        Self::SolubleOrthologRescueAvailable,
        Self::StabilityFunctionTradeoff,
        Self::Surface3dAndCysPass,
        Self::Surface3dSkipped,
        Self::TerminalBoundaryCap,
        Self::TerminalBoundaryCapPass,
        Self::TerminalBoundaryCapSkipped,
        Self::TmAnchorInSecreted,
        Self::TmInCytosolic,
        Self::TmTopologyConfirmed,
        Self::TooShortPeptide,
        Self::TruncatedGlobularDomain,
        Self::UltraconservedViolation,
        Self::UnauditedUnalignedSegment,
        Self::WhereFilterEmpty,
    ];

    /// Strictly sorted canonical wire JSON `code` strings indexed by `AuditDiagnosticCode as usize`.
    pub const WIRE_NAMES: [&'static str; 116] = [
        "ALIGNMENT_GAPS_STRIPPED",
        "AMBIGUOUS_RESIDUE_DETECTED",
        "AMBIGUOUS_RESIDUE_SEQUENCE",
        "AUDIT_INPUT_TRUNCATED_WARN",
        "BATCH_HETEROGENEOUS_FAMILIES_WARN",
        "BATCH_RANKING_SKIPPED",
        "BLOCKED_PROTEASE_CLEAVAGE_SITE",
        "BUFFER_SOLUBILITY_PH74_PASS",
        "CLADE_CONSERVATION_PASS",
        "CLADE_CONSERVATION_SKIPPED",
        "CLEAVABLE_TAG_DETECTED",
        "COFACTOR_BUFFER_STABILITY_HINT",
        "COFACTOR_CHECK_SKIPPED",
        "COFACTOR_SMALL_MOLECULE_LIGAND_NOTE",
        "COFACTOR_SUBSTRATE_NOTE",
        "COFACTOR_SUPPLEMENTATION_HINT",
        "COMPLEX_BUFFER_PH_CONFLICT",
        "COMPLEX_BUFFER_PH_NARROW_WINDOW",
        "COMPLEX_BUFFER_PH_PASS",
        "CONSERVED_CLADE_DIVERGENCE_INFO",
        "CONSERVED_COLUMN_VIOLATION",
        "CROP_DISRUPTS_OLIGOMER_INTERFACE",
        "CROP_EXCISES_FUNCTIONAL_MOTIF",
        "CYSTEINE_1D_COUNT_PASS",
        "CYSTEINE_REDOX_RISK",
        "CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW",
        "CYTOSOLIC_EXPRESSION_SOLUBILITY_MODERATE",
        "CYTOSOLIC_EXPRESSION_SOLUBILITY_PASS",
        "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED",
        "CYTOSOLIC_SOLUBLE_TOPOLOGY_PASS",
        "DISULFIDE_IN_CYTOSOLIC",
        "DMS_EPISTASIS_NO_ACTIVE_PAIRS",
        "DMS_SKIPPED",
        "DMS_WINDOW_UNALIGNED",
        "DNA_SYNTHESIS_HAZARD_UNRESOLVED",
        "DUPLICATE_CHAIN_HEADER",
        "EMPTY_SEQUENCE",
        "ENDOGENOUS_PROTEASE_CLEAVAGE_SITE",
        "EPISTASIS_FITNESS_SKIPPED",
        "EVOLUTIONARY_FITNESS_DESTABILIZING",
        "EXPOSED_FREE_CYSTEINE_3D",
        "FASTA_COLON_SEPARATOR_IGNORED",
        "FE_S_CLUSTER_O2_LABILE_WARN",
        "GLOBULAR_ORDER_AND_HYDROPATHY_PASS",
        "HOMOMER_COEVOLUTION_SKIPPED",
        "INTERNAL_STOP_CODON",
        "INTER_DOMAIN_LINKER_LIABILITY",
        "INTER_DOMAIN_LINKER_PASS",
        "INTER_DOMAIN_LINKER_SKIPPED",
        "INVALID_SEQUENCE_INPUT",
        "ISOELECTRIC_CRASH_PH74",
        "LONG_DISORDERED_SEGMENT",
        "LOW_COMPLEXITY_HOMOPOLYMER",
        "LOW_NET_CHARGE_PH74",
        "MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE",
        "MISSING_INITIATOR_MET",
        "MISSING_SIGNAL_PEPTIDE_IN_SECRETED",
        "MULTIDOMAIN_COMPOSITE_3D_PROJECTION",
        "MULTIMER_COMPARTMENT_CONFLICT",
        "MULTIMER_PAIRING_SKIPPED",
        "MULTIMER_SPECIES_PAIRING",
        "MULTIMER_ZERO_PAIRED_SPECIES",
        "NEO_NTERM_PYROGLUTAMATE",
        "NON_IUPAC_CHARACTERS_STRIPPED",
        "NO_TM_IN_MEMBRANE_INTENT",
        "NUCLEOTIDE_LIKE_SEQUENCE",
        "N_DEGRON_HALF_LIFE_RISK",
        "N_DEGRON_SKIPPED",
        "N_TERM_HALF_LIFE_PASS",
        "ODD_CYSTEINE_COUNT_SECRETED",
        "OMP_BETA_BARREL_IN_CYTOSOLIC",
        "OMP_BETA_BARREL_IN_SECRETED",
        "OMP_BETA_BARREL_TOPOLOGY_CONFIRMED",
        "ORGANELLE_TARGETING_SIGNAL_DETECTED",
        "PARALOGOUS_SUBUNIT_COMPETITION",
        "PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN",
        "PDB_ALREADY_SOLVED",
        "PDB_HOMOLOG_TEMPLATE_AVAILABLE",
        "PDB_NATIVE_HOMOOLIGOMER_INFO",
        "PDB_NOVELTY_SKIPPED",
        "PDB_NOVEL_TARGET_PASS",
        "POLY_GLN_AMYLOID_RISK",
        "POSITIVE_GRAVY_HYDROPHOBIC",
        "PROSS_RESCUE_NONE_NEEDED",
        "PROSS_RESCUE_SKIPPED",
        "PROSS_SERP_RESCUE_NONE_NEEDED",
        "PUTATIVE_CONSERVED_DISULFIDE_LOWRES",
        "PYRROLYSINE_UAG_RECODING_RISK",
        "RETAINED_AFFINITY_TAG_DETECTED",
        "SECRETED_ECTODOMAIN_TOPOLOGY_PASS",
        "SECRETED_NGLYC_PASS",
        "SECRETED_NGLYC_SKIPPED",
        "SECRETED_NGLYC_STERICALLY_FILTERED",
        "SECRETED_N_GLYCOSYLATION",
        "SELENOCYSTEINE_UGA_STOP_RISK",
        "SERP_RESCUE_SKIPPED",
        "SHORT_PEPTIDE_HOMOLOGY_SKIPPED",
        "SIGNAL_PEPTIDE_DETECTED",
        "SIGNAL_PEPTIDE_IN_CYTOSOLIC",
        "SOLUBLE_CORE_CROP_AVAILABLE",
        "SOLUBLE_CORE_CROP_SKIPPED",
        "SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE",
        "STABILITY_FUNCTION_TRADEOFF",
        "SURFACE_3D_AND_CYS_PASS",
        "SURFACE_3D_SKIPPED",
        "TERMINAL_BOUNDARY_CAP",
        "TERMINAL_BOUNDARY_CAP_PASS",
        "TERMINAL_BOUNDARY_CAP_SKIPPED",
        "TM_ANCHOR_IN_SECRETED",
        "TM_IN_CYTOSOLIC",
        "TM_TOPOLOGY_CONFIRMED",
        "TOO_SHORT_PEPTIDE",
        "TRUNCATED_GLOBULAR_DOMAIN",
        "ULTRACONSERVED_VIOLATION",
        "UNAUDITED_UNALIGNED_SEGMENT",
        "WHERE_FILTER_EMPTY",
    ];

    /// Canonical wire JSON `code` string for this diagnostic variant ($O(1)$ table lookup).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        Self::WIRE_NAMES[self as usize]
    }

    /// Parses a canonical wire JSON `code` string into its typed [`AuditDiagnosticCode`]
    /// ($O(\log N)$ zero-allocation binary search over [`Self::WIRE_NAMES`]).
    #[inline]
    #[must_use]
    pub fn from_str_token(raw: &str) -> Option<Self> {
        Self::WIRE_NAMES
            .binary_search(&raw)
            .ok()
            .map(|idx| Self::ALL[idx])
    }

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

impl std::fmt::Display for AuditDiagnosticCode {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl AsRef<str> for AuditDiagnosticCode {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Serialize for AuditDiagnosticCode {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for AuditDiagnosticCode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct CodeVisitor;

        impl serde::de::Visitor<'_> for CodeVisitor {
            type Value = AuditDiagnosticCode;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a canonical SCREAMING_SNAKE_CASE AuditDiagnosticCode token")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                AuditDiagnosticCode::from_str_token(v)
                    .ok_or_else(|| E::unknown_variant(v, &AuditDiagnosticCode::WIRE_NAMES))
            }
        }

        deserializer.deserialize_str(CodeVisitor)
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for AuditDiagnosticCode {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("AuditDiagnosticCode")
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("pvault_audit::AuditDiagnosticCode")
    }

    fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "enum": Self::WIRE_NAMES.as_slice()
        })
    }
}
