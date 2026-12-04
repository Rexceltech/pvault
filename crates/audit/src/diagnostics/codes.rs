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

use pvault_core::biophysics::ConstructDiagnosticCategory;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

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

macro_rules! count_idents {
    ($($x:ident),* $(,)?) => {
        <[()]>::len(&[$(count_idents!(@unit $x)),*])
    };
    (@unit $x:ident) => { () };
}

macro_rules! define_closed_code_enum {
    (
        $(#[$meta:meta])*
        pub enum $ty:ident {
            schema_name: $schema_name:literal,
            schema_id: $schema_id:literal,
            expecting: $expecting:literal,
            variants: [
                $( $variant:ident => $wire:literal ),+ $(,)?
            ]
        }
    ) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $ty {
            $( $variant, )+
        }

        const _: () = assert!(core::mem::size_of::<$ty>() == 1);
        const _: () = assert!(core::mem::size_of::<Option<$ty>>() == 1);

        impl $ty {
            /// Complete ordered table of every variant aligned 1-to-1 with its
            /// `#[repr(u8)]` discriminant and [`Self::WIRE_NAMES`].
            pub const ALL: [Self; count_idents!($($variant),+)] = [
                $( Self::$variant, )+
            ];

            /// Strictly sorted canonical wire JSON `code` strings indexed by `Self as usize`.
            pub const WIRE_NAMES: [&'static str; count_idents!($($variant),+)] = [
                $( $wire, )+
            ];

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
    (
        $(#[$meta:meta])*
        pub enum $ty:ident {
            schema_name: $schema_name:literal,
            schema_id: $schema_id:literal,
            expecting: $expecting:literal,
            issue_variants: [
                $( $variant:ident => ($wire:literal, $scope:ident, $cat:ident) ),+ $(,)?
            ]
        }
    ) => {
        define_closed_code_enum! {
            $(#[$meta])*
            pub enum $ty {
                schema_name: $schema_name,
                schema_id: $schema_id,
                expecting: $expecting,
                variants: [
                    $( $variant => $wire ),+
                ]
            }
        }

        impl $ty {
            const POST_CROP_SCOPES: [PostCropEvalScope; count_idents!($($variant),+)] = [
                $( PostCropEvalScope::$scope, )+
            ];

            const CATEGORIES: [ConstructDiagnosticCategory; count_idents!($($variant),+)] = [
                $( ConstructDiagnosticCategory::$cat, )+
            ];

            /// Exhaustive compile-time classification (no `_` wildcard) declaring whether this code is
            /// re-evaluated on `SliceKind::CroppedCore` (`PostCropEvalScope::ReEvaluatedOnCrop`) or is a
            /// raw/input/complex-only invariant (`PostCropEvalScope::RawOnlyInvariant`, `INV-T1-10`).
            #[inline]
            #[must_use]
            pub const fn post_crop_scope(self) -> PostCropEvalScope {
                Self::POST_CROP_SCOPES[self as usize]
            }

            /// Canonical 1-to-1 [`ConstructDiagnosticCategory`] owned by this issue code
            /// ($O(1)$ table lookup, `INV-AUDIT-STAGE-SSOT-4`).
            #[inline]
            #[must_use]
            pub const fn category(self) -> ConstructDiagnosticCategory {
                Self::CATEGORIES[self as usize]
            }
        }
    };
}

define_closed_code_enum! {
    /// Closed 1-byte registry of actionable `Error` / `Warning` / `Info` issue codes emitted in
    /// [`crate::dto::ConstructAuditReportDto::issues`] and [`crate::dto::PostCropDeltaDto::resolved_codes`].
    pub enum AuditIssueCode {
        schema_name: "AuditIssueCode",
        schema_id: "pvault_audit::AuditIssueCode",
        expecting: "a canonical SCREAMING_SNAKE_CASE AuditIssueCode token",
        issue_variants: [
            AlignmentGapsStripped => ("ALIGNMENT_GAPS_STRIPPED", RawOnlyInvariant, InputValidation),
            AmbiguousResidueDetected => ("AMBIGUOUS_RESIDUE_DETECTED", RawOnlyInvariant, InputValidation),
            AmbiguousResidueSequence => ("AMBIGUOUS_RESIDUE_SEQUENCE", RawOnlyInvariant, InputValidation),
            AuditInputTruncatedWarn => ("AUDIT_INPUT_TRUNCATED_WARN", RawOnlyInvariant, InputValidation),
            BareAffinityTagCassette => ("BARE_AFFINITY_TAG_CASSETTE", ReEvaluatedOnCrop, CleavageAndTermini),
            BatchHeterogeneousFamiliesWarn => ("BATCH_HETEROGENEOUS_FAMILIES_WARN", RawOnlyInvariant, EvolutionaryEpistasis),
            BlockedProteaseCleavageSite => ("BLOCKED_PROTEASE_CLEAVAGE_SITE", ReEvaluatedOnCrop, CleavageAndTermini),
            ClusterHomologyMismatch => ("CLUSTER_HOMOLOGY_MISMATCH", ReEvaluatedOnCrop, EvolutionaryEpistasis),
            CofactorBufferStabilityHint => ("COFACTOR_BUFFER_STABILITY_HINT", RawOnlyInvariant, ChemicalLiability),
            CofactorSubstrateNote => ("COFACTOR_SUBSTRATE_NOTE", RawOnlyInvariant, ChemicalLiability),
            CofactorSupplementationHint => ("COFACTOR_SUPPLEMENTATION_HINT", RawOnlyInvariant, ChemicalLiability),
            ComplexBufferPhConflict => ("COMPLEX_BUFFER_PH_CONFLICT", ReEvaluatedOnCrop, BufferAndIsoelectric),
            ConservedCladeDivergenceInfo => ("CONSERVED_CLADE_DIVERGENCE_INFO", ReEvaluatedOnCrop, EvolutionaryEpistasis),
            ConservedColumnViolation => ("CONSERVED_COLUMN_VIOLATION", ReEvaluatedOnCrop, EvolutionaryEpistasis),
            CropDisruptsOligomerInterface => ("CROP_DISRUPTS_OLIGOMER_INTERFACE", RawOnlyInvariant, TopologyAndIntent),
            CropExcisesFunctionalMotif => ("CROP_EXCISES_FUNCTIONAL_MOTIF", RawOnlyInvariant, CleavageAndTermini),
            CysteineRedoxRisk => ("CYSTEINE_REDOX_RISK", ReEvaluatedOnCrop, SurfaceAndDisulfide),
            CytosolicExpressionSolubilityLow => ("CYTOSOLIC_EXPRESSION_SOLUBILITY_LOW", ReEvaluatedOnCrop, BufferAndIsoelectric),
            DisulfideInCytosolic => ("DISULFIDE_IN_CYTOSOLIC", ReEvaluatedOnCrop, SurfaceAndDisulfide),
            DmsEpistasisNoActivePairs => ("DMS_EPISTASIS_NO_ACTIVE_PAIRS", RawOnlyInvariant, EvolutionaryEpistasis),
            DmsWindowUnaligned => ("DMS_WINDOW_UNALIGNED", RawOnlyInvariant, EvolutionaryEpistasis),
            DnaMissingStartCodon => ("DNA_MISSING_START_CODON", RawOnlyInvariant, InputValidation),
            DnaOptimizationSkipped => ("DNA_OPTIMIZATION_SKIPPED", RawOnlyInvariant, InputValidation),
            DnaSynthesisHazardUnresolved => ("DNA_SYNTHESIS_HAZARD_UNRESOLVED", RawOnlyInvariant, InputValidation),
            DuplicateChainHeader => ("DUPLICATE_CHAIN_HEADER", RawOnlyInvariant, InputValidation),
            EmptySequence => ("EMPTY_SEQUENCE", RawOnlyInvariant, InputValidation),
            EndogenousProteaseCleavageSite => ("ENDOGENOUS_PROTEASE_CLEAVAGE_SITE", ReEvaluatedOnCrop, CleavageAndTermini),
            EvolutionaryFitnessDestabilizing => ("EVOLUTIONARY_FITNESS_DESTABILIZING", ReEvaluatedOnCrop, EvolutionaryEpistasis),
            ExposedFreeCysteine3d => ("EXPOSED_FREE_CYSTEINE_3D", ReEvaluatedOnCrop, SurfaceAndDisulfide),
            FastaColonSeparatorIgnored => ("FASTA_COLON_SEPARATOR_IGNORED", RawOnlyInvariant, InputValidation),
            FeSClusterO2LabileWarn => ("FE_S_CLUSTER_O2_LABILE_WARN", RawOnlyInvariant, ChemicalLiability),
            HostExpressionIncompatibility => ("HOST_EXPRESSION_INCOMPATIBILITY", ReEvaluatedOnCrop, TopologyAndIntent),
            HydrophobicSurfacePatch3d => ("HYDROPHOBIC_SURFACE_PATCH_3D", ReEvaluatedOnCrop, SurfaceAndDisulfide),
            InternalStopCodon => ("INTERNAL_STOP_CODON", RawOnlyInvariant, InputValidation),
            InterDomainLinkerLiability => ("INTER_DOMAIN_LINKER_LIABILITY", ReEvaluatedOnCrop, CleavageAndTermini),
            InvalidSequenceInput => ("INVALID_SEQUENCE_INPUT", RawOnlyInvariant, InputValidation),
            IsoelectricCrashPh74 => ("ISOELECTRIC_CRASH_PH74", ReEvaluatedOnCrop, BufferAndIsoelectric),
            LongDisorderedSegment => ("LONG_DISORDERED_SEGMENT", ReEvaluatedOnCrop, TopologyAndIntent),
            LowComplexityHomopolymer => ("LOW_COMPLEXITY_HOMOPOLYMER", ReEvaluatedOnCrop, TopologyAndIntent),
            MisorderedTagBeforeSignalPeptide => ("MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE", ReEvaluatedOnCrop, TopologyAndIntent),
            MissingInitiatorMet => ("MISSING_INITIATOR_MET", ReEvaluatedOnCrop, CleavageAndTermini),
            MissingSignalPeptideInSecreted => ("MISSING_SIGNAL_PEPTIDE_IN_SECRETED", ReEvaluatedOnCrop, TopologyAndIntent),
            MultidomainComposite3dProjection => ("MULTIDOMAIN_COMPOSITE_3D_PROJECTION", ReEvaluatedOnCrop, SurfaceAndDisulfide),
            MultimerCompartmentConflict => ("MULTIMER_COMPARTMENT_CONFLICT", RawOnlyInvariant, MultimerCoEvolution),
            MultimerZeroPairedSpecies => ("MULTIMER_ZERO_PAIRED_SPECIES", RawOnlyInvariant, MultimerCoEvolution),
            NeoNtermPyroglutamate => ("NEO_NTERM_PYROGLUTAMATE", ReEvaluatedOnCrop, CleavageAndTermini),
            NonIupacCharactersStripped => ("NON_IUPAC_CHARACTERS_STRIPPED", RawOnlyInvariant, InputValidation),
            NoTmInMembraneIntent => ("NO_TM_IN_MEMBRANE_INTENT", ReEvaluatedOnCrop, TopologyAndIntent),
            NucleotideLikeSequence => ("NUCLEOTIDE_LIKE_SEQUENCE", RawOnlyInvariant, InputValidation),
            NDegronHalfLifeRisk => ("N_DEGRON_HALF_LIFE_RISK", ReEvaluatedOnCrop, CleavageAndTermini),
            OddCysteineCountSecreted => ("ODD_CYSTEINE_COUNT_SECRETED", ReEvaluatedOnCrop, SurfaceAndDisulfide),
            OmpBetaBarrelInCytosolic => ("OMP_BETA_BARREL_IN_CYTOSOLIC", ReEvaluatedOnCrop, TopologyAndIntent),
            OmpBetaBarrelInSecreted => ("OMP_BETA_BARREL_IN_SECRETED", ReEvaluatedOnCrop, TopologyAndIntent),
            OrganelleTargetingSignalDetected => ("ORGANELLE_TARGETING_SIGNAL_DETECTED", ReEvaluatedOnCrop, TopologyAndIntent),
            OrphanUnverifiedNovelFold => ("ORPHAN_UNVERIFIED_NOVEL_FOLD", ReEvaluatedOnCrop, StructuralNovelty),
            ParalogousSubunitCompetition => ("PARALOGOUS_SUBUNIT_COMPETITION", RawOnlyInvariant, StructuralNovelty),
            ParentHomologyMismatch => ("PARENT_HOMOLOGY_MISMATCH", ReEvaluatedOnCrop, EvolutionaryEpistasis),
            PdbAlreadySolved => ("PDB_ALREADY_SOLVED", RawOnlyInvariant, StructuralNovelty),
            PdbHomologTemplateAvailable => ("PDB_HOMOLOG_TEMPLATE_AVAILABLE", RawOnlyInvariant, StructuralNovelty),
            PdbNativeHomooligomerInfo => ("PDB_NATIVE_HOMOOLIGOMER_INFO", RawOnlyInvariant, StructuralNovelty),
            PolyGlnAmyloidRisk => ("POLY_GLN_AMYLOID_RISK", ReEvaluatedOnCrop, ChemicalLiability),
            PositiveGravyHydrophobic => ("POSITIVE_GRAVY_HYDROPHOBIC", ReEvaluatedOnCrop, TopologyAndIntent),
            PutativeConservedDisulfideLowres => ("PUTATIVE_CONSERVED_DISULFIDE_LOWRES", ReEvaluatedOnCrop, SurfaceAndDisulfide),
            PyrrolysineUagRecodingRisk => ("PYRROLYSINE_UAG_RECODING_RISK", ReEvaluatedOnCrop, InputValidation),
            SecretedNGlycosylation => ("SECRETED_N_GLYCOSYLATION", ReEvaluatedOnCrop, ChemicalLiability),
            SelenocysteineUgaStopRisk => ("SELENOCYSTEINE_UGA_STOP_RISK", ReEvaluatedOnCrop, InputValidation),
            SignalPeptideInCytosolic => ("SIGNAL_PEPTIDE_IN_CYTOSOLIC", ReEvaluatedOnCrop, TopologyAndIntent),
            SolubleCoreCropAvailable => ("SOLUBLE_CORE_CROP_AVAILABLE", RawOnlyInvariant, TopologyAndIntent),
            StabilityFunctionTradeoff => ("STABILITY_FUNCTION_TRADEOFF", ReEvaluatedOnCrop, EvolutionaryEpistasis),
            TerminalBoundaryCap => ("TERMINAL_BOUNDARY_CAP", RawOnlyInvariant, CleavageAndTermini),
            TmAnchorInSecreted => ("TM_ANCHOR_IN_SECRETED", ReEvaluatedOnCrop, TopologyAndIntent),
            TmInCytosolic => ("TM_IN_CYTOSOLIC", ReEvaluatedOnCrop, TopologyAndIntent),
            TooShortPeptide => ("TOO_SHORT_PEPTIDE", ReEvaluatedOnCrop, InputValidation),
            TruncatedGlobularDomain => ("TRUNCATED_GLOBULAR_DOMAIN", ReEvaluatedOnCrop, SurfaceAndDisulfide),
            UltraconservedViolation => ("ULTRACONSERVED_VIOLATION", ReEvaluatedOnCrop, EvolutionaryEpistasis),
            UnauditedUnalignedSegment => ("UNAUDITED_UNALIGNED_SEGMENT", ReEvaluatedOnCrop, EvolutionaryEpistasis),
            WhereFilterEmpty => ("WHERE_FILTER_EMPTY", RawOnlyInvariant, EvolutionaryEpistasis),
        ]
    }
}

define_closed_code_enum! {
    /// Closed 1-byte registry of positive-precondition passing check codes emitted in
    /// [`crate::dto::AuditChecksSummaryDto::passed`] and [`crate::dto::ChainPassedChecksDto::codes`].
    pub enum AuditPassCode {
        schema_name: "AuditPassCode",
        schema_id: "pvault_audit::AuditPassCode",
        expecting: "a canonical SCREAMING_SNAKE_CASE AuditPassCode token",
        variants: [
            BufferSolubilityPh74Pass => "BUFFER_SOLUBILITY_PH74_PASS",
            CladeConservationPass => "CLADE_CONSERVATION_PASS",
            CleavableTagDetected => "CLEAVABLE_TAG_DETECTED",
            ComplexBufferPhPass => "COMPLEX_BUFFER_PH_PASS",
            Cysteine1dCountPass => "CYSTEINE_1D_COUNT_PASS",
            CytosolicExpressionSolubilityPass => "CYTOSOLIC_EXPRESSION_SOLUBILITY_PASS",
            GlobularOrderAndHydropathyPass => "GLOBULAR_ORDER_AND_HYDROPATHY_PASS",
            InterDomainLinkerPass => "INTER_DOMAIN_LINKER_PASS",
            NTermHalfLifePass => "N_TERM_HALF_LIFE_PASS",
            OmpBetaBarrelTopologyConfirmed => "OMP_BETA_BARREL_TOPOLOGY_CONFIRMED",
            PdbNovelTargetPass => "PDB_NOVEL_TARGET_PASS",
            RetainedAffinityTagDetected => "RETAINED_AFFINITY_TAG_DETECTED",
            SecretedEctodomainTopologyPass => "SECRETED_ECTODOMAIN_TOPOLOGY_PASS",
            SecretedNglycPass => "SECRETED_NGLYC_PASS",
            SignalPeptideDetected => "SIGNAL_PEPTIDE_DETECTED",
            Surface3dAndCysPass => "SURFACE_3D_AND_CYS_PASS",
            TerminalBoundaryCapPass => "TERMINAL_BOUNDARY_CAP_PASS",
            TmTopologyConfirmed => "TM_TOPOLOGY_CONFIRMED",
        ]
    }
}

impl AuditPassCode {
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

define_closed_code_enum! {
    /// Closed 1-byte registry of skipped-check abstention codes emitted in
    /// [`crate::dto::SkippedCheckDto::code`] (every variant ends in `*_SKIPPED`).
    pub enum AuditSkippedCode {
        schema_name: "AuditSkippedCode",
        schema_id: "pvault_audit::AuditSkippedCode",
        expecting: "a canonical SCREAMING_SNAKE_CASE AuditSkippedCode token",
        variants: [
            BatchRankingSkipped => "BATCH_RANKING_SKIPPED",
            CladeConservationSkipped => "CLADE_CONSERVATION_SKIPPED",
            CofactorCheckSkipped => "COFACTOR_CHECK_SKIPPED",
            CytosolicExpressionSolubilitySkipped => "CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED",
            DmsSkipped => "DMS_SKIPPED",
            EpistasisFitnessSkipped => "EPISTASIS_FITNESS_SKIPPED",
            HomomerCoevolutionSkipped => "HOMOMER_COEVOLUTION_SKIPPED",
            InterDomainLinkerSkipped => "INTER_DOMAIN_LINKER_SKIPPED",
            Mpnn3dDisabledByFlagSkipped => "MPNN_3D_DISABLED_BY_FLAG_SKIPPED",
            MultimerPairingSkipped => "MULTIMER_PAIRING_SKIPPED",
            NDegronSkipped => "N_DEGRON_SKIPPED",
            OrganelleTargetingCheckSkipped => "ORGANELLE_TARGETING_CHECK_SKIPPED",
            ParentMutationsOutsideScoredDomainSkipped => "PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN_SKIPPED",
            PdbNoveltySkipped => "PDB_NOVELTY_SKIPPED",
            ProssRescueSkipped => "PROSS_RESCUE_SKIPPED",
            SecretedNglycSkipped => "SECRETED_NGLYC_SKIPPED",
            SerpRescueSkipped => "SERP_RESCUE_SKIPPED",
            ShortPeptideHomologySkipped => "SHORT_PEPTIDE_HOMOLOGY_SKIPPED",
            SolubleCoreCropSkipped => "SOLUBLE_CORE_CROP_SKIPPED",
            Surface3dSkipped => "SURFACE_3D_SKIPPED",
            TerminalBoundaryCapSkipped => "TERMINAL_BOUNDARY_CAP_SKIPPED",
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn code_registries_are_sorted_disjoint_and_roundtrip() {
        assert_eq!(AuditIssueCode::ALL.len(), 77);
        assert_eq!(AuditPassCode::ALL.len(), 18);
        assert_eq!(AuditSkippedCode::ALL.len(), 21);
        assert!(AuditIssueCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
        assert!(AuditPassCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
        assert!(AuditSkippedCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));

        let mut seen = HashSet::new();
        for (idx, code) in AuditIssueCode::ALL.into_iter().enumerate() {
            assert_eq!(code as usize, idx);
            assert_eq!(AuditIssueCode::from_str_token(code.as_str()), Some(code));
            let _ = code.category();
            let _ = code.post_crop_scope();
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
        for (idx, code) in AuditPassCode::ALL.into_iter().enumerate() {
            assert_eq!(code as usize, idx);
            assert_eq!(AuditPassCode::from_str_token(code.as_str()), Some(code));
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
        for (idx, code) in AuditSkippedCode::ALL.into_iter().enumerate() {
            assert_eq!(code as usize, idx);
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
