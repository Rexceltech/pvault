//! Closed Compile-Time Diagnostic Code Registries (`pvault_audit::diagnostics::codes`).
//!
//! Splits construct audit diagnostic codes into three strictly disjoint 1-byte `#[repr(u8)]`
//! closed enums (`INV-AUDIT-STAGE-SSOT-4`, `INV-SEAM-1`):
//! - [`AuditIssueCode`]: actionable `Error` / `Warning` / `Info` findings in `issues[]`.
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
                $( $variant:ident => ($wire:literal, $cat:ident) ),+ $(,)?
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
            const CATEGORIES: [ConstructDiagnosticCategory; count_idents!($($variant),+)] = [
                $( ConstructDiagnosticCategory::$cat, )+
            ];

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
    /// [`crate::dto::ConstructAuditReportDto::issues`].
    pub enum AuditIssueCode {
        schema_name: "AuditIssueCode",
        schema_id: "pvault_audit::AuditIssueCode",
        expecting: "a canonical SCREAMING_SNAKE_CASE AuditIssueCode token",
        issue_variants: [
            AlignmentGapsStripped => ("ALIGNMENT_GAPS_STRIPPED", InputValidation),
            AmbiguousResidueDetected => ("AMBIGUOUS_RESIDUE_DETECTED", InputValidation),
            AmbiguousResidueSequence => ("AMBIGUOUS_RESIDUE_SEQUENCE", InputValidation),
            AuditInputTruncatedWarn => ("AUDIT_INPUT_TRUNCATED_WARN", InputValidation),
            BatchHeterogeneousFamiliesWarn => ("BATCH_HETEROGENEOUS_FAMILIES_WARN", EvolutionaryEpistasis),
            BlockedProteaseCleavageSite => ("BLOCKED_PROTEASE_CLEAVAGE_SITE", CleavageAndTermini),
            ClusterHomologyMismatch => ("CLUSTER_HOMOLOGY_MISMATCH", EvolutionaryEpistasis),
            CofactorBufferStabilityHint => ("COFACTOR_BUFFER_STABILITY_HINT", ChemicalLiability),
            CofactorSubstrateNote => ("COFACTOR_SUBSTRATE_NOTE", ChemicalLiability),
            CofactorSupplementationHint => ("COFACTOR_SUPPLEMENTATION_HINT", ChemicalLiability),
            ComplexBufferPhConflict => ("COMPLEX_BUFFER_PH_CONFLICT", BufferAndIsoelectric),
            DisulfideInCytosolic => ("DISULFIDE_IN_CYTOSOLIC", SurfaceAndDisulfide),
            DmsWindowUnaligned => ("DMS_WINDOW_UNALIGNED", EvolutionaryEpistasis),
            DnaMissingStartCodon => ("DNA_MISSING_START_CODON", InputValidation),
            DnaOptimizationSkipped => ("DNA_OPTIMIZATION_SKIPPED", InputValidation),
            DnaSynthesisHazardUnresolved => ("DNA_SYNTHESIS_HAZARD_UNRESOLVED", InputValidation),
            DuplicateChainHeader => ("DUPLICATE_CHAIN_HEADER", InputValidation),
            EmptySequence => ("EMPTY_SEQUENCE", InputValidation),
            EndogenousProteaseCleavageSite => ("ENDOGENOUS_PROTEASE_CLEAVAGE_SITE", CleavageAndTermini),
            EvolutionaryFitnessDestabilizing => ("EVOLUTIONARY_FITNESS_DESTABILIZING", EvolutionaryEpistasis),
            ExcisedDisulfidePartner => ("EXCISED_DISULFIDE_PARTNER", SurfaceAndDisulfide),
            ExposedFreeCysteine3d => ("EXPOSED_FREE_CYSTEINE_3D", SurfaceAndDisulfide),
            FastaColonSeparatorIgnored => ("FASTA_COLON_SEPARATOR_IGNORED", InputValidation),
            FeSClusterO2LabileWarn => ("FE_S_CLUSTER_O2_LABILE_WARN", ChemicalLiability),
            HostExpressionIncompatibility => ("HOST_EXPRESSION_INCOMPATIBILITY", TopologyAndIntent),
            InternalStopCodon => ("INTERNAL_STOP_CODON", InputValidation),
            InvalidSequenceInput => ("INVALID_SEQUENCE_INPUT", InputValidation),
            IsoelectricCrashPh74 => ("ISOELECTRIC_CRASH_PH74", BufferAndIsoelectric),
            LongUnmodeledOrDisordered3d => ("LONG_UNMODELED_OR_DISORDERED_3D", TopologyAndIntent),
            LowComplexityHomopolymer => ("LOW_COMPLEXITY_HOMOPOLYMER", TopologyAndIntent),
            MisorderedTagBeforeSignalPeptide => ("MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE", TopologyAndIntent),
            MissingInitiatorMet => ("MISSING_INITIATOR_MET", CleavageAndTermini),
            MultidomainComposite3dProjection => ("MULTIDOMAIN_COMPOSITE_3D_PROJECTION", SurfaceAndDisulfide),
            MultimerCompartmentConflict => ("MULTIMER_COMPARTMENT_CONFLICT", MultimerCoEvolution),
            MultimerZeroPairedSpecies => ("MULTIMER_ZERO_PAIRED_SPECIES", MultimerCoEvolution),
            NeoNtermPyroglutamate => ("NEO_NTERM_PYROGLUTAMATE", CleavageAndTermini),
            NonIupacCharactersStripped => ("NON_IUPAC_CHARACTERS_STRIPPED", InputValidation),
            NoTmInMembraneIntent => ("NO_TM_IN_MEMBRANE_INTENT", TopologyAndIntent),
            NucleotideLikeSequence => ("NUCLEOTIDE_LIKE_SEQUENCE", InputValidation),
            OddCysteineCountSecreted => ("ODD_CYSTEINE_COUNT_SECRETED", SurfaceAndDisulfide),
            OmpBetaBarrelInCytosolic => ("OMP_BETA_BARREL_IN_CYTOSOLIC", TopologyAndIntent),
            OmpBetaBarrelInSecreted => ("OMP_BETA_BARREL_IN_SECRETED", TopologyAndIntent),
            OrganelleTransitPeptideConflict => ("ORGANELLE_TRANSIT_PEPTIDE_CONFLICT", TopologyAndIntent),
            OrphanUnverifiedNovelFold => ("ORPHAN_UNVERIFIED_NOVEL_FOLD", StructuralNovelty),
            ParalogousSubunitCompetition => ("PARALOGOUS_SUBUNIT_COMPETITION", StructuralNovelty),
            ParentDomainSliceOffset => ("PARENT_DOMAIN_SLICE_OFFSET", InputValidation),
            ParentHomologyMismatch => ("PARENT_HOMOLOGY_MISMATCH", EvolutionaryEpistasis),
            PdbAlreadySolved => ("PDB_ALREADY_SOLVED", StructuralNovelty),
            PdbHomologTemplateAvailable => ("PDB_HOMOLOG_TEMPLATE_AVAILABLE", StructuralNovelty),
            PyrrolysineUagRecodingRisk => ("PYRROLYSINE_UAG_RECODING_RISK", InputValidation),
            SelenocysteineUgaStopRisk => ("SELENOCYSTEINE_UGA_STOP_RISK", InputValidation),
            SignalPeptideInCytosolic => ("SIGNAL_PEPTIDE_IN_CYTOSOLIC", TopologyAndIntent),
            StabilityFunctionTradeoff => ("STABILITY_FUNCTION_TRADEOFF", EvolutionaryEpistasis),
            TmAnchorInSecreted => ("TM_ANCHOR_IN_SECRETED", TopologyAndIntent),
            TmInCytosolic => ("TM_IN_CYTOSOLIC", TopologyAndIntent),
            TooShortPeptide => ("TOO_SHORT_PEPTIDE", InputValidation),
            UnauditedUnalignedSegment => ("UNAUDITED_UNALIGNED_SEGMENT", EvolutionaryEpistasis),
            WhereFilterEmpty => ("WHERE_FILTER_EMPTY", EvolutionaryEpistasis),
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
            CleavableTagDetected => "CLEAVABLE_TAG_DETECTED",
            Cysteine1dCountPass => "CYSTEINE_1D_COUNT_PASS",
            OmpBetaBarrelTopologyConfirmed => "OMP_BETA_BARREL_TOPOLOGY_CONFIRMED",
            PdbNovelTargetPass => "PDB_NOVEL_TARGET_PASS",
            RetainedAffinityTagDetected => "RETAINED_AFFINITY_TAG_DETECTED",
            SecretedEctodomainTopologyPass => "SECRETED_ECTODOMAIN_TOPOLOGY_PASS",
            SignalPeptideDetected => "SIGNAL_PEPTIDE_DETECTED",
            Surface3dAndCysPass => "SURFACE_3D_AND_CYS_PASS",
            TmTopologyConfirmed => "TM_TOPOLOGY_CONFIRMED",
        ]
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
            CofactorCheckSkipped => "COFACTOR_CHECK_SKIPPED",
            DmsSkipped => "DMS_SKIPPED",
            EpistasisFitnessSkipped => "EPISTASIS_FITNESS_SKIPPED",
            HomomerCoevolutionSkipped => "HOMOMER_COEVOLUTION_SKIPPED",
            Mpnn3dDisabledByFlagSkipped => "MPNN_3D_DISABLED_BY_FLAG_SKIPPED",
            Mpnn3dLengthLimitSkipped => "MPNN_3D_LENGTH_LIMIT_SKIPPED",
            MultimerPairingSkipped => "MULTIMER_PAIRING_SKIPPED",
            NonSecSpiLeaderSkipped => "NON_SEC_SPI_LEADER_SKIPPED",
            ParentMutationsOutsideScoredDomainSkipped => "PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN_SKIPPED",
            PdbNoveltySkipped => "PDB_NOVELTY_SKIPPED",
            ShortPeptideHomologySkipped => "SHORT_PEPTIDE_HOMOLOGY_SKIPPED",
            Surface3dSkipped => "SURFACE_3D_SKIPPED",
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn code_registries_are_sorted_disjoint_and_roundtrip() {
        assert_eq!(AuditIssueCode::ALL.len(), 58);
        assert_eq!(AuditPassCode::ALL.len(), 9);
        assert_eq!(AuditSkippedCode::ALL.len(), 13);
        assert!(AuditIssueCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
        assert!(AuditPassCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));
        assert!(AuditSkippedCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));

        let mut seen = HashSet::new();
        for (idx, code) in AuditIssueCode::ALL.into_iter().enumerate() {
            assert_eq!(code as usize, idx);
            assert_eq!(AuditIssueCode::from_str_token(code.as_str()), Some(code));
            let wire = serde_json::to_string(&code).expect("serialize issue code");
            let parsed: AuditIssueCode =
                serde_json::from_str(&wire).expect("deserialize issue code");
            assert_eq!(parsed, code);
            let _ = code.category();
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
        for (idx, code) in AuditPassCode::ALL.into_iter().enumerate() {
            assert_eq!(code as usize, idx);
            assert_eq!(AuditPassCode::from_str_token(code.as_str()), Some(code));
            let wire = serde_json::to_string(&code).expect("serialize pass code");
            let parsed: AuditPassCode = serde_json::from_str(&wire).expect("deserialize pass code");
            assert_eq!(parsed, code);
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
        for (idx, code) in AuditSkippedCode::ALL.into_iter().enumerate() {
            assert_eq!(code as usize, idx);
            assert_eq!(AuditSkippedCode::from_str_token(code.as_str()), Some(code));
            let wire = serde_json::to_string(&code).expect("serialize skipped code");
            let parsed: AuditSkippedCode =
                serde_json::from_str(&wire).expect("deserialize skipped code");
            assert_eq!(parsed, code);
            assert!(
                code.as_str().ends_with("_SKIPPED"),
                "{} must end with _SKIPPED",
                code.as_str()
            );
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
    }
}
