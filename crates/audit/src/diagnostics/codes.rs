//! Closed Compile-Time Diagnostic Code Registries (`pvault_audit::diagnostics::codes`).
//!
//! Splits construct audit diagnostic codes into three strictly disjoint 1-byte `#[repr(u8)]`
//! closed enums (`INV-AUDIT-STAGE-SSOT-4`, `INV-SEAM-1`, `INV-W5B-EPISTEMIC-DISJOINT-1`):
//! - [`AuditConflictCode`]: objective, deterministic incompatibilities emitted strictly in
//!   `conflicts[]`.
//! - [`AuditObservationCode`]: neutral, factual biophysical/structural/homology notes emitted
//!   strictly in `observations[]`.
//! - [`AuditSkippedCode`]: explicit abstentions emitted strictly in `skipped[]` (every variant
//!   ends in `*_SKIPPED`).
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
            finding_variants: [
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

            /// Canonical 1-to-1 [`ConstructDiagnosticCategory`] owned by this finding code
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
    /// Closed 1-byte registry of deterministic, objective incompatibility codes emitted strictly
    /// in [`crate::dto::ConstructAuditReportDto::conflicts`] (`INV-W5B-EPISTEMIC-DISJOINT-1`).
    pub enum AuditConflictCode {
        schema_name: "AuditConflictCode",
        schema_id: "pvault_audit::AuditConflictCode",
        expecting: "a canonical SCREAMING_SNAKE_CASE AuditConflictCode token",
        finding_variants: [
            ActiveSiteDisruption => ("ACTIVE_SITE_DISRUPTION", EvolutionaryEpistasis),
            BlockedProteaseCleavageSite => ("BLOCKED_PROTEASE_CLEAVAGE_SITE", CleavageAndTermini),
            DisulfideInCytosolic => ("DISULFIDE_IN_CYTOSOLIC", SurfaceAndDisulfide),
            DnaMissingStartCodon => ("DNA_MISSING_START_CODON", InputValidation),
            DnaSynthesisHazardUnresolved => ("DNA_SYNTHESIS_HAZARD_UNRESOLVED", InputValidation),
            EmptySequence => ("EMPTY_SEQUENCE", InputValidation),
            EndogenousProteaseCleavageSite => ("ENDOGENOUS_PROTEASE_CLEAVAGE_SITE", CleavageAndTermini),
            ExcisedDisulfidePartner => ("EXCISED_DISULFIDE_PARTNER", SurfaceAndDisulfide),
            ExcisedMetalOrCatalyticSite => ("EXCISED_METAL_OR_CATALYTIC_SITE", ChemicalLiability),
            HostExpressionIncompatibility => ("HOST_EXPRESSION_INCOMPATIBILITY", TopologyAndIntent),
            InternalStopCodon => ("INTERNAL_STOP_CODON", InputValidation),
            InternalTagProteaseCollision => ("INTERNAL_TAG_PROTEASE_COLLISION", CleavageAndTermini),
            InvalidSequenceInput => ("INVALID_SEQUENCE_INPUT", InputValidation),
            MisorderedTagBeforeSignalPeptide => ("MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE", TopologyAndIntent),
            MultimerCompartmentConflict => ("MULTIMER_COMPARTMENT_CONFLICT", MultimerCoEvolution),
            NoForwardStartCodon => ("NO_FORWARD_START_CODON", InputValidation),
            NoTmInMembraneIntent => ("NO_TM_IN_MEMBRANE_INTENT", TopologyAndIntent),
            NucleotideLikeSequence => ("NUCLEOTIDE_LIKE_SEQUENCE", InputValidation),
            OmpBetaBarrelInCytosolic => ("OMP_BETA_BARREL_IN_CYTOSOLIC", TopologyAndIntent),
            OmpBetaBarrelInSecreted => ("OMP_BETA_BARREL_IN_SECRETED", TopologyAndIntent),
            OrganelleTransitPeptideInCytosolic => ("ORGANELLE_TRANSIT_PEPTIDE_IN_CYTOSOLIC", TopologyAndIntent),
            PyrrolysineUagRecodingRisk => ("PYRROLYSINE_UAG_RECODING_RISK", InputValidation),
            SecretedSignalPeptideDeleted => ("SECRETED_SIGNAL_PEPTIDE_DELETED", TopologyAndIntent),
            SelenocysteineUgaStopRisk => ("SELENOCYSTEINE_UGA_STOP_RISK", InputValidation),
            SignalPeptideCleavageBlocked => ("SIGNAL_PEPTIDE_CLEAVAGE_BLOCKED", TopologyAndIntent),
            SignalPeptideInCytosolic => ("SIGNAL_PEPTIDE_IN_CYTOSOLIC", TopologyAndIntent),
            TmAnchorInSecreted => ("TM_ANCHOR_IN_SECRETED", TopologyAndIntent),
            TmInCytosolic => ("TM_IN_CYTOSOLIC", TopologyAndIntent),
            TruncatedGlobularDomain => ("TRUNCATED_GLOBULAR_DOMAIN", TopologyAndIntent),
        ]
    }
}

define_closed_code_enum! {
    /// Closed 1-byte registry of neutral, factual biophysical/structural/homology observation
    /// codes emitted strictly in [`crate::dto::ConstructAuditReportDto::observations`]
    /// (`INV-W5B-EPISTEMIC-DISJOINT-1`).
    pub enum AuditObservationCode {
        schema_name: "AuditObservationCode",
        schema_id: "pvault_audit::AuditObservationCode",
        expecting: "a canonical SCREAMING_SNAKE_CASE AuditObservationCode token",
        finding_variants: [
            AlignmentGapsStripped => ("ALIGNMENT_GAPS_STRIPPED", InputValidation),
            AltStartCodonUsed => ("ALT_START_CODON_USED", InputValidation),
            AmbiguousResidueDetected => ("AMBIGUOUS_RESIDUE_DETECTED", InputValidation),
            AmbiguousResidueSequence => ("AMBIGUOUS_RESIDUE_SEQUENCE", InputValidation),
            AuditInputTruncatedWarn => ("AUDIT_INPUT_TRUNCATED_WARN", InputValidation),
            BatchDeleteriousVariantsSummary => ("BATCH_DELETERIOUS_VARIANTS_SUMMARY", EvolutionaryEpistasis),
            BatchHeterogeneousFamiliesWarn => ("BATCH_HETEROGENEOUS_FAMILIES_WARN", EvolutionaryEpistasis),
            ClusterHomologyMismatch => ("CLUSTER_HOMOLOGY_MISMATCH", EvolutionaryEpistasis),
            CofactorBufferStabilityHint => ("COFACTOR_BUFFER_STABILITY_HINT", ChemicalLiability),
            CofactorSubstrateNote => ("COFACTOR_SUBSTRATE_NOTE", ChemicalLiability),
            CofactorSupplementationHint => ("COFACTOR_SUPPLEMENTATION_HINT", ChemicalLiability),
            ComplexBufferPhMismatch => ("COMPLEX_BUFFER_PH_MISMATCH", BufferAndIsoelectric),
            DmsWindowUnaligned => ("DMS_WINDOW_UNALIGNED", EvolutionaryEpistasis),
            DnaBiologicalConflictCaveat => ("DNA_BIOLOGICAL_CONFLICT_CAVEAT", InputValidation),
            DuplicateChainHeader => ("DUPLICATE_CHAIN_HEADER", InputValidation),
            EvolutionaryFitnessDestabilizing => ("EVOLUTIONARY_FITNESS_DESTABILIZING", EvolutionaryEpistasis),
            ExposedFreeCysteine3d => ("EXPOSED_FREE_CYSTEINE_3D", SurfaceAndDisulfide),
            FastaColonSeparatorIgnored => ("FASTA_COLON_SEPARATOR_IGNORED", InputValidation),
            FeSClusterO2LabileWarn => ("FE_S_CLUSTER_O2_LABILE_WARN", ChemicalLiability),
            InternalWhitespaceStripped => ("INTERNAL_WHITESPACE_STRIPPED", InputValidation),
            IsoelectricCrashPh74 => ("ISOELECTRIC_CRASH_PH74", BufferAndIsoelectric),
            LigandContactDisrupted => ("LIGAND_CONTACT_DISRUPTED", ChemicalLiability),
            LocalizationMotifDiscordance => ("LOCALIZATION_MOTIF_DISCORDANCE", TopologyAndIntent),
            LongUnmodeledOrDisordered3d => ("LONG_UNMODELED_OR_DISORDERED_3D", TopologyAndIntent),
            LowComplexityHomopolymer => ("LOW_COMPLEXITY_HOMOPOLYMER", TopologyAndIntent),
            MissingInitiatorMet => ("MISSING_INITIATOR_MET", CleavageAndTermini),
            MultidomainComposite3dProjection => ("MULTIDOMAIN_COMPOSITE_3D_PROJECTION", SurfaceAndDisulfide),
            MultimerZeroPairedSpecies => ("MULTIMER_ZERO_PAIRED_SPECIES", MultimerCoEvolution),
            NativeAutoproteolyticMotif => ("NATIVE_AUTOPROTEOLYTIC_MOTIF", CleavageAndTermini),
            NativeCytosolicDisulfide => ("NATIVE_CYTOSOLIC_DISULFIDE", SurfaceAndDisulfide),
            NeoNtermPyroglutamate => ("NEO_NTERM_PYROGLUTAMATE", CleavageAndTermini),
            NonIupacCharactersStripped => ("NON_IUPAC_CHARACTERS_STRIPPED", InputValidation),
            OrganelleLeaderCleavageWithheld => ("ORGANELLE_LEADER_CLEAVAGE_WITHHELD", TopologyAndIntent),
            OrphanUnverifiedNovelFold => ("ORPHAN_UNVERIFIED_NOVEL_FOLD", StructuralNovelty),
            OuterMembraneBetaBarrelDetected => ("OUTER_MEMBRANE_BETA_BARREL_DETECTED", TopologyAndIntent),
            ParalogousSubunitCompetition => ("PARALOGOUS_SUBUNIT_COMPETITION", StructuralNovelty),
            ParentDomainSliceOffset => ("PARENT_DOMAIN_SLICE_OFFSET", InputValidation),
            ParentHomologyMismatch => ("PARENT_HOMOLOGY_MISMATCH", EvolutionaryEpistasis),
            PartialDnaOrfCoverage => ("PARTIAL_DNA_ORF_COVERAGE", InputValidation),
            PdbAlreadySolved => ("PDB_ALREADY_SOLVED", StructuralNovelty),
            PdbHomologTemplateAvailable => ("PDB_HOMOLOG_TEMPLATE_AVAILABLE", StructuralNovelty),
            ReverseStrandOrfSelected => ("REVERSE_STRAND_ORF_SELECTED", InputValidation),
            StabilityFunctionTradeoff => ("STABILITY_FUNCTION_TRADEOFF", EvolutionaryEpistasis),
            TooShortPeptide => ("TOO_SHORT_PEPTIDE", InputValidation),
            UnauditedUnalignedSegment => ("UNAUDITED_UNALIGNED_SEGMENT", EvolutionaryEpistasis),
            WhereFilterEmpty => ("WHERE_FILTER_EMPTY", EvolutionaryEpistasis),
        ]
    }
}

define_closed_code_enum! {
    /// Closed 1-byte registry of skipped/unmodeled-check abstention codes emitted in
    /// [`crate::dto::ConstructAuditReportDto::skipped`].
    pub enum AuditSkippedCode {
        schema_name: "AuditSkippedCode",
        schema_id: "pvault_audit::AuditSkippedCode",
        expecting: "a canonical SCREAMING_SNAKE_CASE AuditSkippedCode token",
        variants: [
            BatchRankingSkipped => "BATCH_RANKING_SKIPPED",
            BufferCheckSkipped => "BUFFER_CHECK_SKIPPED",
            CleavageCheckSkipped => "CLEAVAGE_CHECK_SKIPPED",
            CofactorCheckSkipped => "COFACTOR_CHECK_SKIPPED",
            DmsSkipped => "DMS_SKIPPED",
            DnaOptimizationSkipped => "DNA_OPTIMIZATION_SKIPPED",
            EpistasisFitnessSkipped => "EPISTASIS_FITNESS_SKIPPED",
            HomomerCoevolutionSkipped => "HOMOMER_COEVOLUTION_SKIPPED",
            HostCompatibilitySkipped => "HOST_COMPATIBILITY_SKIPPED",
            MultimerPairingSkipped => "MULTIMER_PAIRING_SKIPPED",
            NativeLeaderHostUnmodeled => "NATIVE_LEADER_HOST_UNMODELED",
            NonSecSpiLeaderSkipped => "NON_SEC_SPI_LEADER_SKIPPED",
            ParentMutationsOutsideScoredDomainSkipped => "PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN_SKIPPED",
            PdbNoveltySkipped => "PDB_NOVELTY_SKIPPED",
            ShortPeptideHomologySkipped => "SHORT_PEPTIDE_HOMOLOGY_SKIPPED",
            Surface3dSkipped => "SURFACE_3D_SKIPPED",
            TemplateCaveatSkipped => "TEMPLATE_CAVEAT_SKIPPED",
            TopologyCheckSkipped => "TOPOLOGY_CHECK_SKIPPED",
            TopoDisabledByFlagSkipped => "TOPO_DISABLED_BY_FLAG_SKIPPED",
            VepDisabledByFlagSkipped => "VEP_DISABLED_BY_FLAG_SKIPPED",
            VepLengthLimitSkipped => "VEP_LENGTH_LIMIT_SKIPPED",
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn code_registries_are_sorted_disjoint_and_roundtrip() {
        assert_eq!(AuditConflictCode::ALL.len(), 29);
        assert_eq!(AuditObservationCode::ALL.len(), 46);
        assert_eq!(AuditSkippedCode::ALL.len(), 21);
        assert!(
            AuditConflictCode::WIRE_NAMES
                .windows(2)
                .all(|w| w[0] < w[1])
        );
        assert!(
            AuditObservationCode::WIRE_NAMES
                .windows(2)
                .all(|w| w[0] < w[1])
        );
        assert!(AuditSkippedCode::WIRE_NAMES.windows(2).all(|w| w[0] < w[1]));

        let mut seen = HashSet::new();
        for (idx, code) in AuditConflictCode::ALL.into_iter().enumerate() {
            assert_eq!(code as usize, idx);
            assert_eq!(AuditConflictCode::from_str_token(code.as_str()), Some(code));
            let wire = serde_json::to_string(&code).expect("serialize conflict code");
            let parsed: AuditConflictCode =
                serde_json::from_str(&wire).expect("deserialize conflict code");
            assert_eq!(parsed, code);
            let _ = code.category();
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
        for (idx, code) in AuditObservationCode::ALL.into_iter().enumerate() {
            assert_eq!(code as usize, idx);
            assert_eq!(
                AuditObservationCode::from_str_token(code.as_str()),
                Some(code)
            );
            let wire = serde_json::to_string(&code).expect("serialize observation code");
            let parsed: AuditObservationCode =
                serde_json::from_str(&wire).expect("deserialize observation code");
            assert_eq!(parsed, code);
            let _ = code.category();
            assert!(
                !code.as_str().ends_with("_SKIPPED"),
                "observation code {} must never end with _SKIPPED",
                code.as_str()
            );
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
                code.as_str().ends_with("_SKIPPED")
                    || code == AuditSkippedCode::NativeLeaderHostUnmodeled,
                "{} must end with _SKIPPED or be NATIVE_LEADER_HOST_UNMODELED",
                code.as_str()
            );
            assert!(seen.insert(code.as_str()), "duplicate {}", code.as_str());
        }
        assert_eq!(seen.len(), 96);
    }
}
