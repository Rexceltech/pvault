//! Canonical Construct Audit DTOs, Closed String-Backed Enums, and Query Specification
//! (`pvault_query::service::audit::dto`).

use crate::diagnostics::AuditDiagnosticCode;
use pvault_core::biophysics::{
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, SolubleCoreCropDto, TerminalBoundaryCapAuditDto,
};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CentroidCol1, CofactorClass, ConstructPos1, ConstructSpan1, Residue, StructureSource,
};
use pvault_query::colabfold::ParalogPairingStrategy;
use pvault_query::reader::{
    ClusterSelector, ColumnEpistasisReport, ConstructBatchRankEntry, ConstructFitnessSummary,
    EpistasisGatingMode, ViolationSeverityTier, WindowedDmsReport,
};
use pvault_query::service::ConstructRescueReportDto;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

/// Canonical zero-allocation lowercase wire serde codec for `Option<StructureSource>` mapping
/// every [`StructureSource::ALL`] variant 1-to-1 with [`StructureSource::as_str`] (`INV-SEAM-1`).
pub mod opt_structure_source_wire {
    use pvault_core::types::StructureSource;
    use serde::{Deserializer, Serializer};

    /// Parses a canonical lowercase wire token into a [`StructureSource`].
    #[inline]
    #[must_use]
    pub fn parse_wire_token(raw: &str) -> Option<StructureSource> {
        StructureSource::ALL
            .into_iter()
            .find(|src| src.as_str() == raw)
    }

    pub fn serialize<S: Serializer>(
        value: &Option<StructureSource>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(src) => serializer.serialize_some(src.as_str()),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<StructureSource>, D::Error> {
        struct OptVisitor;

        impl<'de> serde::de::Visitor<'de> for OptVisitor {
            type Value = Option<StructureSource>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("null or a canonical lowercase StructureSource token")
            }

            fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_some<D: Deserializer<'de>>(
                self,
                deserializer: D,
            ) -> Result<Self::Value, D::Error> {
                deserializer.deserialize_str(StrVisitor).map(Some)
            }
        }

        struct StrVisitor;

        impl serde::de::Visitor<'_> for StrVisitor {
            type Value = StructureSource;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a canonical lowercase StructureSource token")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                parse_wire_token(v).ok_or_else(|| {
                    E::unknown_variant(
                        v,
                        &[
                            "pdb100",
                            "afdb_swissprot",
                            "esmfold",
                            "afdb_proteome",
                            "boltz",
                            "alphafold3",
                            "custom",
                        ],
                    )
                })
            }
        }

        deserializer.deserialize_option(OptVisitor)
    }
}

macro_rules! impl_str_backed_enum_traits {
    ($ty:ty) => {
        impl std::fmt::Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl std::ops::Deref for $ty {
            type Target = str;

            #[inline]
            fn deref(&self) -> &Self::Target {
                self.as_str()
            }
        }

        impl AsRef<str> for $ty {
            #[inline]
            fn as_ref(&self) -> &str {
                self.as_str()
            }
        }

        impl PartialEq<&str> for $ty {
            #[inline]
            fn eq(&self, other: &&str) -> bool {
                self.as_str() == *other
            }
        }

        impl PartialEq<str> for $ty {
            #[inline]
            fn eq(&self, other: &str) -> bool {
                self.as_str() == other
            }
        }

        impl From<$ty> for String {
            #[inline]
            fn from(val: $ty) -> Self {
                val.as_str().to_owned()
            }
        }
    };
}

/// Soluble, zero-TM backup ortholog candidate from the same sequence cluster for one-click construct rescue.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct OrthologBackupDto {
    pub seq_id: u32,
    pub accession: String,
    pub taxon_label: String,
    pub seq_len: usize,
    pub pct_id_to_centroid: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pct_id_to_query: Option<u8>,
    pub tm_helices: u8,
    pub gravy: f32,
    pub cys_count: u16,
    pub aliphatic_index: f32,
    pub sequence: String,
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_zero_u16(v: &u16) -> bool {
    *v == 0
}

/// Compact per-domain `.p3d` template provenance for multi-domain chimera composite 3D projection
/// (`INV-D3-MULTIDOMAIN-3D-PROJECTION-4`). Omitted (`Vec::is_empty`) on single-template chains (`0 B`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProjectedDomainTemplateDto {
    pub query_span: ConstructSpan1,
    pub template_accession: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "opt_structure_source_wire"
    )]
    #[cfg_attr(feature = "schema", schemars(with = "Option<StructureSource>"))]
    pub template_source: Option<StructureSource>,
    #[cfg_attr(feature = "schema", schemars(range(max = 100)))]
    pub identity_pct: u8,
    pub mapped_residues: u16,
}

/// 3D surface hydrophobicity (`max_sap_8a` for ribbon coloring / opt-in PROSS rescue) and
/// cysteine redox (`Disulfide`, `MetalCoordinated`, `ExposedFreeThiol`) summary for a construct chain.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ChainSurfaceAuditDto {
    pub max_sap_8a: f32,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub folded_surface_residues_count: u16,
    pub disulfide_pairs: Vec<pvault_3d::DisulfideCysPairDto>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub disulfide_pairs_total_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub interchain_disulfide_cysteines_count: u16,
    pub exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub exposed_free_cysteines_total_count: u16,
    pub buried_free_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub metal_coordinated_cysteines_count: u16,
    #[serde(skip)]
    pub metal_coordinated_residues: Vec<ConstructPos1>,
    #[serde(default)]
    pub protected_interface_residues_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_accession: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "opt_structure_source_wire"
    )]
    #[cfg_attr(feature = "schema", schemars(with = "Option<StructureSource>"))]
    pub template_source: Option<StructureSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(max = 100)))]
    pub template_coverage_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub projected_domains: Vec<ProjectedDomainTemplateDto>,
}

/// Strength-ordered evidence provenance for a [`CofactorAnnotationDto`] (`INV-3`).
///
/// Niche-optimized (`size_of::<Option<CofactorProvenance>>() == 1`):
/// - `Motif1d`: sequence motif or `UniProt` text hint lacking 3D corroboration (`verified_3d == false`).
/// - `Geometry3d`: 3D-geometry-inferred apo metal coordination lacking a crystallographic ligand (`verified_3d == false`).
/// - `PdbHolo`: validated `PV3DCOF1` holo ligand observed in an experimental 3D structure (`verified_3d == true`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum CofactorProvenance {
    #[serde(rename = "motif_1d")]
    Motif1d = 1,
    #[serde(rename = "geometry_3d")]
    Geometry3d = 2,
    #[serde(rename = "pdb_holo")]
    PdbHolo = 3,
}

const _: () = assert!(core::mem::size_of::<CofactorProvenance>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CofactorProvenance>>() == 1);

impl CofactorProvenance {
    /// Returns `true` strictly when this cofactor is directly observed in an experimental holo
    /// structure (`PdbHolo`), reserving `verified_3d == true` for crystallographic `HETATM`
    /// ligands (`INV-S3B-COFACTOR-STEREOCHEM-2`).
    #[inline]
    #[must_use]
    pub const fn is_verified_3d(self) -> bool {
        matches!(self, Self::PdbHolo)
    }

    /// Returns the canonical lowercase `snake_case` wire string for this provenance tier.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Motif1d => "motif_1d",
            Self::Geometry3d => "geometry_3d",
            Self::PdbHolo => "pdb_holo",
        }
    }
}

/// Structured biological cofactor annotation synced across all 4 surfaces (CLI, MCP, Python SDK, REST/Web).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CofactorAnnotationDto {
    pub label: String,
    pub cofactor_class: CofactorClass,
    pub provenance: CofactorProvenance,
    pub verified_3d: bool,
    /// Expressed-construct 1-based residue span of the coordinating pocket when localized in 3D
    /// (`PdbHolo` / `Geometry3d`) on per-chain [`ChainViabilityDto::cofactors`]; strictly omitted
    /// (`None`) on complex-level [`ConstructAuditReportDto::cofactors`] (`P1-5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding_span: Option<ConstructSpan1>,
    /// Sorted ascending, deduplicated 1-based chain IDs carrying this cofactor on complex-level
    /// [`ConstructAuditReportDto::cofactors`]; omitted (`0 B`) on per-chain [`ChainViabilityDto::cofactors`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chain_ids: Vec<u32>,
}

/// Typed point substitution applied to a synthesized construct variant, strictly anchored in
/// **full expressed-construct 1-based coordinates** (`ConstructPos1`, `INV-SEAM-1`, `INV-SEAM-6`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VariantMutationDto {
    pub expressed_pos: ConstructPos1,
    pub wt: Residue,
    pub alt: Residue,
}

const _: () = assert!(core::mem::size_of::<VariantMutationDto>() == 4);

impl VariantMutationDto {
    /// Formats this substitution in compact canonical short notation (e.g., `"C42S"`, `"E183A"`)
    /// using full expressed-construct 1-based numbering.
    #[inline]
    #[must_use]
    pub fn to_hgvs_short(self) -> String {
        format!(
            "{}{}{}",
            self.wt.to_char(),
            self.expressed_pos.get(),
            self.alt.to_char()
        )
    }
}

impl std::fmt::Display for VariantMutationDto {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}{}{}",
            self.wt.to_char(),
            self.expressed_pos.get(),
            self.alt.to_char()
        )
    }
}

/// Ready-to-order synthesized construct variant generated by the `RM-116` Variant Panel Compiler.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SynthesizedConstructVariantDto {
    pub variant_id: String,
    pub label: String,
    pub rationale: String,
    pub crop_span: ConstructSpan1,
    /// Cleaved mature biophysical evaluation span when distinct from `crop_span` (e.g., when a
    /// retained native secretory signal peptide or cleavable tag is present on the cloneable
    /// construct); omitted when equal to `crop_span` (`P1-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_span: Option<ConstructSpan1>,
    pub mutations_applied: Vec<VariantMutationDto>,
    pub mutation_count: u16,
    pub predicted_delta_sap_8a: f32,
    pub mw_da: f32,
    pub isoelectric_point: f32,
    pub net_charge_ph74: f32,
    pub gravy: f32,
    pub delta_gravy: f32,
    pub remaining_exposed_free_cys: u8,
    pub sequence: String,
    pub fasta_snippet: String,
}

impl ChainViabilityDto {
    /// Returns the raw expressed-frame cleavage profile in unit tests (panics on rejected chains).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn cp(&self) -> &CleavageMatureProfileDto {
        self.cleavage_profile
            .as_ref()
            .expect("cleavage_profile present on valid chain")
    }

    /// Returns the raw buffer audit in unit tests (panics on rejected chains).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn buf(&self) -> &IsoelectricBufferAuditDto {
        self.buffer_audit
            .as_ref()
            .expect("buffer_audit present on valid chain")
    }

    /// Returns the terminal boundary-cap audit in unit tests (panics on rejected chains).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn cap(&self) -> &TerminalBoundaryCapAuditDto {
        self.boundary_cap_audit
            .as_ref()
            .expect("boundary_cap_audit present on valid chain")
    }

    /// Returns the soluble-core crop report in unit tests (panics on rejected chains).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn crop(&self) -> &SolubleCoreCropDto {
        self.soluble_core_crop
            .as_ref()
            .expect("soluble_core_crop present on valid chain")
    }
}

/// Experimental PDB quaternary/monomeric novelty tier (`INV-AUDIT-PARITY-3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConstructNoveltyStatus {
    AlreadySolved,
    HomologComplexKnown,
    NovelComplex,
    NovelMonomer,
    #[default]
    None,
}

impl ConstructNoveltyStatus {
    /// Returns the canonical lowercase `snake_case` wire string for this novelty status.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AlreadySolved => "already_solved",
            Self::HomologComplexKnown => "homolog_complex_known",
            Self::NovelComplex => "novel_complex",
            Self::NovelMonomer => "novel_monomer",
            Self::None => "none",
        }
    }
}

impl_str_backed_enum_traits!(ConstructNoveltyStatus);

/// Conserved column defect classification (`Deleted` vs. `Substituted`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConstructDefectKind {
    Deleted,
    Substituted,
}

impl ConstructDefectKind {
    /// Returns the canonical lowercase `snake_case` wire string for this column defect kind.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deleted => "deleted",
            Self::Substituted => "substituted",
        }
    }
}

impl_str_backed_enum_traits!(ConstructDefectKind);

/// One-click remediation action kind emitted on [`ConstructDiagnosticItemDto`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticActionKind {
    CropCore,
    StripSignal,
    SwitchIntent,
    ApplyPross,
    SwapOrtholog,
    OpenPdb,
    CropSolubleCore,
}

impl DiagnosticActionKind {
    /// Returns the canonical lowercase `snake_case` wire string for this remediation action kind.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CropCore => "crop_core",
            Self::StripSignal => "strip_signal",
            Self::SwitchIntent => "switch_intent",
            Self::ApplyPross => "apply_pross",
            Self::SwapOrtholog => "swap_ortholog",
            Self::OpenPdb => "open_pdb",
            Self::CropSolubleCore => "crop_soluble_core",
        }
    }

    /// Parses a wire string token into a typed [`DiagnosticActionKind`].
    #[inline]
    #[must_use]
    pub fn from_str_token(raw: &str) -> Option<Self> {
        match raw {
            "crop_core" => Some(Self::CropCore),
            "strip_signal" => Some(Self::StripSignal),
            "switch_intent" => Some(Self::SwitchIntent),
            "apply_pross" => Some(Self::ApplyPross),
            "swap_ortholog" => Some(Self::SwapOrtholog),
            "open_pdb" => Some(Self::OpenPdb),
            "crop_soluble_core" => Some(Self::CropSolubleCore),
            _ => None,
        }
    }
}

impl_str_backed_enum_traits!(DiagnosticActionKind);

/// Conserved MSA or cofactor-contact column defect detected on a construct chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructColumnViolationDto {
    pub centroid_col_1based: CentroidCol1,
    pub conserved_residue: String,
    pub shannon_entropy_bits: f32,
    pub clade_occupancy: f32,
    #[serde(default)]
    pub in_cofactor_contact: bool,
    pub defect_kind: ConstructDefectKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_pos_1based: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_residue: Option<String>,
    #[serde(skip)]
    pub severity_tier: ViolationSeverityTier,
}

/// Provenance source for a resolved construct domain span (`INV-SCHEMATIC-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConstructDomainSource {
    PfamPdom = 1,
    Domak3d = 2,
}

const _: () = assert!(core::mem::size_of::<ConstructDomainSource>() == 1);

/// Conservative, provenance-badged 1-based domain span in the expressed construct frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructDomainSpanDto {
    pub span: ConstructSpan1,
    pub source: ConstructDomainSource,
    pub label: String,
}

/// Exact point substitution relative to a high-identity (`>= 90%`, `<= 8` substitutions,
/// ungapped core) matched vault reference (`INV-SCHEMATIC-3`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructTemplateMutationDto {
    pub pos_1based: ConstructPos1,
    pub ref_residue: char,
    pub alt_residue: char,
    pub hgvs_short: String,
}

/// Per-chain biophysics, wet-lab developability, topology, 3D surface, evolutionary fitness, and ortholog-rescue assessment.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ChainViabilityDto {
    pub chain_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identical_to_chain_id: Option<u32>,
    pub header: String,
    pub seq_len: usize,
    pub matched_accession: Option<String>,
    pub matched_seq_id: Option<u32>,
    pub cluster_id: Option<u32>,
    pub family_name: Option<String>,
    pub neff: f32,
    pub homolog_count: usize,
    pub has_signal_peptide: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal_peptide_provenance: Option<pvault_core::biophysics::SignalPeptideProvenance>,
    pub signal_peptide_cleavage_pos: Option<ConstructPos1>,
    pub tm_helices: u8,
    pub coiled_coils: u8,
    pub longest_idr: u16,
    pub max_hydro_19: f32,
    pub gravy: f32,
    pub cys_count: u16,
    pub aliphatic_index: f32,
    pub net_charge_ph74: f32,
    /// Hebditch et al. (2017) *Bioinformatics* `Protein-Sol` scaled *E. coli* cytosolic solubility
    /// score (`0.0..=1.0`, population average `0.45`), populated strictly under
    /// [`ConstructCompartmentIntent::Cytosolic`] when the mature polypeptide has `>= 20` residues.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protein_sol_score: Option<f32>,
    pub status: ConstructPreFlightStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub liability_motifs: Vec<String>,
    pub compartment_hints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactors: Vec<CofactorAnnotationDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backup_orthologs: Vec<OrthologBackupDto>,
    /// Pre-/post-cleavage biophysical profile; omitted (`None`) on short-circuit rejected chains (`P1-9`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleavage_profile: Option<CleavageMatureProfileDto>,
    /// Isoelectric precipitation / pH 7.40 solubility buffer audit; omitted (`None`) on short-circuit rejected chains (`P1-9`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buffer_audit: Option<IsoelectricBufferAuditDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cropped_buffer_audit: Option<IsoelectricBufferAuditDto>,
    /// N/C-terminal boundary-cap audit; omitted (`None`) on short-circuit rejected chains (`P1-9`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_cap_audit: Option<TerminalBoundaryCapAuditDto>,
    /// Soluble-core cropping recommendation; omitted (`None`) on short-circuit rejected chains (`P1-9`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soluble_core_crop: Option<SolubleCoreCropDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub domains: Vec<ConstructDomainSpanDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub template_mutations: Vec<ConstructTemplateMutationDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub putative_nglyc_positions: Vec<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inter_domain_linkers: Vec<InterDomainLinkerAuditDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recommended_variants: Vec<SynthesizedConstructVariantDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub violations: Vec<ConstructColumnViolationDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_fitness: Option<ConstructFitnessSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_audit: Option<ChainSurfaceAuditDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_rescue: Option<ConstructRescueReportDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistasis_gating_mode: Option<EpistasisGatingMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistasis: Option<ColumnEpistasisReport>,
}

/// 1-to-1 assignment of a 1-based query subunit (`query_chain_id`) onto an experimental PDB template chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PdbSubunitMappingDto {
    pub query_chain_id: u32,
    pub pdb_chain: String,
    pub template_accession: String,
    pub pct_id_1d: u8,
    pub cov_query: u8,
    pub tm_score: f32,
}

/// Experimental PDB assembly shared across query chains (co-complex novelty check).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SharedPdbAssemblyDto {
    pub pdb_id: String,
    pub subunit_mappings: Vec<PdbSubunitMappingDto>,
    pub max_pct_id_1d: u8,
    #[serde(default)]
    pub max_cov_query: u8,
    pub max_tm_score: f32,
}

/// Structured table row emitted in [`ConstructAuditReportDto::diagnostics`] or
/// [`ConstructAuditReportDto::post_crop_diagnostics`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructDiagnosticItemDto {
    pub severity: ConstructDiagnosticSeverity,
    pub category: ConstructDiagnosticCategory,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_header: Option<String>,
    /// Sorted ascending, deduplicated 1-based chain IDs referenced by multi-chain complex
    /// diagnostics (`INV-SEAM-7`); omitted (`0 B`) on single-chain diagnostics.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chain_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span: Option<ConstructSpan1>,
    pub code: AuditDiagnosticCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remediation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_kind: Option<DiagnosticActionKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_payload: Option<String>,
}

impl ConstructDiagnosticItemDto {
    /// Returns `true` iff this diagnostic applies to 1-based `chain_id` either directly via
    /// `self.chain_id` or as a multi-chain complex diagnostic via `self.chain_ids` (`P1-1`).
    #[inline]
    #[must_use]
    pub fn affects_chain(&self, chain_id: u32) -> bool {
        self.chain_id == Some(chain_id) || self.chain_ids.contains(&chain_id)
    }

    /// Constructs a chain-scoped diagnostic row.
    #[inline]
    #[must_use]
    pub fn for_chain(
        chain: &ChainViabilityDto,
        severity: ConstructDiagnosticSeverity,
        category: ConstructDiagnosticCategory,
        span: Option<ConstructSpan1>,
        code: AuditDiagnosticCode,
        message: String,
    ) -> Self {
        Self {
            severity,
            category,
            chain_id: Some(chain.chain_id),
            chain_header: Some(chain.header.clone()),
            chain_ids: Vec::new(),
            span,
            code,
            message,
            remediation: None,
            action_kind: None,
            action_payload: None,
        }
    }

    /// Constructs a chain-scoped input-validation diagnostic before [`ChainViabilityDto`] assembly.
    #[inline]
    #[must_use]
    pub fn for_chain_header(
        chain_id: Option<u32>,
        header: &str,
        severity: ConstructDiagnosticSeverity,
        category: ConstructDiagnosticCategory,
        span: Option<ConstructSpan1>,
        code: AuditDiagnosticCode,
        message: String,
    ) -> Self {
        Self {
            severity,
            category,
            chain_id,
            chain_header: Some(header.to_owned()),
            chain_ids: Vec::new(),
            span,
            code,
            message,
            remediation: None,
            action_kind: None,
            action_payload: None,
        }
    }

    /// Constructs an assembly/report-scoped diagnostic row (`chain_id: None`).
    #[inline]
    #[must_use]
    pub fn for_complex(
        severity: ConstructDiagnosticSeverity,
        category: ConstructDiagnosticCategory,
        code: AuditDiagnosticCode,
        message: String,
    ) -> Self {
        Self {
            severity,
            category,
            chain_id: None,
            chain_header: None,
            chain_ids: Vec::new(),
            span: None,
            code,
            message,
            remediation: None,
            action_kind: None,
            action_payload: None,
        }
    }

    /// Attaches normalized (non-zero, ascending, deduplicated) 1-based chain IDs referenced by
    /// this complex diagnostic (`INV-SEAM-7`).
    #[inline]
    #[must_use]
    pub fn with_chain_ids(mut self, mut chain_ids: Vec<u32>) -> Self {
        chain_ids.retain(|&id| id > 0);
        chain_ids.sort_unstable();
        chain_ids.dedup();
        self.chain_ids = chain_ids;
        self
    }

    /// Attaches optional remediation prose.
    #[inline]
    #[must_use]
    pub fn with_remediation(mut self, remediation: impl Into<String>) -> Self {
        self.remediation = Some(remediation.into());
        self
    }

    /// Attaches optional remediation prose from an `Option<String>`.
    #[inline]
    #[must_use]
    pub fn with_opt_remediation(mut self, remediation: Option<String>) -> Self {
        self.remediation = remediation;
        self
    }

    /// Attaches a typed one-click remediation action and payload.
    #[inline]
    #[must_use]
    pub fn with_action(mut self, kind: DiagnosticActionKind, payload: impl Into<String>) -> Self {
        self.action_kind = Some(kind);
        self.action_payload = Some(payload.into());
        self
    }

    /// Attaches an optional action kind and payload pair.
    #[inline]
    #[must_use]
    pub fn with_opt_action(
        mut self,
        kind: Option<DiagnosticActionKind>,
        payload: Option<String>,
    ) -> Self {
        self.action_kind = kind;
        self.action_payload = payload;
        self
    }
}

/// Unified Pre-Flight Construct Audit report returned across REST, CLI, MCP, Python SDK, and Web Workbench.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructAuditReportDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub status: ConstructPreFlightStatus,
    pub error_count: usize,
    pub warning_count: usize,
    pub info_count: usize,
    pub skipped_count: usize,
    pub pass_count: usize,
    pub intent: ConstructCompartmentIntent,
    pub novelty_status: ConstructNoveltyStatus,
    pub paired_species_count: usize,
    pub operon_pair_count: usize,
    pub compartment_conflict: bool,
    pub compartment_summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactors: Vec<CofactorAnnotationDto>,
    pub shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    pub diagnostics: Vec<ConstructDiagnosticItemDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub post_crop_diagnostics: Vec<ConstructDiagnosticItemDto>,
    pub chains: Vec<ChainViabilityDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_leaderboard: Option<Vec<ConstructBatchRankEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dms_window: Option<WindowedDmsReport>,
}

/// Alias preserving type-name ergonomics inside [`pvault_query::service::ColabFoldArchiveBundle`].
pub type ComplexViabilityReportDto = ConstructAuditReportDto;

/// Cohesive domain query specification for [`pvault_query::service::VaultService::audit_construct`].
#[derive(Clone, Debug)]
pub struct ConstructAuditQuery<'a> {
    pub fasta_or_seq: &'a str,
    pub vault_name: Option<&'a str>,
    pub cluster_selector: Option<ClusterSelector<'a>>,
    pub candidate_seqs: Option<&'a RoaringBitmap>,
    pub intent: ConstructCompartmentIntent,
    pub pairing_strategy: ParalogPairingStrategy,
    pub pass_mode: HomologSearchPassMode,
    pub max_active_cols: usize,
    pub top_k: usize,
    pub dms_top_k: Option<usize>,
    pub include_epistasis: bool,
    pub include_rescue: bool,
    pub batch_construct_seqs: Option<&'a [String]>,
    pub dms_span: Option<ConstructSpan1>,
}

/// Default active-column budget (`2..=64`) for hoisted APC epistasis construction.
pub const DEFAULT_MAX_ACTIVE_COLS: usize = 48;

impl<'a> ConstructAuditQuery<'a> {
    /// Default active-column budget (`2..=64`) for hoisted APC epistasis construction.
    pub const DEFAULT_MAX_ACTIVE_COLS: usize = DEFAULT_MAX_ACTIVE_COLS;

    /// Constructs a default fast pre-flight [`ConstructAuditQuery`] for `fasta_or_seq`.
    #[must_use]
    pub const fn new(fasta_or_seq: &'a str) -> Self {
        Self {
            fasta_or_seq,
            vault_name: None,
            cluster_selector: None,
            candidate_seqs: None,
            intent: ConstructCompartmentIntent::Cytosolic,
            pairing_strategy: ParalogPairingStrategy::BestIdentity,
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            max_active_cols: Self::DEFAULT_MAX_ACTIVE_COLS,
            top_k: 16,
            dms_top_k: None,
            include_epistasis: false,
            include_rescue: false,
            batch_construct_seqs: None,
            dms_span: None,
        }
    }

    /// Attaches the canonical vault label for vault-aware remediation diagnostics.
    #[inline]
    #[must_use]
    pub const fn with_vault_name(mut self, vault_name: &'a str) -> Self {
        self.vault_name = Some(vault_name);
        self
    }
}
