//! Canonical Construct Audit DTOs, Closed String-Backed Enums, and Query Specification
//! (`pvault_query::service::audit::dto`).

use crate::diagnostics::{AuditIssueCode, AuditPassCode, AuditSkippedCode};
use pvault_core::biophysics::{
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructPreFlightStatus, EffectiveExpressionHost, ExpressionHost, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, SolubleCoreCropDto, TerminalBoundaryCapAuditDto,
};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    CentroidCol1, ClusterId, CofactorClass, ConstructPos1, ConstructSpan1, P3dChainId, Residue,
    SeqId, StructureSource,
};
use pvault_query::colabfold::ParalogPairingStrategy;
use pvault_query::reader::{
    BatchLeaderboardMeta, ClusterSelector, ColumnEpistasisReport, ConstructBatchRankEntry,
    ConstructFitnessSummary, EpistasisGatingMode, ViolationSeverityTier, WindowedDmsReport,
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

/// Detail verbosity tier controlling Construct Audit wire projection across all 4 surfaces
/// (`INV-AUDIT-WIRE-NORM-1`). Niche-optimized (`size_of::<Option<AuditDetailLevel>>() == 1`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AuditDetailLevel {
    /// Executive overview omitting heavy per-chain sub-audits, raw sequences, and titration curves.
    Summary = 1,
    /// Full normalized actionable audit omitting raw variant/ortholog sequences, curves (unless
    /// requested), and clean-default sub-audit boilerplate.
    #[default]
    Standard = 2,
    /// Complete lossless audit including variant `sequence`/`fasta_snippet`, backup ortholog
    /// `sequence`, full `mature_n_degron`, and 17-point titration curves (unless disabled).
    Full = 3,
}

const _: () = assert!(core::mem::size_of::<AuditDetailLevel>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditDetailLevel>>() == 1);

impl AuditDetailLevel {
    /// Returns the canonical lowercase `snake_case` wire string for this detail tier.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Summary => "summary",
            Self::Standard => "standard",
            Self::Full => "full",
        }
    }

    /// Parses a canonical wire string token into an [`AuditDetailLevel`].
    #[inline]
    #[must_use]
    pub fn from_str_token(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "summary" => Some(Self::Summary),
            "standard" => Some(Self::Standard),
            "full" => Some(Self::Full),
            _ => None,
        }
    }
}

impl_str_backed_enum_traits!(AuditDetailLevel);

/// Actionable issue severity emitted in [`ConstructAuditReportDto::issues`] and
/// [`PostCropDeltaDto::issues`], making `Pass` and `Skipped` structurally unrepresentable inside
/// `issues[]` (`INV-AUDIT-CHECKS-ISSUES-2`, `size_of::<Option<AuditIssueSeverity>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AuditIssueSeverity {
    Info = 1,
    Warning = 2,
    Error = 3,
}

const _: () = assert!(core::mem::size_of::<AuditIssueSeverity>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditIssueSeverity>>() == 1);

impl AuditIssueSeverity {
    /// Returns the canonical lowercase `snake_case` wire string for this issue severity.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

impl_str_backed_enum_traits!(AuditIssueSeverity);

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
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub tm_helices: u8,
    pub gravy: f32,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub cys_count: u16,
    pub aliphatic_index: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_false(v: &bool) -> bool {
    !*v
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_zero_u16(v: &u16) -> bool {
    *v == 0
}

#[inline]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &T signature"
)]
const fn is_zero_usize(v: &usize) -> bool {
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disulfide_pairs: Vec<pvault_3d::DisulfideCysPairDto>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub disulfide_pairs_total_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub interchain_disulfide_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub exposed_free_cysteines_total_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub buried_free_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub metal_coordinated_cysteines_count: u16,
    #[serde(skip)]
    pub metal_coordinated_residues: Vec<ConstructPos1>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    /// Internal glass-box Bayesian posterior carrier (`RM-128` Phase 2B; never serialized on wire).
    #[serde(skip)]
    #[cfg_attr(feature = "schema", schemars(skip))]
    pub(crate) bayesian_posterior: Option<pvault_core::biophysics::CofactorBayesianPosterior>,
}

impl CofactorAnnotationDto {
    /// Constructs a [`CofactorAnnotationDto`] with empty `binding_span`, empty `chain_ids`, and
    /// no internal Bayesian posterior carrier.
    #[must_use]
    pub fn new(
        label: impl Into<String>,
        cofactor_class: CofactorClass,
        provenance: CofactorProvenance,
        verified_3d: bool,
    ) -> Self {
        Self {
            label: label.into(),
            cofactor_class,
            provenance,
            verified_3d,
            binding_span: None,
            chain_ids: Vec::new(),
            bayesian_posterior: None,
        }
    }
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

/// Closed 1-byte kind identifier for synthesized construct variants emitted by the `RM-116`
/// Variant Panel Compiler (`INV-AUDIT-STAGE-SSOT-4`). Preserves exact `snake_case` wire strings.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SynthesizedVariantKind {
    WtCroppedCore = 1,
    CysScrubbed = 2,
    ProssConservative = 3,
    ProssAggressive = 4,
    SerpCrystallography = 5,
}

const _: () = assert!(core::mem::size_of::<SynthesizedVariantKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SynthesizedVariantKind>>() == 1);

impl SynthesizedVariantKind {
    /// Returns the canonical lowercase `snake_case` wire string for this variant kind.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WtCroppedCore => "wt_cropped_core",
            Self::CysScrubbed => "cys_scrubbed",
            Self::ProssConservative => "pross_conservative",
            Self::ProssAggressive => "pross_aggressive",
            Self::SerpCrystallography => "serp_crystallography",
        }
    }
}

impl_str_backed_enum_traits!(SynthesizedVariantKind);

/// Ready-to-order synthesized construct variant generated by the `RM-116` Variant Panel Compiler.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SynthesizedConstructVariantDto {
    pub variant_id: SynthesizedVariantKind,
    pub label: String,
    pub rationale: String,
    pub crop_span: ConstructSpan1,
    /// Cleaved mature biophysical evaluation span when distinct from `crop_span` (e.g., when a
    /// retained native secretory signal peptide or cleavable tag is present on the cloneable
    /// construct); omitted when equal to `crop_span` (`P1-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mature_span: Option<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mutations_applied: Vec<VariantMutationDto>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub mutation_count: u16,
    pub predicted_delta_sap_8a: f32,
    pub mw_da: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monoisotopic_mw_da: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_mw_da: Option<f64>,
    pub isoelectric_point: f32,
    pub net_charge_ph74: f32,
    pub gravy: f32,
    pub delta_gravy: f32,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub remaining_exposed_free_cys: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fasta_snippet: Option<String>,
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

/// One-click remediation action kind emitted on [`AuditIssueDto`].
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

/// Typed internal remediation action avoiding `"start:end"` string formatting and `.split_once(':')`
/// reparsing across emitters and `coherence.rs` (`INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DiagnosticAction {
    StripSignal(ConstructSpan1),
    CropCore(ConstructSpan1),
    CropSolubleCore(ConstructSpan1),
    SwitchIntent(ConstructCompartmentIntent),
    ApplyPross(String),
    SwapOrtholog(String),
    OpenPdb([u8; 4]),
}

impl DiagnosticAction {
    /// Serializes this typed action into the canonical wire `(action_kind, action_payload)` pair.
    #[must_use]
    pub(crate) fn into_wire_parts(self) -> (DiagnosticActionKind, String) {
        match self {
            Self::StripSignal(span) => (
                DiagnosticActionKind::StripSignal,
                format!("{}:{}", span.start_1based(), span.end_1based()),
            ),
            Self::CropCore(span) => (
                DiagnosticActionKind::CropCore,
                format!("{}:{}", span.start_1based(), span.end_1based()),
            ),
            Self::CropSolubleCore(span) => (
                DiagnosticActionKind::CropSolubleCore,
                format!("{}:{}", span.start_1based(), span.end_1based()),
            ),
            Self::SwitchIntent(intent) => (
                DiagnosticActionKind::SwitchIntent,
                intent.as_str().to_owned(),
            ),
            Self::ApplyPross(payload) => (DiagnosticActionKind::ApplyPross, payload),
            Self::SwapOrtholog(acc) => (DiagnosticActionKind::SwapOrtholog, acc),
            Self::OpenPdb(pdb_id) => {
                let s = std::str::from_utf8(&pdb_id).unwrap_or("0000").to_owned();
                (DiagnosticActionKind::OpenPdb, s)
            }
        }
    }

    /// Parses a wire `(action_kind, action_payload)` pair back into a typed [`DiagnosticAction`].
    #[must_use]
    pub(crate) fn parse_wire(kind: DiagnosticActionKind, payload: &str) -> Option<Self> {
        let parse_span = |raw: &str| -> Option<ConstructSpan1> {
            let (s_raw, e_raw) = raw.split_once(':')?;
            let s = s_raw.parse::<u16>().ok()?;
            let e = e_raw.parse::<u16>().ok()?;
            ConstructSpan1::from_raw_1based(s, e)
        };
        match kind {
            DiagnosticActionKind::StripSignal => parse_span(payload).map(Self::StripSignal),
            DiagnosticActionKind::CropCore => parse_span(payload).map(Self::CropCore),
            DiagnosticActionKind::CropSolubleCore => parse_span(payload).map(Self::CropSolubleCore),
            DiagnosticActionKind::SwitchIntent => {
                match payload.trim().to_ascii_lowercase().as_str() {
                    "cytosolic" => Some(Self::SwitchIntent(ConstructCompartmentIntent::Cytosolic)),
                    "secreted" => Some(Self::SwitchIntent(ConstructCompartmentIntent::Secreted)),
                    "membrane" => Some(Self::SwitchIntent(ConstructCompartmentIntent::Membrane)),
                    _ => None,
                }
            }
            DiagnosticActionKind::ApplyPross => Some(Self::ApplyPross(payload.to_owned())),
            DiagnosticActionKind::SwapOrtholog => Some(Self::SwapOrtholog(payload.to_owned())),
            DiagnosticActionKind::OpenPdb => {
                let b = payload.trim().as_bytes();
                (b.len() == 4 && b.iter().all(u8::is_ascii_alphanumeric))
                    .then(|| Self::OpenPdb([b[0], b[1], b[2], b[3]]))
            }
        }
    }

    /// Constructs [`Self::OpenPdb`] from a 4-character ASCII PDB identifier.
    #[must_use]
    pub(crate) fn open_pdb_from_str(pdb_id: &str) -> Option<Self> {
        let b = pdb_id.trim().as_bytes();
        (b.len() == 4 && b.iter().all(u8::is_ascii_alphanumeric))
            .then(|| Self::OpenPdb([b[0], b[1], b[2], b[3]]))
    }
}

/// Non-primary domain cluster provenance stamped onto a [`ConstructColumnViolationDto`]
/// whenever a multi-domain cover violation originates from a cluster distinct from the
/// chain's primary `cluster_id` (`RW-20`, `INV-PR4-DOMAIN-ATTR-3`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DomainAttributionDto {
    pub cluster_id: pvault_core::types::ClusterId,
    pub label: String,
}

/// Conserved MSA or cofactor-contact column defect detected on a construct chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructColumnViolationDto {
    pub centroid_col_1based: CentroidCol1,
    pub conserved_residue: Residue,
    pub shannon_entropy_bits: f32,
    pub clade_occupancy: f32,
    #[serde(default, skip_serializing_if = "is_false")]
    pub in_cofactor_contact: bool,
    pub defect_kind: ConstructDefectKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_pos_1based: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_residue: Option<Residue>,
    /// Non-primary domain cluster provenance (`None` and omitted on wire when originating from
    /// the chain's primary cluster; `INV-PR4-DOMAIN-ATTR-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain_attribution: Option<DomainAttributionDto>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_accession: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_seq_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neff: Option<f32>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub homolog_count: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub has_signal_peptide: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal_peptide_provenance: Option<pvault_core::biophysics::SignalPeptideProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal_peptide_cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub tm_helices: u8,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub coiled_coils: u8,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub longest_idr: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_hydro_19: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gravy: Option<f32>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub cys_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aliphatic_index: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net_charge_ph74: Option<f32>,
    /// Hebditch et al. (2017) *Bioinformatics* `Protein-Sol` scaled *E. coli* cytosolic solubility
    /// score (`0.0..=1.0`, population average `0.45`), populated strictly under
    /// [`ConstructCompartmentIntent::Cytosolic`] when the mature polypeptide has `>= 20` residues.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protein_sol_score: Option<f32>,
    /// Primary 3D template accession surfaced in `Summary` mode when `surface_audit` is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_template: Option<String>,
    pub status: ConstructPreFlightStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub liability_motifs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compartment_hints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactors: Vec<CofactorAnnotationDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backup_orthologs: Vec<OrthologBackupDto>,
    /// Pre-/post-cleavage biophysical profile; omitted (`None`) on short-circuit rejected chains
    /// (`P1-9`), homomer stubs (`INV-AUDIT-HOMOMER-STUB-3`), or clean untagged chains in `Standard`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleavage_profile: Option<CleavageMatureProfileDto>,
    /// Exact `f64` neutral monoisotopic/average mass, Hill formula, and LC-MS state deltas (`RM-136`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_mass: Option<pvault_core::biophysics::ConstructExactMassProfileDto>,
    /// Isoelectric precipitation / pH 7.40 solubility buffer audit; omitted (`None`) on short-circuit
    /// rejected chains (`P1-9`) or homomer stubs (`INV-AUDIT-HOMOMER-STUB-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buffer_audit: Option<IsoelectricBufferAuditDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cropped_buffer_audit: Option<IsoelectricBufferAuditDto>,
    /// N/C-terminal boundary-cap audit; omitted (`None`) on short-circuit rejected chains (`P1-9`),
    /// homomer stubs, or defect-free chains in `Standard`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_cap_audit: Option<TerminalBoundaryCapAuditDto>,
    /// Soluble-core cropping recommendation; omitted (`None`) on short-circuit rejected chains
    /// (`P1-9`), homomer stubs, or uncropped no-op chains in `Standard`.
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

impl ChainViabilityDto {
    /// Projects a sequence-identical homomer copy (`identical_to_chain_id.is_some()`) into a
    /// compact wire stub carrying strictly `{ chain_id, identical_to_chain_id, header, seq_len,
    /// status }` (`INV-AUDIT-HOMOMER-STUB-3`).
    #[must_use]
    pub fn to_homomer_stub(&self) -> Self {
        Self {
            chain_id: self.chain_id,
            identical_to_chain_id: self.identical_to_chain_id,
            header: self.header.clone(),
            seq_len: self.seq_len,
            matched_accession: None,
            matched_seq_id: None,
            cluster_id: None,
            family_name: None,
            neff: None,
            homolog_count: 0,
            has_signal_peptide: false,
            signal_peptide_provenance: None,
            signal_peptide_cleavage_pos: None,
            tm_helices: 0,
            coiled_coils: 0,
            longest_idr: 0,
            max_hydro_19: None,
            gravy: None,
            cys_count: 0,
            aliphatic_index: None,
            net_charge_ph74: None,
            protein_sol_score: None,
            primary_template: None,
            status: self.status,
            liability_motifs: Vec::new(),
            compartment_hints: Vec::new(),
            cofactors: Vec::new(),
            backup_orthologs: Vec::new(),
            cleavage_profile: None,
            exact_mass: None,
            buffer_audit: None,
            cropped_buffer_audit: None,
            boundary_cap_audit: None,
            soluble_core_crop: None,
            domains: Vec::new(),
            template_mutations: Vec::new(),
            putative_nglyc_positions: Vec::new(),
            inter_domain_linkers: Vec::new(),
            recommended_variants: Vec::new(),
            violations: Vec::new(),
            construct_fitness: None,
            surface_audit: None,
            construct_rescue: None,
            epistasis_gating_mode: None,
            epistasis: None,
        }
    }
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subunit_mappings: Vec<PdbSubunitMappingDto>,
    pub max_pct_id_1d: u8,
    #[serde(default)]
    pub max_cov_query: u8,
    pub max_tm_score: f32,
}

/// Fact-normalized actionable construct audit issue (`Error | Warning | Info`) emitted on
/// [`ConstructAuditReportDto::issues`] and [`PostCropDeltaDto::issues`] (`INV-AUDIT-CHECKS-ISSUES-2`,
/// `INV-AUDIT-STAGE-SSOT-4`).
///
/// Redundant chain headers are omitted; consumers resolve `header` via `chain_id` lookup into
/// [`ConstructAuditReportDto::chains`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AuditIssueDto {
    pub severity: AuditIssueSeverity,
    pub category: ConstructDiagnosticCategory,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<u32>,
    /// Sorted ascending, deduplicated 1-based chain IDs referenced by multi-chain complex
    /// issues (`INV-SEAM-7`); omitted (`0 B`) on single-chain issues.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chain_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span: Option<ConstructSpan1>,
    pub code: AuditIssueCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remediation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_kind: Option<DiagnosticActionKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_payload: Option<String>,
    /// Empirically calibrated posterior probability in `[0.0, 1.0]` for probabilistic diagnostics
    /// passing `INV-AUDIT-BAYESIAN-CALIBRATION-1` (strictly omitted on deterministic checks and
    /// Option 1 abstained models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_probability: Option<f32>,
    /// Compact glass-box additive log-odds evidence ledger (`1..=4` terms) for probabilistic
    /// diagnostics (`RM-128` Phase 2B; strictly empty/omitted on deterministic checks).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_terms: Vec<pvault_core::biophysics::DiagnosticEvidenceTermDto>,
}

impl AuditIssueDto {
    /// Returns `true` iff this issue applies to 1-based `chain_id` either directly via
    /// `self.chain_id` or as a multi-chain complex issue via `self.chain_ids`.
    #[inline]
    #[must_use]
    pub fn affects_chain(&self, chain_id: u32) -> bool {
        self.chain_id == Some(chain_id) || self.chain_ids.contains(&chain_id)
    }

    /// Constructs a chain-scoped actionable issue.
    #[inline]
    #[must_use]
    pub fn for_chain(
        chain_id: u32,
        severity: AuditIssueSeverity,
        category: ConstructDiagnosticCategory,
        span: Option<ConstructSpan1>,
        code: AuditIssueCode,
        message: String,
    ) -> Self {
        Self {
            severity,
            category,
            chain_id: Some(chain_id),
            chain_ids: Vec::new(),
            span,
            code,
            message,
            remediation: None,
            action_kind: None,
            action_payload: None,
            posterior_probability: None,
            evidence_terms: Vec::new(),
        }
    }

    /// Constructs an assembly/report-scoped actionable issue (`chain_id: None`).
    #[inline]
    #[must_use]
    pub fn for_complex(
        severity: AuditIssueSeverity,
        category: ConstructDiagnosticCategory,
        code: AuditIssueCode,
        message: String,
    ) -> Self {
        Self {
            severity,
            category,
            chain_id: None,
            chain_ids: Vec::new(),
            span: None,
            code,
            message,
            remediation: None,
            action_kind: None,
            action_payload: None,
            posterior_probability: None,
            evidence_terms: Vec::new(),
        }
    }

    /// Attaches normalized (non-zero, ascending, deduplicated) 1-based chain IDs referenced by
    /// this complex issue.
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

    /// Attaches a typed internal [`DiagnosticAction`] serialized onto the wire fields.
    #[inline]
    #[must_use]
    pub(crate) fn with_typed_action(mut self, action: DiagnosticAction) -> Self {
        let (kind, payload) = action.into_wire_parts();
        self.action_kind = Some(kind);
        self.action_payload = Some(payload);
        self
    }

    /// Attaches an optional typed internal [`DiagnosticAction`].
    #[inline]
    #[must_use]
    pub(crate) fn with_opt_typed_action(self, action: Option<DiagnosticAction>) -> Self {
        match action {
            Some(act) => self.with_typed_action(act),
            None => self,
        }
    }

    /// Parses this issue's wire action pair back into a typed [`DiagnosticAction`], if present.
    #[inline]
    #[must_use]
    pub(crate) fn parsed_action(&self) -> Option<DiagnosticAction> {
        let kind = self.action_kind?;
        let payload = self.action_payload.as_deref()?;
        DiagnosticAction::parse_wire(kind, payload)
    }

    /// Attaches calibrated glass-box posterior probability and `<= 4` evidence terms.
    #[inline]
    #[must_use]
    pub fn with_calibrated_evidence(
        mut self,
        evidence: pvault_core::biophysics::CalibratedDiagnosticEvidence,
    ) -> Self {
        self.posterior_probability = evidence.posterior_probability;
        self.evidence_terms = evidence.evidence_terms;
        self
    }
}

/// Concise abstention record for a skipped audit check (`INV-AUDIT-CHECKS-ISSUES-2`,
/// `INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SkippedCheckDto {
    pub code: AuditSkippedCode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<u32>,
    pub reason: String,
}

impl SkippedCheckDto {
    /// Constructs a chain-scoped skipped-check abstention record.
    #[inline]
    #[must_use]
    pub fn for_chain(chain_id: u32, code: AuditSkippedCode, reason: impl Into<String>) -> Self {
        Self {
            code,
            chain_id: Some(chain_id),
            reason: reason.into(),
        }
    }

    /// Constructs a complex/report-scoped skipped-check abstention record (`chain_id: None`).
    #[inline]
    #[must_use]
    pub fn for_complex(code: AuditSkippedCode, reason: impl Into<String>) -> Self {
        Self {
            code,
            chain_id: None,
            reason: reason.into(),
        }
    }
}

/// Deduplicated sorted list of passed check codes attributed to a specific 1-based chain
/// (`INV-AUDIT-CHECKS-ISSUES-2`, `INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ChainPassedChecksDto {
    pub chain_id: u32,
    pub codes: Vec<AuditPassCode>,
}

/// Deduplicated sorted list of raw [`AuditIssueCode`] values completely resolved on a cropped
/// chain slice (`INV-PR3-RW19-POST-CROP-DELTA-10`, `INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ChainResolvedCodesDto {
    pub chain_id: u32,
    pub codes: Vec<AuditIssueCode>,
}

/// Fact-normalized summary of passing and skipped audit checks (`INV-AUDIT-CHECKS-ISSUES-2`,
/// `INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AuditChecksSummaryDto {
    /// Complex/report-level (`chain_id == None`) passed check codes, sorted ascending & deduplicated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub passed: Vec<AuditPassCode>,
    /// Per-chain passed check codes sorted ascending by `chain_id` (omitting redundant homomer
    /// copies matching their representative `identical_to_chain_id`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chain_passed: Vec<ChainPassedChecksDto>,
    /// Skipped check abstentions sorted deterministically by `(chain_id, code)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<SkippedCheckDto>,
}

impl AuditChecksSummaryDto {
    /// Returns `true` iff no complex passed, per-chain passed, or skipped checks are recorded.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.passed.is_empty() && self.chain_passed.is_empty() && self.skipped.is_empty()
    }

    /// Returns the total deduplicated pass count (`passed.len() + sum(chain_passed.codes.len())`).
    #[inline]
    #[must_use]
    pub fn pass_count(&self) -> usize {
        self.passed.len()
            + self
                .chain_passed
                .iter()
                .map(|entry| entry.codes.len())
                .sum::<usize>()
    }

    /// Returns `true` iff `code` passed at the complex/report level (`chain_id == None`).
    #[inline]
    #[must_use]
    pub fn passed_has(&self, code: AuditPassCode) -> bool {
        self.passed.contains(&code)
    }

    /// Returns `true` iff `code` passed for 1-based `chain_id`.
    #[inline]
    #[must_use]
    pub fn chain_passed_has(&self, chain_id: u32, code: AuditPassCode) -> bool {
        self.chain_passed
            .iter()
            .find(|entry| entry.chain_id == chain_id)
            .is_some_and(|entry| entry.codes.contains(&code))
    }

    /// Returns `true` iff `code` passed either at complex level or on any chain.
    #[inline]
    #[must_use]
    pub fn any_passed_has(&self, code: AuditPassCode) -> bool {
        self.passed.contains(&code)
            || self
                .chain_passed
                .iter()
                .any(|entry| entry.codes.contains(&code))
    }

    /// Returns `true` iff `code` was skipped at report level or on any chain.
    #[inline]
    #[must_use]
    pub fn skipped_has(&self, code: AuditSkippedCode) -> bool {
        self.skipped.iter().any(|s| s.code == code)
    }

    /// Returns `true` iff `code` was skipped specifically for 1-based `chain_id` (or globally).
    #[inline]
    #[must_use]
    pub fn chain_skipped_has(&self, chain_id: u32, code: AuditSkippedCode) -> bool {
        self.skipped
            .iter()
            .any(|s| s.code == code && (s.chain_id == Some(chain_id) || s.chain_id.is_none()))
    }

    /// Returns the passed check codes slice for `chain_id` (empty if none).
    #[inline]
    #[must_use]
    pub fn chain_codes(&self, chain_id: u32) -> &[AuditPassCode] {
        self.chain_passed
            .iter()
            .find(|entry| entry.chain_id == chain_id)
            .map_or(&[], |entry| entry.codes.as_slice())
    }
}

/// Post-crop soluble-core evaluation delta emitted on [`ConstructAuditReportDto::post_crop`]
/// when at least one chain has a recommended soluble-core crop (`INV-AUDIT-CHECKS-ISSUES-2`,
/// `INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PostCropDeltaDto {
    /// Active `Error`/`Warning`/`Info` delta issues on the cropped slice (changed or newly
    /// introduced relative to raw; unchanged active raw issues are omitted, `INV-PR3-RW19-POST-CROP-DELTA-10`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub issues: Vec<AuditIssueDto>,
    /// Per-chain raw `Error`/`Warning`/`Info` issue codes that were completely resolved on
    /// the cropped slice, enabling lossless bijection between `raw + post_crop` (`INV-PR3-RW19-POST-CROP-DELTA-10`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resolved_codes: Vec<ChainResolvedCodesDto>,
    /// Post-crop complex `passed`, per-chain `chain_passed` (including presence-only passes and
    /// newly resolved check codes), and `skipped` deltas.
    #[serde(default, skip_serializing_if = "AuditChecksSummaryDto::is_empty")]
    pub checks: AuditChecksSummaryDto,
    /// Sorted ascending 1-based chain IDs whose cropped slice was evaluated, unambiguously
    /// distinguishing a clean post-crop `PASS` from an unevaluated chain.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evaluated_chain_ids: Vec<u32>,
}

impl PostCropDeltaDto {
    /// Returns `true` iff this delta has no issues, no resolved codes, no check changes, and no evaluated chains.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.issues.is_empty()
            && self.resolved_codes.is_empty()
            && self.checks.is_empty()
            && self.evaluated_chain_ids.is_empty()
    }
}

/// Zero-allocation 8-byte internal Stage-4 passing check emission (`INV-AUDIT-STAGE-SSOT-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ChainPassEmission {
    pub(crate) chain_id: Option<u32>,
    pub(crate) code: AuditPassCode,
}

const _: () = assert!(core::mem::size_of::<ChainPassEmission>() <= 12);

/// Closed internal Stage-4 diagnostic emission ADT replacing the legacy 5-severity
/// `ConstructDiagnosticItemDto` translation bridge (`INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CheckEmission {
    Issue(AuditIssueDto),
    Pass(ChainPassEmission),
    Skipped(SkippedCheckDto),
}

impl CheckEmission {
    /// Constructs a chain-scoped [`Self::Pass`] emission with zero heap allocation.
    #[inline]
    #[must_use]
    pub(crate) const fn pass_chain(chain_id: u32, code: AuditPassCode) -> Self {
        Self::Pass(ChainPassEmission {
            chain_id: Some(chain_id),
            code,
        })
    }

    /// Constructs a complex/report-scoped [`Self::Pass`] emission with zero heap allocation.
    #[inline]
    #[must_use]
    pub(crate) const fn pass_complex(code: AuditPassCode) -> Self {
        Self::Pass(ChainPassEmission {
            chain_id: None,
            code,
        })
    }

    /// Constructs a chain-scoped [`Self::Skipped`] emission.
    #[inline]
    #[must_use]
    pub(crate) fn skipped_chain(
        chain_id: u32,
        code: AuditSkippedCode,
        reason: impl Into<String>,
    ) -> Self {
        Self::Skipped(SkippedCheckDto::for_chain(chain_id, code, reason))
    }

    /// Constructs a complex/report-scoped [`Self::Skipped`] emission.
    #[inline]
    #[must_use]
    pub(crate) fn skipped_complex(code: AuditSkippedCode, reason: impl Into<String>) -> Self {
        Self::Skipped(SkippedCheckDto::for_complex(code, reason))
    }

    /// Returns the optional 1-based chain ID associated with this emission.
    #[inline]
    #[must_use]
    pub(crate) const fn chain_id(&self) -> Option<u32> {
        match self {
            Self::Issue(issue) => issue.chain_id,
            Self::Pass(pass) => pass.chain_id,
            Self::Skipped(skip) => skip.chain_id,
        }
    }

    /// Returns `Some(&AuditIssueDto)` iff this is an actionable issue.
    #[inline]
    #[must_use]
    pub(crate) const fn as_issue(&self) -> Option<&AuditIssueDto> {
        match self {
            Self::Issue(issue) => Some(issue),
            Self::Pass(_) | Self::Skipped(_) => None,
        }
    }

    /// Returns `Some(&SkippedCheckDto)` iff this is a skipped-check abstention.
    #[inline]
    #[must_use]
    pub(crate) const fn as_skipped(&self) -> Option<&SkippedCheckDto> {
        match self {
            Self::Skipped(skip) => Some(skip),
            Self::Issue(_) | Self::Pass(_) => None,
        }
    }
}

impl From<AuditIssueDto> for CheckEmission {
    #[inline]
    fn from(issue: AuditIssueDto) -> Self {
        Self::Issue(issue)
    }
}

impl From<SkippedCheckDto> for CheckEmission {
    #[inline]
    fn from(skip: SkippedCheckDto) -> Self {
        Self::Skipped(skip)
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
    #[serde(default)]
    pub host: ExpressionHost,
    pub novelty_status: ConstructNoveltyStatus,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub paired_species_count: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub operon_pair_count: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub compartment_conflict: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub compartment_summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactors: Vec<CofactorAnnotationDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub issues: Vec<AuditIssueDto>,
    #[serde(default, skip_serializing_if = "AuditChecksSummaryDto::is_empty")]
    pub checks: AuditChecksSummaryDto,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_crop: Option<PostCropDeltaDto>,
    pub chains: Vec<ChainViabilityDto>,
    /// Hoisted batch leaderboard metadata (`ranking_mode`, `fitness_source`, `neff`, `mpnn_model`)
    /// emitted strictly alongside [`Self::batch_leaderboard`] (`RM-171`, `INV-BATCH-3AXIS-SITE-CTX-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_leaderboard_meta: Option<BatchLeaderboardMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_leaderboard: Option<Vec<ConstructBatchRankEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dms_window: Option<WindowedDmsReport>,
    /// Optional DNA ORF translation provenance and/or synthesis-ready codon optimization section
    /// (`None` / `0 B` on default protein audits when `dna_input_mode == Off && !emit_dna`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dna: Option<crate::dna::ConstructDnaReportDto>,
}

impl ConstructAuditReportDto {
    /// Looks up a chain by 1-based `chain_id`, following `identical_to_chain_id` by one hop to
    /// resolve stubbed homomer duplicates to their canonical representative
    /// (`INV-AUDIT-HOMOMER-STUB-3`).
    #[must_use]
    pub fn resolve_chain(&self, chain_id: u32) -> Option<&ChainViabilityDto> {
        let chain = self.chains.iter().find(|c| c.chain_id == chain_id)?;
        if let Some(rep_id) = chain.identical_to_chain_id
            && rep_id != chain.chain_id
            && let Some(rep) = self.chains.iter().find(|c| c.chain_id == rep_id)
        {
            return Some(rep);
        }
        Some(chain)
    }

    #[inline]
    fn representative_chain_id(&self, chain_id: u32) -> u32 {
        self.chains
            .iter()
            .find(|c| c.chain_id == chain_id)
            .and_then(|c| c.identical_to_chain_id)
            .unwrap_or(chain_id)
    }

    /// Returns `true` iff `code` appears in `issues`.
    #[inline]
    #[must_use]
    pub fn has_issue_code(&self, code: AuditIssueCode) -> bool {
        self.issues.iter().any(|i| i.code == code)
    }

    /// Returns `true` iff `code` passed at report level or on any chain.
    #[inline]
    #[must_use]
    pub fn has_pass_code(&self, code: AuditPassCode) -> bool {
        self.checks.any_passed_has(code)
    }

    /// Returns `true` iff `code` was skipped at report level or on any chain.
    #[inline]
    #[must_use]
    pub fn has_skipped_code(&self, code: AuditSkippedCode) -> bool {
        self.checks.skipped_has(code)
    }

    /// Returns `true` iff `code` applies to 1-based `chain_id` in `issues`.
    #[inline]
    #[must_use]
    pub fn has_chain_issue_code(&self, chain_id: u32, code: AuditIssueCode) -> bool {
        self.issues
            .iter()
            .any(|i| i.code == code && i.affects_chain(chain_id))
    }

    /// Returns `true` iff `code` passed for 1-based `chain_id` (resolving homomer duplicates to
    /// their canonical representative).
    #[inline]
    #[must_use]
    pub fn has_chain_pass_code(&self, chain_id: u32, code: AuditPassCode) -> bool {
        let rep_id = self.representative_chain_id(chain_id);
        self.checks.chain_passed_has(chain_id, code) || self.checks.chain_passed_has(rep_id, code)
    }

    /// Returns `true` iff `code` was skipped for 1-based `chain_id` (resolving homomer duplicates
    /// to their canonical representative).
    #[inline]
    #[must_use]
    pub fn has_chain_skipped_code(&self, chain_id: u32, code: AuditSkippedCode) -> bool {
        let rep_id = self.representative_chain_id(chain_id);
        self.checks.chain_skipped_has(chain_id, code) || self.checks.chain_skipped_has(rep_id, code)
    }
}

/// Alias preserving type-name ergonomics inside [`pvault_query::service::ColabFoldArchiveBundle`].
pub type ComplexViabilityReportDto = ConstructAuditReportDto;

/// Cohesive stack-only `Copy` expression and audit policy context derived once from
/// [`ConstructAuditQuery`] (`RM-144`, `INV-HOST-1`, `INV-HOST-2`).
///
/// Guarantees by construction that `effective_host == host.resolve_effective(intent)` across
/// all diagnostic, DTO gating, wire normalization, and multimer stages.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AuditPolicyContext {
    pub intent: ConstructCompartmentIntent,
    pub host: ExpressionHost,
    pub effective_host: EffectiveExpressionHost,
    pub include_rescue: bool,
    pub include_epistasis: bool,
}

impl AuditPolicyContext {
    /// Constructs a policy context deriving `effective_host` deterministically from `(host, intent)`.
    #[inline]
    #[must_use]
    pub const fn new(
        intent: ConstructCompartmentIntent,
        host: ExpressionHost,
        include_rescue: bool,
        include_epistasis: bool,
    ) -> Self {
        Self {
            intent,
            host,
            effective_host: host.resolve_effective(intent),
            include_rescue,
            include_epistasis,
        }
    }

    /// Shorthand for default `Auto` host with rescue and epistasis disabled.
    #[inline]
    #[must_use]
    pub const fn for_intent(intent: ConstructCompartmentIntent) -> Self {
        Self::new(intent, ExpressionHost::Auto, false, false)
    }

    /// Derives an [`AuditPolicyContext`] directly from a [`ConstructAuditQuery`].
    #[inline]
    #[must_use]
    pub const fn from_query(query: &ConstructAuditQuery<'_>) -> Self {
        Self::new(
            query.intent,
            query.host,
            query.include_rescue,
            query.include_epistasis,
        )
    }

    /// Returns `true` iff the Hebditch et al. (2017) *E. coli* `Protein-Sol` model applies.
    #[inline]
    #[must_use]
    pub const fn runs_ecoli_protein_sol(self) -> bool {
        self.effective_host.runs_ecoli_protein_sol(self.intent)
    }
}

/// Opt-in synthesis-ready coding-DNA emission policy (`INV-DNA-CODON-OPT-1`).
///
/// 1-byte closed ADT replacing a raw `bool` flag on [`ConstructAuditQuery`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DnaEmitMode {
    /// Default: emit `0 B` (`dna.optimization = None`), zero codon-optimization work.
    #[default]
    Off = 0,
    /// Synthesize host-optimized coding DNA, QC metrics, glass-box edits, and PCR primers.
    Synthesize = 1,
}

impl DnaEmitMode {
    #[inline]
    #[must_use]
    pub const fn from_bool(enabled: bool) -> Self {
        if enabled { Self::Synthesize } else { Self::Off }
    }

    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Synthesize)
    }
}

/// Cohesive domain query specification for [`pvault_query::service::VaultService::audit_construct`].
#[derive(Clone, Debug)]
pub struct ConstructAuditQuery<'a> {
    pub fasta_or_seq: &'a str,
    pub vault_name: Option<&'a str>,
    pub cluster_selector: Option<ClusterSelector<'a>>,
    /// Optional polymorphic wild-type reference parent (vault accession, `.p3d` chain accession,
    /// FASTA record(s), or raw IUPAC amino-acid sequence) (`INV-PR3-PARENT-EXACT-DIFF-5`).
    pub parent: Option<&'a str>,
    pub candidate_seqs: Option<&'a RoaringBitmap>,
    pub intent: ConstructCompartmentIntent,
    pub host: ExpressionHost,
    pub pairing_strategy: ParalogPairingStrategy,
    pub pass_mode: HomologSearchPassMode,
    pub max_active_cols: usize,
    pub top_k: usize,
    pub dms_top_k: Option<usize>,
    pub include_epistasis: bool,
    pub include_rescue: bool,
    pub detail: AuditDetailLevel,
    pub include_curves: bool,
    pub batch_construct_seqs: Option<&'a [String]>,
    /// Optional parent-relative mutation shorthand specs (`1..=128`, e.g. `"V01:S100R"`,
    /// `"V02:A42V:K89E"`, `"V03:del54-56"`), mutually exclusive with `batch_construct_seqs`
    /// (`INV-MUTATION-SPEC-SSOT-3`).
    pub mutations: Option<&'a [String]>,
    pub dms_span: Option<ConstructSpan1>,
    /// Optional coding-DNA input translation mode (defaults to `Off` across CLI/MCP/REST/SDK).
    pub dna_input_mode: pvault_core::dna::DnaInputMode,
    /// Opt-in synthesis-ready codon optimization, QC, glass-box edits, and PCR primers (`Off` by default).
    pub emit_dna: DnaEmitMode,
    /// Optional list of restriction enzyme names or `4..=12 bp` ACGT motifs to avoid when `emit_dna.is_enabled()`.
    pub avoid_enzymes: Option<&'a [String]>,
}

/// Stage-0/1 provenance of a resolved explicit wild-type `parent` chain (`INV-PR3-PARENT-EXACT-DIFF-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedParentSource {
    VaultSequence {
        seq_id: SeqId,
        cluster_id: Option<ClusterId>,
        accession: String,
    },
    P3dTemplate {
        chain_id: P3dChainId,
        accession: String,
    },
    RawSequence {
        label: String,
    },
}

/// Validated, bounded (`10..=16,384 aa`) Stage-0/1 explicit wild-type `parent` chain
/// (`INV-PR3-PARENT-EXACT-DIFF-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedParentChain {
    pub(crate) label: String,
    pub(crate) residues: Vec<Residue>,
    pub(crate) source: ResolvedParentSource,
}

impl ResolvedParentChain {
    #[inline]
    #[must_use]
    pub(crate) const fn cluster_id(&self) -> Option<ClusterId> {
        match self.source {
            ResolvedParentSource::VaultSequence { cluster_id, .. } => cluster_id,
            ResolvedParentSource::P3dTemplate { .. } | ResolvedParentSource::RawSequence { .. } => {
                None
            }
        }
    }
}

/// Default active-column budget (`2..=64`) for hoisted APC epistasis construction.
pub const DEFAULT_MAX_ACTIVE_COLS: usize = 48;

/// Closed 1-byte classifier of the primary audit target supplied at Stage 0 ingress
/// (`INV-PR2-DEFAULTS-SSOT-1`, `INV-MPNN-WAVE2-LANE-ISOLATION-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AuditTargetKind {
    /// No sequence, no batch/DMS, and no cluster/family/`where` target (e.g. `{}`, `{"q": ""}`, `SYN-5`).
    #[default]
    Empty = 0,
    /// Non-empty construct sequence or FASTA query is present (with or without cluster/batch/DMS).
    Sequence = 1,
    /// Batch (`construct_seqs` / `--batch-fasta`) or DMS (`scan_mutagenesis_span` / `--dms-window`)
    /// target without a primary sequence.
    BatchOrDms = 2,
    /// Cluster (`cluster_id` / `family` / `where`) selector only, without a primary sequence or batch/DMS.
    ClusterOrWhereOnly = 3,
}

const _: () = assert!(core::mem::size_of::<AuditTargetKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditTargetKind>>() == 1);

impl AuditTargetKind {
    /// Classifies Stage 0 audit target presence with canonical precedence:
    /// `Sequence` > `BatchOrDms` > `ClusterOrWhereOnly` > `Empty`.
    #[inline]
    #[must_use]
    pub const fn classify(
        has_sequence: bool,
        has_batch_or_dms: bool,
        has_cluster_or_where: bool,
    ) -> Self {
        if has_sequence {
            Self::Sequence
        } else if has_batch_or_dms {
            Self::BatchOrDms
        } else if has_cluster_or_where {
            Self::ClusterOrWhereOnly
        } else {
            Self::Empty
        }
    }
}

/// Cohesive stack-only `Copy` input descriptor for [`ConstructAuditDefaults::resolve_include_epistasis`]
/// (`INV-PR2-DEFAULTS-SSOT-1`, `INV-MPNN-WAVE2-LANE-ISOLATION-7`, `INV-PR3-PARENT-EXACT-DIFF-5`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EpistasisResolutionInput {
    pub explicit_include_epistasis: Option<bool>,
    pub target: AuditTargetKind,
    pub has_explicit_max_active_cols: bool,
    pub has_explicit_parent: bool,
}

/// Canonical Stage 0 Single Source of Truth for Construct Audit defaults across CLI, MCP, REST,
/// Python SDK, and HTTP/MCP admission classifiers (`INV-PR2-DEFAULTS-SSOT-1`).
pub struct ConstructAuditDefaults;

impl ConstructAuditDefaults {
    pub const INTENT: ConstructCompartmentIntent = ConstructCompartmentIntent::Cytosolic;
    pub const HOST: ExpressionHost = ExpressionHost::Auto;
    pub const PAIRING_STRATEGY: ParalogPairingStrategy = ParalogPairingStrategy::BestIdentity;
    pub const PASS_MODE: HomologSearchPassMode = HomologSearchPassMode::TwoPassAdaptive;
    pub const MAX_ACTIVE_COLS: usize = DEFAULT_MAX_ACTIVE_COLS;
    pub const TOP_K: usize = 16;
    pub const MCP_TOP_K: usize = 8;
    pub const INCLUDE_EPISTASIS: bool = false;
    pub const INCLUDE_RESCUE: bool = false;
    pub const DETAIL: AuditDetailLevel = AuditDetailLevel::Standard;
    pub const DNA_INPUT_MODE: pvault_core::dna::DnaInputMode = pvault_core::dna::DnaInputMode::Off;
    pub const EMIT_DNA: bool = false;

    /// Returns the canonical omitted default for `include_curves` given `detail`:
    /// `true` strictly for [`AuditDetailLevel::Full`], `false` for `Summary` and `Standard`.
    #[inline]
    #[must_use]
    pub const fn default_include_curves(detail: AuditDetailLevel) -> bool {
        matches!(detail, AuditDetailLevel::Full)
    }

    /// Resolves `include_curves` honoring an explicit caller override or falling back to
    /// [`Self::default_include_curves`].
    #[inline]
    #[must_use]
    pub const fn resolve_include_curves(explicit: Option<bool>, detail: AuditDetailLevel) -> bool {
        match explicit {
            Some(v) => v,
            None => Self::default_include_curves(detail),
        }
    }

    /// Resolves `include_epistasis` across all 4 surfaces and HTTP/MCP quota admission classifiers:
    /// - Explicit `Some(v)` always wins (including `Some(false)` on cluster-only or `parent` requests).
    /// - When omitted (`None`), activates iff `has_explicit_max_active_cols`, `has_explicit_parent`,
    ///   or `target == AuditTargetKind::ClusterOrWhereOnly` (so unanchored sequence, batch/DMS, and
    ///   empty/blank payloads stay fast with `include_epistasis == false`).
    #[inline]
    #[must_use]
    pub const fn resolve_include_epistasis(input: EpistasisResolutionInput) -> bool {
        match input.explicit_include_epistasis {
            Some(v) => v,
            None => {
                input.has_explicit_max_active_cols
                    || input.has_explicit_parent
                    || matches!(input.target, AuditTargetKind::ClusterOrWhereOnly)
            }
        }
    }
}

/// Sanitized, host-path-free vault display label guaranteed to contain zero directory prefixes,
/// `/` or `\` path separators, leading Windows drive prefixes (`C:`), or `.pvault`/`.pvpack`
/// extensions (`INV-PR2-VAULT-SANITIZE-2`, `INV-SPLIT-SANITIZE-3`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VaultLabel(String);

impl VaultLabel {
    /// Sanitizes any raw vault identifier or filesystem path string into a safe basename stem,
    /// returning `None` for empty or degenerate path-only inputs (`"/"`, `"C:"`, `".pvault"`).
    #[must_use]
    pub fn sanitize(raw: &str) -> Option<Self> {
        let trimmed = raw.trim().trim_end_matches(['/', '\\']);
        if trimmed.is_empty() {
            return None;
        }
        let last_segment = trimmed
            .rsplit(['/', '\\'])
            .find(|seg| !seg.trim().is_empty())?
            .trim();
        let without_drive = match last_segment.as_bytes() {
            [drive, b':', ..] if drive.is_ascii_alphabetic() => &last_segment[2..],
            _ => last_segment,
        }
        .trim();
        let stem = strip_vault_extension(without_drive).trim();
        if stem.is_empty() || stem.contains('/') || stem.contains('\\') {
            return None;
        }
        Some(Self(stem.to_owned()))
    }

    /// Sanitizes a filesystem [`std::path::Path`] into a safe [`VaultLabel`].
    #[must_use]
    pub fn from_path(path: &std::path::Path) -> Option<Self> {
        Self::sanitize(&path.to_string_lossy())
    }

    /// Returns the sanitized vault stem as a `&str`.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// Consumes `self` and returns the owned sanitized vault stem `String`.
    #[inline]
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl AsRef<str> for VaultLabel {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::ops::Deref for VaultLabel {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl std::fmt::Display for VaultLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

fn strip_vault_extension(name: &str) -> &str {
    for suffix in [".pvault", ".pvpack"] {
        if name.len() >= suffix.len() {
            let split = name.len() - suffix.len();
            if name.is_char_boundary(split) && name[split..].eq_ignore_ascii_case(suffix) {
                return &name[..split];
            }
        }
    }
    name
}

impl<'a> ConstructAuditQuery<'a> {
    /// Default active-column budget (`2..=64`) for hoisted APC epistasis construction.
    pub const DEFAULT_MAX_ACTIVE_COLS: usize = ConstructAuditDefaults::MAX_ACTIVE_COLS;

    /// Constructs a default fast pre-flight [`ConstructAuditQuery`] for `fasta_or_seq`.
    #[must_use]
    pub const fn new(fasta_or_seq: &'a str) -> Self {
        Self {
            fasta_or_seq,
            vault_name: None,
            cluster_selector: None,
            parent: None,
            candidate_seqs: None,
            intent: ConstructAuditDefaults::INTENT,
            host: ConstructAuditDefaults::HOST,
            pairing_strategy: ConstructAuditDefaults::PAIRING_STRATEGY,
            pass_mode: ConstructAuditDefaults::PASS_MODE,
            max_active_cols: ConstructAuditDefaults::MAX_ACTIVE_COLS,
            top_k: ConstructAuditDefaults::TOP_K,
            dms_top_k: None,
            include_epistasis: ConstructAuditDefaults::INCLUDE_EPISTASIS,
            include_rescue: ConstructAuditDefaults::INCLUDE_RESCUE,
            detail: ConstructAuditDefaults::DETAIL,
            include_curves: ConstructAuditDefaults::default_include_curves(
                ConstructAuditDefaults::DETAIL,
            ),
            batch_construct_seqs: None,
            mutations: None,
            dms_span: None,
            dna_input_mode: ConstructAuditDefaults::DNA_INPUT_MODE,
            emit_dna: DnaEmitMode::from_bool(ConstructAuditDefaults::EMIT_DNA),
            avoid_enzymes: None,
        }
    }

    /// Sets the coding-DNA input translation policy (`Off`, `LongestOrf`, or `Frame1`).
    #[inline]
    #[must_use]
    pub const fn with_dna_input_mode(mut self, mode: pvault_core::dna::DnaInputMode) -> Self {
        self.dna_input_mode = mode;
        self
    }

    /// Enables or disables opt-in synthesis-ready codon optimization & primer design.
    #[inline]
    #[must_use]
    pub const fn with_emit_dna(mut self, emit_dna: bool) -> Self {
        self.emit_dna = DnaEmitMode::from_bool(emit_dna);
        self
    }

    /// Attaches custom restriction enzymes / motifs to avoid when `emit_dna == true`.
    #[inline]
    #[must_use]
    pub const fn with_avoid_enzymes(mut self, avoid_enzymes: &'a [String]) -> Self {
        self.avoid_enzymes = Some(avoid_enzymes);
        self
    }

    /// Sets the target expression host (`Auto`, `EColi`, `Mammalian`, `Insect`, `Yeast`).
    #[inline]
    #[must_use]
    pub const fn with_host(mut self, host: ExpressionHost) -> Self {
        self.host = host;
        self
    }

    /// Returns the derived [`AuditPolicyContext`] for this query.
    #[inline]
    #[must_use]
    pub const fn policy(&self) -> AuditPolicyContext {
        AuditPolicyContext::from_query(self)
    }

    /// Attaches the canonical vault label for vault-aware remediation diagnostics.
    #[inline]
    #[must_use]
    pub const fn with_vault_name(mut self, vault_name: &'a str) -> Self {
        self.vault_name = Some(vault_name);
        self
    }

    /// Sets the wire detail projection level (`Summary`, `Standard`, or `Full`).
    #[inline]
    #[must_use]
    pub const fn with_detail(mut self, detail: AuditDetailLevel) -> Self {
        self.detail = detail;
        self
    }

    /// Controls whether 17-point titration curves (`charge_curve_ph55_95`) are retained on wire.
    #[inline]
    #[must_use]
    pub const fn with_include_curves(mut self, include_curves: bool) -> Self {
        self.include_curves = include_curves;
        self
    }
}
