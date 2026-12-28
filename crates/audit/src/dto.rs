//! Canonical Construct Audit DTOs, Closed String-Backed Enums, and Query Specification
//! (`pvault_query::service::audit::dto`).

use crate::audit_ledger::{AuditChecksLedgerDto, AuditScope, TemplateCaveatKind};
use crate::diagnostics::{AuditConflictCode, AuditObservationCode, AuditSkippedCode};
pub use pvault_core::biophysics::TmOrientation;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, EffectiveExpressionHost,
    ExpressionHost, IsoelectricBufferAuditDto,
};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{
    ClusterId, CofactorClass, CofactorCode, ConstructPos1, ConstructSpan1, LIGAND_MIN_DIST_UNKNOWN,
    P3dChainId, RawLigandChemistryDesc, Residue, SeqId, StructureSource,
};
use pvault_query::colabfold::ParalogPairingStrategy;
use pvault_query::reader::{
    BatchLeaderboardMeta, ClusterSelector, ColumnEpistasisReport, ConstructBatchRankEntry,
    ConstructFitnessSummary, EpistasisGatingMode, WindowedDmsReport,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

/// Canonical IEEE-754 `f32` bit pattern collapsing `-0.0` to `+0.0` and all `NaN`s to `u32::MAX`.
#[inline]
#[must_use]
pub(crate) const fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        u32::MAX
    } else if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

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
        use serde::Deserialize as _;
        let Some(raw) = Option::<std::borrow::Cow<'de, str>>::deserialize(deserializer)? else {
            return Ok(None);
        };
        parse_wire_token(&raw).map(Some).ok_or_else(|| {
            serde::de::Error::unknown_variant(
                &raw,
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
    /// Full normalized actionable audit omitting titration curves (unless requested) and
    /// clean-default sub-audit boilerplate.
    #[default]
    Standard = 2,
    /// Complete lossless audit including 17-point titration curves (unless disabled) and clean
    /// sub-audit profiles.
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

/// Maximum normalized residue/motif spans retained per audit finding (`INV-W5B-SPANS-BOUNDED-6`).
pub const MAX_FINDING_SPANS: usize = 64;

/// Normalizes multi-site finding spans in-place: sorts ascending by `(start_1based, end_1based)`,
/// deduplicates identical intervals, and truncates to [`MAX_FINDING_SPANS`] (`INV-W5B-SPANS-BOUNDED-6`).
#[must_use]
pub(crate) fn normalize_finding_spans(mut spans: Vec<ConstructSpan1>) -> Vec<ConstructSpan1> {
    if spans.len() > 1 {
        spans.sort_unstable();
        spans.dedup();
    }
    if spans.len() > MAX_FINDING_SPANS {
        spans.truncate(MAX_FINDING_SPANS);
    }
    spans
}

/// Closed 1-byte evolutionary homology coverage tier (`INV-W5B-ALIGNED-CLADE-COVERAGE-8`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum HomologyCoverageTier {
    /// Zero aligned homologs / unmatched orphan / non-aligned explicit pin (`"none"`).
    #[default]
    None = 1,
    /// Aligned homologs present (`homolog_count > 0`) with shallow/absent `Neff < 30.0` (`"shallow"`).
    Shallow = 2,
    /// Aligned homologs present (`homolog_count > 0`) with deep `Neff >= 30.0` (`"deep"`).
    Deep = 3,
}

const _: () = assert!(core::mem::size_of::<HomologyCoverageTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HomologyCoverageTier>>() == 1);

impl HomologyCoverageTier {
    /// Minimum effective sequence depth (`Neff`) defining [`Self::Deep`] homology coverage.
    pub const DEEP_NEFF_THRESHOLD: f32 = 30.0;
    /// Minimum effective sequence depth (`Neff`) required to represent genuine evolutionary
    /// diversity on low-copy clusters (`homolog_count < MIN_VIRAL_HOMOLOG_OVERRIDE`), so
    /// identical-copy *de novo* clusters like `Top7` (`1QYS`, 4 copies, `neff == 1.0`) honestly
    /// report [`Self::None`] while preserving viral/ultra-conserved clades
    /// (`INV-GEMME-VIRAL-ACTIVATION-10`).
    pub const MIN_DIVERSE_NEFF: f32 = 1.05;
    /// Minimum homolog count aligned with `INV-GEMME-VIRAL-ACTIVATION-10` above which Ekeberg
    /// 80%-ID reweighting (`neff == 1.0`) still represents active viral/ultra-conserved homology.
    pub const MIN_VIRAL_HOMOLOG_OVERRIDE: usize = 16;

    /// Classifies homology coverage from `(homolog_count, neff)` with fail-closed `NaN` /
    /// zero-diversity handling (`P1-6`, `INV-GEMME-VIRAL-ACTIVATION-10`).
    #[inline]
    #[must_use]
    pub fn from_stats(homolog_count: usize, neff: Option<f32>) -> Self {
        if homolog_count <= 1 {
            return Self::None;
        }
        if let Some(v) = neff
            && v.is_finite()
        {
            if v >= Self::DEEP_NEFF_THRESHOLD {
                return Self::Deep;
            }
            if v <= Self::MIN_DIVERSE_NEFF && homolog_count < Self::MIN_VIRAL_HOMOLOG_OVERRIDE {
                return Self::None;
            }
        }
        Self::Shallow
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Shallow => "shallow",
            Self::Deep => "deep",
        }
    }
}

impl_str_backed_enum_traits!(HomologyCoverageTier);

/// Closed 1-byte domain architecture annotation coverage tier (`Pfam .pdom` / `DOMAK 3D`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DomainCoverageTier {
    /// Zero mapped domain annotations across all chains (`domains.is_empty()`, `"none"`).
    #[default]
    None = 1,
    /// Mixed multimer domain coverage where at least one chain has mapped domains and at least
    /// one chain has none (`"partial"`, `INV-W2-DOMAIN-ROLLUP-6`).
    Partial = 2,
    /// At least one Pfam `.pdom` or 3D `DOMAK` domain mapped (`!domains.is_empty()`, `"mapped"`).
    Mapped = 3,
}

const _: () = assert!(core::mem::size_of::<DomainCoverageTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DomainCoverageTier>>() == 1);

impl DomainCoverageTier {
    #[inline]
    #[must_use]
    pub const fn from_has_domains(has_domains: bool) -> Self {
        if has_domains {
            Self::Mapped
        } else {
            Self::None
        }
    }

    /// Commutative, associative, idempotent flat-semilattice rollup across chains
    /// (`INV-W2-DOMAIN-ROLLUP-6`): all-`Mapped` -> `Mapped`, all-`None` -> `None`, any mixture or
    /// `Partial` -> `Partial`.
    #[inline]
    #[must_use]
    pub const fn rollup(self, other: Self) -> Self {
        if self as u8 == other as u8 {
            self
        } else {
            Self::Partial
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Partial => "partial",
            Self::Mapped => "mapped",
        }
    }
}

impl_str_backed_enum_traits!(DomainCoverageTier);

/// Closed 1-byte 3D structural template coverage tier (`0%`, `1..=79%`, `>= 80%`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Structure3dCoverageTier {
    /// No modeled 3D domain (`template_coverage_pct` absent or `0%`, `"none"`).
    #[default]
    None = 1,
    /// Modeled 3D domain covering `1..=79%` of target core (`"partial"`).
    Partial = 2,
    /// Modeled 3D domain covering `>= 80%` of target core (`"full"`).
    Full = 3,
}

const _: () = assert!(core::mem::size_of::<Structure3dCoverageTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Structure3dCoverageTier>>() == 1);

/// Closed 1-byte structural coverage ceiling constraint (`INV-W9-SOLVED-TIER-BIDIR-4`,
/// `INV-W14B-LEDGER-AND-SURFACE-PARITY-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Structure3dCoverageConstraint {
    /// Standard bidirectional query/template threshold evaluation (`>= 80%` on both axes -> `Full`).
    #[default]
    Unconstrained = 1,
    /// Severe template truncation (`TRUNCATED_GLOBULAR_DOMAIN`): capped at [`Structure3dCoverageTier::Partial`].
    SevereTruncation = 2,
    /// Multi-domain composite stitched from `>= 2` independent templates with unmodeled
    /// inter-domain rigid-body orientation: capped at [`Structure3dCoverageTier::Partial`].
    MultidomainComposite = 3,
}

const _: () = assert!(core::mem::size_of::<Structure3dCoverageConstraint>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Structure3dCoverageConstraint>>() == 1);

/// Cohesive domain input bundle for deriving [`EvidenceCoverageDto`] without multi-bool
/// positional parameter lists (`INV-W9-SOLVED-TIER-BIDIR-4`, `INV-W14B-LEDGER-AND-SURFACE-PARITY-7`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ChainEvidenceCoverageInput {
    pub homolog_count: usize,
    pub neff: Option<f32>,
    pub domain_count: usize,
    pub template_coverage_pct: Option<u8>,
    pub template_target_coverage_pct: Option<u8>,
    pub structure_3d_constraint: Structure3dCoverageConstraint,
}

impl Structure3dCoverageTier {
    /// Minimum target-core 3D coverage percentage (`80%`) defining [`Self::Full`] 3D coverage.
    pub const FULL_COVERAGE_PCT: u8 = 80;

    /// Classifies 3D coverage strictly requiring BOTH query target-core coverage (`>= 80%`) AND
    /// template target coverage (`>= 80%`) AND [`Structure3dCoverageConstraint::Unconstrained`]
    /// for [`Self::Full`] (`INV-W9-SOLVED-TIER-BIDIR-4`, `INV-W14B-LEDGER-AND-SURFACE-PARITY-7`).
    #[inline]
    #[must_use]
    pub const fn from_bidirectional_coverage_pct(
        template_coverage_pct: Option<u8>,
        template_target_coverage_pct: Option<u8>,
        constraint: Structure3dCoverageConstraint,
    ) -> Self {
        match template_coverage_pct {
            None | Some(0) => Self::None,
            Some(cov_q)
                if cov_q >= Self::FULL_COVERAGE_PCT
                    && matches!(constraint, Structure3dCoverageConstraint::Unconstrained)
                    && matches!(template_target_coverage_pct, Some(cov_t) if cov_t >= Self::FULL_COVERAGE_PCT) =>
            {
                Self::Full
            }
            Some(_) => Self::Partial,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Partial => "partial",
            Self::Full => "full",
        }
    }
}

impl_str_backed_enum_traits!(Structure3dCoverageTier);

/// Orthogonal 3-axis empirical evidence coverage summary (`INV-W5B-COVERAGE-SUMMARY-INVARIANT-2`).
///
/// Replaces traffic-light pre-flight status labels (`no_issues_found` / `unverified`) with
/// explicit, factual per-modality coverage tiers (`homology`, `domains`, `structure_3d`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EvidenceCoverageDto {
    pub homology: HomologyCoverageTier,
    pub domains: DomainCoverageTier,
    pub structure_3d: Structure3dCoverageTier,
}

const _: () = assert!(core::mem::size_of::<EvidenceCoverageDto>() == 3);

impl EvidenceCoverageDto {
    /// Zero coverage across all three orthogonal dimensions (`{ none, none, none }`).
    #[inline]
    #[must_use]
    pub const fn none() -> Self {
        Self {
            homology: HomologyCoverageTier::None,
            domains: DomainCoverageTier::None,
            structure_3d: Structure3dCoverageTier::None,
        }
    }

    /// Derives [`Self`] from live unstripped chain evidence inputs (`INV-W9-SOLVED-TIER-BIDIR-4`,
    /// `INV-W14B-LEDGER-AND-SURFACE-PARITY-7`).
    #[inline]
    #[must_use]
    pub fn from_input(input: ChainEvidenceCoverageInput) -> Self {
        Self {
            homology: HomologyCoverageTier::from_stats(input.homolog_count, input.neff),
            domains: DomainCoverageTier::from_has_domains(input.domain_count > 0),
            structure_3d: Structure3dCoverageTier::from_bidirectional_coverage_pct(
                input.template_coverage_pct,
                input.template_target_coverage_pct,
                input.structure_3d_constraint,
            ),
        }
    }

    /// Derives [`Self`] from a full (pre-`Summary`-projection) [`ChainViabilityDto`].
    #[inline]
    #[must_use]
    pub fn from_chain(chain: &ChainViabilityDto) -> Self {
        let is_multidomain_composite = chain
            .surface_audit
            .as_ref()
            .is_some_and(|s| s.projected_domains.len() >= 2);
        let structure_3d_constraint = if is_multidomain_composite {
            Structure3dCoverageConstraint::MultidomainComposite
        } else {
            Structure3dCoverageConstraint::Unconstrained
        };
        Self::from_input(ChainEvidenceCoverageInput {
            homolog_count: chain.homolog_count,
            neff: chain.msa_neff.or(chain.cluster_neff),
            domain_count: chain.domains.len(),
            template_coverage_pct: chain
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_coverage_pct),
            template_target_coverage_pct: chain
                .surface_audit
                .as_ref()
                .and_then(|s| s.template_target_coverage_pct),
            structure_3d_constraint,
        })
    }

    /// Fail-closed multi-chain coverage rollup (commutative, associative, idempotent; returns
    /// `{ none, none, none }` for an empty iterator and exact identity for a monomer):
    /// componentwise minimum for `homology` and `structure_3d`, and flat-semilattice
    /// [`DomainCoverageTier::rollup`] for `domains` (`Mapped + None -> Partial`,
    /// `INV-W2-DOMAIN-ROLLUP-6`).
    #[must_use]
    pub fn rollup_min(iter: impl IntoIterator<Item = Self>) -> Self {
        let mut it = iter.into_iter();
        let Some(mut acc) = it.next() else {
            return Self::default();
        };
        for item in it {
            if item.homology < acc.homology {
                acc.homology = item.homology;
            }
            acc.domains = acc.domains.rollup(item.domains);
            if item.structure_3d < acc.structure_3d {
                acc.structure_3d = item.structure_3d;
            }
        }
        acc
    }
}

use pvault_core::wire::serde_skip::{is_false, is_zero_u8, is_zero_u16, is_zero_usize};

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
    #[serde(default, skip_serializing_if = "is_false")]
    pub disulfide_pairs_truncated: bool,
    /// Number of pairs in `disulfide_pairs_total_count` that are reversible catalytic `CXXC` /
    /// flavoprotein `CxxxxC` redox active-site pairs (not structural disulfides; `INV-W9-CYS-DISJOINT-5`).
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub catalytic_cxxc_pairs_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub interchain_disulfide_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub exposed_free_cysteines_total_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub buried_free_cysteines_count: u16,
    /// Modeled free cysteines on domains with `SidechainAuthority::AbstainLowRes` (`> 3.50 Å`)
    /// where exposed vs. buried sidechain classification abstained (`INV-W9-CYS-DISJOINT-5`).
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub abstained_free_cysteines_count: u16,
    /// Mature-span cysteines excluded from 3D coordinates (unmapped, uncleaved tag, or Layer-2
    /// predicted-model `pLDDT < 50` disorder mask; `INV-W9-CYS-DISJOINT-5`).
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub unmodeled_mature_cys_count: u16,
    /// Total cysteines inside `mature_span` partitioned across all 7 disjoint `Cysteine3dRole`
    /// buckets (`INV-W9-CYS-DISJOINT-5`).
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub mature_cys_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub metal_coordinated_cysteines_count: u16,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "pvault_3d::serialize_capped_metal_residues"
    )]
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
    /// Integer percentage (`0..=100`) of post-cleavage target-core (`target_core_span`, or full
    /// construct when untagged/uncleaved) residues covered by finite 3D template atoms across all
    /// projected domains (`Some(100) <==> unmodeled_3d_spans.is_empty()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(max = 100)))]
    pub template_coverage_pct: Option<u8>,
    /// Fail-closed minimum template-target coverage percentage (`0..=100`) across all admitted
    /// projected domains: `min_d floor(mapped_template_atoms_d * 100 / template_atom_len_d)`
    /// (`INV-W9-SOLVED-TIER-BIDIR-4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schemars(range(max = 100)))]
    pub template_target_coverage_pct: Option<u8>,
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

/// Closed 1-byte transparent factual evidence tier for [`CofactorAnnotationDto`]
/// (`INV-C2`..`INV-C6`, `size_of == 1`, `size_of::<Option<Self>>() == 1`).
///
/// Replaces opaque silent-censoring adjudication with transparent factual classification of every
/// non-solvent/non-buffer `BioLiP2` PDB ligand and sequence/family prior:
/// - [`Self::ProstheticOrVettedMetal`]: vetted experimental holo prosthetic redox/covalent cofactors
///   and coordination/consensus-vetted physiological metals (drives supplementation/buffer hints,
///   Cys-Sγ shielding, active-site excision conflicts, and positive `uniprot_apo_cofactor` scoring).
/// - [`Self::CatalyticNucleotideOrSubstrate`]: experimental holo biological nucleotides, coenzymes,
///   and endogenous substrates (`GTP`, `GDP`, `DGP`, `ATP`, `ADP`, `IMP`, `NAD`, `SAM`, `COA`, etc.).
/// - [`Self::SmallMoleculeOrInhibitor`]: exogenous synthetic drugs, probes, or inhibitors observed in
///   primary experimental PDBs (surfaced transparently; zero supplementation hints or oracle FP).
/// - [`Self::LowOccupancyOrUnvettedMetal`]: crystallographic metal salts or low-occupancy carrier/
///   additive soaks observed in primary experimental PDBs (surfaced transparently with occupancy &
///   donor stats; zero supplementation hints, Cys shielding, or oracle FP).
/// - [`Self::FamilyOrSequencePrior`]: Pfam-EB / curated 1D motif / apo `Geometry3d` priors when no
///   experimental holo PDB confirms the ligand (`verified_3d == false`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CofactorEvidenceTier {
    ProstheticOrVettedMetal = 1,
    CatalyticNucleotideOrSubstrate = 2,
    SmallMoleculeOrInhibitor = 3,
    LowOccupancyOrUnvettedMetal = 4,
    FamilyOrSequencePrior = 5,
}

const _: () = assert!(core::mem::size_of::<CofactorEvidenceTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CofactorEvidenceTier>>() == 1);

impl CofactorEvidenceTier {
    /// Returns the canonical lowercase `snake_case` wire string for this evidence tier.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProstheticOrVettedMetal => "prosthetic_or_vetted_metal",
            Self::CatalyticNucleotideOrSubstrate => "catalytic_nucleotide_or_substrate",
            Self::SmallMoleculeOrInhibitor => "small_molecule_or_inhibitor",
            Self::LowOccupancyOrUnvettedMetal => "low_occupancy_or_unvetted_metal",
            Self::FamilyOrSequencePrior => "family_or_sequence_prior",
        }
    }

    /// Single-source biological cofactor/substrate predicate (`INV-C4`, `INV-C6`,
    /// `INV-SCI-EXTERNAL-ORACLE-1`): strictly `true` for high-confidence biological tiers
    /// (`ProstheticOrVettedMetal`, `CatalyticNucleotideOrSubstrate`, `FamilyOrSequencePrior`) and
    /// `false` for transparent non-biological ligands (`SmallMoleculeOrInhibitor`,
    /// `LowOccupancyOrUnvettedMetal`).
    #[inline]
    #[must_use]
    pub const fn is_biological_cofactor(self) -> bool {
        matches!(
            self,
            Self::ProstheticOrVettedMetal
                | Self::CatalyticNucleotideOrSubstrate
                | Self::FamilyOrSequencePrior
        )
    }

    /// Single-source vetted experimental holo predicate (`INV-C2`, `INV-C4`): strictly `true` for
    /// `ProstheticOrVettedMetal | CatalyticNucleotideOrSubstrate` backing `cofactor_pocket_mask`,
    /// `PerResidue3dSiteTrack`, `ApoPredictedCofactorAuthority`, and Stage-3 sibling propagation.
    #[inline]
    #[must_use]
    pub const fn is_vetted_holo(self) -> bool {
        matches!(
            self,
            Self::ProstheticOrVettedMetal | Self::CatalyticNucleotideOrSubstrate
        )
    }

    /// Strictly `true` for high-confidence prosthetic cofactors and vetted physiological metals.
    #[inline]
    #[must_use]
    pub const fn is_prosthetic_or_vetted_metal(self) -> bool {
        matches!(self, Self::ProstheticOrVettedMetal)
    }

    /// Strict dominance rank for the `INV-C5` tier-isolated merge semilattice.
    #[inline]
    #[must_use]
    pub(crate) const fn dominance_rank(self) -> u8 {
        match self {
            Self::ProstheticOrVettedMetal => 4,
            Self::CatalyticNucleotideOrSubstrate => 3,
            Self::FamilyOrSequencePrior => 2,
            Self::LowOccupancyOrUnvettedMetal => 1,
            Self::SmallMoleculeOrInhibitor => 0,
        }
    }

    /// Derives the canonical default tier from `(label, cofactor_class, provenance)` for
    /// constructors and unit-test helpers.
    #[must_use]
    pub fn default_for(
        label: &str,
        cofactor_class: CofactorClass,
        provenance: CofactorProvenance,
    ) -> Self {
        if provenance != CofactorProvenance::PdbHolo {
            return Self::FamilyOrSequencePrior;
        }
        match cofactor_class {
            CofactorClass::ProstheticMetalOrRedox => Self::ProstheticOrVettedMetal,
            CofactorClass::FoldingEssentialLigand => {
                if CofactorCode::from_ascii_trimmed(label)
                    .is_some_and(|c| !c.is_alkaline_earth_cation())
                {
                    Self::CatalyticNucleotideOrSubstrate
                } else {
                    Self::ProstheticOrVettedMetal
                }
            }
            CofactorClass::ReversibleCatalyticSubstrate => Self::CatalyticNucleotideOrSubstrate,
            CofactorClass::SmallMoleculeLigandOrInhibitor => Self::SmallMoleculeOrInhibitor,
        }
    }
}

impl_str_backed_enum_traits!(CofactorEvidenceTier);

/// Closed 1-byte internal evidence tag distinguishing verified/motif-supported iron-sulfur
/// annotations from bare `.pdom` Pfam superfamily priors (`AUDIT-KI-09`,
/// `INV-KI09-FES-LIGATION-GATE-1`). Never serialized on wire.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum FeSLigationSupport {
    /// Verified 3D holo/geometry Fe-S, explicit 1D Fe-S ligation motif hit, Pfam EB Fe-S prior
    /// corroborated by `has_canonical_fe_s_ligation_motif`, or any non-Fe-S cofactor.
    #[default]
    VerifiedOrMotifSupported = 0,
    /// Bare Pfam superfamily Fe-S prior lacking both verified 3D Fe-S and any canonical Fe-S
    /// Cys/His ligation motif: MUST NOT escalate to `FE_S_CLUSTER_O2_LABILE_WARN`.
    BareFamilyPriorUnverified = 1,
}

const _: () = assert!(core::mem::size_of::<FeSLigationSupport>() == 1);
const _: () = assert!(core::mem::size_of::<Option<FeSLigationSupport>>() == 1);

impl FeSLigationSupport {
    /// Commutative, associative, idempotent merge lattice where verified/motif support strictly
    /// dominates bare unverified family priors.
    #[inline]
    #[must_use]
    pub(crate) const fn merge_stronger(self, other: Self) -> Self {
        match (self, other) {
            (Self::BareFamilyPriorUnverified, Self::BareFamilyPriorUnverified) => {
                Self::BareFamilyPriorUnverified
            }
            _ => Self::VerifiedOrMotifSupported,
        }
    }
}

/// Unified factual biological cofactor and observed PDB ligand annotation synced across all 4
/// surfaces (CLI, MCP, Python SDK, REST/Web; `INV-C2`..`INV-C6`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CofactorAnnotationDto {
    pub label: String,
    pub cofactor_class: CofactorClass,
    pub tier: CofactorEvidenceTier,
    pub provenance: CofactorProvenance,
    pub verified_3d: bool,
    /// `true` iff directly observed on the primary matched experimental PDB template.
    #[serde(
        default,
        skip_serializing_if = "pvault_core::wire::serde_skip::is_false"
    )]
    pub in_primary_template: bool,
    /// Compact experimental PDB occupancy ratio `"k/N"` across same-accession PDBs when available
    /// (`1 <= k <= N`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdb_occupancy: Option<String>,
    /// Coordinating protein heavy donor atom count from `PV3DCOF2` `RawLigandChemistryDesc`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub donor_count: Option<u8>,
    /// Coordinating Cys `SG` donor residue count from `PV3DCOF2` `RawLigandChemistryDesc`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cys_donors: Option<u8>,
    /// Minimum protein-to-ligand heavy-atom distance in Å (`0.1 Å` resolution, serialized cleanly
    /// to 1 decimal place per `INV-W9C-WIRE-HYGIENE-3`) from `PV3DCOF2`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_f32_1dp"
    )]
    pub min_dist_a: Option<f32>,
    /// Expressed-construct 1-based residue span of the coordinating pocket when localized in 3D
    /// (`PdbHolo` / `Geometry3d`) on per-chain [`ChainViabilityDto::cofactors`]; strictly omitted
    /// (`None`) on complex-level [`ConstructAuditReportDto::cofactors`] (`P1-5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding_span: Option<ConstructSpan1>,
    /// Sorted ascending, deduplicated 1-based chain IDs carrying this cofactor on complex-level
    /// [`ConstructAuditReportDto::cofactors`]; omitted (`0 B`) on per-chain [`ChainViabilityDto::cofactors`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chain_ids: Vec<u32>,
    /// Verbatim experimental PDB holo occupancy `(holo_entries, total_entries)` (`k / N`) across
    /// mapped homologous experimental PDB entries for exact integer merges and prose formatting.
    #[serde(skip)]
    #[cfg_attr(feature = "schema", schemars(skip))]
    pub(crate) pdb_holo_occupancy: Option<crate::chain_eval::holo_propagate::PdbHoloOccupancy>,
    /// Atomic `PV3DCOF2` heavy-atom chemistry carrier (`INV-C5` semilattice SSOT; never serialized
    /// directly — projected into `donor_count`, `cys_donors`, `min_dist_a`).
    #[serde(skip)]
    #[cfg_attr(feature = "schema", schemars(skip))]
    pub(crate) chemistry: RawLigandChemistryDesc,
    /// Internal 1-byte Fe-S ligation support carrier (`AUDIT-KI-09`; never serialized on wire).
    #[serde(skip)]
    #[cfg_attr(feature = "schema", schemars(skip))]
    pub(crate) fe_s_ligation_support: FeSLigationSupport,
}

impl CofactorAnnotationDto {
    /// Constructs a [`CofactorAnnotationDto`] with canonical default [`CofactorEvidenceTier`],
    /// empty `binding_span`, empty `chain_ids`, and unknown/absent `PV3DCOF2` chemistry/occupancy.
    #[must_use]
    pub fn new(
        label: impl Into<String>,
        cofactor_class: CofactorClass,
        provenance: CofactorProvenance,
        verified_3d: bool,
    ) -> Self {
        let label = label.into();
        let tier = CofactorEvidenceTier::default_for(&label, cofactor_class, provenance);
        Self {
            label,
            cofactor_class,
            tier,
            provenance,
            verified_3d,
            in_primary_template: false,
            pdb_occupancy: None,
            donor_count: None,
            cys_donors: None,
            min_dist_a: None,
            binding_span: None,
            chain_ids: Vec::new(),
            pdb_holo_occupancy: None,
            chemistry: RawLigandChemistryDesc::UNKNOWN,
            fe_s_ligation_support: FeSLigationSupport::VerifiedOrMotifSupported,
        }
    }

    /// Synchronizes serialized factual wire fields (`pdb_occupancy`, `donor_count`, `cys_donors`,
    /// `min_dist_a`) from authoritative internal `(pdb_holo_occupancy, chemistry)` carriers.
    pub(crate) fn sync_wire_facts(&mut self) {
        self.pdb_occupancy = self
            .pdb_holo_occupancy
            .filter(|o| o.is_valid())
            .map(|o| format!("{}/{}", o.holo_entries, o.total_entries));
        if self.chemistry.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN {
            self.donor_count = None;
            self.cys_donors = None;
            self.min_dist_a = None;
        } else {
            self.donor_count = Some(self.chemistry.donor_atom_count);
            self.cys_donors = Some(self.chemistry.cys_donors);
            self.min_dist_a = Some(f32::from(self.chemistry.min_dist_tenth_a) / 10.0);
        }
    }

    /// Single-authority predicate governing `Warning: FE_S_CLUSTER_O2_LABILE_WARN` emission and
    /// cytosolic Fe-S disulfide suppression (`AUDIT-KI-09`, `INV-KI09-FES-LIGATION-GATE-1`, `INV-C4`).
    #[inline]
    #[must_use]
    pub(crate) fn is_actionable_o2_labile_fes(&self) -> bool {
        self.tier.is_biological_cofactor()
            && crate::chain_eval::holo_propagate::is_o2_labile_fes_hint(&self.label)
            && (self.provenance != CofactorProvenance::Motif1d
                || self.fe_s_ligation_support == FeSLigationSupport::VerifiedOrMotifSupported)
    }
}

/// Pre-/post-cleavage mature tag-stripping profile emitted on [`ChainViabilityDto::cleavage_profile`]
/// (`pvault-core` single source of truth; retired N-degron fields are structurally absent).
pub use pvault_core::biophysics::CleavageMatureProfileDto;

/// Experimental PDB quaternary/monomeric novelty tier (`INV-AUDIT-PARITY-3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ConstructNoveltyStatus {
    AlreadySolved,
    HomologTemplateKnown,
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
            Self::HomologTemplateKnown => "homolog_template_known",
            Self::HomologComplexKnown => "homolog_complex_known",
            Self::NovelComplex => "novel_complex",
            Self::NovelMonomer => "novel_monomer",
            Self::None => "none",
        }
    }
}

impl_str_backed_enum_traits!(ConstructNoveltyStatus);

/// UI action kind emitted on [`AuditConflictDto`] / [`AuditObservationDto`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticActionKind {
    StripSignal,
    SwitchIntent,
    OpenPdb,
}

impl DiagnosticActionKind {
    /// Returns the canonical lowercase `snake_case` wire string for this remediation action kind.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StripSignal => "strip_signal",
            Self::SwitchIntent => "switch_intent",
            Self::OpenPdb => "open_pdb",
        }
    }
}

impl_str_backed_enum_traits!(DiagnosticActionKind);

/// Typed internal remediation action avoiding ad-hoc string formatting (`INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DiagnosticAction {
    StripSignal(ConstructSpan1),
    SwitchIntent(ConstructCompartmentIntent),
    OpenPdb([u8; 4]),
}

impl DiagnosticAction {
    /// Serializes this typed action into the canonical wire `(action_kind, action_payload)` pair.
    #[must_use]
    fn into_wire_parts(self) -> (DiagnosticActionKind, String) {
        match self {
            Self::StripSignal(span) => (
                DiagnosticActionKind::StripSignal,
                format!("{}:{}", span.start_1based(), span.end_1based()),
            ),
            Self::SwitchIntent(intent) => (
                DiagnosticActionKind::SwitchIntent,
                intent.as_str().to_owned(),
            ),
            Self::OpenPdb(pdb_id) => {
                let s = std::str::from_utf8(&pdb_id).unwrap_or("0000").to_owned();
                (DiagnosticActionKind::OpenPdb, s)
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

/// Provenance of the evolutionary MSA backing clade/VEP scoring (`INV-F2-EXPLICIT-CLUSTER-PIN-1`,
/// `INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MsaSourceKind {
    /// Strictly pinned to the user-specified `cluster=` (`max_clusters = 1`, zero cross-cluster pooling).
    PinnedCluster = 1,
    /// Single homologous cluster without multi-cluster pooling (`pooled_cluster_count <= 1`).
    SingleCluster = 2,
    /// Default 5-shell multi-cluster pooled MSA (`pooled_cluster_count > 1`, `EvoTower` distribution).
    PooledMultiCluster = 3,
    /// No evolutionary MSA available or executed (3D-only / orphan / unaligned).
    #[default]
    None = 4,
}

const _: () = assert!(core::mem::size_of::<MsaSourceKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MsaSourceKind>>() == 1);

impl MsaSourceKind {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PinnedCluster => "pinned_cluster",
            Self::SingleCluster => "single_cluster",
            Self::PooledMultiCluster => "pooled_multi_cluster",
            Self::None => "none",
        }
    }
}

/// 3D template provenance used to compute `contact3d_gated` epistasis distances
/// (`INV-F2-CONTACT3D-PROVENANCE-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum EpistasisContactSource {
    /// Derived from the construct's own admitted Stage-3 3D template (`surface_audit`).
    #[serde(rename = "construct_template_3d")]
    ConstructTemplate3d = 1,
    /// Derived from a homologous `.p3d` structure mapped to the cluster centroid while the
    /// construct itself has no admitted 3D surface model (`structure_3d = "none"`).
    #[serde(rename = "cluster_centroid_3d")]
    ClusterCentroid3d = 2,
}

const _: () = assert!(core::mem::size_of::<EpistasisContactSource>() == 1);
const _: () = assert!(core::mem::size_of::<Option<EpistasisContactSource>>() == 1);

impl EpistasisContactSource {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConstructTemplate3d => "construct_template_3d",
            Self::ClusterCentroid3d => "cluster_centroid_3d",
        }
    }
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

/// Closed 1-byte `PVTOPO05` 10-compartment subcellular localization taxonomy (`E57` `PVLOC01` /
/// `DeepLoc 2.0`; `size_of == 1`, `Option == 1`, `INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SubcellularCompartmentDto {
    Cytoplasm = 1,
    Nucleus = 2,
    Extracellular = 3,
    CellMembrane = 4,
    Mitochondrion = 5,
    Plastid = 6,
    Er = 7,
    Golgi = 8,
    LysosomeVacuole = 9,
    Peroxisome = 10,
}

const _: () = assert!(core::mem::size_of::<SubcellularCompartmentDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SubcellularCompartmentDto>>() == 1);

impl SubcellularCompartmentDto {
    /// Returns the canonical lowercase `snake_case` wire string for this compartment.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cytoplasm => "cytoplasm",
            Self::Nucleus => "nucleus",
            Self::Extracellular => "extracellular",
            Self::CellMembrane => "cell_membrane",
            Self::Mitochondrion => "mitochondrion",
            Self::Plastid => "plastid",
            Self::Er => "er",
            Self::Golgi => "golgi",
            Self::LysosomeVacuole => "lysosome_vacuole",
            Self::Peroxisome => "peroxisome",
        }
    }
}

impl_str_backed_enum_traits!(SubcellularCompartmentDto);

impl From<pvault_core::biophysics::pvtopo::SubcellularCompartment> for SubcellularCompartmentDto {
    #[inline]
    fn from(c: pvault_core::biophysics::pvtopo::SubcellularCompartment) -> Self {
        use pvault_core::biophysics::pvtopo::SubcellularCompartment as C;
        match c {
            C::Cytoplasm => Self::Cytoplasm,
            C::Nucleus => Self::Nucleus,
            C::Extracellular => Self::Extracellular,
            C::CellMembrane => Self::CellMembrane,
            C::Mitochondrion => Self::Mitochondrion,
            C::Plastid => Self::Plastid,
            C::Er => Self::Er,
            C::Golgi => Self::Golgi,
            C::LysosomeVacuole => Self::LysosomeVacuole,
            C::Peroxisome => Self::Peroxisome,
        }
    }
}

/// Closed 1-byte `PVTOPO05` 4-class `DeepLoc 2.1` membrane association taxonomy
/// (`size_of == 1`, `Option == 1`, `INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MembraneAssociationKindDto {
    Soluble = 1,
    Transmembrane = 2,
    Peripheral = 3,
    LipidAnchored = 4,
}

const _: () = assert!(core::mem::size_of::<MembraneAssociationKindDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MembraneAssociationKindDto>>() == 1);

impl MembraneAssociationKindDto {
    /// Returns the canonical lowercase `snake_case` wire string for this membrane association kind.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Soluble => "soluble",
            Self::Transmembrane => "transmembrane",
            Self::Peripheral => "peripheral",
            Self::LipidAnchored => "lipid_anchored",
        }
    }
}

impl_str_backed_enum_traits!(MembraneAssociationKindDto);

impl From<pvault_core::biophysics::pvtopo::MembraneAssociationKind> for MembraneAssociationKindDto {
    #[inline]
    fn from(k: pvault_core::biophysics::pvtopo::MembraneAssociationKind) -> Self {
        use pvault_core::biophysics::pvtopo::MembraneAssociationKind as M;
        match k {
            M::Soluble => Self::Soluble,
            M::Transmembrane => Self::Transmembrane,
            M::Peripheral => Self::Peripheral,
            M::LipidAnchored => Self::LipidAnchored,
        }
    }
}

/// Calibrated probability and optional expressed-frame 1-based closed attention motif span for one
/// `PVTOPO05` subcellular compartment (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SubcellularCompartmentScoreDto {
    pub compartment: SubcellularCompartmentDto,
    #[serde(serialize_with = "serialize_f32_3dp")]
    pub probability: f32,
    /// Optional deterministic top-attended motif span in 1-based closed expressed-construct
    /// coordinates (`None` when taxonomy-masked or `probability < 0.30`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motif_span: Option<ConstructSpan1>,
}

/// Calibrated probability for one `PVTOPO05` `DeepLoc 2.1` membrane association class.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MembraneAssociationScoreDto {
    pub kind: MembraneAssociationKindDto,
    #[serde(serialize_with = "serialize_f32_3dp")]
    pub probability: f32,
}

/// Factual calibrated `PVTOPO05` 10-compartment subcellular localization (`LOC10`) and `DeepLoc 2.1`
/// 4-class membrane association (`MemAssoc4`) observation on [`ChainViabilityDto`]
/// (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SubcellularLocalizationDto {
    /// Top predicted compartments sorted descending by calibrated probability (`probability >= 0.30`,
    /// or single argmax compartment if none reach `0.30`; deterministic canonical tie-breaking).
    pub top_compartments: Vec<SubcellularCompartmentScoreDto>,
    /// Highest-probability `DeepLoc 2.1` membrane association class.
    pub primary_membrane_association: MembraneAssociationKindDto,
    /// Calibrated probability of `primary_membrane_association` in `[0.0, 1.0]`.
    #[serde(serialize_with = "serialize_f32_3dp")]
    pub primary_membrane_association_probability: f32,
    /// Full 10-compartment calibrated probability vector in canonical `LOC10` order (including
    /// all qualifying expressed-frame `motif_span`s); omitted on compact `Summary` / MCP inline trims.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compartments: Vec<SubcellularCompartmentScoreDto>,
    /// Full 4-class calibrated `MemAssoc4` probability vector in canonical order; omitted on
    /// compact `Summary` / MCP inline trims.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub membrane_associations: Vec<MembraneAssociationScoreDto>,
}

impl SubcellularLocalizationDto {
    /// Maximum `top_compartments` entries retained on compact `Summary` / MCP inline projections.
    pub const MAX_COMPACT_TOP_COMPARTMENTS: usize = 2;

    /// Constructs a full lossless [`Self`] from `PVTOPO05` `loc10` and `mem_assoc4` predictions
    /// whose `motif_spans` are already validated in the target 1-based coordinate frame
    /// (`1..=frame_len`).
    #[must_use]
    pub fn from_pvtopo_predictions(
        loc10: &pvault_core::biophysics::pvtopo::Loc10Prediction,
        mem_assoc4: &pvault_core::biophysics::pvtopo::MemAssoc4Prediction,
        frame_len: usize,
    ) -> Self {
        use pvault_core::biophysics::pvtopo::{
            MembraneAssociationKind, PVTOPO_LOC_MOTIF_THRESHOLD, SubcellularCompartment,
        };

        let clamp_prob = |raw: f32| -> f32 {
            if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };

        let mut compartments = Vec::with_capacity(SubcellularCompartment::ALL.len());
        for c in SubcellularCompartment::ALL {
            let p = clamp_prob(loc10.prob(c));
            let motif_span = if p >= PVTOPO_LOC_MOTIF_THRESHOLD {
                loc10.motif_span(c).and_then(|ms| {
                    let s1 = u16::try_from(ms.start_1based).ok()?;
                    let e1 = u16::try_from(ms.end_1based).ok()?;
                    if usize::from(e1) > frame_len {
                        return None;
                    }
                    ConstructSpan1::from_raw_1based(s1, e1)
                })
            } else {
                None
            };
            compartments.push(SubcellularCompartmentScoreDto {
                compartment: SubcellularCompartmentDto::from(c),
                probability: p,
                motif_span,
            });
        }

        let mut ranked = compartments.clone();
        ranked.sort_by(|a, b| {
            b.probability
                .total_cmp(&a.probability)
                .then_with(|| a.compartment.cmp(&b.compartment))
        });
        let mut top_compartments: Vec<SubcellularCompartmentScoreDto> = ranked
            .iter()
            .filter(|entry| entry.probability >= PVTOPO_LOC_MOTIF_THRESHOLD)
            .cloned()
            .collect();
        if top_compartments.is_empty()
            && let Some(best) = ranked.into_iter().next()
        {
            top_compartments.push(best);
        }

        let mut membrane_associations = Vec::with_capacity(MembraneAssociationKind::ALL.len());
        let mut best_mem = MembraneAssociationKindDto::Soluble;
        let mut best_mem_p = -1.0_f32;
        for kind in MembraneAssociationKind::ALL {
            let p = clamp_prob(mem_assoc4.prob(kind));
            let dto_kind = MembraneAssociationKindDto::from(kind);
            if p > best_mem_p {
                best_mem_p = p;
                best_mem = dto_kind;
            }
            membrane_associations.push(MembraneAssociationScoreDto {
                kind: dto_kind,
                probability: p,
            });
        }

        Self {
            top_compartments,
            primary_membrane_association: best_mem,
            primary_membrane_association_probability: best_mem_p.max(0.0),
            compartments,
            membrane_associations,
        }
    }

    /// Compacts `self` in-place for `AuditDetailLevel::Summary` or MCP inline budget trimming:
    /// caps `top_compartments` to at most [`Self::MAX_COMPACT_TOP_COMPARTMENTS`] (`2`), clears
    /// full 10-compartment and 4-membrane-association arrays, and returns `true` iff any entries
    /// were removed.
    pub fn compact_to_summary(&mut self) -> bool {
        let mut changed = false;
        if self.top_compartments.len() > Self::MAX_COMPACT_TOP_COMPARTMENTS {
            self.top_compartments
                .truncate(Self::MAX_COMPACT_TOP_COMPARTMENTS);
            changed = true;
        }
        if !self.compartments.is_empty() {
            self.compartments.clear();
            changed = true;
        }
        if !self.membrane_associations.is_empty() {
            self.membrane_associations.clear();
            changed = true;
        }
        changed
    }
}

/// Per-chain factual biophysics, topology, 3D surface, and evolutionary fitness assessment.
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
    /// Single-cluster Ekeberg `Neff` of the matched/pinned cluster prior to any multi-cluster
    /// pooling (`INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2`, `INV-AUDIT-NEFF-SINGLE-BASIS-1`; matches
    /// `inspect_cluster`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_f32_2dp"
    )]
    pub cluster_neff: Option<f32>,
    /// Estimator basis for `cluster_neff` (`"horvitz_thompson_cluster"` when populated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_neff_basis: Option<pvault_core::types::NeffBasisKind>,
    /// Scoring MSA Ekeberg `Neff` actually consumed by `PVVEP08` `EvoTower` (`None` when `EvoTower`
    /// did not execute; matches `batch_leaderboard_meta.msa_neff` and `optimize_construct.msa_neff`,
    /// `INV-AUDIT-NEFF-SINGLE-BASIS-1`).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_f32_2dp"
    )]
    pub msa_neff: Option<f32>,
    /// Estimator basis for `msa_neff` (`"raw_sample_ekeberg_pool"` when populated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_neff_basis: Option<pvault_core::types::NeffBasisKind>,
    /// Number of aligned rows in the `<= 2,048`-row MSA pool actually consumed by `PVVEP08` `EvoTower`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_pool_rows: Option<u32>,
    /// Provenance of the active evolutionary MSA (`pinned_cluster` | `single_cluster` |
    /// `pooled_multi_cluster` | `none`; `INV-F2-EXPLICIT-CLUSTER-PIN-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_source: Option<MsaSourceKind>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub homolog_count: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub has_signal_peptide: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal_peptide_cleavage_pos: Option<ConstructPos1>,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub tm_helices: u8,
    /// Calibrated N-terminal transmembrane orientation (`"n_out"` | `"n_in"` | `"indeterminate"`),
    /// emitted strictly when `tm_helices > 0` (`0 B` overhead on soluble chains;
    /// `INV-W11B-TOPO-SIDEDNESS-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tm_orientation: Option<TmOrientation>,
    /// Factual calibrated `PVTOPO05` 10-compartment subcellular localization (`LOC10`),
    /// `DeepLoc 2.1` 4-class membrane association (`MemAssoc4`), and expressed-frame top-attended
    /// motif spans (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`). Omitted (`None`) on `--allow-no-topo`,
    /// short chains (`< 19 aa`), invalid/short-circuited chains, `IdenticalCopy` homomer stubs,
    /// and MCP batch/DMS parent inline trims.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subcellular_localization: Option<SubcellularLocalizationDto>,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pub coiled_coils: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_hydro_19: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gravy: Option<f32>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub cys_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aliphatic_index: Option<f32>,
    /// Primary 3D template accession surfaced in `Summary` mode when `surface_audit` is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_template: Option<String>,
    /// Orthogonal 3-axis empirical evidence coverage (`homology`, `domains`, `structure_3d`;
    /// preserved verbatim across `Full`, `Standard`, `Summary`, and homomer stubs).
    pub evidence_coverage: EvidenceCoverageDto,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub liability_motifs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compartment_hints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactors: Vec<CofactorAnnotationDto>,
    /// Pre-/post-cleavage biophysical profile (N-degron fields omitted); omitted (`None`) on
    /// short-circuit rejected chains (`P1-9`), homomer stubs (`INV-AUDIT-HOMOMER-STUB-3`), or
    /// clean untagged chains in `Standard`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleavage_profile: Option<CleavageMatureProfileDto>,
    /// Exact `f64` neutral monoisotopic/average mass, Hill formula, and LC-MS state deltas (`RM-136`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_mass: Option<pvault_core::biophysics::ConstructExactMassProfileDto>,
    /// Isoelectric precipitation / pH 7.40 solubility buffer audit; omitted (`None`) on short-circuit
    /// rejected chains (`P1-9`) or homomer stubs (`INV-AUDIT-HOMOMER-STUB-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buffer_audit: Option<IsoelectricBufferAuditDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub domains: Vec<ConstructDomainSpanDto>,
    /// Factual 1-based closed expressed-construct spans absent from resolved 3D coordinates (or
    /// `pLDDT < 50` on predicted-only domains), omitted when empty or when no 3D template resolved.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmodeled_3d_spans: Vec<ConstructSpan1>,
    /// Neutral factual 1-based closed expressed-construct 3-residue spans `[asn, ser_or_thr]` for
    /// canonical mature `N-{P}-[ST]-{P}` sequons, omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nglyc_sequon_spans: Vec<ConstructSpan1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub construct_fitness: Option<ConstructFitnessSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_audit: Option<ChainSurfaceAuditDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistasis_gating_mode: Option<EpistasisGatingMode>,
    /// 3D template provenance for `contact3d_gated` epistasis (`None` when APC-only or absent;
    /// `INV-F2-CONTACT3D-PROVENANCE-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistasis_contact_source: Option<EpistasisContactSource>,
    /// `.p3d` template accession used for centroid 3D contact gating when
    /// `epistasis_contact_source == Some(ClusterCentroid3d)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistasis_contact_template: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epistasis: Option<ColumnEpistasisReport>,
}

impl ChainViabilityDto {
    /// Constructs a compact 5-field stub [`ChainViabilityDto`] carrying strictly
    /// `{ chain_id, identical_to_chain_id, header, seq_len, evidence_coverage }`
    /// (`INV-AUDIT-HOMOMER-STUB-3`), shared by direct homomer-copy emission, Stage-0
    /// short-circuited chains, and `to_homomer_stub`.
    #[must_use]
    pub fn new_stub(
        chain_id: u32,
        identical_to_chain_id: Option<u32>,
        header: String,
        seq_len: usize,
        evidence_coverage: EvidenceCoverageDto,
    ) -> Self {
        Self {
            chain_id,
            identical_to_chain_id,
            header,
            seq_len,
            matched_accession: None,
            matched_seq_id: None,
            cluster_id: None,
            family_name: None,
            cluster_neff: None,
            cluster_neff_basis: None,
            msa_neff: None,
            msa_neff_basis: None,
            msa_pool_rows: None,
            msa_source: None,
            homolog_count: 0,
            has_signal_peptide: false,
            signal_peptide_cleavage_pos: None,
            tm_helices: 0,
            tm_orientation: None,
            subcellular_localization: None,
            coiled_coils: 0,
            max_hydro_19: None,
            gravy: None,
            cys_count: 0,
            aliphatic_index: None,
            primary_template: None,
            evidence_coverage,
            liability_motifs: Vec::new(),
            compartment_hints: Vec::new(),
            cofactors: Vec::new(),
            cleavage_profile: None,
            exact_mass: None,
            buffer_audit: None,
            domains: Vec::new(),
            unmodeled_3d_spans: Vec::new(),
            nglyc_sequon_spans: Vec::new(),
            construct_fitness: None,
            surface_audit: None,
            epistasis_gating_mode: None,
            epistasis_contact_source: None,
            epistasis_contact_template: None,
            epistasis: None,
        }
    }

    /// Projects a sequence-identical homomer copy (`identical_to_chain_id.is_some()`) into a
    /// compact wire stub carrying strictly `{ chain_id, identical_to_chain_id, header, seq_len,
    /// evidence_coverage }` (`INV-AUDIT-HOMOMER-STUB-3`, `INV-W5B-COVERAGE-SUMMARY-INVARIANT-2`).
    #[must_use]
    pub fn to_homomer_stub(&self) -> Self {
        Self::new_stub(
            self.chain_id,
            self.identical_to_chain_id,
            self.header.clone(),
            self.seq_len,
            self.evidence_coverage,
        )
    }
}

#[inline]
fn round_f32_to_f64_dp(val: f32, scale: f64) -> f64 {
    let v = f64::from(val);
    if v.is_finite() {
        let rounded = (v * scale).round() / scale;
        if rounded == 0.0 { 0.0 } else { rounded }
    } else {
        0.0
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde serialize_with requires &T signature"
)]
fn serialize_f32_3dp<S: serde::Serializer>(val: &f32, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64(round_f32_to_f64_dp(*val, 1000.0))
}

#[expect(
    clippy::ref_option,
    clippy::trivially_copy_pass_by_ref,
    reason = "serde serialize_with requires &Option<T> signature"
)]
fn serialize_opt_f32_3dp<S: serde::Serializer>(
    val: &Option<f32>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match val {
        Some(v) if v.is_finite() => serializer.serialize_f64(round_f32_to_f64_dp(*v, 1000.0)),
        _ => serializer.serialize_none(),
    }
}

#[expect(
    clippy::ref_option,
    clippy::trivially_copy_pass_by_ref,
    reason = "serde serialize_with requires &Option<T> signature"
)]
fn serialize_opt_f32_1dp<S: serde::Serializer>(
    val: &Option<f32>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match val {
        Some(v) if v.is_finite() => serializer.serialize_f64(round_f32_to_f64_dp(*v, 10.0)),
        _ => serializer.serialize_none(),
    }
}

#[expect(
    clippy::ref_option,
    clippy::trivially_copy_pass_by_ref,
    reason = "serde serialize_with requires &Option<T> signature"
)]
fn serialize_opt_f32_2dp<S: serde::Serializer>(
    val: &Option<f32>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match val {
        Some(v) if v.is_finite() => serializer.serialize_f64(round_f32_to_f64_dp(*v, 100.0)),
        _ => serializer.serialize_none(),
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
    #[serde(default)]
    pub cov_target: u8,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_f32_3dp"
    )]
    pub tm_score: Option<f32>,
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
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_f32_3dp"
    )]
    pub max_tm_score: Option<f32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_opt_f32_2dp"
    )]
    pub resolution_angstroms: Option<f32>,
}

macro_rules! define_audit_finding_dto {
    (
        $(#[$meta:meta])*
        pub struct $ty:ident {
            code_ty: $code_ty:ty,
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
        pub struct $ty {
            pub category: ConstructDiagnosticCategory,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub chain_id: Option<u32>,
            /// Sorted ascending, deduplicated 1-based chain IDs referenced by multi-chain complex
            /// findings (`INV-SEAM-7`); omitted (`0 B`) on single-chain findings.
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
            pub chain_ids: Vec<u32>,
            /// Sorted ascending, deduplicated 1-based expressed-construct spans (`<= 64` spans,
            /// `INV-W5B-SPANS-BOUNDED-6`); omitted (`0 B`) when no specific residue span applies.
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
            pub spans: Vec<ConstructSpan1>,
            pub code: $code_ty,
            pub message: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub action_kind: Option<DiagnosticActionKind>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub action_payload: Option<String>,
            /// Empirically calibrated posterior probability in `[0.0, 1.0]` for probabilistic
            /// diagnostics passing `INV-AUDIT-BAYESIAN-CALIBRATION-1` (strictly omitted on
            /// deterministic checks and abstained models).
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub posterior_probability: Option<f32>,
            /// Compact glass-box additive log-odds evidence ledger (`1..=4` terms) for
            /// probabilistic diagnostics (`RM-128` Phase 2B; omitted on deterministic checks).
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
            pub evidence_terms: Vec<pvault_core::biophysics::DiagnosticEvidenceTermDto>,
        }

        impl $ty {
            /// Returns `true` iff this finding applies to 1-based `chain_id` either directly via
            /// `self.chain_id` or as a multi-chain complex finding via `self.chain_ids`.
            #[inline]
            #[must_use]
            pub fn affects_chain(&self, chain_id: u32) -> bool {
                self.chain_id == Some(chain_id) || self.chain_ids.contains(&chain_id)
            }

            /// Constructs a finding scoped to `chain_id` (`Some(cid)` or complex `None`),
            /// deriving `category` from `code.category()` (`INV-AUDIT-STAGE-SSOT-4`).
            #[inline]
            #[must_use]
            pub fn for_scope(
                chain_id: Option<u32>,
                spans: Vec<ConstructSpan1>,
                code: $code_ty,
                message: String,
            ) -> Self {
                Self {
                    category: code.category(),
                    chain_id,
                    chain_ids: Vec::new(),
                    spans: normalize_finding_spans(spans),
                    code,
                    message,
                    action_kind: None,
                    action_payload: None,
                    posterior_probability: None,
                    evidence_terms: Vec::new(),
                }
            }

            /// Constructs a chain-scoped finding with optional multi-site `spans`.
            #[inline]
            #[must_use]
            pub fn for_chain(
                chain_id: u32,
                spans: Vec<ConstructSpan1>,
                code: $code_ty,
                message: String,
            ) -> Self {
                Self::for_scope(Some(chain_id), spans, code, message)
            }

            /// Constructs a chain-scoped finding with a single optional span.
            #[inline]
            #[must_use]
            pub fn for_chain_span(
                chain_id: u32,
                span: Option<ConstructSpan1>,
                code: $code_ty,
                message: String,
            ) -> Self {
                Self::for_scope(Some(chain_id), span.into_iter().collect(), code, message)
            }

            /// Constructs an assembly/report-scoped finding (`chain_id: None`).
            #[inline]
            #[must_use]
            pub fn for_complex(code: $code_ty, message: String) -> Self {
                Self::for_scope(None, Vec::new(), code, message)
            }

            /// Attaches normalized (non-zero, ascending, deduplicated) 1-based chain IDs.
            #[inline]
            #[must_use]
            pub fn with_chain_ids(mut self, mut chain_ids: Vec<u32>) -> Self {
                chain_ids.retain(|&id| id > 0);
                chain_ids.sort_unstable();
                chain_ids.dedup();
                self.chain_ids = chain_ids;
                self
            }

            /// Attaches a typed internal [`DiagnosticAction`] serialized onto wire fields.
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

            /// Attaches optional calibrated glass-box posterior probability and `<= 4` evidence terms.
            #[inline]
            #[must_use]
            pub fn with_opt_calibrated_evidence(
                self,
                evidence: Option<pvault_core::biophysics::CalibratedDiagnosticEvidence>,
            ) -> Self {
                match evidence {
                    Some(ev) => self.with_calibrated_evidence(ev),
                    None => self,
                }
            }
        }
    };
}

define_audit_finding_dto! {
    /// Deterministic, objective incompatibility emitted strictly in
    /// [`ConstructAuditReportDto::conflicts`] (`INV-W5B-EPISTEMIC-DISJOINT-1`).
    pub struct AuditConflictDto {
        code_ty: AuditConflictCode,
    }
}

define_audit_finding_dto! {
    /// Neutral, factual biophysical/structural/homology observation emitted strictly in
    /// [`ConstructAuditReportDto::observations`] (`INV-W5B-EPISTEMIC-DISJOINT-1`).
    pub struct AuditObservationDto {
        code_ty: AuditObservationCode,
    }
}

/// Concise abstention record for a skipped audit check (`INV-AUDIT-STAGE-SSOT-4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SkippedCheckDto {
    pub code: AuditSkippedCode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<u32>,
    /// Sorted ascending, deduplicated 1-based chain IDs for identical skipped checks rolled up
    /// across `>= 2` chains; omitted (`0 B`) on single-chain or complex-wide skips.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chain_ids: Vec<u32>,
    pub reason: String,
}

impl SkippedCheckDto {
    /// Returns `true` iff this skipped check applies to 1-based `chain_id` (single-chain match,
    /// grouped `chain_ids` membership, or complex-wide `chain_id: None && chain_ids.is_empty()`).
    #[inline]
    #[must_use]
    pub fn affects_chain(&self, chain_id: u32) -> bool {
        if self.chain_id == Some(chain_id) {
            return true;
        }
        if !self.chain_ids.is_empty() {
            return self.chain_ids.contains(&chain_id);
        }
        self.chain_id.is_none()
    }

    /// Constructs a chain-scoped skipped-check abstention record.
    #[inline]
    #[must_use]
    pub fn for_chain(chain_id: u32, code: AuditSkippedCode, reason: impl Into<String>) -> Self {
        Self {
            code,
            chain_id: Some(chain_id),
            chain_ids: Vec::new(),
            reason: reason.into(),
        }
    }

    /// Constructs a multi-chain grouped skipped-check abstention record with normalized
    /// (non-zero, sorted ascending, deduplicated) 1-based `chain_ids`.
    #[inline]
    #[must_use]
    pub fn for_chains(
        mut chain_ids: Vec<u32>,
        code: AuditSkippedCode,
        reason: impl Into<String>,
    ) -> Self {
        chain_ids.retain(|&id| id > 0);
        chain_ids.sort_unstable();
        chain_ids.dedup();
        Self {
            code,
            chain_id: None,
            chain_ids,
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
            chain_ids: Vec::new(),
            reason: reason.into(),
        }
    }
}

/// Disjoint multi-chain oxidizing covalent complex buffer audit component (`INV-W8-9`).
///
/// Each entry represents one connected component of `>= 2` disulfide-linked chains (or a covalent
/// homodimer/homomer) with its sorted 1-based `member_chain_ids` and exact stoichiometry-weighted
/// [`IsoelectricBufferAuditDto`].
#[derive(Clone, Debug, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CovalentComplexBufferComponentDto {
    pub member_chain_ids: Vec<u32>,
    pub buffer_audit: IsoelectricBufferAuditDto,
}

/// Unified Pre-Flight Construct Audit report returned across REST, CLI, MCP, Python SDK, and Web Workbench.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructAuditReportDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    /// Execution scope of this audit report (`INV-W9-LEDGER-DERIVED-1`).
    pub audit_scope: AuditScope,
    /// Always-present 7-modality epistemic check ledger mechanically derived by the single-pass
    /// post-assembly reducer (`INV-W9-LEDGER-DERIVED-1`, `INV-W9-SKIPPED-BIJECTION-2`).
    pub audit_checks: AuditChecksLedgerDto,
    /// Rolled-up 3-axis empirical evidence coverage across all chains (fail-closed componentwise
    /// minimum; `{ none, none, none }` on empty/0-chain reports).
    pub evidence_coverage: EvidenceCoverageDto,
    pub detected_conflicts: usize,
    pub partial_checks: usize,
    pub not_evaluated_checks: usize,
    pub observation_count: usize,
    pub skipped_count: usize,
    pub intent: ConstructCompartmentIntent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<ExpressionHost>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub template_caveats: Vec<TemplateCaveatKind>,
    pub novelty_status: ConstructNoveltyStatus,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub paired_species_count: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub operon_pair_count: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    pub compartment_conflict: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub compartment_summary: String,
    /// Canonical primary multi-chain covalent complex buffer audit (lowest canonical `member_chain_ids`;
    /// omitted on monomers, non-covalent complexes, reducing audits, or `summary` detail; `INV-W8-9`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complex_buffer_audit: Option<IsoelectricBufferAuditDto>,
    /// All disjoint multi-chain oxidizing covalent complex components with their exact sorted
    /// `member_chain_ids` and stoichiometry-weighted buffer audits (`INV-W8-9`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covalent_complex_components: Vec<CovalentComplexBufferComponentDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactors: Vec<CofactorAnnotationDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_pdb_assemblies: Vec<SharedPdbAssemblyDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflicts: Vec<AuditConflictDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observations: Vec<AuditObservationDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<SkippedCheckDto>,
    pub chains: Vec<ChainViabilityDto>,
    /// Hoisted batch leaderboard metadata (`ranking_mode`, `fitness_source`, `neff`, `vep_model`)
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
    /// Optional LC-MS intact-mass proteoform matching, native-MS stoichiometry, and proteolytic
    /// digest section (`None` / `0 B` on default audits when `query.mass_spec.is_none()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_spec: Option<crate::mass_spec::ConstructMassSpecReportDto>,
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
    pub(crate) fn representative_chain_id(&self, chain_id: u32) -> u32 {
        self.chains
            .iter()
            .find(|c| c.chain_id == chain_id)
            .and_then(|c| c.identical_to_chain_id)
            .unwrap_or(chain_id)
    }

    /// Returns `true` iff `code` appears in `conflicts`.
    #[inline]
    #[must_use]
    pub fn has_conflict_code(&self, code: AuditConflictCode) -> bool {
        self.conflicts.iter().any(|c| c.code == code)
    }

    /// Returns `true` iff `code` appears in `observations`.
    #[inline]
    #[must_use]
    pub fn has_observation_code(&self, code: AuditObservationCode) -> bool {
        self.observations.iter().any(|o| o.code == code)
    }

    /// Returns `true` iff `code` was skipped at report level or on any chain.
    #[inline]
    #[must_use]
    pub fn has_skipped_code(&self, code: AuditSkippedCode) -> bool {
        self.skipped.iter().any(|s| s.code == code)
    }

    /// Resolves the canonical top-level `cluster_id` across CLI and MCP surfaces
    /// (`INV-W12-UNANCHORED-AND-VEP-HONESTY-6`): returns `None` whenever `CLUSTER_HOMOLOGY_MISMATCH`
    /// fired (never echoing a rejected mismatched cluster pin at top level).
    #[must_use]
    pub fn resolved_top_level_cluster_id(
        &self,
        explicit_cid: Option<pvault_core::types::ClusterId>,
    ) -> Option<u32> {
        if self.has_observation_code(AuditObservationCode::ClusterHomologyMismatch) {
            return None;
        }
        explicit_cid
            .map(pvault_core::types::ClusterId::get)
            .or_else(|| {
                (self.chains.len() == 1).then(|| {
                    self.chains[0].cluster_id.or_else(|| {
                        self.chains[0]
                            .epistasis
                            .as_ref()
                            .map(|e| e.cluster_id.get())
                    })
                })?
            })
    }

    /// Returns `true` iff `code` applies to 1-based `chain_id` in `conflicts`.
    #[inline]
    #[must_use]
    pub fn has_chain_conflict_code(&self, chain_id: u32, code: AuditConflictCode) -> bool {
        let rep_id = self.representative_chain_id(chain_id);
        self.conflicts
            .iter()
            .any(|c| c.code == code && (c.affects_chain(chain_id) || c.affects_chain(rep_id)))
    }

    /// Returns `true` iff `code` applies to 1-based `chain_id` in `observations`.
    #[inline]
    #[must_use]
    pub fn has_chain_observation_code(&self, chain_id: u32, code: AuditObservationCode) -> bool {
        let rep_id = self.representative_chain_id(chain_id);
        self.observations
            .iter()
            .any(|o| o.code == code && (o.affects_chain(chain_id) || o.affects_chain(rep_id)))
    }

    /// Returns `true` iff `code` was skipped for 1-based `chain_id` (resolving homomer duplicates
    /// to their canonical representative and honoring grouped `chain_ids`).
    #[inline]
    #[must_use]
    pub fn has_chain_skipped_code(&self, chain_id: u32, code: AuditSkippedCode) -> bool {
        let rep_id = self.representative_chain_id(chain_id);
        self.skipped
            .iter()
            .any(|s| s.code == code && (s.affects_chain(chain_id) || s.affects_chain(rep_id)))
    }
}

/// Alias preserving type-name ergonomics inside [`pvault_query::service::ColabFoldArchiveBundle`].
pub type ComplexViabilityReportDto = ConstructAuditReportDto;

/// Cohesive stack-only `Copy` expression and audit policy context derived once from
/// [`ConstructAuditQuery`] (`RM-144`, `INV-HOST-1`, `INV-W9-EXPLICIT-HOST-3`).
///
/// Guarantees by construction that `effective_host == ExpressionHost::resolve_effective_opt(host)`
/// across all diagnostic, DTO gating, wire normalization, and multimer stages.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AuditPolicyContext {
    pub intent: ConstructCompartmentIntent,
    pub host: Option<ExpressionHost>,
    pub effective_host: EffectiveExpressionHost,
    pub include_epistasis: bool,
}

impl AuditPolicyContext {
    /// Constructs a policy context deriving `effective_host` deterministically from `host`
    /// (`None` -> `EffectiveExpressionHost::Unspecified`, `INV-W9-EXPLICIT-HOST-3`).
    #[inline]
    #[must_use]
    pub(crate) const fn new(
        intent: ConstructCompartmentIntent,
        host: Option<ExpressionHost>,
        include_epistasis: bool,
    ) -> Self {
        Self {
            intent,
            host,
            effective_host: ExpressionHost::resolve_effective_opt(host),
            include_epistasis,
        }
    }

    /// Derives an [`AuditPolicyContext`] directly from a [`ConstructAuditQuery`].
    #[inline]
    #[must_use]
    pub(crate) const fn from_query(query: &ConstructAuditQuery<'_>) -> Self {
        Self::new(query.intent, query.host, query.include_epistasis)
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
#[derive(Clone)]
pub struct ConstructAuditQuery<'a> {
    pub fasta_or_seq: &'a str,
    pub vault_name: Option<&'a str>,
    pub cluster_selector: Option<ClusterSelector<'a>>,
    /// Optional polymorphic wild-type reference parent (staged `@s_<16-hex>[#<chain>]`, inline
    /// `.pdb`/`.cif` coordinates, vault accession, `.p3d` chain accession, FASTA record(s), or
    /// raw IUPAC amino-acid sequence) (`INV-PR3-PARENT-EXACT-DIFF-5`, `INV-PARENT-ZERO-FALLTHROUGH-1`).
    pub parent: Option<&'a str>,
    /// Optional explicit chain selector when `parent` is a multi-chain `.pdb`/`.cif` structure
    /// or staged `@s_<16-hex>` handle (`INV-INLINE-3D-CHAIN-MATCH-3`).
    pub parent_chain: Option<&'a str>,
    /// Optional tenant-scoped resolver for `@s_<16-hex>` staged 3D structure handles
    /// (`INV-STAGED-STRUCT-TENANT-BOUND-4`, `INV-SPLIT-DAG-1`).
    pub staged_structure_resolver: Option<&'a dyn pvault_query::service::StagedStructureResolver>,
    pub candidate_seqs: Option<&'a RoaringBitmap>,
    pub intent: ConstructCompartmentIntent,
    pub host: Option<ExpressionHost>,
    pub pairing_strategy: ParalogPairingStrategy,
    pub pass_mode: HomologSearchPassMode,
    pub max_active_cols: usize,
    pub top_k: usize,
    pub dms_top_k: Option<usize>,
    pub include_epistasis: bool,
    pub detail: AuditDetailLevel,
    pub include_curves: bool,
    pub batch_construct_seqs: Option<&'a [String]>,
    /// Optional parent-relative mutation shorthand specs (`1..=128`, e.g. `"V01=S100R"`,
    /// `"V02=A42V:K89E"`, `"V03=del54-56"`), mutually exclusive with `batch_construct_seqs`
    /// (`INV-MUTATION-SPEC-SSOT-3`).
    pub mutations: Option<&'a [String]>,
    pub dms_span: Option<ConstructSpan1>,
    /// Optional coding-DNA input translation mode (defaults to `Off` across CLI/MCP/REST/SDK).
    pub dna_input_mode: pvault_core::dna::DnaInputMode,
    /// Opt-in synthesis-ready codon optimization, QC, glass-box edits, and PCR primers (`Off` by default).
    pub emit_dna: DnaEmitMode,
    /// Optional list of restriction enzyme names or `4..=12 bp` ACGT motifs to avoid when `emit_dna.is_enabled()`.
    pub avoid_enzymes: Option<&'a [String]>,
    /// Opt-in LC-MS intact-mass matching, native-MS stoichiometry & proteolytic digest query
    /// (`None` by default -> `0` compute & `0 B` wire overhead; `INV-MS-AUDIT-FRAME-AND-ZERO-OVERHEAD-3`).
    pub mass_spec: Option<crate::mass_spec::ConstructMassSpecQuery>,
}

impl core::fmt::Debug for ConstructAuditQuery<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ConstructAuditQuery")
            .field("fasta_or_seq", &self.fasta_or_seq)
            .field("vault_name", &self.vault_name)
            .field("cluster_selector", &self.cluster_selector)
            .field("parent", &self.parent)
            .field("parent_chain", &self.parent_chain)
            .field(
                "has_staged_structure_resolver",
                &self.staged_structure_resolver.is_some(),
            )
            .field("intent", &self.intent)
            .field("host", &self.host)
            .field("include_epistasis", &self.include_epistasis)
            .field("detail", &self.detail)
            .field("dms_span", &self.dms_span)
            .field("dna_input_mode", &self.dna_input_mode)
            .field("emit_dna", &self.emit_dna)
            .finish_non_exhaustive()
    }
}

/// Stage-0/1 provenance of a resolved explicit wild-type `parent` chain
/// (`INV-PR3-PARENT-EXACT-DIFF-5`, `INV-INLINE-3D-NO-P3D-ALIAS-2`).
#[derive(Clone)]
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
    InlineStructure {
        label: String,
        chain_label: String,
        precomputed_3d: std::sync::Arc<pvault_query::service::discovery::PrecomputedCluster3d>,
    },
    RawSequence {
        label: String,
    },
}

impl core::fmt::Debug for ResolvedParentSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::VaultSequence {
                seq_id,
                cluster_id,
                accession,
            } => f
                .debug_struct("VaultSequence")
                .field("seq_id", seq_id)
                .field("cluster_id", cluster_id)
                .field("accession", accession)
                .finish(),
            Self::P3dTemplate {
                chain_id,
                accession,
            } => f
                .debug_struct("P3dTemplate")
                .field("chain_id", chain_id)
                .field("accession", accession)
                .finish(),
            Self::InlineStructure {
                label,
                chain_label,
                precomputed_3d,
            } => f
                .debug_struct("InlineStructure")
                .field("label", label)
                .field("chain_label", chain_label)
                .field("atoms_len", &precomputed_3d.atoms0.len())
                .finish(),
            Self::RawSequence { label } => {
                f.debug_struct("RawSequence").field("label", label).finish()
            }
        }
    }
}

impl PartialEq for ResolvedParentSource {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::VaultSequence {
                    seq_id: a_sid,
                    cluster_id: a_cid,
                    accession: a_acc,
                },
                Self::VaultSequence {
                    seq_id: b_sid,
                    cluster_id: b_cid,
                    accession: b_acc,
                },
            ) => a_sid == b_sid && a_cid == b_cid && a_acc == b_acc,
            (
                Self::P3dTemplate {
                    chain_id: a_cid,
                    accession: a_acc,
                },
                Self::P3dTemplate {
                    chain_id: b_cid,
                    accession: b_acc,
                },
            ) => a_cid == b_cid && a_acc == b_acc,
            (
                Self::InlineStructure {
                    label: a_lbl,
                    chain_label: a_ch,
                    precomputed_3d: a_p3d,
                },
                Self::InlineStructure {
                    label: b_lbl,
                    chain_label: b_ch,
                    precomputed_3d: b_p3d,
                },
            ) => a_lbl == b_lbl && a_ch == b_ch && std::sync::Arc::ptr_eq(a_p3d, b_p3d),
            (Self::RawSequence { label: a }, Self::RawSequence { label: b }) => a == b,
            _ => false,
        }
    }
}

impl Eq for ResolvedParentSource {}

/// Validated, bounded (`10..=16,384 aa`) Stage-0/1 explicit wild-type `parent` chain
/// (`INV-PR3-PARENT-EXACT-DIFF-5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedParentChain {
    pub(crate) label: String,
    pub(crate) residues: Vec<Residue>,
    pub(crate) source: ResolvedParentSource,
    /// When a vault parent resolved to a domain-sliced `/start-end` entry without a canonical
    /// `.p3d` full-length upgrade, records the vault slice coordinates so Stage 4 emits
    /// `PARENT_DOMAIN_SLICE_OFFSET` (immune to `replace_with_seeded_chains`).
    pub(crate) domain_slice_span: Option<pvault_core::types::CanonicalSpan1>,
}

/// Closed 1-byte classifier of the primary audit target supplied at Stage 0 ingress
/// (`INV-PR2-DEFAULTS-SSOT-1`).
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
    /// `Sequence` (non-empty `sequence` OR `parent`) > `BatchOrDms` > `ClusterOrWhereOnly` > `Empty`
    /// (`INV-CORE-UNIFIED-PIPELINE-7`).
    #[inline]
    #[must_use]
    pub const fn classify(
        has_sequence_or_parent: bool,
        has_batch_or_dms: bool,
        has_cluster_or_where: bool,
    ) -> Self {
        if has_sequence_or_parent {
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
/// (`INV-PR2-DEFAULTS-SSOT-1`, `INV-CORE-UNIFIED-PIPELINE-7`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EpistasisResolutionInput {
    pub explicit_include_epistasis: Option<bool>,
    pub target: AuditTargetKind,
    pub has_explicit_max_active_cols: bool,
}

/// Canonical Stage 0 Single Source of Truth for Construct Audit defaults across CLI, MCP, REST,
/// Python SDK, and HTTP/MCP admission classifiers (`INV-PR2-DEFAULTS-SSOT-1`).
pub struct ConstructAuditDefaults;

impl ConstructAuditDefaults {
    pub const INTENT: ConstructCompartmentIntent = ConstructCompartmentIntent::Cytosolic;
    pub const HOST: Option<ExpressionHost> = None;
    pub const PAIRING_STRATEGY: ParalogPairingStrategy = ParalogPairingStrategy::BestIdentity;
    pub const PASS_MODE: HomologSearchPassMode = HomologSearchPassMode::TwoPassAdaptive;
    pub const MAX_ACTIVE_COLS: usize = 48;
    pub const TOP_K: usize = 16;
    pub const MCP_TOP_K: usize = 8;
    pub const INCLUDE_EPISTASIS: bool = false;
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
    /// - Explicit `Some(v)` always wins (including `Some(false)` on cluster-only requests).
    /// - When omitted (`None`), activates iff `has_explicit_max_active_cols` or
    ///   `target == AuditTargetKind::ClusterOrWhereOnly`. Both `sequence=` and `parent=` classify
    ///   as `AuditTargetKind::Sequence` and default `include_epistasis == false` (reserving
    ///   `include_epistasis` strictly for Potts DCA `top_couplings`, while `FullAdaptive` +
    ///   `PVVEP07` runs unconditionally on both `sequence=` and `parent=`;
    ///   `INV-CORE-UNIFIED-PIPELINE-7`).
    #[inline]
    #[must_use]
    pub const fn resolve_include_epistasis(input: EpistasisResolutionInput) -> bool {
        match input.explicit_include_epistasis {
            Some(v) => v,
            None => {
                input.has_explicit_max_active_cols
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
            parent_chain: None,
            staged_structure_resolver: None,
            candidate_seqs: None,
            intent: ConstructAuditDefaults::INTENT,
            host: ConstructAuditDefaults::HOST,
            pairing_strategy: ConstructAuditDefaults::PAIRING_STRATEGY,
            pass_mode: ConstructAuditDefaults::PASS_MODE,
            max_active_cols: ConstructAuditDefaults::MAX_ACTIVE_COLS,
            top_k: ConstructAuditDefaults::TOP_K,
            dms_top_k: None,
            include_epistasis: ConstructAuditDefaults::INCLUDE_EPISTASIS,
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
            mass_spec: None,
        }
    }

    /// Attaches opt-in LC-MS intact-mass / proteolytic digest query parameters.
    #[inline]
    #[must_use]
    pub fn with_mass_spec(mut self, mass_spec: crate::mass_spec::ConstructMassSpecQuery) -> Self {
        self.mass_spec = Some(mass_spec);
        self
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

    /// Sets the explicit target expression host (`EColi`, `Mammalian`, `Insect`, `Yeast`).
    #[inline]
    #[must_use]
    pub const fn with_host(mut self, host: ExpressionHost) -> Self {
        self.host = Some(host);
        self
    }

    /// Sets an optional target expression host (`None` skips host-specific leader & codon checks).
    #[inline]
    #[must_use]
    pub const fn with_opt_host(mut self, host: Option<ExpressionHost>) -> Self {
        self.host = host;
        self
    }

    /// Returns the derived [`AuditPolicyContext`] for this query.
    #[inline]
    #[must_use]
    pub(crate) const fn policy(&self) -> AuditPolicyContext {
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
