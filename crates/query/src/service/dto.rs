//! Canonical DTOs and Domain Filter Specifications (`pvault_query::service::dto`).

pub(crate) use crate::dsl::MetadataFilterReport;
pub use crate::dsl::{
    ConformationFilter, FilterExpr, FilterPageRequest, FilterSortOrder, FilteredSeqRecordDto,
    MetadataFilterSpec, MetadataFilterSummaryDto, TaxonCountDto, TerminiFlagsDto,
};
pub use pvault_3d::{
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DistanceConstraintSpec, HseSapInput, MAX_3D_CONSTELLATION_CANDIDATES,
    MAX_CONSTELLATION_CONSTRAINTS, ResidueAtomAnchor, ResidueEvolutionaryPrior,
    SpatialConservationSummaryDto, compute_spatial_conservation_hse_sap_with_input,
};
use pvault_core::biophysics::SignalPeptideProvenance;
pub use pvault_core::biophysics::{
    BiophysicsSummaryDto, BufferZoneVerdict, CleavageMatureProfileDto, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, HostNDegronOutcomeDto, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, LinkerClass, MapExcisionOutcome, NDegronAuditDto, NDegronPathway,
    NDegronStabilityTier, TerminalBoundaryCapAuditDto, classify_buffer_zone_ph74,
    evaluate_n_degron_audit,
};
use pvault_core::types::{
    Canonical, CanonicalPos1, CanonicalSpan1, CentroidCol1, CentroidColSpan1, ConstructSpan1,
    DatasetProvenance, Member, MemberSpan1, PolymerGapRun, SeqId, StructureSourceSummaryDto,
    VaultEntityKind,
};
use pvault_core::wire::serde_skip::{is_false, is_zero_u16};
pub use pvault_storage::p3d::{
    ConformationComparisonDto, Geometry3dReportDto, GeometryCoordinateFrame,
    ResidueContactMeasurementDto, ResidueContactQuery, StoredEnsemble3D,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

/// Hard upper bound on residue contact pairs evaluated per `measure_3d_geometry` call.
pub const MAX_CONTACT_PAIRS: usize = 64;

/// Section breakdown entry inside [`VaultOverviewDto`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VaultSectionDto {
    pub index: usize,
    pub name: String,
    pub offset: u64,
    pub byte_len: u64,
    pub crc32c: u32,
    pub megabytes: f64,
    pub bits_per_residue: f64,
}

/// Vault-wide binary layout and compression summary returned by `VaultService::vault_overview`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VaultOverviewDto {
    #[serde(default)]
    pub entity_kind: VaultEntityKind,
    pub topology_mode: u8,
    pub flags: u64,
    pub total_clusters: u64,
    pub total_sequences: u64,
    pub total_conformations: u64,
    pub total_residues: u64,
    pub total_bytes: u64,
    pub bits_per_residue: f64,
    pub sections: Vec<VaultSectionDto>,
    #[serde(default)]
    pub provenance: DatasetProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structure_provenance: Option<DatasetProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub companion_taxonomy_provenance: Option<DatasetProvenance>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub structure_sources: Vec<StructureSourceSummaryDto>,
    /// Compact 16-bin startup-sampled distribution summaries for numeric filter columns
    /// (`INV-HIST-SPARKLINE-MCP-BOUND-5`); always stripped from MCP responses.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub column_distributions: Vec<pvault_core::column_stats::ColumnDistributionSummaryDto>,
    /// Closed runtime availability & descriptor for zero-copy `PVVEP08` variant-effect
    /// weights (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vep: Option<super::pvvep::VepRuntimeStatus>,
    /// Closed runtime availability & descriptor for zero-copy `PVTOPO01` neural topology weights
    /// (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topo: Option<super::pvtopo::TopoRuntimeStatus>,
}

/// Per-column conservation and Shannon entropy summary computed without materializing `.a3m` strings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConservedColumnDto {
    /// 1-based centroid column coordinate (`INV-SCHEMA-CANONICAL-DTO-7`).
    pub col_1based: CentroidCol1,
    /// Dominant canonical amino acid character at this column.
    pub dominant_residue: String,
    /// Fraction of non-gap residues matching the dominant residue (`0.0..=1.0`).
    pub conservation: f32,
    /// Non-gap occupancy across all cluster members (`0.0..=1.0`).
    pub occupancy: f32,
    /// Shannon entropy in bits (`[0.0, 4.322]`), rounded to 3 decimal places.
    pub shannon_entropy_bits: f32,
}

/// Closed 1-byte alignment method discriminator for cross-cluster centroid reconciliation
/// (`E64`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`, `size_of::<Option<_>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum CrossClusterAlignmentMethod {
    /// Identity alignment for the anchor cluster itself (zero DP).
    #[serde(rename = "anchor_self")]
    AnchorSelf = 1,
    /// Foldseek joint `1 * BLOSUM62 + 2 * State3Di-v2` affine-gap SW verified by Kabsch
    /// `TM-score >= 0.50` and `core_cov >= 50%`.
    #[serde(rename = "joint_1d_3di")]
    Joint1d3di = 2,
    /// 1D BLOSUM62 affine-gap Gotoh alignment passing `pct_id_aligned >= 30%` and `core_cov >= 50%`.
    #[default]
    #[serde(rename = "sequence_1d_gotoh")]
    Sequence1dGotoh = 3,
}

impl CrossClusterAlignmentMethod {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnchorSelf => "anchor_self",
            Self::Joint1d3di => "joint_1d_3di",
            Self::Sequence1dGotoh => "sequence_1d_gotoh",
        }
    }
}

/// Closed 1-byte abstention reason discriminator when a secondary cluster is excluded from a
/// cross-cluster alignment frame (`E64`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum CrossClusterAbstentionReason {
    /// Secondary cluster fell in the `< 30%`-ID twilight zone (or `< 50%` 1D core coverage) and
    /// lacked a `.p3d` structural anchor on either the anchor or secondary cluster.
    #[default]
    #[serde(rename = "twilight_zone_no_3d_anchor")]
    TwilightZoneNo3dAnchor = 1,
    /// Both anchor and secondary had `.p3d` structures, secondary fell below the `>= 30%`-ID 1D
    /// gate, and joint `1D+3Di` failed Kabsch `TM-score >= 0.50` or `core_cov >= 50%`.
    #[serde(rename = "fold_mismatch_below_tm_threshold")]
    FoldMismatchBelowTmThreshold = 2,
    /// Degenerate empty centroid or zero aligned columns.
    #[serde(rename = "no_valid_alignment")]
    NoValidAlignment = 3,
}

impl CrossClusterAbstentionReason {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TwilightZoneNo3dAnchor => "twilight_zone_no_3d_anchor",
            Self::FoldMismatchBelowTmThreshold => "fold_mismatch_below_tm_threshold",
            Self::NoValidAlignment => "no_valid_alignment",
        }
    }
}

/// Closed 1-byte anchor-frame provenance discriminator for cross-cluster operations
/// (`E64`, `INV-E64-UNION-AUTO-ANCHOR-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CrossClusterAnchorOrigin {
    /// Anchored on an originating `homolog_align` or `structural_3di` query sequence/structure.
    #[default]
    ProvenanceQuery = 1,
    /// Provenance-free union handle auto-anchored on the largest surviving cluster (tie-broken by
    /// `.p3d` availability, then lowest `ClusterId`).
    AutoLargestCluster = 2,
    /// Explicitly pinned via CLI `--anchor`, REST `anchor_cluster`, or Python SDK `anchor_cluster`.
    ExplicitAnchorCluster = 3,
}

impl CrossClusterAnchorOrigin {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProvenanceQuery => "provenance_query",
            Self::AutoLargestCluster => "auto_largest_cluster",
            Self::ExplicitAnchorCluster => "explicit_anchor_cluster",
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<CrossClusterAlignmentMethod>() == 1);
    assert!(core::mem::size_of::<Option<CrossClusterAlignmentMethod>>() == 1);
    assert!(core::mem::size_of::<CrossClusterAbstentionReason>() == 1);
    assert!(core::mem::size_of::<Option<CrossClusterAbstentionReason>>() == 1);
    assert!(core::mem::size_of::<CrossClusterAnchorOrigin>() == 1);
    assert!(core::mem::size_of::<Option<CrossClusterAnchorOrigin>>() == 1);
};

/// Per-cluster structural/sequence alignment telemetry emitted by cross-cluster inspect, MSA,
/// and contrast endpoints (`E64`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CrossClusterClusterAlignmentDto {
    pub cluster_id: u32,
    pub alignment_method: CrossClusterAlignmentMethod,
    pub pct_id_1d: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tm_score: Option<f32>,
    pub aligned_core_cols: u16,
    pub core_cov_pct: u8,
}

/// Per-cluster abstention telemetry when a secondary cluster fails the twilight-zone 3Di fold
/// gate (`E64`, `INV-E64-TWILIGHT-3DI-FOLD-GATE-3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CrossClusterAbstainedClusterDto {
    pub cluster_id: u32,
    pub reason: CrossClusterAbstentionReason,
    pub pct_id_1d: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tm_score: Option<f32>,
    pub aligned_core_cols: u16,
    pub core_cov_pct: u8,
}

/// Aggregate abstention summary surfaced alongside cross-cluster inspect, MSA, and contrast
/// outputs whenever `>= 1` secondary cluster is excluded by the twilight-zone 3Di fold gate (`E64`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CrossClusterAbstentionSummaryDto {
    pub total_abstained_clusters: u32,
    pub twilight_zone_no_3d_anchor_count: u32,
    pub fold_mismatch_below_tm_threshold_count: u32,
    pub no_valid_alignment_count: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clusters: Vec<CrossClusterAbstainedClusterDto>,
}

impl CrossClusterAbstentionSummaryDto {
    /// Returns a bounded copy retaining exact aggregate counts while capping `clusters` to
    /// `max_inline` rows for MCP `INV-5.1` `< 16,384 B` wire safety.
    #[must_use]
    pub fn truncated_for_wire(&self, max_inline: usize) -> Self {
        Self {
            total_abstained_clusters: self.total_abstained_clusters,
            twilight_zone_no_3d_anchor_count: self.twilight_zone_no_3d_anchor_count,
            fold_mismatch_below_tm_threshold_count: self.fold_mismatch_below_tm_threshold_count,
            no_valid_alignment_count: self.no_valid_alignment_count,
            clusters: self.clusters.iter().take(max_inline).cloned().collect(),
        }
    }
}

/// Structured JSON envelope returned by `GET /api/v1/cluster/union/export.a3m?format=json`
/// (`E64`, preserving 4-surface alignment & abstention telemetry parity with MCP & Python SDK).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct UnionMsaResponseDto {
    pub alignment_basis: crate::reader::TreeAlignmentBasis,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_cluster_id: Option<u32>,
    pub anchor_origin: CrossClusterAnchorOrigin,
    pub cluster_count: u32,
    pub clusters_evaluated: u32,
    pub sequences_written: usize,
    pub candidate_seq_count: u32,
    pub query_columns: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cluster_alignments: Vec<CrossClusterClusterAlignmentDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstained_clusters: Option<CrossClusterAbstentionSummaryDto>,
    pub a3m: String,
}

/// Cluster inspection report returned by `VaultService::inspect_cluster`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ClusterInspectionDto {
    pub cluster_id: u32,
    #[serde(default)]
    pub entity_kind: VaultEntityKind,
    pub family_id: Option<u32>,
    pub family_name: Option<String>,
    pub centroid_seq_id: u32,
    pub centroid_accession: String,
    pub centroid_description: String,
    /// `true` iff the cluster centroid is a N- or C-terminally incomplete fragment on a full-length
    /// vault (`false` on `DomainSlice` vaults; omitted on wire when `false`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub centroid_is_fragment: bool,
    pub member_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intact_n_term_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intact_c_term_count: Option<u32>,
    pub centroid_len: u16,
    pub mean_pct_id: u64,
    pub distinct_tax_count: usize,
    #[serde(default)]
    pub neff: f32,
    #[serde(default)]
    pub neff_per_sqrt_len: f32,
    /// Cluster-level Horvitz–Thompson Ekeberg 80%-ID `Neff` estimate when inspecting a single
    /// cluster (`INV-NEFF-BASIS-TRANSPARENCY-4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_neff: Option<f32>,
    /// Explicit estimator basis (`"horvitz_thompson_cluster"` vs `"raw_sample_ekeberg_pool"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neff_basis: Option<pvault_core::types::NeffBasisKind>,
    /// Sampled MSA pool row count when `neff_basis == Some(RawSampleEkebergPool)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_pool_rows: Option<u32>,
    #[serde(default)]
    pub foldability_tier: String,
    /// Accession defining the 1-based coordinate frame of `most_conserved_columns` (cluster centroid).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conserved_columns_frame_accession: Option<String>,
    pub most_conserved_columns: Vec<ConservedColumnDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_superkingdoms: Vec<TaxonCountDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_clades: Vec<TaxonCountDto>,
    pub top_tax_ids: Vec<TaxonCountDto>,
    pub consensus_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_conservation: Option<SpatialConservationSummaryDto<Canonical>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_cofactors: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactor_contact_positions: Vec<CentroidCol1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment_basis: Option<crate::reader::TreeAlignmentBasis>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saturated_pair_fraction: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clusters_evaluated: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_cluster_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_origin: Option<CrossClusterAnchorOrigin>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cluster_alignments: Vec<CrossClusterClusterAlignmentDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstained_clusters: Option<CrossClusterAbstentionSummaryDto>,
}

/// Summary of additional domain bricks omitted when `LookupQuery::ExactAccession` falls back to
/// stem lookup on one or more `VaultEntityKind::DomainSlice` vaults (`INV-LANE-A-4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactFallbackDomainOmission {
    pub additional_domains_omitted: usize,
    pub total_domains: usize,
    pub returned_domains: usize,
    pub affected_vaults: Vec<String>,
}

impl ExactFallbackDomainOmission {
    /// Formats an actionable surface hint instructing the caller to list all domains via
    /// `mode='domain_architecture'` (MCP/REST) or `--domains` (CLI).
    #[must_use]
    pub fn format_hint(&self, query: &str, cli_flag: bool) -> String {
        let q = query.trim();
        let action = if cli_flag {
            format!("Use `--domains '{q}'` to list all domains.")
        } else {
            "Use mode='domain_architecture' to list all domains.".to_owned()
        };
        if self.affected_vaults.len() == 1 {
            let v = &self.affected_vaults[0];
            format!(
                "Matched {} of {} domains for '{q}' on domain_slice vault '{v}'. {action}",
                self.returned_domains, self.total_domains
            )
        } else {
            let vaults = self.affected_vaults.join(", ");
            format!(
                "Omitted {} additional domain(s) for '{q}' across domain_slice vaults ({vaults}). {action}",
                self.additional_domains_omitted
            )
        }
    }
}

/// Pairs a serializable search response DTO with its underlying `RoaringBitmap` for stateful handle registration.
#[derive(Clone, Debug)]
pub struct SearchResultWithBitmap<T> {
    pub dto: T,
    pub matched_bitmap: RoaringBitmap,
}

/// Closed sum type selecting the target for 3D geometry measurement across CLI and MCP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Measure3dTarget {
    BySeqId(SeqId),
    ByAccession(String),
}

/// Closed 2-variant partner selector classification for inter-chain heavy-atom geometry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PartnerSelectorKind<'a> {
    /// Scan all Biological Assembly 1 / same-frame staged complex partners (`"*"`).
    AllAssemblyPartners,
    /// Scan a specific named partner chain or accession (e.g., `"5GAF_i"`, `"i"`, `"B"`).
    SpecificChain(&'a str),
}

/// Validated inter-chain heavy-atom partner geometry specification (`RM-196`,
/// `INV-GEOM-INTERCHAIN-HEAVY-ATOM-1`).
#[derive(Clone, Debug, PartialEq)]
pub struct PartnerGeometrySpec {
    pub partner_accession: String,
    pub interface_cutoff_a: pvault_3d::InterfaceCutoffA,
}

impl PartnerGeometrySpec {
    /// Parses optional `partner` and optional `interface_cutoff_a` (`0.5..=12.0 Å`, default `4.5 Å`).
    ///
    /// Empty or whitespace-only `partner` yields `Ok(None)` (still validating an explicit cutoff
    /// if provided so callers receive immediate feedback on invalid cutoffs).
    pub fn parse(
        partner: Option<&str>,
        interface_cutoff_a: Option<f32>,
    ) -> Result<Option<Self>, pvault_storage::p3d::GeometryCoordError> {
        let cutoff = match interface_cutoff_a {
            Some(raw) => pvault_3d::InterfaceCutoffA::try_new(raw).map_err(|bad| {
                pvault_storage::p3d::GeometryCoordError::InvalidInterfaceCutoff(format!("{bad}"))
            })?,
            None => pvault_3d::InterfaceCutoffA::DEFAULT,
        };
        let Some(clean) = partner.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        Ok(Some(Self {
            partner_accession: clean.to_owned(),
            interface_cutoff_a: cutoff,
        }))
    }

    /// Classifies this partner selector into wildcard (`"*"`) vs. single specific chain.
    #[inline]
    #[must_use]
    pub fn selector_kind(&self) -> PartnerSelectorKind<'_> {
        if self.partner_accession == "*" {
            PartnerSelectorKind::AllAssemblyPartners
        } else {
            PartnerSelectorKind::SpecificChain(&self.partner_accession)
        }
    }
}

/// Domain query for `VaultService::measure_3d_geometry`.
#[derive(Clone, Debug)]
pub struct Geometry3dQuery {
    pub seq_id: SeqId,
    pub contact_pairs: Vec<ResidueContactQuery>,
    pub constellation: Option<ConstellationSpec>,
    pub partner: Option<PartnerGeometrySpec>,
}

impl Geometry3dQuery {
    /// Constructs a bounded `Geometry3dQuery`, capping `contact_pairs` at [`MAX_CONTACT_PAIRS`] (`64`).
    #[must_use]
    pub fn new(seq_id: SeqId, mut contact_pairs: Vec<ResidueContactQuery>) -> Self {
        contact_pairs.truncate(MAX_CONTACT_PAIRS);
        Self {
            seq_id,
            contact_pairs,
            constellation: None,
            partner: None,
        }
    }

    /// Attaches an optional 3D geometric constellation / catalytic triad specification (`RM-46`).
    #[must_use]
    pub const fn with_constellation(mut self, spec: ConstellationSpec) -> Self {
        self.constellation = Some(spec);
        self
    }

    /// Attaches an optional inter-chain heavy-atom partner specification (`RM-196`).
    #[must_use]
    pub fn with_partner(mut self, spec: PartnerGeometrySpec) -> Self {
        self.partner = Some(spec);
        self
    }
}

/// Closed 2-variant deduplication mode for federated multi-vault queries (`Option<FederatedDedupMode>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FederatedDedupMode {
    /// Retains every matched hit across all queried vaults (`dedup=false`).
    RetainAll = 1,
    /// Deduplicates hits across vaults by biological identity (`(accession, seq_len)` or `(family_name, residue_span)`).
    #[default]
    DeduplicateByAccessionAndLength = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FederatedDedupMode>>() == 1);

impl FederatedDedupMode {
    #[inline]
    #[must_use]
    pub const fn from_bool(dedup: bool) -> Self {
        if dedup {
            Self::DeduplicateByAccessionAndLength
        } else {
            Self::RetainAll
        }
    }
}

/// Closed 3-variant enrichment policy for sequence lookup (`Option<LookupEnrichment>` is 1 byte;
/// `INV-LOOKUP-FASTPATH-1`).
///
/// Decouples heavy per-row enrichment (exact residue biophysics and the ~1,300-pattern PROSITE
/// catalog reverse motif scan) from sub-millisecond accession, prefix, stem, and hash lookups.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LookupEnrichment {
    /// $O(1)$ Section 6 `SoaBiophysView` + `PVOVF1` quantized biophysics (zero residue scan,
    /// zero PROSITE motif scan). Falls back to exact residue hydration only when Section 6 is absent.
    #[default]
    #[serde(rename = "fast")]
    FastSoa = 1,
    /// Exact 19-metric biophysics reusing persisted Section 6 + `PVOVF1` topology (zero Hessa/Lupas/SP/IDR
    /// recomputation, zero PROSITE motif scan). Guarantees 1:1 parity with `StructureSceneDto.biophysics`.
    #[serde(rename = "exact")]
    ExactBiophysics = 2,
    /// Exact 19-metric biophysics plus full reverse PROSITE catalog motif scan (`matched_motifs`).
    #[serde(rename = "motifs")]
    WithMotifs = 3,
}

const _: () = assert!(core::mem::size_of::<Option<LookupEnrichment>>() == 1);

impl LookupEnrichment {
    /// Canonical wire string representation (`"fast"`, `"exact"`, `"motifs"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FastSoa => "fast",
            Self::ExactBiophysics => "exact",
            Self::WithMotifs => "motifs",
        }
    }

    /// Parses a wire enrichment token (`"fast"`, `"exact"`, `"motifs"`, case-insensitive ASCII).
    #[inline]
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("fast") {
            Some(Self::FastSoa)
        } else if trimmed.eq_ignore_ascii_case("exact") {
            Some(Self::ExactBiophysics)
        } else if trimmed.eq_ignore_ascii_case("motifs") {
            Some(Self::WithMotifs)
        } else {
            None
        }
    }

    /// Returns `true` iff this policy requests the reverse PROSITE motif catalog scan.
    #[inline]
    #[must_use]
    pub const fn includes_motifs(self) -> bool {
        matches!(self, Self::WithMotifs)
    }
}

/// Per-column 3D structural context mapped onto a cluster's canonical/centroid column frame
/// (`HseCoordinateMode::PolymerRebased` + gap-aware Kabsch–Sander DSSP Q3).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ClusterColumn3dContext {
    pub residue_1based: CanonicalPos1,
    pub hse_up: u8,
    pub dssp: char,
    pub quadrant: pvault_3d::HotspotQuadrant,
}

/// Complete single-column conservation entry emitted for `pvault_inspect_cluster` drill-down
/// conservation artifacts (`INV-W2A-SCI-EXACTNESS-5`), sharing exact 1:1 equations with
/// [`ConservedColumnDto`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClusterColumnConservationRow {
    pub col_1based: CentroidCol1,
    pub dominant_aa: char,
    pub occupancy: f32,
    pub shannon_entropy_bits: f32,
    pub conservation: f32,
    pub context_3d: Option<ClusterColumn3dContext>,
}

/// Combined single-pass cluster inspection summary plus full per-column conservation rows
/// (`INV-W2A-ZERO-REDUNDANT-PASS-4`).
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterInspectionWithColumns {
    pub dto: ClusterInspectionDto,
    pub columns: Vec<ClusterColumnConservationRow>,
    pub has_3d_mapping: bool,
}

/// Pure 3D structural surface & cysteine geometry summary emitted by `measure_3d_geometry`
/// (`INV-E-GEOM-NO-CONSERVATION-3`: excludes all evolutionary/MSA spatial conservation fields,
/// which are exclusively owned by `inspect_cluster`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SurfaceGeometry3dDto {
    pub mean_coord_8a: f32,
    pub mean_hse_up: f32,
    pub max_sap_8a: f32,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub folded_surface_residues_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disulfide_pairs: Vec<pvault_3d::DisulfideCysPairDto<Canonical>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub disulfide_pairs_total_count: u16,
    #[serde(default, skip_serializing_if = "is_false")]
    pub disulfide_pairs_truncated: bool,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub interchain_disulfide_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto<Canonical>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub exposed_free_cysteines_total_count: u16,
    #[serde(default, skip_serializing_if = "is_false")]
    pub exposed_free_cysteines_truncated: bool,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub buried_free_cysteines_count: u16,
    /// Sorted `1-based` canonical residue positions of unpaired buried free-thiol cysteines
    /// (capped at `MAX_REPORTED_CYS_AUDIT_ENTRIES`).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "pvault_3d::serialize_capped_metal_residues"
    )]
    pub buried_free_cysteine_positions: Vec<CanonicalPos1>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub metal_coordinated_cysteines_count: u16,
    /// Sorted `1-based` canonical residue positions directly coordinated to an active physiological
    /// metal ion or Fe-S cluster in 3D (capped at `MAX_REPORTED_CYS_AUDIT_ENTRIES`).
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "pvault_3d::serialize_capped_metal_residues"
    )]
    pub metal_coordinated_residues: Vec<CanonicalPos1>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ambiguous_cryoem_disulfide_pairs: Vec<pvault_3d::DisulfideCysPairDto<Canonical>>,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub ambiguous_cryoem_disulfide_cysteines_count: u16,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    pub protected_interface_residues_count: u16,
}

impl SurfaceGeometry3dDto {
    /// Projects strictly the pure 3D structural surface & cysteine metrics out of a
    /// [`SpatialConservationSummaryDto`], discarding all evolutionary/conservation fields.
    #[must_use]
    pub fn from_spatial_summary(sc: &SpatialConservationSummaryDto<Canonical>) -> Self {
        Self {
            mean_coord_8a: sc.mean_coord_8a,
            mean_hse_up: sc.mean_hse_up,
            max_sap_8a: sc.max_sap_8a,
            folded_surface_residues_count: sc.folded_surface_residues_count,
            disulfide_pairs: sc.disulfide_pairs.clone(),
            disulfide_pairs_total_count: sc.disulfide_pairs_total_count,
            disulfide_pairs_truncated: sc.disulfide_pairs_truncated,
            interchain_disulfide_cysteines_count: sc.interchain_disulfide_cysteines_count,
            exposed_free_cysteines: sc.exposed_free_cysteines.clone(),
            exposed_free_cysteines_total_count: sc.exposed_free_cysteines_total_count,
            exposed_free_cysteines_truncated: sc.exposed_free_cysteines_truncated,
            buried_free_cysteines_count: sc.buried_free_cysteines_count,
            buried_free_cysteine_positions: sc
                .buried_free_cysteine_positions
                .iter()
                .copied()
                .take(pvault_3d::MAX_REPORTED_CYS_AUDIT_ENTRIES)
                .collect(),
            metal_coordinated_cysteines_count: sc.metal_coordinated_cysteines_count,
            metal_coordinated_residues: sc
                .metal_coordinated_residues
                .iter()
                .copied()
                .take(pvault_3d::MAX_REPORTED_CYS_AUDIT_ENTRIES)
                .collect(),
            ambiguous_cryoem_disulfide_pairs: sc.ambiguous_cryoem_disulfide_pairs.clone(),
            ambiguous_cryoem_disulfide_cysteines_count: sc
                .ambiguous_cryoem_disulfide_cysteines_count,
            protected_interface_residues_count: sc.protected_interface_residues_count,
        }
    }

    /// Truncates `disulfide_pairs` to `max_len` while preserving
    /// `disulfide_pairs_total_count` and synchronizing `disulfide_pairs_truncated`
    /// (`INV-3DI-RECALL-DISULFIDE-TRUNC-4`).
    #[inline]
    pub fn truncate_disulfide_pairs(&mut self, max_len: usize) {
        self.disulfide_pairs.truncate(max_len);
        self.disulfide_pairs_truncated =
            self.disulfide_pairs.len() < usize::from(self.disulfide_pairs_total_count);
    }

    /// Truncates `exposed_free_cysteines` to `max_len` while preserving
    /// `exposed_free_cysteines_total_count` and synchronizing `exposed_free_cysteines_truncated`.
    #[inline]
    pub fn truncate_exposed_free_cysteines(&mut self, max_len: usize) {
        self.exposed_free_cysteines.truncate(max_len);
        self.exposed_free_cysteines_truncated = self.exposed_free_cysteines.len()
            < usize::from(self.exposed_free_cysteines_total_count);
    }
}

/// Canonical 4-surface wire DTO for `measure_3d_geometry` (`INV-E-GEOM-NO-CONSERVATION-3`).
///
/// Mirrors [`Geometry3dReportDto`] wire presence rules (including explicit `constellation_matches: []`
/// when `constellation_matched == Some(false)` and nullable `conformation_comparison`) while replacing
/// `spatial_conservation` with pure-3D [`SurfaceGeometry3dDto`].
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Measure3dGeometryReportWireDto {
    pub seq_id: u32,
    pub accession: String,
    pub seq_len: usize,
    #[serde(default)]
    pub modeled_len: usize,
    #[serde(default)]
    pub coordinate_frame: GeometryCoordinateFrame,
    #[serde(default)]
    pub canonical_span: Option<CanonicalSpan1>,
    pub anchor_stride: usize,
    pub pair_distances: Vec<ResidueContactMeasurementDto>,
    pub state3di_prefix_32: String,
    pub conformation_comparison: Option<ConformationComparisonDto>,
    #[serde(default)]
    pub surface_geometry: Option<SurfaceGeometry3dDto>,
    #[serde(default)]
    pub bound_cofactors: Vec<String>,
    #[serde(default)]
    pub cofactor_contact_positions: Vec<CanonicalPos1>,
    #[serde(default)]
    pub constellation_matched: Option<bool>,
    #[serde(default)]
    pub constellation_matches: Vec<ConstellationConstraintMatchDto<Canonical>>,
    #[serde(default)]
    pub constellation_alternatives: Vec<Vec<ConstellationConstraintMatchDto<Canonical>>>,
    #[serde(default)]
    pub polymer_gap_runs: Vec<PolymerGapRun>,
    #[serde(default)]
    pub unresolved_spans: Vec<pvault_3d::UnresolvedPolymerSpanDto>,
    #[serde(default)]
    pub partner_accession: Option<String>,
    #[serde(default)]
    pub interface_cutoff_a: Option<f32>,
    #[serde(default)]
    pub interchain_contacts: Vec<pvault_3d::InterchainHeavyAtomContactDto>,
    #[serde(default)]
    pub total_interchain_contacts: Option<usize>,
    #[serde(default)]
    pub interchain_contacts_truncated: bool,
    #[serde(default)]
    pub interchain_contacts_artifact_uri: Option<String>,
}

impl Measure3dGeometryReportWireDto {
    /// Converts a [`Geometry3dReportDto`] into the canonical 4-surface pure-3D wire DTO.
    #[must_use]
    pub fn from_geometry_report(rep: &Geometry3dReportDto) -> Self {
        Self {
            seq_id: rep.seq_id,
            accession: rep.accession.clone(),
            seq_len: rep.seq_len,
            modeled_len: rep.modeled_len,
            coordinate_frame: rep.coordinate_frame,
            canonical_span: rep.canonical_span,
            anchor_stride: rep.anchor_stride,
            pair_distances: rep.pair_distances.clone(),
            state3di_prefix_32: rep.state3di_prefix_32.clone(),
            conformation_comparison: rep.conformation_comparison.clone(),
            surface_geometry: rep
                .spatial_conservation
                .as_ref()
                .map(SurfaceGeometry3dDto::from_spatial_summary),
            bound_cofactors: rep.bound_cofactors.clone(),
            cofactor_contact_positions: rep.cofactor_contact_positions.clone(),
            constellation_matched: rep.constellation_matched,
            constellation_matches: rep.constellation_matches.clone(),
            constellation_alternatives: rep.constellation_alternatives.clone(),
            polymer_gap_runs: rep.polymer_gap_runs.clone(),
            unresolved_spans: rep.unresolved_spans.clone(),
            partner_accession: rep.partner_accession.clone(),
            interface_cutoff_a: rep.interface_cutoff_a,
            interchain_contacts: rep.interchain_contacts.clone(),
            total_interchain_contacts: rep.total_interchain_contacts,
            interchain_contacts_truncated: rep.interchain_contacts_truncated,
            interchain_contacts_artifact_uri: rep.interchain_contacts_artifact_uri.clone(),
        }
    }
}

impl Serialize for Measure3dGeometryReportWireDto {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Wire<'a> {
            seq_id: u32,
            accession: &'a str,
            seq_len: usize,
            modeled_len: usize,
            coordinate_frame: GeometryCoordinateFrame,
            #[serde(skip_serializing_if = "Option::is_none")]
            canonical_span: Option<CanonicalSpan1>,
            anchor_stride: usize,
            pair_distances: &'a [ResidueContactMeasurementDto],
            state3di_prefix_32: &'a str,
            conformation_comparison: &'a Option<ConformationComparisonDto>,
            #[serde(skip_serializing_if = "Option::is_none")]
            surface_geometry: &'a Option<SurfaceGeometry3dDto>,
            #[serde(skip_serializing_if = "slice_is_empty")]
            bound_cofactors: &'a [String],
            #[serde(skip_serializing_if = "slice_is_empty")]
            cofactor_contact_positions: &'a [CanonicalPos1],
            #[serde(skip_serializing_if = "Option::is_none")]
            constellation_matched: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            constellation_matches: Option<&'a [ConstellationConstraintMatchDto<Canonical>]>,
            #[serde(skip_serializing_if = "slice_is_empty")]
            constellation_alternatives: &'a [Vec<ConstellationConstraintMatchDto<Canonical>>],
            #[serde(skip_serializing_if = "slice_is_empty")]
            polymer_gap_runs: &'a [PolymerGapRun],
            #[serde(skip_serializing_if = "slice_is_empty")]
            unresolved_spans: &'a [pvault_3d::UnresolvedPolymerSpanDto],
            #[serde(skip_serializing_if = "Option::is_none")]
            partner_accession: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            interface_cutoff_a: Option<f32>,
            #[serde(skip_serializing_if = "slice_is_empty")]
            interchain_contacts: &'a [pvault_3d::InterchainHeavyAtomContactDto],
            #[serde(skip_serializing_if = "Option::is_none")]
            total_interchain_contacts: Option<usize>,
            #[serde(skip_serializing_if = "is_false")]
            interchain_contacts_truncated: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            interchain_contacts_artifact_uri: Option<&'a str>,
        }

        const fn slice_is_empty<T>(s: &&[T]) -> bool {
            s.is_empty()
        }

        let show_matches =
            self.constellation_matched.is_some() || !self.constellation_matches.is_empty();
        Wire {
            seq_id: self.seq_id,
            accession: &self.accession,
            seq_len: self.seq_len,
            modeled_len: self.modeled_len,
            coordinate_frame: self.coordinate_frame,
            canonical_span: self.canonical_span,
            anchor_stride: self.anchor_stride,
            pair_distances: &self.pair_distances,
            state3di_prefix_32: &self.state3di_prefix_32,
            conformation_comparison: &self.conformation_comparison,
            surface_geometry: &self.surface_geometry,
            bound_cofactors: &self.bound_cofactors,
            cofactor_contact_positions: &self.cofactor_contact_positions,
            constellation_matched: self.constellation_matched,
            constellation_matches: show_matches.then_some(self.constellation_matches.as_slice()),
            constellation_alternatives: &self.constellation_alternatives,
            polymer_gap_runs: &self.polymer_gap_runs,
            unresolved_spans: &self.unresolved_spans,
            partner_accession: self.partner_accession.as_deref(),
            interface_cutoff_a: self.interface_cutoff_a,
            interchain_contacts: &self.interchain_contacts,
            total_interchain_contacts: self.total_interchain_contacts,
            interchain_contacts_truncated: self.interchain_contacts_truncated,
            interchain_contacts_artifact_uri: self.interchain_contacts_artifact_uri.as_deref(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for Measure3dGeometryReportWireDto {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("Geometry3dReportDto")
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("pvault_query::service::Measure3dGeometryReportWireDto")
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let coord_frame = generator.subschema_for::<GeometryCoordinateFrame>();
        let span1 = generator.subschema_for::<Option<CanonicalSpan1>>();
        let pair_item = generator.subschema_for::<ResidueContactMeasurementDto>();
        let conf_cmp = generator.subschema_for::<Option<ConformationComparisonDto>>();
        let surf_geom = generator.subschema_for::<Option<SurfaceGeometry3dDto>>();
        let pos1 = generator.subschema_for::<CanonicalPos1>();
        let const_match = generator.subschema_for::<ConstellationConstraintMatchDto<Canonical>>();
        let gap_run = generator.subschema_for::<PolymerGapRun>();
        let unresolved_span = generator.subschema_for::<pvault_3d::UnresolvedPolymerSpanDto>();
        let interchain_contact =
            generator.subschema_for::<pvault_3d::InterchainHeavyAtomContactDto>();
        schemars::json_schema!({
            "type": "object",
            "required": [
                "seq_id",
                "accession",
                "seq_len",
                "modeled_len",
                "coordinate_frame",
                "anchor_stride",
                "pair_distances",
                "state3di_prefix_32"
            ],
            "properties": {
                "seq_id": { "type": "integer", "minimum": 0 },
                "accession": { "type": "string" },
                "seq_len": { "type": "integer", "minimum": 0 },
                "modeled_len": { "type": "integer", "minimum": 0 },
                "coordinate_frame": coord_frame,
                "canonical_span": span1,
                "anchor_stride": { "type": "integer", "minimum": 0 },
                "pair_distances": { "type": "array", "items": pair_item },
                "state3di_prefix_32": { "type": "string" },
                "conformation_comparison": conf_cmp,
                "surface_geometry": surf_geom,
                "bound_cofactors": { "type": "array", "items": { "type": "string" } },
                "cofactor_contact_positions": { "type": "array", "items": pos1 },
                "constellation_matched": { "type": ["boolean", "null"] },
                "constellation_matches": { "type": "array", "items": const_match },
                "constellation_alternatives": {
                    "type": "array",
                    "items": { "type": "array", "items": const_match }
                },
                "polymer_gap_runs": { "type": "array", "items": gap_run },
                "unresolved_spans": { "type": "array", "items": unresolved_span },
                "partner_accession": { "type": ["string", "null"] },
                "interface_cutoff_a": { "type": ["number", "null"] },
                "interchain_contacts": { "type": "array", "items": interchain_contact },
                "total_interchain_contacts": { "type": ["integer", "null"], "minimum": 0 },
                "interchain_contacts_truncated": { "type": "boolean" },
                "interchain_contacts_artifact_uri": { "type": ["string", "null"] }
            }
        })
    }
}

/// Zero-allocation wire wrapper enforcing curated-only signal peptide serialization on
/// `lookup_accession` across MCP inline, MCP JSONL, REST `/api/v1/lookup`, and CLI JSON
/// (`INV-E-LOOKUP-SP-CURATED-ONLY-2`).
#[derive(Copy, Clone, Debug)]
pub struct LookupBiophysicsWire<'a>(pub &'a BiophysicsSummaryDto);

impl<'a> LookupBiophysicsWire<'a> {
    /// Wraps a [`BiophysicsSummaryDto`] for lookup wire serialization emitting
    /// `has_signal_peptide` and `signal_peptide_provenance` whenever provenance is populated
    /// (`Curated` Swiss-Prot or `Predicted` 1D Sec/SPI HMM).
    #[inline]
    #[must_use]
    pub const fn new(bio: &'a BiophysicsSummaryDto) -> Self {
        Self(bio)
    }

    /// Returns `true` iff `bio` carries curated signal peptide provenance (e.g., Swiss-Prot).
    #[inline]
    #[must_use]
    pub const fn is_curated(bio: &BiophysicsSummaryDto) -> bool {
        matches!(
            bio.signal_peptide_provenance,
            Some(SignalPeptideProvenance::Curated)
        )
    }

    /// Returns `true` iff `bio` carries either curated or predicted signal peptide provenance.
    #[inline]
    #[must_use]
    pub const fn has_signal_peptide_provenance(bio: &BiophysicsSummaryDto) -> bool {
        bio.signal_peptide_provenance.is_some()
    }
}

impl Serialize for LookupBiophysicsWire<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Wire {
            pi: f32,
            net_charge_ph74: f32,
            gravy: f32,
            cys_count: u16,
            cys_pct: f32,
            aromatic_pct: f32,
            trp_tyr_count: u16,
            seq_entropy: f32,
            mw_da: f32,
            aliphatic_index: f32,
            pro_count: u16,
            pro_pct: f32,
            a280_01pct: f32,
            fcr: f32,
            max_hydro_19: f32,
            tm_helices: u8,
            #[serde(skip_serializing_if = "Option::is_none")]
            has_signal_peptide: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            signal_peptide_provenance: Option<SignalPeptideProvenance>,
            coiled_coils: u8,
            longest_idr: u16,
        }

        let b = self.0;
        let has_sp_prov = Self::has_signal_peptide_provenance(b);
        Wire {
            pi: b.pi,
            net_charge_ph74: b.net_charge_ph74,
            gravy: b.gravy,
            cys_count: b.cys_count,
            cys_pct: b.cys_pct,
            aromatic_pct: b.aromatic_pct,
            trp_tyr_count: b.trp_tyr_count,
            seq_entropy: b.seq_entropy,
            mw_da: b.mw_da,
            aliphatic_index: b.aliphatic_index,
            pro_count: b.pro_count,
            pro_pct: b.pro_pct,
            a280_01pct: b.a280_01pct,
            fcr: b.fcr,
            max_hydro_19: b.max_hydro_19,
            tm_helices: b.tm_helices,
            has_signal_peptide: has_sp_prov.then_some(b.has_signal_peptide),
            signal_peptide_provenance: b.signal_peptide_provenance,
            coiled_coils: b.coiled_coils,
            longest_idr: b.longest_idr,
        }
        .serialize(serializer)
    }
}

fn serialize_lookup_biophysics<S: serde::Serializer>(
    bio: &BiophysicsSummaryDto,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    LookupBiophysicsWire::new(bio).serialize(serializer)
}

/// Serializable DTO for a looked-up sequence record (`GET /api/v1/lookup`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SequenceLookupRecordDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub seq_id: u32,
    pub cluster_id: u32,
    pub is_centroid: bool,
    pub accession: String,
    pub description: String,
    pub tax_id: Option<u32>,
    pub taxon_label: Option<String>,
    pub family_id: Option<u32>,
    pub family_name: Option<String>,
    pub pct_id_to_centroid: u8,
    pub cov_to_centroid: u8,
    pub seq_len: u16,
    #[serde(default, flatten)]
    pub termini: TerminiFlagsDto,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aligned_span: Option<MemberSpan1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_span: Option<pvault_core::types::CanonicalSpan1>,
    pub conf_count: u16,
    #[serde(default)]
    pub has_3d: bool,
    pub sequence: String,
    #[serde(default, serialize_with = "serialize_lookup_biophysics")]
    pub biophysics: BiophysicsSummaryDto,
    /// Exact `f64` neutral monoisotopic/average mass & Hill elemental formula (`RM-136`; `None` on ambiguous `B/Z/J/X`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_mass: Option<pvault_core::biophysics::ExactMassSummaryDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matched_motifs: Vec<crate::prosite::MatchedCatalogMotifDto<Member>>,
}

impl SequenceLookupRecordDto {
    #[inline]
    #[must_use]
    pub const fn has_intact_n_term(&self) -> bool {
        self.termini.has_intact_n_term
    }

    #[inline]
    #[must_use]
    pub const fn has_intact_c_term(&self) -> bool {
        self.termini.has_intact_c_term
    }
}

/// Sample hit summary inside a PROSITE motif search response.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrositeSampleHitDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub seq_id: u32,
    pub cluster_id: Option<u32>,
    pub accession: String,
    pub description: String,
    pub tax_id: Option<u32>,
    pub taxon_label: Option<String>,
    pub seq_len: u16,
    #[serde(default)]
    pub motif_spans: Vec<MemberSpan1>,
    #[serde(default)]
    pub verified_member_hit: bool,
}

/// Serializable DTO returned by `VaultService::search_prosite` (`GET|POST /api/v1/search`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrositeSearchDto {
    pub pattern: String,
    pub matched_seq_count: u64,
    pub sample_hits: Vec<PrositeSampleHitDto>,
}

/// Serializable DTO for a homologous cluster hit (`GET|POST /api/v1/search`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HomologClusterHitDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub cluster_id: u32,
    pub family_name: Option<String>,
    pub centroid_seq_id: u32,
    pub centroid_accession: String,
    pub centroid_description: String,
    pub centroid_tax_id: Option<u32>,
    pub centroid_taxon_label: Option<String>,
    pub alignment_score: i32,
    #[serde(default)]
    pub bit_score: f32,
    #[serde(default)]
    pub e_value: f64,
    pub pct_id_to_query: u8,
    #[serde(default)]
    pub pct_id_aligned: u8,
    #[serde(default)]
    pub core_pct_id: u8,
    pub cov_query: u8,
    #[serde(default)]
    pub cov_target: u8,
    pub query_span: ConstructSpan1,
    pub centroid_span: CentroidColSpan1,
    pub centroid_len: u16,
    #[serde(skip)]
    pub aln_len: u32,
    #[serde(skip)]
    pub matches_1d: u16,
    #[serde(skip)]
    pub mismatches_1d: u16,
    #[serde(skip)]
    pub gap_opens: u16,
    #[serde(default)]
    pub cigar: String,
    pub member_count: u32,
    #[serde(default)]
    pub has_3d: bool,
    /// `true` iff the query sequence matched a 100%-identical ungapped member inside this cluster
    /// (`INV-G1-ZERO-COPY-EXACT-ANCHOR`, `INV-G2-EXACT-ANCHOR-RANK-PARITY`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub exact_member_match: bool,
    /// `SeqId` of the 100%-identical member inside this cluster when `exact_member_match` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_member_seq_id: Option<u32>,
    /// Accession of the 100%-identical member inside this cluster when `exact_member_match` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_member_accession: Option<String>,
    /// `SeqId` of the best-matching eligible non-centroid member inside this cluster when a
    /// non-centroid member strictly beats the centroid (or when the centroid is masked out).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_member_seq_id: Option<u32>,
    /// Accession of the best-matching eligible non-centroid member inside this cluster.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_member_accession: Option<String>,
    /// Query-frame sequence identity (`0..=100`) of the best-matching eligible non-centroid
    /// member inside this cluster (in the same dimensional regime as `pct_id_to_query`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_member_pct_id: Option<u8>,
}

/// Serializable DTO returned by `VaultService::search_homologs` (`GET|POST /api/v1/search`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HomologSearchDto {
    pub query_len: usize,
    pub min_pct_id: u8,
    pub matched_cluster_count: usize,
    pub total_homolog_seqs: u64,
    pub clusters: Vec<HomologClusterHitDto>,
}

/// Closed 6-variant sort order for homologous cluster hits returned by `GET|POST /api/v1/search`
/// (`Option<HomologSortOrder>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HomologSortOrder {
    /// Default alignment ranking (`e_value` Asc, `bit_score` Desc, `alignment_score` Desc, `vault` Asc, `cluster_id` Asc).
    #[default]
    ScoreDesc = 1,
    /// Highest percent identity to query first (`pct_id_to_query` Desc, `alignment_score` Desc).
    PctIdDesc = 2,
    /// Highest query coverage first (`cov_query` Desc, `alignment_score` Desc).
    CovQueryDesc = 3,
    /// Largest cluster member count first (`member_count` Desc, `alignment_score` Desc).
    MemberCountDesc = 4,
    /// Shortest centroid sequence length first (`centroid_len` Asc, `alignment_score` Desc).
    CentroidLenAsc = 5,
    /// Longest centroid sequence length first (`centroid_len` Desc, `alignment_score` Desc).
    CentroidLenDesc = 6,
}

const _: () = assert!(core::mem::size_of::<Option<HomologSortOrder>>() == 1);

impl HomologSortOrder {
    /// All canonical [`HomologSortOrder`] variants in deterministic declaration order.
    pub const ALL: [Self; 6] = [
        Self::ScoreDesc,
        Self::PctIdDesc,
        Self::CovQueryDesc,
        Self::MemberCountDesc,
        Self::CentroidLenAsc,
        Self::CentroidLenDesc,
    ];

    /// Parses a canonical wire sort identifier (case-insensitive). Empty string maps to [`Self::ScoreDesc`].
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "score_desc" => Some(Self::ScoreDesc),
            "pct_id_desc" => Some(Self::PctIdDesc),
            "cov_query_desc" => Some(Self::CovQueryDesc),
            "member_count_desc" => Some(Self::MemberCountDesc),
            "centroid_len_asc" => Some(Self::CentroidLenAsc),
            "centroid_len_desc" => Some(Self::CentroidLenDesc),
            _ => None,
        }
    }

    /// Returns the canonical `serde` `snake_case` wire string identifier for this homolog sort order.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScoreDesc => "score_desc",
            Self::PctIdDesc => "pct_id_desc",
            Self::CovQueryDesc => "cov_query_desc",
            Self::MemberCountDesc => "member_count_desc",
            Self::CentroidLenAsc => "centroid_len_asc",
            Self::CentroidLenDesc => "centroid_len_desc",
        }
    }

    /// Sorts a slice of [`HomologClusterHitDto`] in place using a deterministic tie-breaker (`vault` Asc, `cluster_id` Asc).
    pub fn sort_clusters(self, clusters: &mut [HomologClusterHitDto]) {
        pvault_core::sort::sort_by_u64_key_with_tie_break_in_place(
            clusters,
            |hit| self.numeric_rank_key(hit),
            |a, b| self.compare_cluster_hits_tie_break(a, b),
        );
    }

    #[inline]
    fn numeric_rank_key(self, hit: &HomologClusterHitDto) -> u64 {
        #[inline]
        const fn f64_total_cmp_key(v: f64) -> u64 {
            let bits = v.to_bits();
            let mask = (((bits.cast_signed()) >> 63).cast_unsigned()) | 0x8000_0000_0000_0000;
            bits ^ mask
        }

        let align_desc_u32 = !(hit.alignment_score.cast_unsigned() ^ 0x8000_0000);
        match self {
            Self::ScoreDesc => {
                // Exact-member cluster anchors rank strictly before non-exact hits (`INV-G2-EXACT-ANCHOR-RANK-PARITY`);
                // bit 63 is 0 for exact-member hits and 1 for non-exact hits, with full `e_value` order broken cleanly in tie-break.
                (u64::from(!hit.exact_member_match) << 63) | (f64_total_cmp_key(hit.e_value) >> 1)
            }
            Self::PctIdDesc => (u64::from(!hit.pct_id_to_query) << 32) | u64::from(align_desc_u32),
            Self::CovQueryDesc => (u64::from(!hit.cov_query) << 32) | u64::from(align_desc_u32),
            Self::MemberCountDesc => {
                (u64::from(!hit.member_count) << 32) | u64::from(align_desc_u32)
            }
            Self::CentroidLenAsc => (u64::from(hit.centroid_len) << 32) | u64::from(align_desc_u32),
            Self::CentroidLenDesc => {
                (u64::from(!hit.centroid_len) << 32) | u64::from(align_desc_u32)
            }
        }
    }

    #[inline]
    fn compare_cluster_hits_tie_break(
        self,
        a: &HomologClusterHitDto,
        b: &HomologClusterHitDto,
    ) -> core::cmp::Ordering {
        let secondary = match self {
            Self::ScoreDesc => b
                .exact_member_match
                .cmp(&a.exact_member_match)
                .then_with(|| a.e_value.total_cmp(&b.e_value))
                .then_with(|| b.bit_score.total_cmp(&a.bit_score))
                .then_with(|| b.alignment_score.cmp(&a.alignment_score))
                .then_with(|| b.pct_id_aligned.cmp(&a.pct_id_aligned))
                .then_with(|| b.cov_query.cmp(&a.cov_query)),
            Self::PctIdDesc
            | Self::CovQueryDesc
            | Self::MemberCountDesc
            | Self::CentroidLenAsc
            | Self::CentroidLenDesc => core::cmp::Ordering::Equal,
        };
        secondary
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    }
}

#[cfg(test)]
mod sort_wire_tests {
    use super::HomologSortOrder;
    use serde::Deserialize;
    use serde::de::value::{Error as DeError, StrDeserializer};

    #[test]
    fn homolog_sort_order_canonical_serde_and_parse_str_parity() {
        for variant in HomologSortOrder::ALL {
            let wire = variant.as_str();
            let de = StrDeserializer::<DeError>::new(wire);
            assert_eq!(
                HomologSortOrder::deserialize(de).expect("deserialize canonical wire name"),
                variant
            );
            assert_eq!(HomologSortOrder::parse_str(wire), Some(variant));
        }
        assert_eq!(
            HomologSortOrder::parse_str(""),
            Some(HomologSortOrder::ScoreDesc)
        );
        for retired in [
            "cov_desc",
            "cov",
            "members_desc",
            "cluster_size_desc",
            "len_asc",
            "len_desc",
            "seq_len_asc",
            "seq_len_desc",
            "evalue_asc",
            "bit_score_desc",
            "default",
            "pct_id",
        ] {
            assert_eq!(
                HomologSortOrder::parse_str(retired),
                None,
                "retired alias '{retired}' must be rejected by HomologSortOrder::parse_str"
            );
            let de = StrDeserializer::<DeError>::new(retired);
            assert!(
                HomologSortOrder::deserialize(de).is_err(),
                "retired alias '{retired}' must be rejected by serde Deserialize"
            );
        }
    }

    #[test]
    fn metal_coordinated_residues_surface_geometry_projection_caps_at_32() {
        use super::{
            Canonical, CanonicalPos1, SpatialConservationSummaryDto, SurfaceGeometry3dDto,
        };

        let mut sc = SpatialConservationSummaryDto::<Canonical>::empty();
        sc.metal_coordinated_residues = (1u16..=40)
            .map(|p| CanonicalPos1::new(p).expect("nonzero"))
            .collect();
        sc.metal_coordinated_cysteines_count = 40;
        assert_eq!(sc.metal_coordinated_residues.len(), 40);

        sc.disulfide_pairs_total_count = 35;
        sc.disulfide_pairs_truncated = true;
        let mut sg = SurfaceGeometry3dDto::from_spatial_summary(&sc);
        assert_eq!(
            sg.metal_coordinated_residues.len(),
            pvault_3d::MAX_REPORTED_CYS_AUDIT_ENTRIES
        );
        assert_eq!(sg.metal_coordinated_cysteines_count, 40);
        assert!(sg.disulfide_pairs_truncated);

        sg.disulfide_pairs_total_count = 0;
        sg.truncate_disulfide_pairs(2);
        assert!(!sg.disulfide_pairs_truncated);

        sc.clear_cysteine_and_surface_details();
        assert!(sc.metal_coordinated_residues.is_empty());
        assert_eq!(sc.metal_coordinated_cysteines_count, 0);
        assert!(!sc.disulfide_pairs_truncated);
        assert_eq!(sc.disulfide_pairs_total_count, 0);
    }
}
