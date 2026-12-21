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
pub use pvault_core::biophysics::{
    BiophysicsSummaryDto, BufferZoneVerdict, CleavageMatureProfileDto, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, HostNDegronOutcomeDto, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, LinkerClass, MapExcisionOutcome, NDegronAuditDto, NDegronPathway,
    NDegronStabilityTier, TerminalBoundaryCapAuditDto, classify_buffer_zone_ph74,
    evaluate_n_degron_audit,
};
use pvault_core::types::{
    Canonical, CentroidCol1, CentroidColSpan1, ConstructSpan1, DatasetProvenance, Member,
    MemberSpan1, SeqId, StructureSourceSummaryDto, VaultEntityKind,
};
pub use pvault_storage::p3d::{
    ConformationComparisonDto, Geometry3dReportDto, ResidueContactMeasurementDto,
    ResidueContactQuery, StoredEnsemble3D,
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
    pub member_count: u32,
    #[serde(default)]
    pub intact_n_term_count: u32,
    #[serde(default)]
    pub intact_c_term_count: u32,
    pub centroid_len: u16,
    pub mean_pct_id: u64,
    pub distinct_tax_count: usize,
    #[serde(default)]
    pub neff: f32,
    #[serde(default)]
    pub neff_per_sqrt_len: f32,
    #[serde(default)]
    pub foldability_tier: String,
    pub most_conserved_columns: Vec<ConservedColumnDto>,
    pub top_tax_ids: Vec<TaxonCountDto>,
    pub consensus_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_conservation: Option<SpatialConservationSummaryDto<Canonical>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_cofactors: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactor_contact_positions: Vec<CentroidCol1>,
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

/// Domain query for `VaultService::measure_3d_geometry`.
#[derive(Clone, Debug)]
pub struct Geometry3dQuery {
    pub seq_id: SeqId,
    pub contact_pairs: Vec<ResidueContactQuery>,
    pub constellation: Option<ConstellationSpec>,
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
        }
    }

    /// Attaches an optional 3D geometric constellation / catalytic triad specification (`RM-46`).
    #[must_use]
    pub const fn with_constellation(mut self, spec: ConstellationSpec) -> Self {
        self.constellation = Some(spec);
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
    #[serde(default)]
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
            Self::ScoreDesc => f64_total_cmp_key(hit.e_value),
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
                .bit_score
                .total_cmp(&a.bit_score)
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
}
