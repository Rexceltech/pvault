//! Canonical DTOs and Domain Filter Specifications (`pvault_query::service::dto`).

pub use crate::dsl::{
    ConformationFilter, FilterExpr, FilterPageRequest, FilterSortOrder, FilteredSeqRecordDto,
    MetadataFilterReport, MetadataFilterSpec, MetadataFilterSummaryDto, TaxonCountDto,
    TerminiFlagsDto,
};
use crate::reader::ClusterSelector;
pub use pvault_3d::{
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DistanceConstraintSpec, HseSapInput, MAX_3D_CONSTELLATION_CANDIDATES,
    MAX_CONSTELLATION_CONSTRAINTS, ProssRescueMutationDto, ProssRescueSource, ResidueAtomAnchor,
    ResidueEvolutionaryPrior, SerpPatchDto, SpatialConservationSummaryDto,
    compute_spatial_conservation_hse_sap_with_input,
};
pub use pvault_core::biophysics::{
    BiophysicsSummaryDto, BufferZoneVerdict, CleavageMatureProfileDto, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, ConstructPreFlightStatus,
    HostNDegronOutcomeDto, InterDomainLinkerAuditDto, IsoelectricBufferAuditDto, LinkerClass,
    MapExcisionOutcome, NDegronAuditDto, NDegronPathway, NDegronStabilityTier,
    TerminalBoundaryCapAuditDto, classify_buffer_zone_ph74, evaluate_n_degron_audit,
};
use pvault_core::types::{
    CentroidCol, CentroidCol1, CentroidColSpan1, ConstructSpan1, DatasetProvenance, Member,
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

/// Validated inclusive sequence-length window `[min..=max]` (`min <= max`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LengthWindow {
    min: u16,
    max: u16,
}

impl LengthWindow {
    /// Constructs a validated `LengthWindow` if and only if `min <= max`.
    #[inline]
    #[must_use]
    pub const fn new(min: u16, max: u16) -> Option<Self> {
        if min <= max {
            Some(Self { min, max })
        } else {
            None
        }
    }

    /// Constructs a `LengthWindow` from optional inclusive `min_len` / `max_len` bounds.
    /// Returns `None` inside `Err` if `min > max`, or `Ok(None)` if both bounds are omitted.
    pub fn from_optional_bounds(
        min_len: Option<u16>,
        max_len: Option<u16>,
    ) -> anyhow::Result<Option<Self>> {
        match (min_len, max_len) {
            (None, None) => Ok(None),
            (lo, hi) => {
                let min = lo.unwrap_or(0);
                let max = hi.unwrap_or(u16::MAX);
                let win = Self::new(min, max).ok_or_else(|| {
                    anyhow::anyhow!("Invalid length window: min_len ({min}) > max_len ({max})")
                })?;
                Ok(Some(win))
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn min(self) -> u16 {
        self.min
    }

    #[inline]
    #[must_use]
    pub const fn max(self) -> u16 {
        self.max
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, seq_len: u16) -> bool {
        seq_len >= self.min && seq_len <= self.max
    }
}

/// Closed sum type selecting either a vault-wide overview or a specific cluster inspection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectSelector<'a> {
    VaultOverview,
    Cluster(ClusterSelector<'a>),
}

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
    /// Closed runtime availability & 4-model inventory for zero-copy `PVMPNN01` inverse-folding
    /// weights (`INV-MPNN-FAIL-CLOSED-1`).
    #[serde(default)]
    pub mpnn: super::mpnn::MpnnRuntimeStatus,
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
    pub spatial_conservation: Option<SpatialConservationSummaryDto<CentroidCol>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_cofactors: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactor_contact_positions: Vec<CentroidCol1>,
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

/// Single matched sequence/chain entry returned by batch 3D constellation filtering (`RM-46`, `RM-120`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstellationChainHitDto {
    pub seq_id: u32,
    pub chain_id: u32,
    pub accession: String,
    pub seq_len: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_plddt: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_b_factor: Option<f32>,
    pub source: String,
    pub constellation_matches: Vec<ConstellationConstraintMatchDto>,
}

/// Complete batch 3D constellation evaluation report (`RM-46`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstellationBatchReportDto {
    pub constellation: String,
    pub candidate_seq_count: u64,
    pub stage1_passed_count: u64,
    pub matched_seq_count: u64,
    pub hits: Vec<ConstellationChainHitDto>,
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
    #[serde(alias = "evalue_asc", alias = "bit_score_desc", alias = "default")]
    ScoreDesc = 1,
    /// Highest percent identity to query first (`pct_id_to_query` Desc, `alignment_score` Desc).
    PctIdDesc = 2,
    /// Highest query coverage first (`cov_query` Desc, `alignment_score` Desc).
    #[serde(alias = "cov_desc")]
    CovQueryDesc = 3,
    /// Largest cluster member count first (`member_count` Desc, `alignment_score` Desc).
    #[serde(alias = "members_desc", alias = "cluster_size_desc")]
    MemberCountDesc = 4,
    /// Shortest centroid sequence length first (`centroid_len` Asc, `alignment_score` Desc).
    #[serde(alias = "len_asc", alias = "seq_len_asc")]
    CentroidLenAsc = 5,
    /// Longest centroid sequence length first (`centroid_len` Desc, `alignment_score` Desc).
    #[serde(alias = "len_desc", alias = "seq_len_desc")]
    CentroidLenDesc = 6,
}

const _: () = assert!(core::mem::size_of::<Option<HomologSortOrder>>() == 1);

impl HomologSortOrder {
    /// Parses a wire sort identifier (case-insensitive). Empty string maps to [`Self::ScoreDesc`].
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "score_desc" | "evalue_asc" | "bit_score_desc" | "default" | "seq_id_asc" => {
                Some(Self::ScoreDesc)
            }
            "pct_id_desc" | "pct_id" => Some(Self::PctIdDesc),
            "cov_query_desc" | "cov_desc" | "cov" => Some(Self::CovQueryDesc),
            "member_count_desc" | "members_desc" | "cluster_size_desc" => {
                Some(Self::MemberCountDesc)
            }
            "centroid_len_asc" | "len_asc" | "seq_len_asc" => Some(Self::CentroidLenAsc),
            "centroid_len_desc" | "len_desc" | "seq_len_desc" => Some(Self::CentroidLenDesc),
            _ => None,
        }
    }

    /// Returns the canonical wire string identifier for this homolog sort order.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScoreDesc => "score_desc",
            Self::PctIdDesc => "pct_id_desc",
            Self::CovQueryDesc => "cov_desc",
            Self::MemberCountDesc => "members_desc",
            Self::CentroidLenAsc => "len_asc",
            Self::CentroidLenDesc => "len_desc",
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

/// Unified wet-lab 3D construct rescue advisor report (`E16` PROSS/SolubleMPNN
/// surface solubilization and `E18` `SERp` crystallization patch advisor).
/// Canonical N-Degron & `MAP` auditing lives on `CleavageMatureProfileDto::mature_n_degron`
/// (and top-level `ClusterEpistasisSuiteResponse::n_degron_audit` for cluster epistasis).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConstructRescueReportDto {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pross_rescue_mutations: Vec<ProssRescueMutationDto>,
    /// Scoring provenance backing `pross_rescue_mutations` (`Some(...)` iff non-empty).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pross_rescue_source: Option<ProssRescueSource>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub serp_patches: Vec<SerpPatchDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rescue_note: Option<String>,
}

impl ConstructRescueReportDto {
    /// Returns `true` iff all wire-serialized rescue fields are empty so `"construct_rescue": {}`
    /// can never appear on the MCP wire (`INV-W5A-MCP-WIRE-3`).
    #[inline]
    #[must_use]
    pub fn is_wire_empty(&self) -> bool {
        self.pross_rescue_mutations.is_empty()
            && self.serp_patches.is_empty()
            && self
                .rescue_note
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
    }

    /// Normalizes blank/whitespace-only `rescue_note` to `None` and returns whether all wire
    /// rescue fields are now empty (`INV-W5A-MCP-WIRE-3`).
    #[inline]
    pub fn normalize_and_is_wire_empty(&mut self) -> bool {
        if self
            .rescue_note
            .as_deref()
            .is_some_and(|s| s.trim().is_empty())
        {
            self.rescue_note = None;
        }
        self.is_wire_empty()
    }
}
