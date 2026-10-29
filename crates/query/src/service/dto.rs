//! Canonical DTOs and Domain Filter Specifications (`pvault_query::service::dto`).

use crate::dsl::{FilterExpr, FilterPageRequest, FilterSortOrder, FilteredSeqRecordDto};
use crate::reader::ClusterSelector;
pub use pvault_3d::SpatialConservationSummaryDto;
use pvault_core::biophysics::BiophysicsSummaryDto;
use pvault_core::types::{DatasetProvenance, LengthBucket, MemberPos, SeqId};
pub use pvault_storage::p3d::{
    ConformationComparisonDto, Geometry3dReportDto, ResidueContactMeasurementDto,
    ResidueContactQuery, StoredEnsemble3D,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

/// Hard upper bound on residue contact pairs evaluated per `measure_3d_geometry` call.
pub const MAX_CONTACT_PAIRS: usize = 64;

/// Default hinge perturbation amplitude in radians (~6 degrees) when synthesizing a 2-state 3D ensemble.
pub const DEFAULT_HINGE_AMPLITUDE_RAD: f32 = 6.0 * PI / 180.0;

/// Validated inclusive sequence-length window `[min..=max]` (`min.0 <= max.0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LengthWindow {
    min: MemberPos,
    max: MemberPos,
}

impl LengthWindow {
    /// Constructs a validated `LengthWindow` if and only if `min.0 <= max.0`.
    #[inline]
    #[must_use]
    pub const fn new(min: MemberPos, max: MemberPos) -> Option<Self> {
        if min.0 <= max.0 {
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
                let min = MemberPos(lo.unwrap_or(0));
                let max = MemberPos(hi.unwrap_or(u16::MAX));
                let win = Self::new(min, max).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Invalid length window: min_len ({}) > max_len ({})",
                        min.0,
                        max.0
                    )
                })?;
                Ok(Some(win))
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn min(self) -> MemberPos {
        self.min
    }

    #[inline]
    #[must_use]
    pub const fn max(self) -> MemberPos {
        self.max
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, seq_len: u16) -> bool {
        seq_len >= self.min.0 && seq_len <= self.max.0
    }
}

/// Closed 2-variant filter for 3D conformational ensemble presence (`Option<ConformationFilter>` is 1 byte via niche optimization).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConformationFilter {
    /// Retain only sequences that have $\ge 1$ stored 3D conformation.
    With3dEnsemble,
    /// Retain only sequences without stored 3D conformations.
    Without3dEnsemble,
}

impl ConformationFilter {
    #[inline]
    #[must_use]
    pub const fn from_bool(has_3d: bool) -> Self {
        if has_3d {
            Self::With3dEnsemble
        } else {
            Self::Without3dEnsemble
        }
    }

    #[inline]
    #[must_use]
    pub const fn matches(self, has_3d: bool) -> bool {
        matches!(
            (self, has_3d),
            (Self::With3dEnsemble, true) | (Self::Without3dEnsemble, false)
        )
    }
}

const _: () = assert!(core::mem::size_of::<Option<ConformationFilter>>() == 1);

/// Declarative 4-tier filter specification for vault-wide filtering, PROSITE scans, and homolog search.
#[derive(Clone, Debug, Default)]
pub struct MetadataFilterSpec {
    pub expr: FilterExpr,
    pub page: FilterPageRequest,
}

impl MetadataFilterSpec {
    /// Constructs a filter specification from a parsed [`FilterExpr`] with default interactive pagination (`offset = 0, limit = 50`).
    #[must_use]
    pub fn new(expr: FilterExpr) -> Self {
        Self {
            expr,
            page: FilterPageRequest::default(),
        }
    }

    /// Parses an optional SQL-style `WHERE` string.
    pub fn parse_where(where_clause: Option<&str>) -> anyhow::Result<Self> {
        let expr = FilterExpr::parse_opt(where_clause)?;
        Ok(Self {
            expr,
            page: FilterPageRequest::default(),
        })
    }

    /// Overrides the pagination window (`offset` + `limit`).
    #[must_use]
    pub const fn with_page(mut self, page: FilterPageRequest) -> Self {
        self.page = page;
        self
    }

    /// Returns `true` if `self.expr` is [`FilterExpr::All`].
    #[inline]
    #[must_use]
    pub const fn is_unconstrained(&self) -> bool {
        self.expr.is_all()
    }
}

/// Taxon frequency entry used in metadata filter and cluster inspection summaries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaxonCountDto {
    pub tax_id: u32,
    pub taxon_label: String,
    pub count: u64,
}

/// Serializable aggregate summary and paginated records returned by `VaultService::filter_metadata_with_summary`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetadataFilterSummaryDto {
    pub matched_seq_count: u64,
    #[serde(default)]
    pub matched_cluster_count: u64,
    #[serde(default)]
    pub offset: u64,
    #[serde(default)]
    pub limit: u16,
    #[serde(default)]
    pub sort: FilterSortOrder,
    #[serde(default)]
    pub has_more: bool,
    pub length_bucket_histogram: [u32; LengthBucket::COUNT],
    pub top_tax_ids: Vec<TaxonCountDto>,
    #[serde(default)]
    pub records: Vec<FilteredSeqRecordDto>,
}

/// Combined bitmap + statistical summary returned by `VaultService::filter_metadata_with_summary`.
#[derive(Clone, Debug)]
pub struct MetadataFilterReport {
    pub bitmap: RoaringBitmap,
    pub summary: MetadataFilterSummaryDto,
}

/// Closed sum type selecting either a vault-wide overview or a specific cluster inspection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectSelector<'a> {
    VaultOverview,
    Cluster(ClusterSelector<'a>),
}

/// Section breakdown entry inside [`VaultOverviewDto`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
pub struct VaultOverviewDto {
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
}

/// Per-column conservation and Shannon entropy summary computed without materializing `.a3m` strings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConservedColumnDto {
    /// 0-based centroid column index (backward-compatible with MCP `pvault_inspect_cluster`).
    pub col: usize,
    /// 1-based centroid column coordinate.
    pub col_1based: u16,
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
pub struct ClusterInspectionDto {
    pub cluster_id: u32,
    pub family_id: Option<u32>,
    pub family_name: Option<String>,
    pub centroid_seq_id: u32,
    pub centroid_accession: String,
    pub centroid_description: String,
    pub member_count: u32,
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
    pub spatial_conservation: Option<SpatialConservationSummaryDto>,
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
    pub hinge_amplitude_rad: f32,
}

impl Geometry3dQuery {
    /// Constructs a bounded `Geometry3dQuery`, capping `contact_pairs` at [`MAX_CONTACT_PAIRS`] (`64`)
    /// and clamping `hinge_amplitude_rad` to `[0.0, 1.5]`.
    #[must_use]
    pub fn new(
        seq_id: SeqId,
        mut contact_pairs: Vec<ResidueContactQuery>,
        hinge_amplitude_rad: f32,
    ) -> Self {
        contact_pairs.truncate(MAX_CONTACT_PAIRS);
        Self {
            seq_id,
            contact_pairs,
            hinge_amplitude_rad: hinge_amplitude_rad.clamp(0.0, 1.5),
        }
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

/// Serializable DTO for a looked-up sequence record (`GET /api/v1/lookup`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    pub conf_count: u16,
    #[serde(default)]
    pub has_3d: bool,
    pub sequence: String,
    #[serde(default)]
    pub biophysics: BiophysicsSummaryDto,
}

/// 1-based inclusive coordinate span of a verified PROSITE motif match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotifSpanDto {
    pub start_pos: u16,
    pub end_pos: u16,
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
    pub motif_spans: Vec<MotifSpanDto>,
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
    pub query_start: u16,
    pub query_end: u16,
    pub centroid_start: u16,
    pub centroid_end: u16,
    pub centroid_len: u16,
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
        const VISITED_BIT: u32 = 1u32 << 31;

        if clusters.len() <= 1 {
            return;
        }
        if clusters.len() <= 16 {
            clusters.sort_by(|a, b| self.compare_cluster_hits(a, b));
            return;
        }

        // Compact 16-byte `(numeric_rank_u64, original_index_u32)` key-index sort (`INV-SORT-HOMOLOG-6`):
        // Avoids moving ~160-byte `HomologClusterHitDto` structs during O(N log N) comparisons.
        let mut keys: Vec<(u64, u32)> = clusters
            .iter()
            .enumerate()
            .map(|(idx, hit)| {
                let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
                (self.numeric_rank_key(hit), idx_u32)
            })
            .collect();

        keys.sort_unstable_by(|&(ka, ia), &(kb, ib)| {
            ka.cmp(&kb).then_with(|| {
                let a = &clusters[ia as usize];
                let b = &clusters[ib as usize];
                self.compare_cluster_hits_tie_break(a, b)
            })
        });

        // Apply the sorted permutation in place in O(N) moves using the high bit of `keys[i].1` as a visited marker.
        for i in 0..clusters.len() {
            let target_raw = keys[i].1;
            if (target_raw & VISITED_BIT) != 0 {
                continue;
            }
            let mut cur = i;
            let mut next = target_raw as usize;
            keys[cur].1 |= VISITED_BIT;
            while next != i {
                clusters.swap(cur, next);
                cur = next;
                let next_raw = keys[cur].1;
                keys[cur].1 |= VISITED_BIT;
                next = (next_raw & !VISITED_BIT) as usize;
            }
        }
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
                .then_with(|| b.alignment_score.cmp(&a.alignment_score)),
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

    #[inline]
    fn compare_cluster_hits(
        self,
        a: &HomologClusterHitDto,
        b: &HomologClusterHitDto,
    ) -> core::cmp::Ordering {
        let primary = match self {
            Self::ScoreDesc => a
                .e_value
                .total_cmp(&b.e_value)
                .then_with(|| b.bit_score.total_cmp(&a.bit_score))
                .then_with(|| b.alignment_score.cmp(&a.alignment_score)),
            Self::PctIdDesc => b
                .pct_id_to_query
                .cmp(&a.pct_id_to_query)
                .then_with(|| b.alignment_score.cmp(&a.alignment_score)),
            Self::CovQueryDesc => b
                .cov_query
                .cmp(&a.cov_query)
                .then_with(|| b.alignment_score.cmp(&a.alignment_score)),
            Self::MemberCountDesc => b
                .member_count
                .cmp(&a.member_count)
                .then_with(|| b.alignment_score.cmp(&a.alignment_score)),
            Self::CentroidLenAsc => a
                .centroid_len
                .cmp(&b.centroid_len)
                .then_with(|| b.alignment_score.cmp(&a.alignment_score)),
            Self::CentroidLenDesc => b
                .centroid_len
                .cmp(&a.centroid_len)
                .then_with(|| b.alignment_score.cmp(&a.alignment_score)),
        };
        primary
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    }
}
