//! Domain Algebraic Data Types for the 4-Tier Filter Mini-DSL (`pvault_query::dsl::ast`).
//!
//! Enforces compile-time niche optimization (`size_of::<Option<T>>() == 1`) on closed domain enums
//! and makes type-mismatched field comparisons unrepresentable after parsing.

use crate::prosite::PrositePattern;
pub use pvault_3d::{
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DistanceConstraintSpec, MAX_3D_CONSTELLATION_CANDIDATES, MAX_CONSTELLATION_CONSTRAINTS,
    ResidueAtomAnchor,
};
use pvault_core::biophysics::{
    BiophysicsMetric, BiophysicsSummaryDto, CompiledBiophysPredicate, TerminalMetricKind,
    TerminusKind,
};
use pvault_core::types::{
    ClusterId, CofactorCode, LicenseKind, Percentage, PfamTier, SeqId, StructureSource,
    SubcellularLocation, TaxId,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::fmt;

use crate::service::ConformationFilter;

/// Maximum input byte length for a `WHERE` filter expression (`8,192` bytes).
pub const MAX_WHERE_LEN: usize = 8_192;

/// Maximum AST recursion depth (`32`).
pub const MAX_EXPR_DEPTH: usize = 32;

/// Maximum total AST nodes/elements (`256`), including `IN (...)` set items.
pub const MAX_EXPR_NODES: usize = 256;

/// Hard candidate ceiling (`67,108,864` sequences) before evaluating unanchored Tier-3A
/// exact-member motif scans across `CentroidArena`.
pub const MAX_EXACT_MOTIF_CANDIDATES: u64 = 67_108_864;

/// Hard candidate ceiling (`2,097,152` non-centroid Range A sequences) before evaluating Tier-3A
/// exact-member motif spans that require `.pvpack` delta decompression.
pub const MAX_EXACT_MOTIF_DELTA_CANDIDATES: u64 = 2_097_152;

/// Default interactive page size for `filter` queries (`50` records).
pub const DEFAULT_FILTER_PAGE_LIMIT: u16 = 50;

/// Maximum interactive page size for JSON/MCP `filter` queries (`500` records).
pub const MAX_FILTER_PAGE_LIMIT: u16 = 500;

/// Maximum rows streamed by HTTP REST `.FASTA` / `.TSV` export (`5,000` records).
pub const MAX_EXPORT_ROWS: usize = 5_000;

/// Maximum `offset + limit` window (`50,000` records) allowed when sorting a filter result set
/// by a non-ordinal key (`FilterSortOrder != SeqIdAsc | SeqIdDesc`).
pub const MAX_SORT_WINDOW: u64 = 50_000;

/// Closed 38-variant sort order for sequence filter and motif search results
/// (`Option<FilterSortOrder>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterSortOrder {
    /// Ascending global `SeqId` order (`0..num_seqs`, zero-overhead `RoaringBitmap::select(rank)`).
    #[default]
    #[serde(alias = "id_asc", alias = "default")]
    SeqIdAsc = 1,
    /// Descending global `SeqId` order (`RoaringBitmap::select(len - 1 - rank)`).
    #[serde(alias = "id_desc")]
    SeqIdDesc = 2,
    /// Shortest amino acid sequence length first (`RawSeqEntry.seq_len` Asc, then `SeqId` Asc).
    #[serde(alias = "len_asc")]
    SeqLenAsc = 3,
    /// Longest amino acid sequence length first (`RawSeqEntry.seq_len` Desc, then `SeqId` Asc).
    #[serde(alias = "len_desc")]
    SeqLenDesc = 4,
    /// Highest sequence identity to cluster centroid first (`RawSeqEntry.pct_id_to_centroid` Desc).
    PctIdDesc = 5,
    /// Lowest sequence identity to cluster centroid first (`RawSeqEntry.pct_id_to_centroid` Asc).
    PctIdAsc = 6,
    /// Highest alignment coverage to cluster centroid first (`RawSeqEntry.cov_to_centroid` Desc).
    CovDesc = 7,
    /// Largest protein family cluster member count first (`RawClusterMeta.member_count` Desc).
    #[serde(alias = "members_desc")]
    ClusterSizeDesc = 8,
    /// Smallest protein family cluster member count first (`RawClusterMeta.member_count` Asc).
    #[serde(alias = "members_asc")]
    ClusterSizeAsc = 9,
    /// Most hydrophilic / soluble first (`RawSeqBiophys.gravy_q` Asc, refined by exact `gravy` Asc).
    GravyAsc = 10,
    /// Most hydrophobic first (`RawSeqBiophys.gravy_q` Desc, refined by exact `gravy` Desc).
    GravyDesc = 11,
    /// Lowest isoelectric point first (`RawSeqBiophys.pi_q` Asc, refined by exact `pi` Asc).
    PiAsc = 12,
    /// Highest isoelectric point first (`RawSeqBiophys.pi_q` Desc, refined by exact `pi` Desc).
    PiDesc = 13,
    /// Most acidic net charge at pH 7.4 first (`RawSeqBiophys.charge_q` Asc, refined by exact `net_charge_ph74` Asc).
    ChargeAsc = 14,
    /// Most basic net charge at pH 7.4 first (`RawSeqBiophys.charge_q` Desc, refined by exact `net_charge_ph74` Desc).
    ChargeDesc = 15,
    /// Highest Ikai (1980) Aliphatic Index thermostability first (`RawSeqBiophys.ai_q` Desc, refined by exact `aliphatic_index` Desc).
    #[serde(alias = "ai_desc", alias = "aliphatic_desc")]
    AliphaticIndexDesc = 16,
    /// Lowest Ikai (1980) Aliphatic Index first (`RawSeqBiophys.ai_q` Asc, refined by exact `aliphatic_index` Asc).
    #[serde(alias = "ai_asc", alias = "aliphatic_asc")]
    AliphaticIndexAsc = 17,
    /// Highest 1D compositional Shannon entropy first (`RawSeqBiophys.entropy_q` Desc, refined by exact `seq_entropy` Desc).
    #[serde(alias = "entropy_desc")]
    SeqEntropyDesc = 18,
    /// Lowest 1D compositional Shannon entropy first (`RawSeqBiophys.entropy_q` Asc, refined by exact `seq_entropy` Asc).
    #[serde(alias = "entropy_asc")]
    SeqEntropyAsc = 19,
    /// Fewest Cysteine (`C`) residues first (`RawSeqBiophys.cys` Asc, refined by exact `cys_count` Asc).
    #[serde(alias = "cys_asc")]
    CysCountAsc = 20,
    /// Most Cysteine (`C`) residues first (`RawSeqBiophys.cys` Desc, refined by exact `cys_count` Desc).
    #[serde(alias = "cys_desc")]
    CysCountDesc = 21,
    /// Lowest monomeric molecular weight in Daltons first (`member_mw_deca_da` Asc, refined by exact `mw_da` Asc).
    #[serde(alias = "mw_da_asc")]
    MwAsc = 22,
    /// Highest monomeric molecular weight in Daltons first (`member_mw_deca_da` Desc, refined by exact `mw_da` Desc).
    #[serde(alias = "mw_da_desc")]
    MwDesc = 23,
    /// Highest specific UV280 absorbance ($A_{280}^{0.1\%}$) first (`RawSeqBiophys.a280_q` Desc, refined by exact `a280` Desc).
    #[serde(alias = "uv280_desc")]
    A280Desc = 24,
    /// Shortest maximum SEG-20 low-complexity / intrinsically disordered run first (`RawSeqBiophys.longest_idr` Asc).
    #[serde(alias = "idr_asc")]
    LongestIdrAsc = 25,
    /// Longest maximum SEG-20 low-complexity / intrinsically disordered run first (`RawSeqBiophys.longest_idr` Desc).
    #[serde(alias = "idr_desc")]
    LongestIdrDesc = 26,
    /// Fewest mature-chain transmembrane helices first (`unpack_topology_tm(topology_q)` Asc).
    TmHelicesAsc = 27,
    /// Most mature-chain transmembrane helices first (`unpack_topology_tm(topology_q)` Desc).
    TmHelicesDesc = 28,
    /// Fewest Lupas 28-aa coiled-coil heptad segments first (`unpack_topology_cc(topology_q)` Asc).
    CoiledCoilsAsc = 29,
    /// Most Lupas 28-aa coiled-coil heptad segments first (`unpack_topology_cc(topology_q)` Desc).
    CoiledCoilsDesc = 30,
    /// Lowest Cysteine percentage (`0.0..=100.0%`) first (`BiophysicsColumnId::CysPct` Asc, refined by exact `cys_pct` Asc).
    CysPctAsc = 31,
    /// Highest Cysteine percentage (`0.0..=100.0%`) first (`BiophysicsColumnId::CysPct` Desc, refined by exact `cys_pct` Desc).
    CysPctDesc = 32,
    /// Lowest aromatic residue (`F + W + Y`) percentage first (`BiophysicsColumnId::AromaticPct` Asc, refined by exact `aromatic_pct` Asc).
    AromaticPctAsc = 33,
    /// Highest aromatic residue (`F + W + Y`) percentage first (`BiophysicsColumnId::AromaticPct` Desc, refined by exact `aromatic_pct` Desc).
    AromaticPctDesc = 34,
    /// Lowest Proline (`P`) percentage first (`member_pro_pct_q` Asc, refined by exact `pro_pct` Asc).
    ProPctAsc = 35,
    /// Highest Proline (`P`) percentage first (`member_pro_pct_q` Desc, refined by exact `pro_pct` Desc).
    ProPctDesc = 36,
    /// Lowest Das-Pappu fraction of charged residues (`FCR`) first (`BiophysicsColumnId::FractionChargedResidues` Asc, refined by exact `fcr` Asc).
    FcrAsc = 37,
    /// Highest Das-Pappu fraction of charged residues (`FCR`) first (`BiophysicsColumnId::FractionChargedResidues` Desc, refined by exact `fcr` Desc).
    FcrDesc = 38,
}

const _: () = assert!(core::mem::size_of::<Option<FilterSortOrder>>() == 1);

impl FilterSortOrder {
    /// Parses a wire/CLI or SQL-style (`"<field> ASC"` / `"<field> DESC"`) sort identifier (case-insensitive).
    /// Empty string maps to [`Self::SeqIdAsc`].
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if let Some(order) = Self::parse_normalized_token(&trimmed.to_ascii_lowercase()) {
            return Some(order);
        }
        let mut parts = trimmed.split_whitespace();
        let field = parts.next()?;
        let dir = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        let dir_lower = dir.to_ascii_lowercase();
        if dir_lower != "asc" && dir_lower != "desc" {
            return None;
        }
        let combined = format!("{}_{dir_lower}", field.to_ascii_lowercase());
        Self::parse_normalized_token(&combined)
    }

    fn parse_normalized_token(norm: &str) -> Option<Self> {
        match norm {
            "" | "seq_id_asc" | "id_asc" | "seq_id" | "cluster_id_asc" | "default" => {
                Some(Self::SeqIdAsc)
            }
            "seq_id_desc" | "id_desc" | "cluster_id_desc" => Some(Self::SeqIdDesc),
            "seq_len_asc" | "len_asc" | "length_asc" | "centroid_len_asc" => Some(Self::SeqLenAsc),
            "seq_len_desc" | "len_desc" | "length_desc" | "centroid_len_desc" => {
                Some(Self::SeqLenDesc)
            }
            "pct_id_desc" | "pct_id" | "id_pct_desc" => Some(Self::PctIdDesc),
            "pct_id_asc" | "id_pct_asc" => Some(Self::PctIdAsc),
            "cov_desc" | "cov" | "coverage_desc" => Some(Self::CovDesc),
            "cluster_size_desc" | "members_desc" | "member_count_desc" | "matched_members_desc" => {
                Some(Self::ClusterSizeDesc)
            }
            "cluster_size_asc" | "members_asc" | "member_count_asc" | "matched_members_asc" => {
                Some(Self::ClusterSizeAsc)
            }
            "gravy_asc" | "soluble" => Some(Self::GravyAsc),
            "gravy_desc" | "hydrophobic" => Some(Self::GravyDesc),
            "pi_asc" => Some(Self::PiAsc),
            "pi_desc" => Some(Self::PiDesc),
            "charge_asc" | "net_charge_asc" => Some(Self::ChargeAsc),
            "charge_desc" | "net_charge_desc" => Some(Self::ChargeDesc),
            "aliphatic_index_desc" | "ai_desc" | "aliphatic_desc" => Some(Self::AliphaticIndexDesc),
            "aliphatic_index_asc" | "ai_asc" | "aliphatic_asc" => Some(Self::AliphaticIndexAsc),
            "seq_entropy_desc" | "entropy_desc" => Some(Self::SeqEntropyDesc),
            "seq_entropy_asc" | "entropy_asc" => Some(Self::SeqEntropyAsc),
            "cys_count_asc" | "cys_asc" => Some(Self::CysCountAsc),
            "cys_count_desc" | "cys_desc" => Some(Self::CysCountDesc),
            "mw_asc" | "mw_da_asc" => Some(Self::MwAsc),
            "mw_desc" | "mw_da_desc" => Some(Self::MwDesc),
            "a280_desc" | "uv280_desc" => Some(Self::A280Desc),
            "longest_idr_asc" | "idr_asc" => Some(Self::LongestIdrAsc),
            "longest_idr_desc" | "idr_desc" => Some(Self::LongestIdrDesc),
            "tm_helices_asc" | "tm_asc" => Some(Self::TmHelicesAsc),
            "tm_helices_desc" | "tm_desc" => Some(Self::TmHelicesDesc),
            "coiled_coils_asc" | "cc_asc" => Some(Self::CoiledCoilsAsc),
            "coiled_coils_desc" | "cc_desc" => Some(Self::CoiledCoilsDesc),
            "cys_pct_asc" => Some(Self::CysPctAsc),
            "cys_pct_desc" => Some(Self::CysPctDesc),
            "aromatic_pct_asc" => Some(Self::AromaticPctAsc),
            "aromatic_pct_desc" => Some(Self::AromaticPctDesc),
            "pro_pct_asc" => Some(Self::ProPctAsc),
            "pro_pct_desc" => Some(Self::ProPctDesc),
            "fcr_asc" => Some(Self::FcrAsc),
            "fcr_desc" => Some(Self::FcrDesc),
            _ => None,
        }
    }

    /// Returns a canonical metric family ID (`1..=20`) used to detect duplicate sort columns in [`FilterSortChain`].
    #[inline]
    #[must_use]
    pub const fn metric_family_id(self) -> u8 {
        match self {
            Self::SeqIdAsc | Self::SeqIdDesc => 1,
            Self::SeqLenAsc | Self::SeqLenDesc => 2,
            Self::PctIdDesc | Self::PctIdAsc => 3,
            Self::CovDesc => 4,
            Self::ClusterSizeDesc | Self::ClusterSizeAsc => 5,
            Self::GravyAsc | Self::GravyDesc => 6,
            Self::PiAsc | Self::PiDesc => 7,
            Self::ChargeAsc | Self::ChargeDesc => 8,
            Self::AliphaticIndexDesc | Self::AliphaticIndexAsc => 9,
            Self::SeqEntropyDesc | Self::SeqEntropyAsc => 10,
            Self::CysCountAsc | Self::CysCountDesc => 11,
            Self::MwAsc | Self::MwDesc => 12,
            Self::A280Desc => 13,
            Self::LongestIdrAsc | Self::LongestIdrDesc => 14,
            Self::TmHelicesAsc | Self::TmHelicesDesc => 15,
            Self::CoiledCoilsAsc | Self::CoiledCoilsDesc => 16,
            Self::CysPctAsc | Self::CysPctDesc => 17,
            Self::AromaticPctAsc | Self::AromaticPctDesc => 18,
            Self::ProPctAsc | Self::ProPctDesc => 19,
            Self::FcrAsc | Self::FcrDesc => 20,
        }
    }

    /// Returns the canonical wire string identifier for this sort order.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SeqIdAsc => "seq_id_asc",
            Self::SeqIdDesc => "seq_id_desc",
            Self::SeqLenAsc => "seq_len_asc",
            Self::SeqLenDesc => "seq_len_desc",
            Self::PctIdDesc => "pct_id_desc",
            Self::PctIdAsc => "pct_id_asc",
            Self::CovDesc => "cov_desc",
            Self::ClusterSizeDesc => "cluster_size_desc",
            Self::ClusterSizeAsc => "cluster_size_asc",
            Self::GravyAsc => "gravy_asc",
            Self::GravyDesc => "gravy_desc",
            Self::PiAsc => "pi_asc",
            Self::PiDesc => "pi_desc",
            Self::ChargeAsc => "charge_asc",
            Self::ChargeDesc => "charge_desc",
            Self::AliphaticIndexDesc => "aliphatic_index_desc",
            Self::AliphaticIndexAsc => "aliphatic_index_asc",
            Self::SeqEntropyDesc => "seq_entropy_desc",
            Self::SeqEntropyAsc => "seq_entropy_asc",
            Self::CysCountAsc => "cys_count_asc",
            Self::CysCountDesc => "cys_count_desc",
            Self::MwAsc => "mw_asc",
            Self::MwDesc => "mw_desc",
            Self::A280Desc => "a280_desc",
            Self::LongestIdrAsc => "longest_idr_asc",
            Self::LongestIdrDesc => "longest_idr_desc",
            Self::TmHelicesAsc => "tm_helices_asc",
            Self::TmHelicesDesc => "tm_helices_desc",
            Self::CoiledCoilsAsc => "coiled_coils_asc",
            Self::CoiledCoilsDesc => "coiled_coils_desc",
            Self::CysPctAsc => "cys_pct_asc",
            Self::CysPctDesc => "cys_pct_desc",
            Self::AromaticPctAsc => "aromatic_pct_asc",
            Self::AromaticPctDesc => "aromatic_pct_desc",
            Self::ProPctAsc => "pro_pct_asc",
            Self::ProPctDesc => "pro_pct_desc",
            Self::FcrAsc => "fcr_asc",
            Self::FcrDesc => "fcr_desc",
        }
    }

    /// Returns `true` if this sort order refines quantized Pod keys with exact `f32` biophysical values
    /// after record materialization.
    #[inline]
    #[must_use]
    pub const fn requires_materialized_refinement(self) -> bool {
        !matches!(
            self,
            Self::SeqIdAsc
                | Self::SeqIdDesc
                | Self::SeqLenAsc
                | Self::SeqLenDesc
                | Self::PctIdDesc
                | Self::PctIdAsc
                | Self::CovDesc
                | Self::ClusterSizeDesc
                | Self::ClusterSizeAsc
                | Self::LongestIdrAsc
                | Self::LongestIdrDesc
                | Self::TmHelicesAsc
                | Self::TmHelicesDesc
                | Self::CoiledCoilsAsc
                | Self::CoiledCoilsDesc
        )
    }

    /// Returns `true` if this sort order requires post-selection tie refinement after Phase-1
    /// quantized Pod selection (either exact `f32` biophysical decode or overflow sentinel
    /// refinement for `LongestIdr >= 255`, `TmHelices >= 15`, and `CoiledCoils >= 7`).
    #[inline]
    #[must_use]
    pub const fn requires_post_selection_refinement(self) -> bool {
        self.requires_materialized_refinement()
            || matches!(
                self,
                Self::LongestIdrAsc
                    | Self::LongestIdrDesc
                    | Self::TmHelicesAsc
                    | Self::TmHelicesDesc
                    | Self::CoiledCoilsAsc
                    | Self::CoiledCoilsDesc
            )
    }

    /// Compares two materialized [`FilteredSeqRecordDto`] records on this single sort key alone
    /// (without applying the final `(vault, seq_id)` tie-breaker).
    #[inline]
    #[must_use]
    pub fn compare_field_only(
        self,
        a: &FilteredSeqRecordDto,
        b: &FilteredSeqRecordDto,
    ) -> core::cmp::Ordering {
        match self {
            Self::SeqIdAsc => a.seq_id.cmp(&b.seq_id),
            Self::SeqIdDesc => b.seq_id.cmp(&a.seq_id),
            Self::SeqLenAsc => a.seq_len.cmp(&b.seq_len),
            Self::SeqLenDesc => b.seq_len.cmp(&a.seq_len),
            Self::PctIdDesc => b.pct_id_to_centroid.cmp(&a.pct_id_to_centroid),
            Self::PctIdAsc => a.pct_id_to_centroid.cmp(&b.pct_id_to_centroid),
            Self::CovDesc => b.cov_to_centroid.cmp(&a.cov_to_centroid),
            Self::ClusterSizeDesc => b.cluster_size.cmp(&a.cluster_size),
            Self::ClusterSizeAsc => a.cluster_size.cmp(&b.cluster_size),
            Self::GravyAsc => a.biophysics.gravy.total_cmp(&b.biophysics.gravy),
            Self::GravyDesc => b.biophysics.gravy.total_cmp(&a.biophysics.gravy),
            Self::PiAsc => a.biophysics.pi.total_cmp(&b.biophysics.pi),
            Self::PiDesc => b.biophysics.pi.total_cmp(&a.biophysics.pi),
            Self::ChargeAsc => a
                .biophysics
                .net_charge_ph74
                .total_cmp(&b.biophysics.net_charge_ph74),
            Self::ChargeDesc => b
                .biophysics
                .net_charge_ph74
                .total_cmp(&a.biophysics.net_charge_ph74),
            Self::AliphaticIndexDesc => b
                .biophysics
                .aliphatic_index
                .total_cmp(&a.biophysics.aliphatic_index),
            Self::AliphaticIndexAsc => a
                .biophysics
                .aliphatic_index
                .total_cmp(&b.biophysics.aliphatic_index),
            Self::SeqEntropyDesc => b
                .biophysics
                .seq_entropy
                .total_cmp(&a.biophysics.seq_entropy),
            Self::SeqEntropyAsc => a
                .biophysics
                .seq_entropy
                .total_cmp(&b.biophysics.seq_entropy),
            Self::CysCountAsc => a.biophysics.cys_count.cmp(&b.biophysics.cys_count),
            Self::CysCountDesc => b.biophysics.cys_count.cmp(&a.biophysics.cys_count),
            Self::MwAsc => a.biophysics.mw_da.total_cmp(&b.biophysics.mw_da),
            Self::MwDesc => b.biophysics.mw_da.total_cmp(&a.biophysics.mw_da),
            Self::A280Desc => b.biophysics.a280.total_cmp(&a.biophysics.a280),
            Self::LongestIdrAsc => a.biophysics.longest_idr.cmp(&b.biophysics.longest_idr),
            Self::LongestIdrDesc => b.biophysics.longest_idr.cmp(&a.biophysics.longest_idr),
            Self::TmHelicesAsc => a.biophysics.tm_helices.cmp(&b.biophysics.tm_helices),
            Self::TmHelicesDesc => b.biophysics.tm_helices.cmp(&a.biophysics.tm_helices),
            Self::CoiledCoilsAsc => a.biophysics.coiled_coils.cmp(&b.biophysics.coiled_coils),
            Self::CoiledCoilsDesc => b.biophysics.coiled_coils.cmp(&a.biophysics.coiled_coils),
            Self::CysPctAsc => a.biophysics.cys_pct.total_cmp(&b.biophysics.cys_pct),
            Self::CysPctDesc => b.biophysics.cys_pct.total_cmp(&a.biophysics.cys_pct),
            Self::AromaticPctAsc => a
                .biophysics
                .aromatic_pct
                .total_cmp(&b.biophysics.aromatic_pct),
            Self::AromaticPctDesc => b
                .biophysics
                .aromatic_pct
                .total_cmp(&a.biophysics.aromatic_pct),
            Self::ProPctAsc => a.biophysics.pro_pct.total_cmp(&b.biophysics.pro_pct),
            Self::ProPctDesc => b.biophysics.pro_pct.total_cmp(&a.biophysics.pro_pct),
            Self::FcrAsc => a.biophysics.fcr.total_cmp(&b.biophysics.fcr),
            Self::FcrDesc => b.biophysics.fcr.total_cmp(&a.biophysics.fcr),
        }
    }

    /// Compares two materialized [`FilteredSeqRecordDto`] records using exact `f32` biophysical
    /// values and a deterministic ascending `seq_id` tie-breaker (`INV-SORT-TOTAL-ORDER`).
    #[inline]
    #[must_use]
    pub fn compare_records(
        self,
        a: &FilteredSeqRecordDto,
        b: &FilteredSeqRecordDto,
    ) -> core::cmp::Ordering {
        self.compare_field_only(a, b)
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.seq_id.cmp(&b.seq_id))
    }
}

/// Maximum number of sort keys in a multi-column [`FilterSortChain`] (`E6`).
pub const MAX_SORT_CHAIN_KEYS: usize = 4;

/// Stack-allocated (`8 bytes`), zero-heap-allocation multi-column sort chain (`E6`) supporting
/// up to 4 [`FilterSortOrder`] keys (`"gravy_asc,len_asc"` or `"gravy ASC, len ASC"`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FilterSortChain {
    keys: [FilterSortOrder; MAX_SORT_CHAIN_KEYS],
    len: u8,
}

impl Default for FilterSortChain {
    #[inline]
    fn default() -> Self {
        Self::from_single(FilterSortOrder::SeqIdAsc)
    }
}

impl From<FilterSortOrder> for FilterSortChain {
    #[inline]
    fn from(order: FilterSortOrder) -> Self {
        Self::from_single(order)
    }
}

impl FilterSortChain {
    /// Constructs a 1-key [`FilterSortChain`] from `order`.
    #[inline]
    #[must_use]
    pub const fn from_single(order: FilterSortOrder) -> Self {
        Self {
            keys: [
                order,
                FilterSortOrder::SeqIdAsc,
                FilterSortOrder::SeqIdAsc,
                FilterSortOrder::SeqIdAsc,
            ],
            len: 1,
        }
    }

    /// Parses a comma-separated wire or SQL-style sort specification (`"gravy_asc,len_asc"` or
    /// `"gravy ASC, len ASC"`) into a [`FilterSortChain`] (`1..=4` keys with distinct metric families).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Some(Self::default());
        }
        let mut keys = [FilterSortOrder::SeqIdAsc; MAX_SORT_CHAIN_KEYS];
        let mut count = 0usize;
        for part in trimmed.split(',') {
            if count >= MAX_SORT_CHAIN_KEYS {
                return None;
            }
            let part_trimmed = part.trim();
            if part_trimmed.is_empty() {
                return None;
            }
            let order = FilterSortOrder::parse_str(part_trimmed)?;
            let fam = order.metric_family_id();
            if keys[..count].iter().any(|k| k.metric_family_id() == fam) {
                return None;
            }
            keys[count] = order;
            count += 1;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "count is in 1..=MAX_SORT_CHAIN_KEYS (4), which fits in u8"
        )]
        Some(Self {
            keys,
            len: count as u8,
        })
    }

    /// Returns the primary (`0`-th) sort key.
    #[inline]
    #[must_use]
    pub const fn primary(&self) -> FilterSortOrder {
        self.keys[0]
    }

    /// Returns the number of active sort keys (`1..=4`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `false` because a valid `FilterSortChain` always contains at least 1 key.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the active slice of sort keys (`len in 1..=4`).
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[FilterSortOrder] {
        let n = (self.len as usize).clamp(1, MAX_SORT_CHAIN_KEYS);
        &self.keys[..n]
    }

    /// Returns `true` if any key in the chain requires exact `f32` biophysical refinement.
    #[inline]
    #[must_use]
    pub fn requires_materialized_refinement(&self) -> bool {
        self.as_slice()
            .iter()
            .copied()
            .any(FilterSortOrder::requires_materialized_refinement)
    }

    /// Returns `true` if any key in the chain requires post-selection tie refinement
    /// (exact `f32` biophysical decode or overflow sentinel refinement).
    #[inline]
    #[must_use]
    pub fn requires_post_selection_refinement(&self) -> bool {
        self.as_slice()
            .iter()
            .copied()
            .any(FilterSortOrder::requires_post_selection_refinement)
    }

    /// Compares two materialized [`FilteredSeqRecordDto`] records across the active metric keys
    /// in this chain alone, without applying the final `(vault, seq_id)` tie-breaker.
    #[inline]
    #[must_use]
    pub fn compare_fields_only(
        &self,
        a: &FilteredSeqRecordDto,
        b: &FilteredSeqRecordDto,
    ) -> core::cmp::Ordering {
        for &key in self.as_slice() {
            let ord = key.compare_field_only(a, b);
            if ord != core::cmp::Ordering::Equal {
                return ord;
            }
        }
        core::cmp::Ordering::Equal
    }

    /// Compares two materialized [`FilteredSeqRecordDto`] records across all keys in this chain,
    /// breaking final ties deterministically by `(vault, seq_id)`.
    #[inline]
    #[must_use]
    pub fn compare_records(
        &self,
        a: &FilteredSeqRecordDto,
        b: &FilteredSeqRecordDto,
    ) -> core::cmp::Ordering {
        self.compare_fields_only(a, b)
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.seq_id.cmp(&b.seq_id))
    }

    /// Formats the sort chain as its canonical comma-separated wire string (`"gravy_asc,len_asc"`).
    #[inline]
    #[must_use]
    pub fn format_wire(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for FilterSortChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, &k) in self.as_slice().iter().enumerate() {
            if i > 0 {
                f.write_str(",")?;
            }
            f.write_str(k.as_str())?;
        }
        Ok(())
    }
}

impl fmt::Display for FilterSortOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Closed 5-tier execution cost hierarchy (`Option<EvalCostTier>` is 1 byte via niche optimization).
///
/// Discriminants are ordered strictly by ascending evaluation cost (`Tier 0 -> Tier 1 -> Tier 2 -> Tier 3B -> Tier 3A`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EvalCostTier {
    /// Tier 0: Precomputed `RoaringBitmap`s, binary-searched index tables, and handle bitmaps.
    Tier0IndexBitmap = 1,
    /// Tier 1: `ClusterDir` (`RawClusterMeta`) and `CentroidEntropyArena` SWAR `popcnt`.
    Tier1ClusterDir = 2,
    /// Tier 2: `SeqDir` (`RawSeqEntry`) linear candidate refinement.
    Tier2SeqDir = 3,
    /// Tier 3B: `.p3d` `ChainDir`, `ConformationDir`, and State 0 `SecondaryStructure` torsion frame scan.
    Tier3BStructure3D = 4,
    /// Tier 3A: 1D `AaComposition` (`[u16; 20]`) biophysical evaluation over `CentroidArena` + `DeltaArena`.
    Tier3ABiophysics1D = 5,
}

const _: () = assert!(core::mem::size_of::<Option<EvalCostTier>>() == 1);

/// Closed 66-variant canonical `WHERE` filter field catalog (`Option<CanonicalFilterField>` is 1 byte
/// via niche optimization, `INV-DSL-CANONICAL-FIELDS-1`).
///
/// Every filterable field in the `WHERE` Mini-DSL has exactly one canonical `snake_case` identifier
/// with zero aliases across the Rust parser, TypeScript UI catalog, Python SDK, and documentation.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalFilterField {
    // Tier 0: Index & Metadata Bitmaps (17 fields)
    TaxId = 1,
    Clade = 2,
    Species = 3,
    Family = 4,
    FamilyId = 5,
    ClusterId = 6,
    SeqId = 7,
    Accession = 8,
    Gene = 9,
    Description = 10,
    Pe = 11,
    Reviewed = 12,
    Has3d = 13,
    Tier = 14,
    Arch = 15,
    Ec = 56,
    Location = 57,
    // Tier 1: Cluster Directory (3 fields)
    ClusterSize = 16,
    CentroidLen = 17,
    ConservedPct = 18,
    // Tier 2: Sequence Directory (4 fields)
    Len = 19,
    PctId = 20,
    Cov = 21,
    IsCentroid = 22,
    // Tier 3A: 1D Biophysics, Terminus Integrity & PROSITE Motifs (26 fields)
    Pi = 23,
    Charge = 24,
    Gravy = 25,
    Cys = 26,
    CysPct = 27,
    AromaticPct = 28,
    TrpTyr = 29,
    SeqEntropy = 30,
    Mw = 31,
    AliphaticIndex = 32,
    Pro = 33,
    ProPct = 62,
    A280 = 34,
    Fcr = 35,
    MaxHydro19 = 36,
    TmHelices = 58,
    HasSignalPeptide = 59,
    CoiledCoils = 60,
    LongestIdr = 61,
    HasIntactNTerm = 65,
    HasIntactCTerm = 66,
    Motif = 37,
    NTermGravy = 38,
    CTermGravy = 39,
    NTermCharge = 40,
    CTermCharge = 41,
    // Tier 3B: .p3d 3D Structure & Kinematics (16 fields)
    Plddt = 42,
    MinPlddt = 43,
    BFactor = 63,
    MaxBFactor = 64,
    Resolution = 44,
    Source = 45,
    License = 46,
    Cofactor = 47,
    Conformations = 48,
    HelixPct = 49,
    SheetPct = 50,
    CoilPct = 51,
    Motif3di = 52,
    HingeResidues = 53,
    HingeRmsd = 54,
    Triad = 55,
}

const _: () = assert!(core::mem::size_of::<Option<CanonicalFilterField>>() == 1);

impl CanonicalFilterField {
    /// Complete ordered list of all 66 canonical `WHERE` filter fields (`INV-DSL-CANONICAL-FIELDS-1`).
    pub const ALL: &'static [Self; 66] = &[
        Self::TaxId,
        Self::Clade,
        Self::Species,
        Self::Family,
        Self::FamilyId,
        Self::ClusterId,
        Self::SeqId,
        Self::Accession,
        Self::Gene,
        Self::Description,
        Self::Pe,
        Self::Reviewed,
        Self::Has3d,
        Self::Tier,
        Self::Arch,
        Self::Ec,
        Self::Location,
        Self::ClusterSize,
        Self::CentroidLen,
        Self::ConservedPct,
        Self::Len,
        Self::PctId,
        Self::Cov,
        Self::IsCentroid,
        Self::Pi,
        Self::Charge,
        Self::Gravy,
        Self::Cys,
        Self::CysPct,
        Self::AromaticPct,
        Self::TrpTyr,
        Self::SeqEntropy,
        Self::Mw,
        Self::AliphaticIndex,
        Self::Pro,
        Self::ProPct,
        Self::A280,
        Self::Fcr,
        Self::MaxHydro19,
        Self::TmHelices,
        Self::HasSignalPeptide,
        Self::CoiledCoils,
        Self::LongestIdr,
        Self::HasIntactNTerm,
        Self::HasIntactCTerm,
        Self::Motif,
        Self::NTermGravy,
        Self::CTermGravy,
        Self::NTermCharge,
        Self::CTermCharge,
        Self::Plddt,
        Self::MinPlddt,
        Self::BFactor,
        Self::MaxBFactor,
        Self::Resolution,
        Self::Source,
        Self::License,
        Self::Cofactor,
        Self::Conformations,
        Self::HelixPct,
        Self::SheetPct,
        Self::CoilPct,
        Self::Motif3di,
        Self::HingeResidues,
        Self::HingeRmsd,
        Self::Triad,
    ];

    /// Returns the exact canonical `snake_case` field name.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TaxId => "tax_id",
            Self::Clade => "clade",
            Self::Species => "species",
            Self::Family => "family",
            Self::FamilyId => "family_id",
            Self::ClusterId => "cluster_id",
            Self::SeqId => "seq_id",
            Self::Accession => "accession",
            Self::Gene => "gene",
            Self::Description => "description",
            Self::Pe => "pe",
            Self::Reviewed => "reviewed",
            Self::Has3d => "has_3d",
            Self::Tier => "tier",
            Self::Arch => "arch",
            Self::Ec => "ec",
            Self::Location => "location",
            Self::ClusterSize => "cluster_size",
            Self::CentroidLen => "centroid_len",
            Self::ConservedPct => "conserved_pct",
            Self::Len => "len",
            Self::PctId => "pct_id",
            Self::Cov => "cov",
            Self::IsCentroid => "is_centroid",
            Self::Pi => "pi",
            Self::Charge => "charge",
            Self::Gravy => "gravy",
            Self::Cys => "cys",
            Self::CysPct => "cys_pct",
            Self::AromaticPct => "aromatic_pct",
            Self::TrpTyr => "trp_tyr",
            Self::SeqEntropy => "seq_entropy",
            Self::Mw => "mw",
            Self::AliphaticIndex => "aliphatic_index",
            Self::Pro => "pro",
            Self::ProPct => "pro_pct",
            Self::A280 => "a280",
            Self::Fcr => "fcr",
            Self::MaxHydro19 => "max_hydro_19",
            Self::TmHelices => "tm_helices",
            Self::HasSignalPeptide => "has_signal_peptide",
            Self::CoiledCoils => "coiled_coils",
            Self::LongestIdr => "longest_idr",
            Self::HasIntactNTerm => "has_intact_n_term",
            Self::HasIntactCTerm => "has_intact_c_term",
            Self::Motif => "motif",
            Self::NTermGravy => "n_term_gravy",
            Self::CTermGravy => "c_term_gravy",
            Self::NTermCharge => "n_term_charge",
            Self::CTermCharge => "c_term_charge",
            Self::Plddt => "plddt",
            Self::MinPlddt => "min_plddt",
            Self::BFactor => "b_factor",
            Self::MaxBFactor => "max_b_factor",
            Self::Resolution => "resolution",
            Self::Source => "source",
            Self::License => "license",
            Self::Cofactor => "cofactor",
            Self::Conformations => "conformations",
            Self::HelixPct => "helix_pct",
            Self::SheetPct => "sheet_pct",
            Self::CoilPct => "coil_pct",
            Self::Motif3di => "motif_3di",
            Self::HingeResidues => "hinge_residues",
            Self::HingeRmsd => "hinge_rmsd",
            Self::Triad => "triad",
        }
    }

    /// Returns the execution cost tier for this canonical field.
    #[inline]
    #[must_use]
    pub const fn cost_tier(self) -> EvalCostTier {
        match self {
            Self::TaxId
            | Self::Clade
            | Self::Species
            | Self::Family
            | Self::FamilyId
            | Self::ClusterId
            | Self::SeqId
            | Self::Accession
            | Self::Gene
            | Self::Description
            | Self::Pe
            | Self::Reviewed
            | Self::Has3d
            | Self::Tier
            | Self::Arch
            | Self::Ec
            | Self::Location => EvalCostTier::Tier0IndexBitmap,
            Self::ClusterSize | Self::CentroidLen | Self::ConservedPct => {
                EvalCostTier::Tier1ClusterDir
            }
            Self::Len | Self::PctId | Self::Cov | Self::IsCentroid => EvalCostTier::Tier2SeqDir,
            Self::Pi
            | Self::Charge
            | Self::Gravy
            | Self::Cys
            | Self::CysPct
            | Self::AromaticPct
            | Self::TrpTyr
            | Self::SeqEntropy
            | Self::Mw
            | Self::AliphaticIndex
            | Self::Pro
            | Self::ProPct
            | Self::A280
            | Self::Fcr
            | Self::MaxHydro19
            | Self::TmHelices
            | Self::HasSignalPeptide
            | Self::CoiledCoils
            | Self::LongestIdr
            | Self::HasIntactNTerm
            | Self::HasIntactCTerm
            | Self::Motif
            | Self::NTermGravy
            | Self::CTermGravy
            | Self::NTermCharge
            | Self::CTermCharge => EvalCostTier::Tier3ABiophysics1D,
            Self::Plddt
            | Self::MinPlddt
            | Self::BFactor
            | Self::MaxBFactor
            | Self::Resolution
            | Self::Source
            | Self::License
            | Self::Cofactor
            | Self::Conformations
            | Self::HelixPct
            | Self::SheetPct
            | Self::CoilPct
            | Self::Motif3di
            | Self::HingeResidues
            | Self::HingeRmsd
            | Self::Triad => EvalCostTier::Tier3BStructure3D,
        }
    }

    /// Parses a case-insensitive canonical field identifier (`INV-DSL-CANONICAL-FIELDS-1`).
    ///
    /// Rejects all legacy aliases (`None`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "tax_id" => Some(Self::TaxId),
            "clade" => Some(Self::Clade),
            "species" => Some(Self::Species),
            "family" => Some(Self::Family),
            "family_id" => Some(Self::FamilyId),
            "cluster_id" => Some(Self::ClusterId),
            "seq_id" => Some(Self::SeqId),
            "accession" => Some(Self::Accession),
            "gene" => Some(Self::Gene),
            "description" => Some(Self::Description),
            "pe" => Some(Self::Pe),
            "reviewed" => Some(Self::Reviewed),
            "has_3d" => Some(Self::Has3d),
            "tier" => Some(Self::Tier),
            "arch" => Some(Self::Arch),
            "ec" => Some(Self::Ec),
            "location" => Some(Self::Location),
            "cluster_size" => Some(Self::ClusterSize),
            "centroid_len" => Some(Self::CentroidLen),
            "conserved_pct" => Some(Self::ConservedPct),
            "len" => Some(Self::Len),
            "pct_id" => Some(Self::PctId),
            "cov" => Some(Self::Cov),
            "is_centroid" => Some(Self::IsCentroid),
            "pi" => Some(Self::Pi),
            "charge" => Some(Self::Charge),
            "gravy" => Some(Self::Gravy),
            "cys" => Some(Self::Cys),
            "cys_pct" => Some(Self::CysPct),
            "aromatic_pct" => Some(Self::AromaticPct),
            "trp_tyr" => Some(Self::TrpTyr),
            "seq_entropy" => Some(Self::SeqEntropy),
            "mw" => Some(Self::Mw),
            "aliphatic_index" => Some(Self::AliphaticIndex),
            "pro" => Some(Self::Pro),
            "pro_pct" => Some(Self::ProPct),
            "a280" => Some(Self::A280),
            "fcr" => Some(Self::Fcr),
            "max_hydro_19" => Some(Self::MaxHydro19),
            "tm_helices" => Some(Self::TmHelices),
            "has_signal_peptide" => Some(Self::HasSignalPeptide),
            "coiled_coils" => Some(Self::CoiledCoils),
            "longest_idr" => Some(Self::LongestIdr),
            "has_intact_n_term" => Some(Self::HasIntactNTerm),
            "has_intact_c_term" => Some(Self::HasIntactCTerm),
            "motif" => Some(Self::Motif),
            "n_term_gravy" => Some(Self::NTermGravy),
            "c_term_gravy" => Some(Self::CTermGravy),
            "n_term_charge" => Some(Self::NTermCharge),
            "c_term_charge" => Some(Self::CTermCharge),
            "plddt" => Some(Self::Plddt),
            "min_plddt" => Some(Self::MinPlddt),
            "b_factor" => Some(Self::BFactor),
            "max_b_factor" => Some(Self::MaxBFactor),
            "resolution" => Some(Self::Resolution),
            "source" => Some(Self::Source),
            "license" => Some(Self::License),
            "cofactor" => Some(Self::Cofactor),
            "conformations" => Some(Self::Conformations),
            "helix_pct" => Some(Self::HelixPct),
            "sheet_pct" => Some(Self::SheetPct),
            "coil_pct" => Some(Self::CoilPct),
            "motif_3di" => Some(Self::Motif3di),
            "hinge_residues" => Some(Self::HingeResidues),
            "hinge_rmsd" => Some(Self::HingeRmsd),
            "triad" => Some(Self::Triad),
            _ => None,
        }
    }
}

impl fmt::Display for CanonicalFilterField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Closed 6-variant relational comparison operator (`Option<CompOp>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompOp {
    Eq = 1,
    Ne = 2,
    Lt = 3,
    Le = 4,
    Gt = 5,
    Ge = 6,
}

const _: () = assert!(core::mem::size_of::<Option<CompOp>>() == 1);

impl CompOp {
    #[inline]
    #[must_use]
    pub const fn eval_ordering(self, ord: core::cmp::Ordering) -> bool {
        match self {
            Self::Eq => matches!(ord, core::cmp::Ordering::Equal),
            Self::Ne => !matches!(ord, core::cmp::Ordering::Equal),
            Self::Lt => matches!(ord, core::cmp::Ordering::Less),
            Self::Le => matches!(ord, core::cmp::Ordering::Less | core::cmp::Ordering::Equal),
            Self::Gt => matches!(ord, core::cmp::Ordering::Greater),
            Self::Ge => matches!(
                ord,
                core::cmp::Ordering::Greater | core::cmp::Ordering::Equal
            ),
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "=",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    #[inline]
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Ge => Self::Lt,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
        }
    }
}

/// Closed 2-variant polarity for range (`IN a..b` / `NOT IN a..b`) and set (`IN (...)` / `NOT IN (...)`) predicates
/// (`Option<PredicatePolarity>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PredicatePolarity {
    Positive = 1,
    Negated = 2,
}

const _: () = assert!(core::mem::size_of::<Option<PredicatePolarity>>() == 1);

impl PredicatePolarity {
    #[inline]
    #[must_use]
    pub const fn apply(self, matched: bool) -> bool {
        match self {
            Self::Positive => matched,
            Self::Negated => !matched,
        }
    }

    #[inline]
    #[must_use]
    pub const fn invert(self) -> Self {
        match self {
            Self::Positive => Self::Negated,
            Self::Negated => Self::Positive,
        }
    }
}

/// Generic strongly-typed numeric comparison, inclusive range (`min..=max`), or discrete set predicate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NumericPredicate<T> {
    Compare {
        op: CompOp,
        val: T,
    },
    Between {
        min: T,
        max: T,
        polarity: PredicatePolarity,
    },
    InSet {
        values: Vec<T>,
        polarity: PredicatePolarity,
    },
}

impl<T: Ord + Copy> NumericPredicate<T> {
    /// Evaluates this predicate against a discrete ordered value `v`.
    #[inline]
    #[must_use]
    pub fn matches_ord(&self, v: T) -> bool {
        match self {
            Self::Compare { op, val } => op.eval_ordering(v.cmp(val)),
            Self::Between { min, max, polarity } => polarity.apply(v >= *min && v <= *max),
            Self::InSet { values, polarity } => polarity.apply(values.contains(&v)),
        }
    }

    /// Inverts this discrete ordered numeric predicate (`!(self.matches_ord(v))`).
    #[inline]
    #[must_use]
    pub fn invert_ord(&self) -> Self {
        match self {
            Self::Compare { op, val } => Self::Compare {
                op: op.invert(),
                val: *val,
            },
            Self::Between { min, max, polarity } => Self::Between {
                min: *min,
                max: *max,
                polarity: polarity.invert(),
            },
            Self::InSet { values, polarity } => Self::InSet {
                values: values.clone(),
                polarity: polarity.invert(),
            },
        }
    }
}

impl<T: Copy> NumericPredicate<T> {
    /// Splits inline negation (`!=`, `NOT BETWEEN`, `NOT IN`) into `(positive_predicate, is_negated)`.
    #[inline]
    #[must_use]
    pub fn split_negation(&self) -> (Self, bool) {
        match self {
            Self::Compare {
                op: CompOp::Ne,
                val,
            } => (
                Self::Compare {
                    op: CompOp::Eq,
                    val: *val,
                },
                true,
            ),
            Self::Between {
                min,
                max,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Between {
                    min: *min,
                    max: *max,
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::InSet {
                    values: values.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            other => (other.clone(), false),
        }
    }
}

/// Exact discrete integer interval classification for `NumericPredicate<u16>` and `NumericPredicate<u32>`
/// (`INV-FUSED-CLUSTER-BOUNDS-HOIST`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DiscreteBounds<T> {
    /// The predicate is mathematically equivalent to the inclusive interval `[min, max]`.
    Interval { min: T, max: T },
    /// The predicate is unsatisfiable over `[domain_min, domain_max]` (e.g., `< 0` on unsigned).
    Empty,
    /// The predicate is non-contiguous (`!=`, `NOT IN`, or multi-value `IN`) and requires per-element evaluation.
    NonContiguous,
}

macro_rules! impl_exact_discrete_bounds {
    ($int_ty:ty) => {
        impl NumericPredicate<$int_ty> {
            /// classifies this discrete integer predicate into an exact inclusive `[min, max]` interval,
            /// an empty (contradictory) set, or a non-contiguous predicate requiring residual evaluation.
            #[inline]
            #[must_use]
            pub fn exact_discrete_bounds(
                &self,
                domain_min: $int_ty,
                domain_max: $int_ty,
            ) -> DiscreteBounds<$int_ty> {
                let raw_bounds = match self {
                    Self::Compare { op, val } => match op {
                        CompOp::Eq => Some((*val, *val)),
                        CompOp::Lt => match val.checked_sub(1) {
                            Some(hi) => Some((domain_min, hi)),
                            None => return DiscreteBounds::Empty,
                        },
                        CompOp::Le => Some((domain_min, *val)),
                        CompOp::Gt => match val.checked_add(1) {
                            Some(lo) => Some((lo, domain_max)),
                            None => return DiscreteBounds::Empty,
                        },
                        CompOp::Ge => Some((*val, domain_max)),
                        CompOp::Ne => None,
                    },
                    Self::Between {
                        min,
                        max,
                        polarity: PredicatePolarity::Positive,
                    } => Some((*min, *max)),
                    Self::InSet {
                        values,
                        polarity: PredicatePolarity::Positive,
                    } => match (values.iter().min(), values.iter().max()) {
                        (Some(&lo), Some(&hi)) if lo == hi => Some((lo, hi)),
                        (Some(_), Some(_)) => None,
                        _ => return DiscreteBounds::Empty,
                    },
                    _ => None,
                };
                let Some((lo, hi)) = raw_bounds else {
                    return DiscreteBounds::NonContiguous;
                };
                let clamped_lo = lo.max(domain_min);
                let clamped_hi = hi.min(domain_max);
                if clamped_lo <= clamped_hi {
                    DiscreteBounds::Interval {
                        min: clamped_lo,
                        max: clamped_hi,
                    }
                } else {
                    DiscreteBounds::Empty
                }
            }
        }
    };
}

impl_exact_discrete_bounds!(u8);
impl_exact_discrete_bounds!(u16);
impl_exact_discrete_bounds!(u32);

impl NumericPredicate<Percentage> {
    /// Classifies this `[0..=100]` percentage predicate into an exact inclusive `[min, max]` interval,
    /// an empty (contradictory) set, or a non-contiguous predicate requiring residual evaluation.
    #[inline]
    #[must_use]
    pub fn exact_discrete_bounds(&self) -> DiscreteBounds<u8> {
        let raw_bounds = match self {
            Self::Compare { op, val } => {
                let v = val.get();
                match op {
                    CompOp::Eq => Some((v, v)),
                    CompOp::Lt => match v.checked_sub(1) {
                        Some(hi) => Some((0, hi)),
                        None => return DiscreteBounds::Empty,
                    },
                    CompOp::Le => Some((0, v)),
                    CompOp::Gt => match v.checked_add(1) {
                        Some(lo) => Some((lo, 100)),
                        None => return DiscreteBounds::Empty,
                    },
                    CompOp::Ge => Some((v, 100)),
                    CompOp::Ne => None,
                }
            }
            Self::Between {
                min,
                max,
                polarity: PredicatePolarity::Positive,
            } => Some((min.get(), max.get())),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => match (values.iter().min(), values.iter().max()) {
                (Some(lo), Some(hi)) if lo == hi => Some((lo.get(), hi.get())),
                (Some(_), Some(_)) => None,
                _ => return DiscreteBounds::Empty,
            },
            _ => None,
        };
        let Some((lo, hi)) = raw_bounds else {
            return DiscreteBounds::NonContiguous;
        };
        let clamped_lo = lo;
        let clamped_hi = hi.min(100);
        if clamped_lo <= clamped_hi {
            DiscreteBounds::Interval {
                min: clamped_lo,
                max: clamped_hi,
            }
        } else {
            DiscreteBounds::Empty
        }
    }
}

impl NumericPredicate<f32> {
    /// Evaluates this predicate against an `f32` metric (using `1e-4` tolerance on `=` / `!=`).
    #[inline]
    #[must_use]
    pub fn matches_f32(&self, v: f32) -> bool {
        if !v.is_finite() {
            return false;
        }
        match self {
            Self::Compare { op, val } => match op {
                CompOp::Eq => (v - *val).abs() <= 1e-4,
                CompOp::Ne => (v - *val).abs() > 1e-4,
                CompOp::Lt => v < *val,
                CompOp::Le => v <= *val + 1e-5,
                CompOp::Gt => v > *val,
                CompOp::Ge => v >= *val - 1e-5,
            },
            Self::Between { min, max, polarity } => {
                polarity.apply(v >= *min - 1e-5 && v <= *max + 1e-5)
            }
            Self::InSet { values, polarity } => {
                let hit = values.iter().any(|x| (v - *x).abs() <= 1e-4);
                polarity.apply(hit)
            }
        }
    }

    /// Returns inclusive `(min_bound, max_bound)` if this `f32` predicate restricts values to a positive interval.
    #[must_use]
    pub fn positive_bounds_f32(&self, absolute_min: f32, absolute_max: f32) -> Option<(f32, f32)> {
        match self {
            Self::Compare { op, val } => match op {
                CompOp::Eq => Some((*val - 1e-4, *val + 1e-4)),
                CompOp::Lt | CompOp::Le => Some((absolute_min, *val + 1e-5)),
                CompOp::Gt | CompOp::Ge => Some((*val - 1e-5, absolute_max)),
                CompOp::Ne => None,
            },
            Self::Between {
                min,
                max,
                polarity: PredicatePolarity::Positive,
            } => Some((*min - 1e-5, *max + 1e-5)),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                if values.is_empty() {
                    return None;
                }
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &v in values {
                    lo = lo.min(v - 1e-4);
                    hi = hi.max(v + 1e-4);
                }
                Some((lo, hi))
            }
            _ => None,
        }
    }

    /// Compiles this `f32` predicate into a quantized [`CompiledBiophysPredicate`] for `metric`.
    ///
    /// - For [`BiophysicsMetric::MolecularWeightDa`] (`u16` deca-Dalton units `0..=65535`), exploits
    ///   the strict monotonicity of `f32::from(q) * 10.0` via a 16-step binary search per interval
    ///   instead of scanning all $65,536$ values linearly.
    /// - For all 13 `1 B/seq` metrics (`INV-U8-BIOPHYS-MONOTONIC-COMPILE`), exploits the strict
    ///   monotonicity of [`CompiledBiophysPredicate::dequantize_byte_idx`] via an 8-step binary
    ///   search over `valid_raw_u8_domain()` and $O(1)$ 256-bit mask construction for `Compare`
    ///   and `Between`, preserving 100% bit-exact IEEE-754 equivalence with [`Self::matches_f32`].
    #[must_use]
    pub fn compile_biophys_predicate(&self, metric: BiophysicsMetric) -> CompiledBiophysPredicate {
        if metric != BiophysicsMetric::MolecularWeightDa {
            return self.compile_u8_biophys_predicate(metric);
        }
        let ivs = match self {
            Self::Compare { op, val } => compile_mw_compare(*op, *val),
            Self::Between { min, max, polarity } => {
                let pos_iv: Vec<(u16, u16)> = if min.is_nan() || max.is_nan() {
                    Vec::new()
                } else {
                    mw_deca_single_interval(|v| v >= *min - 1e-5, |v| v <= *max + 1e-5)
                        .into_iter()
                        .collect()
                };
                match polarity {
                    PredicatePolarity::Positive => pos_iv,
                    PredicatePolarity::Negated => complement_mw_intervals(&pos_iv),
                }
            }
            Self::InSet { values, polarity } => compile_mw_in_set(values, *polarity),
        };
        CompiledBiophysPredicate::from_mw_deca_intervals(ivs)
    }

    fn compile_u8_biophys_predicate(&self, metric: BiophysicsMetric) -> CompiledBiophysPredicate {
        match self {
            Self::Compare { op, val } => compile_u8_compare(metric, *op, *val),
            Self::Between { min, max, polarity } => {
                let pos_iv = if min.is_nan() || max.is_nan() {
                    None
                } else {
                    u8_biophys_single_interval(metric, |v| v >= *min - 1e-5, |v| v <= *max + 1e-5)
                };
                CompiledBiophysPredicate::from_u8_interval(
                    metric,
                    pos_iv,
                    *polarity == PredicatePolarity::Negated,
                )
            }
            Self::InSet { .. } => {
                CompiledBiophysPredicate::from_predicate(metric, |v| self.matches_f32(v))
            }
        }
    }
}

fn compile_u8_compare(metric: BiophysicsMetric, op: CompOp, val: f32) -> CompiledBiophysPredicate {
    match op {
        CompOp::Eq => {
            let iv = if val.is_finite() {
                u8_biophys_single_interval(metric, |v| v - val >= -1e-4, |v| v - val <= 1e-4)
            } else {
                None
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
        CompOp::Ne => {
            if val.is_nan() {
                CompiledBiophysPredicate::from_u8_interval(metric, None, false)
            } else if !val.is_finite() {
                CompiledBiophysPredicate::from_u8_interval(metric, None, true)
            } else {
                let eq_iv =
                    u8_biophys_single_interval(metric, |v| v - val >= -1e-4, |v| v - val <= 1e-4);
                CompiledBiophysPredicate::from_u8_interval(metric, eq_iv, true)
            }
        }
        CompOp::Lt => {
            let iv = if val.is_nan() {
                None
            } else {
                u8_biophys_single_interval(metric, |_| true, |v| v < val)
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
        CompOp::Le => {
            let iv = if val.is_nan() {
                None
            } else {
                u8_biophys_single_interval(metric, |_| true, |v| v <= val + 1e-5)
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
        CompOp::Gt => {
            let iv = if val.is_nan() {
                None
            } else {
                u8_biophys_single_interval(metric, |v| v > val, |_| true)
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
        CompOp::Ge => {
            let iv = if val.is_nan() {
                None
            } else {
                u8_biophys_single_interval(metric, |v| v >= val - 1e-5, |_| true)
            };
            CompiledBiophysPredicate::from_u8_interval(metric, iv, false)
        }
    }
}

/// Binary-searches the monotonic domain `idx in idx_lo..=idx_hi` for `metric` in $2 \times 8$
/// steps to find the inclusive `(lo_idx, hi_idx)` interval where `lo_cond(v) && hi_cond(v)` holds.
#[inline]
fn u8_biophys_single_interval<L, H>(
    metric: BiophysicsMetric,
    lo_cond: L,
    hi_cond: H,
) -> Option<(u8, u8)>
where
    L: Fn(f32) -> bool,
    H: Fn(f32) -> bool,
{
    let (idx_lo, idx_hi) = CompiledBiophysPredicate::u8_column_id(metric).valid_raw_u8_domain();
    if !lo_cond(CompiledBiophysPredicate::dequantize_byte_idx(
        metric, idx_hi,
    )) {
        return None;
    }
    let mut lo = u16::from(idx_lo);
    let mut hi = u16::from(idx_hi);
    while lo < hi {
        let mid = u16::midpoint(lo, hi);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mid is bounded within idx_lo..=idx_hi (0..=255)"
        )]
        let mid_u8 = mid as u8;
        if lo_cond(CompiledBiophysPredicate::dequantize_byte_idx(
            metric, mid_u8,
        )) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "lo is bounded within idx_lo..=idx_hi (0..=255)"
    )]
    let first_idx = lo as u8;
    if !hi_cond(CompiledBiophysPredicate::dequantize_byte_idx(
        metric, first_idx,
    )) {
        return None;
    }

    let mut r_lo = u16::from(first_idx);
    let mut r_hi = u16::from(idx_hi);
    while r_lo < r_hi {
        let mid = (r_lo + r_hi).div_ceil(2);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mid is bounded within idx_lo..=idx_hi (0..=255)"
        )]
        let mid_u8 = mid as u8;
        if hi_cond(CompiledBiophysPredicate::dequantize_byte_idx(
            metric, mid_u8,
        )) {
            r_lo = mid;
        } else {
            r_hi = mid - 1;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "r_lo is bounded within idx_lo..=idx_hi (0..=255)"
    )]
    let last_idx = r_lo as u8;
    Some((first_idx, last_idx))
}

fn compile_mw_compare(op: CompOp, val: f32) -> Vec<(u16, u16)> {
    match op {
        CompOp::Eq => {
            if val.is_finite() {
                mw_deca_single_interval(|v| v - val >= -1e-4, |v| v - val <= 1e-4)
                    .into_iter()
                    .collect()
            } else {
                Vec::new()
            }
        }
        CompOp::Ne => {
            if val.is_nan() {
                Vec::new()
            } else if !val.is_finite() {
                vec![(0, u16::MAX)]
            } else {
                let eq_iv = mw_deca_single_interval(|v| v - val >= -1e-4, |v| v - val <= 1e-4)
                    .into_iter()
                    .collect::<Vec<_>>();
                complement_mw_intervals(&eq_iv)
            }
        }
        CompOp::Lt => {
            if val.is_nan() {
                Vec::new()
            } else {
                mw_deca_single_interval(|_| true, |v| v < val)
                    .into_iter()
                    .collect()
            }
        }
        CompOp::Le => {
            if val.is_nan() {
                Vec::new()
            } else {
                mw_deca_single_interval(|_| true, |v| v <= val + 1e-5)
                    .into_iter()
                    .collect()
            }
        }
        CompOp::Gt => {
            if val.is_nan() {
                Vec::new()
            } else {
                mw_deca_single_interval(|v| v > val, |_| true)
                    .into_iter()
                    .collect()
            }
        }
        CompOp::Ge => {
            if val.is_nan() {
                Vec::new()
            } else {
                mw_deca_single_interval(|v| v >= val - 1e-5, |_| true)
                    .into_iter()
                    .collect()
            }
        }
    }
}

fn compile_mw_in_set(values: &[f32], polarity: PredicatePolarity) -> Vec<(u16, u16)> {
    let mut pos_ivs = Vec::with_capacity(values.len());
    for &x in values {
        if x.is_finite()
            && let Some(iv) = mw_deca_single_interval(|v| v - x >= -1e-4, |v| v - x <= 1e-4)
        {
            pos_ivs.push(iv);
        }
    }
    pos_ivs.sort_unstable_by_key(|&(lo, _)| lo);
    let mut merged: Vec<(u16, u16)> = Vec::with_capacity(pos_ivs.len());
    for (lo, hi) in pos_ivs {
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }
    match polarity {
        PredicatePolarity::Positive => merged,
        PredicatePolarity::Negated => complement_mw_intervals(&merged),
    }
}

/// Binary-searches the monotonic domain `q in 0..=65535` (`f32::from(q) * 10.0`) in $2 \times 16$
/// steps to find the inclusive `(lo_q, hi_q)` interval where `lo_cond(da) && hi_cond(da)` holds.
#[inline]
fn mw_deca_single_interval<L, H>(lo_cond: L, hi_cond: H) -> Option<(u16, u16)>
where
    L: Fn(f32) -> bool,
    H: Fn(f32) -> bool,
{
    if !lo_cond(f32::from(u16::MAX) * 10.0) {
        return None;
    }
    let mut lo = 0u32;
    let mut hi = u32::from(u16::MAX);
    while lo < hi {
        let mid = u32::midpoint(lo, hi);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mid is bounded within 0..=65535"
        )]
        let mid_u16 = mid as u16;
        if lo_cond(f32::from(mid_u16) * 10.0) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "lo is bounded within 0..=65535"
    )]
    let first_q = lo as u16;
    if !hi_cond(f32::from(first_q) * 10.0) {
        return None;
    }

    let mut r_lo = u32::from(first_q);
    let mut r_hi = u32::from(u16::MAX);
    while r_lo < r_hi {
        let mid = (r_lo + r_hi).div_ceil(2);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "mid is bounded within 0..=65535"
        )]
        let mid_u16 = mid as u16;
        if hi_cond(f32::from(mid_u16) * 10.0) {
            r_lo = mid;
        } else {
            r_hi = mid - 1;
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "r_lo is bounded within 0..=65535"
    )]
    let last_q = r_lo as u16;
    Some((first_q, last_q))
}

/// Computes the exact complement of sorted, disjoint, coalesced `(lo, hi)` intervals in `0..=u16::MAX`.
fn complement_mw_intervals(pos_ivs: &[(u16, u16)]) -> Vec<(u16, u16)> {
    if pos_ivs.is_empty() {
        return vec![(0, u16::MAX)];
    }
    let mut out = Vec::with_capacity(pos_ivs.len() + 1);
    let mut next_lo = 0u32;
    for &(lo, hi) in pos_ivs {
        let lo_u32 = u32::from(lo);
        if next_lo < lo_u32 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "next_lo and lo_u32 - 1 are bounded within 0..=65535"
            )]
            out.push((next_lo as u16, (lo_u32 - 1) as u16));
        }
        next_lo = u32::from(hi) + 1;
    }
    if let Ok(next_u16) = u16::try_from(next_lo) {
        out.push((next_u16, u16::MAX));
    }
    out
}

/// Strongly-typed string matching predicate for `species`, `family`, `accession`, `gene`, and `description`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StringMatchPredicate {
    /// Case-insensitive exact match (`=`) or negated exact match (`!=`).
    Exact {
        pattern: String,
        polarity: PredicatePolarity,
    },
    /// Case-insensitive prefix match (`^=` or `LIKE 'PF00001%'`).
    Prefix {
        prefix: String,
        polarity: PredicatePolarity,
    },
    /// Case-insensitive substring match (`~=` / `CONTAINS` / `LIKE '%HUMAN%'`).
    Contains {
        needle: String,
        polarity: PredicatePolarity,
    },
    /// Case-insensitive discrete set membership (`IN ('HUMAN', 'ECOLI')`).
    InSet {
        values: Vec<String>,
        polarity: PredicatePolarity,
    },
}

/// Multi-conjunct fused `description` predicate combining a non-zero 256-bit positive trigram
/// Bloom mask with 2 or more `StringMatchPredicate`s evaluated in a single `HeaderPage` pass (`RM-100`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedDescriptionPredicate {
    pub preds: Vec<StringMatchPredicate>,
    pub required_bloom: pvault_storage::metadata::HeaderPageTrigramBloom256,
}

impl StringMatchPredicate {
    /// Splits inline negation (`!=`, `!^=`, `!~=`, `NOT IN`) into `(positive_predicate, is_negated)`.
    #[inline]
    #[must_use]
    pub fn split_negation(&self) -> (Self, bool) {
        match self {
            Self::Exact {
                pattern,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Exact {
                    pattern: pattern.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::Prefix {
                prefix,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Prefix {
                    prefix: prefix.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::Contains {
                needle,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::Contains {
                    needle: needle.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Negated,
            } => (
                Self::InSet {
                    values: values.clone(),
                    polarity: PredicatePolarity::Positive,
                },
                true,
            ),
            other => (other.clone(), false),
        }
    }

    /// Returns the 256-bit positive ASCII trigram Bloom filter mask required for any candidate
    /// string to satisfy `self` (`HeaderPageTrigramBloom256::ZERO` for negated predicates or `< 3` byte needles).
    #[must_use]
    pub fn positive_trigram_bloom_256(
        &self,
    ) -> pvault_storage::metadata::HeaderPageTrigramBloom256 {
        use pvault_storage::metadata::{HeaderPageTrigramBloom256, ascii_upper_trigram_mask_256};

        match self {
            Self::Exact {
                pattern: pat,
                polarity: PredicatePolarity::Positive,
            }
            | Self::Prefix {
                prefix: pat,
                polarity: PredicatePolarity::Positive,
            }
            | Self::Contains {
                needle: pat,
                polarity: PredicatePolarity::Positive,
            } => ascii_upper_trigram_mask_256(pat.as_bytes()),
            Self::InSet {
                values,
                polarity: PredicatePolarity::Positive,
            } => {
                let Some((first, rest)) = values.split_first() else {
                    return HeaderPageTrigramBloom256::ZERO;
                };
                let mut mask = ascii_upper_trigram_mask_256(first.as_bytes());
                for val in rest {
                    mask.intersect_with(ascii_upper_trigram_mask_256(val.as_bytes()));
                }
                mask
            }
            _ => HeaderPageTrigramBloom256::ZERO,
        }
    }

    /// Evaluates this string predicate against `candidate` (ASCII case-insensitive).
    #[must_use]
    pub fn matches_str(&self, candidate: &str) -> bool {
        match self {
            Self::Exact { pattern, polarity } => {
                polarity.apply(candidate.eq_ignore_ascii_case(pattern))
            }
            Self::Prefix { prefix, polarity } => {
                let hit = candidate.len() >= prefix.len()
                    && candidate[..prefix.len()].eq_ignore_ascii_case(prefix);
                polarity.apply(hit)
            }
            Self::Contains { needle, polarity } => {
                let n_bytes = needle.as_bytes();
                let h_bytes = candidate.as_bytes();
                let hit = if let Some((&first, rest)) = n_bytes.split_first() {
                    if n_bytes.len() > h_bytes.len() {
                        false
                    } else {
                        let last_start = h_bytes.len() - n_bytes.len();
                        let lo = first.to_ascii_lowercase();
                        let hi = first.to_ascii_uppercase();
                        memchr::memchr2_iter(lo, hi, &h_bytes[..=last_start]).any(|pos| {
                            h_bytes[pos + 1..pos + 1 + rest.len()].eq_ignore_ascii_case(rest)
                        })
                    }
                } else {
                    true
                };
                polarity.apply(hit)
            }
            Self::InSet { values, polarity } => {
                let hit = values.iter().any(|v| candidate.eq_ignore_ascii_case(v));
                polarity.apply(hit)
            }
        }
    }

    /// Inverts this string match predicate (`!(self.matches_str(s))`).
    #[must_use]
    pub fn invert(&self) -> Self {
        match self {
            Self::Exact { pattern, polarity } => Self::Exact {
                pattern: pattern.clone(),
                polarity: polarity.invert(),
            },
            Self::Prefix { prefix, polarity } => Self::Prefix {
                prefix: prefix.clone(),
                polarity: polarity.invert(),
            },
            Self::Contains { needle, polarity } => Self::Contains {
                needle: needle.clone(),
                polarity: polarity.invert(),
            },
            Self::InSet { values, polarity } => Self::InSet {
                values: values.clone(),
                polarity: polarity.invert(),
            },
        }
    }
}

/// Closed 11-variant `.p3d` numeric structural metric (`Option<Structure3dMetric>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Structure3dMetric {
    /// State 0 predicted mean `pLDDT` confidence score (`0..=100`, predicted structures only).
    Plddt = 1,
    /// Experimental structure resolution in Ångströms (`> 0.0`, e.g. `2.0`).
    Resolution = 2,
    /// Number of stored 3D conformations for the chain (`>= 1`).
    Conformations = 3,
    /// Percentage (`0.0..=100.0`) of State 0 residues in $\alpha$-helix (`SecondaryStructure::Helix`).
    HelixPct = 4,
    /// Percentage (`0.0..=100.0`) of State 0 residues in $\beta$-sheet (`SecondaryStructure::Sheet`).
    SheetPct = 5,
    /// Percentage (`0.0..=100.0`) of State 0 residues in loop/turn/coil (`SecondaryStructure::Loop | Turn`).
    CoilPct = 6,
    /// Active hinge residue count between State 0 and State 1 (`POPCNT` of `active_residue_mask`, `0` if `conf_count < 2`).
    HingeResidues = 7,
    /// Reconstructed 3D backbone RMSD in Ångströms between State 0 and State 1 (`0.0` if `conf_count < 2`).
    HingeRmsd = 8,
    /// State 0 predicted minimum per-residue `pLDDT` confidence score (`0..=100`, predicted structures only).
    MinPlddt = 9,
    /// State 0 experimental mean Debye-Waller $B$-factor in $\text{\AA}^2$ (`0.5..=127.5`, experimental X-ray/cryo-EM only).
    BFactor = 10,
    /// State 0 experimental maximum per-residue Debye-Waller $B$-factor in $\text{\AA}^2$ (`0.5..=127.5`, experimental X-ray/cryo-EM only).
    MaxBFactor = 11,
}

impl Structure3dMetric {
    /// Returns the short-circuit evaluation priority within Tier 3B (`1..=5`, lower is cheaper).
    #[inline]
    #[must_use]
    pub const fn eval_priority(self) -> u8 {
        match self {
            Self::Plddt
            | Self::MinPlddt
            | Self::BFactor
            | Self::MaxBFactor
            | Self::Resolution
            | Self::Conformations
            | Self::HelixPct
            | Self::SheetPct
            | Self::CoilPct => 1,
            Self::HingeResidues => 3,
            Self::HingeRmsd => 5,
        }
    }
}

const _: () = assert!(core::mem::size_of::<Structure3dMetric>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Structure3dMetric>>() == 1);

/// Maximum number of ordered steps allowed in a single [`ArchPattern`] (`INV-PDOM-PROTEIN-CSR`).
pub const MAX_ARCH_STEPS: usize = 8;

/// Default minimum residue gap (`next.env_start as i32 - prev.env_end as i32`) allowed between
/// consecutive N-to-C domain architecture steps when using `~` or `->` (`-32` residues to tolerate
/// minor Pfam HMM envelope overlaps).
pub const DEFAULT_ARCH_MIN_LINKER_GAP: i32 = -32;

/// Target selector for a single step in an ordered [`ArchPattern`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchTarget {
    /// Any Pfam domain (`*` wildcard step).
    Wildcard,
    /// Specific Pfam family accession (`PF00017`) or short name (`SH2`).
    Family(String),
}

/// Single step in an N-to-C ordered domain architecture chain (`INV-PDOM-PROTEIN-CSR`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchStep {
    /// Family selector (`PF00017`, `SH2`, or `*`).
    pub target: ArchTarget,
    /// Minimum repetition count (`0` only for unquantified `*` wildcard steps).
    pub min_rep: u8,
    /// Maximum repetition count (`>= min_rep`, up to `u8::MAX` for unquantified `*` wildcard steps).
    pub max_rep: u8,
    /// Minimum residue gap (`next.env_start as i32 - prev.env_end as i32`) from the preceding
    /// matched domain step (`-32` default).
    pub min_linker_gap: i32,
    /// Maximum residue gap from the preceding matched domain step (`i32::MAX` default).
    pub max_linker_gap: i32,
}

/// Compiled N-to-C domain architecture query (`WHERE arch = 'SH2~SH3~Pkinase'`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchPattern {
    /// Ordered N-to-C architecture steps (`1..=8`).
    pub steps: Vec<ArchStep>,
    /// Original raw pattern string for diagnostics.
    pub raw: String,
    /// Match polarity (`Positive` or `Negated`).
    pub polarity: PredicatePolarity,
}

impl ArchPattern {
    /// Inverts the polarity of this architecture pattern (`Positive <-> Negated`).
    #[must_use]
    pub fn invert(&self) -> Self {
        Self {
            steps: self.steps.clone(),
            raw: self.raw.clone(),
            polarity: self.polarity.invert(),
        }
    }

    /// Parses an N-to-C domain architecture syntax string (`PF00017~PF00018~PF00069`,
    /// `SH2 -> SH3 -> Pkinase`, `PF00017-[5..50]->PF00069`, `SH2~*~Pkinase`, `WD40{4,8}`).
    pub fn parse(raw: &str, polarity: PredicatePolarity) -> anyhow::Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Empty domain architecture pattern");
        }
        let mut rem = trimmed;
        let mut steps = Vec::with_capacity(4);
        let mut min_gap = DEFAULT_ARCH_MIN_LINKER_GAP;
        let mut max_gap = i32::MAX;

        loop {
            let (after_step, step) = parse_arch_step_token(rem, min_gap, max_gap, trimmed)?;
            steps.push(step);
            if steps.len() > MAX_ARCH_STEPS {
                anyhow::bail!(
                    "Domain architecture pattern '{trimmed}' exceeds maximum of {MAX_ARCH_STEPS} steps"
                );
            }
            rem = after_step.trim_start();
            if rem.is_empty() {
                break;
            }
            let (after_sep, next_min, next_max) = parse_arch_separator(rem, trimmed)?;
            rem = after_sep.trim_start();
            if rem.is_empty() {
                anyhow::bail!("Trailing separator in domain architecture pattern '{trimmed}'");
            }
            min_gap = next_min;
            max_gap = next_max;
        }

        if !steps.iter().any(|s| s.min_rep >= 1) {
            anyhow::bail!(
                "Domain architecture pattern '{trimmed}' must contain at least one mandatory domain step"
            );
        }

        Ok(Self {
            steps,
            raw: trimmed.to_owned(),
            polarity,
        })
    }
}

fn parse_arch_separator<'a>(rem: &'a str, raw: &str) -> anyhow::Result<(&'a str, i32, i32)> {
    let s = rem.trim_start();
    if let Some(rest) = s.strip_prefix("->") {
        return Ok((rest, DEFAULT_ARCH_MIN_LINKER_GAP, i32::MAX));
    }
    if let Some(after_open) = s.strip_prefix("~[") {
        let (after_close, lo, hi) = parse_arch_bracket_gap(after_open, raw)?;
        let after_close_trimmed = after_close.trim_start();
        let rest = after_close_trimmed
            .strip_prefix("->")
            .or_else(|| after_close_trimmed.strip_prefix('~'))
            .unwrap_or(after_close_trimmed);
        return Ok((rest, lo, hi));
    }
    if let Some(rest) = s.strip_prefix('~') {
        return Ok((rest, DEFAULT_ARCH_MIN_LINKER_GAP, i32::MAX));
    }
    if let Some(after_open) = s.strip_prefix("-[") {
        let (after_close, lo, hi) = parse_arch_bracket_gap(after_open, raw)?;
        let after_close_trimmed = after_close.trim_start();
        let Some(rest) = after_close_trimmed
            .strip_prefix("->")
            .or_else(|| after_close_trimmed.strip_prefix('~'))
        else {
            anyhow::bail!(
                "Expected '->' or '~' after linker gap bounds '[...]' in domain architecture pattern '{raw}'"
            );
        };
        return Ok((rest, lo, hi));
    }
    anyhow::bail!(
        "Expected '~', '->', or '-[min..max]->' separator in domain architecture pattern '{raw}', found '{s}'"
    )
}

fn parse_arch_bracket_gap<'a>(
    after_open: &'a str,
    raw: &str,
) -> anyhow::Result<(&'a str, i32, i32)> {
    let Some(close_idx) = after_open.find(']') else {
        anyhow::bail!("Unclosed '[' in linker gap bounds for architecture pattern '{raw}'");
    };
    let inner = after_open[..close_idx].trim();
    let after_close = &after_open[close_idx + 1..];
    let (lo_s, hi_s) = inner
        .split_once("..=")
        .or_else(|| inner.split_once(".."))
        .or_else(|| inner.split_once(','))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid linker gap bounds '[{inner}]' in architecture pattern '{raw}' (expected '[min..max]')"
            )
        })?;
    let lo: i32 = lo_s.trim().parse().map_err(|_| {
        anyhow::anyhow!("Invalid minimum linker gap '{lo_s}' in architecture pattern '{raw}'")
    })?;
    let hi: i32 = hi_s.trim().parse().map_err(|_| {
        anyhow::anyhow!("Invalid maximum linker gap '{hi_s}' in architecture pattern '{raw}'")
    })?;
    if lo > hi {
        anyhow::bail!(
            "Invalid linker gap bounds '[{inner}]' in architecture pattern '{raw}': min ({lo}) > max ({hi})"
        );
    }
    Ok((after_close, lo, hi))
}

fn parse_arch_step_token<'a>(
    rem: &'a str,
    min_linker_gap: i32,
    max_linker_gap: i32,
    raw: &str,
) -> anyhow::Result<(&'a str, ArchStep)> {
    let s = rem.trim_start();
    let (target, after_target) = if let Some(rest) = s.strip_prefix('*') {
        (ArchTarget::Wildcard, rest)
    } else {
        let bytes = s.as_bytes();
        let mut end = 0usize;
        while end < bytes.len() {
            let b = bytes[end];
            if b == b'-' && (s[end..].starts_with("->") || s[end..].starts_with("-[")) {
                break;
            }
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'|') {
                end += 1;
            } else {
                break;
            }
        }
        if end == 0 || s[..end].split('|').any(|part| part.trim().is_empty()) {
            anyhow::bail!(
                "Expected Pfam family accession/name or '*' in architecture pattern '{raw}', found '{s}'"
            );
        }
        (ArchTarget::Family(s[..end].to_owned()), &s[end..])
    };

    let after_trimmed = after_target.trim_start();
    let (rest, min_rep, max_rep) = if let Some(after_brace) = after_trimmed.strip_prefix('{') {
        parse_arch_quantifier(after_brace, raw)?
    } else {
        match target {
            ArchTarget::Wildcard => (after_target, 0, u8::MAX),
            ArchTarget::Family(_) => (after_target, 1, 1),
        }
    };

    Ok((
        rest,
        ArchStep {
            target,
            min_rep,
            max_rep,
            min_linker_gap,
            max_linker_gap,
        },
    ))
}

fn parse_arch_quantifier<'a>(after_brace: &'a str, raw: &str) -> anyhow::Result<(&'a str, u8, u8)> {
    let Some(close_idx) = after_brace.find('}') else {
        anyhow::bail!("Unclosed '{{' quantifier in architecture pattern '{raw}'");
    };
    let inner = after_brace[..close_idx].trim();
    let rest = &after_brace[close_idx + 1..];
    if let Some((lo_s, hi_s)) = inner
        .split_once(',')
        .or_else(|| inner.split_once("..="))
        .or_else(|| inner.split_once(".."))
    {
        let lo: u8 = lo_s
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid repetition lower bound '{lo_s}' in '{raw}'"))?;
        let hi: u8 = hi_s
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid repetition upper bound '{hi_s}' in '{raw}'"))?;
        if hi == 0 || lo > hi {
            anyhow::bail!(
                "Invalid repetition quantifier '{{{inner}}}' in '{raw}' (expected min <= max and max >= 1)"
            );
        }
        Ok((rest, lo, hi))
    } else {
        let exact: u8 = inner
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid repetition count '{{{inner}}}' in '{raw}'"))?;
        if exact == 0 {
            anyhow::bail!("Repetition count '{{0}}' is not valid in architecture pattern '{raw}'");
        }
        Ok((rest, exact, exact))
    }
}

/// Execution routing strategy for a [`FieldPredicate`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PredEvalRoute {
    /// Direct Tier-0 index/bitmap lookup (`TaxId`, `Clade`, `Species`, `FamilyId`, `FamilyName`,
    /// `ClusterId`, `SeqId`, `Accession`, `Gene`, `Pe`, `Reviewed`, `Has3d`, `Tier`, `DomainArch`).
    Tier0Direct = 1,
    /// Multi-pass fused `AND` pipeline (`FusedAndPlan`: Tier 1, Tier 2, Tier 3A, Tier 3B).
    FusedPipeline = 2,
}

const _: () = assert!(core::mem::size_of::<Option<PredEvalRoute>>() == 1);

/// Cohesive N/C-terminal polypeptide sub-window biophysical predicate (`INV-SWAR-TERMINAL-BIOPHYS-1`).
#[derive(Clone, Debug, PartialEq)]
pub struct TerminalWindowPredicate {
    pub terminus: TerminusKind,
    pub metric: TerminalMetricKind,
    pub window_len: u8,
    pub bounds: NumericPredicate<f32>,
}

impl TerminalWindowPredicate {
    /// Evaluates this predicate against precomputed [`pvault_core::biophysics::TerminalBiophysMetrics`].
    #[inline]
    #[must_use]
    pub fn matches_metrics(&self, m: pvault_core::biophysics::TerminalBiophysMetrics) -> bool {
        self.bounds.matches_f32(m.metric_value(self.metric))
    }

    /// Evaluates this predicate directly on a 5-bit packed sequence slice of length `seq_len` (`0` heap allocations).
    #[inline]
    #[must_use]
    pub fn matches_packed(&self, packed_seq: &[u8], seq_len: usize) -> bool {
        let m = pvault_core::biophysics::eval_terminal_biophysics_packed(
            packed_seq,
            seq_len,
            self.terminus,
            self.window_len,
        );
        self.matches_metrics(m)
    }

    /// Evaluates this predicate directly on a 5-bit packed `.p3d` residue slice (`0` heap allocations).
    #[inline]
    #[must_use]
    pub fn matches_p3d_residue_slice(
        &self,
        slice: pvault_storage::p3d::P3dResidueSlice<'_>,
    ) -> bool {
        let m = match slice {
            pvault_storage::p3d::P3dResidueSlice::FullChainPacked { packed_5bit, len } => {
                pvault_core::biophysics::eval_terminal_biophysics_packed(
                    packed_5bit,
                    usize::from(len),
                    self.terminus,
                    self.window_len,
                )
            }
            pvault_storage::p3d::P3dResidueSlice::SubChainWindow {
                packed_5bit,
                chain_len,
                start_0based,
                slice_len,
            } => pvault_core::biophysics::eval_terminal_biophysics_subwindow(
                pvault_core::biophysics::PackedSubwindowSlice {
                    packed_seq: packed_5bit,
                    chain_len: usize::from(chain_len),
                    start_0based: usize::from(start_0based),
                    slice_len: usize::from(slice_len),
                },
                self.terminus,
                self.window_len,
            ),
        };
        self.matches_metrics(m)
    }

    /// Evaluates this predicate on an unpacked `&[pvault_core::types::Residue]` sequence slice.
    #[inline]
    #[must_use]
    pub fn matches_residues(&self, seq: &[pvault_core::types::Residue]) -> bool {
        let m = pvault_core::biophysics::eval_terminal_biophysics_residues(
            seq,
            self.terminus,
            self.window_len,
        );
        self.matches_metrics(m)
    }

    /// Evaluates this predicate directly on a 5-bit packed sequence slice gated by biological
    /// [`pvault_core::types::SequenceTermini`] intactness (`INV-TERMINUS-PREDICATE-GUARD-1`).
    ///
    /// When `!termini.has_terminus(self.terminus)`, raw `self` evaluates to `false` prior to any
    /// outer `NOT (...)` boolean negation (`A OR NOT A == U`).
    #[inline]
    #[must_use]
    pub fn matches_packed_with_termini(
        &self,
        packed_seq: &[u8],
        seq_len: usize,
        termini: pvault_core::types::SequenceTermini,
    ) -> bool {
        self.terminus.is_intact_in(termini) && self.matches_packed(packed_seq, seq_len)
    }

    /// Evaluates this predicate directly on a 5-bit packed `.p3d` residue slice gated by the
    /// `.pvault` sequence's [`pvault_core::types::SequenceTermini`] (`INV-TERMINUS-PREDICATE-GUARD-1`).
    #[inline]
    #[must_use]
    pub fn matches_p3d_residue_slice_with_termini(
        &self,
        slice: pvault_storage::p3d::P3dResidueSlice<'_>,
        termini: pvault_core::types::SequenceTermini,
    ) -> bool {
        self.terminus.is_intact_in(termini) && self.matches_p3d_residue_slice(slice)
    }

    /// Evaluates this predicate on an unpacked `&[pvault_core::types::Residue]` sequence slice gated
    /// by biological [`pvault_core::types::SequenceTermini`] intactness (`INV-TERMINUS-PREDICATE-GUARD-1`).
    #[inline]
    #[must_use]
    pub fn matches_residues_with_termini(
        &self,
        seq: &[pvault_core::types::Residue],
        termini: pvault_core::types::SequenceTermini,
    ) -> bool {
        self.terminus.is_intact_in(termini) && self.matches_residues(seq)
    }
}

/// Closed sum type of all filterable fields across Cost Tiers 0–3B.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldPredicate {
    // --- Tier 0: Index & Bitmap Operations ---
    TaxId(NumericPredicate<TaxId>),
    Clade {
        selectors: Vec<pvault_storage::taxonomy::CladeSelector>,
        polarity: PredicatePolarity,
    },
    Species(StringMatchPredicate),
    FamilyId(NumericPredicate<u32>),
    FamilyName(StringMatchPredicate),
    ClusterId(NumericPredicate<ClusterId>),
    SeqId(NumericPredicate<SeqId>),
    Accession(StringMatchPredicate),
    Gene(StringMatchPredicate),
    Pe(NumericPredicate<u8>),
    Reviewed(bool),
    Has3d(ConformationFilter),
    Tier {
        tiers: Vec<PfamTier>,
        polarity: PredicatePolarity,
    },
    Description(StringMatchPredicate),
    DescriptionFused(FusedDescriptionPredicate),
    DomainArch(ArchPattern),
    Ec(StringMatchPredicate),
    Location {
        locations: Vec<SubcellularLocation>,
        polarity: PredicatePolarity,
    },

    // --- Tier 1: ClusterDir & CentroidEntropyArena ---
    ClusterSize(NumericPredicate<u32>),
    CentroidLen(NumericPredicate<u16>),
    ConservedPct(NumericPredicate<f32>),

    // --- Tier 2: SeqDir RawSeqEntry ---
    SeqLen(NumericPredicate<u16>),
    PctId(NumericPredicate<Percentage>),
    Cov(NumericPredicate<Percentage>),
    IsCentroid(bool),

    // --- Tier 3B: .p3d 3D Structural, 3Di Motif, Secondary Structure & Hinge Dynamics ---
    StructureSource {
        sources: Vec<StructureSource>,
        polarity: PredicatePolarity,
    },
    StructureLicense {
        licenses: Vec<LicenseKind>,
        polarity: PredicatePolarity,
    },
    StructureCofactor {
        cofactors: Vec<CofactorCode>,
        wildcard_any: bool,
        polarity: PredicatePolarity,
    },
    Structure3diMotif {
        pattern: Box<PrositePattern>,
        raw: String,
        polarity: PredicatePolarity,
    },
    Structure3d {
        metric: Structure3dMetric,
        pred: NumericPredicate<f32>,
    },
    StructureConstellation {
        spec: Box<ConstellationSpec>,
        raw: String,
        polarity: PredicatePolarity,
    },

    // --- Tier 3A: 1D Biophysical Properties, Terminus Integrity & PROSITE Sequence Motifs ---
    Biophysics1d {
        metric: BiophysicsMetric,
        pred: NumericPredicate<f32>,
    },
    TmHelices(NumericPredicate<u8>),
    HasSignalPeptide(bool),
    CoiledCoils(NumericPredicate<u8>),
    LongestIdr(NumericPredicate<u16>),
    HasIntactNTerm(bool),
    HasIntactCTerm(bool),
    TerminalBiophysics(TerminalWindowPredicate),
    PrositeMotif {
        pattern: Box<PrositePattern>,
        raw: String,
        polarity: PredicatePolarity,
    },
}

impl FieldPredicate {
    /// Returns the execution cost tier for this field predicate.
    #[inline]
    #[must_use]
    pub const fn cost_tier(&self) -> EvalCostTier {
        match self {
            Self::TaxId(_)
            | Self::Clade { .. }
            | Self::Species(_)
            | Self::FamilyId(_)
            | Self::FamilyName(_)
            | Self::ClusterId(_)
            | Self::SeqId(_)
            | Self::Accession(_)
            | Self::Gene(_)
            | Self::Pe(_)
            | Self::Reviewed(_)
            | Self::Has3d(_)
            | Self::Tier { .. }
            | Self::Description(_)
            | Self::DescriptionFused(_)
            | Self::DomainArch(_)
            | Self::Ec(_)
            | Self::Location { .. } => EvalCostTier::Tier0IndexBitmap,
            Self::ClusterSize(_) | Self::CentroidLen(_) | Self::ConservedPct(_) => {
                EvalCostTier::Tier1ClusterDir
            }
            Self::SeqLen(_) | Self::PctId(_) | Self::Cov(_) | Self::IsCentroid(_) => {
                EvalCostTier::Tier2SeqDir
            }
            Self::StructureSource { .. }
            | Self::StructureLicense { .. }
            | Self::StructureCofactor { .. }
            | Self::Structure3diMotif { .. }
            | Self::Structure3d { .. }
            | Self::StructureConstellation { .. } => EvalCostTier::Tier3BStructure3D,
            Self::Biophysics1d { .. }
            | Self::TmHelices(_)
            | Self::HasSignalPeptide(_)
            | Self::CoiledCoils(_)
            | Self::LongestIdr(_)
            | Self::HasIntactNTerm(_)
            | Self::HasIntactCTerm(_)
            | Self::TerminalBiophysics(_)
            | Self::PrositeMotif { .. } => EvalCostTier::Tier3ABiophysics1D,
        }
    }

    /// Returns the execution routing strategy (`Tier0Direct` vs `FusedPipeline`) for this predicate (`ARCH-1`).
    #[inline]
    #[must_use]
    pub const fn eval_route(&self) -> PredEvalRoute {
        match self.cost_tier() {
            EvalCostTier::Tier0IndexBitmap => PredEvalRoute::Tier0Direct,
            EvalCostTier::Tier1ClusterDir
            | EvalCostTier::Tier2SeqDir
            | EvalCostTier::Tier3ABiophysics1D
            | EvalCostTier::Tier3BStructure3D => PredEvalRoute::FusedPipeline,
        }
    }

    /// Returns the short-circuit evaluation priority within Tier 3B (`1..=5`, lower is cheaper).
    #[inline]
    #[must_use]
    pub const fn p3d_eval_priority(&self) -> u8 {
        match self {
            Self::StructureSource { .. }
            | Self::StructureLicense { .. }
            | Self::StructureCofactor { .. } => 1,
            Self::Structure3diMotif { .. } => 2,
            Self::Structure3d { metric, .. } => metric.eval_priority(),
            Self::StructureConstellation { .. } => 5,
            _ => 255,
        }
    }

    /// Attempts to invert `self` (`NOT pred -> pred_inverted`) if and only if the predicate is
    /// total and non-nullable (`INV-OPT-NNF-TOTAL-INVERSION`):
    /// - `SeqLen`, `CentroidLen`, `ClusterSize`, `ClusterId`, `SeqId`, `IsCentroid`, `Has3d` (`With3dEnsemble <-> Without3dEnsemble`),
    /// - `Species`, `FamilyName`, `PrositeMotif`, and `Accession` (`Exact`, `Prefix`, `InSet` via `apply_polarity_bitmap`; `Contains` via `matches_str`).
    ///
    /// Returns `None` for nullable/optional fields (`TaxId`, `FamilyId`), multi-chain existential `.p3d`
    /// predicates (`StructureSource`, `Structure3diMotif`, `Structure3d`), `f32`-tolerance predicates
    /// (`ConservedPct`, `Biophysics1d`), and `PctId`/`Cov`.
    #[must_use]
    pub fn try_invert_total(&self) -> Option<Self> {
        match self {
            Self::SeqLen(np) => Some(Self::SeqLen(np.invert_ord())),
            Self::CentroidLen(np) => Some(Self::CentroidLen(np.invert_ord())),
            Self::ClusterSize(np) => Some(Self::ClusterSize(np.invert_ord())),
            Self::ClusterId(np) => Some(Self::ClusterId(np.invert_ord())),
            Self::SeqId(np) => Some(Self::SeqId(np.invert_ord())),
            Self::IsCentroid(want) => Some(Self::IsCentroid(!want)),
            Self::Reviewed(want) => Some(Self::Reviewed(!want)),
            Self::Has3d(cf) => {
                let inv = match cf {
                    ConformationFilter::With3dEnsemble => ConformationFilter::Without3dEnsemble,
                    ConformationFilter::Without3dEnsemble => ConformationFilter::With3dEnsemble,
                };
                Some(Self::Has3d(inv))
            }
            Self::Species(sp) => Some(Self::Species(sp.invert())),
            Self::FamilyName(sp) => Some(Self::FamilyName(sp.invert())),
            Self::Accession(sp) => Some(Self::Accession(sp.invert())),
            Self::Gene(sp) => Some(Self::Gene(sp.invert())),
            Self::Description(sp) => Some(Self::Description(sp.invert())),
            Self::Clade {
                selectors,
                polarity,
            } => Some(Self::Clade {
                selectors: selectors.clone(),
                polarity: polarity.invert(),
            }),
            Self::Tier { tiers, polarity } => Some(Self::Tier {
                tiers: tiers.clone(),
                polarity: polarity.invert(),
            }),
            Self::DomainArch(pat) => Some(Self::DomainArch(pat.invert())),
            Self::Ec(sp) => Some(Self::Ec(sp.invert())),
            Self::Location {
                locations,
                polarity,
            } => Some(Self::Location {
                locations: locations.clone(),
                polarity: polarity.invert(),
            }),
            Self::PrositeMotif {
                pattern,
                raw,
                polarity,
            } => Some(Self::PrositeMotif {
                pattern: pattern.clone(),
                raw: raw.clone(),
                polarity: polarity.invert(),
            }),
            Self::TmHelices(np) => Some(Self::TmHelices(np.invert_ord())),
            Self::HasSignalPeptide(want) => Some(Self::HasSignalPeptide(!want)),
            Self::CoiledCoils(np) => Some(Self::CoiledCoils(np.invert_ord())),
            Self::LongestIdr(np) => Some(Self::LongestIdr(np.invert_ord())),
            Self::HasIntactNTerm(want) => Some(Self::HasIntactNTerm(!want)),
            Self::HasIntactCTerm(want) => Some(Self::HasIntactCTerm(!want)),
            _ => None,
        }
    }
}

/// Closed Recursive Algebraic Data Type representing a parsed `WHERE` boolean filter expression.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum FilterExpr {
    /// Unconstrained universe (`0..num_seqs`).
    #[default]
    All,
    /// Statically unsatisfiable empty set (`\emptyset`), short-circuiting evaluation in $O(1)$ time.
    Empty,
    /// Atomic field predicate (Tiers 0–3B).
    Pred(FieldPredicate),
    /// Symbolic MCP session handle reference (`@h_0001`, stored normalized as `"h_0001"`).
    Handle(String),
    /// Resolved in-memory `RoaringBitmap` (substituted from `Handle` or programmatic pre-filtering).
    Bitmap(RoaringBitmap),
    /// Cluster-wide expansion operator `clusters_of(expr)`: expands the inner sequence bitmap
    /// to all complete clusters `[first_seq_id .. first_seq_id + member_count)` containing any match.
    ClustersOf(Box<FilterExpr>),
    /// Sequence-level complement `NOT expr` (`universe - eval(expr)`).
    Not(Box<FilterExpr>),
    /// Conjunction `expr_1 AND expr_2 AND ...` (evaluated in ascending `EvalCostTier` order).
    And(Vec<FilterExpr>),
    /// Disjunction `expr_1 OR expr_2 OR ...`.
    Or(Vec<FilterExpr>),
}

impl FilterExpr {
    /// Returns `true` if this expression is the unconstrained [`FilterExpr::All`].
    #[inline]
    #[must_use]
    pub const fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    /// Returns `true` if this expression is the statically unsatisfiable [`FilterExpr::Empty`].
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Computes the maximum [`EvalCostTier`] required by this expression subtree.
    #[must_use]
    pub fn max_cost_tier(&self) -> EvalCostTier {
        match self {
            Self::All | Self::Empty | Self::Handle(_) | Self::Bitmap(_) => {
                EvalCostTier::Tier0IndexBitmap
            }
            Self::Pred(p) => p.cost_tier(),
            Self::ClustersOf(inner) | Self::Not(inner) => inner.max_cost_tier(),
            Self::And(children) | Self::Or(children) => children
                .iter()
                .map(Self::max_cost_tier)
                .max()
                .unwrap_or(EvalCostTier::Tier0IndexBitmap),
        }
    }

    /// Combines `self` and `other` with logical `AND`, flattening nested `And` nodes and eliding `All`.
    #[must_use]
    pub fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Empty, _) | (_, Self::Empty) => Self::Empty,
            (Self::All, rhs) => rhs,
            (lhs, Self::All) => lhs,
            (Self::And(mut a), Self::And(b)) => {
                a.extend(b);
                Self::And(a)
            }
            (Self::And(mut a), rhs) => {
                a.push(rhs);
                Self::And(a)
            }
            (lhs, Self::And(mut b)) => {
                b.insert(0, lhs);
                Self::And(b)
            }
            (lhs, rhs) => Self::And(vec![lhs, rhs]),
        }
    }

    /// Combines `self` and `other` with logical `OR`, flattening nested `Or` nodes.
    #[must_use]
    pub fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::All, _) | (_, Self::All) => Self::All,
            (Self::Empty, rhs) => rhs,
            (lhs, Self::Empty) => lhs,
            (Self::Or(mut a), Self::Or(b)) => {
                a.extend(b);
                Self::Or(a)
            }
            (Self::Or(mut a), rhs) => {
                a.push(rhs);
                Self::Or(a)
            }
            (lhs, Self::Or(mut b)) => {
                b.insert(0, lhs);
                Self::Or(b)
            }
            (lhs, rhs) => Self::Or(vec![lhs, rhs]),
        }
    }

    /// Negates `self` (`NOT self`).
    #[must_use]
    pub fn negated(self) -> Self {
        match self {
            Self::All => Self::Empty,
            Self::Empty => Self::All,
            Self::Not(inner) => *inner,
            other => Self::Not(Box::new(other)),
        }
    }

    /// Resolves all symbolic `@h_xxxx` [`FilterExpr::Handle`] nodes in the AST into [`FilterExpr::Bitmap`]
    /// using the supplied `resolver` closure prior to query evaluation.
    pub fn resolve_handles<F>(&self, resolver: &mut F) -> anyhow::Result<Self>
    where
        F: FnMut(&str) -> anyhow::Result<RoaringBitmap>,
    {
        match self {
            Self::All => Ok(Self::All),
            Self::Empty => Ok(Self::Empty),
            Self::Pred(p) => Ok(Self::Pred(p.clone())),
            Self::Bitmap(bm) => Ok(Self::Bitmap(bm.clone())),
            Self::Handle(h) => {
                let bm = resolver(h)?;
                Ok(Self::Bitmap(bm))
            }
            Self::ClustersOf(inner) => {
                Ok(Self::ClustersOf(Box::new(inner.resolve_handles(resolver)?)))
            }
            Self::Not(inner) => Ok(Self::Not(Box::new(inner.resolve_handles(resolver)?))),
            Self::And(children) => {
                let mut resolved = Vec::with_capacity(children.len());
                for c in children {
                    resolved.push(c.resolve_handles(resolver)?);
                }
                Ok(Self::And(resolved))
            }
            Self::Or(children) => {
                let mut resolved = Vec::with_capacity(children.len());
                for c in children {
                    resolved.push(c.resolve_handles(resolver)?);
                }
                Ok(Self::Or(resolved))
            }
        }
    }
}

/// Controls whether [`FilterPageRequest`] computes summary length-bucket and top-taxon/superkingdom histograms
/// during [`crate::service::VaultService::build_filter_report_from_bitmap_with_cluster_count`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterHistogramPolicy {
    /// Compute length-bucket, top-taxa, and top-superkingdom histograms (default for Web UI, CLI, and `include: ["histograms"]`).
    #[default]
    IncludeHistograms = 1,
    /// Skip histogram computation (`[0; LengthBucket::COUNT]`, empty `top_tax_ids` and `top_superkingdoms`) when the caller does not project them.
    SkipHistograms = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FilterHistogramPolicy>>() == 1);

/// Controls whether Phase 2 page materialization decompresses 128-sequence `.pvpack` `HeaderPage`s
/// to populate `FilteredSeqRecordDto::description` or resolves `accession` directly from hot
/// Section 4 `acc_bucket_arena` (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterDescriptionPolicy {
    /// Decompress the header page to populate both `accession` and `description` (default).
    #[default]
    IncludeDescription = 1,
    /// Resolve `accession` directly from hot Section 4 (`get_accession`) and set `description` to `""`,
    /// avoiding `.pvpack` `HeaderPage` decompression.
    SkipDescription = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FilterDescriptionPolicy>>() == 1);

/// Controls how Phase 2 page materialization populates `FilteredSeqRecordDto::biophysics`
/// (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterBiophysicsMode {
    /// Populate `BiophysicsSummaryDto` in $O(1)$ directly from hot Section 6 `SoaBiophysView` quantized
    /// columns (`BiophysicsSummaryDto::from_soa_quantized`) without touching `.pvpack` `DeltaArena`
    /// when `!sort.requires_materialized_refinement()` (automatically upgrades to exact residue decode
    /// when `sort.requires_materialized_refinement()` is `true` or Section 6 is absent).
    #[default]
    SoaQuantizedFast = 1,
    /// Always reconstruct exact member residue sequences from `.pvpack` `DeltaArena` / `.p3d` and compute
    /// exact residue-level `BiophysicsSummaryDto` even when `!sort.requires_materialized_refinement()`.
    ExactResidueDecode = 2,
}

const _: () = assert!(core::mem::size_of::<Option<FilterBiophysicsMode>>() == 1);

/// Cohesive Phase 2 record projection configuration for [`FilterPageRequest`] (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FilterRecordProjection {
    #[serde(default)]
    pub description: FilterDescriptionPolicy,
    #[serde(default)]
    pub biophysics: FilterBiophysicsMode,
}

impl FilterRecordProjection {
    /// Standard interactive projection: includes `description` (with coalesced `.pvpack` `HeaderPage`
    /// `MADV_WILLNEED` prefetching) and uses $O(1)$ `SoaBiophysView` quantized biophysics unless
    /// `sort.requires_materialized_refinement()` requires exact residue-decoded tie-breaking.
    pub const FULL: Self = Self {
        description: FilterDescriptionPolicy::IncludeDescription,
        biophysics: FilterBiophysicsMode::SoaQuantizedFast,
    };

    /// Fast hot-index-only projection resolving `accession` from Section 4 and `biophysics` from Section 6
    /// `SoaBiophysView` without touching `.pvpack`.
    pub const HOT_INDEX_ONLY: Self = Self {
        description: FilterDescriptionPolicy::SkipDescription,
        biophysics: FilterBiophysicsMode::SoaQuantizedFast,
    };

    #[inline]
    #[must_use]
    pub const fn new(
        description: FilterDescriptionPolicy,
        biophysics: FilterBiophysicsMode,
    ) -> Self {
        Self {
            description,
            biophysics,
        }
    }

    #[inline]
    #[must_use]
    pub const fn includes_description(self) -> bool {
        matches!(
            self.description,
            FilterDescriptionPolicy::IncludeDescription
        )
    }

    #[inline]
    #[must_use]
    pub const fn requires_exact_biophysics(self) -> bool {
        matches!(self.biophysics, FilterBiophysicsMode::ExactResidueDecode)
    }
}

/// Bounded pagination and sort parameters (`offset` + `limit` + `sort` / `sort_chain`) for lazy `RoaringBitmap` materialization.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilterPageRequest {
    pub offset: u64,
    pub limit: u16,
    #[serde(default)]
    pub sort: FilterSortOrder,
    #[serde(default)]
    pub sort_chain: FilterSortChain,
    #[serde(default)]
    pub histograms: FilterHistogramPolicy,
    #[serde(default)]
    pub projection: FilterRecordProjection,
}

impl Default for FilterPageRequest {
    fn default() -> Self {
        Self {
            offset: 0,
            limit: DEFAULT_FILTER_PAGE_LIMIT,
            sort: FilterSortOrder::SeqIdAsc,
            sort_chain: FilterSortChain::default(),
            histograms: FilterHistogramPolicy::IncludeHistograms,
            projection: FilterRecordProjection::FULL,
        }
    }
}

impl FilterPageRequest {
    /// Creates an exact page request without clamping `limit` (used for internal/batch exports).
    #[inline]
    #[must_use]
    pub const fn new(offset: u64, limit: u16, sort: FilterSortOrder) -> Self {
        Self {
            offset,
            limit,
            sort,
            sort_chain: FilterSortChain::from_single(sort),
            histograms: FilterHistogramPolicy::IncludeHistograms,
            projection: FilterRecordProjection::FULL,
        }
    }

    /// Creates a bounded interactive page request, clamping `limit` to `0..=MAX_FILTER_PAGE_LIMIT` (`500`).
    #[inline]
    #[must_use]
    pub fn new_interactive(offset: u64, limit: Option<u16>) -> Self {
        let clamped = limit
            .unwrap_or(DEFAULT_FILTER_PAGE_LIMIT)
            .min(MAX_FILTER_PAGE_LIMIT);
        Self {
            offset,
            limit: clamped,
            sort: FilterSortOrder::SeqIdAsc,
            sort_chain: FilterSortChain::default(),
            histograms: FilterHistogramPolicy::IncludeHistograms,
            projection: FilterRecordProjection::FULL,
        }
    }

    /// Creates a summary-only request (`limit = 0`) that skips record materialization.
    #[inline]
    #[must_use]
    pub const fn summary_only() -> Self {
        Self {
            offset: 0,
            limit: 0,
            sort: FilterSortOrder::SeqIdAsc,
            sort_chain: FilterSortChain::from_single(FilterSortOrder::SeqIdAsc),
            histograms: FilterHistogramPolicy::IncludeHistograms,
            projection: FilterRecordProjection::FULL,
        }
    }

    /// Overrides the single-key sort order for this page request.
    #[inline]
    #[must_use]
    pub const fn with_sort(mut self, sort: FilterSortOrder) -> Self {
        self.sort = sort;
        self.sort_chain = FilterSortChain::from_single(sort);
        self
    }

    /// Overrides the multi-column sort chain for this page request (`E6`).
    #[inline]
    #[must_use]
    pub const fn with_sort_chain(mut self, sort_chain: FilterSortChain) -> Self {
        self.sort = sort_chain.primary();
        self.sort_chain = sort_chain;
        self
    }

    /// Returns the effective [`FilterSortChain`], honoring `self.sort` if `self.sort_chain` is single-key default.
    #[inline]
    #[must_use]
    pub const fn effective_sort_chain(&self) -> FilterSortChain {
        if self.sort_chain.len() > 1 {
            self.sort_chain
        } else {
            FilterSortChain::from_single(self.sort)
        }
    }

    /// Overrides the histogram policy for this page request.
    #[inline]
    #[must_use]
    pub const fn with_histograms(mut self, histograms: FilterHistogramPolicy) -> Self {
        self.histograms = histograms;
        self
    }

    /// Overrides the Phase 2 record projection policy for this page request.
    #[inline]
    #[must_use]
    pub const fn with_projection(mut self, projection: FilterRecordProjection) -> Self {
        self.projection = projection;
        self
    }
}

/// Serializable pair of biological N- and C-terminus intactness flags (`INV-SURFACE-KEY-PARITY-1`).
///
/// Flattened (`#[serde(flatten)]`) onto [`FilteredSeqRecordDto`] and `SequenceLookupRecordDto`
/// so wire JSON emits top-level `"has_intact_n_term"` and `"has_intact_c_term"` booleans while
/// modeling terminus intactness as a cohesive 2-bit domain carrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TerminiFlagsDto {
    #[serde(default)]
    pub has_intact_n_term: bool,
    #[serde(default)]
    pub has_intact_c_term: bool,
}

impl From<pvault_core::types::SequenceTermini> for TerminiFlagsDto {
    #[inline]
    fn from(termini: pvault_core::types::SequenceTermini) -> Self {
        Self {
            has_intact_n_term: termini.has_intact_n_term(),
            has_intact_c_term: termini.has_intact_c_term(),
        }
    }
}

impl From<TerminiFlagsDto> for pvault_core::types::SequenceTermini {
    #[inline]
    fn from(dto: TerminiFlagsDto) -> Self {
        Self::from_flags(dto.has_intact_n_term, dto.has_intact_c_term)
    }
}

/// Paginated sequence record materialized via `RoaringBitmap::select(rank)` with 1D biophysical metrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilteredSeqRecordDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub seq_id: u32,
    pub cluster_id: u32,
    #[serde(default)]
    pub cluster_size: u32,
    pub is_centroid: bool,
    pub accession: String,
    pub description: String,
    pub tax_id: Option<u32>,
    pub family_id: Option<u32>,
    pub family_name: Option<String>,
    pub seq_len: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_span: Option<pvault_core::types::CanonicalSpan1>,
    pub pct_id_to_centroid: u8,
    pub cov_to_centroid: u8,
    pub has_3d: bool,
    #[serde(default, flatten)]
    pub termini: TerminiFlagsDto,
    pub biophysics: BiophysicsSummaryDto,
}

impl FilteredSeqRecordDto {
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

/// Closed 6-variant sort order for cluster-grouped `WHERE` filter results
/// (`Option<FilterClusterSortOrder>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterClusterSortOrder {
    /// Ascending `ClusterId` order (`0..num_clusters`, supports $O(\text{offset} + \text{limit})$ early exit).
    #[default]
    #[serde(alias = "id_asc", alias = "seq_id_asc", alias = "default")]
    ClusterIdAsc = 1,
    /// Highest count of matched sequences in the cluster first (`matched_member_count` Desc, then `ClusterId` Asc).
    MatchedMembersDesc = 2,
    /// Lowest count of matched sequences in the cluster first (`matched_member_count` Asc, then `ClusterId` Asc).
    MatchedMembersAsc = 3,
    /// Largest total cluster member count first (`member_count` Desc, then `ClusterId` Asc).
    #[serde(alias = "cluster_size_desc")]
    MembersDesc = 4,
    /// Longest centroid sequence length first (`centroid_len` Desc, then `ClusterId` Asc).
    #[serde(alias = "seq_len_desc", alias = "len_desc")]
    CentroidLenDesc = 5,
    /// Shortest centroid sequence length first (`centroid_len` Asc, then `ClusterId` Asc).
    #[serde(alias = "seq_len_asc", alias = "len_asc")]
    CentroidLenAsc = 6,
}

const _: () = assert!(core::mem::size_of::<Option<FilterClusterSortOrder>>() == 1);

impl FilterClusterSortOrder {
    /// Parses a wire/CLI cluster sort identifier (case-insensitive).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "cluster_id_asc" | "id_asc" | "seq_id_asc" | "default" => Some(Self::ClusterIdAsc),
            "matched_members_desc" | "matched_desc" => Some(Self::MatchedMembersDesc),
            "matched_members_asc" | "matched_asc" => Some(Self::MatchedMembersAsc),
            "members_desc" | "cluster_size_desc" | "member_count_desc" => Some(Self::MembersDesc),
            "centroid_len_desc" | "len_desc" | "seq_len_desc" | "length_desc" => {
                Some(Self::CentroidLenDesc)
            }
            "centroid_len_asc" | "len_asc" | "seq_len_asc" | "length_asc" => {
                Some(Self::CentroidLenAsc)
            }
            _ => None,
        }
    }

    /// Returns the canonical wire string identifier for this cluster sort order.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClusterIdAsc => "cluster_id_asc",
            Self::MatchedMembersDesc => "matched_members_desc",
            Self::MatchedMembersAsc => "matched_members_asc",
            Self::MembersDesc => "members_desc",
            Self::CentroidLenDesc => "len_desc",
            Self::CentroidLenAsc => "len_asc",
        }
    }

    /// Compares two materialized [`FilteredClusterRecordDto`] records with deterministic
    /// `(primary_metric, vault, cluster_id)` tie-breaking (`INV-FED-SORT-ORDER-2`).
    #[inline]
    #[must_use]
    pub fn compare_records(
        self,
        a: &FilteredClusterRecordDto,
        b: &FilteredClusterRecordDto,
    ) -> core::cmp::Ordering {
        let primary = match self {
            Self::ClusterIdAsc => a.cluster_id.cmp(&b.cluster_id),
            Self::MatchedMembersDesc => b.matched_member_count.cmp(&a.matched_member_count),
            Self::MatchedMembersAsc => a.matched_member_count.cmp(&b.matched_member_count),
            Self::MembersDesc => b.member_count.cmp(&a.member_count),
            Self::CentroidLenDesc => b.centroid_len.cmp(&a.centroid_len),
            Self::CentroidLenAsc => a.centroid_len.cmp(&b.centroid_len),
        };
        primary
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    }
}

/// Paginated cluster record materialized for `WHERE` filter queries with $\ge 1$ matching member sequence (`INV-WHERE-CLUSTER-PROJECTION-2`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilteredClusterRecordDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    pub cluster_id: u32,
    pub family_id: Option<u32>,
    pub family_name: Option<String>,
    pub centroid_seq_id: u32,
    pub centroid_accession: String,
    pub centroid_description: String,
    pub centroid_len: u16,
    pub member_count: u32,
    pub matched_member_count: u32,
    pub has_3d: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_biophys_predicate_mw_matches_exhaustive_65536_scan() {
        let test_vals = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -10.0,
            -1e-5,
            0.0,
            1e-5,
            5.0,
            10.0,
            10.0 - 1e-4,
            10.0 + 1e-4,
            10_000.0,
            40_000.0,
            655_350.0,
            655_350.0 + 1e-5,
            700_000.0,
        ];
        let mut preds = Vec::new();
        for &val in &test_vals {
            for op in [
                CompOp::Eq,
                CompOp::Ne,
                CompOp::Lt,
                CompOp::Le,
                CompOp::Gt,
                CompOp::Ge,
            ] {
                preds.push(NumericPredicate::Compare { op, val });
            }
        }
        for &min in &test_vals {
            for &max in &test_vals {
                for polarity in [PredicatePolarity::Positive, PredicatePolarity::Negated] {
                    preds.push(NumericPredicate::Between { min, max, polarity });
                }
            }
        }
        for polarity in [PredicatePolarity::Positive, PredicatePolarity::Negated] {
            preds.push(NumericPredicate::InSet {
                values: vec![],
                polarity,
            });
            preds.push(NumericPredicate::InSet {
                values: vec![0.0, 10.0, 20.0, 10_000.0, 655_350.0, f32::NAN, -5.0],
                polarity,
            });
        }

        for np in &preds {
            let fast = np.compile_biophys_predicate(BiophysicsMetric::MolecularWeightDa);
            let reference = CompiledBiophysPredicate::from_predicate(
                BiophysicsMetric::MolecularWeightDa,
                |v| np.matches_f32(v),
            );
            assert_eq!(
                fast, reference,
                "Mismatch between binary-searched and exhaustive MolecularWeightDa compilation for {np:?}"
            );
        }
    }

    #[test]
    fn compile_biophys_predicate_u8_metrics_match_exhaustive_256_scan() {
        let u8_metrics = [
            BiophysicsMetric::IsoelectricPoint,
            BiophysicsMetric::Gravy,
            BiophysicsMetric::NetChargePh74,
            BiophysicsMetric::ShannonEntropyBits,
            BiophysicsMetric::AliphaticIndex,
            BiophysicsMetric::CysCount,
            BiophysicsMetric::ProCount,
            BiophysicsMetric::TrpTyrCount,
            BiophysicsMetric::AromaticPct,
            BiophysicsMetric::FractionChargedResidues,
            BiophysicsMetric::Uv280Extinction,
            BiophysicsMetric::MaxHydropathyWindow19,
            BiophysicsMetric::CysPct,
        ];
        let test_vals = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -100.0,
            -63.5,
            -5.08,
            -1.0,
            -0.2,
            0.0,
            0.005,
            0.5,
            2.0,
            4.32,
            5.5,
            14.75,
            100.0,
            255.0,
            390.0,
            500.0,
        ];
        let mut preds = Vec::new();
        for &val in &test_vals {
            for op in [
                CompOp::Eq,
                CompOp::Ne,
                CompOp::Lt,
                CompOp::Le,
                CompOp::Gt,
                CompOp::Ge,
            ] {
                preds.push(NumericPredicate::Compare { op, val });
            }
        }
        for &min in &test_vals {
            for &max in &test_vals {
                for polarity in [PredicatePolarity::Positive, PredicatePolarity::Negated] {
                    preds.push(NumericPredicate::Between { min, max, polarity });
                }
            }
        }

        for metric in u8_metrics {
            for np in &preds {
                let fast = np.compile_biophys_predicate(metric);
                let reference =
                    CompiledBiophysPredicate::from_predicate(metric, |v| np.matches_f32(v));
                assert_eq!(
                    fast, reference,
                    "Mismatch between binary-searched and exhaustive compilation for {metric:?} {np:?}"
                );
            }
        }
    }
}
