//! Sort order enums and multi-column sort chains for the 4-Tier Filter Mini-DSL.

use serde::{Deserialize, Serialize};
use std::fmt;

use super::dto::FilterFloatPrecision;
#[cfg(test)]
use super::dto::{FilteredClusterRecordDto, FilteredSeqRecordDto};
use super::fields::{CanonicalFilterField, FloatPrecisionPolicy};

/// Closed 52-variant sort order for sequence filter and motif search results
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
    /// Highest specific UV280 absorbance ($A_{280}^{0.1\%}$) first (`RawSeqBiophys.a280_q` Desc, refined by exact `a280_01pct` Desc).
    #[serde(rename = "a280_01pct_desc")]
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
    /// Highest `.p3d` State 0 mean `pLDDT` confidence score first (`Wave 2C`).
    PlddtDesc = 39,
    /// Best (lowest) `.p3d` experimental resolution in Ångströms first (`Wave 2C`).
    ResolutionAsc = 40,
    /// Largest `.p3d` conformational hinge backbone RMSD in Ångströms first (`Wave 2C`).
    HingeRmsdDesc = 41,
    /// Highest `.p3d` State 0 $\alpha$-helix percentage first (`Wave 2C`).
    HelixPctDesc = 42,
    /// Highest `.p3d` State 0 $\beta$-sheet percentage first (`Wave 2C`).
    SheetPctDesc = 43,
    /// Lowest alignment coverage to cluster centroid first (`RawSeqEntry.cov_to_centroid` Asc).
    CovAsc = 44,
    /// Lowest specific UV280 absorbance ($A_{280}^{0.1\%}$) first (`RawSeqBiophys.a280_q` Asc, refined by exact `a280_01pct` Asc).
    #[serde(rename = "a280_01pct_asc")]
    A280Asc = 45,
    /// Shortest cluster centroid sequence length first (`RawClusterMeta.centroid_len` Asc).
    CentroidLenAsc = 46,
    /// Longest cluster centroid sequence length first (`RawClusterMeta.centroid_len` Desc).
    CentroidLenDesc = 47,
    /// Lowest `.p3d` State 0 mean `pLDDT` confidence score first (`NULLS LAST`).
    PlddtAsc = 48,
    /// Coarsest (highest) `.p3d` experimental resolution in Ångströms first (`NULLS LAST`).
    ResolutionDesc = 49,
    /// Smallest `.p3d` conformational hinge backbone RMSD in Ångströms first (`NULLS LAST`).
    HingeRmsdAsc = 50,
    /// Lowest `.p3d` State 0 $\alpha$-helix percentage first (`NULLS LAST`).
    HelixPctAsc = 51,
    /// Lowest `.p3d` State 0 $\beta$-sheet percentage first (`NULLS LAST`).
    SheetPctAsc = 52,
}

const _: () = assert!(core::mem::size_of::<Option<FilterSortOrder>>() == 1);

impl FilterSortOrder {
    /// Complete ordered list of all 52 canonical sequence/structure sort keys.
    pub const ALL: &'static [Self; 52] = &[
        Self::SeqIdAsc,
        Self::SeqIdDesc,
        Self::SeqLenAsc,
        Self::SeqLenDesc,
        Self::PctIdDesc,
        Self::PctIdAsc,
        Self::CovDesc,
        Self::CovAsc,
        Self::ClusterSizeDesc,
        Self::ClusterSizeAsc,
        Self::CentroidLenAsc,
        Self::CentroidLenDesc,
        Self::GravyAsc,
        Self::GravyDesc,
        Self::PiAsc,
        Self::PiDesc,
        Self::ChargeAsc,
        Self::ChargeDesc,
        Self::AliphaticIndexDesc,
        Self::AliphaticIndexAsc,
        Self::SeqEntropyDesc,
        Self::SeqEntropyAsc,
        Self::CysCountAsc,
        Self::CysCountDesc,
        Self::MwAsc,
        Self::MwDesc,
        Self::A280Desc,
        Self::A280Asc,
        Self::LongestIdrAsc,
        Self::LongestIdrDesc,
        Self::TmHelicesAsc,
        Self::TmHelicesDesc,
        Self::CoiledCoilsAsc,
        Self::CoiledCoilsDesc,
        Self::CysPctAsc,
        Self::CysPctDesc,
        Self::AromaticPctAsc,
        Self::AromaticPctDesc,
        Self::ProPctAsc,
        Self::ProPctDesc,
        Self::FcrAsc,
        Self::FcrDesc,
        Self::PlddtDesc,
        Self::PlddtAsc,
        Self::ResolutionAsc,
        Self::ResolutionDesc,
        Self::HingeRmsdDesc,
        Self::HingeRmsdAsc,
        Self::HelixPctDesc,
        Self::HelixPctAsc,
        Self::SheetPctDesc,
        Self::SheetPctAsc,
    ];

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
            "seq_len_asc" | "len_asc" | "length_asc" => Some(Self::SeqLenAsc),
            "seq_len_desc" | "len_desc" | "length_desc" => Some(Self::SeqLenDesc),
            "centroid_len_asc" => Some(Self::CentroidLenAsc),
            "centroid_len_desc" => Some(Self::CentroidLenDesc),
            "pct_id_desc" | "id_pct_desc" => Some(Self::PctIdDesc),
            "pct_id_asc" | "id_pct_asc" => Some(Self::PctIdAsc),
            "cov_desc" | "coverage_desc" => Some(Self::CovDesc),
            "cov_asc" | "coverage_asc" => Some(Self::CovAsc),
            "cluster_size_desc" | "members_desc" | "member_count_desc" => {
                Some(Self::ClusterSizeDesc)
            }
            "cluster_size_asc" | "members_asc" | "member_count_asc" => Some(Self::ClusterSizeAsc),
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
            "a280_01pct_desc" => Some(Self::A280Desc),
            "a280_01pct_asc" => Some(Self::A280Asc),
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
            "plddt_desc" => Some(Self::PlddtDesc),
            "plddt_asc" => Some(Self::PlddtAsc),
            "resolution_asc" => Some(Self::ResolutionAsc),
            "resolution_desc" => Some(Self::ResolutionDesc),
            "hinge_rmsd_desc" => Some(Self::HingeRmsdDesc),
            "hinge_rmsd_asc" => Some(Self::HingeRmsdAsc),
            "helix_pct_desc" => Some(Self::HelixPctDesc),
            "helix_pct_asc" => Some(Self::HelixPctAsc),
            "sheet_pct_desc" => Some(Self::SheetPctDesc),
            "sheet_pct_asc" => Some(Self::SheetPctAsc),
            _ => None,
        }
    }

    /// Returns `true` iff this sort key targets a `.p3d` structural metric (`INV-P3D-SORT-KEYS-5`).
    #[inline]
    #[must_use]
    pub const fn is_p3d_sort(self) -> bool {
        matches!(
            self,
            Self::PlddtDesc
                | Self::PlddtAsc
                | Self::ResolutionAsc
                | Self::ResolutionDesc
                | Self::HingeRmsdDesc
                | Self::HingeRmsdAsc
                | Self::HelixPctDesc
                | Self::HelixPctAsc
                | Self::SheetPctDesc
                | Self::SheetPctAsc
        )
    }

    /// Returns `true` iff this sort key is valid on standalone `.p3d` structure queries
    /// (`FROM structures`), derived directly from [`CanonicalFilterField::capabilities`]
    /// (`supports_p3d_structures_sort`) plus the ordinal identity tie-breaker (`SeqIdAsc`/`SeqIdDesc`).
    #[inline]
    #[must_use]
    pub const fn is_supported_for_structures(self) -> bool {
        matches!(self, Self::SeqIdAsc | Self::SeqIdDesc)
            || self
                .canonical_field()
                .capabilities()
                .supports_p3d_structures_sort()
    }

    /// Returns `true` iff this sort key sorts by `.p3d` conformational hinge backbone RMSD
    /// (`hinge_rmsd_desc` or `hinge_rmsd_asc`, `INV-P3D-HINGE-NULL-PARITY-7`).
    #[inline]
    #[must_use]
    pub const fn is_hinge_rmsd_sort(self) -> bool {
        matches!(self, Self::HingeRmsdDesc | Self::HingeRmsdAsc)
    }

    /// Returns a canonical metric family ID (`1..=26`) used to detect duplicate sort columns in [`FilterSortChain`].
    #[inline]
    #[must_use]
    pub const fn metric_family_id(self) -> u8 {
        match self {
            Self::SeqIdAsc | Self::SeqIdDesc => 1,
            Self::SeqLenAsc | Self::SeqLenDesc => 2,
            Self::PctIdDesc | Self::PctIdAsc => 3,
            Self::CovDesc | Self::CovAsc => 4,
            Self::ClusterSizeDesc | Self::ClusterSizeAsc => 5,
            Self::GravyAsc | Self::GravyDesc => 6,
            Self::PiAsc | Self::PiDesc => 7,
            Self::ChargeAsc | Self::ChargeDesc => 8,
            Self::AliphaticIndexDesc | Self::AliphaticIndexAsc => 9,
            Self::SeqEntropyDesc | Self::SeqEntropyAsc => 10,
            Self::CysCountAsc | Self::CysCountDesc => 11,
            Self::MwAsc | Self::MwDesc => 12,
            Self::A280Desc | Self::A280Asc => 13,
            Self::LongestIdrAsc | Self::LongestIdrDesc => 14,
            Self::TmHelicesAsc | Self::TmHelicesDesc => 15,
            Self::CoiledCoilsAsc | Self::CoiledCoilsDesc => 16,
            Self::CysPctAsc | Self::CysPctDesc => 17,
            Self::AromaticPctAsc | Self::AromaticPctDesc => 18,
            Self::ProPctAsc | Self::ProPctDesc => 19,
            Self::FcrAsc | Self::FcrDesc => 20,
            Self::PlddtDesc | Self::PlddtAsc => 21,
            Self::ResolutionAsc | Self::ResolutionDesc => 22,
            Self::HingeRmsdDesc | Self::HingeRmsdAsc => 23,
            Self::HelixPctDesc | Self::HelixPctAsc => 24,
            Self::SheetPctDesc | Self::SheetPctAsc => 25,
            Self::CentroidLenAsc | Self::CentroidLenDesc => 26,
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
            Self::A280Desc => "a280_01pct_desc",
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
            Self::PlddtDesc => "plddt_desc",
            Self::PlddtAsc => "plddt_asc",
            Self::ResolutionAsc => "resolution_asc",
            Self::ResolutionDesc => "resolution_desc",
            Self::HingeRmsdDesc => "hinge_rmsd_desc",
            Self::HingeRmsdAsc => "hinge_rmsd_asc",
            Self::HelixPctDesc => "helix_pct_desc",
            Self::HelixPctAsc => "helix_pct_asc",
            Self::SheetPctDesc => "sheet_pct_desc",
            Self::SheetPctAsc => "sheet_pct_asc",
            Self::CovAsc => "cov_asc",
            Self::A280Asc => "a280_01pct_asc",
            Self::CentroidLenAsc => "centroid_len_asc",
            Self::CentroidLenDesc => "centroid_len_desc",
        }
    }

    /// Maps this sort key to its canonical [`CanonicalFilterField`] so sort precision policies stay
    /// single-source-of-truth with [`super::fields::FieldCapabilities`] (`INV-DSL-FLOAT-PRECISION-1`).
    #[inline]
    #[must_use]
    pub const fn canonical_field(self) -> CanonicalFilterField {
        match self {
            Self::SeqIdAsc | Self::SeqIdDesc => CanonicalFilterField::SeqId,
            Self::SeqLenAsc | Self::SeqLenDesc => CanonicalFilterField::Len,
            Self::PctIdDesc | Self::PctIdAsc => CanonicalFilterField::PctId,
            Self::CovDesc | Self::CovAsc => CanonicalFilterField::Cov,
            Self::ClusterSizeDesc | Self::ClusterSizeAsc => CanonicalFilterField::ClusterSize,
            Self::GravyAsc | Self::GravyDesc => CanonicalFilterField::Gravy,
            Self::PiAsc | Self::PiDesc => CanonicalFilterField::Pi,
            Self::ChargeAsc | Self::ChargeDesc => CanonicalFilterField::Charge,
            Self::AliphaticIndexDesc | Self::AliphaticIndexAsc => {
                CanonicalFilterField::AliphaticIndex
            }
            Self::SeqEntropyDesc | Self::SeqEntropyAsc => CanonicalFilterField::SeqEntropy,
            Self::CysCountAsc | Self::CysCountDesc => CanonicalFilterField::Cys,
            Self::MwAsc | Self::MwDesc => CanonicalFilterField::Mw,
            Self::A280Desc | Self::A280Asc => CanonicalFilterField::A280,
            Self::LongestIdrAsc | Self::LongestIdrDesc => CanonicalFilterField::LongestIdr,
            Self::TmHelicesAsc | Self::TmHelicesDesc => CanonicalFilterField::TmHelices,
            Self::CoiledCoilsAsc | Self::CoiledCoilsDesc => CanonicalFilterField::CoiledCoils,
            Self::CysPctAsc | Self::CysPctDesc => CanonicalFilterField::CysPct,
            Self::AromaticPctAsc | Self::AromaticPctDesc => CanonicalFilterField::AromaticPct,
            Self::ProPctAsc | Self::ProPctDesc => CanonicalFilterField::ProPct,
            Self::FcrAsc | Self::FcrDesc => CanonicalFilterField::Fcr,
            Self::PlddtDesc | Self::PlddtAsc => CanonicalFilterField::Plddt,
            Self::ResolutionAsc | Self::ResolutionDesc => CanonicalFilterField::Resolution,
            Self::HingeRmsdDesc | Self::HingeRmsdAsc => CanonicalFilterField::HingeRmsd,
            Self::HelixPctDesc | Self::HelixPctAsc => CanonicalFilterField::HelixPct,
            Self::SheetPctDesc | Self::SheetPctAsc => CanonicalFilterField::SheetPct,
            Self::CentroidLenAsc | Self::CentroidLenDesc => CanonicalFilterField::CentroidLen,
        }
    }

    /// Returns the authoritative [`FloatPrecisionPolicy`] for this sort key from [`CanonicalFilterField`].
    #[inline]
    #[must_use]
    pub const fn float_precision_policy(self) -> FloatPrecisionPolicy {
        self.canonical_field().capabilities().float_precision_policy
    }

    /// Returns `true` iff this sort key targets a quantized or cluster-approximate 1D biophysical
    /// float column (`gravy`, `pi`, `charge`, `aliphatic_index`, `seq_entropy`, `a280`,
    /// `aromatic_pct`, `fcr`, `mw`) that refines via `.pvpack` under [`FilterFloatPrecision::Exact`]
    /// (`INV-DSL-FLOAT-PRECISION-1`, `INV-MW-EXACT-PARITY-1`).
    ///
    /// Note: Under [`FilterFloatPrecision::Quantized`], `mw` (`MwAsc`/`MwDesc`) remains on the fast
    /// deterministic RAM `eval_unified_mw_da` path, and `cys_pct`/`pro_pct` sort in RAM-exact basis
    /// points (`0..=10_000`) with `PVOVF1` in both modes.
    #[inline]
    #[must_use]
    pub const fn is_quantized_continuous_float(self) -> bool {
        matches!(
            self.float_precision_policy(),
            FloatPrecisionPolicy::SoaQuantizedByte | FloatPrecisionPolicy::ClusterApproxMw
        )
    }

    /// Returns `true` iff this sort order requires `.pvpack` exact tie-band refinement under
    /// `precision` (`INV-DSL-FLOAT-PRECISION-1`).
    #[inline]
    #[must_use]
    pub const fn requires_exact_float_refinement(self, precision: FilterFloatPrecision) -> bool {
        precision.is_exact() && self.is_quantized_continuous_float()
    }

    /// Compares two materialized [`FilteredSeqRecordDto`] records on this single sort key alone
    /// (without applying the final `(vault, seq_id)` tie-breaker).
    #[cfg(test)]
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
            Self::A280Desc => b.biophysics.a280_01pct.total_cmp(&a.biophysics.a280_01pct),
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
            Self::CovAsc => a.cov_to_centroid.cmp(&b.cov_to_centroid),
            Self::A280Asc => a.biophysics.a280_01pct.total_cmp(&b.biophysics.a280_01pct),
            Self::CentroidLenAsc => a.centroid_len.cmp(&b.centroid_len),
            Self::CentroidLenDesc => b.centroid_len.cmp(&a.centroid_len),
            // `.p3d` structural sorts evaluate in `.p3d` rank space before record materialization.
            Self::PlddtDesc
            | Self::PlddtAsc
            | Self::ResolutionAsc
            | Self::ResolutionDesc
            | Self::HingeRmsdDesc
            | Self::HingeRmsdAsc
            | Self::HelixPctDesc
            | Self::HelixPctAsc
            | Self::SheetPctDesc
            | Self::SheetPctAsc => core::cmp::Ordering::Equal,
        }
    }

    /// Compares two materialized [`FilteredSeqRecordDto`] records using exact `f32` biophysical
    /// values and a deterministic ascending `seq_id` tie-breaker (`INV-SORT-TOTAL-ORDER`).
    #[cfg(test)]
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
        let len = u8::try_from(count).ok()?;
        Some(Self { keys, len })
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

    /// Returns `true` iff this chain is a pure single-key ordinal sort (`seq_id_asc` or
    /// `seq_id_desc`), which permits unrestricted deep pagination beyond `MAX_SORT_WINDOW`.
    #[inline]
    #[must_use]
    pub const fn is_ordinal(&self) -> bool {
        self.len <= 1
            && matches!(
                self.keys[0],
                FilterSortOrder::SeqIdAsc | FilterSortOrder::SeqIdDesc
            )
    }

    /// Returns the first `.p3d` structural sort key in this chain, if any (`Wave 2C` fail-closed guard).
    #[inline]
    #[must_use]
    pub fn first_p3d_sort(&self) -> Option<FilterSortOrder> {
        self.as_slice().iter().copied().find(|k| k.is_p3d_sort())
    }

    /// Returns `true` if any key in this chain targets a `.p3d` structural metric (`Wave 2C`).
    #[inline]
    #[must_use]
    pub fn has_p3d_sort(&self) -> bool {
        self.first_p3d_sort().is_some()
    }

    /// Returns `true` if any key in the chain targets a quantized continuous-float column.
    #[inline]
    #[must_use]
    pub fn has_quantized_continuous_float(&self) -> bool {
        self.as_slice()
            .iter()
            .copied()
            .any(FilterSortOrder::is_quantized_continuous_float)
    }

    /// Returns `true` if any key in the chain requires `.pvpack` exact tie-band refinement under
    /// `precision` (`INV-DSL-FLOAT-PRECISION-1`).
    #[inline]
    #[must_use]
    pub fn requires_exact_float_refinement(&self, precision: FilterFloatPrecision) -> bool {
        precision.is_exact() && self.has_quantized_continuous_float()
    }

    /// Compares two materialized [`FilteredSeqRecordDto`] records across the active metric keys
    /// in this chain alone, without applying the final `(vault, seq_id)` tie-breaker.
    #[cfg(test)]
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
    #[cfg(test)]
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

/// Closed 8-variant sort order for cluster-grouped `WHERE` filter results
/// (`Option<FilterClusterSortOrder>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterClusterSortOrder {
    /// Ascending `ClusterId` order (`0..num_clusters`, supports $O(\text{offset} + \text{limit})$ early exit).
    #[default]
    ClusterIdAsc = 1,
    /// Highest count of matched sequences in the cluster first (`matched_member_count` Desc, then `ClusterId` Asc).
    MatchedMembersDesc = 2,
    /// Lowest count of matched sequences in the cluster first (`matched_member_count` Asc, then `ClusterId` Asc).
    MatchedMembersAsc = 3,
    /// Largest total cluster member count first (`member_count` Desc, then `ClusterId` Asc).
    MembersDesc = 4,
    /// Longest centroid sequence length first (`centroid_len` Desc, then `ClusterId` Asc).
    CentroidLenDesc = 5,
    /// Shortest centroid sequence length first (`centroid_len` Asc, then `ClusterId` Asc).
    CentroidLenAsc = 6,
    /// Descending `ClusterId` order (unbounded reverse-ordinal sort matching `seq_id_desc`).
    ClusterIdDesc = 7,
    /// Smallest total cluster member count first (`member_count` Asc, then `ClusterId` Asc).
    MembersAsc = 8,
}

const _: () = assert!(core::mem::size_of::<Option<FilterClusterSortOrder>>() == 1);

impl FilterClusterSortOrder {
    /// All canonical [`FilterClusterSortOrder`] variants in deterministic declaration order.
    pub const ALL: [Self; 8] = [
        Self::ClusterIdAsc,
        Self::ClusterIdDesc,
        Self::MatchedMembersDesc,
        Self::MatchedMembersAsc,
        Self::MembersDesc,
        Self::MembersAsc,
        Self::CentroidLenDesc,
        Self::CentroidLenAsc,
    ];

    /// Parses a canonical wire/CLI cluster sort identifier (case-insensitive).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "cluster_id_asc" => Some(Self::ClusterIdAsc),
            "cluster_id_desc" => Some(Self::ClusterIdDesc),
            "matched_members_desc" => Some(Self::MatchedMembersDesc),
            "matched_members_asc" => Some(Self::MatchedMembersAsc),
            "members_desc" => Some(Self::MembersDesc),
            "members_asc" => Some(Self::MembersAsc),
            "centroid_len_desc" => Some(Self::CentroidLenDesc),
            "centroid_len_asc" => Some(Self::CentroidLenAsc),
            _ => None,
        }
    }

    /// Returns `true` iff this cluster sort is an unbounded ordinal sort (`cluster_id_asc` or
    /// `cluster_id_desc`), permitting deep pagination beyond `MAX_SORT_WINDOW` and monotonic
    /// single-vault / reverse-vault federated streaming.
    #[inline]
    #[must_use]
    pub const fn is_ordinal(self) -> bool {
        matches!(self, Self::ClusterIdAsc | Self::ClusterIdDesc)
    }

    /// Returns the canonical `serde` `snake_case` wire string identifier for this cluster sort order.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClusterIdAsc => "cluster_id_asc",
            Self::ClusterIdDesc => "cluster_id_desc",
            Self::MatchedMembersDesc => "matched_members_desc",
            Self::MatchedMembersAsc => "matched_members_asc",
            Self::MembersDesc => "members_desc",
            Self::MembersAsc => "members_asc",
            Self::CentroidLenDesc => "centroid_len_desc",
            Self::CentroidLenAsc => "centroid_len_asc",
        }
    }

    /// Compares two materialized [`FilteredClusterRecordDto`] records with deterministic
    /// `(primary_metric, vault, cluster_id)` tie-breaking (`INV-FED-SORT-ORDER-2`).
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub fn compare_records(
        self,
        a: &FilteredClusterRecordDto,
        b: &FilteredClusterRecordDto,
    ) -> core::cmp::Ordering {
        let primary = match self {
            Self::ClusterIdAsc => a.cluster_id.cmp(&b.cluster_id),
            Self::ClusterIdDesc => b.cluster_id.cmp(&a.cluster_id),
            Self::MatchedMembersDesc => b.matched_member_count.cmp(&a.matched_member_count),
            Self::MatchedMembersAsc => a.matched_member_count.cmp(&b.matched_member_count),
            Self::MembersDesc => b.member_count.cmp(&a.member_count),
            Self::MembersAsc => a.member_count.cmp(&b.member_count),
            Self::CentroidLenDesc => b.centroid_len.cmp(&a.centroid_len),
            Self::CentroidLenAsc => a.centroid_len.cmp(&b.centroid_len),
        };
        primary
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    }
}

#[cfg(test)]
mod cluster_sort_wire_tests {
    use super::FilterClusterSortOrder;
    use serde::Deserialize;
    use serde::de::value::{Error as DeError, StrDeserializer};

    #[test]
    fn filter_cluster_sort_order_canonical_serde_and_parse_str_parity() {
        for variant in FilterClusterSortOrder::ALL {
            let wire = variant.as_str();
            let de = StrDeserializer::<DeError>::new(wire);
            assert_eq!(
                FilterClusterSortOrder::deserialize(de).expect("deserialize canonical wire name"),
                variant
            );
            assert_eq!(FilterClusterSortOrder::parse_str(wire), Some(variant));
        }
        assert_eq!(
            FilterClusterSortOrder::parse_str(""),
            Some(FilterClusterSortOrder::ClusterIdAsc)
        );
        for retired in [
            "id_asc",
            "id_desc",
            "seq_id_asc",
            "seq_id_desc",
            "default",
            "matched_member_count_desc",
            "matched_member_count_asc",
            "matched_desc",
            "matched_asc",
            "cluster_size_desc",
            "cluster_size_asc",
            "member_count_desc",
            "member_count_asc",
            "len_desc",
            "len_asc",
            "seq_len_desc",
            "seq_len_asc",
            "length_desc",
            "length_asc",
        ] {
            assert_eq!(
                FilterClusterSortOrder::parse_str(retired),
                None,
                "retired alias '{retired}' must be rejected by FilterClusterSortOrder::parse_str"
            );
            let de = StrDeserializer::<DeError>::new(retired);
            assert!(
                FilterClusterSortOrder::deserialize(de).is_err(),
                "retired alias '{retired}' must be rejected by serde Deserialize"
            );
        }
    }
}
