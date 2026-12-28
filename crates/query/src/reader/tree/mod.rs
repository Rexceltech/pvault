//! Delta-Space Phylogenetic Tree Reconstruction (Neighbor-Joining & UPGMA) and CSR Sub-Clade
//! Partition Engine (`pvault_query::reader::tree`).

pub mod asr;
pub mod convergence;
pub mod distance;
pub mod ml_nni;
pub mod newick;
pub mod nj_upgma;
pub mod sampling;

#[cfg(test)]
mod tests;

pub use self::asr::{
    ALT_ALL_ALT_MIN_POSTERIOR, ALT_ALL_CRITERION, ALT_ALL_TOP1_MAX_POSTERIOR,
    AltAllSequenceSummary, AmbiguousAncestralColumnDto, AncestralAmbiguity, AncestralColumnCall,
    AncestralNodeReconstruction, AsrSubstitutionModel, GAMMA4_ALPHA1_RATES,
};
pub use self::convergence::{
    CONVERGENCE_MAX_LEAVES, ConvergenceReportDto, ConvergenceScanConfig, ConvergentBranchPairDto,
    ConvergentSiteDto, ConvergentTransitionSummaryDto, DEFAULT_CONVERGENCE_TOP_K,
    MAX_CONVERGENCE_TOP_K, RateShiftReportDto, RateShiftSiteDto, RateShiftStatus, safe_omega_c_aa,
    scan_tree_convergence_and_rate_shifts,
};
pub use self::ml_nni::{ML_NNI_MAX_LEAF_PATTERN_CELLS, ML_NNI_MAX_LEAVES};
pub use self::newick::{format_newick_tree_with_mode, sanitize_newick_label};
pub(crate) use self::sampling::allocate_ingroup_clade_quotas;

use self::distance::compute_pairwise_distance_slab;
use self::ml_nni::refine_unrooted_tree_ml_nni;
use self::nj_upgma::{
    assemble_two_leaf_tree, assemble_upgma, build_unrooted_bionj_graph,
    finalize_tree_topology_and_csr, find_diameter_midpoint_split, find_monophyletic_outgroup_split,
    root_unrooted_graph_at_split,
};
use crate::reader::VaultReader;
use pvault_core::types::{CentroidCol0, ClusterId, Percentage, Residue, SeqId, TaxId};
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU16;

/// Upper bound on evolutionary distance (substitutions per site) when overlap is zero or Kimura
/// log argument approaches zero.
pub const MAX_EVOLUTIONARY_DISTANCE: f32 = 5.0;

/// Minimum allowed leaf cap for tree construction.
pub const MIN_TREE_LEAVES: u16 = 2;

/// Hard upper bound on sampled leaves per phylogenetic tree (`256`).
pub const MAX_TREE_LEAVES: u16 = 256;

/// Closed phylogenetic tree reconstruction algorithm (`Option<TreeAlgorithm>` is 1 byte).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "TreeAlgorithmDto")
)]
pub enum TreeAlgorithm {
    /// Canonical Saitou & Nei (1987) / Gascuel (1997) BIONJ Neighbor-Joining (`O(M^3)`).
    #[default]
    #[serde(rename = "nj", alias = "neighbor_joining")]
    NeighborJoining = 1,
    /// Unweighted Pair Group Method with Arithmetic Mean (`O(M^3)` molecular clock ultrametric).
    #[serde(rename = "upgma")]
    Upgma = 2,
    /// Pure-Rust `LG+Γ4+F` Maximum-Likelihood NNI topology refinement with exact Yang (1994)
    /// discrete `Gamma_4(alpha)` MLE and Anisimova et al. (2011) `aBayes`/`aLRT` support (`E63`).
    #[serde(rename = "ml_nni", alias = "ml", alias = "ml-nni", alias = "fasttree")]
    MlNni = 3,
}

impl TreeAlgorithm {
    #[inline]
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("upgma") => Self::Upgma,
            Some(s)
                if s.eq_ignore_ascii_case("ml_nni")
                    || s.eq_ignore_ascii_case("ml-nni")
                    || s.eq_ignore_ascii_case("ml")
                    || s.eq_ignore_ascii_case("fasttree") =>
            {
                Self::MlNni
            }
            _ => Self::NeighborJoining,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_query_param(raw: Option<&str>) -> Self {
        Self::parse(raw)
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NeighborJoining => "nj",
            Self::Upgma => "upgma",
            Self::MlNni => "ml_nni",
        }
    }
}

/// Closed 1-byte Newick internal-node label serialization mode (`Option<NewickInternalLabelMode>` is 1 B).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NewickInternalLabelMode {
    /// Emits `N<id>` internal labels preserving Wave 1 `node_id` lookup & Web UI parity (default).
    #[default]
    NodeId = 1,
    /// Emits numeric `aBayes` posterior support (`)0.98:0.0312`) on supported internal branches for FigTree/iTOL.
    Support = 2,
}

impl NewickInternalLabelMode {
    #[inline]
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s)
                if s.eq_ignore_ascii_case("support")
                    || s.eq_ignore_ascii_case("abayes")
                    || s.eq_ignore_ascii_case("numeric") =>
            {
                Self::Support
            }
            _ => Self::NodeId,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NodeId => "node_id",
            Self::Support => "support",
        }
    }
}

/// Closed 1-byte diagnostic explaining why `TreeAlgorithm::MlNni` cleanly fell back to
/// `LgGamma4Ml` `BioNJ` (`INV-E63-MLNNI-BOUNDED-MEMORY-3`, `Option<MlNniFallbackReason>` is 1 B).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MlNniFallbackReason {
    ExceedsLeafCap = 1,
    ExceedsPatternBudget = 2,
    InsufficientLeaves = 3,
    DegenerateAlignment = 4,
}

impl MlNniFallbackReason {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExceedsLeafCap => "exceeds_leaf_cap",
            Self::ExceedsPatternBudget => "exceeds_pattern_budget",
            Self::InsufficientLeaves => "insufficient_leaves",
            Self::DegenerateAlignment => "degenerate_alignment",
        }
    }
}

/// Closed pairwise evolutionary distance metric (`Option<EvolutionaryDistanceMetric>` is 1 byte).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "EvolutionaryDistanceMetricDto")
)]
pub enum EvolutionaryDistanceMetric {
    /// Kimura (1983) empirical protein distance: $d = -\ln(1 - p - 0.2 p^2)$.
    #[default]
    #[serde(rename = "kimura", alias = "kimura_protein")]
    KimuraProtein = 1,
    /// Uncorrected mismatch fraction ($p = 1 - \text{identity}$) over shared non-gap centroid columns.
    #[serde(rename = "pdist", alias = "uncorrected_p")]
    UncorrectedP = 2,
    /// Le & Gascuel (2008) + Yang (1994) discrete Γ4 (`alpha = 1.0`) pairwise maximum-likelihood distance.
    #[serde(rename = "lg_gamma4_ml", alias = "lg", alias = "lg_gamma4")]
    LgGamma4Ml = 3,
}

impl EvolutionaryDistanceMetric {
    #[inline]
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s)
                if s.eq_ignore_ascii_case("pdist")
                    || s.eq_ignore_ascii_case("p")
                    || s.eq_ignore_ascii_case("uncorrected") =>
            {
                Self::UncorrectedP
            }
            Some(s)
                if s.eq_ignore_ascii_case("lg_gamma4_ml")
                    || s.eq_ignore_ascii_case("lg_gamma4")
                    || s.eq_ignore_ascii_case("lg-gamma4-ml")
                    || s.eq_ignore_ascii_case("lg")
                    || s.eq_ignore_ascii_case("ml") =>
            {
                Self::LgGamma4Ml
            }
            _ => Self::KimuraProtein,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_query_param(raw: Option<&str>) -> Self {
        Self::parse(raw)
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KimuraProtein => "kimura",
            Self::UncorrectedP => "pdist",
            Self::LgGamma4Ml => "lg_gamma4_ml",
        }
    }
}

/// Closed alignment basis discriminator for phylogenetic trees & cluster inspections
/// (`Option<TreeAlignmentBasis>` is 1 byte).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TreeAlignmentBasis {
    /// Single-cluster centroid-anchored MSA decoded directly from Section 5 delta streams.
    #[default]
    #[serde(rename = "single_cluster_msa")]
    SingleClusterMsa = 1,
    /// Multi-cluster (or query-anchored handle) transitive A3M projected onto an originating query frame.
    #[serde(rename = "query_anchored_cross_cluster_a3m")]
    QueryAnchoredCrossClusterA3m = 2,
    /// Provenance-free multi-cluster union transitive A3M projected onto a deterministic anchor cluster frame (`E64`).
    #[serde(rename = "union_anchored_cross_cluster_a3m")]
    UnionAnchoredCrossClusterA3m = 3,
}

impl TreeAlignmentBasis {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleClusterMsa => "single_cluster_msa",
            Self::QueryAnchoredCrossClusterA3m => "query_anchored_cross_cluster_a3m",
            Self::UnionAnchoredCrossClusterA3m => "union_anchored_cross_cluster_a3m",
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<TreeAlgorithm>() == 1);
    assert!(core::mem::size_of::<Option<TreeAlgorithm>>() == 1);
    assert!(core::mem::size_of::<NewickInternalLabelMode>() == 1);
    assert!(core::mem::size_of::<Option<NewickInternalLabelMode>>() == 1);
    assert!(core::mem::size_of::<MlNniFallbackReason>() == 1);
    assert!(core::mem::size_of::<Option<MlNniFallbackReason>>() == 1);
    assert!(core::mem::size_of::<EvolutionaryDistanceMetric>() == 1);
    assert!(core::mem::size_of::<Option<EvolutionaryDistanceMetric>>() == 1);
    assert!(core::mem::size_of::<TreeAlignmentBasis>() == 1);
    assert!(core::mem::size_of::<Option<TreeAlignmentBasis>>() == 1);
};

/// Niche-optimized leaf cap clamped to `MIN_TREE_LEAVES..=MAX_TREE_LEAVES` (`2..=256`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TreeLeafLimit(NonZeroU16);

impl TreeLeafLimit {
    pub const DEFAULT_96: Self = Self(NonZeroU16::new(96).unwrap());

    #[inline]
    #[must_use]
    pub fn new_clamped(raw: u16) -> Self {
        let clamped = raw.clamp(MIN_TREE_LEAVES, MAX_TREE_LEAVES);
        Self(NonZeroU16::new(clamped).unwrap_or(NonZeroU16::MIN))
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0.get() as usize
    }
}

impl Default for TreeLeafLimit {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT_96
    }
}

/// Niche-optimized 0-based index into a `PhylogeneticTree::nodes` arena (`Option<TreeNodeId>` is 2 bytes).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TreeNodeId(NonZeroU16);

impl TreeNodeId {
    pub const ROOT_ZERO: Self = Self(NonZeroU16::MIN);

    #[inline]
    #[must_use]
    pub const fn new(val: u16) -> Option<Self> {
        let Some(p1) = val.checked_add(1) else {
            return None;
        };
        match NonZeroU16::new(p1) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn new_bounded(val: u16, node_count: u16) -> Option<Self> {
        if val >= node_count {
            return None;
        }
        Self::new(val)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get() - 1
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

impl Serialize for TreeNodeId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u16(self.get())
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for TreeNodeId {
    fn inline_schema() -> bool {
        true
    }

    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("TreeNodeId")
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("pvault_query::reader::TreeNodeId")
    }

    fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "integer",
            "minimum": 0,
            "maximum": 65_534
        })
    }
}

impl<'de> Deserialize<'de> for TreeNodeId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let val = u16::deserialize(deserializer)?;
        Self::new(val).ok_or_else(|| serde::de::Error::custom("TreeNodeId out of u16 range"))
    }
}

const _: () = {
    assert!(core::mem::size_of::<Option<TreeLeafLimit>>() == 2);
    assert!(core::mem::size_of::<Option<TreeNodeId>>() == 2);
};

/// Validated column occupancy threshold in `[0.0, 1.0]` used to mask gappy centroid columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnOccupancyThreshold(f32);

impl ColumnOccupancyThreshold {
    pub const DEFAULT_HALF: Self = Self(0.50);
    pub const DEFAULT_0_50: Self = Self(0.50);

    #[inline]
    #[must_use]
    pub fn new_clamped(raw: f32) -> Self {
        if raw.is_nan() {
            Self::DEFAULT_HALF
        } else {
            Self(raw.clamp(0.0, 1.0))
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl Default for ColumnOccupancyThreshold {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT_HALF
    }
}

/// Borrowed outgroup rooting specification (`INV-E63-OUTGROUP-FAIL-CLOSED-2`).
#[derive(Clone, Copy, Debug)]
pub struct OutgroupSpec<'a> {
    pub selector_label: &'a str,
    pub matched_seq_ids: Option<&'a RoaringBitmap>,
    pub leaf_accessions: &'a [String],
}

impl OutgroupSpec<'_> {
    #[must_use]
    pub fn to_owned_spec(&self) -> OwnedOutgroupSpec {
        OwnedOutgroupSpec {
            selector_label: self.selector_label.to_owned(),
            matched_seq_ids: self.matched_seq_ids.cloned(),
            leaf_accessions: self.leaf_accessions.to_vec(),
        }
    }
}

/// Owned outgroup rooting specification attached to [`AlignedMatrixTreeInput`].
#[derive(Clone, Debug)]
pub struct OwnedOutgroupSpec {
    pub selector_label: String,
    pub matched_seq_ids: Option<RoaringBitmap>,
    pub leaf_accessions: Vec<String>,
}

impl OwnedOutgroupSpec {
    /// Constructs an accession-list outgroup spec (ideal for unit tests and in-memory matrices).
    #[must_use]
    pub fn from_accessions(label: impl Into<String>, accessions: Vec<String>) -> Self {
        Self {
            selector_label: label.into(),
            matched_seq_ids: None,
            leaf_accessions: accessions,
        }
    }

    /// Constructs a `SeqId` bitmap outgroup spec resolved from a vault query, taxon, or `@h_xxxx`.
    #[must_use]
    pub fn from_bitmap(label: impl Into<String>, bitmap: RoaringBitmap) -> Self {
        Self {
            selector_label: label.into(),
            matched_seq_ids: Some(bitmap),
            leaf_accessions: Vec::new(),
        }
    }

    #[must_use]
    pub fn as_borrowed(&self) -> OutgroupSpec<'_> {
        OutgroupSpec {
            selector_label: &self.selector_label,
            matched_seq_ids: self.matched_seq_ids.as_ref(),
            leaf_accessions: &self.leaf_accessions,
        }
    }

    /// Matches sampled leaves (`0..total_leaves`) against this outgroup specification.
    #[must_use]
    pub fn match_leaf_mask(&self, nodes: &[TreeNode], total_leaves: usize) -> Vec<bool> {
        let mut mask = vec![false; total_leaves];
        let trimmed_label = self.selector_label.trim();
        for (i, slot) in mask.iter_mut().enumerate().take(total_leaves) {
            let TreeNodeKind::Leaf(ref meta) = nodes[i].kind else {
                continue;
            };
            if let Some(ref bm) = self.matched_seq_ids
                && let Some(sid) = meta.seq_id
                && bm.contains(sid.get())
            {
                *slot = true;
                continue;
            }
            if !self.leaf_accessions.is_empty()
                && self
                    .leaf_accessions
                    .iter()
                    .any(|acc| acc.eq_ignore_ascii_case(&meta.accession))
            {
                *slot = true;
                continue;
            }
            if self.matched_seq_ids.is_none()
                && self.leaf_accessions.is_empty()
                && !trimmed_label.is_empty()
                && (meta.accession.eq_ignore_ascii_case(trimmed_label)
                    || meta.taxon_label.eq_ignore_ascii_case(trimmed_label))
            {
                *slot = true;
            }
        }
        mask
    }
}

/// Optional clade bitmaps whose representatives are protected against starvation during stratified
/// leaf sampling (`INV-E63-OUTGROUP-FAIL-CLOSED-2`).
#[derive(Clone, Copy, Debug, Default)]
pub struct CladeSamplingQuotas<'a> {
    pub outgroup: Option<&'a RoaringBitmap>,
    pub foreground: Option<&'a RoaringBitmap>,
    pub background: Option<&'a RoaringBitmap>,
}

impl CladeSamplingQuotas<'_> {
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.outgroup.is_none() && self.foreground.is_none() && self.background.is_none()
    }
}

/// Cohesive domain query specification for `VaultReader::compute_cluster_phylogeny`.
#[derive(Clone, Debug)]
pub struct TreeBuildQuery<'a> {
    pub cluster_id: ClusterId,
    pub filtered_seqs: Option<&'a RoaringBitmap>,
    pub pinned_query: Option<&'a [Residue]>,
    pub algorithm: TreeAlgorithm,
    pub metric: EvolutionaryDistanceMetric,
    pub max_leaves: TreeLeafLimit,
    pub min_col_occupancy: ColumnOccupancyThreshold,
    pub selected_col: Option<CentroidCol0>,
    pub outgroup: Option<OutgroupSpec<'a>>,
    pub sampling_quotas: CladeSamplingQuotas<'a>,
    pub newick_label_mode: NewickInternalLabelMode,
}

impl TreeBuildQuery<'_> {
    #[inline]
    #[must_use]
    pub fn new(cluster_id: ClusterId) -> Self {
        Self {
            cluster_id,
            filtered_seqs: None,
            pinned_query: None,
            algorithm: TreeAlgorithm::default(),
            metric: EvolutionaryDistanceMetric::default(),
            max_leaves: TreeLeafLimit::default(),
            min_col_occupancy: ColumnOccupancyThreshold::default(),
            selected_col: None,
            outgroup: None,
            sampling_quotas: CladeSamplingQuotas::default(),
            newick_label_mode: NewickInternalLabelMode::NodeId,
        }
    }
}

/// Biological and sequence metadata attached to a leaf node in a [`PhylogeneticTree`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeLeafMeta {
    pub seq_id: Option<SeqId>,
    pub accession: String,
    pub description: Option<String>,
    pub tax_id: Option<TaxId>,
    pub taxon_label: String,
    pub pct_id_to_centroid: Percentage,
    pub cov_to_centroid: Percentage,
    /// Query-frame `%` sequence identity (`Some` on query-anchored cross-cluster leaves and pinned
    /// constructs; `None` on centroid-only single-cluster leaves; `P1 #9`).
    pub query_pct_id: Option<Percentage>,
    pub seq_len: u16,
    pub is_centroid: bool,
    pub is_pinned_construct: bool,
    pub selected_col_residue: Option<Residue>,
}

/// Flat 1D CSR partition assigning represented database `SeqId`s to initial biological leaf slots
/// (`0..bio_rep_count`), decoupling tree assembly from single-cluster storage sampling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeafMemberPartition {
    pub bio_rep_count: usize,
    pub init_offsets: Vec<u32>,
    pub init_seq_ids: Vec<u32>,
}

/// Cohesive domain input for [`build_phylogeny_from_aligned_matrix`], shared by both single-cluster
/// `VaultReader::compute_cluster_phylogeny` and cross-cluster query-anchored A3M phylogeny.
#[derive(Clone, Debug)]
pub struct AlignedMatrixTreeInput {
    pub cluster_id: ClusterId,
    pub alignment_basis: TreeAlignmentBasis,
    pub algorithm: TreeAlgorithm,
    pub metric: EvolutionaryDistanceMetric,
    pub min_col_occupancy: ColumnOccupancyThreshold,
    pub total_active_seqs: u32,
    pub reference_residues: Vec<Residue>,
    pub aligned_matrix: Vec<u8>,
    pub leaf_nodes: Vec<TreeNode>,
    pub partition: LeafMemberPartition,
    pub outgroup: Option<OwnedOutgroupSpec>,
    pub newick_label_mode: NewickInternalLabelMode,
}

/// Closed node role discriminating terminal sequence leaves from internal evolutionary clade splits.
#[derive(Clone, Debug, PartialEq)]
pub enum TreeNodeKind {
    Leaf(TreeLeafMeta),
    Internal {
        dominant_tax_id: Option<TaxId>,
        dominant_taxon_label: String,
        mean_pct_id: Percentage,
        /// Anisimova et al. (2011) approximate Bayes posterior local branch support in `[0.0, 1.0]` (`MlNni`).
        abayes_support: Option<f32>,
        /// Anisimova & Gascuel (2006) approximate likelihood-ratio test statistic `2 * (ll_0 - max(ll_1, ll_2)) >= 0`.
        alrt_stat: Option<f32>,
    },
}

/// Single node inside the flat `PhylogeneticTree::nodes` arena.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeNode {
    pub node_id: TreeNodeId,
    pub parent: Option<TreeNodeId>,
    pub left_child: Option<TreeNodeId>,
    pub right_child: Option<TreeNodeId>,
    pub branch_length: f32,
    pub distance_from_root: f32,
    pub leaf_span_start: u16,
    pub leaf_span_len: u16,
    pub represented_seq_count: u32,
    pub kind: TreeNodeKind,
}

/// Complete phylogenetic tree topology, post-order CSR clade partition, and Newick export.
#[derive(Clone, Debug, PartialEq)]
pub struct PhylogeneticTree {
    pub cluster_id: ClusterId,
    pub alignment_basis: TreeAlignmentBasis,
    pub algorithm: TreeAlgorithm,
    pub metric: EvolutionaryDistanceMetric,
    pub saturated_pair_fraction: Option<f32>,
    pub log_likelihood: Option<f64>,
    pub gamma_alpha: Option<f32>,
    pub empirical_freqs_used: bool,
    pub empirical_aa_freqs: Option<[f64; 20]>,
    pub ml_nni_fallback_reason: Option<MlNniFallbackReason>,
    pub outgroup_rooted: bool,
    pub outgroup_leaf_count: u16,
    pub outgroup_root_child: Option<TreeNodeId>,
    pub newick_label_mode: NewickInternalLabelMode,
    pub total_active_seqs: u32,
    pub sampled_leaf_count: u16,
    pub centroid_len: u16,
    pub root: Option<TreeNodeId>,
    pub nodes: Vec<TreeNode>,
    pub postorder_leaves: Vec<TreeNodeId>,
    pub leaf_member_offsets: Vec<u32>,
    pub leaf_member_seq_ids: Vec<u32>,
    pub newick: String,
    pub leaf_projection_slab: Vec<u8>,
    pub centroid_residues: Vec<Residue>,
}

impl PhylogeneticTree {
    /// Returns the contiguous slice of database `SeqId`s (raw `u32` values) represented by `node_id`
    /// in $O(1)$ time directly from the post-order CSR partition.
    #[must_use]
    pub fn clade_seq_ids(&self, node_id: TreeNodeId) -> Option<&[u32]> {
        let node = self.nodes.get(node_id.as_usize())?;
        let start_leaf = node.leaf_span_start as usize;
        let end_leaf = start_leaf.checked_add(node.leaf_span_len as usize)?;
        let start_off = *self.leaf_member_offsets.get(start_leaf)? as usize;
        let end_off = *self.leaf_member_offsets.get(end_leaf)? as usize;
        self.leaf_member_seq_ids.get(start_off..end_off)
    }

    /// Materializes the `RoaringBitmap` of all cluster `SeqId`s belonging to `node_id`'s clade.
    #[must_use]
    pub fn clade_bitmap(&self, node_id: TreeNodeId) -> Option<RoaringBitmap> {
        let mut ids = self.clade_seq_ids(node_id)?.to_vec();
        ids.sort_unstable();
        ids.dedup();
        Some(RoaringBitmap::from_sorted_iter(ids).unwrap_or_default())
    }
}

pub trait VaultTreeExt<S: VaultStorage> {
    fn compute_cluster_phylogeny(
        &self,
        query: &TreeBuildQuery<'_>,
    ) -> anyhow::Result<PhylogeneticTree>;
}

impl PhylogeneticTree {
    fn empty_for_input(
        cluster_id: ClusterId,
        alignment_basis: TreeAlignmentBasis,
        algorithm: TreeAlgorithm,
        metric: EvolutionaryDistanceMetric,
        newick_label_mode: NewickInternalLabelMode,
        total_active_seqs: u32,
        reference_residues: Vec<Residue>,
    ) -> Self {
        let centroid_len = u16::try_from(reference_residues.len()).unwrap_or(u16::MAX);
        Self {
            cluster_id,
            alignment_basis,
            algorithm,
            metric,
            saturated_pair_fraction: None,
            log_likelihood: None,
            gamma_alpha: None,
            empirical_freqs_used: false,
            empirical_aa_freqs: None,
            ml_nni_fallback_reason: None,
            outgroup_rooted: false,
            outgroup_leaf_count: 0,
            outgroup_root_child: None,
            newick_label_mode,
            total_active_seqs,
            sampled_leaf_count: 0,
            centroid_len,
            root: None,
            nodes: Vec::new(),
            postorder_leaves: Vec::new(),
            leaf_member_offsets: vec![0],
            leaf_member_seq_ids: Vec::new(),
            newick: String::new(),
            leaf_projection_slab: Vec::new(),
            centroid_residues: reference_residues,
        }
    }
}

/// Decoupled `BioNJ` / `UPGMA` / `LG+Γ4+F` `ML-NNI` + fail-closed outgroup rooting + CSR subclade
/// partition solver operating over any flat canonical aligned residue matrix (`total_leaves * ref_len`)
/// and pre-built leaf metadata (`E59` Part 2, `E63`).
pub fn build_phylogeny_from_aligned_matrix(
    input: AlignedMatrixTreeInput,
) -> anyhow::Result<PhylogeneticTree> {
    let AlignedMatrixTreeInput {
        cluster_id,
        alignment_basis,
        algorithm,
        metric,
        min_col_occupancy,
        total_active_seqs,
        reference_residues,
        aligned_matrix,
        mut leaf_nodes,
        partition,
        outgroup,
        newick_label_mode,
    } = input;

    if algorithm == TreeAlgorithm::Upgma && outgroup.is_some() {
        anyhow::bail!(
            "Explicit outgroup rooting is incompatible with ultrametric UPGMA (would break molecular-clock ultrametricity); use algorithm='ml_nni' or 'nj'"
        );
    }

    let total_leaves = leaf_nodes.len();
    let ref_len = reference_residues.len();
    if total_leaves == 0 || ref_len == 0 {
        if let Some(ref og) = outgroup {
            anyhow::bail!(
                "Outgroup selector '{}' matched 0 sequences (empty alignment)",
                og.selector_label
            );
        }
        return Ok(PhylogeneticTree::empty_for_input(
            cluster_id,
            alignment_basis,
            algorithm,
            metric,
            newick_label_mode,
            total_active_seqs,
            reference_residues,
        ));
    }
    let expected_cells = total_leaves
        .checked_mul(ref_len)
        .ok_or_else(|| anyhow::anyhow!("Aligned tree matrix dimensions overflow"))?;
    anyhow::ensure!(
        aligned_matrix.len() == expected_cells,
        "Aligned tree matrix length ({}) does not match leaves ({total_leaves}) * cols ({ref_len})",
        aligned_matrix.len()
    );
    anyhow::ensure!(
        partition.init_offsets.len() == partition.bio_rep_count.saturating_add(1),
        "LeafMemberPartition offset length ({}) does not match bio_rep_count + 1 ({})",
        partition.init_offsets.len(),
        partition.bio_rep_count.saturating_add(1)
    );

    let effective_metric = if algorithm == TreeAlgorithm::MlNni {
        EvolutionaryDistanceMetric::LgGamma4Ml
    } else {
        metric
    };
    let max_nodes = (2 * total_leaves).saturating_sub(1).max(1);
    let mut dist_out = compute_pairwise_distance_slab(
        &aligned_matrix,
        total_leaves,
        ref_len,
        max_nodes,
        effective_metric,
        min_col_occupancy,
    );

    let assembled = assemble_and_root_tree(
        &TreeAssemblySpec {
            algorithm,
            aligned_matrix: &aligned_matrix,
            total_leaves,
            ref_len,
            max_nodes,
            outgroup: outgroup.as_ref(),
        },
        &mut leaf_nodes,
        &mut dist_out.slab,
    )?;

    Ok(finalize_phylogenetic_tree(
        FinalizedTreeMeta {
            cluster_id,
            alignment_basis,
            effective_metric,
            saturated_pair_fraction: dist_out.saturated_pair_fraction,
            newick_label_mode,
            total_active_seqs,
            total_leaves,
        },
        assembled,
        leaf_nodes,
        &partition,
        aligned_matrix,
        reference_residues,
    ))
}

#[derive(Copy, Clone)]
struct FinalizedTreeMeta {
    cluster_id: ClusterId,
    alignment_basis: TreeAlignmentBasis,
    effective_metric: EvolutionaryDistanceMetric,
    saturated_pair_fraction: Option<f32>,
    newick_label_mode: NewickInternalLabelMode,
    total_active_seqs: u32,
    total_leaves: usize,
}

fn finalize_phylogenetic_tree(
    meta: FinalizedTreeMeta,
    assembled: AssembledTreeState,
    mut leaf_nodes: Vec<TreeNode>,
    partition: &LeafMemberPartition,
    aligned_matrix: Vec<u8>,
    reference_residues: Vec<Residue>,
) -> PhylogeneticTree {
    let total_leaves = meta.total_leaves;
    let ref_len = reference_residues.len();
    let (postorder_leaves, leaf_member_offsets, leaf_member_seq_ids) =
        finalize_tree_topology_and_csr(assembled.root, &mut leaf_nodes, partition);
    let newick = format_newick_tree_with_mode(assembled.root, &leaf_nodes, meta.newick_label_mode);

    PhylogeneticTree {
        cluster_id: meta.cluster_id,
        alignment_basis: meta.alignment_basis,
        algorithm: assembled.effective_algorithm,
        metric: meta.effective_metric,
        saturated_pair_fraction: meta.saturated_pair_fraction,
        log_likelihood: assembled.log_likelihood,
        gamma_alpha: assembled.gamma_alpha,
        empirical_freqs_used: assembled.empirical_aa_freqs.is_some(),
        empirical_aa_freqs: assembled.empirical_aa_freqs,
        ml_nni_fallback_reason: assembled.ml_nni_fallback_reason,
        outgroup_rooted: assembled.outgroup_rooted,
        outgroup_leaf_count: assembled.outgroup_leaf_count,
        outgroup_root_child: assembled.outgroup_root_child,
        newick_label_mode: meta.newick_label_mode,
        total_active_seqs: meta.total_active_seqs,
        sampled_leaf_count: u16::try_from(total_leaves).unwrap_or(u16::MAX),
        centroid_len: u16::try_from(ref_len).unwrap_or(u16::MAX),
        root: Some(assembled.root),
        nodes: leaf_nodes,
        postorder_leaves,
        leaf_member_offsets,
        leaf_member_seq_ids,
        newick,
        leaf_projection_slab: aligned_matrix,
        centroid_residues: reference_residues,
    }
}

#[derive(Copy, Clone)]
struct AssembledTreeState {
    root: TreeNodeId,
    effective_algorithm: TreeAlgorithm,
    log_likelihood: Option<f64>,
    gamma_alpha: Option<f32>,
    empirical_aa_freqs: Option<[f64; 20]>,
    ml_nni_fallback_reason: Option<MlNniFallbackReason>,
    outgroup_rooted: bool,
    outgroup_leaf_count: u16,
    outgroup_root_child: Option<TreeNodeId>,
}

struct TreeAssemblySpec<'a> {
    algorithm: TreeAlgorithm,
    aligned_matrix: &'a [u8],
    total_leaves: usize,
    ref_len: usize,
    max_nodes: usize,
    outgroup: Option<&'a OwnedOutgroupSpec>,
}

fn assemble_small_tree(
    spec: &TreeAssemblySpec<'_>,
    nodes: &mut Vec<TreeNode>,
    dist_slab: &mut [f32],
) -> anyhow::Result<AssembledTreeState> {
    let effective_algorithm = if spec.algorithm == TreeAlgorithm::MlNni {
        TreeAlgorithm::NeighborJoining
    } else {
        spec.algorithm
    };
    let fallback =
        (spec.algorithm == TreeAlgorithm::MlNni).then_some(MlNniFallbackReason::InsufficientLeaves);
    if spec.total_leaves == 1 {
        if let Some(og) = spec.outgroup {
            anyhow::bail!(
                "Outgroup rooting requires >= 2 leaves (selector '{}' on 1-leaf tree)",
                og.selector_label
            );
        }
        return Ok(AssembledTreeState {
            root: TreeNodeId::new(0)
                .ok_or_else(|| anyhow::anyhow!("Failed to resolve root TreeNodeId"))?,
            effective_algorithm,
            log_likelihood: None,
            gamma_alpha: None,
            empirical_aa_freqs: None,
            ml_nni_fallback_reason: fallback,
            outgroup_rooted: false,
            outgroup_leaf_count: 0,
            outgroup_root_child: None,
        });
    }
    let (og_rooted, og_count, og_child) = if let Some(og) = spec.outgroup {
        let mask = og.match_leaf_mask(nodes, 2);
        let cnt = mask.iter().filter(|&&b| b).count();
        anyhow::ensure!(
            cnt != 0,
            "Outgroup selector '{}' matched 0 of 2 sampled leaves",
            og.selector_label
        );
        anyhow::ensure!(
            cnt != 2,
            "Outgroup selector '{}' matched all 2 sampled leaves (0 ingroup leaves remaining)",
            og.selector_label
        );
        let child = mask
            .iter()
            .position(|&b| b)
            .and_then(|idx| u16::try_from(idx).ok().and_then(TreeNodeId::new));
        (true, 1_u16, child)
    } else {
        (false, 0_u16, None)
    };
    let root = assemble_two_leaf_tree(nodes, dist_slab, spec.max_nodes);
    Ok(AssembledTreeState {
        root,
        effective_algorithm,
        log_likelihood: None,
        gamma_alpha: None,
        empirical_aa_freqs: None,
        ml_nni_fallback_reason: fallback,
        outgroup_rooted: og_rooted,
        outgroup_leaf_count: og_count,
        outgroup_root_child: og_child,
    })
}

fn assemble_and_root_tree(
    spec: &TreeAssemblySpec<'_>,
    nodes: &mut Vec<TreeNode>,
    dist_slab: &mut [f32],
) -> anyhow::Result<AssembledTreeState> {
    if spec.total_leaves <= 2 {
        return assemble_small_tree(spec, nodes, dist_slab);
    }
    if spec.algorithm == TreeAlgorithm::Upgma {
        let root = assemble_upgma(nodes, dist_slab, spec.total_leaves, spec.max_nodes);
        return Ok(AssembledTreeState {
            root,
            effective_algorithm: TreeAlgorithm::Upgma,
            log_likelihood: None,
            gamma_alpha: None,
            empirical_aa_freqs: None,
            ml_nni_fallback_reason: None,
            outgroup_rooted: false,
            outgroup_leaf_count: 0,
            outgroup_root_child: None,
        });
    }

    let (mut adj, keys) =
        build_unrooted_bionj_graph(nodes, dist_slab, spec.total_leaves, spec.max_nodes);

    let (
        effective_algorithm,
        log_likelihood,
        gamma_alpha,
        empirical_aa_freqs,
        ml_nni_fallback_reason,
        edge_supports,
    ) = if spec.algorithm == TreeAlgorithm::MlNni {
        match refine_unrooted_tree_ml_nni(
            &mut adj,
            spec.aligned_matrix,
            spec.total_leaves,
            spec.ref_len,
        )? {
            Ok(ml) => (
                TreeAlgorithm::MlNni,
                Some(ml.log_likelihood),
                Some(ml.gamma_alpha),
                Some(ml.empirical_aa_freqs),
                None,
                Some(ml.edge_supports),
            ),
            Err(reason) => (
                TreeAlgorithm::NeighborJoining,
                None,
                None,
                None,
                Some(reason),
                None,
            ),
        }
    } else {
        (TreeAlgorithm::NeighborJoining, None, None, None, None, None)
    };

    let (split, og_rooted, og_leaf_count, og_child_idx) = if let Some(og) = spec.outgroup {
        let mask = og.match_leaf_mask(nodes, spec.total_leaves);
        let cnt = u16::try_from(mask.iter().filter(|&&b| b).count()).unwrap_or(u16::MAX);
        let (sx, sy, bx, by, og_child) = find_monophyletic_outgroup_split(
            &adj,
            nodes,
            spec.total_leaves,
            &mask,
            &og.selector_label,
        )?;
        ((sx, sy, bx, by), true, cnt, Some(og_child))
    } else {
        let split = find_diameter_midpoint_split(&adj, &keys, spec.total_leaves);
        (split, false, 0, None)
    };

    let rooted =
        root_unrooted_graph_at_split(nodes, &adj, split, edge_supports.as_ref(), og_child_idx);

    Ok(AssembledTreeState {
        root: rooted.root_id,
        effective_algorithm,
        log_likelihood,
        gamma_alpha,
        empirical_aa_freqs,
        ml_nni_fallback_reason,
        outgroup_rooted: og_rooted,
        outgroup_leaf_count: og_leaf_count,
        outgroup_root_child: rooted.outgroup_root_child,
    })
}

impl<S: VaultStorage> VaultTreeExt<S> for VaultReader<S> {
    /// Reconstructs a rooted, ladderized [`PhylogeneticTree`] (`BioNJ`, `UPGMA`, or `LG+Γ4+F`
    /// `ML-NNI`) directly from `.pvault` Section 3 (`CentroidArena`), Section 4 (`MetadataIndex`),
    /// and Section 5 (`DeltaArena`).
    fn compute_cluster_phylogeny(
        &self,
        query: &TreeBuildQuery<'_>,
    ) -> anyhow::Result<PhylogeneticTree> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(query.cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", query.cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(query.cluster_id)?;
        let c_len = profile.residues.len();

        let mut quotas = query.sampling_quotas;
        if quotas.outgroup.is_none()
            && let Some(ref og) = query.outgroup
        {
            quotas.outgroup = og.matched_seq_ids;
        }

        let active_ids =
            sampling::collect_active_cluster_seq_ids(&meta, query.filtered_seqs, &quotas);
        let total_active_seqs = u32::try_from(active_ids.len()).unwrap_or(u32::MAX);
        let pinned_clean = query.pinned_query.filter(|q| !q.is_empty());
        let max_total = query.max_leaves.as_usize();
        let max_bio = if pinned_clean.is_some() {
            max_total.saturating_sub(1).max(1)
        } else {
            max_total
        };

        let partition = sampling::stratify_and_partition_members(
            self,
            query.cluster_id,
            &meta,
            &active_ids,
            max_bio,
            &quotas,
        );
        let bio_count = partition.reps.len();
        let total_leaves = bio_count + usize::from(pinned_clean.is_some());

        if total_leaves == 0 || c_len == 0 {
            return Ok(PhylogeneticTree::empty_for_input(
                query.cluster_id,
                TreeAlignmentBasis::SingleClusterMsa,
                query.algorithm,
                query.metric,
                query.newick_label_mode,
                total_active_seqs,
                profile.residues,
            ));
        }

        let aligned_matrix = sampling::decode_sampled_centroid_matrix(
            self,
            query.cluster_id,
            &meta,
            &profile,
            &partition.reps,
            pinned_clean,
            total_leaves,
        )?;

        let leaf_nodes = sampling::build_initial_leaf_nodes(
            self,
            &sampling::LeafNodeBuildInput {
                cluster_id: query.cluster_id,
                meta: &meta,
                centroid_residues: &profile.residues,
                partition: &partition,
                pinned_query: pinned_clean,
                aligned_matrix: &aligned_matrix,
                selected_col: query.selected_col,
            },
        );

        let csr_partition = LeafMemberPartition {
            bio_rep_count: partition.reps.len(),
            init_offsets: partition.init_offsets,
            init_seq_ids: partition.init_seq_ids,
        };

        build_phylogeny_from_aligned_matrix(AlignedMatrixTreeInput {
            cluster_id: query.cluster_id,
            alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
            algorithm: query.algorithm,
            metric: query.metric,
            min_col_occupancy: query.min_col_occupancy,
            total_active_seqs,
            reference_residues: profile.residues,
            aligned_matrix,
            leaf_nodes,
            partition: csr_partition,
            outgroup: query.outgroup.as_ref().map(OutgroupSpec::to_owned_spec),
            newick_label_mode: query.newick_label_mode,
        })
    }
}
