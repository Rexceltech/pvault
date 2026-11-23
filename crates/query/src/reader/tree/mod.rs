//! Delta-Space Phylogenetic Tree Reconstruction (Neighbor-Joining & UPGMA) and CSR Sub-Clade
//! Partition Engine (`pvault_query::reader::tree`).

pub mod asr;
pub mod distance;
pub mod newick;
pub mod nj_upgma;
pub mod sampling;

#[cfg(test)]
mod tests;

pub use self::asr::{
    AncestralAmbiguity, AncestralColumnCall, AncestralNodeReconstruction, AsrSubstitutionModel,
    GAMMA4_ALPHA1_RATES,
};
pub use self::newick::sanitize_newick_label;

use self::distance::compute_pairwise_distance_slab;
use self::newick::format_newick_tree;
use self::nj_upgma::{
    assemble_neighbor_joining, assemble_two_leaf_tree, assemble_upgma,
    finalize_tree_topology_and_csr,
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

/// Default maximum leaves sampled for interactive phylogenetic trees (`128`).
pub const DEFAULT_TREE_LEAVES: u16 = 128;

/// Closed distance-based phylogenetic tree reconstruction algorithm (`Option<TreeAlgorithm>` is 1 byte).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(
    feature = "schema",
    derive(schemars::JsonSchema),
    schemars(rename = "TreeAlgorithmDto")
)]
pub enum TreeAlgorithm {
    /// Canonical Saitou & Nei (1987) Neighbor-Joining (`O(M^3)` variable evolutionary rate).
    #[default]
    #[serde(rename = "nj", alias = "neighbor_joining")]
    NeighborJoining = 1,
    /// Unweighted Pair Group Method with Arithmetic Mean (`O(M^3)` molecular clock ultrametric).
    #[serde(rename = "upgma")]
    Upgma = 2,
}

impl TreeAlgorithm {
    #[inline]
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("upgma") => Self::Upgma,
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
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<Option<TreeAlgorithm>>() == 1);
    assert!(core::mem::size_of::<Option<EvolutionaryDistanceMetric>>() == 1);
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
    pub seq_len: u16,
    pub is_centroid: bool,
    pub is_pinned_construct: bool,
    pub selected_col_residue: Option<Residue>,
}

/// Closed node role discriminating terminal sequence leaves from internal evolutionary clade splits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeNodeKind {
    Leaf(TreeLeafMeta),
    Internal {
        dominant_tax_id: Option<TaxId>,
        dominant_taxon_label: String,
        mean_pct_id: Percentage,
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
    pub algorithm: TreeAlgorithm,
    pub metric: EvolutionaryDistanceMetric,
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

    /// Updates `selected_col_residue` across all leaf nodes for a newly selected `CentroidCol0`
    /// without rebuilding the tree.
    pub fn refresh_selected_col_residues(
        &mut self,
        aligned_matrix: &[u8],
        selected_col: Option<CentroidCol0>,
    ) {
        let c_len = self.centroid_len as usize;
        for (idx, node) in self.nodes.iter_mut().enumerate() {
            if let TreeNodeKind::Leaf(ref mut meta) = node.kind {
                meta.selected_col_residue = selected_col.and_then(|col| {
                    let c = col.as_usize();
                    if c < c_len {
                        let byte = *aligned_matrix.get(idx * c_len + c)?;
                        Residue::from_u8(byte)
                    } else {
                        None
                    }
                });
            }
        }
    }
}

pub trait VaultTreeExt<S: VaultStorage> {
    fn compute_cluster_phylogeny(
        &self,
        query: &TreeBuildQuery<'_>,
    ) -> anyhow::Result<PhylogeneticTree>;
}

impl PhylogeneticTree {
    fn empty(
        query: &TreeBuildQuery<'_>,
        total_active_seqs: u32,
        centroid_len: u16,
        centroid_residues: Vec<Residue>,
    ) -> Self {
        Self {
            cluster_id: query.cluster_id,
            algorithm: query.algorithm,
            metric: query.metric,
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
            centroid_residues,
        }
    }
}

fn assemble_tree_root(
    algorithm: TreeAlgorithm,
    nodes: &mut Vec<TreeNode>,
    dist_slab: &mut [f32],
    total_leaves: usize,
    max_nodes: usize,
) -> Option<TreeNodeId> {
    match total_leaves {
        1 => TreeNodeId::new(0),
        2 => Some(assemble_two_leaf_tree(nodes, dist_slab, max_nodes)),
        _ => match algorithm {
            TreeAlgorithm::NeighborJoining => Some(assemble_neighbor_joining(
                nodes,
                dist_slab,
                total_leaves,
                max_nodes,
            )),
            TreeAlgorithm::Upgma => Some(assemble_upgma(nodes, dist_slab, total_leaves, max_nodes)),
        },
    }
}

impl<S: VaultStorage> VaultTreeExt<S> for VaultReader<S> {
    /// Reconstructs a midpoint-balanced, ladderized [`PhylogeneticTree`] (Neighbor-Joining or UPGMA)
    /// directly from `.pvault` Section 3 (`CentroidArena`), Section 4 (`MetadataIndex`), and
    /// Section 5 (`DeltaArena`) in `< 2 ms`.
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

        let active_ids = sampling::collect_active_cluster_seq_ids(&meta, query.filtered_seqs);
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
        );
        let bio_count = partition.reps.len();
        let total_leaves = bio_count + usize::from(pinned_clean.is_some());

        if total_leaves == 0 || c_len == 0 {
            return Ok(PhylogeneticTree::empty(
                query,
                total_active_seqs,
                meta.centroid_len,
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

        let mut nodes = sampling::build_initial_leaf_nodes(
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

        let max_nodes = (2 * total_leaves).saturating_sub(1).max(1);
        let mut dist_slab = compute_pairwise_distance_slab(
            &aligned_matrix,
            total_leaves,
            c_len,
            max_nodes,
            query.metric,
            query.min_col_occupancy,
        );

        let root = assemble_tree_root(
            query.algorithm,
            &mut nodes,
            &mut dist_slab,
            total_leaves,
            max_nodes,
        )
        .ok_or_else(|| anyhow::anyhow!("Failed to resolve root TreeNodeId"))?;

        let (postorder_leaves, leaf_member_offsets, leaf_member_seq_ids) =
            finalize_tree_topology_and_csr(root, &mut nodes, &partition);

        let newick = format_newick_tree(root, &nodes);

        Ok(PhylogeneticTree {
            cluster_id: query.cluster_id,
            algorithm: query.algorithm,
            metric: query.metric,
            total_active_seqs,
            sampled_leaf_count: u16::try_from(total_leaves).unwrap_or(u16::MAX),
            centroid_len: meta.centroid_len,
            root: Some(root),
            nodes,
            postorder_leaves,
            leaf_member_offsets,
            leaf_member_seq_ids,
            newick,
            leaf_projection_slab: aligned_matrix,
            centroid_residues: profile.residues,
        })
    }
}
