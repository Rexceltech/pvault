//! Deterministic 5-Fold `<30%`-ID Cluster-Stratified Cross-Validation Assignment
//! (`INV-TOPO-CLUSTER-CV-1`).

use crate::types::{CanonicalClusterKey, LabelSourceTier, NUM_CV_FOLDS, TopoProteinClass};
use std::collections::BTreeMap;

/// Minimal per-protein input needed to assign deterministic cluster-stratified CV folds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FoldCandidateKey {
    pub cluster_key: CanonicalClusterKey,
    pub primary_class: TopoProteinClass,
    pub label_tier: LabelSourceTier,
}

#[derive(Clone, Debug)]
struct ClusterFoldGroup {
    cluster_key: CanonicalClusterKey,
    dominant_class: TopoProteinClass,
    dominant_tier: LabelSourceTier,
    member_count: usize,
}

/// Assigns deterministic fold IDs (`0..5`) to every candidate in `items` such that:
/// 1. 100% of proteins sharing the same [`CanonicalClusterKey`] land in the identical fold.
/// 2. Clusters are ordered deterministically rarest-class-first (`Tat`, `SecSpii`, `BetaOmp`,
///    `Ctp`, `Mtp`, `SecSpi`, `AlphaTm`, `Globular`), independent of input slice permutation.
/// 3. Each cluster is assigned greedily to minimize `(fold_class_tier_clusters,
///    fold_class_clusters, fold_total_proteins, fold_idx)`.
#[must_use]
pub fn assign_cluster_stratified_folds(items: &[FoldCandidateKey]) -> Vec<u8> {
    if items.is_empty() {
        return Vec::new();
    }

    // Group members by canonical cluster key in deterministic BTreeMap order.
    let mut by_cluster: BTreeMap<CanonicalClusterKey, Vec<(TopoProteinClass, LabelSourceTier)>> =
        BTreeMap::new();
    for item in items {
        by_cluster
            .entry(item.cluster_key)
            .or_default()
            .push((item.primary_class, item.label_tier));
    }

    let mut groups: Vec<ClusterFoldGroup> = Vec::with_capacity(by_cluster.len());
    for (cluster_key, members) in by_cluster {
        let (dominant_class, dominant_tier) = members
            .iter()
            .copied()
            .min_by_key(|&(cls, tier)| (cls.cv_rarity_rank(), cls as u8, tier as u8))
            .unwrap_or((TopoProteinClass::Globular, LabelSourceTier::Gold269));
        groups.push(ClusterFoldGroup {
            cluster_key,
            dominant_class,
            dominant_tier,
            member_count: members.len(),
        });
    }

    // Sort groups rarest-class-first, largest cluster first, canonical cluster key tie-breaker.
    groups.sort_unstable_by(|a, b| {
        a.dominant_class
            .cv_rarity_rank()
            .cmp(&b.dominant_class.cv_rarity_rank())
            .then_with(|| (a.dominant_tier as u8).cmp(&(b.dominant_tier as u8)))
            .then_with(|| b.member_count.cmp(&a.member_count))
            .then_with(|| a.cluster_key.cmp(&b.cluster_key))
    });

    let mut fold_class_tier =
        [[[0usize; LabelSourceTier::COUNT]; TopoProteinClass::COUNT]; NUM_CV_FOLDS];
    let mut fold_class = [[0usize; TopoProteinClass::COUNT]; NUM_CV_FOLDS];
    let mut fold_proteins = [0usize; NUM_CV_FOLDS];
    let mut cluster_to_fold: BTreeMap<CanonicalClusterKey, u8> = BTreeMap::new();

    for group in &groups {
        let c_idx = group.dominant_class as usize;
        let t_idx = group.dominant_tier as usize;
        let best_fold = (0..NUM_CV_FOLDS)
            .min_by_key(|&f| {
                (
                    fold_class_tier[f][c_idx][t_idx],
                    fold_class[f][c_idx],
                    fold_proteins[f],
                    f,
                )
            })
            .unwrap_or(0);
        fold_class_tier[best_fold][c_idx][t_idx] += 1;
        fold_class[best_fold][c_idx] += 1;
        fold_proteins[best_fold] += group.member_count;
        let fold_u8 = u8::try_from(best_fold).unwrap_or(0);
        cluster_to_fold.insert(group.cluster_key, fold_u8);
    }

    items
        .iter()
        .map(|item| cluster_to_fold.get(&item.cluster_key).copied().unwrap_or(0))
        .collect()
}
