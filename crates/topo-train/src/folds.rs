//! Deterministic 5-Fold Transitive `<30%`-ID Cluster-Stratified Cross-Validation Assignment
//! (`INV-TOPO-CLUSTER-CV-1`).
//!
//! Computes the exact transitive connected-component closure over `UniRef30` cluster IDs,
//! `sprot2503` cluster IDs, and exact `seq_hash64` hashes so neither homologous clusters nor
//! identical sequences stored under distinct accessions can ever straddle two CV folds.

use crate::types::{CanonicalClusterKey, LabelSourceTier, NUM_CV_FOLDS, TopoProteinClass};
use std::collections::{BTreeMap, HashMap};

/// Minimal per-protein input needed to assign deterministic transitive cluster-stratified CV folds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FoldCandidateKey {
    pub cluster_key: CanonicalClusterKey,
    pub u30_cid: Option<u32>,
    pub sprot_cid: Option<u32>,
    pub seq_hash64: u64,
    pub primary_class: TopoProteinClass,
    pub label_tier: LabelSourceTier,
}

#[derive(Clone, Debug)]
struct ClusterFoldGroup {
    canonical_key: CanonicalClusterKey,
    dominant_class: TopoProteinClass,
    dominant_tier: LabelSourceTier,
    member_indices: Vec<usize>,
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let grand = self.parent[self.parent[x]];
            self.parent[x] = grand;
            x = grand;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Assigns deterministic fold IDs (`0..5`) to every candidate in `items` such that:
/// 1. 100% of proteins transitively connected by `u30_cid`, `sprot_cid`, or `seq_hash64` land in
///    the identical fold (`0` cluster or exact-sequence leakage across folds).
/// 2. Connected components are ordered deterministically rarest-class-first (`Tat`, `SecSpii`,
///    `BetaOmp`, `Ctp`, `Mtp`, `SecSpi`, `AlphaTm`, `Globular`), independent of input permutation.
/// 3. Each component is assigned greedily to minimize `(fold_class_tier_clusters,
///    fold_class_clusters, fold_total_proteins, fold_idx)`.
#[must_use]
pub fn assign_cluster_stratified_folds(items: &[FoldCandidateKey]) -> Vec<u8> {
    if items.is_empty() {
        return Vec::new();
    }

    let mut dsu = DisjointSet::new(items.len());
    let mut seen_u30: HashMap<u32, usize> = HashMap::new();
    let mut seen_sprot: HashMap<u32, usize> = HashMap::new();
    let mut seen_hash: HashMap<u64, usize> = HashMap::new();

    for (idx, item) in items.iter().enumerate() {
        if let Some(u30) = item.u30_cid {
            if let Some(&prev) = seen_u30.get(&u30) {
                dsu.union(idx, prev);
            } else {
                seen_u30.insert(u30, idx);
            }
        }
        if let Some(sp) = item.sprot_cid {
            if let Some(&prev) = seen_sprot.get(&sp) {
                dsu.union(idx, prev);
            } else {
                seen_sprot.insert(sp, idx);
            }
        }
        if let Some(&prev) = seen_hash.get(&item.seq_hash64) {
            dsu.union(idx, prev);
        } else {
            seen_hash.insert(item.seq_hash64, idx);
        }
    }

    let mut by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for idx in 0..items.len() {
        let root = dsu.find(idx);
        by_root.entry(root).or_default().push(idx);
    }

    let mut groups: Vec<ClusterFoldGroup> = Vec::with_capacity(by_root.len());
    for member_indices in by_root.into_values() {
        let canonical_key = member_indices
            .iter()
            .map(|&idx| items[idx].cluster_key)
            .min()
            .unwrap_or(CanonicalClusterKey::Singleton(0));
        let (dominant_class, dominant_tier) = member_indices
            .iter()
            .map(|&idx| (items[idx].primary_class, items[idx].label_tier))
            .min_by_key(|&(cls, tier)| (cls.cv_rarity_rank(), cls as u8, tier as u8))
            .unwrap_or((TopoProteinClass::Globular, LabelSourceTier::Gold269));
        groups.push(ClusterFoldGroup {
            canonical_key,
            dominant_class,
            dominant_tier,
            member_indices,
        });
    }

    // Sort groups rarest-class-first, largest component first, canonical key tie-breaker.
    groups.sort_unstable_by(|a, b| {
        a.dominant_class
            .cv_rarity_rank()
            .cmp(&b.dominant_class.cv_rarity_rank())
            .then_with(|| (a.dominant_tier as u8).cmp(&(b.dominant_tier as u8)))
            .then_with(|| b.member_indices.len().cmp(&a.member_indices.len()))
            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
    });

    let mut fold_class_tier =
        [[[0usize; LabelSourceTier::COUNT]; TopoProteinClass::COUNT]; NUM_CV_FOLDS];
    let mut fold_class = [[0usize; TopoProteinClass::COUNT]; NUM_CV_FOLDS];
    let mut fold_proteins = [0usize; NUM_CV_FOLDS];
    let mut out = vec![0u8; items.len()];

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
        fold_proteins[best_fold] += group.member_indices.len();
        let fold_u8 = u8::try_from(best_fold).unwrap_or(0);
        for &idx in &group.member_indices {
            out[idx] = fold_u8;
        }
    }

    out
}
