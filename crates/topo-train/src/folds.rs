//! Deterministic 5-Fold Transitive `<30%`-ID Cluster & Pairwise Smith–Waterman Cross-Validation
//! Assignment (`INV-TOPO-CLUSTER-CV-1`, `INV-TOPO-V4-PAIRWISE-CV-2`).
//!
//! Computes the exact transitive connected-component closure over:
//! 1. `UniRef30` cluster IDs (`u30_cid`),
//! 2. `sprot2503` cluster IDs (`sprot_cid`),
//! 3. exact `seq_hash64` hashes, AND (under `INV-TOPO-V4-PAIRWISE-CV-2`)
//! 4. exact symmetric, permutation-invariant non-SEG pairwise local Smith–Waterman
//!    (`BLOSUM62 -11/-1`, `>= 30%` identity over `>= 40 aa` at `E <= 1e-3`, OR `>= 30%` over
//!    N-terminal `70 aa`), oriented canonically by `(seq.len(), seq_hash64, accession)` so
//!    `L_q = min(L_i, L_j)` and `HoistedPairwiseQuery` is built once per shorter sequence.

use crate::quarantine_homolog::{HoistedPairwiseQuery, PairwiseSwDbStats, canonicalize_aa21};
use crate::types::{CanonicalClusterKey, LabelSourceTier, NUM_CV_FOLDS, TopoProteinClass};
use anyhow::{Result, bail};
use pvault_core::search::align_dp::AlignerScratch;
use pvault_core::types::Residue;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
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

/// Per-protein sequence & metadata input for exact pairwise `<30%`-ID SW fold partitioning.
#[derive(Copy, Clone, Debug)]
pub struct PairwiseFoldCandidate<'a> {
    pub key: FoldCandidateKey,
    pub accession: &'a str,
    pub seq: &'a [Residue],
}

/// Fail-closed post-assignment cross-fold leakage audit receipt persisted in `manifest.json`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossFoldLeakageReceipt {
    pub cross_fold_pairs_30pct: usize,
    pub cross_fold_dup_seq_hash: usize,
    pub cross_fold_shared_u30: usize,
    pub cross_fold_shared_sprot: usize,
    pub pairwise_sw_edges_added: usize,
    pub exhaustive_sw_verified: bool,
}

impl CrossFoldLeakageReceipt {
    /// Returns `true` iff zero cross-fold leakage occurred across all checked axes.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.cross_fold_pairs_30pct == 0
            && self.cross_fold_dup_seq_hash == 0
            && self.cross_fold_shared_u30 == 0
            && self.cross_fold_shared_sprot == 0
    }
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

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if ra < rb {
            self.parent[rb] = ra;
        } else {
            self.parent[ra] = rb;
        }
        true
    }
}

/// Assigns deterministic fold IDs (`0..5`) using exact `u30_cid`, `sprot_cid`, and `seq_hash64`
/// transitive connected components (`INV-TOPO-CLUSTER-CV-1`).
#[must_use]
pub fn assign_cluster_stratified_folds(items: &[FoldCandidateKey]) -> Vec<u8> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut dsu = build_exact_cluster_dsu(items);
    stratify_dsu_into_folds(items, &mut dsu)
}

/// Assigns deterministic, permutation-invariant fold IDs (`0..5`) uniting all exact cluster/hash
/// edges AND all canonical symmetric non-SEG pairwise `<30%`-ID SW homolog edges
/// (`INV-TOPO-V4-PAIRWISE-CV-2`), returning `(fold_ids, pairwise_sw_edges_added)`.
#[must_use]
pub fn assign_pairwise_sw_stratified_folds(
    items: &[PairwiseFoldCandidate<'_>],
) -> (Vec<u8>, usize) {
    if items.is_empty() {
        return (Vec::new(), 0);
    }
    let keys: Vec<FoldCandidateKey> = items.iter().map(|c| c.key).collect();
    let mut dsu = build_exact_cluster_dsu(&keys);

    // Canonicalize sequences to exact 21-letter `aa_u8` alphabet and establish strict canonical
    // order `(seq.len(), seq_hash64, accession)` for symmetric permutation-invariant pair orientation.
    let canon_seqs: Vec<Vec<Residue>> = items.iter().map(|c| canonicalize_aa21(c.seq)).collect();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        canon_seqs[a]
            .len()
            .cmp(&canon_seqs[b].len())
            .then_with(|| items[a].key.seq_hash64.cmp(&items[b].key.seq_hash64))
            .then_with(|| items[a].accession.cmp(items[b].accession))
    });

    // Pre-snapshot initial DSU component roots so parallel workers skip already-linked pairs.
    let init_roots: Vec<usize> = (0..items.len()).map(|i| dsu.find(i)).collect();
    let seq_refs: Vec<&[Residue]> = canon_seqs.iter().map(Vec::as_slice).collect();
    let db_stats = PairwiseSwDbStats::from_sequences(&seq_refs);

    let sw_edges: Vec<(usize, usize)> = (0..order.len())
        .into_par_iter()
        .map_init(AlignerScratch::default, |aligner, pos_i| {
            let idx_i = order[pos_i];
            let root_i = init_roots[idx_i];
            let query = HoistedPairwiseQuery::new(&canon_seqs[idx_i], db_stats);
            let mut local_edges = Vec::new();
            for &idx_j in &order[(pos_i + 1)..] {
                if init_roots[idx_j] == root_i {
                    continue;
                }
                if query.matches_target(&canon_seqs[idx_j], aligner) {
                    local_edges.push((idx_i, idx_j));
                }
            }
            local_edges
        })
        .flatten()
        .collect();

    let mut edges_added = 0usize;
    for (a, b) in sw_edges {
        if dsu.union(a, b) {
            edges_added += 1;
        }
    }

    let folds = stratify_dsu_into_folds(&keys, &mut dsu);
    (folds, edges_added)
}

/// Independently verifies that `fold_ids` contains ZERO cross-fold duplicates, ZERO cross-fold
/// shared `u30`/`sprot` cluster IDs, and (when `check_exhaustive_sw == true`) ZERO cross-fold
/// `>= 30%`-ID pairwise SW homolog pairs (`INV-TOPO-V4-PAIRWISE-CV-2`), failing closed on any leak.
pub fn verify_cross_fold_zero_leakage(
    items: &[PairwiseFoldCandidate<'_>],
    fold_ids: &[u8],
    pairwise_sw_edges_added: usize,
    check_exhaustive_sw: bool,
) -> Result<CrossFoldLeakageReceipt> {
    if items.len() != fold_ids.len() {
        bail!(
            "INV-TOPO-V4-PAIRWISE-CV-2: fold_ids length {} != candidates length {}",
            fold_ids.len(),
            items.len()
        );
    }
    let mut receipt = CrossFoldLeakageReceipt {
        pairwise_sw_edges_added,
        exhaustive_sw_verified: check_exhaustive_sw,
        ..CrossFoldLeakageReceipt::default()
    };

    let mut hash_fold: HashMap<u64, u8> = HashMap::with_capacity(items.len());
    let mut u30_fold: HashMap<u32, u8> = HashMap::new();
    let mut sprot_fold: HashMap<u32, u8> = HashMap::new();
    for (item, &f) in items.iter().zip(fold_ids.iter()) {
        if let Some(&prev_f) = hash_fold.get(&item.key.seq_hash64) {
            if prev_f != f {
                receipt.cross_fold_dup_seq_hash += 1;
            }
        } else {
            hash_fold.insert(item.key.seq_hash64, f);
        }
        if let Some(u30) = item.key.u30_cid {
            if let Some(&prev_f) = u30_fold.get(&u30) {
                if prev_f != f {
                    receipt.cross_fold_shared_u30 += 1;
                }
            } else {
                u30_fold.insert(u30, f);
            }
        }
        if let Some(sp) = item.key.sprot_cid {
            if let Some(&prev_f) = sprot_fold.get(&sp) {
                if prev_f != f {
                    receipt.cross_fold_shared_sprot += 1;
                }
            } else {
                sprot_fold.insert(sp, f);
            }
        }
    }

    if check_exhaustive_sw && items.len() >= 2 {
        let canon_seqs: Vec<Vec<Residue>> =
            items.iter().map(|c| canonicalize_aa21(c.seq)).collect();
        let mut order: Vec<usize> = (0..items.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            canon_seqs[a]
                .len()
                .cmp(&canon_seqs[b].len())
                .then_with(|| items[a].key.seq_hash64.cmp(&items[b].key.seq_hash64))
                .then_with(|| items[a].accession.cmp(items[b].accession))
        });
        let seq_refs: Vec<&[Residue]> = canon_seqs.iter().map(Vec::as_slice).collect();
        let db_stats = PairwiseSwDbStats::from_sequences(&seq_refs);

        receipt.cross_fold_pairs_30pct = (0..order.len())
            .into_par_iter()
            .map_init(AlignerScratch::default, |aligner, pos_i| {
                let idx_i = order[pos_i];
                let fold_i = fold_ids[idx_i];
                let query = HoistedPairwiseQuery::new(&canon_seqs[idx_i], db_stats);
                let mut leaks = 0usize;
                for &idx_j in &order[(pos_i + 1)..] {
                    if fold_ids[idx_j] == fold_i {
                        continue;
                    }
                    if query.matches_target(&canon_seqs[idx_j], aligner) {
                        leaks += 1;
                    }
                }
                leaks
            })
            .sum();
    }

    if !receipt.is_zero() {
        bail!(
            "INV-TOPO-V4-PAIRWISE-CV-2 VIOLATION: cross-fold leakage detected \
             (sw_pairs_30pct={}, dup_seq_hash={}, shared_u30={}, shared_sprot={}); aborting commit",
            receipt.cross_fold_pairs_30pct,
            receipt.cross_fold_dup_seq_hash,
            receipt.cross_fold_shared_u30,
            receipt.cross_fold_shared_sprot
        );
    }
    Ok(receipt)
}

fn build_exact_cluster_dsu(items: &[FoldCandidateKey]) -> DisjointSet {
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
    dsu
}

fn stratify_dsu_into_folds(items: &[FoldCandidateKey], dsu: &mut DisjointSet) -> Vec<u8> {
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
