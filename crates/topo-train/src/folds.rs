//! Deterministic 5-Fold Transitive `<30%`-ID Cluster, Indexed Near-Linear CSR Pairwise
//! Smith–Waterman, & Anti-Snowballing N-Term `70 aa` Cross-Validation Partitioning
//! (`INV-TOPO-CLUSTER-CV-1`, `INV-TOPO-V4-PAIRWISE-CV-2`, `INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`).
//!
//! Computes the exact transitive connected-component closure over:
//! 1. `UniRef30` cluster IDs (`u30_cid`),
//! 2. `sprot2503` cluster IDs (`sprot_cid`),
//! 3. exact `seq_hash64` hashes, AND
//! 4. near-linear flat 1D CSR multi-seed inverted-index + exact SIMD local Smith–Waterman
//!    (`BLOSUM62 -11/-1`, `E <= 1e-3`):
//!    - full-chain `>= 30%`-ID over `>= 40 aa` aligned, AND
//!    - anti-snowballing gated N-terminal `70 aa`: high-complexity non-hydrophobic-run seeds
//!      (forbidding raw `k=5` edges, homopolymers, and `{L,I,V,A,F,M}`-only seeds) paired with
//!      diagonal-consistent `BLOSUM62 (-11/-1)` local SW `E <= 1e-3` AND `>= 30%`-ID over
//!      `>= 20 aa` aligned.
//!
//! Enforces fail-closed post-partition assertions:
//! - `0` cross-fold full-length or gated N-term homology pairs,
//! - `0` duplicate `seq_hash64` or shared `u30`/`sprot` cluster IDs across folds,
//! - `max_component_size < 10%` of any topology class or `LOC10` compartment with `n >= 50`,
//! - every fold `0..5` receives `>= 12%` of every topology class and `LOC10` compartment
//!   (for classes/compartments with `n >= 10`).

use crate::quarantine_homolog::{
    LocalHomologScratch, PairwiseCvEdgeKind, PairwiseCvHomologIndex, canonicalize_aa21,
};
use crate::types::{
    CanonicalClusterKey, LabelSourceTier, NUM_CV_FOLDS, TopoProteinClass, loc10_bits,
};
use anyhow::{Result, bail};
use pvault_core::types::Residue;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

const TOTAL_STRAT_LABELS: usize = TopoProteinClass::COUNT + loc10_bits::COUNT;
const MIN_N_FOR_MAX_COMPONENT_GUARD: usize = 50;
const MIN_N_FOR_FOLD_FLOOR_GUARD: usize = 10;
const MAX_COMPONENT_PCT_NUM: usize = 10;
const MIN_FOLD_PCT_NUM: usize = 12;

/// Minimal per-protein input needed to assign deterministic transitive cluster-stratified CV folds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FoldCandidateKey {
    pub cluster_key: CanonicalClusterKey,
    pub u30_cid: Option<u32>,
    pub sprot_cid: Option<u32>,
    pub seq_hash64: u64,
    pub primary_class: TopoProteinClass,
    pub label_tier: LabelSourceTier,
    pub has_topology_crf_label: bool,
    pub loc10_mask: u16,
}

/// Per-protein sequence & metadata input for indexed pairwise `<30%`-ID SW fold partitioning.
#[derive(Copy, Clone, Debug)]
pub struct PairwiseFoldCandidate<'a> {
    pub key: FoldCandidateKey,
    pub accession: &'a str,
    pub seq: &'a [Residue],
}

/// Per-class or per-compartment fold balance & max-component telemetry.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassFoldBalanceStats {
    pub total: usize,
    pub max_component_size: usize,
    pub per_fold: [usize; NUM_CV_FOLDS],
}

impl ClassFoldBalanceStats {
    #[inline]
    #[must_use]
    pub fn max_component_pct(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            (self.max_component_size as f64) * 100.0 / (self.total as f64)
        }
    }

    #[inline]
    #[must_use]
    pub fn min_fold_pct(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            let min_f = self.per_fold.iter().copied().min().unwrap_or(0);
            (min_f as f64) * 100.0 / (self.total as f64)
        }
    }
}

/// Fail-closed anti-snowballing & fold-balance audit receipt (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldBalanceReceipt {
    pub by_topo_class: BTreeMap<String, ClassFoldBalanceStats>,
    pub by_loc10_compartment: BTreeMap<String, ClassFoldBalanceStats>,
}

/// Fail-closed post-assignment cross-fold leakage audit receipt persisted in `manifest.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossFoldLeakageReceipt {
    pub cross_fold_pairs_30pct: usize,
    #[serde(default)]
    pub cross_fold_nterm_pairs_30pct: usize,
    pub cross_fold_dup_seq_hash: usize,
    pub cross_fold_shared_u30: usize,
    pub cross_fold_shared_sprot: usize,
    pub pairwise_sw_edges_added: usize,
    #[serde(default)]
    pub nterm_sw_edges_added: usize,
    pub exhaustive_sw_verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_balance: Option<FoldBalanceReceipt>,
}

impl CrossFoldLeakageReceipt {
    /// Returns `true` iff zero cross-fold leakage occurred across all checked axes.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.cross_fold_pairs_30pct == 0
            && self.cross_fold_nterm_pairs_30pct == 0
            && self.cross_fold_dup_seq_hash == 0
            && self.cross_fold_shared_u30 == 0
            && self.cross_fold_shared_sprot == 0
    }
}

/// Complete output of [`assign_pairwise_sw_stratified_folds_detailed`].
#[derive(Clone, Debug)]
pub struct PairwiseFoldAssignment {
    pub fold_ids: Vec<u8>,
    pub full_sw_edges_added: usize,
    pub nterm_sw_edges_added: usize,
    pub fold_balance: FoldBalanceReceipt,
}

#[derive(Clone, Debug)]
struct ComponentGroup {
    canonical_key: CanonicalClusterKey,
    dominant_class: TopoProteinClass,
    dominant_tier: LabelSourceTier,
    label_counts: [usize; TOTAL_STRAT_LABELS],
    rarest_global_count: usize,
    rarest_label_idx: usize,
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
    let (folds, _balance) = stratify_dsu_into_folds(items, &mut dsu);
    folds
}

/// Assigns deterministic, permutation-invariant fold IDs (`0..5`) uniting exact cluster/hash edges
/// AND indexed near-linear CSR pairwise `<30%`-ID full-chain + anti-snowballing gated N-term
/// `70 aa` SW homolog edges (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`), returning
/// `(fold_ids, total_sw_edges_added)`.
#[must_use]
pub fn assign_pairwise_sw_stratified_folds(
    items: &[PairwiseFoldCandidate<'_>],
) -> (Vec<u8>, usize) {
    match assign_pairwise_sw_stratified_folds_detailed(items) {
        Ok(res) => (
            res.fold_ids,
            res.full_sw_edges_added + res.nterm_sw_edges_added,
        ),
        Err(_) => (Vec::new(), 0),
    }
}

/// Detailed variant of [`assign_pairwise_sw_stratified_folds`] returning full-chain and gated
/// N-term edge counts plus the complete [`FoldBalanceReceipt`].
pub fn assign_pairwise_sw_stratified_folds_detailed(
    items: &[PairwiseFoldCandidate<'_>],
) -> Result<PairwiseFoldAssignment> {
    if items.is_empty() {
        return Ok(PairwiseFoldAssignment {
            fold_ids: Vec::new(),
            full_sw_edges_added: 0,
            nterm_sw_edges_added: 0,
            fold_balance: FoldBalanceReceipt::default(),
        });
    }
    let keys: Vec<FoldCandidateKey> = items.iter().map(|c| c.key).collect();
    let mut dsu = build_exact_cluster_dsu(&keys);

    let (canon_seqs, order) = build_canonical_order(items);
    let ordered_refs: Vec<&[Residue]> = order.iter().map(|&i| canon_seqs[i].as_slice()).collect();
    let index = PairwiseCvHomologIndex::build(&ordered_refs)?;

    let init_roots: Vec<usize> = (0..items.len()).map(|i| dsu.find(i)).collect();
    let ordered_roots: Vec<usize> = order.iter().map(|&i| init_roots[i]).collect();

    let sw_edges: Vec<(usize, usize, PairwiseCvEdgeKind)> = (0..order.len())
        .into_par_iter()
        .map_init(
            || (LocalHomologScratch::default(), Vec::new()),
            |(scratch, local_buf), pos_i| {
                let root_i = ordered_roots[pos_i];
                index.find_matches_after(
                    pos_i,
                    |pos_j| ordered_roots[pos_j] == root_i,
                    scratch,
                    local_buf,
                );
                let idx_i = order[pos_i];
                local_buf
                    .iter()
                    .map(|&(pos_j, kind)| (idx_i, order[pos_j], kind))
                    .collect::<Vec<_>>()
            },
        )
        .flatten()
        .collect();

    let mut full_sw_edges_added = 0usize;
    let mut nterm_sw_edges_added = 0usize;
    for (a, b, kind) in sw_edges {
        if dsu.union(a, b) {
            match kind {
                PairwiseCvEdgeKind::FullChain => full_sw_edges_added += 1,
                PairwiseCvEdgeKind::GatedNterm => nterm_sw_edges_added += 1,
            }
        }
    }

    let (fold_ids, fold_balance) = stratify_dsu_into_folds(&keys, &mut dsu);
    Ok(PairwiseFoldAssignment {
        fold_ids,
        full_sw_edges_added,
        nterm_sw_edges_added,
        fold_balance,
    })
}

/// Validates anti-snowballing component-size (`< 10%` for `n >= 50`) and per-fold balance floor
/// (`>= 12%` in every fold `0..5` for `n >= 10`) fail-closed (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`).
pub fn verify_fold_balance_invariants(balance: &FoldBalanceReceipt) -> Result<()> {
    for (label, stats) in &balance.by_topo_class {
        check_single_balance_entry("topology class", label, stats)?;
    }
    for (label, stats) in &balance.by_loc10_compartment {
        check_single_balance_entry("LOC10 compartment", label, stats)?;
    }
    Ok(())
}

fn check_single_balance_entry(
    axis: &str,
    label: &str,
    stats: &ClassFoldBalanceStats,
) -> Result<()> {
    if stats.total >= MIN_N_FOR_MAX_COMPONENT_GUARD
        && stats
            .max_component_size
            .saturating_mul(MAX_COMPONENT_PCT_NUM)
            >= stats.total
    {
        bail!(
            "INV-TOPO-V5-NTERM-HOMOLOGY-CV-2 VIOLATION: anti-snowballing guard failed for {axis} \
             '{label}': max_component_size={} ({:.2}%) >= 10% of n={}",
            stats.max_component_size,
            stats.max_component_pct(),
            stats.total
        );
    }
    if stats.total >= MIN_N_FOR_FOLD_FLOOR_GUARD {
        for (fold_idx, &cnt) in stats.per_fold.iter().enumerate() {
            if cnt.saturating_mul(100) < stats.total.saturating_mul(MIN_FOLD_PCT_NUM) {
                bail!(
                    "INV-TOPO-V5-NTERM-HOMOLOGY-CV-2 VIOLATION: fold balance floor failed for \
                     {axis} '{label}': fold {fold_idx} has {cnt}/{} ({:.2}%) < 12% \
                     (per_fold={:?})",
                    stats.total,
                    (cnt as f64) * 100.0 / (stats.total as f64),
                    stats.per_fold
                );
            }
        }
    }
    Ok(())
}

/// Independently verifies that `fold_ids` contains ZERO cross-fold duplicates, ZERO cross-fold
/// shared `u30`/`sprot` cluster IDs, and (when `check_sw == true`) ZERO cross-fold full-length
/// (`>= 40 aa`) or anti-snowballing gated N-term (`>= 20 aa`) `>= 30%`-ID SW homolog pairs
/// (`INV-TOPO-V5-NTERM-HOMOLOGY-CV-2`), failing closed on any leak.
pub fn verify_cross_fold_zero_leakage(
    items: &[PairwiseFoldCandidate<'_>],
    fold_ids: &[u8],
    pairwise_sw_edges_added: usize,
    check_sw: bool,
) -> Result<CrossFoldLeakageReceipt> {
    verify_cross_fold_zero_leakage_detailed(
        items,
        fold_ids,
        pairwise_sw_edges_added,
        0,
        None,
        check_sw,
    )
}

/// Detailed verifier enforcing zero cross-fold leakage AND (when provided) fail-closed
/// [`FoldBalanceReceipt`] anti-snowballing & fold-balance guards.
pub fn verify_cross_fold_zero_leakage_detailed(
    items: &[PairwiseFoldCandidate<'_>],
    fold_ids: &[u8],
    full_sw_edges_added: usize,
    nterm_sw_edges_added: usize,
    fold_balance: Option<FoldBalanceReceipt>,
    check_sw: bool,
) -> Result<CrossFoldLeakageReceipt> {
    if items.len() != fold_ids.len() {
        bail!(
            "INV-TOPO-V5-NTERM-HOMOLOGY-CV-2: fold_ids length {} != candidates length {}",
            fold_ids.len(),
            items.len()
        );
    }
    let mut receipt = CrossFoldLeakageReceipt {
        pairwise_sw_edges_added: full_sw_edges_added,
        nterm_sw_edges_added,
        exhaustive_sw_verified: check_sw,
        fold_balance,
        ..CrossFoldLeakageReceipt::default()
    };

    check_exact_cross_fold_keys(items, fold_ids, &mut receipt);

    if check_sw && items.len() >= 2 {
        let (canon_seqs, order) = build_canonical_order(items);
        let ordered_refs: Vec<&[Residue]> =
            order.iter().map(|&i| canon_seqs[i].as_slice()).collect();
        let index = PairwiseCvHomologIndex::build(&ordered_refs)?;
        let ordered_folds: Vec<u8> = order.iter().map(|&i| fold_ids[i]).collect();

        let (full_leaks, nterm_leaks) = (0..order.len())
            .into_par_iter()
            .map_init(
                || (LocalHomologScratch::default(), Vec::new()),
                |(scratch, local_buf), pos_i| {
                    let fold_i = ordered_folds[pos_i];
                    index.find_matches_after(
                        pos_i,
                        |pos_j| ordered_folds[pos_j] == fold_i,
                        scratch,
                        local_buf,
                    );
                    let mut fl = 0usize;
                    let mut nl = 0usize;
                    for &(_, kind) in local_buf.iter() {
                        match kind {
                            PairwiseCvEdgeKind::FullChain => fl += 1,
                            PairwiseCvEdgeKind::GatedNterm => nl += 1,
                        }
                    }
                    (fl, nl)
                },
            )
            .reduce(|| (0usize, 0usize), |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1));

        receipt.cross_fold_pairs_30pct = full_leaks;
        receipt.cross_fold_nterm_pairs_30pct = nterm_leaks;
    }

    if !receipt.is_zero() {
        bail!(
            "INV-TOPO-V5-NTERM-HOMOLOGY-CV-2 VIOLATION: cross-fold leakage detected \
             (full_sw_pairs={}, nterm_sw_pairs={}, dup_seq_hash={}, shared_u30={}, shared_sprot={}); \
             aborting commit",
            receipt.cross_fold_pairs_30pct,
            receipt.cross_fold_nterm_pairs_30pct,
            receipt.cross_fold_dup_seq_hash,
            receipt.cross_fold_shared_u30,
            receipt.cross_fold_shared_sprot
        );
    }
    if let Some(ref balance) = receipt.fold_balance {
        verify_fold_balance_invariants(balance)?;
    }
    Ok(receipt)
}

fn check_exact_cross_fold_keys(
    items: &[PairwiseFoldCandidate<'_>],
    fold_ids: &[u8],
    receipt: &mut CrossFoldLeakageReceipt,
) {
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
}

fn build_canonical_order(items: &[PairwiseFoldCandidate<'_>]) -> (Vec<Vec<Residue>>, Vec<usize>) {
    let canon_seqs: Vec<Vec<Residue>> = items.iter().map(|c| canonicalize_aa21(c.seq)).collect();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        canon_seqs[a]
            .len()
            .cmp(&canon_seqs[b].len())
            .then_with(|| items[a].key.seq_hash64.cmp(&items[b].key.seq_hash64))
            .then_with(|| items[a].accession.cmp(items[b].accession))
    });
    (canon_seqs, order)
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

fn accumulate_item_labels(key: &FoldCandidateKey, counts: &mut [usize; TOTAL_STRAT_LABELS]) {
    if key.has_topology_crf_label {
        counts[key.primary_class as usize] += 1;
    }
    let mut mask = key.loc10_mask & loc10_bits::VALID_MASK;
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        counts[TopoProteinClass::COUNT + bit] += 1;
        mask &= mask - 1;
    }
}

fn stratify_dsu_into_folds(
    items: &[FoldCandidateKey],
    dsu: &mut DisjointSet,
) -> (Vec<u8>, FoldBalanceReceipt) {
    let mut global_counts = [0usize; TOTAL_STRAT_LABELS];
    for item in items {
        accumulate_item_labels(item, &mut global_counts);
    }

    let mut by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for idx in 0..items.len() {
        let root = dsu.find(idx);
        by_root.entry(root).or_default().push(idx);
    }

    let mut max_comp_per_label = [0usize; TOTAL_STRAT_LABELS];
    let mut groups: Vec<ComponentGroup> = Vec::with_capacity(by_root.len());
    for member_indices in by_root.into_values() {
        let mut label_counts = [0usize; TOTAL_STRAT_LABELS];
        for &idx in &member_indices {
            accumulate_item_labels(&items[idx], &mut label_counts);
        }
        let mut rarest_global_count = usize::MAX;
        let mut rarest_label_idx = TOTAL_STRAT_LABELS;
        for (l, &cnt) in label_counts.iter().enumerate() {
            if cnt > 0 {
                if cnt > max_comp_per_label[l] {
                    max_comp_per_label[l] = cnt;
                }
                let g = global_counts[l];
                if g < rarest_global_count || (g == rarest_global_count && l < rarest_label_idx) {
                    rarest_global_count = g;
                    rarest_label_idx = l;
                }
            }
        }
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
        groups.push(ComponentGroup {
            canonical_key,
            dominant_class,
            dominant_tier,
            label_counts,
            rarest_global_count,
            rarest_label_idx,
            member_indices,
        });
    }

    // Place rarest-label and largest components first for tight multi-label fold balance.
    groups.sort_unstable_by(|a, b| {
        a.rarest_global_count
            .cmp(&b.rarest_global_count)
            .then_with(|| a.rarest_label_idx.cmp(&b.rarest_label_idx))
            .then_with(|| b.member_indices.len().cmp(&a.member_indices.len()))
            .then_with(|| (a.dominant_tier as u8).cmp(&(b.dominant_tier as u8)))
            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
    });

    let mut fold_label_counts = [[0usize; TOTAL_STRAT_LABELS]; NUM_CV_FOLDS];
    let mut fold_class_tier =
        [[[0usize; LabelSourceTier::COUNT]; TopoProteinClass::COUNT]; NUM_CV_FOLDS];
    let mut fold_proteins = [0usize; NUM_CV_FOLDS];
    let mut out = vec![0u8; items.len()];

    for group in &groups {
        let best_fold = select_best_fold_for_group(
            group,
            &global_counts,
            &fold_label_counts,
            &fold_class_tier,
            &fold_proteins,
        );
        for (l, &cnt) in group.label_counts.iter().enumerate() {
            fold_label_counts[best_fold][l] += cnt;
        }
        fold_class_tier[best_fold][group.dominant_class as usize][group.dominant_tier as usize] +=
            group.member_indices.len();
        fold_proteins[best_fold] += group.member_indices.len();
        let fold_u8 = u8::try_from(best_fold).unwrap_or(0);
        for &idx in &group.member_indices {
            out[idx] = fold_u8;
        }
    }

    let balance =
        build_fold_balance_receipt(&global_counts, &max_comp_per_label, &fold_label_counts);
    (out, balance)
}

fn select_best_fold_for_group(
    group: &ComponentGroup,
    global_counts: &[usize; TOTAL_STRAT_LABELS],
    fold_label_counts: &[[usize; TOTAL_STRAT_LABELS]; NUM_CV_FOLDS],
    fold_class_tier: &[[[usize; LabelSourceTier::COUNT]; TopoProteinClass::COUNT]; NUM_CV_FOLDS],
    fold_proteins: &[usize; NUM_CV_FOLDS],
) -> usize {
    let c_idx = group.dominant_class as usize;
    let t_idx = group.dominant_tier as usize;
    let r_idx = group.rarest_label_idx;
    (0..NUM_CV_FOLDS)
        .min_by_key(|&f| {
            let rarest_load = if r_idx < TOTAL_STRAT_LABELS {
                fold_label_counts[f][r_idx]
            } else {
                0
            };
            // Integer-scaled multi-label normalized load across all active labels in this component.
            let mut norm_load: u128 = 0;
            for (l, &cnt) in group.label_counts.iter().enumerate() {
                if cnt > 0 {
                    let denom = u128::try_from(global_counts[l].max(1)).unwrap_or(1);
                    let numer = u128::try_from(fold_label_counts[f][l] + cnt)
                        .unwrap_or(0)
                        .saturating_mul(1_000_000);
                    norm_load = norm_load.saturating_add(numer / denom);
                }
            }
            (
                rarest_load,
                fold_class_tier[f][c_idx][t_idx],
                norm_load,
                fold_proteins[f],
                f,
            )
        })
        .unwrap_or(0)
}

fn build_fold_balance_receipt(
    global_counts: &[usize; TOTAL_STRAT_LABELS],
    max_comp_per_label: &[usize; TOTAL_STRAT_LABELS],
    fold_label_counts: &[[usize; TOTAL_STRAT_LABELS]; NUM_CV_FOLDS],
) -> FoldBalanceReceipt {
    let mut by_topo_class = BTreeMap::new();
    for cls in TopoProteinClass::ALL {
        let l = cls as usize;
        if global_counts[l] > 0 {
            let per_fold = std::array::from_fn(|f| fold_label_counts[f][l]);
            by_topo_class.insert(
                cls.as_str().to_owned(),
                ClassFoldBalanceStats {
                    total: global_counts[l],
                    max_component_size: max_comp_per_label[l],
                    per_fold,
                },
            );
        }
    }
    let mut by_loc10_compartment = BTreeMap::new();
    for (bit, name) in loc10_bits::NAMES.iter().enumerate() {
        let l = TopoProteinClass::COUNT + bit;
        if global_counts[l] > 0 {
            let per_fold = std::array::from_fn(|f| fold_label_counts[f][l]);
            by_loc10_compartment.insert(
                (*name).to_owned(),
                ClassFoldBalanceStats {
                    total: global_counts[l],
                    max_component_size: max_comp_per_label[l],
                    per_fold,
                },
            );
        }
    }
    FoldBalanceReceipt {
        by_topo_class,
        by_loc10_compartment,
    }
}
