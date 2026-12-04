//! Deterministic 5-Fold Unseen-Fold Transitive Closure, Hub-Capping & Cross-Fold Leakage
//! Verifier (`INV-VEP-TRANSITIVE-CV-1`).
//!
//! Computes the exact disjoint-set connected components over:
//! - `<30%`-ID `uniref30_2601` cluster ID (`u30_cid`)
//! - `sprot2503` cluster ID (`sprot_cid`)
//! - exact canonical sequence hash (`seq_hash64`)
//! - dominant non-hub `CATH v4.3.0` `C.A.T.H` homologous superfamily (`cath_h_key`)
//! - dominant non-hub `Pfam-A` fold key: coalesces `CLxxxx` (`pfam_clan_id`) when present and
//!   non-hub, falling back to singleton `PFxxxxx` (`pfam_fam_id`) for un-clanned families
//!   (`~67.3%` of Pfam-A) and hub-capped super-clans (`> 2%` of corpus clusters).

use crate::types::{
    CanonicalClusterKey, FoldSplitPolicy, RawVepRecord, UNMAPPED_CLUSTER_ID, VepCorpusStratum,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Minimal per-protein input for deterministic unseen-fold transitive 5-fold CV.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FoldCandidateKey {
    pub cluster_key: CanonicalClusterKey,
    pub u30_cid: Option<u32>,
    pub sprot_cid: Option<u32>,
    pub seq_hash64: u64,
    pub cath_h_key: u64,
    pub pfam_fam_id: u32,
    pub pfam_clan_id: u32,
    pub stratum: VepCorpusStratum,
}

/// Hub-capping telemetry persisted into `manifest.json` (`INV-VEP-TRANSITIVE-CV-1`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubCapSummary {
    pub hub_cluster_threshold: usize,
    pub hub_capped_pfam_clans: Vec<u32>,
    pub hub_capped_pfam_fams: Vec<u32>,
    pub hub_capped_cath_h_keys: Vec<u64>,
    pub num_connected_components: usize,
    pub max_component_size: usize,
}

/// Outcome of 5-fold transitive CV assignment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldAssignmentOutcome {
    pub fold_ids: Vec<u8>,
    pub hub_cap: HubCapSummary,
}

/// Post-build read-back cross-fold leakage audit across all 6 structural/sequence axes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossFoldLeakageReport {
    pub total_records_checked: usize,
    pub overlap_u30_cid: usize,
    pub overlap_sprot_cid: usize,
    pub overlap_seq_hash64: usize,
    pub overlap_non_hub_cath_h_key: usize,
    pub overlap_non_hub_pfam_clan_id: usize,
    pub overlap_non_hub_pfam_fam_id: usize,
}

impl CrossFoldLeakageReport {
    #[inline]
    #[must_use]
    pub const fn is_zero_leakage(&self) -> bool {
        self.overlap_u30_cid == 0
            && self.overlap_sprot_cid == 0
            && self.overlap_seq_hash64 == 0
            && self.overlap_non_hub_cath_h_key == 0
            && self.overlap_non_hub_pfam_clan_id == 0
            && self.overlap_non_hub_pfam_fam_id == 0
    }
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

#[derive(Clone, Debug)]
struct FoldComponent {
    canonical_key: CanonicalClusterKey,
    dominant_stratum: VepCorpusStratum,
    members: Vec<usize>,
}

/// Computes hub-capped sets for Pfam clans, Pfam families, and CATH H-superfamilies exceeding
/// `policy.hub_cluster_threshold(items.len())`.
fn detect_hubs(
    items: &[FoldCandidateKey],
    policy: FoldSplitPolicy,
) -> (HashSet<u32>, HashSet<u32>, HashSet<u64>, usize) {
    let threshold = policy.hub_cluster_threshold(items.len());
    let mut clan_counts: HashMap<u32, usize> = HashMap::new();
    let mut fam_counts: HashMap<u32, usize> = HashMap::new();
    let mut cath_counts: HashMap<u64, usize> = HashMap::new();

    for item in items {
        if item.pfam_clan_id != 0 {
            *clan_counts.entry(item.pfam_clan_id).or_insert(0) += 1;
        }
        if item.pfam_fam_id != 0 {
            *fam_counts.entry(item.pfam_fam_id).or_insert(0) += 1;
        }
        if item.cath_h_key != 0 {
            *cath_counts.entry(item.cath_h_key).or_insert(0) += 1;
        }
    }

    let hub_clans: HashSet<u32> = clan_counts
        .into_iter()
        .filter_map(|(k, c)| (c > threshold).then_some(k))
        .collect();
    let hub_fams: HashSet<u32> = fam_counts
        .into_iter()
        .filter_map(|(k, c)| (c > threshold).then_some(k))
        .collect();
    let hub_cath: HashSet<u64> = cath_counts
        .into_iter()
        .filter_map(|(k, c)| (c > threshold).then_some(k))
        .collect();
    (hub_clans, hub_fams, hub_cath, threshold)
}

fn build_transitive_components(
    items: &[FoldCandidateKey],
    hub_clans: &HashSet<u32>,
    hub_fams: &HashSet<u32>,
    hub_cath: &HashSet<u64>,
) -> (Vec<FoldComponent>, usize) {
    let mut dsu = DisjointSet::new(items.len());
    let mut seen_u30: HashMap<u32, usize> = HashMap::new();
    let mut seen_sprot: HashMap<u32, usize> = HashMap::new();
    let mut seen_hash: HashMap<u64, usize> = HashMap::new();
    let mut seen_cath: HashMap<u64, usize> = HashMap::new();
    let mut seen_clan: HashMap<u32, usize> = HashMap::new();
    let mut seen_fam: HashMap<u32, usize> = HashMap::new();

    for (idx, item) in items.iter().enumerate() {
        if let Some(u30) = item.u30_cid {
            union_seen(&mut dsu, &mut seen_u30, u30, idx);
        }
        if let Some(sp) = item.sprot_cid {
            union_seen(&mut dsu, &mut seen_sprot, sp, idx);
        }
        union_seen(&mut dsu, &mut seen_hash, item.seq_hash64, idx);
        if item.cath_h_key != 0 && !hub_cath.contains(&item.cath_h_key) {
            union_seen(&mut dsu, &mut seen_cath, item.cath_h_key, idx);
        }
        if item.pfam_clan_id != 0 && !hub_clans.contains(&item.pfam_clan_id) {
            union_seen(&mut dsu, &mut seen_clan, item.pfam_clan_id, idx);
        }
        if item.pfam_fam_id != 0 && !hub_fams.contains(&item.pfam_fam_id) {
            union_seen(&mut dsu, &mut seen_fam, item.pfam_fam_id, idx);
        }
    }

    let mut by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for idx in 0..items.len() {
        by_root.entry(dsu.find(idx)).or_default().push(idx);
    }

    let mut components: Vec<FoldComponent> = Vec::with_capacity(by_root.len());
    let mut max_component_size = 0usize;
    for members in by_root.into_values() {
        max_component_size = max_component_size.max(members.len());
        let canonical_key = members
            .iter()
            .map(|&idx| items[idx].cluster_key)
            .min()
            .unwrap_or(CanonicalClusterKey::Singleton(0));
        let dominant_stratum = members
            .iter()
            .map(|&idx| items[idx].stratum)
            .min_by_key(|s| match s {
                VepCorpusStratum::Pdb100 => 0u8,
                VepCorpusStratum::MsaOnly => 1u8,
                VepCorpusStratum::AfdbSwissProt => 2u8,
            })
            .unwrap_or(VepCorpusStratum::AfdbSwissProt);
        components.push(FoldComponent {
            canonical_key,
            dominant_stratum,
            members,
        });
    }

    components.sort_unstable_by(|a, b| {
        b.members
            .len()
            .cmp(&a.members.len())
            .then_with(|| a.dominant_stratum.cmp(&b.dominant_stratum))
            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
    });
    (components, max_component_size)
}

fn union_seen<K: Eq + std::hash::Hash>(
    dsu: &mut DisjointSet,
    map: &mut HashMap<K, usize>,
    key: K,
    idx: usize,
) {
    if let Some(&prev) = map.get(&key) {
        dsu.union(idx, prev);
    } else {
        map.insert(key, idx);
    }
}

/// Assigns deterministic unseen-fold CV fold IDs (`0..policy.num_folds`) satisfying
/// `INV-VEP-TRANSITIVE-CV-1`.
#[must_use]
pub fn assign_unseen_fold_cv(
    items: &[FoldCandidateKey],
    policy: FoldSplitPolicy,
) -> FoldAssignmentOutcome {
    let num_folds = policy.num_folds.max(1);
    if items.is_empty() {
        return FoldAssignmentOutcome {
            fold_ids: Vec::new(),
            hub_cap: HubCapSummary::default(),
        };
    }

    let (hub_clans, hub_fams, hub_cath, threshold) = detect_hubs(items, policy);
    let (components, max_component_size) =
        build_transitive_components(items, &hub_clans, &hub_fams, &hub_cath);

    let mut fold_stratum = vec![[0usize; VepCorpusStratum::COUNT]; num_folds];
    let mut fold_total = vec![0usize; num_folds];
    let mut fold_ids = vec![0u8; items.len()];

    for comp in &components {
        let s_idx = comp.dominant_stratum.index();
        let best_fold = (0..num_folds)
            .min_by_key(|&f| (fold_stratum[f][s_idx], fold_total[f], f))
            .unwrap_or(0);
        let fold_u8 = u8::try_from(best_fold).unwrap_or(0);
        for &idx in &comp.members {
            fold_ids[idx] = fold_u8;
            fold_stratum[best_fold][items[idx].stratum.index()] += 1;
        }
        fold_total[best_fold] += comp.members.len();
    }

    let mut hub_capped_pfam_clans: Vec<u32> = hub_clans.into_iter().collect();
    hub_capped_pfam_clans.sort_unstable();
    let mut hub_capped_pfam_fams: Vec<u32> = hub_fams.into_iter().collect();
    hub_capped_pfam_fams.sort_unstable();
    let mut hub_capped_cath_h_keys: Vec<u64> = hub_cath.into_iter().collect();
    hub_capped_cath_h_keys.sort_unstable();

    FoldAssignmentOutcome {
        fold_ids,
        hub_cap: HubCapSummary {
            hub_cluster_threshold: threshold,
            hub_capped_pfam_clans,
            hub_capped_pfam_fams,
            hub_capped_cath_h_keys,
            num_connected_components: components.len(),
            max_component_size,
        },
    }
}

/// Streaming cross-fold leakage accumulator fed one shard at a time during post-build read-back
/// verification (`INV-VEP-TRANSITIVE-CV-1`, `INV-VEP-ATOMIC-IO-1`).
#[derive(Clone, Debug)]
pub struct CrossFoldLeakageVerifier {
    hub_clans: HashSet<u32>,
    hub_fams: HashSet<u32>,
    hub_cath: HashSet<u64>,
    u30_fold: HashMap<u32, u8>,
    sprot_fold: HashMap<u32, u8>,
    hash_fold: HashMap<u64, u8>,
    cath_fold: HashMap<u64, u8>,
    clan_fold: HashMap<u32, u8>,
    fam_fold: HashMap<u32, u8>,
    leaked_u30: BTreeSet<u32>,
    leaked_sprot: BTreeSet<u32>,
    leaked_hash: BTreeSet<u64>,
    leaked_cath: BTreeSet<u64>,
    leaked_clan: BTreeSet<u32>,
    leaked_fam: BTreeSet<u32>,
    total_records: usize,
}

impl CrossFoldLeakageVerifier {
    #[must_use]
    pub fn new(hub_cap: &HubCapSummary) -> Self {
        Self {
            hub_clans: hub_cap.hub_capped_pfam_clans.iter().copied().collect(),
            hub_fams: hub_cap.hub_capped_pfam_fams.iter().copied().collect(),
            hub_cath: hub_cap.hub_capped_cath_h_keys.iter().copied().collect(),
            u30_fold: HashMap::new(),
            sprot_fold: HashMap::new(),
            hash_fold: HashMap::new(),
            cath_fold: HashMap::new(),
            clan_fold: HashMap::new(),
            fam_fold: HashMap::new(),
            leaked_u30: BTreeSet::new(),
            leaked_sprot: BTreeSet::new(),
            leaked_hash: BTreeSet::new(),
            leaked_cath: BTreeSet::new(),
            leaked_clan: BTreeSet::new(),
            leaked_fam: BTreeSet::new(),
            total_records: 0,
        }
    }

    /// Observes one materialized `RawVepRecord` from a staged `.pvvshd` shard.
    pub fn observe_record(&mut self, rec: &RawVepRecord) {
        self.total_records += 1;
        let fold = rec.fold_id;
        if rec.u30_cid != UNMAPPED_CLUSTER_ID {
            check_fold_map(&mut self.u30_fold, &mut self.leaked_u30, rec.u30_cid, fold);
        }
        if rec.sprot_cid != UNMAPPED_CLUSTER_ID {
            check_fold_map(
                &mut self.sprot_fold,
                &mut self.leaked_sprot,
                rec.sprot_cid,
                fold,
            );
        }
        check_fold_map(
            &mut self.hash_fold,
            &mut self.leaked_hash,
            rec.seq_hash64,
            fold,
        );
        if rec.cath_h_key != 0 && !self.hub_cath.contains(&rec.cath_h_key) {
            check_fold_map(
                &mut self.cath_fold,
                &mut self.leaked_cath,
                rec.cath_h_key,
                fold,
            );
        }
        if rec.pfam_clan_id != 0 && !self.hub_clans.contains(&rec.pfam_clan_id) {
            check_fold_map(
                &mut self.clan_fold,
                &mut self.leaked_clan,
                rec.pfam_clan_id,
                fold,
            );
        }
        if rec.pfam_fam_id != 0 && !self.hub_fams.contains(&rec.pfam_fam_id) {
            check_fold_map(
                &mut self.fam_fold,
                &mut self.leaked_fam,
                rec.pfam_fam_id,
                fold,
            );
        }
    }

    #[must_use]
    pub fn finish(&self) -> CrossFoldLeakageReport {
        CrossFoldLeakageReport {
            total_records_checked: self.total_records,
            overlap_u30_cid: self.leaked_u30.len(),
            overlap_sprot_cid: self.leaked_sprot.len(),
            overlap_seq_hash64: self.leaked_hash.len(),
            overlap_non_hub_cath_h_key: self.leaked_cath.len(),
            overlap_non_hub_pfam_clan_id: self.leaked_clan.len(),
            overlap_non_hub_pfam_fam_id: self.leaked_fam.len(),
        }
    }
}

fn check_fold_map<K: Copy + Eq + Ord + std::hash::Hash>(
    map: &mut HashMap<K, u8>,
    leaked: &mut BTreeSet<K>,
    key: K,
    fold: u8,
) {
    if let Some(&prev) = map.get(&key) {
        if prev != fold {
            leaked.insert(key);
        }
    } else {
        map.insert(key, fold);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::pack_cath_h_key;

    fn make_cand(
        idx: u64,
        u30: Option<u32>,
        sprot: Option<u32>,
        cath: u64,
        fam: u32,
        clan: u32,
        stratum: VepCorpusStratum,
    ) -> FoldCandidateKey {
        FoldCandidateKey {
            cluster_key: CanonicalClusterKey::resolve(u30, sprot, idx + 1),
            u30_cid: u30,
            sprot_cid: sprot,
            seq_hash64: idx + 1,
            cath_h_key: cath,
            pfam_fam_id: fam,
            pfam_clan_id: clan,
            stratum,
        }
    }

    #[test]
    fn transitive_closure_unifies_unclanned_pfam_and_cath_and_clans() {
        let cath_a = pack_cath_h_key(3, 40, 50, 300);
        let items = vec![
            // Chain: 0 --(u30=10)--> 1 --(cath_a)--> 2 --(clan=50)--> 3
            make_cand(0, Some(10), None, 0, 1, 0, VepCorpusStratum::Pdb100),
            make_cand(1, Some(10), None, cath_a, 2, 0, VepCorpusStratum::Pdb100),
            make_cand(
                2,
                Some(20),
                None,
                cath_a,
                3,
                50,
                VepCorpusStratum::AfdbSwissProt,
            ),
            make_cand(3, Some(30), None, 0, 4, 50, VepCorpusStratum::MsaOnly),
            // Un-clanned Pfam family 999 shared across two distinct u30 clusters -> MUST share fold
            make_cand(
                4,
                Some(40),
                None,
                0,
                999,
                0,
                VepCorpusStratum::AfdbSwissProt,
            ),
            make_cand(5, Some(50), None, 0, 999, 0, VepCorpusStratum::MsaOnly),
        ];

        let outcome = assign_unseen_fold_cv(&items, FoldSplitPolicy::default());
        assert_eq!(outcome.fold_ids[0], outcome.fold_ids[1]);
        assert_eq!(outcome.fold_ids[1], outcome.fold_ids[2]);
        assert_eq!(outcome.fold_ids[2], outcome.fold_ids[3]);
        assert_eq!(outcome.fold_ids[4], outcome.fold_ids[5]);

        let mut verifier = CrossFoldLeakageVerifier::new(&outcome.hub_cap);
        for (item, &fold_id) in items.iter().zip(&outcome.fold_ids) {
            verifier.observe_record(&RawVepRecord {
                u30_cid: item.u30_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
                sprot_cid: item.sprot_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
                seq_hash64: item.seq_hash64,
                cath_h_key: item.cath_h_key,
                pfam_fam_id: item.pfam_fam_id,
                pfam_clan_id: item.pfam_clan_id,
                fold_id,
                ..RawVepRecord::default()
            });
        }
        let report = verifier.finish();
        assert!(report.is_zero_leakage(), "{report:?}");
    }

    #[test]
    fn hub_cap_prevents_promiscuous_clan_collapse_while_keeping_families_intact() {
        let mut items = Vec::new();
        // 30 clusters all in promiscuous clan 777 across 15 distinct families (2 per family).
        for i in 0..30u64 {
            let fam = u32::try_from((i / 2) + 100).unwrap_or(100);
            items.push(make_cand(
                i,
                Some(u32::try_from(i + 1).unwrap_or(1)),
                None,
                0,
                fam,
                777,
                VepCorpusStratum::AfdbSwissProt,
            ));
        }
        let policy = FoldSplitPolicy {
            num_folds: 5,
            max_hub_pct: 2,
            min_hub_cluster_floor: 10,
        };
        let outcome = assign_unseen_fold_cv(&items, policy);
        assert_eq!(outcome.hub_cap.hub_capped_pfam_clans, vec![777]);
        assert!(outcome.hub_cap.hub_capped_pfam_fams.is_empty());
        // Must spread across all 5 folds rather than collapsing into 1 giant fold.
        let used_folds: BTreeSet<u8> = outcome.fold_ids.iter().copied().collect();
        assert_eq!(used_folds.len(), 5);
        // Every pair sharing the same non-hub `pfam_fam_id` MUST remain in the same fold.
        for pair in 0..15 {
            assert_eq!(outcome.fold_ids[pair * 2], outcome.fold_ids[pair * 2 + 1]);
        }
    }
}
