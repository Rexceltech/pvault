//! Deterministic 5-Fold Unseen-Fold Tiered Component-Capped Transitive Closure, Hub-Capping &
//! Cross-Fold Leakage Verifier (`INV-VEP-TRANSITIVE-CV-1`, `INV-W1-FOLD-BALANCE-1`).
//!
//! Computes canonical, input-order-invariant disjoint-set connected components in 3 strict tiers:
//! - **Tier 1 (Unconditional Sequence-Cluster Isolation — Strict Precedence)**:
//!   - `<30%`-ID `uniref30_2601` cluster ID (`u30_cid`)
//!   - `sprot2503` cluster ID (`sprot_cid`)
//!   - exact canonical sequence hash (`seq_hash64`)
//! - **Tier 2 (Capped Family Cohesion)**:
//!   - non-hub `Pfam-A` family (`pfam_fam_id`), merged in ascending `(group_size, pfam_fam_id)` order
//!     only when the resulting component size stays `<= max_component_cap` (`2%` of corpus).
//! - **Tier 3 (Capped Structural/Clan Cohesion)**:
//!   - non-hub `CATH v4.3.0` `C.A.T.H` homologous superfamily (`cath_h_key`), then non-hub
//!     `Pfam-A` clan (`pfam_clan_id`), under the identical `<= max_component_cap` guard.
//!
//! Any Tier-2/3 key whose atomic union would exceed `max_component_cap` is skipped and recorded in
//! `HubCapSummary.bridge_capped_*`, breaking multi-domain transitive percolation while preserving
//! exact `0` cross-fold leakage on all Tier-1 sequence axes and all non-hub/non-bridge-capped
//! Tier-2/3 keys.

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

/// Hub-capping & bridge-capping telemetry persisted into `manifest.json` (`INV-VEP-TRANSITIVE-CV-1`,
/// `INV-W1-FOLD-BALANCE-1`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HubCapSummary {
    pub hub_cluster_threshold: usize,
    pub hub_capped_pfam_clans: Vec<u32>,
    pub hub_capped_pfam_fams: Vec<u32>,
    pub hub_capped_cath_h_keys: Vec<u64>,
    #[serde(default)]
    pub bridge_capped_pfam_fams: Vec<u32>,
    #[serde(default)]
    pub bridge_capped_cath_h_keys: Vec<u64>,
    #[serde(default)]
    pub bridge_capped_pfam_clans: Vec<u32>,
    #[serde(default)]
    pub oversized_tier1_components: usize,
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
    #[serde(default)]
    pub bridge_capped_cath_h_key_count: usize,
    #[serde(default)]
    pub bridge_capped_pfam_clan_id_count: usize,
    #[serde(default)]
    pub bridge_capped_pfam_fam_id_count: usize,
    /// Number of bridge-capped `CATH` `C.A.T.H` keys that actually spanned `>= 2` folds.
    #[serde(default)]
    pub bridge_capped_cross_fold_cath_h_key: usize,
    /// Number of bridge-capped `Pfam-A` clan IDs that actually spanned `>= 2` folds.
    #[serde(default)]
    pub bridge_capped_cross_fold_pfam_clan_id: usize,
    /// Number of bridge-capped `Pfam-A` family IDs that actually spanned `>= 2` folds.
    #[serde(default)]
    pub bridge_capped_cross_fold_pfam_fam_id: usize,
}

impl CrossFoldLeakageReport {
    /// Strict zero-leakage predicate: requires zero Tier-1 sequence overlaps, zero non-hub
    /// Tier-2/3 overlaps, AND zero actual cross-fold splits among bridge-capped keys
    /// (intentional universal `hub_capped_*` hubs remain excluded).
    #[inline]
    #[must_use]
    pub const fn is_zero_leakage(&self) -> bool {
        self.is_zero_non_bridge_leakage()
            && self.bridge_capped_cross_fold_cath_h_key == 0
            && self.bridge_capped_cross_fold_pfam_clan_id == 0
            && self.bridge_capped_cross_fold_pfam_fam_id == 0
    }

    /// Returns `true` iff all Tier-1 sequence axes and all non-hub, non-bridge-capped Tier-2/3
    /// family/clan/superfamily axes have zero cross-fold overlap.
    #[inline]
    #[must_use]
    pub const fn is_zero_non_bridge_leakage(&self) -> bool {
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
    size: Vec<usize>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
            size: vec![1; len],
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
                self.size[ra] += self.size[rb];
            } else {
                self.parent[ra] = rb;
                self.size[rb] += self.size[ra];
            }
        }
    }
}

#[derive(Clone, Debug)]
struct FoldComponent {
    canonical_key: CanonicalClusterKey,
    min_canonical_rank: usize,
    dominant_stratum: VepCorpusStratum,
    members: Vec<usize>,
}

struct TieredComponentBuild {
    components: Vec<FoldComponent>,
    max_component_size: usize,
    oversized_tier1_components: usize,
    bridge_capped_pfam_fams: Vec<u32>,
    bridge_capped_cath_h_keys: Vec<u64>,
    bridge_capped_pfam_clans: Vec<u32>,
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

fn apply_capped_key_tier<K: Copy + Ord>(
    canonical_order: &[usize],
    items: &[FoldCandidateKey],
    dsu: &mut DisjointSet,
    max_component_cap: usize,
    extract_key: impl Fn(&FoldCandidateKey) -> Option<K>,
) -> Vec<K> {
    let mut groups: BTreeMap<K, Vec<usize>> = BTreeMap::new();
    for (rank, &orig_idx) in canonical_order.iter().enumerate() {
        if let Some(key) = extract_key(&items[orig_idx]) {
            groups.entry(key).or_default().push(rank);
        }
    }

    // Order deterministically by ascending `(group_member_count, key_id)` so smaller families
    // coalesce before larger bridge candidates, strictly independent of shard read order.
    let mut ordered_groups: Vec<(usize, K, Vec<usize>)> = groups
        .into_iter()
        .filter(|(_, members)| members.len() > 1)
        .map(|(k, members)| (members.len(), k, members))
        .collect();
    ordered_groups.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut bridge_capped: Vec<K> = Vec::new();
    let mut distinct_roots: Vec<usize> = Vec::new();
    for (_, key, members) in ordered_groups {
        distinct_roots.clear();
        for &rank in &members {
            distinct_roots.push(dsu.find(rank));
        }
        distinct_roots.sort_unstable();
        distinct_roots.dedup();
        if distinct_roots.len() <= 1 {
            continue;
        }
        let combined_size: usize = distinct_roots.iter().map(|&r| dsu.size[r]).sum();
        if combined_size <= max_component_cap {
            let first = distinct_roots[0];
            for &other in &distinct_roots[1..] {
                dsu.union(first, other);
            }
        } else {
            bridge_capped.push(key);
        }
    }
    bridge_capped.sort_unstable();
    bridge_capped
}

fn canonical_item_order(items: &[FoldCandidateKey]) -> Vec<usize> {
    let mut canonical_order: Vec<usize> = (0..items.len()).collect();
    canonical_order.sort_unstable_by(|&a, &b| {
        let ia = &items[a];
        let ib = &items[b];
        ia.cluster_key
            .cmp(&ib.cluster_key)
            .then_with(|| ia.seq_hash64.cmp(&ib.seq_hash64))
            .then_with(|| ia.u30_cid.cmp(&ib.u30_cid))
            .then_with(|| ia.sprot_cid.cmp(&ib.sprot_cid))
            .then_with(|| ia.pfam_fam_id.cmp(&ib.pfam_fam_id))
            .then_with(|| ia.cath_h_key.cmp(&ib.cath_h_key))
            .then_with(|| ia.pfam_clan_id.cmp(&ib.pfam_clan_id))
            .then_with(|| ia.stratum.cmp(&ib.stratum))
    });
    canonical_order
}

fn build_tier1_sequence_dsu(
    canonical_order: &[usize],
    items: &[FoldCandidateKey],
    max_component_cap: usize,
) -> (DisjointSet, usize) {
    // Tier 1: Unconditional sequence-cluster isolation (`seq_hash64`, `u30_cid`, `sprot_cid`).
    // Strict precedence over `max_component_cap`: never splits a <30%-ID sequence cluster.
    let mut dsu = DisjointSet::new(items.len());
    let mut seen_u30: HashMap<u32, usize> = HashMap::new();
    let mut seen_sprot: HashMap<u32, usize> = HashMap::new();
    let mut seen_hash: HashMap<u64, usize> = HashMap::new();

    for (rank, &orig_idx) in canonical_order.iter().enumerate() {
        let item = &items[orig_idx];
        if let Some(u30) = item.u30_cid {
            union_seen(&mut dsu, &mut seen_u30, u30, rank);
        }
        if let Some(sp) = item.sprot_cid {
            union_seen(&mut dsu, &mut seen_sprot, sp, rank);
        }
        union_seen(&mut dsu, &mut seen_hash, item.seq_hash64, rank);
    }

    let oversized_tier1 = (0..items.len())
        .filter(|&r| dsu.parent[r] == r && dsu.size[r] > max_component_cap)
        .count();
    (dsu, oversized_tier1)
}

fn build_transitive_components(
    items: &[FoldCandidateKey],
    hub_clans: &HashSet<u32>,
    hub_fams: &HashSet<u32>,
    hub_cath: &HashSet<u64>,
    max_component_cap: usize,
) -> TieredComponentBuild {
    // Step 0 + Tier 1: Canonical pre-sort and unconditional sequence-cluster isolation.
    let canonical_order = canonical_item_order(items);
    let (mut dsu, oversized_tier1_components) =
        build_tier1_sequence_dsu(&canonical_order, items, max_component_cap);

    // Tier 2: Capped Pfam family cohesion (`pfam_fam_id`).
    let bridge_capped_pfam_fams = apply_capped_key_tier(
        &canonical_order,
        items,
        &mut dsu,
        max_component_cap,
        |item| {
            (item.pfam_fam_id != 0 && !hub_fams.contains(&item.pfam_fam_id))
                .then_some(item.pfam_fam_id)
        },
    );

    // Tier 3a: Capped CATH H-superfamily cohesion (`cath_h_key`).
    let bridge_capped_cath_h_keys = apply_capped_key_tier(
        &canonical_order,
        items,
        &mut dsu,
        max_component_cap,
        |item| {
            (item.cath_h_key != 0 && !hub_cath.contains(&item.cath_h_key))
                .then_some(item.cath_h_key)
        },
    );

    // Tier 3b: Capped Pfam clan cohesion (`pfam_clan_id`).
    let bridge_capped_pfam_clans = apply_capped_key_tier(
        &canonical_order,
        items,
        &mut dsu,
        max_component_cap,
        |item| {
            (item.pfam_clan_id != 0 && !hub_clans.contains(&item.pfam_clan_id))
                .then_some(item.pfam_clan_id)
        },
    );

    let mut by_root: BTreeMap<usize, (usize, Vec<usize>)> = BTreeMap::new();
    for (rank, &orig_idx) in canonical_order.iter().enumerate() {
        let root = dsu.find(rank);
        let entry = by_root.entry(root).or_insert_with(|| (rank, Vec::new()));
        entry.1.push(orig_idx);
    }

    let mut components: Vec<FoldComponent> = Vec::with_capacity(by_root.len());
    let mut max_component_size = 0usize;
    for (min_canonical_rank, members) in by_root.into_values() {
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
            min_canonical_rank,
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
            .then_with(|| a.min_canonical_rank.cmp(&b.min_canonical_rank))
    });
    TieredComponentBuild {
        components,
        max_component_size,
        oversized_tier1_components,
        bridge_capped_pfam_fams,
        bridge_capped_cath_h_keys,
        bridge_capped_pfam_clans,
    }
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
    let build = build_transitive_components(items, &hub_clans, &hub_fams, &hub_cath, threshold);

    let mut fold_stratum = vec![[0usize; VepCorpusStratum::COUNT]; num_folds];
    let mut fold_total = vec![0usize; num_folds];
    let mut fold_ids = vec![0u8; items.len()];

    for comp in &build.components {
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
            bridge_capped_pfam_fams: build.bridge_capped_pfam_fams,
            bridge_capped_cath_h_keys: build.bridge_capped_cath_h_keys,
            bridge_capped_pfam_clans: build.bridge_capped_pfam_clans,
            oversized_tier1_components: build.oversized_tier1_components,
            num_connected_components: build.components.len(),
            max_component_size: build.max_component_size,
        },
    }
}

/// Streaming cross-fold leakage accumulator fed one shard at a time during post-build read-back
/// verification (`INV-VEP-TRANSITIVE-CV-1`, `INV-VEP-ATOMIC-IO-1`, `INV-W1-FOLD-BALANCE-1`).
///
/// Separates intentional universal hub exclusions (`hub_capped_*`) from percolation bridge-capped
/// keys (`bridge_capped_*`) so cross-fold splits of bridge-capped families/clans/superfamilies are
/// explicitly measured and fail strict [`CrossFoldLeakageReport::is_zero_leakage`].
#[derive(Clone, Debug)]
pub struct CrossFoldLeakageVerifier {
    hub_excluded_clans: HashSet<u32>,
    hub_excluded_fams: HashSet<u32>,
    hub_excluded_cath: HashSet<u64>,
    bridge_capped_clans: HashSet<u32>,
    bridge_capped_fams: HashSet<u32>,
    bridge_capped_cath: HashSet<u64>,
    u30_fold: HashMap<u32, u8>,
    sprot_fold: HashMap<u32, u8>,
    hash_fold: HashMap<u64, u8>,
    cath_fold: HashMap<u64, u8>,
    clan_fold: HashMap<u32, u8>,
    fam_fold: HashMap<u32, u8>,
    bridge_cath_fold: HashMap<u64, u8>,
    bridge_clan_fold: HashMap<u32, u8>,
    bridge_fam_fold: HashMap<u32, u8>,
    leaked_u30: BTreeSet<u32>,
    leaked_sprot: BTreeSet<u32>,
    leaked_hash: BTreeSet<u64>,
    leaked_cath: BTreeSet<u64>,
    leaked_clan: BTreeSet<u32>,
    leaked_fam: BTreeSet<u32>,
    leaked_bridge_cath: BTreeSet<u64>,
    leaked_bridge_clan: BTreeSet<u32>,
    leaked_bridge_fam: BTreeSet<u32>,
    total_records: usize,
}

impl CrossFoldLeakageVerifier {
    #[must_use]
    pub fn new(hub_cap: &HubCapSummary) -> Self {
        let hub_excluded_clans: HashSet<u32> =
            hub_cap.hub_capped_pfam_clans.iter().copied().collect();
        let hub_excluded_fams: HashSet<u32> =
            hub_cap.hub_capped_pfam_fams.iter().copied().collect();
        let hub_excluded_cath: HashSet<u64> =
            hub_cap.hub_capped_cath_h_keys.iter().copied().collect();
        let bridge_capped_clans: HashSet<u32> =
            hub_cap.bridge_capped_pfam_clans.iter().copied().collect();
        let bridge_capped_fams: HashSet<u32> =
            hub_cap.bridge_capped_pfam_fams.iter().copied().collect();
        let bridge_capped_cath: HashSet<u64> =
            hub_cap.bridge_capped_cath_h_keys.iter().copied().collect();
        Self {
            hub_excluded_clans,
            hub_excluded_fams,
            hub_excluded_cath,
            bridge_capped_clans,
            bridge_capped_fams,
            bridge_capped_cath,
            u30_fold: HashMap::new(),
            sprot_fold: HashMap::new(),
            hash_fold: HashMap::new(),
            cath_fold: HashMap::new(),
            clan_fold: HashMap::new(),
            fam_fold: HashMap::new(),
            bridge_cath_fold: HashMap::new(),
            bridge_clan_fold: HashMap::new(),
            bridge_fam_fold: HashMap::new(),
            leaked_u30: BTreeSet::new(),
            leaked_sprot: BTreeSet::new(),
            leaked_hash: BTreeSet::new(),
            leaked_cath: BTreeSet::new(),
            leaked_clan: BTreeSet::new(),
            leaked_fam: BTreeSet::new(),
            leaked_bridge_cath: BTreeSet::new(),
            leaked_bridge_clan: BTreeSet::new(),
            leaked_bridge_fam: BTreeSet::new(),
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
        if rec.cath_h_key != 0 && !self.hub_excluded_cath.contains(&rec.cath_h_key) {
            if self.bridge_capped_cath.contains(&rec.cath_h_key) {
                check_fold_map(
                    &mut self.bridge_cath_fold,
                    &mut self.leaked_bridge_cath,
                    rec.cath_h_key,
                    fold,
                );
            } else {
                check_fold_map(
                    &mut self.cath_fold,
                    &mut self.leaked_cath,
                    rec.cath_h_key,
                    fold,
                );
            }
        }
        if rec.pfam_clan_id != 0 && !self.hub_excluded_clans.contains(&rec.pfam_clan_id) {
            if self.bridge_capped_clans.contains(&rec.pfam_clan_id) {
                check_fold_map(
                    &mut self.bridge_clan_fold,
                    &mut self.leaked_bridge_clan,
                    rec.pfam_clan_id,
                    fold,
                );
            } else {
                check_fold_map(
                    &mut self.clan_fold,
                    &mut self.leaked_clan,
                    rec.pfam_clan_id,
                    fold,
                );
            }
        }
        if rec.pfam_fam_id != 0 && !self.hub_excluded_fams.contains(&rec.pfam_fam_id) {
            if self.bridge_capped_fams.contains(&rec.pfam_fam_id) {
                check_fold_map(
                    &mut self.bridge_fam_fold,
                    &mut self.leaked_bridge_fam,
                    rec.pfam_fam_id,
                    fold,
                );
            } else {
                check_fold_map(
                    &mut self.fam_fold,
                    &mut self.leaked_fam,
                    rec.pfam_fam_id,
                    fold,
                );
            }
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
            bridge_capped_cath_h_key_count: self.bridge_capped_cath.len(),
            bridge_capped_pfam_clan_id_count: self.bridge_capped_clans.len(),
            bridge_capped_pfam_fam_id_count: self.bridge_capped_fams.len(),
            bridge_capped_cross_fold_cath_h_key: self.leaked_bridge_cath.len(),
            bridge_capped_cross_fold_pfam_clan_id: self.leaked_bridge_clan.len(),
            bridge_capped_cross_fold_pfam_fam_id: self.leaked_bridge_fam.len(),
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

    #[test]
    fn tiered_cap_breaks_multi_domain_percolation_and_balances_folds() {
        // 500 clusters across 125 Pfam families of size 4, chained via overlapping CATH keys
        // (each CATH key has size 2, well below hub threshold 10 = 2% of 500) so naive transitive
        // closure would percolate into a single 500-cluster giant component collapsing Fold 0.
        let mut items = Vec::with_capacity(500);
        for i in 0..500u64 {
            let fam = u32::try_from((i / 4) + 1000).unwrap_or(1000);
            // Bridge the last item of family f with the first item of family f+1 via CATH key.
            let cath = if i % 4 == 3 && i + 1 < 500 {
                pack_cath_h_key(3, 40, 50, u16::try_from((i / 4) + 1).unwrap_or(1))
            } else if i % 4 == 0 && i > 0 {
                pack_cath_h_key(3, 40, 50, u16::try_from(i / 4).unwrap_or(1))
            } else {
                0
            };
            let stratum = match i % 3 {
                0 => VepCorpusStratum::Pdb100,
                1 => VepCorpusStratum::AfdbSwissProt,
                _ => VepCorpusStratum::MsaOnly,
            };
            items.push(make_cand(
                i,
                Some(u32::try_from(i + 1).unwrap_or(1)),
                None,
                cath,
                fam,
                0,
                stratum,
            ));
        }

        let policy = FoldSplitPolicy {
            num_folds: 5,
            max_hub_pct: 2,
            min_hub_cluster_floor: 10,
        };
        let outcome = assign_unseen_fold_cv(&items, policy);
        assert!(
            outcome.hub_cap.max_component_size <= 10,
            "max_component_size={} exceeded cap=10",
            outcome.hub_cap.max_component_size
        );
        assert_eq!(outcome.hub_cap.oversized_tier1_components, 0);
        assert!(
            !outcome.hub_cap.bridge_capped_cath_h_keys.is_empty(),
            "expected CATH percolation bridges to be recorded in bridge_capped_cath_h_keys"
        );

        let mut fold_counts = [0usize; 5];
        for &f in &outcome.fold_ids {
            fold_counts[usize::from(f)] += 1;
        }
        for (f, &cnt) in fold_counts.iter().enumerate() {
            assert!(
                (90..=110).contains(&cnt),
                "fold {f} count {cnt} outside 20% ± 2% balance: {fold_counts:?}"
            );
        }

        // Every Tier-2 Pfam family (size 4 <= cap 10) must stay intact in one fold.
        for fam_idx in 0..125 {
            let base_fold = outcome.fold_ids[fam_idx * 4];
            for offset in 1..4 {
                assert_eq!(outcome.fold_ids[fam_idx * 4 + offset], base_fold);
            }
        }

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
        assert!(report.is_zero_non_bridge_leakage(), "{report:?}");
        assert_eq!(
            report.bridge_capped_cath_h_key_count,
            outcome.hub_cap.bridge_capped_cath_h_keys.len()
        );
        // Bridge-capped CATH bridges that span multiple folds must fail strict `is_zero_leakage()`.
        assert!(
            report.bridge_capped_cross_fold_cath_h_key > 0,
            "expected bridge-capped CATH keys spanning folds to be explicitly counted: {report:?}"
        );
        assert!(
            !report.is_zero_leakage(),
            "strict is_zero_leakage() must fail when bridge-capped CATH keys span folds: {report:?}"
        );
    }

    #[test]
    fn assignment_is_strictly_invariant_to_input_permutation() {
        let mut items = Vec::with_capacity(60);
        for i in 0..60u64 {
            let fam = u32::try_from((i / 3) + 500).unwrap_or(500);
            let clan = u32::try_from((i / 6) + 800).unwrap_or(800);
            let cath = if i % 3 == 2 && i + 1 < 60 {
                pack_cath_h_key(1, 10, 10, u16::try_from((i / 3) + 1).unwrap_or(1))
            } else if i % 3 == 0 && i > 0 {
                pack_cath_h_key(1, 10, 10, u16::try_from(i / 3).unwrap_or(1))
            } else {
                0
            };
            let stratum = match i % 3 {
                0 => VepCorpusStratum::Pdb100,
                1 => VepCorpusStratum::AfdbSwissProt,
                _ => VepCorpusStratum::MsaOnly,
            };
            items.push(make_cand(
                i,
                Some(u32::try_from(i + 1).unwrap_or(1)),
                None,
                cath,
                fam,
                clan,
                stratum,
            ));
        }

        let policy = FoldSplitPolicy {
            num_folds: 5,
            max_hub_pct: 2,
            min_hub_cluster_floor: 8,
        };
        let baseline = assign_unseen_fold_cv(&items, policy);
        let base_by_hash: BTreeMap<u64, u8> = items
            .iter()
            .zip(&baseline.fold_ids)
            .map(|(it, &f)| (it.seq_hash64, f))
            .collect();

        // Test reverse order + several coprime stride permutations.
        let perms: Vec<Vec<usize>> = vec![
            (0..items.len()).rev().collect(),
            (0..items.len())
                .map(|k| (k * 7 + 11) % items.len())
                .collect(),
            (0..items.len())
                .map(|k| (k * 13 + 3) % items.len())
                .collect(),
            (0..items.len())
                .map(|k| (k * 29 + 19) % items.len())
                .collect(),
        ];
        for perm in perms {
            let permuted: Vec<FoldCandidateKey> = perm.iter().map(|&idx| items[idx]).collect();
            let out = assign_unseen_fold_cv(&permuted, policy);
            assert_eq!(out.hub_cap, baseline.hub_cap);
            let perm_by_hash: BTreeMap<u64, u8> = permuted
                .iter()
                .zip(&out.fold_ids)
                .map(|(it, &f)| (it.seq_hash64, f))
                .collect();
            assert_eq!(perm_by_hash, base_by_hash);
        }
    }

    #[test]
    fn tier1_sequence_cluster_strictly_takes_precedence_over_cap() {
        let mut items = Vec::new();
        // 15 records sharing u30_cid = 42, exceeding cap = 10 -> MUST remain in one fold.
        for i in 0..15u64 {
            items.push(make_cand(
                i,
                Some(42),
                None,
                0,
                0,
                0,
                VepCorpusStratum::AfdbSwissProt,
            ));
        }
        // Plus 25 singleton clusters so other folds get populated.
        for i in 15..40u64 {
            items.push(make_cand(
                i,
                Some(u32::try_from(100 + i).unwrap_or(100)),
                None,
                0,
                0,
                0,
                VepCorpusStratum::AfdbSwissProt,
            ));
        }
        let policy = FoldSplitPolicy {
            num_folds: 5,
            max_hub_pct: 2,
            min_hub_cluster_floor: 10,
        };
        let outcome = assign_unseen_fold_cv(&items, policy);
        assert_eq!(outcome.hub_cap.oversized_tier1_components, 1);
        assert_eq!(outcome.hub_cap.max_component_size, 15);
        let shared_fold = outcome.fold_ids[0];
        for &f in &outcome.fold_ids[1..15] {
            assert_eq!(f, shared_fold);
        }
        let mut verifier = CrossFoldLeakageVerifier::new(&outcome.hub_cap);
        for (item, &fold_id) in items.iter().zip(&outcome.fold_ids) {
            verifier.observe_record(&RawVepRecord {
                u30_cid: item.u30_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
                sprot_cid: item.sprot_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
                seq_hash64: item.seq_hash64,
                fold_id,
                ..RawVepRecord::default()
            });
        }
        let report = verifier.finish();
        assert_eq!(report.overlap_u30_cid, 0);
        assert!(report.is_zero_leakage(), "{report:?}");
    }

    #[test]
    fn hub_cap_summary_and_leakage_report_legacy_json_compat() {
        let legacy_hub = r#"{
            "hub_cluster_threshold": 2182,
            "hub_capped_pfam_clans": [1, 2],
            "hub_capped_pfam_fams": [],
            "hub_capped_cath_h_keys": [],
            "num_connected_components": 100,
            "max_component_size": 500
        }"#;
        let parsed: HubCapSummary = serde_json::from_str(legacy_hub).unwrap_or_default();
        assert_eq!(parsed.hub_cluster_threshold, 2182);
        assert!(parsed.bridge_capped_pfam_fams.is_empty());
        assert!(parsed.bridge_capped_cath_h_keys.is_empty());
        assert!(parsed.bridge_capped_pfam_clans.is_empty());
        assert_eq!(parsed.oversized_tier1_components, 0);

        let legacy_rep = r#"{
            "total_records_checked": 10,
            "overlap_u30_cid": 0,
            "overlap_sprot_cid": 0,
            "overlap_seq_hash64": 0,
            "overlap_non_hub_cath_h_key": 0,
            "overlap_non_hub_pfam_clan_id": 0,
            "overlap_non_hub_pfam_fam_id": 0
        }"#;
        let parsed_rep: CrossFoldLeakageReport =
            serde_json::from_str(legacy_rep).unwrap_or_default();
        assert!(parsed_rep.is_zero_leakage());
        assert_eq!(parsed_rep.bridge_capped_pfam_fam_id_count, 0);
        assert_eq!(parsed_rep.bridge_capped_cross_fold_cath_h_key, 0);
        assert_eq!(parsed_rep.bridge_capped_cross_fold_pfam_clan_id, 0);
        assert_eq!(parsed_rep.bridge_capped_cross_fold_pfam_fam_id, 0);
    }

    #[test]
    fn bridge_capped_cross_fold_splits_fail_strict_zero_leakage_while_hubs_stay_excluded() {
        let cath_bridge = pack_cath_h_key(3, 40, 50, 720);
        let cath_hub = pack_cath_h_key(1, 10, 10, 10);
        let hub_cap = HubCapSummary {
            hub_cluster_threshold: 25,
            hub_capped_pfam_clans: vec![99],
            hub_capped_pfam_fams: vec![88],
            hub_capped_cath_h_keys: vec![cath_hub],
            bridge_capped_pfam_fams: vec![501],
            bridge_capped_pfam_clans: vec![601],
            bridge_capped_cath_h_keys: vec![cath_bridge],
            ..HubCapSummary::default()
        };

        // 1. Bridge-capped keys staying within a single fold + universal hubs spanning folds
        //    must still pass strict `is_zero_leakage()`.
        let mut clean = CrossFoldLeakageVerifier::new(&hub_cap);
        clean.observe_record(&RawVepRecord {
            seq_hash64: 1,
            u30_cid: 10,
            sprot_cid: 100,
            cath_h_key: cath_hub,
            pfam_fam_id: 88,
            pfam_clan_id: 99,
            fold_id: 0,
            ..RawVepRecord::default()
        });
        clean.observe_record(&RawVepRecord {
            seq_hash64: 2,
            u30_cid: 20,
            sprot_cid: 200,
            cath_h_key: cath_hub,
            pfam_fam_id: 88,
            pfam_clan_id: 99,
            fold_id: 1,
            ..RawVepRecord::default()
        });
        clean.observe_record(&RawVepRecord {
            seq_hash64: 3,
            u30_cid: 30,
            sprot_cid: 300,
            cath_h_key: cath_bridge,
            pfam_fam_id: 501,
            pfam_clan_id: 601,
            fold_id: 2,
            ..RawVepRecord::default()
        });
        clean.observe_record(&RawVepRecord {
            seq_hash64: 4,
            u30_cid: 40,
            sprot_cid: 400,
            cath_h_key: cath_bridge,
            pfam_fam_id: 501,
            pfam_clan_id: 601,
            fold_id: 2,
            ..RawVepRecord::default()
        });
        let clean_rep = clean.finish();
        assert!(clean_rep.is_zero_leakage(), "{clean_rep:?}");
        assert!(clean_rep.is_zero_non_bridge_leakage(), "{clean_rep:?}");

        // 2. Bridge-capped Pfam/clan/CATH keys spanning folds must fail strict `is_zero_leakage()`
        //    with exact counts while keeping `is_zero_non_bridge_leakage() == true`.
        let mut split = CrossFoldLeakageVerifier::new(&hub_cap);
        split.observe_record(&RawVepRecord {
            seq_hash64: 10,
            u30_cid: 100,
            sprot_cid: 1000,
            cath_h_key: cath_bridge,
            pfam_fam_id: 501,
            pfam_clan_id: 601,
            fold_id: 0,
            ..RawVepRecord::default()
        });
        split.observe_record(&RawVepRecord {
            seq_hash64: 11,
            u30_cid: 101,
            sprot_cid: 1001,
            cath_h_key: cath_bridge,
            pfam_fam_id: 501,
            pfam_clan_id: 601,
            fold_id: 1,
            ..RawVepRecord::default()
        });
        let split_rep = split.finish();
        assert!(split_rep.is_zero_non_bridge_leakage(), "{split_rep:?}");
        assert!(!split_rep.is_zero_leakage(), "{split_rep:?}");
        assert_eq!(split_rep.bridge_capped_cross_fold_cath_h_key, 1);
        assert_eq!(split_rep.bridge_capped_cross_fold_pfam_clan_id, 1);
        assert_eq!(split_rep.bridge_capped_cross_fold_pfam_fam_id, 1);
    }
}
