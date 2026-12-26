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
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Number of `(stratum × N_eff_bin × seq_len_bin)` stratification cells (`3 × 4 × 4`).
pub const OPTION_A_NUM_CELLS: usize = VepCorpusStratum::COUNT * NeffBin::COUNT * SeqLenBin::COUNT;

/// Closed 1-byte full-tier `N_eff` stratification bin for Option-A validation selection.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NeffBin {
    /// `N_eff < 10.0` (including non-finite / negative values).
    Lt10 = 1,
    /// `10.0 <= N_eff < 64.0`.
    Ge10Lt64 = 2,
    /// `64.0 <= N_eff < 256.0`.
    Ge64Lt256 = 3,
    /// `N_eff >= 256.0`.
    Ge256 = 4,
}

const _: () = assert!(core::mem::size_of::<Option<NeffBin>>() == 1);

impl NeffBin {
    pub const COUNT: usize = 4;

    #[inline]
    #[must_use]
    pub fn from_neff(n_eff: f32) -> Self {
        if !n_eff.is_finite() || n_eff < 10.0 {
            Self::Lt10
        } else if n_eff < 64.0 {
            Self::Ge10Lt64
        } else if n_eff < 256.0 {
            Self::Ge64Lt256
        } else {
            Self::Ge256
        }
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        (self as usize) - 1
    }

    #[inline]
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Lt10),
            1 => Some(Self::Ge10Lt64),
            2 => Some(Self::Ge64Lt256),
            3 => Some(Self::Ge256),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lt10 => "<10",
            Self::Ge10Lt64 => "10..64",
            Self::Ge64Lt256 => "64..256",
            Self::Ge256 => ">=256",
        }
    }
}

/// Closed 1-byte sequence-length stratification bin for Option-A validation selection.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SeqLenBin {
    /// `seq_len < 150`.
    Lt150 = 1,
    /// `150 <= seq_len < 300`.
    Ge150Lt300 = 2,
    /// `300 <= seq_len < 600`.
    Ge300Lt600 = 3,
    /// `seq_len >= 600`.
    Ge600 = 4,
}

const _: () = assert!(core::mem::size_of::<Option<SeqLenBin>>() == 1);

impl SeqLenBin {
    pub const COUNT: usize = 4;

    #[inline]
    #[must_use]
    pub const fn from_seq_len(seq_len: u16) -> Self {
        if seq_len < 150 {
            Self::Lt150
        } else if seq_len < 300 {
            Self::Ge150Lt300
        } else if seq_len < 600 {
            Self::Ge300Lt600
        } else {
            Self::Ge600
        }
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        (self as usize) - 1
    }

    #[inline]
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Lt150),
            1 => Some(Self::Ge150Lt300),
            2 => Some(Self::Ge300Lt600),
            3 => Some(Self::Ge600),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lt150 => "<150",
            Self::Ge150Lt300 => "150..300",
            Self::Ge300Lt600 => "300..600",
            Self::Ge600 => ">=600",
        }
    }
}

/// Flattened `0..48` stratification cell index over `(stratum × N_eff_bin × seq_len_bin)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct OptionACellIndex(u8);

impl OptionACellIndex {
    #[inline]
    #[must_use]
    pub fn from_parts(stratum: VepCorpusStratum, n_eff_full: f32, seq_len: u16) -> Self {
        let idx = stratum.index() * (NeffBin::COUNT * SeqLenBin::COUNT)
            + NeffBin::from_neff(n_eff_full).index() * SeqLenBin::COUNT
            + SeqLenBin::from_seq_len(seq_len).index();
        let idx_u8 = u8::try_from(idx).unwrap_or(0);
        Self(idx_u8)
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn decode_labels(cell_idx: usize) -> (&'static str, &'static str, &'static str) {
        let stride = NeffBin::COUNT * SeqLenBin::COUNT;
        let s_idx = cell_idx / stride;
        let rem = cell_idx % stride;
        let n_idx = rem / SeqLenBin::COUNT;
        let l_idx = rem % SeqLenBin::COUNT;
        let s_lbl = match s_idx {
            0 => VepCorpusStratum::Pdb100.as_str(),
            1 => VepCorpusStratum::AfdbSwissProt.as_str(),
            _ => VepCorpusStratum::MsaOnly.as_str(),
        };
        let n_lbl = match NeffBin::from_index(n_idx) {
            Some(b) => b.as_str(),
            None => NeffBin::Lt10.as_str(),
        };
        let l_lbl = match SeqLenBin::from_index(l_idx) {
            Some(b) => b.as_str(),
            None => SeqLenBin::Lt150.as_str(),
        };
        (s_lbl, n_lbl, l_lbl)
    }
}

/// Configuration for true zero-hub-skip Option-A train/val splitting (`num_folds = 2`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptionAValFoldConfig {
    /// Target validation fraction strictly in `(0.0, 0.50]` (default `0.15`).
    pub target_val_frac: f64,
    /// Fixed validation fold index (`1`; training fold is `0`).
    pub val_fold_id: u8,
}

impl Default for OptionAValFoldConfig {
    fn default() -> Self {
        Self {
            target_val_frac: 0.15,
            val_fold_id: 1,
        }
    }
}

/// Per-protein candidate metadata required for Option-A 48-cell stratified validation selection.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OptionACandidateMeta {
    pub key: FoldCandidateKey,
    pub seq_len: u16,
    pub n_eff_full: f32,
}

/// Per-cell distribution and importance-weight statistics emitted in `fold_override_v3.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptionACellStats {
    pub cell_index: u8,
    pub stratum: String,
    pub neff_bin: String,
    pub seq_len_bin: String,
    pub corpus_count: usize,
    pub isolated_pool_count: usize,
    pub train_count: usize,
    pub val_count: usize,
    pub target_val_count: f64,
    pub importance_weight: f64,
}

/// Summary telemetry for Option-A zero-hub-skip validation splitting (`INV-RM191-OPT-A-*`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptionAValFoldSummary {
    pub target_val_frac: f64,
    pub achieved_val_frac: f64,
    pub giant_component_size: usize,
    pub isolated_pool_size: usize,
    pub max_isolated_component_size: usize,
    pub non_empty_corpus_cells: usize,
    pub non_empty_isolated_cells: usize,
    pub populated_val_cells: usize,
    pub empty_val_cells: usize,
    pub covered_corpus_frac: f64,
    pub min_iso_to_target_ratio: f64,
    pub min_cell_importance_weight: f64,
    pub max_cell_importance_weight: f64,
    pub weighted_val_mass_sum: f64,
    pub cells: Vec<OptionACellStats>,
}

/// Outcome of true zero-hub-skip Option-A validation split assignment (`num_folds = 2`).
#[derive(Clone, Debug, PartialEq)]
pub struct OptionAValFoldOutcome {
    pub fold_ids: Vec<u8>,
    pub hub_cap: HubCapSummary,
    pub summary: OptionAValFoldSummary,
}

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
    /// Number of hub-excluded (`>2%` superfamily) `CATH` `C.A.T.H` keys declared in `HubCapSummary`.
    #[serde(default)]
    pub hub_excluded_cath_h_key_count: usize,
    /// Number of hub-excluded (`>2%` superfamily) `Pfam-A` clan IDs declared in `HubCapSummary`.
    #[serde(default)]
    pub hub_excluded_pfam_clan_id_count: usize,
    /// Number of hub-excluded (`>2%` superfamily) `Pfam-A` family IDs declared in `HubCapSummary`.
    #[serde(default)]
    pub hub_excluded_pfam_fam_id_count: usize,
    /// Number of hub-excluded `CATH` `C.A.T.H` keys that actually spanned `>= 2` folds.
    #[serde(default)]
    pub hub_excluded_cross_fold_cath_h_key: usize,
    /// Number of hub-excluded `Pfam-A` clan IDs that actually spanned `>= 2` folds.
    #[serde(default)]
    pub hub_excluded_cross_fold_pfam_clan_id: usize,
    /// Number of hub-excluded `Pfam-A` family IDs that actually spanned `>= 2` folds.
    #[serde(default)]
    pub hub_excluded_cross_fold_pfam_fam_id: usize,
}

impl CrossFoldLeakageReport {
    /// Strict zero-leakage predicate: requires zero Tier-1 sequence overlaps, zero non-hub
    /// Tier-2/3 overlaps, zero cross-fold splits among bridge-capped keys, AND zero cross-fold
    /// splits among hub-excluded (`>2%` superfamily) keys.
    #[inline]
    #[must_use]
    pub const fn is_zero_leakage(&self) -> bool {
        self.is_zero_non_hub_leakage()
            && self.hub_excluded_cross_fold_cath_h_key == 0
            && self.hub_excluded_cross_fold_pfam_clan_id == 0
            && self.hub_excluded_cross_fold_pfam_fam_id == 0
    }

    /// Returns `true` iff all Tier-1 sequence axes, all non-hub Tier-2/3 axes, AND all
    /// bridge-capped Tier-2/3 axes have zero cross-fold splits (allowing only intentional
    /// `BalancedKFold` `hub_excluded_*` splits, which remain explicitly counted in
    /// `hub_excluded_cross_fold_*`).
    #[inline]
    #[must_use]
    pub const fn is_zero_non_hub_leakage(&self) -> bool {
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

#[inline]
fn count_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

fn build_unconditional_all_keys_components(items: &[FoldCandidateKey]) -> Vec<FoldComponent> {
    let canonical_order = canonical_item_order(items);
    let mut dsu = DisjointSet::new(items.len());
    let mut seen_u30: HashMap<u32, usize> = HashMap::new();
    let mut seen_sprot: HashMap<u32, usize> = HashMap::new();
    let mut seen_hash: HashMap<u64, usize> = HashMap::new();
    let mut seen_fam: HashMap<u32, usize> = HashMap::new();
    let mut seen_clan: HashMap<u32, usize> = HashMap::new();
    let mut seen_cath: HashMap<u64, usize> = HashMap::new();

    for (rank, &orig_idx) in canonical_order.iter().enumerate() {
        let item = &items[orig_idx];
        union_seen(&mut dsu, &mut seen_hash, item.seq_hash64, rank);
        if let Some(u30) = item.u30_cid {
            union_seen(&mut dsu, &mut seen_u30, u30, rank);
        }
        if let Some(sp) = item.sprot_cid {
            union_seen(&mut dsu, &mut seen_sprot, sp, rank);
        }
        if item.pfam_fam_id != 0 {
            union_seen(&mut dsu, &mut seen_fam, item.pfam_fam_id, rank);
        }
        if item.pfam_clan_id != 0 {
            union_seen(&mut dsu, &mut seen_clan, item.pfam_clan_id, rank);
        }
        if item.cath_h_key != 0 {
            union_seen(&mut dsu, &mut seen_cath, item.cath_h_key, rank);
        }
    }

    let mut by_root: BTreeMap<usize, (usize, Vec<usize>)> = BTreeMap::new();
    for (rank, &orig_idx) in canonical_order.iter().enumerate() {
        let root = dsu.find(rank);
        let entry = by_root.entry(root).or_insert_with(|| (rank, Vec::new()));
        entry.1.push(orig_idx);
    }

    let mut components: Vec<FoldComponent> = Vec::with_capacity(by_root.len());
    for (min_canonical_rank, members) in by_root.into_values() {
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
    components
}

/// Flat 1D CSR representations for Option-A isolated components and cell-to-component posting lists.
struct OptionAComponentCsr {
    comp_cell_offsets: Vec<usize>,
    comp_cell_entries: Vec<(u8, u32)>,
    cell_comp_offsets: [usize; OPTION_A_NUM_CELLS + 1],
    cell_comp_ids: Vec<usize>,
}

impl OptionAComponentCsr {
    fn build(iso_comps: &[FoldComponent], item_cells: &[OptionACellIndex]) -> Self {
        let mut comp_cell_offsets = Vec::with_capacity(iso_comps.len() + 1);
        let mut comp_cell_entries: Vec<(u8, u32)> = Vec::with_capacity(iso_comps.len() * 2);
        let mut cell_comp_counts = [0usize; OPTION_A_NUM_CELLS];

        let mut local_hist = [0u32; OPTION_A_NUM_CELLS];
        comp_cell_offsets.push(0);
        for comp in iso_comps {
            for &idx in &comp.members {
                local_hist[item_cells[idx].as_usize()] += 1;
            }
            for (c_idx, count) in local_hist.iter_mut().enumerate() {
                if *count > 0 {
                    let c_u8 = u8::try_from(c_idx).unwrap_or(0);
                    comp_cell_entries.push((c_u8, *count));
                    cell_comp_counts[c_idx] += 1;
                    *count = 0;
                }
            }
            comp_cell_offsets.push(comp_cell_entries.len());
        }

        let mut cell_comp_offsets = [0usize; OPTION_A_NUM_CELLS + 1];
        for c in 0..OPTION_A_NUM_CELLS {
            cell_comp_offsets[c + 1] = cell_comp_offsets[c] + cell_comp_counts[c];
        }
        let mut cell_comp_ids = vec![0usize; cell_comp_offsets[OPTION_A_NUM_CELLS]];
        let mut cursor = cell_comp_offsets;
        for comp_idx in 0..iso_comps.len() {
            let lo = comp_cell_offsets[comp_idx];
            let hi = comp_cell_offsets[comp_idx + 1];
            for &(cell_u8, _) in &comp_cell_entries[lo..hi] {
                let c = usize::from(cell_u8);
                cell_comp_ids[cursor[c]] = comp_idx;
                cursor[c] += 1;
            }
        }

        Self {
            comp_cell_offsets,
            comp_cell_entries,
            cell_comp_offsets,
            cell_comp_ids,
        }
    }

    #[inline]
    fn comp_cells(&self, comp_idx: usize) -> &[(u8, u32)] {
        &self.comp_cell_entries
            [self.comp_cell_offsets[comp_idx]..self.comp_cell_offsets[comp_idx + 1]]
    }

    #[inline]
    fn cell_comps(&self, cell_idx: usize) -> &[usize] {
        &self.cell_comp_ids[self.cell_comp_offsets[cell_idx]..self.cell_comp_offsets[cell_idx + 1]]
    }
}

struct OptionASolver<'a> {
    iso_comps: &'a [FoldComponent],
    csr: &'a OptionAComponentCsr,
    iso_counts: [usize; OPTION_A_NUM_CELLS],
    target_eff: [f64; OPTION_A_NUM_CELLS],
    val_counts: [usize; OPTION_A_NUM_CELLS],
    selected: Vec<bool>,
}

impl<'a> OptionASolver<'a> {
    fn new(
        iso_comps: &'a [FoldComponent],
        csr: &'a OptionAComponentCsr,
        corpus_counts: &[usize; OPTION_A_NUM_CELLS],
        iso_counts: &[usize; OPTION_A_NUM_CELLS],
        target_val_frac: f64,
    ) -> Self {
        let mut target_eff = [0.0f64; OPTION_A_NUM_CELLS];
        for c in 0..OPTION_A_NUM_CELLS {
            if iso_counts[c] > 0 {
                target_eff[c] = (target_val_frac * count_to_f64(corpus_counts[c])).max(1.0);
            }
        }
        Self {
            iso_comps,
            csr,
            iso_counts: *iso_counts,
            target_eff,
            val_counts: [0usize; OPTION_A_NUM_CELLS],
            selected: vec![false; iso_comps.len()],
        }
    }

    #[inline]
    fn eval_delta_j(&self, comp_idx: usize, sign: f64) -> f64 {
        let mut delta = 0.0f64;
        for &(cell_u8, cnt_u32) in self.csr.comp_cells(comp_idx) {
            let c = usize::from(cell_u8);
            if self.iso_counts[c] == 0 {
                continue;
            }
            let m = f64::from(cnt_u32);
            let v = count_to_f64(self.val_counts[c]);
            let g = self.target_eff[c];
            let denom = g.max(1.0);
            delta += (2.0 * sign * m * (v - g) + m * m) / denom;
        }
        delta
    }

    fn apply_add(&mut self, comp_idx: usize) {
        self.selected[comp_idx] = true;
        for &(cell_u8, cnt_u32) in self.csr.comp_cells(comp_idx) {
            self.val_counts[usize::from(cell_u8)] += cnt_u32 as usize;
        }
    }

    fn apply_remove(&mut self, comp_idx: usize) {
        self.selected[comp_idx] = false;
        for &(cell_u8, cnt_u32) in self.csr.comp_cells(comp_idx) {
            self.val_counts[usize::from(cell_u8)] -= cnt_u32 as usize;
        }
    }

    fn can_remove_preserving_coverage(&self, comp_idx: usize) -> bool {
        self.csr
            .comp_cells(comp_idx)
            .iter()
            .all(|&(cell_u8, cnt_u32)| {
                let c = usize::from(cell_u8);
                self.iso_counts[c] == 0 || self.val_counts[c] > (cnt_u32 as usize)
            })
    }

    fn run_phase_a_coverage(&mut self) {
        for c in 0..OPTION_A_NUM_CELLS {
            if self.iso_counts[c] == 0 || self.val_counts[c] > 0 {
                continue;
            }
            let mut best_opt: Option<(f64, usize)> = None;
            for &comp_idx in self.csr.cell_comps(c) {
                if self.selected[comp_idx] {
                    continue;
                }
                let dj = self.eval_delta_j(comp_idx, 1.0);
                let better = match best_opt {
                    None => true,
                    Some((best_dj, best_idx)) => {
                        let a = &self.iso_comps[comp_idx];
                        let b = &self.iso_comps[best_idx];
                        dj.total_cmp(&best_dj)
                            .then_with(|| a.members.len().cmp(&b.members.len()))
                            .then_with(|| a.canonical_key.cmp(&b.canonical_key))
                            .then_with(|| a.min_canonical_rank.cmp(&b.min_canonical_rank))
                            .is_lt()
                    }
                };
                if better {
                    best_opt = Some((dj, comp_idx));
                }
            }
            if let Some((_, chosen)) = best_opt {
                self.apply_add(chosen);
            }
        }
    }

    fn run_phase_b_greedy_pass(&mut self) {
        for comp_idx in 0..self.iso_comps.len() {
            if !self.selected[comp_idx] && self.eval_delta_j(comp_idx, 1.0) < 0.0 {
                self.apply_add(comp_idx);
            }
        }
    }

    fn run_phase_c_refinement(&mut self) {
        const MAX_PASSES: usize = 4;
        const EPS: f64 = -1.0e-12;
        for _ in 0..MAX_PASSES {
            let mut toggles = 0usize;
            for comp_idx in 0..self.iso_comps.len() {
                if !self.selected[comp_idx] {
                    if self.eval_delta_j(comp_idx, 1.0) < EPS {
                        self.apply_add(comp_idx);
                        toggles += 1;
                    }
                } else if self.can_remove_preserving_coverage(comp_idx)
                    && self.eval_delta_j(comp_idx, -1.0) < EPS
                {
                    self.apply_remove(comp_idx);
                    toggles += 1;
                }
            }
            if toggles == 0 {
                break;
            }
        }
    }
}

struct OptionASummaryInputs {
    total_records: usize,
    giant_component_size: usize,
    isolated_pool_size: usize,
    max_isolated_component_size: usize,
    target_val_frac: f64,
    corpus_counts: [usize; OPTION_A_NUM_CELLS],
    iso_counts: [usize; OPTION_A_NUM_CELLS],
    val_counts: [usize; OPTION_A_NUM_CELLS],
}

fn build_option_a_summary(inp: &OptionASummaryInputs) -> OptionAValFoldSummary {
    let val_total: usize = inp.val_counts.iter().sum();
    let covered_corpus_total: usize = (0..OPTION_A_NUM_CELLS)
        .filter(|&c| inp.val_counts[c] > 0)
        .map(|c| inp.corpus_counts[c])
        .sum();
    let val_total_f = count_to_f64(val_total);
    let covered_f = count_to_f64(covered_corpus_total);
    let total_f = count_to_f64(inp.total_records);

    let mut cells = Vec::with_capacity(OPTION_A_NUM_CELLS);
    let mut non_empty_corpus_cells = 0usize;
    let mut non_empty_isolated_cells = 0usize;
    let mut populated_val_cells = 0usize;
    let mut empty_val_cells = 0usize;
    let mut min_iso_to_target_ratio = f64::INFINITY;
    let mut min_w = f64::INFINITY;
    let mut max_w = 0.0f64;
    let mut weighted_val_mass_sum = 0.0f64;

    for c in 0..OPTION_A_NUM_CELLS {
        let t_c = inp.corpus_counts[c];
        let i_c = inp.iso_counts[c];
        let v_c = inp.val_counts[c];
        let target_c = inp.target_val_frac * count_to_f64(t_c);
        if t_c > 0 {
            non_empty_corpus_cells += 1;
        }
        if i_c > 0 {
            non_empty_isolated_cells += 1;
            if target_c > 0.0 {
                min_iso_to_target_ratio = min_iso_to_target_ratio.min(count_to_f64(i_c) / target_c);
            }
            if v_c > 0 {
                populated_val_cells += 1;
            } else {
                empty_val_cells += 1;
            }
        }
        let w_c = if v_c > 0 && t_c > 0 && covered_f > 0.0 && val_total_f > 0.0 {
            let w = (count_to_f64(t_c) / covered_f) / (count_to_f64(v_c) / val_total_f);
            min_w = min_w.min(w);
            max_w = max_w.max(w);
            weighted_val_mass_sum += count_to_f64(v_c) * w;
            w
        } else {
            0.0
        };
        let (s_lbl, n_lbl, l_lbl) = OptionACellIndex::decode_labels(c);
        cells.push(OptionACellStats {
            cell_index: u8::try_from(c).unwrap_or(0),
            stratum: s_lbl.to_owned(),
            neff_bin: n_lbl.to_owned(),
            seq_len_bin: l_lbl.to_owned(),
            corpus_count: t_c,
            isolated_pool_count: i_c,
            train_count: t_c.saturating_sub(v_c),
            val_count: v_c,
            target_val_count: target_c,
            importance_weight: w_c,
        });
    }

    OptionAValFoldSummary {
        target_val_frac: inp.target_val_frac,
        achieved_val_frac: if total_f > 0.0 {
            val_total_f / total_f
        } else {
            0.0
        },
        giant_component_size: inp.giant_component_size,
        isolated_pool_size: inp.isolated_pool_size,
        max_isolated_component_size: inp.max_isolated_component_size,
        non_empty_corpus_cells,
        non_empty_isolated_cells,
        populated_val_cells,
        empty_val_cells,
        covered_corpus_frac: if total_f > 0.0 {
            covered_f / total_f
        } else {
            0.0
        },
        min_iso_to_target_ratio: if min_iso_to_target_ratio.is_finite() {
            min_iso_to_target_ratio
        } else {
            0.0
        },
        min_cell_importance_weight: if min_w.is_finite() { min_w } else { 0.0 },
        max_cell_importance_weight: max_w,
        weighted_val_mass_sum,
        cells,
    }
}

/// Assigns a true zero-hub-skip Option-A train (`fold_id = 0`) vs. validation (`fold_id = 1`) split
/// (`INV-RM191-OPT-A-ZERO-LEAK-1`, `INV-RM191-OPT-A-DETERMINISM-2`, `INV-RM191-OPT-A-CELL-BALANCE-3`).
///
/// Quarantines the giant connected component strictly inside `fold_id = 0` and selects `fold_id = 1`
/// from the isolated pool via linear-time $O(K \cdot \bar{d})$ 48-cell inverse-variance-weighted
/// L2 residual minimization.
///
/// # Errors
/// Returns an error if `config.target_val_frac` is outside `(0.0, 0.50]`, `config.val_fold_id != 1`,
/// the corpus is empty, or the isolated pool contains 0 components.
pub fn assign_option_a_val_fold(
    items: &[OptionACandidateMeta],
    config: OptionAValFoldConfig,
) -> Result<OptionAValFoldOutcome> {
    ensure!(
        config.target_val_frac.is_finite()
            && config.target_val_frac > 0.0
            && config.target_val_frac <= 0.50,
        "Option-A target_val_frac must be finite in (0.0, 0.50], got {}",
        config.target_val_frac
    );
    ensure!(
        config.val_fold_id == 1,
        "Option-A split strictly uses val_fold_id = 1 (train = 0), got {}",
        config.val_fold_id
    );
    ensure!(
        !items.is_empty(),
        "Option-A split cannot run on an empty corpus"
    );

    let keys: Vec<FoldCandidateKey> = items.iter().map(|m| m.key).collect();
    let item_cells: Vec<OptionACellIndex> = items
        .iter()
        .map(|m| OptionACellIndex::from_parts(m.key.stratum, m.n_eff_full, m.seq_len))
        .collect();

    let components = build_unconditional_all_keys_components(&keys);
    ensure!(
        components.len() >= 2,
        "Option-A split requires >= 2 connected components (isolated pool is empty; single component has {} records)",
        items.len()
    );

    let giant_component_size = components[0].members.len();
    let iso_comps = &components[1..];
    let isolated_pool_size = items.len().saturating_sub(giant_component_size);
    let max_isolated_component_size = iso_comps.first().map_or(0, |c| c.members.len());

    let mut corpus_counts = [0usize; OPTION_A_NUM_CELLS];
    for &cell in &item_cells {
        corpus_counts[cell.as_usize()] += 1;
    }
    let mut iso_counts = [0usize; OPTION_A_NUM_CELLS];
    for comp in iso_comps {
        for &idx in &comp.members {
            iso_counts[item_cells[idx].as_usize()] += 1;
        }
    }

    let csr = OptionAComponentCsr::build(iso_comps, &item_cells);
    let mut solver = OptionASolver::new(
        iso_comps,
        &csr,
        &corpus_counts,
        &iso_counts,
        config.target_val_frac,
    );
    solver.run_phase_a_coverage();
    solver.run_phase_b_greedy_pass();
    solver.run_phase_c_refinement();

    let mut fold_ids = vec![0u8; items.len()];
    for (comp_idx, comp) in iso_comps.iter().enumerate() {
        if solver.selected[comp_idx] {
            for &orig_idx in &comp.members {
                fold_ids[orig_idx] = config.val_fold_id;
            }
        }
    }

    let summary = build_option_a_summary(&OptionASummaryInputs {
        total_records: items.len(),
        giant_component_size,
        isolated_pool_size,
        max_isolated_component_size,
        target_val_frac: config.target_val_frac,
        corpus_counts,
        iso_counts,
        val_counts: solver.val_counts,
    });
    ensure!(
        summary.populated_val_cells == summary.non_empty_isolated_cells
            && summary.empty_val_cells == 0,
        "Option-A coverage invariant failed: populated_val_cells={} != non_empty_isolated_cells={} (empty={})",
        summary.populated_val_cells,
        summary.non_empty_isolated_cells,
        summary.empty_val_cells
    );

    let hub_cap = HubCapSummary {
        hub_cluster_threshold: 0,
        hub_capped_pfam_clans: Vec::new(),
        hub_capped_pfam_fams: Vec::new(),
        hub_capped_cath_h_keys: Vec::new(),
        bridge_capped_pfam_fams: Vec::new(),
        bridge_capped_cath_h_keys: Vec::new(),
        bridge_capped_pfam_clans: Vec::new(),
        oversized_tier1_components: 0,
        num_connected_components: components.len(),
        max_component_size: giant_component_size,
    };

    Ok(OptionAValFoldOutcome {
        fold_ids,
        hub_cap,
        summary,
    })
}

#[derive(Clone, Debug)]
struct TieredKeyLeakageTracker<K: Copy + Eq + Ord + std::hash::Hash> {
    hub_excluded: HashSet<K>,
    bridge_capped: HashSet<K>,
    normal_fold: HashMap<K, u8>,
    bridge_fold: HashMap<K, u8>,
    hub_fold: HashMap<K, u8>,
    leaked_normal: BTreeSet<K>,
    leaked_bridge: BTreeSet<K>,
    leaked_hub: BTreeSet<K>,
}

impl<K: Copy + Eq + Ord + std::hash::Hash> TieredKeyLeakageTracker<K> {
    fn new(hub_keys: &[K], bridge_keys: &[K]) -> Self {
        Self {
            hub_excluded: hub_keys.iter().copied().collect(),
            bridge_capped: bridge_keys.iter().copied().collect(),
            normal_fold: HashMap::new(),
            bridge_fold: HashMap::new(),
            hub_fold: HashMap::new(),
            leaked_normal: BTreeSet::new(),
            leaked_bridge: BTreeSet::new(),
            leaked_hub: BTreeSet::new(),
        }
    }

    fn observe(&mut self, key: K, fold: u8) {
        if self.hub_excluded.contains(&key) {
            check_fold_map(&mut self.hub_fold, &mut self.leaked_hub, key, fold);
        } else if self.bridge_capped.contains(&key) {
            check_fold_map(&mut self.bridge_fold, &mut self.leaked_bridge, key, fold);
        } else {
            check_fold_map(&mut self.normal_fold, &mut self.leaked_normal, key, fold);
        }
    }
}

/// Streaming cross-fold leakage accumulator fed one shard at a time during post-build read-back
/// verification (`INV-VEP-TRANSITIVE-CV-1`, `INV-VEP-ATOMIC-IO-1`, `INV-W1-FOLD-BALANCE-1`).
///
/// Tracks fold assignments and cross-fold splits across ALL tiers — including non-hub keys,
/// percolation bridge-capped keys (`bridge_capped_*`), AND universal hub exclusions
/// (`hub_capped_*`) — so strict [`CrossFoldLeakageReport::is_zero_leakage`] returns `true` only
/// when zero splits occur on any axis, while [`CrossFoldLeakageReport::is_zero_non_hub_leakage`]
/// explicitly distinguishes intentional `BalancedKFold` hub splits.
#[derive(Clone, Debug)]
pub struct CrossFoldLeakageVerifier {
    u30_fold: HashMap<u32, u8>,
    sprot_fold: HashMap<u32, u8>,
    hash_fold: HashMap<u64, u8>,
    leaked_u30: BTreeSet<u32>,
    leaked_sprot: BTreeSet<u32>,
    leaked_hash: BTreeSet<u64>,
    cath: TieredKeyLeakageTracker<u64>,
    clan: TieredKeyLeakageTracker<u32>,
    fam: TieredKeyLeakageTracker<u32>,
    total_records: usize,
}

impl CrossFoldLeakageVerifier {
    #[must_use]
    pub fn new(hub_cap: &HubCapSummary) -> Self {
        Self {
            u30_fold: HashMap::new(),
            sprot_fold: HashMap::new(),
            hash_fold: HashMap::new(),
            leaked_u30: BTreeSet::new(),
            leaked_sprot: BTreeSet::new(),
            leaked_hash: BTreeSet::new(),
            cath: TieredKeyLeakageTracker::new(
                &hub_cap.hub_capped_cath_h_keys,
                &hub_cap.bridge_capped_cath_h_keys,
            ),
            clan: TieredKeyLeakageTracker::new(
                &hub_cap.hub_capped_pfam_clans,
                &hub_cap.bridge_capped_pfam_clans,
            ),
            fam: TieredKeyLeakageTracker::new(
                &hub_cap.hub_capped_pfam_fams,
                &hub_cap.bridge_capped_pfam_fams,
            ),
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
        if rec.cath_h_key != 0 {
            self.cath.observe(rec.cath_h_key, fold);
        }
        if rec.pfam_clan_id != 0 {
            self.clan.observe(rec.pfam_clan_id, fold);
        }
        if rec.pfam_fam_id != 0 {
            self.fam.observe(rec.pfam_fam_id, fold);
        }
    }

    #[must_use]
    pub fn finish(&self) -> CrossFoldLeakageReport {
        CrossFoldLeakageReport {
            total_records_checked: self.total_records,
            overlap_u30_cid: self.leaked_u30.len(),
            overlap_sprot_cid: self.leaked_sprot.len(),
            overlap_seq_hash64: self.leaked_hash.len(),
            overlap_non_hub_cath_h_key: self.cath.leaked_normal.len(),
            overlap_non_hub_pfam_clan_id: self.clan.leaked_normal.len(),
            overlap_non_hub_pfam_fam_id: self.fam.leaked_normal.len(),
            bridge_capped_cath_h_key_count: self.cath.bridge_capped.len(),
            bridge_capped_pfam_clan_id_count: self.clan.bridge_capped.len(),
            bridge_capped_pfam_fam_id_count: self.fam.bridge_capped.len(),
            bridge_capped_cross_fold_cath_h_key: self.cath.leaked_bridge.len(),
            bridge_capped_cross_fold_pfam_clan_id: self.clan.leaked_bridge.len(),
            bridge_capped_cross_fold_pfam_fam_id: self.fam.leaked_bridge.len(),
            hub_excluded_cath_h_key_count: self.cath.hub_excluded.len(),
            hub_excluded_pfam_clan_id_count: self.clan.hub_excluded.len(),
            hub_excluded_pfam_fam_id_count: self.fam.hub_excluded.len(),
            hub_excluded_cross_fold_cath_h_key: self.cath.leaked_hub.len(),
            hub_excluded_cross_fold_pfam_clan_id: self.clan.leaked_hub.len(),
            hub_excluded_cross_fold_pfam_fam_id: self.fam.leaked_hub.len(),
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
        assert!(parsed_rep.is_zero_non_hub_leakage());
        assert_eq!(parsed_rep.bridge_capped_pfam_fam_id_count, 0);
        assert_eq!(parsed_rep.bridge_capped_cross_fold_cath_h_key, 0);
        assert_eq!(parsed_rep.bridge_capped_cross_fold_pfam_clan_id, 0);
        assert_eq!(parsed_rep.bridge_capped_cross_fold_pfam_fam_id, 0);
        assert_eq!(parsed_rep.hub_excluded_cath_h_key_count, 0);
        assert_eq!(parsed_rep.hub_excluded_pfam_clan_id_count, 0);
        assert_eq!(parsed_rep.hub_excluded_pfam_fam_id_count, 0);
        assert_eq!(parsed_rep.hub_excluded_cross_fold_cath_h_key, 0);
        assert_eq!(parsed_rep.hub_excluded_cross_fold_pfam_clan_id, 0);
        assert_eq!(parsed_rep.hub_excluded_cross_fold_pfam_fam_id, 0);
    }

    fn make_leakage_rec(
        seq_hash64: u64,
        u30_cid: u32,
        sprot_cid: u32,
        cath_h_key: u64,
        pfam_fam_id: u32,
        pfam_clan_id: u32,
        fold_id: u8,
    ) -> RawVepRecord {
        RawVepRecord {
            seq_hash64,
            cath_h_key,
            u30_cid,
            sprot_cid,
            pfam_fam_id,
            pfam_clan_id,
            fold_id,
            ..RawVepRecord::default()
        }
    }

    #[test]
    fn hub_excluded_and_bridge_capped_cross_fold_splits_fail_strict_zero_leakage() {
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

        // 1. Hub-excluded AND bridge-capped keys staying strictly within single folds pass
        //    strict `is_zero_leakage()` with exact declared counts and 0 cross-fold splits.
        let mut intact = CrossFoldLeakageVerifier::new(&hub_cap);
        intact.observe_record(&make_leakage_rec(1, 10, 100, cath_hub, 88, 99, 0));
        intact.observe_record(&make_leakage_rec(2, 20, 200, cath_hub, 88, 99, 0));
        intact.observe_record(&make_leakage_rec(3, 30, 300, cath_bridge, 501, 601, 2));
        intact.observe_record(&make_leakage_rec(4, 40, 400, cath_bridge, 501, 601, 2));
        let intact_rep = intact.finish();
        assert!(intact_rep.is_zero_leakage(), "{intact_rep:?}");
        assert!(intact_rep.is_zero_non_hub_leakage(), "{intact_rep:?}");
        assert!(intact_rep.is_zero_non_bridge_leakage(), "{intact_rep:?}");
        assert_eq!(intact_rep.hub_excluded_cath_h_key_count, 1);
        assert_eq!(intact_rep.hub_excluded_pfam_clan_id_count, 1);
        assert_eq!(intact_rep.hub_excluded_pfam_fam_id_count, 1);
        assert_eq!(intact_rep.hub_excluded_cross_fold_cath_h_key, 0);
        assert_eq!(intact_rep.hub_excluded_cross_fold_pfam_clan_id, 0);
        assert_eq!(intact_rep.hub_excluded_cross_fold_pfam_fam_id, 0);

        // 2. Hub-excluded keys spanning folds MUST be counted explicitly and fail strict
        //    `is_zero_leakage()`, while keeping `is_zero_non_hub_leakage() == true`.
        let mut hub_split = CrossFoldLeakageVerifier::new(&hub_cap);
        hub_split.observe_record(&make_leakage_rec(1, 10, 100, cath_hub, 88, 99, 0));
        hub_split.observe_record(&make_leakage_rec(2, 20, 200, cath_hub, 88, 99, 1));
        let hub_rep = hub_split.finish();
        assert!(!hub_rep.is_zero_leakage(), "{hub_rep:?}");
        assert!(hub_rep.is_zero_non_hub_leakage(), "{hub_rep:?}");
        assert!(hub_rep.is_zero_non_bridge_leakage(), "{hub_rep:?}");
        assert_eq!(hub_rep.hub_excluded_cross_fold_cath_h_key, 1);
        assert_eq!(hub_rep.hub_excluded_cross_fold_pfam_clan_id, 1);
        assert_eq!(hub_rep.hub_excluded_cross_fold_pfam_fam_id, 1);

        // 3. Bridge-capped Pfam/clan/CATH keys spanning folds must fail BOTH `is_zero_leakage()`
        //    and `is_zero_non_hub_leakage()`, while keeping `is_zero_non_bridge_leakage() == true`.
        let mut split = CrossFoldLeakageVerifier::new(&hub_cap);
        split.observe_record(&make_leakage_rec(10, 100, 1000, cath_bridge, 501, 601, 0));
        split.observe_record(&make_leakage_rec(11, 101, 1001, cath_bridge, 501, 601, 1));
        let split_rep = split.finish();
        assert!(split_rep.is_zero_non_bridge_leakage(), "{split_rep:?}");
        assert!(!split_rep.is_zero_non_hub_leakage(), "{split_rep:?}");
        assert!(!split_rep.is_zero_leakage(), "{split_rep:?}");
        assert_eq!(split_rep.bridge_capped_cross_fold_cath_h_key, 1);
        assert_eq!(split_rep.bridge_capped_cross_fold_pfam_clan_id, 1);
        assert_eq!(split_rep.bridge_capped_cross_fold_pfam_fam_id, 1);
    }

    #[test]
    fn option_a_quarantines_giant_component_and_has_exact_zero_leakage() {
        let cath_hub = pack_cath_h_key(3, 40, 50, 300);
        let mut items: Vec<OptionACandidateMeta> = Vec::new();
        // Giant component of 20 records bridged via clan=23 and cath_hub.
        for i in 0..20u64 {
            let clan = if i < 12 { 23 } else { 36 };
            let cath = if i == 11 || i == 12 { cath_hub } else { 0 };
            let fam = u32::try_from((i / 2) + 1).expect("fits");
            items.push(OptionACandidateMeta {
                key: make_cand(
                    i,
                    Some(u32::try_from(i + 1).expect("fits")),
                    None,
                    cath,
                    fam,
                    clan,
                    VepCorpusStratum::AfdbSwissProt,
                ),
                seq_len: 200,
                n_eff_full: 50.0,
            });
        }
        // 40 isolated components of sizes 1..=2 across strata/bins.
        let mut next_id = 100u64;
        for c in 0..40u64 {
            let stratum = match c % 3 {
                0 => VepCorpusStratum::Pdb100,
                1 => VepCorpusStratum::AfdbSwissProt,
                _ => VepCorpusStratum::MsaOnly,
            };
            let seq_len = [100u16, 220, 400, 800][usize::try_from(c % 4).expect("fits")];
            let n_eff = [4.0f32, 30.0, 120.0, 350.0][usize::try_from((c / 4) % 4).expect("fits")];
            let fam = u32::try_from(1000 + c).expect("fits");
            let clan = u32::try_from(2000 + c).expect("fits");
            let cath = pack_cath_h_key(1, 10, 10, u16::try_from(c + 1).expect("fits"));
            for _ in 0..2 {
                items.push(OptionACandidateMeta {
                    key: make_cand(
                        next_id,
                        Some(u32::try_from(next_id).expect("fits")),
                        None,
                        cath,
                        fam,
                        clan,
                        stratum,
                    ),
                    seq_len,
                    n_eff_full: n_eff,
                });
                next_id += 1;
            }
        }

        let cfg = OptionAValFoldConfig {
            target_val_frac: 0.20,
            val_fold_id: 1,
        };
        let out = assign_option_a_val_fold(&items, cfg).expect("option A succeeds");
        assert_eq!(out.summary.giant_component_size, 20);
        assert_eq!(out.summary.isolated_pool_size, 80);
        assert!(out.hub_cap.hub_capped_pfam_clans.is_empty());
        assert!(out.hub_cap.bridge_capped_pfam_clans.is_empty());
        // Giant component strictly in fold_id = 0.
        for &fid in &out.fold_ids[..20] {
            assert_eq!(fid, 0, "giant component must stay in fold 0");
        }
        let val_cnt = out
            .fold_ids
            .iter()
            .fold(0usize, |acc, &f| acc + usize::from(f == 1));
        assert!(val_cnt > 0 && val_cnt <= 80);

        // Zero-exclusion leakage verification across all 6 keys.
        let mut verifier = CrossFoldLeakageVerifier::new(&out.hub_cap);
        for (item, &fid) in items.iter().zip(&out.fold_ids) {
            verifier.observe_record(&RawVepRecord {
                seq_hash64: item.key.seq_hash64,
                u30_cid: item.key.u30_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
                sprot_cid: item.key.sprot_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
                cath_h_key: item.key.cath_h_key,
                pfam_fam_id: item.key.pfam_fam_id,
                pfam_clan_id: item.key.pfam_clan_id,
                fold_id: fid,
                ..RawVepRecord::default()
            });
        }
        let rep = verifier.finish();
        assert!(rep.is_zero_leakage(), "expected exact 0 leakage: {rep:?}");

        // Permutation invariance: reversing input produces identical per-seq_hash64 fold IDs.
        let mut rev_items = items.clone();
        rev_items.reverse();
        let rev_out = assign_option_a_val_fold(&rev_items, cfg).expect("reversed succeeds");
        let orig_map: BTreeMap<u64, u8> = items
            .iter()
            .zip(&out.fold_ids)
            .map(|(m, &f)| (m.key.seq_hash64, f))
            .collect();
        let rev_map: BTreeMap<u64, u8> = rev_items
            .iter()
            .zip(&rev_out.fold_ids)
            .map(|(m, &f)| (m.key.seq_hash64, f))
            .collect();
        assert_eq!(orig_map, rev_map, "Option A must be input-order invariant");
    }

    #[test]
    fn option_a_populates_all_non_empty_cells_and_conserves_importance_weight_mass() {
        let mut items: Vec<OptionACandidateMeta> = Vec::new();
        let mut next_id = 1u64;
        // Giant component occupies cell 0 exclusively (10 records, giant-only cell) + cell 1 (20 records).
        for i in 0..30u64 {
            let seq_len = if i < 10 { 100 } else { 200 };
            items.push(OptionACandidateMeta {
                key: make_cand(next_id, Some(1), None, 0, 1, 99, VepCorpusStratum::Pdb100),
                seq_len,
                n_eff_full: 5.0,
            });
            next_id += 1;
        }
        // Populate remaining 47 cells (cells 1..48) in isolated pool, including tiny cell with count=2.
        let len_vals = [100u16, 200, 400, 700];
        let neff_vals = [f32::NAN, 25.0, 100.0, 300.0];
        let strata = [
            VepCorpusStratum::Pdb100,
            VepCorpusStratum::AfdbSwissProt,
            VepCorpusStratum::MsaOnly,
        ];
        for (s_i, &st) in strata.iter().enumerate() {
            for (n_i, &nf) in neff_vals.iter().enumerate() {
                for (l_i, &sl) in len_vals.iter().enumerate() {
                    let cell_i = s_i * 16 + n_i * 4 + l_i;
                    if cell_i == 0 {
                        continue; // Leave cell 0 giant-only to test N_covered normalization.
                    }
                    let count = if cell_i == 47 { 2 } else { 10 };
                    for _ in 0..count {
                        items.push(OptionACandidateMeta {
                            key: make_cand(
                                next_id,
                                Some(u32::try_from(next_id + 1000).expect("fits")),
                                None,
                                0,
                                0,
                                0,
                                st,
                            ),
                            seq_len: sl,
                            n_eff_full: nf,
                        });
                        next_id += 1;
                    }
                }
            }
        }

        let out = assign_option_a_val_fold(
            &items,
            OptionAValFoldConfig {
                target_val_frac: 0.15,
                val_fold_id: 1,
            },
        )
        .expect("option A succeeds");
        assert_eq!(out.summary.non_empty_corpus_cells, 48);
        assert_eq!(out.summary.non_empty_isolated_cells, 47);
        assert_eq!(out.summary.populated_val_cells, 47);
        assert_eq!(out.summary.empty_val_cells, 0);
        assert!(out.summary.covered_corpus_frac < 1.0);
        // Tiny cell 47 (count=2, target=0.30) must still have val_count >= 1.
        assert!(out.summary.cells[47].val_count >= 1);
        // Giant-only cell 0 must have val_count == 0 and importance_weight == 0.0.
        assert_eq!(out.summary.cells[0].val_count, 0);
        assert!((out.summary.cells[0].importance_weight - 0.0).abs() < 1e-12);
        // Unconditional mass conservation: sum(V[c] * w_c) == N_val within 1e-9.
        let val_total = out
            .fold_ids
            .iter()
            .fold(0usize, |acc, &f| acc + usize::from(f == 1));
        let val_total_f = count_to_f64(val_total);
        assert!(
            (out.summary.weighted_val_mass_sum - val_total_f).abs() < 1e-9,
            "mass conservation violated: {} != {}",
            out.summary.weighted_val_mass_sum,
            val_total_f
        );
    }

    #[test]
    fn option_a_rejects_degenerate_single_component_and_invalid_target_frac() {
        let single_comp = vec![
            OptionACandidateMeta {
                key: make_cand(1, Some(10), None, 0, 1, 23, VepCorpusStratum::Pdb100),
                seq_len: 120,
                n_eff_full: 20.0,
            },
            OptionACandidateMeta {
                key: make_cand(2, Some(10), None, 0, 1, 23, VepCorpusStratum::Pdb100),
                seq_len: 120,
                n_eff_full: 20.0,
            },
        ];
        assert!(assign_option_a_val_fold(&single_comp, OptionAValFoldConfig::default()).is_err());
        assert!(assign_option_a_val_fold(&[], OptionAValFoldConfig::default()).is_err());
        for bad in [0.0, -0.1, 0.51, f64::NAN, f64::INFINITY] {
            let res = assign_option_a_val_fold(
                &single_comp,
                OptionAValFoldConfig {
                    target_val_frac: bad,
                    val_fold_id: 1,
                },
            );
            assert!(res.is_err(), "expected error for target_val_frac={bad}");
        }
    }
}
