//! Cross-Vault `.p3d` Structure Predicate & Cached Join Evaluators (`pvault_query::dsl::eval::p3d_bridge`).

use bytes::Bytes;
use pvault_core::types::{ClusterId, P3dChainId, RawP3dChainEntry, Residue, SeqHash64, SeqId};
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::backend::VaultStorage;
use crate::dsl::ast::{FieldPredicate, NumericPredicate, Structure3dMetric};
use crate::p3d::CrossTableJoinKey;
use crate::reader::CentroidProfile;
use crate::service::{ConformationFilter, P3dJoinEntry, VaultService};

#[derive(Copy, Clone, Default)]
enum CachedMetric<T: Copy> {
    #[default]
    Uncomputed,
    Missing,
    Present(T),
}

#[derive(Copy, Clone, Default)]
struct ChainEvalCache {
    ss_pcts: CachedMetric<(f32, f32, f32)>,
    hinge_residues: CachedMetric<u32>,
    hinge_rmsd: CachedMetric<f32>,
}

/// Candidate sequence scope for cached cross-vault `.p3d` predicate refinement.
enum P3dCandidateScope<'a> {
    /// Candidate set covers every sequence in `join_idx.acc_matches` (`base` is `None` or a superset of `acc_matches`).
    AllAccMatches,
    /// Candidate set is a non-empty proper subset of `join_idx.acc_matches` with known intersection cardinality.
    ConstrainedSubset {
        base: &'a RoaringBitmap,
        intersection_len: u64,
    },
}

impl<'a> P3dCandidateScope<'a> {
    #[inline]
    fn resolve(
        base: Option<&'a RoaringBitmap>,
        join_idx: &crate::service::P3dJoinIndex,
    ) -> Option<Self> {
        let acc_len = join_idx.acc_matches.len();
        if acc_len == 0 || join_idx.seq_to_chain.is_empty() {
            return None;
        }
        match base {
            None => Some(Self::AllAccMatches),
            Some(b) => {
                if b.is_empty() {
                    return None;
                }
                let k = b.intersection_len(&join_idx.acc_matches);
                if k == 0 {
                    None
                } else if k == acc_len {
                    Some(Self::AllAccMatches)
                } else {
                    Some(Self::ConstrainedSubset {
                        base: b,
                        intersection_len: k,
                    })
                }
            }
        }
    }

    #[inline]
    fn candidate_count(&self, join_idx: &crate::service::P3dJoinIndex) -> u64 {
        match self {
            Self::AllAccMatches => join_idx.acc_matches.len(),
            Self::ConstrainedSubset {
                intersection_len, ..
            } => *intersection_len,
        }
    }
}

/// Hot `.p3d` index directory footprint inspected by a set of hot chain predicates.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HotDirFootprint {
    /// Only `.p3d` Section 1 (`ChainDir`) is inspected (`Conformations`, `Resolution`).
    ChainDirOnly,
    /// Both `.p3d` Section 1 (`ChainDir`) and Section 2 (`ConformationDir`) are inspected (`StructureSource`, `Plddt`).
    ChainAndConformationDirs,
}

impl HotDirFootprint {
    #[inline]
    const fn touched_dirs(self) -> u64 {
        match self {
            Self::ChainDirOnly => 1,
            Self::ChainAndConformationDirs => 2,
        }
    }
}

/// Partition of `.p3d` predicates into hot-mmap predicates (`ChainDir` / `ConformationDir`, plus
/// Priority-0 `conf_count < 2` checks for `HingeResidues` / `HingeRmsd`) and cold/arena per-chain
/// predicates (`Structure3diMotif`, `HelixPct`, `SheetPct`, `CoilPct`, `HingeResidues`, `HingeRmsd`).
struct P3dPredicateSplit<'a> {
    all_preds: &'a [&'a FieldPredicate],
    hot_preds: Vec<&'a FieldPredicate>,
    cold_ss_preds: Vec<&'a FieldPredicate>,
    footprint: HotDirFootprint,
}

impl<'a> P3dPredicateSplit<'a> {
    fn from_slice(all_preds: &'a [&'a FieldPredicate]) -> Self {
        let mut hot_preds = Vec::with_capacity(all_preds.len());
        let mut cold_ss_preds = Vec::new();
        let mut touches_conf_dir = false;

        for &pred in all_preds {
            match pred {
                FieldPredicate::StructureSource { .. } => {
                    touches_conf_dir = true;
                    hot_preds.push(pred);
                }
                FieldPredicate::Structure3diMotif { .. } => {
                    cold_ss_preds.push(pred);
                }
                FieldPredicate::Structure3d { metric, .. } => match metric {
                    Structure3dMetric::Conformations | Structure3dMetric::Resolution => {
                        hot_preds.push(pred);
                    }
                    Structure3dMetric::Plddt => {
                        touches_conf_dir = true;
                        hot_preds.push(pred);
                    }
                    Structure3dMetric::HelixPct
                    | Structure3dMetric::SheetPct
                    | Structure3dMetric::CoilPct
                    | Structure3dMetric::HingeResidues
                    | Structure3dMetric::HingeRmsd => {
                        cold_ss_preds.push(pred);
                    }
                },
                _ => hot_preds.push(pred),
            }
        }

        let footprint = if touches_conf_dir {
            HotDirFootprint::ChainAndConformationDirs
        } else {
            HotDirFootprint::ChainDirOnly
        };

        Self {
            all_preds,
            hot_preds,
            cold_ss_preds,
            footprint,
        }
    }

    /// Algorithmic cache-line cost comparison deciding whether a linear sequential pre-evaluation pass
    /// over `0..num_chains` (`C_linear`) beats on-demand galloping + random chain probes (`C_ondemand`).
    #[inline]
    fn should_pre_evaluate_bitset(
        &self,
        num_chains: u64,
        join_idx: &crate::service::P3dJoinIndex,
        scope: &P3dCandidateScope<'_>,
    ) -> bool {
        const RANDOM_VS_SEQ_WEIGHT: u64 = 8;
        if self.all_preds.is_empty() || num_chains == 0 {
            return false;
        }
        let k = scope.candidate_count(join_idx);
        if k == 0 {
            return false;
        }
        let m = u64::try_from(join_idx.seq_to_chain.len()).unwrap_or(u64::MAX);
        let a = join_idx.acc_matches.len().max(1);
        let c_dirs = self.footprint.touched_dirs();
        let gallop_steps = match scope {
            P3dCandidateScope::AllAccMatches => 0,
            P3dCandidateScope::ConstrainedSubset { .. } => {
                u64::from((m / k.max(1) + 2).ilog2()) + 1
            }
        };
        let c_ondemand = k
            .saturating_mul(gallop_steps)
            .saturating_add(k.saturating_mul(RANDOM_VS_SEQ_WEIGHT * c_dirs * m) / a);
        let c_linear = (num_chains.saturating_mul(c_dirs)).div_ceil(2);
        c_ondemand >= c_linear
    }

    /// Evaluates hot directory predicates (`hot_preds`) plus Priority-0 `conf_count < 2`
    /// short-circuits for `HingeResidues` / `HingeRmsd` without unpacking cold `.p3d.pack` arenas.
    #[inline]
    fn matches_hot_and_hinge_short_circuit(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        cid: P3dChainId,
    ) -> bool {
        let Some(chain) = p3d.index_view().chain_entry(cid) else {
            return false;
        };
        let mut cache = ChainEvalCache::default();
        if !self
            .hot_preds
            .iter()
            .all(|pred| matches_p3d_chain_predicate_with_entry(p3d, cid, chain, pred, &mut cache))
        {
            return false;
        }
        if !self.cold_ss_preds.is_empty() && chain.conf_count < 2 {
            for &pred in &self.cold_ss_preds {
                if let FieldPredicate::Structure3d {
                    metric: Structure3dMetric::HingeResidues | Structure3dMetric::HingeRmsd,
                    pred: np,
                } = pred
                    && !np.matches_f32(0.0)
                {
                    return false;
                }
            }
        }
        true
    }

    /// Evaluates only `cold_ss_preds` for a chain that has already passed `matches_hot_and_hinge_short_circuit`.
    #[inline]
    fn matches_cold_only(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        cid: P3dChainId,
    ) -> bool {
        if self.cold_ss_preds.is_empty() {
            return true;
        }
        let Some(chain) = p3d.index_view().chain_entry(cid) else {
            return false;
        };
        let mut cache = ChainEvalCache::default();
        self.cold_ss_preds
            .iter()
            .all(|pred| matches_p3d_chain_predicate_with_entry(p3d, cid, chain, pred, &mut cache))
    }

    /// Evaluates a single `P3dChainId` against all `hot_preds` (plus Priority-0 `conf_count < 2`
    /// short-circuits for `HingeResidues` / `HingeRmsd`) and `cold_ss_preds` using a 24-byte stack-local
    /// [`ChainEvalCache`].
    #[inline]
    fn matches_single_chain(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        cid: P3dChainId,
    ) -> bool {
        self.matches_hot_and_hinge_short_circuit(p3d, cid) && self.matches_cold_only(p3d, cid)
    }

    /// Evaluates `matched_chains` for a single sequence while preserving exact `INV-FUSION-SEMANTIC-EQUIVALENCE`
    /// ($\forall p \in \text{p3d\_preds}, \exists \text{cid} \in \text{matched\_chains}: p(\text{cid})$)
    /// with zero per-chain heap allocations (`0 B` vs `13.2 MB`).
    #[inline]
    fn matches_chain_run(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        matched_chains: &[P3dJoinEntry],
        bitset: &mut Option<ChainPassBitset>,
    ) -> bool {
        if let Some(bs) = bitset.as_mut() {
            if matched_chains
                .iter()
                .any(|e| bs.test(p3d, self, e.chain_id))
            {
                return true;
            }
            if matched_chains.len() <= 1 || self.all_preds.len() <= 1 {
                return false;
            }
        } else if matched_chains.len() == 1 {
            return self.matches_single_chain(p3d, matched_chains[0].chain_id);
        } else if matched_chains
            .iter()
            .any(|e| self.matches_single_chain(p3d, e.chain_id))
        {
            return true;
        } else if self.all_preds.len() <= 1 {
            return false;
        }

        // Multi-chain existential fallback: no single chain satisfied all predicates simultaneously,
        // so check whether for every predicate `p` there exists at least one chain in `matched_chains` satisfying `p`.
        self.all_preds.iter().all(|pred| {
            matched_chains.iter().any(|e| {
                let mut cache = ChainEvalCache::default();
                matches_p3d_chain_predicate(p3d, e.chain_id, pred, &mut cache)
            })
        })
    }
}

/// L1/L2-resident dense bitset (`68.8 KiB` for `550,122` chains, plus an optional `68.8 KiB`
/// `cold_evaluated` memoization bitset when `cold_ss_preds` is non-empty or lazy evaluation is active)
/// recording which `P3dChainId`s satisfy all `.p3d` predicates (`hot_preds` + `cold_ss_preds`)
/// simultaneously (`INV-OPT-P3D-BITSET-UNIFIED`).
struct ChainPassBitset {
    words: Vec<u64>,
    cold_evaluated: Vec<u64>,
    lazy_hot: bool,
}

impl ChainPassBitset {
    fn from_split(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        split: &P3dPredicateSplit<'_>,
        eager_cold: bool,
    ) -> Self {
        let p3d_view = p3d.index_view();
        let num_chains = usize::try_from(p3d_view.header().num_chains).unwrap_or(0);
        let word_len = num_chains.div_ceil(64);
        let mut words = vec![0u64; word_len];
        let eval_cold_now = eager_cold && !split.cold_ss_preds.is_empty();
        let cold_evaluated = if split.cold_ss_preds.is_empty() || eval_cold_now {
            Vec::new()
        } else {
            vec![0u64; word_len]
        };

        let eval_word = |(w_idx, slot): (usize, &mut u64)| {
            let base_cid = w_idx * 64;
            let end_cid = (base_cid + 64).min(num_chains);
            let mut w = 0u64;
            for raw_cid in base_cid..end_cid {
                let Ok(cid_u32) = u32::try_from(raw_cid) else {
                    break;
                };
                if let Some(cid) = P3dChainId::new(cid_u32)
                    && split.matches_hot_and_hinge_short_circuit(p3d, cid)
                {
                    w |= 1u64 << (raw_cid - base_cid);
                }
            }
            if eval_cold_now && w != 0 {
                let mut rem = w;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let raw_cid = base_cid + bit;
                    if let Ok(cid_u32) = u32::try_from(raw_cid)
                        && let Some(cid) = P3dChainId::new(cid_u32)
                        && !split.matches_cold_only(p3d, cid)
                    {
                        w &= !(1u64 << bit);
                    }
                }
            }
            *slot = w;
        };

        if word_len >= 64 {
            words.par_iter_mut().enumerate().for_each(eval_word);
        } else {
            words.iter_mut().enumerate().for_each(eval_word);
        }

        Self {
            words,
            cold_evaluated,
            lazy_hot: false,
        }
    }

    fn from_lazy_all(num_chains: u64) -> Self {
        let n = usize::try_from(num_chains).unwrap_or(0);
        let word_len = n.div_ceil(64);
        Self {
            words: vec![!0u64; word_len],
            cold_evaluated: vec![0u64; word_len],
            lazy_hot: true,
        }
    }

    #[inline]
    fn test(
        &mut self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        split: &P3dPredicateSplit<'_>,
        cid: P3dChainId,
    ) -> bool {
        let idx = cid.get() as usize;
        let word_idx = idx >> 6;
        let bit_mask = 1u64 << (idx & 63);
        let Some(&w) = self.words.get(word_idx) else {
            return false;
        };
        if (w & bit_mask) == 0 {
            return false;
        }
        if self.cold_evaluated.is_empty() {
            return true;
        }
        if (self.cold_evaluated[word_idx] & bit_mask) != 0 {
            return true;
        }
        self.cold_evaluated[word_idx] |= bit_mask;
        let matched = if self.lazy_hot {
            split.matches_single_chain(p3d, cid)
        } else {
            split.matches_cold_only(p3d, cid)
        };
        if matched {
            true
        } else {
            self.words[word_idx] &= !bit_mask;
            false
        }
    }
}

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn eval_has_3d_filter(
        &self,
        candidates: Option<&RoaringBitmap>,
        conf_filter: ConformationFilter,
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let Some(p3d) = self.structure_vault() else {
            return match conf_filter {
                ConformationFilter::With3dEnsemble => RoaringBitmap::new(),
                ConformationFilter::Without3dEnsemble => candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap()),
            };
        };
        let is_large_proteome_p3d = p3d.index_view().chains().len() > 256;
        let cached_p3d = self.p3d_join_bitmaps();

        if is_large_proteome_p3d && let Some(join_idx) = cached_p3d {
            return match (candidates, conf_filter) {
                (Some(base), ConformationFilter::With3dEnsemble) => base & &join_idx.acc_matches,
                (None, ConformationFilter::With3dEnsemble) => join_idx.acc_matches.clone(),
                (Some(base), ConformationFilter::Without3dEnsemble) => base - &join_idx.acc_matches,
                (None, ConformationFilter::Without3dEnsemble) => {
                    self.full_universe_bitmap() - &join_idx.acc_matches
                }
            };
        }

        let owned_universe;
        let base = if let Some(b) = candidates {
            b
        } else {
            owned_universe = self.full_universe_bitmap();
            &owned_universe
        };

        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();
        let mut refined = RoaringBitmap::new();

        for raw_id in base {
            if let Some(seq_id) = SeqId::new(raw_id)
                && let Some(entry) = self.reader().seq_entry(seq_id)
            {
                let direct_3d = cached_p3d.is_some_and(|j| j.acc_matches.contains(raw_id))
                    || self
                        .reader()
                        .metadata()
                        .get_accession(seq_id)
                        .is_ok_and(|acc| {
                            !p3d.resolve_matching_chain_ids_for_accession(&acc, entry.seq_len)
                                .is_empty()
                        });
                let actual_3d = direct_3d
                    || (cached_p3d
                        .is_some_and(|j| j.chain_lengths.contains(u32::from(entry.seq_len)))
                        && self
                            .reader()
                            .decode_sequence_with_cluster_cache(
                                seq_id,
                                &mut cluster_cache,
                                &mut seq_scratch,
                            )
                            .is_ok()
                        && p3d.contains_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                            &seq_scratch,
                        ))));
                if conf_filter.matches(actual_3d) {
                    refined.insert(raw_id);
                }
            }
        }
        refined
    }

    fn eval_fused_p3d_predicates_cached_join(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        join_idx: &crate::service::P3dJoinIndex,
        base: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        let Some(scope) = P3dCandidateScope::resolve(base, join_idx) else {
            return RoaringBitmap::new();
        };
        let num_chains = p3d.index_view().header().num_chains;
        if num_chains == 0 {
            return RoaringBitmap::new();
        }
        let split = P3dPredicateSplit::from_slice(p3d_preds);
        let eager_cold = matches!(scope, P3dCandidateScope::AllAccMatches)
            || scope.candidate_count(join_idx) >= 32_768;
        let mut bitset = if split.should_pre_evaluate_bitset(num_chains, join_idx, &scope) {
            Some(ChainPassBitset::from_split(p3d, &split, eager_cold))
        } else if !split.cold_ss_preds.is_empty() {
            Some(ChainPassBitset::from_lazy_all(num_chains))
        } else {
            None
        };
        let seq_to_chain = &join_idx.seq_to_chain;

        match scope {
            P3dCandidateScope::AllAccMatches => {
                if split.all_preds.len() == 1
                    && let Some(bs) = bitset.as_mut()
                {
                    let mut last_matched: Option<u32> = None;
                    let matched_iter = seq_to_chain.iter().filter_map(|e| {
                        let raw_id = e.pvault_seq_id;
                        if last_matched != Some(raw_id) && bs.test(p3d, &split, e.chain_id) {
                            last_matched = Some(raw_id);
                            Some(raw_id)
                        } else {
                            None
                        }
                    });
                    return RoaringBitmap::from_sorted_iter(matched_iter).unwrap_or_default();
                }

                let mut matched_ids = Vec::new();
                let mut cursor = 0usize;
                while cursor < seq_to_chain.len() {
                    let raw_id = seq_to_chain[cursor].pvault_seq_id;
                    let start = cursor;
                    cursor += 1;
                    while cursor < seq_to_chain.len()
                        && seq_to_chain[cursor].pvault_seq_id == raw_id
                    {
                        cursor += 1;
                    }
                    let matched_chains = &seq_to_chain[start..cursor];
                    if split.matches_chain_run(p3d, matched_chains, &mut bitset) {
                        matched_ids.push(raw_id);
                    }
                }
                RoaringBitmap::from_sorted_iter(matched_ids).unwrap_or_default()
            }
            P3dCandidateScope::ConstrainedSubset { base: b, .. } => {
                let candidates_with_3d = b & &join_idx.acc_matches;
                let mut cursor = 0usize;
                let mut refined = RoaringBitmap::new();

                for raw_id in candidates_with_3d {
                    let rem = &seq_to_chain[cursor..];
                    if rem.is_empty() {
                        break;
                    }
                    let offset = gallop_find_seq_id(rem, raw_id);
                    cursor += offset;
                    let start = cursor;
                    while cursor < seq_to_chain.len()
                        && seq_to_chain[cursor].pvault_seq_id == raw_id
                    {
                        cursor += 1;
                    }
                    let matched_chains = &seq_to_chain[start..cursor];
                    if !matched_chains.is_empty()
                        && split.matches_chain_run(p3d, matched_chains, &mut bitset)
                    {
                        refined.insert(raw_id);
                    }
                }
                refined
            }
        }
    }

    pub(super) fn eval_fused_p3d_predicates(
        &self,
        candidates: Option<&RoaringBitmap>,
        p3d_preds: &[&FieldPredicate],
    ) -> RoaringBitmap {
        if candidates.is_some_and(RoaringBitmap::is_empty) || p3d_preds.is_empty() {
            return RoaringBitmap::new();
        }
        let Some(p3d) = self.structure_vault() else {
            return RoaringBitmap::new();
        };
        let num_chains = p3d.index_view().header().num_chains;
        let is_large_proteome_p3d = num_chains > 256;
        let cached_p3d = self.p3d_join_bitmaps();

        if is_large_proteome_p3d && let Some(join_idx) = cached_p3d {
            return Self::eval_fused_p3d_predicates_cached_join(
                p3d, join_idx, candidates, p3d_preds,
            );
        }

        let owned_universe;
        let base = if let Some(b) = candidates {
            b
        } else {
            owned_universe = self.full_universe_bitmap();
            &owned_universe
        };

        let split = P3dPredicateSplit::from_slice(p3d_preds);
        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();
        let mut refined = RoaringBitmap::new();

        for raw_id in base {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(entry) = self.reader().seq_entry(seq_id) else {
                continue;
            };
            let mut chain_ids = Vec::new();
            if let Ok(acc) = self.reader().metadata().get_accession(seq_id) {
                chain_ids = p3d.resolve_matching_chain_ids_for_accession(&acc, entry.seq_len);
            }
            if chain_ids.is_empty()
                && cached_p3d.is_some_and(|j| j.chain_lengths.contains(u32::from(entry.seq_len)))
                && self
                    .reader()
                    .decode_sequence_with_cluster_cache(
                        seq_id,
                        &mut cluster_cache,
                        &mut seq_scratch,
                    )
                    .is_ok()
            {
                chain_ids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(
                    &seq_scratch,
                )));
            }
            if chain_ids.is_empty() {
                continue;
            }
            let matched = if chain_ids.len() == 1 {
                split.matches_single_chain(p3d, chain_ids[0])
            } else if chain_ids
                .iter()
                .any(|&cid| split.matches_single_chain(p3d, cid))
            {
                true
            } else if p3d_preds.len() <= 1 {
                false
            } else {
                p3d_preds.iter().all(|pred| {
                    chain_ids.iter().any(|&cid| {
                        let mut cache = ChainEvalCache::default();
                        matches_p3d_chain_predicate(p3d, cid, pred, &mut cache)
                    })
                })
            };
            if matched {
                refined.insert(raw_id);
            }
        }
        refined
    }
}

#[inline]
fn gallop_find_seq_id(rem: &[P3dJoinEntry], raw_id: u32) -> usize {
    if rem[0].pvault_seq_id == raw_id {
        return 0;
    }
    let mut step = 1usize;
    let mut lo = 0usize;
    while step < rem.len() && rem[step].pvault_seq_id < raw_id {
        lo = step;
        step <<= 1;
    }
    let hi = step.min(rem.len());
    lo + rem[lo..hi].partition_point(|e| e.pvault_seq_id < raw_id)
}

#[inline]
fn matches_p3d_chain_predicate(
    p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
    cid: P3dChainId,
    pred: &FieldPredicate,
    cache: &mut ChainEvalCache,
) -> bool {
    let Some(chain) = p3d.index_view().chain_entry(cid) else {
        return false;
    };
    matches_p3d_chain_predicate_with_entry(p3d, cid, chain, pred, cache)
}

#[inline]
fn matches_p3d_chain_predicate_with_entry(
    p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
    cid: P3dChainId,
    chain: &RawP3dChainEntry,
    pred: &FieldPredicate,
    cache: &mut ChainEvalCache,
) -> bool {
    let p3d_view = p3d.index_view();
    match pred {
        FieldPredicate::StructureSource { sources, polarity } => {
            let Some(state0) = p3d_view.confs().get(chain.first_conf_id as usize) else {
                return false;
            };
            let Some(src) = state0.source() else {
                return false;
            };
            polarity.apply(sources.contains(&src))
        }
        FieldPredicate::Structure3diMotif {
            pattern, polarity, ..
        } => {
            let Ok((packed_3di, len)) = p3d.chain_3di_packed(cid) else {
                return false;
            };
            polarity.apply(pattern.is_match_packed_3di(packed_3di, len))
        }
        FieldPredicate::Structure3d {
            metric,
            pred: num_pred,
        } => matches_p3d_metric(p3d, cid, chain, *metric, num_pred, cache),
        _ => false,
    }
}

#[inline]
fn matches_p3d_metric(
    p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
    cid: P3dChainId,
    chain: &RawP3dChainEntry,
    metric: Structure3dMetric,
    num_pred: &NumericPredicate<f32>,
    cache: &mut ChainEvalCache,
) -> bool {
    match metric {
        Structure3dMetric::Conformations => num_pred.matches_f32(f32::from(chain.conf_count)),
        Structure3dMetric::Resolution => {
            if chain.resolution_hundredths == 0 {
                return false;
            }
            let res_a = f32::from(chain.resolution_hundredths) / 100.0;
            num_pred.matches_f32(res_a)
        }
        Structure3dMetric::Plddt => {
            let Some(state0) = p3d.index_view().confs().get(chain.first_conf_id as usize) else {
                return false;
            };
            num_pred.matches_f32(f32::from(state0.mean_plddt))
        }
        Structure3dMetric::HingeResidues => {
            if chain.conf_count < 2 {
                return num_pred.matches_f32(0.0);
            }
            let count = match cache.hinge_residues {
                CachedMetric::Present(c) => c,
                CachedMetric::Missing => return false,
                CachedMetric::Uncomputed => {
                    if let Ok(c) = p3d.chain_active_hinge_residues(cid) {
                        cache.hinge_residues = CachedMetric::Present(c);
                        c
                    } else {
                        cache.hinge_residues = CachedMetric::Missing;
                        return false;
                    }
                }
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "Active hinge residue count is bounded by chain length (<= 65535), which is exact in f32"
            )]
            num_pred.matches_f32(count as f32)
        }
        Structure3dMetric::HelixPct | Structure3dMetric::SheetPct | Structure3dMetric::CoilPct => {
            let (h, s, c) = match cache.ss_pcts {
                CachedMetric::Present(pcts) => pcts,
                CachedMetric::Missing => return false,
                CachedMetric::Uncomputed => {
                    if let Some(pcts) = p3d.chain_secondary_structure_pcts(cid) {
                        cache.ss_pcts = CachedMetric::Present(pcts);
                        pcts
                    } else {
                        cache.ss_pcts = CachedMetric::Missing;
                        return false;
                    }
                }
            };
            let val = match metric {
                Structure3dMetric::HelixPct => h,
                Structure3dMetric::SheetPct => s,
                Structure3dMetric::CoilPct => c,
                _ => unreachable!(),
            };
            num_pred.matches_f32(val)
        }
        Structure3dMetric::HingeRmsd => {
            if chain.conf_count < 2 {
                return num_pred.matches_f32(0.0);
            }
            let rmsd = match cache.hinge_rmsd {
                CachedMetric::Present(r) => r,
                CachedMetric::Missing => return false,
                CachedMetric::Uncomputed => {
                    if let Ok(r) = p3d.chain_hinge_backbone_rmsd(cid) {
                        cache.hinge_rmsd = CachedMetric::Present(r);
                        r
                    } else {
                        cache.hinge_rmsd = CachedMetric::Missing;
                        return false;
                    }
                }
            };
            num_pred.matches_f32(rmsd)
        }
    }
}
