//! Cross-Vault `.p3d` Structure Predicate & Cached Join Evaluators (`pvault_query::dsl::eval::p3d_bridge`).

use bytes::Bytes;
use pvault_core::types::{
    ClusterId, CompiledStructure3dPredicate, P3dChainId, Residue, SeqHash64, SeqId,
    SoaStructure3dView, Structure3dColumnId, StructureSource,
};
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

/// Partition of `.p3d` predicates into hot-mmap `SoaStructure3dArena` predicates (`StructureSource`,
/// `Plddt`, `MinPlddt`, `Conformations`, `Resolution`, `HelixPct`, `SheetPct`, `CoilPct`, plus Priority-0
/// `conf_count < 2` checks for `HingeResidues` / `HingeRmsd`) and cold/arena per-chain predicates
/// (`Structure3diMotif`, `HingeResidues`, `HingeRmsd`).
struct P3dPredicateSplit<'a> {
    all_preds: &'a [&'a FieldPredicate],
    compiled_hot: Vec<CompiledStructure3dPredicate>,
    cold_ss_preds: Vec<&'a FieldPredicate>,
}

fn compile_u16_intervals(
    min_q: u16,
    max_q: u16,
    mut matches: impl FnMut(u16) -> bool,
) -> Vec<(u16, u16)> {
    let mut ivs = Vec::new();
    let mut cur_lo: Option<u16> = None;
    for q in min_q..=max_q {
        if matches(q) {
            if cur_lo.is_none() {
                cur_lo = Some(q);
            }
        } else if let Some(lo) = cur_lo.take() {
            ivs.push((lo, q - 1));
        }
    }
    if let Some(lo) = cur_lo {
        ivs.push((lo, max_q));
    }
    ivs
}

#[expect(
    clippy::too_many_lines,
    reason = "Compiles all 8 hot SoaStructure3dArena column predicates into SIMD range/LUT representations"
)]
fn compile_p3d_hot_predicate(pred: &FieldPredicate) -> CompiledStructure3dPredicate {
    match pred {
        FieldPredicate::StructureSource { sources, polarity } => {
            CompiledStructure3dPredicate::from_u8_domain(Structure3dColumnId::SourceKind, 2, |q| {
                StructureSource::from_u8(q)
                    .is_some_and(|src| polarity.apply(sources.contains(&src)))
            })
        }
        FieldPredicate::Structure3d { metric, pred: np } => match metric {
            Structure3dMetric::Plddt => CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::MeanPlddt,
                100,
                |q| np.matches_f32(f32::from(q)),
            ),
            Structure3dMetric::MinPlddt => CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::MinPlddt,
                100,
                |q| np.matches_f32(f32::from(q)),
            ),
            Structure3dMetric::HelixPct => CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::HelixPct,
                200,
                |q| np.matches_f32(f32::from(q) * 0.5),
            ),
            Structure3dMetric::SheetPct => CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::SheetPct,
                200,
                |q| np.matches_f32(f32::from(q) * 0.5),
            ),
            Structure3dMetric::CoilPct => CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::CoilPct,
                200,
                |q| np.matches_f32(f32::from(q) * 0.5),
            ),
            Structure3dMetric::Resolution => {
                if let Some((lo_a, hi_a)) = np.positive_bounds_f32(0.01, 655.35) {
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "lo_a and hi_a are bounded within [0.01, 655.35]"
                    )]
                    let min_q = ((lo_a * 100.0).floor() as i32).clamp(1, 65535) as u16;
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "lo_a and hi_a are bounded within [0.01, 655.35]"
                    )]
                    let max_q = ((hi_a * 100.0).ceil() as i32).clamp(1, 65535) as u16;
                    let mut lo = min_q;
                    while lo <= max_q && !np.matches_f32(f32::from(lo) / 100.0) {
                        if lo == u16::MAX {
                            return CompiledStructure3dPredicate::AlwaysFalse;
                        }
                        lo += 1;
                    }
                    if lo > max_q {
                        return CompiledStructure3dPredicate::AlwaysFalse;
                    }
                    let mut hi = max_q;
                    while hi > lo && !np.matches_f32(f32::from(hi) / 100.0) {
                        hi -= 1;
                    }
                    return CompiledStructure3dPredicate::ResolutionRange {
                        lo_hundredths: lo,
                        hi_hundredths: hi,
                    };
                }
                let ivs =
                    compile_u16_intervals(1, u16::MAX, |q| np.matches_f32(f32::from(q) / 100.0));
                match ivs.as_slice() {
                    [] => CompiledStructure3dPredicate::AlwaysFalse,
                    &[(lo, hi)] => CompiledStructure3dPredicate::ResolutionRange {
                        lo_hundredths: lo,
                        hi_hundredths: hi,
                    },
                    _ => CompiledStructure3dPredicate::ResolutionIntervals(ivs),
                }
            }
            Structure3dMetric::Conformations => {
                if let Some((lo_c, hi_c)) = np.positive_bounds_f32(1.0, 65535.0) {
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "lo_c and hi_c are bounded within [1.0, 65535.0]"
                    )]
                    let min_q = (lo_c.floor() as i32).clamp(1, 65535) as u16;
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "lo_c and hi_c are bounded within [1.0, 65535.0]"
                    )]
                    let max_q = (hi_c.ceil() as i32).clamp(1, 65535) as u16;
                    let mut lo = min_q;
                    while lo <= max_q && !np.matches_f32(f32::from(lo)) {
                        if lo == u16::MAX {
                            return CompiledStructure3dPredicate::AlwaysFalse;
                        }
                        lo += 1;
                    }
                    if lo > max_q {
                        return CompiledStructure3dPredicate::AlwaysFalse;
                    }
                    let mut hi = max_q;
                    while hi > lo && !np.matches_f32(f32::from(hi)) {
                        hi -= 1;
                    }
                    return CompiledStructure3dPredicate::ConfCountRange { lo, hi };
                }
                let ivs = compile_u16_intervals(1, u16::MAX, |q| np.matches_f32(f32::from(q)));
                match ivs.as_slice() {
                    [] => CompiledStructure3dPredicate::AlwaysFalse,
                    &[(lo, hi)] => CompiledStructure3dPredicate::ConfCountRange { lo, hi },
                    _ => CompiledStructure3dPredicate::ConfCountIntervals(ivs),
                }
            }
            Structure3dMetric::HingeResidues | Structure3dMetric::HingeRmsd => {
                CompiledStructure3dPredicate::AlwaysFalse
            }
        },
        _ => CompiledStructure3dPredicate::AlwaysFalse,
    }
}

impl<'a> P3dPredicateSplit<'a> {
    fn from_slice(all_preds: &'a [&'a FieldPredicate]) -> Self {
        let mut compiled_hot = Vec::with_capacity(all_preds.len() + 1);
        let mut cold_ss_preds = Vec::new();
        let mut requires_multi_conf = false;

        for &pred in all_preds {
            match pred {
                FieldPredicate::Structure3diMotif { .. } => {
                    cold_ss_preds.push(pred);
                }
                FieldPredicate::Structure3d {
                    metric: Structure3dMetric::HingeResidues | Structure3dMetric::HingeRmsd,
                    pred: np,
                } => {
                    if !np.matches_f32(0.0) {
                        requires_multi_conf = true;
                    }
                    cold_ss_preds.push(pred);
                }
                _ => {
                    compiled_hot.push(compile_p3d_hot_predicate(pred));
                }
            }
        }
        if requires_multi_conf {
            compiled_hot.push(CompiledStructure3dPredicate::ConfCountRange {
                lo: 2,
                hi: u16::MAX,
            });
        }

        Self {
            all_preds,
            compiled_hot,
            cold_ss_preds,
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
        let gallop_steps = match scope {
            P3dCandidateScope::AllAccMatches => 0,
            P3dCandidateScope::ConstrainedSubset { .. } => {
                u64::from((m / k.max(1) + 2).ilog2()) + 1
            }
        };
        let c_ondemand = k
            .saturating_mul(gallop_steps)
            .saturating_add(k.saturating_mul(RANDOM_VS_SEQ_WEIGHT * m) / a);
        let c_linear = num_chains.div_ceil(2);
        c_ondemand >= c_linear
    }

    /// Evaluates hot `SoaStructure3dArena` predicates (`compiled_hot`) without touching `ChainJoinDir`,
    /// `ConformationDir`, or cold `.p3d.pack` arenas.
    #[inline]
    fn matches_hot_and_hinge_short_circuit(
        &self,
        _p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
    ) -> bool {
        let c_idx = cid.get() as usize;
        if c_idx >= soa.num_chains() {
            return false;
        }
        self.compiled_hot
            .iter()
            .all(|cp| cp.evaluate_chain(soa, c_idx))
    }

    /// Evaluates only `cold_ss_preds` for a chain that has already passed `matches_hot_and_hinge_short_circuit`.
    #[inline]
    fn matches_cold_only(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
    ) -> bool {
        if self.cold_ss_preds.is_empty() {
            return true;
        }
        let mut cache = ChainEvalCache::default();
        self.cold_ss_preds
            .iter()
            .all(|pred| matches_p3d_chain_predicate(p3d, soa, cid, pred, &mut cache))
    }

    /// Evaluates a single `P3dChainId` against all `hot_preds` (plus Priority-0 `conf_count < 2`
    /// short-circuits for `HingeResidues` / `HingeRmsd`) and `cold_ss_preds` using a 24-byte stack-local
    /// [`ChainEvalCache`].
    #[inline]
    fn matches_single_chain(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
    ) -> bool {
        self.matches_hot_and_hinge_short_circuit(p3d, soa, cid)
            && self.matches_cold_only(p3d, soa, cid)
    }

    /// Evaluates `matched_chains` for a single sequence while preserving exact `INV-FUSION-SEMANTIC-EQUIVALENCE`
    /// ($\forall p \in \text{p3d\_preds}, \exists \text{cid} \in \text{matched\_chains}: p(\text{cid})$)
    /// with zero per-chain heap allocations (`0 B` vs `13.2 MB`).
    #[inline]
    fn matches_chain_run(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        soa: &SoaStructure3dView<'_>,
        matched_chains: &[P3dJoinEntry],
        bitset: &mut Option<ChainPassBitset>,
    ) -> bool {
        if let Some(bs) = bitset.as_mut() {
            if matched_chains
                .iter()
                .any(|e| bs.test(p3d, soa, self, e.chain_id))
            {
                return true;
            }
            if matched_chains.len() <= 1 || self.all_preds.len() <= 1 {
                return false;
            }
        } else if matched_chains.len() == 1 {
            return self.matches_single_chain(p3d, soa, matched_chains[0].chain_id);
        } else if matched_chains
            .iter()
            .any(|e| self.matches_single_chain(p3d, soa, e.chain_id))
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
                matches_p3d_chain_predicate(p3d, soa, e.chain_id, pred, &mut cache)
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
        soa: &SoaStructure3dView<'_>,
        split: &P3dPredicateSplit<'_>,
        eager_cold: bool,
    ) -> Self {
        let num_chains = soa.num_chains();
        let word_len = num_chains.div_ceil(64);
        let mut words = vec![0u64; word_len];
        let eval_cold_now = eager_cold && !split.cold_ss_preds.is_empty();
        let cold_evaluated = if split.cold_ss_preds.is_empty() || eval_cold_now {
            Vec::new()
        } else {
            vec![0u64; word_len]
        };

        if split
            .compiled_hot
            .iter()
            .any(CompiledStructure3dPredicate::is_always_false)
        {
            return Self {
                words,
                cold_evaluated: Vec::new(),
                lazy_hot: false,
            };
        }

        let eval_word = |(w_idx, slot): (usize, &mut u64)| {
            let base_cid = w_idx * 64;
            let count = num_chains.saturating_sub(base_cid).min(64);
            let mut w = soa.evaluate_chunk64(&split.compiled_hot, base_cid, count);
            if eval_cold_now && w != 0 {
                let mut rem = w;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let raw_cid = base_cid + bit;
                    if let Ok(cid_u32) = u32::try_from(raw_cid)
                        && let Some(cid) = P3dChainId::new(cid_u32)
                        && !split.matches_cold_only(p3d, soa, cid)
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
        soa: &SoaStructure3dView<'_>,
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
            split.matches_single_chain(p3d, soa, cid)
        } else {
            split.matches_cold_only(p3d, soa, cid)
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
        if self.is_coindexed_p3d() {
            return match conf_filter {
                ConformationFilter::With3dEnsemble => candidates
                    .cloned()
                    .unwrap_or_else(|| self.full_universe_bitmap()),
                ConformationFilter::Without3dEnsemble => RoaringBitmap::new(),
            };
        }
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
        let p3d_view = p3d.index_view();
        let num_chains = p3d_view.header().num_chains;
        if num_chains == 0 {
            return RoaringBitmap::new();
        }
        let soa = p3d_view.soa_3d();
        let split = P3dPredicateSplit::from_slice(p3d_preds);
        let eager_cold = matches!(scope, P3dCandidateScope::AllAccMatches)
            || scope.candidate_count(join_idx) >= 32_768;
        let mut bitset = if split.should_pre_evaluate_bitset(num_chains, join_idx, &scope) {
            Some(ChainPassBitset::from_split(p3d, &soa, &split, eager_cold))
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
                        if last_matched != Some(raw_id) && bs.test(p3d, &soa, &split, e.chain_id) {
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
                    if split.matches_chain_run(p3d, &soa, matched_chains, &mut bitset) {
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
                        && split.matches_chain_run(p3d, &soa, matched_chains, &mut bitset)
                    {
                        refined.insert(raw_id);
                    }
                }
                refined
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches between co-indexed 1:1 Identity Join Mode, cached .p3djoin, and small-vault fallback"
    )]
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
        let p3d_view = p3d.index_view();
        let num_chains = p3d_view.header().num_chains;
        if self.is_coindexed_p3d() {
            let soa = p3d_view.soa_3d();
            let split = P3dPredicateSplit::from_slice(p3d_preds);
            if let Some(base) = candidates
                && base.len() < 4_096
            {
                let mut refined = RoaringBitmap::new();
                for raw_id in base {
                    if let Some(cid) = P3dChainId::new(raw_id)
                        && split.matches_single_chain(p3d, &soa, cid)
                    {
                        refined.insert(raw_id);
                    }
                }
                return refined;
            }
            let bs = ChainPassBitset::from_split(p3d, &soa, &split, true);
            let mut matched = RoaringBitmap::new();
            for (w_idx, &w) in bs.words.iter().enumerate() {
                if w == 0 {
                    continue;
                }
                let base_cid = w_idx * 64;
                let mut rem = w;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    if let Ok(raw_id) = u32::try_from(base_cid + bit) {
                        matched.insert(raw_id);
                    }
                }
            }
            return if let Some(base) = candidates {
                base & &matched
            } else {
                matched
            };
        }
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

        let soa = p3d_view.soa_3d();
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
                split.matches_single_chain(p3d, &soa, chain_ids[0])
            } else if chain_ids
                .iter()
                .any(|&cid| split.matches_single_chain(p3d, &soa, cid))
            {
                true
            } else if p3d_preds.len() <= 1 {
                false
            } else {
                p3d_preds.iter().all(|pred| {
                    chain_ids.iter().any(|&cid| {
                        let mut cache = ChainEvalCache::default();
                        matches_p3d_chain_predicate(p3d, &soa, cid, pred, &mut cache)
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
    soa: &SoaStructure3dView<'_>,
    cid: P3dChainId,
    pred: &FieldPredicate,
    cache: &mut ChainEvalCache,
) -> bool {
    let c_idx = cid.get() as usize;
    if c_idx >= soa.num_chains() {
        return false;
    }
    match pred {
        FieldPredicate::StructureSource { sources, polarity } => {
            let Some(src) = soa.source(c_idx) else {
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
        } => matches_p3d_metric(p3d, soa, cid, *metric, num_pred, cache),
        _ => false,
    }
}

#[inline]
fn matches_p3d_metric(
    p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
    soa: &SoaStructure3dView<'_>,
    cid: P3dChainId,
    metric: Structure3dMetric,
    num_pred: &NumericPredicate<f32>,
    cache: &mut ChainEvalCache,
) -> bool {
    let c_idx = cid.get() as usize;
    match metric {
        Structure3dMetric::Conformations => num_pred.matches_f32(f32::from(soa.conf_count(c_idx))),
        Structure3dMetric::Resolution => {
            let res_h = soa.resolution_hundredths_at(c_idx);
            if res_h == 0 {
                return false;
            }
            let res_a = f32::from(res_h) / 100.0;
            num_pred.matches_f32(res_a)
        }
        Structure3dMetric::Plddt => num_pred.matches_f32(f32::from(soa.mean_plddt_q(c_idx))),
        Structure3dMetric::MinPlddt => num_pred.matches_f32(f32::from(soa.min_plddt_q(c_idx))),
        Structure3dMetric::HelixPct => {
            num_pred.matches_f32(f32::from(soa.helix_pct_q(c_idx)) * 0.5)
        }
        Structure3dMetric::SheetPct => {
            num_pred.matches_f32(f32::from(soa.sheet_pct_q(c_idx)) * 0.5)
        }
        Structure3dMetric::CoilPct => num_pred.matches_f32(f32::from(soa.coil_pct_q(c_idx)) * 0.5),
        Structure3dMetric::HingeResidues => {
            if soa.conf_count(c_idx) < 2 {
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
        Structure3dMetric::HingeRmsd => {
            if soa.conf_count(c_idx) < 2 {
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
