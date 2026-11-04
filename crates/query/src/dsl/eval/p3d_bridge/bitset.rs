//! Vectorized 3D `SoA` column predicates and `ChainPassBitset` evaluation (`pvault_query::dsl::eval::p3d_bridge::bitset`).

use pvault_core::column_stats::P3dColumnStats;
use pvault_core::types::{
    CofactorCode, CompiledStructure3dPredicate, LicenseKind, P3dChainId, SoaStructure3dView,
    Structure3dColumnId, StructureSource,
};
use pvault_storage::p3d::P3dPinnedIndexView;
use rayon::prelude::*;

use crate::dsl::ast::{FieldPredicate, NumericPredicate, PredicatePolarity, Structure3dMetric};

use super::P3dCandidateScope;

#[derive(Copy, Clone, Default)]
pub(super) enum CachedMetric<T: Copy> {
    #[default]
    Uncomputed,
    Missing,
    Present(T),
}

#[derive(Copy, Clone, Default)]
pub(super) struct ChainEvalCache {
    pub(super) hinge_residues: CachedMetric<u32>,
    pub(super) hinge_rmsd: CachedMetric<f32>,
}

/// Partition of `.p3d` predicates into hot-mmap `SoaStructure3dArena` predicates (`StructureSource`,
/// `Plddt`, `MinPlddt`, `Conformations`, `Resolution`, `HelixPct`, `SheetPct`, `CoilPct`, plus Priority-0
/// `conf_count < 2` checks for `HingeResidues` / `HingeRmsd`) and cold/arena per-chain predicates
/// (`Structure3diMotif`, `HingeResidues`, `HingeRmsd`).
pub(super) struct P3dPredicateSplit<'a> {
    pub(super) all_preds: &'a [&'a FieldPredicate],
    pub(super) compiled_hot: Vec<CompiledStructure3dPredicate>,
    pub(super) cofactor_preds: Vec<(&'a [CofactorCode], bool, PredicatePolarity)>,
    pub(super) cold_ss_preds: Vec<&'a FieldPredicate>,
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
            CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::SourceKind,
                254,
                |q| {
                    StructureSource::from_u8(q)
                        .is_some_and(|src| polarity.apply(sources.contains(&src)))
                },
            )
        }
        FieldPredicate::StructureLicense { licenses, polarity } => {
            CompiledStructure3dPredicate::from_u8_domain(
                Structure3dColumnId::LicenseKind,
                255,
                |q| {
                    LicenseKind::from_raw(q)
                        .is_some_and(|lic| polarity.apply(licenses.contains(&lic)))
                },
            )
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
    /// Partitions `all_preds` into hot `SoA`, cofactor, and cold predicates, ordering hot predicates by
    /// ascending empirical chain survival from `stats` when available (`INV-HIST-PRED-ORDER-2`).
    pub(super) fn from_slice(
        all_preds: &'a [&'a FieldPredicate],
        stats: Option<&P3dColumnStats>,
    ) -> Self {
        let mut compiled_hot = Vec::with_capacity(all_preds.len() + 1);
        let mut cofactor_preds = Vec::new();
        let mut cold_ss_preds = Vec::new();
        let mut requires_multi_conf = false;

        for &pred in all_preds {
            match pred {
                FieldPredicate::StructureCofactor {
                    cofactors,
                    wildcard_any,
                    polarity,
                } => {
                    cofactor_preds.push((cofactors.as_slice(), *wildcard_any, *polarity));
                }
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
        compiled_hot.sort_by_cached_key(|cp| cp.est_survival_permille(stats));

        Self {
            all_preds,
            compiled_hot,
            cofactor_preds,
            cold_ss_preds,
        }
    }

    /// Algorithmic cache-line cost comparison deciding whether a linear sequential pre-evaluation pass
    /// over `0..num_chains` (`C_linear`) beats on-demand galloping + random chain probes (`C_ondemand`).
    #[inline]
    pub(super) fn should_pre_evaluate_bitset(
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
            P3dCandidateScope::ConstrainedWith3d(_) => u64::from((m / k.max(1) + 2).ilog2()) + 1,
        };
        let c_ondemand = k
            .saturating_mul(gallop_steps)
            .saturating_add(k.saturating_mul(RANDOM_VS_SEQ_WEIGHT * m) / a);
        let c_linear = num_chains.div_ceil(2);
        c_ondemand >= c_linear
    }

    #[inline]
    pub(super) fn matches_hot_and_hinge_short_circuit(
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
            && self
                .cofactor_preds
                .iter()
                .all(|&(cofs, wildcard_any, pol)| {
                    let chain_cofs = soa.chain_cofactors(c_idx);
                    let matched = if wildcard_any {
                        !chain_cofs.is_empty()
                    } else {
                        cofs.iter().any(|want| chain_cofs.contains(want))
                    };
                    pol.apply(matched)
                })
    }

    #[inline]
    pub(super) fn matches_cold_only(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
    ) -> bool {
        if self.cold_ss_preds.is_empty() {
            return true;
        }
        let mut cache = ChainEvalCache::default();
        self.cold_ss_preds
            .iter()
            .all(|pred| matches_p3d_chain_predicate(p3d, p3d_view, soa, cid, pred, &mut cache))
    }

    #[inline]
    pub(super) fn matches_single_chain(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
    ) -> bool {
        self.matches_hot_and_hinge_short_circuit(p3d, soa, cid)
            && self.matches_cold_only(p3d, p3d_view, soa, cid)
    }

    #[inline]
    pub(super) fn matches_single_chain_with_memo(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        cid: P3dChainId,
        cold_memo: &mut Option<ColdChainMemo>,
    ) -> bool {
        if !self.matches_hot_and_hinge_short_circuit(p3d, soa, cid) {
            return false;
        }
        if self.cold_ss_preds.is_empty() {
            return true;
        }
        if let Some(memo) = cold_memo.as_mut() {
            memo.test_or_eval(p3d, p3d_view, soa, self, cid)
        } else {
            self.matches_cold_only(p3d, p3d_view, soa, cid)
        }
    }

    /// Evaluates `matched_chains` for a single sequence while enforcing coupled per-chain existential
    /// semantics (`INV-P3D-JOIN-COUPLED`: $\exists \text{cid} \in \text{matched\_chains}, \forall p \in \text{p3d\_preds}: p(\text{cid})$)
    /// with zero per-chain heap allocations.
    #[inline]
    pub(super) fn matches_chain_ids<I>(
        &self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        matched_chains: I,
        bitset: &mut Option<ChainPassBitset>,
        cold_memo: &mut Option<ColdChainMemo>,
    ) -> bool
    where
        I: IntoIterator<Item = P3dChainId>,
    {
        if let Some(bs) = bitset.as_mut() {
            matched_chains
                .into_iter()
                .any(|cid| bs.test(p3d, p3d_view, soa, self, cid))
        } else {
            matched_chains
                .into_iter()
                .any(|cid| self.matches_single_chain_with_memo(p3d, p3d_view, soa, cid, cold_memo))
        }
    }
}

/// 2 KiB L1-resident direct-mapped memoization cache (`256` slots) for cold secondary-structure /
/// conformational hinge predicates on selective 1D+3D joins (`INV-P3D-JOIN-STACK-COLD-MEMO-15`).
///
/// Each slot packs `((u64::from(cid.get()) + 1) << 1) | u64::from(matched)`. A value of `0` denotes
/// an empty slot. Probed strictly after a chain passes `matches_hot_and_hinge_short_circuit`.
pub(super) struct ColdChainMemo {
    slots: [u64; 256],
}

impl ColdChainMemo {
    #[inline]
    pub(super) const fn new() -> Self {
        Self { slots: [0u64; 256] }
    }

    #[inline]
    pub(super) fn test_or_eval(
        &mut self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        split: &P3dPredicateSplit<'_>,
        cid: P3dChainId,
    ) -> bool {
        let raw = cid.get();
        let slot_idx = (raw as usize) & 255;
        let tag = (u64::from(raw) + 1) << 1;
        let cur = self.slots[slot_idx];
        if (cur & !1u64) == tag {
            return (cur & 1u64) != 0;
        }
        let matched = split.matches_cold_only(p3d, p3d_view, soa, cid);
        self.slots[slot_idx] = tag | u64::from(matched);
        matched
    }
}

const MAX_RETAINED_CHAIN_BITSET_WORDS: usize = 16_384;

std::thread_local! {
    static TLS_CHAIN_BITSET_WORDS: std::cell::RefCell<[Option<Vec<u64>>; 2]> =
        const { std::cell::RefCell::new([None, None]) };
}

#[inline]
fn acquire_tls_bitset_words(word_len: usize, fill: u64) -> Vec<u64> {
    let mut words = TLS_CHAIN_BITSET_WORDS
        .with(|cell| {
            let mut slots = cell.borrow_mut();
            slots[0].take().or_else(|| slots[1].take())
        })
        .unwrap_or_else(|| Vec::with_capacity(word_len));
    words.clear();
    words.resize(word_len, fill);
    words
}

#[inline]
fn release_tls_bitset_words(mut words: Vec<u64>) {
    if words.capacity() == 0 {
        return;
    }
    words.clear();
    if words.capacity() > MAX_RETAINED_CHAIN_BITSET_WORDS {
        words.shrink_to(MAX_RETAINED_CHAIN_BITSET_WORDS);
    }
    TLS_CHAIN_BITSET_WORDS.with(|cell| {
        let mut slots = cell.borrow_mut();
        if slots[0].is_none() {
            slots[0] = Some(words);
        } else if slots[1].is_none() {
            slots[1] = Some(words);
        }
    });
}

/// L1/L2-resident dense bitset (`68.8 KiB` for `550,122` chains, plus an optional `68.8 KiB`
/// `cold_evaluated` memoization bitset when `cold_ss_preds` is non-empty and deferred)
/// recording which `P3dChainId`s satisfy all `.p3d` predicates (`hot_preds` + `cold_ss_preds`)
/// simultaneously (`INV-OPT-P3D-BITSET-UNIFIED`).
pub(super) struct ChainPassBitset {
    pub(super) words: Vec<u64>,
    cold_evaluated: Vec<u64>,
}

impl Drop for ChainPassBitset {
    #[inline]
    fn drop(&mut self) {
        release_tls_bitset_words(std::mem::take(&mut self.words));
        release_tls_bitset_words(std::mem::take(&mut self.cold_evaluated));
    }
}

enum CofactorWordMask {
    Unconstrained,
    Empty,
    Active(Vec<u64>),
}

impl ChainPassBitset {
    fn build_cofactor_word_mask(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        split: &P3dPredicateSplit<'_>,
        num_chains: usize,
        word_len: usize,
    ) -> CofactorWordMask {
        if split.cofactor_preds.is_empty() {
            return CofactorWordMask::Unconstrained;
        }
        let mut mask = vec![u64::MAX; word_len];
        for &(cofs, wildcard_any, pol) in &split.cofactor_preds {
            let union_bm = if wildcard_any {
                p3d.any_cofactor_bitmap()
            } else {
                let mut bm = roaring::RoaringBitmap::new();
                for &want in cofs {
                    if let Some(sub_bm) = p3d.cofactor_bitmap(want) {
                        bm |= sub_bm;
                    }
                }
                bm
            };
            match pol {
                PredicatePolarity::Positive => {
                    if union_bm.is_empty() {
                        return CofactorWordMask::Empty;
                    }
                    let mut pos_words = vec![0u64; word_len];
                    for cid in union_bm {
                        let idx = cid as usize;
                        if idx < num_chains {
                            pos_words[idx >> 6] |= 1u64 << (idx & 63);
                        }
                    }
                    for (m, &p) in mask.iter_mut().zip(pos_words.iter()) {
                        *m &= p;
                    }
                }
                PredicatePolarity::Negated => {
                    for cid in union_bm {
                        let idx = cid as usize;
                        if idx < num_chains {
                            mask[idx >> 6] &= !(1u64 << (idx & 63));
                        }
                    }
                }
            }
        }
        CofactorWordMask::Active(mask)
    }

    fn intersect_3di_syncmer_word_mask(
        p3d_view: &P3dPinnedIndexView<'_>,
        split: &P3dPredicateSplit<'_>,
        num_chains: usize,
        word_len: usize,
        base_mask: CofactorWordMask,
    ) -> CofactorWordMask {
        if matches!(base_mask, CofactorWordMask::Empty) || split.cold_ss_preds.is_empty() {
            return base_mask;
        }
        let Some(syncmer_idx) = p3d_view.syncmer_3di_index() else {
            return base_mask;
        };
        Self::intersect_3di_syncmer_index_word_mask(
            syncmer_idx,
            split,
            num_chains,
            word_len,
            base_mask,
        )
    }

    fn intersect_3di_syncmer_index_word_mask(
        syncmer_idx: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
        split: &P3dPredicateSplit<'_>,
        num_chains: usize,
        word_len: usize,
        base_mask: CofactorWordMask,
    ) -> CofactorWordMask {
        let mut active_mask = match base_mask {
            CofactorWordMask::Empty => return CofactorWordMask::Empty,
            CofactorWordMask::Unconstrained => None,
            CofactorWordMask::Active(m) => Some(m),
        };
        let mut anchor_words = Vec::new();
        for &pred in &split.cold_ss_preds {
            if let FieldPredicate::Structure3diMotif {
                pattern,
                polarity: PredicatePolarity::Positive,
                ..
            } = pred
            {
                let anchors = pattern.strict_syncmer_anchors();
                if anchors.is_empty() {
                    continue;
                }
                for &anchor in anchors {
                    let words = syncmer_idx.bucket_words(anchor);
                    if words.is_empty() {
                        return CofactorWordMask::Empty;
                    }
                    if anchor_words.is_empty() {
                        anchor_words.resize(word_len, 0u64);
                    } else {
                        anchor_words.fill(0u64);
                    }
                    let mut pos = 0usize;
                    while let Some((shard_u16, count, payload_pos)) =
                        pvault_storage::syncmer_index::decode_syncmer_run_header(words, pos)
                    {
                        let shard_id = shard_u16 as usize;
                        let next_pos = payload_pos.saturating_add(count);
                        if next_pos > words.len() {
                            break;
                        }
                        let shard_base =
                            shard_id.saturating_mul(pvault_core::types::SYNCMER_SHARD_CLUSTERS);
                        for &local_id in &words[payload_pos..next_pos] {
                            let chain_idx = shard_base + (local_id as usize);
                            if chain_idx < num_chains {
                                anchor_words[chain_idx >> 6] |= 1u64 << (chain_idx & 63);
                            }
                        }
                        pos = next_pos;
                    }
                    if let Some(mask) = &mut active_mask {
                        let mut any_non_zero = false;
                        for (m, &a) in mask.iter_mut().zip(anchor_words.iter()) {
                            *m &= a;
                            any_non_zero |= *m != 0;
                        }
                        if !any_non_zero {
                            return CofactorWordMask::Empty;
                        }
                    } else {
                        if anchor_words.iter().all(|&w| w == 0) {
                            return CofactorWordMask::Empty;
                        }
                        active_mask = Some(core::mem::take(&mut anchor_words));
                    }
                }
            }
        }
        match active_mask {
            Some(mask) => CofactorWordMask::Active(mask),
            None => CofactorWordMask::Unconstrained,
        }
    }

    pub(super) fn from_split(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
        soa: &SoaStructure3dView<'_>,
        split: &P3dPredicateSplit<'_>,
        eager_cold: bool,
    ) -> Self {
        let num_chains = soa.num_chains();
        let word_len = num_chains.div_ceil(64);
        let mut words = acquire_tls_bitset_words(word_len, 0);

        if split
            .compiled_hot
            .iter()
            .any(CompiledStructure3dPredicate::is_always_false)
        {
            return Self {
                words,
                cold_evaluated: Vec::new(),
            };
        }

        let base_mask = Self::build_cofactor_word_mask(p3d, split, num_chains, word_len);
        let cofactor_mask = match Self::intersect_3di_syncmer_word_mask(
            p3d_view, split, num_chains, word_len, base_mask,
        ) {
            CofactorWordMask::Empty => {
                return Self {
                    words,
                    cold_evaluated: Vec::new(),
                };
            }
            CofactorWordMask::Unconstrained => None,
            CofactorWordMask::Active(mask) => Some(mask),
        };

        let eval_cold_now = eager_cold && !split.cold_ss_preds.is_empty();
        let cold_evaluated = if split.cold_ss_preds.is_empty() || eval_cold_now {
            Vec::new()
        } else {
            acquire_tls_bitset_words(word_len, 0)
        };

        let eval_word = |(w_idx, slot): (usize, &mut u64)| {
            let cof_w = cofactor_mask
                .as_ref()
                .map_or(u64::MAX, |m| m.get(w_idx).copied().unwrap_or(0));
            if cof_w == 0 {
                *slot = 0;
                return;
            }
            let base_cid = w_idx * 64;
            let count = num_chains.saturating_sub(base_cid).min(64);
            let mut w = cof_w & soa.evaluate_chunk64(&split.compiled_hot, base_cid, count);
            if eval_cold_now && w != 0 {
                let mut rem = w;
                while rem != 0 {
                    let bit = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let raw_cid = base_cid + bit;
                    if let Ok(cid_u32) = u32::try_from(raw_cid)
                        && let Some(cid) = P3dChainId::new(cid_u32)
                        && !split.matches_cold_only(p3d, p3d_view, soa, cid)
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
        }
    }

    /// Returns `true` iff every bit in `words` is already fully evaluated (no deferred on-demand
    /// `cold_evaluated` state).
    #[inline]
    pub(super) const fn is_fully_pre_evaluated(&self) -> bool {
        self.cold_evaluated.is_empty()
    }

    /// Lock-free immutable bit test for a `ChainPassBitset` satisfying [`Self::is_fully_pre_evaluated`].
    #[inline]
    pub(super) fn test_pre_evaluated(&self, cid: P3dChainId) -> bool {
        let idx = cid.get() as usize;
        let word_idx = idx >> 6;
        let bit_mask = 1u64 << (idx & 63);
        self.words
            .get(word_idx)
            .is_some_and(|&w| (w & bit_mask) != 0)
    }

    #[inline]
    pub(super) fn test(
        &mut self,
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        p3d_view: &P3dPinnedIndexView<'_>,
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
        if split.matches_cold_only(p3d, p3d_view, soa, cid) {
            true
        } else {
            self.words[word_idx] &= !bit_mask;
            false
        }
    }

    /// Materializes `self` into a `RoaringBitmap` by slicing `self.words` into 1,024-word
    /// (`65,536`-bit) 16-bit Roaring container blocks, trimming zero margins `[dirty_min..=dirty_max]`,
    /// converting each non-zero block via `RoaringBitmap::from_lsb0_bytes`, and merging disjoint
    /// container fragments via `roaring::MultiOps::symmetric_difference` (`INV-ROARING-BITSET-CONTAINER-BRIDGE-1`).
    pub(super) fn into_roaring_bitmap(mut self, num_chains: usize) -> roaring::RoaringBitmap {
        use roaring::{MultiOps, RoaringBitmap};

        let word_len = num_chains.div_ceil(64).min(self.words.len());
        if word_len == 0 {
            return RoaringBitmap::new();
        }
        let rem_bits = num_chains & 63;
        if rem_bits != 0
            && let Some(tail) = self.words.get_mut(num_chains >> 6)
        {
            *tail &= (1u64 << rem_bits) - 1;
        }
        let active_words = &self.words[..word_len];
        let mut fragments = Vec::with_capacity(active_words.len().div_ceil(1024));
        for (block_idx, block) in active_words.chunks(1024).enumerate() {
            let Some(min_w) = block.iter().position(|&w| w != 0) else {
                continue;
            };
            let max_w = block.iter().rposition(|&w| w != 0).unwrap_or(min_w);
            let Ok(base_seq) = u32::try_from((block_idx << 16) + (min_w * 64)) else {
                break;
            };
            let bytes: &[u8] = bytemuck::cast_slice(&block[min_w..=max_w]);
            let bm = RoaringBitmap::from_lsb0_bytes(base_seq, bytes);
            if !bm.is_empty() {
                fragments.push(bm);
            }
        }
        match fragments.len() {
            0 => RoaringBitmap::new(),
            1 => fragments.pop().unwrap_or_default(),
            _ => fragments.symmetric_difference(),
        }
    }
}

#[inline]
pub(super) fn matches_p3d_chain_predicate(
    p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
    p3d_view: &P3dPinnedIndexView<'_>,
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
        FieldPredicate::StructureLicense { licenses, polarity } => {
            let Some(lic) = soa.license_kind(c_idx) else {
                return false;
            };
            polarity.apply(licenses.contains(&lic))
        }
        FieldPredicate::StructureCofactor {
            cofactors,
            wildcard_any,
            polarity,
        } => {
            let chain_cofs = soa.chain_cofactors(c_idx);
            let matched = if *wildcard_any {
                !chain_cofs.is_empty()
            } else {
                cofactors.iter().any(|want| chain_cofs.contains(want))
            };
            polarity.apply(matched)
        }
        FieldPredicate::Structure3diMotif {
            pattern, polarity, ..
        } => {
            let Ok((packed_3di, len)) = p3d_view.chain_3di_packed(cid) else {
                return false;
            };
            polarity.apply(pattern.is_match_packed_3di(packed_3di, len))
        }
        FieldPredicate::Structure3d {
            metric,
            pred: num_pred,
        } => matches_p3d_metric(p3d, p3d_view, soa, cid, *metric, num_pred, cache),
        _ => false,
    }
}

#[inline]
fn matches_p3d_metric(
    p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
    p3d_view: &P3dPinnedIndexView<'_>,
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
                    if let Ok(c) = p3d.chain_active_hinge_residues_with_view(p3d_view, cid) {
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
                    if let Ok(r) = p3d.chain_hinge_backbone_rmsd_with_view(p3d_view, cid) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_pass_bitset_into_roaring_bitmap_multi_container_and_tail_mask() {
        let num_chains = 135_019usize;
        let word_len = num_chains.div_ceil(64);
        let mut words = vec![0u64; word_len];
        let mut expected = roaring::RoaringBitmap::new();

        for id in [
            0u32, 1, 63, 64, 1_024, 65_535, 65_536, 65_537, 90_000, 131_071, 131_072, 135_018,
        ] {
            let w_idx = (id as usize) >> 6;
            let bit = (id as usize) & 63;
            words[w_idx] |= 1u64 << bit;
            expected.insert(id);
        }
        // Set out-of-bounds trailing bits in the final word to verify masking at `num_chains`.
        words[word_len - 1] |= u64::MAX << (num_chains & 63);

        let bs = ChainPassBitset {
            words,
            cold_evaluated: Vec::new(),
        };
        let actual = bs.into_roaring_bitmap(num_chains);
        assert_eq!(actual, expected);
    }

    #[test]
    fn prosite_3di_strict_syncmer_anchor_extraction_and_word_mask_pruning() {
        use pvault_core::search::extract_open_syncmers_3di;
        use pvault_core::types::State3Di;
        use pvault_storage::spool::SectionPayload;
        use pvault_storage::syncmer_index::{SyncmerIndexSink, SyncmerIndexView};

        let pat = crate::prosite::PrositePattern::compile_3di("A-B-C-D-E-F-G-H-I-J-K-L-M-N")
            .expect("valid 14-state 3Di motif");
        assert!(
            !pat.strict_syncmer_anchors().is_empty(),
            "14-state literal 3Di motif must emit >= 1 strict 3Di Open Syncmer anchor"
        );

        let chain0: Vec<State3Di> = b"AAAAAAAAAAAAAAAAAAAA"
            .iter()
            .filter_map(|&b| State3Di::from_u8(b - b'A'))
            .collect();
        let chain1: Vec<State3Di> = b"TTTABCDEFGHIJKLMNTTT"
            .iter()
            .filter_map(|&b| State3Di::from_u8(b - b'A'))
            .collect();
        let chain2: Vec<State3Di> = b"TTTTTTTTTTTTTTTTTTTT"
            .iter()
            .filter_map(|&b| State3Di::from_u8(b - b'A'))
            .collect();
        assert!(pat.is_match_3di(&chain1));

        let mut sink = SyncmerIndexSink::new();
        let mut buckets = Vec::new();
        for (idx, seq) in [&chain0, &chain1, &chain2].into_iter().enumerate() {
            extract_open_syncmers_3di(seq, &mut buckets);
            sink.append_cluster(
                u32::try_from(idx).expect("fits"),
                u16::try_from(seq.len()).expect("fits"),
                &buckets,
                None,
            )
            .expect("append_cluster");
        }
        sink.finalize_section(None).expect("finalize_section");
        let SectionPayload::Slice(raw_bytes) = sink.as_payload() else {
            panic!("Expected in-memory SyncmerIndex payload");
        };
        let syncmer_view = SyncmerIndexView::parse_and_validate(raw_bytes, 3)
            .expect("valid SyncmerIndex")
            .expect("non-empty SyncmerIndex");

        let pred = FieldPredicate::Structure3diMotif {
            raw: "A-B-C-D-E-F-G-H-I-J-K-L-M-N".to_string(),
            pattern: Box::new(pat),
            polarity: PredicatePolarity::Positive,
        };
        let preds = [&pred];
        let split = P3dPredicateSplit::from_slice(&preds, None);
        let mask = ChainPassBitset::intersect_3di_syncmer_index_word_mask(
            syncmer_view,
            &split,
            3,
            1,
            CofactorWordMask::Unconstrained,
        );
        match mask {
            CofactorWordMask::Active(words) => {
                assert_eq!(words, vec![1u64 << 1]);
            }
            _ => panic!("Expected Active word mask selecting only chain 1"),
        }
    }
}
