//! Count-Before-Collect Adjacent-Bin-Widened Streaming Top-$K$ `Exact` Tie-Band Sort
//! (`pvault_query::dsl::eval::sort::exact_tie_band`, `INV-DSL-FLOAT-PRECISION-1`).
//!
//! Guarantees exact `f32` pagination monotonicity (`page(0, k) ++ page(k, k) == page(0, 2k)`) and
//! 1:1 agreement with `ExactResidueDecode` DTOs across single-vault, federated, and `FROM structures`
//! continuous-float sorts (`Gravy`, `Pi`, `Charge`, `AliphaticIndex`, `SeqEntropy`, `A280`,
//! `AromaticPct`, `Fcr`), while bounding peak memory to $O(K \le \text{MAX\_SORT\_WINDOW})$
//! (`< 2 MiB`) and enforcing `QueryBudgetScope` BEFORE allocating tie-band buffers or decoding `.pvpack`.

use bytes::Bytes;
use pvault_core::biophysics::{AaComposition, SoaBiophysView};
use pvault_core::types::{ClusterId, Residue, SeqId};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use super::multi_key::{
    MultiKeyCursors, MultiKeyEvalEnv, MultiKeyTopKSelector, MultiSortCandidate,
};
use super::p3d_sort::{P3dSortContext, PrecomputedHingeRmsdTable};
use super::planar_u8::{OverflowSortSpec, biased_charge_x10, exact_residue_pct_bp};
use super::seq_len_mw::resolve_mw_sound_interval_for_seq;
use super::{RankedMultiKeySeqId, SortDirection, SortIndexCtx};
use crate::dsl::ast::{
    FilterExpr, FilterFloatPrecision, FilterPageRequest, FilterSortChain, FilterSortOrder,
    MAX_SORT_CHAIN_KEYS, MAX_SORT_WINDOW,
};
use crate::dsl::eval::context::{DslEval, DslVaultEnv};
use crate::dsl::eval::fused::motif_eval::enforce_exact_scan_candidate_budget;
use crate::reader::CentroidProfile;

/// Order-preserving total-order `f32 -> u32` bijection (canonicalizing `-0.0` to `+0.0`).
#[inline]
#[must_use]
pub(crate) const fn f32_to_sortable_u32(v: f32, desc: bool) -> u32 {
    let canon = if v == 0.0 { 0.0_f32 } else { v };
    let bits = canon.to_bits();
    let ordered = if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    };
    if desc { !ordered } else { ordered }
}

/// Computes widened rank bounds `[lo_rank ..= hi_rank]` at continuous-float key `key` satisfying
/// the strict separation lemma ($\text{rank}(x) < \text{lo\_rank}(r) \implies \text{Exact}(x) < \text{Exact}(y)$
/// for all $\text{rank}(y) \ge r$), including across the sign-preserving `0.0` seam (`INV-DSL-FLOAT-PRECISION-1`).
#[inline]
#[must_use]
pub(crate) const fn exact_tie_band_rank_bounds(
    key: FilterSortOrder,
    min_r: u32,
    max_r: u32,
) -> (u32, u32) {
    let stride: u32 = match key {
        FilterSortOrder::PiAsc
        | FilterSortOrder::PiDesc
        | FilterSortOrder::AliphaticIndexAsc
        | FilterSortOrder::AliphaticIndexDesc
        | FilterSortOrder::SeqEntropyAsc
        | FilterSortOrder::SeqEntropyDesc
        | FilterSortOrder::AromaticPctAsc
        | FilterSortOrder::AromaticPctDesc
        | FilterSortOrder::FcrAsc
        | FilterSortOrder::FcrDesc => 1,
        FilterSortOrder::GravyAsc
        | FilterSortOrder::GravyDesc
        | FilterSortOrder::A280Asc
        | FilterSortOrder::A280Desc => 2,
        FilterSortOrder::ChargeAsc | FilterSortOrder::ChargeDesc => 10,
        // Includes `MwAsc`/`MwDesc`, which encode exact per-row Dalton uncertainty directly in
        // `[row_lo, row_hi]` (`f32_to_sortable_u32` order-statistic bounds), requiring 0 stride.
        _ => 0,
    };
    (min_r.saturating_sub(stride), max_r.saturating_add(stride))
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExactMultiSortKey {
    keys: [u32; MAX_SORT_CHAIN_KEYS],
    vault_rank: u32,
    raw_seq_id: u32,
}

impl ExactMultiSortKey {
    const MAX: Self = Self {
        keys: [u32::MAX; MAX_SORT_CHAIN_KEYS],
        vault_rank: u32::MAX,
        raw_seq_id: u32::MAX,
    };
}

/// Streaming bounded Top-$K$ selector for compact 24-byte [`ExactMultiSortKey`] values
/// (`<= MAX_SORT_WINDOW` winners, `< 2 MiB` peak RAM regardless of tie-band cardinality).
struct ExactTopKSelector {
    k: usize,
    cap: usize,
    threshold: ExactMultiSortKey,
    buf: Vec<ExactMultiSortKey>,
}

impl ExactTopKSelector {
    fn with_capacity(k: usize) -> Self {
        let cap = k.saturating_add(k.min(16_384)).max(256);
        Self {
            k,
            cap,
            threshold: ExactMultiSortKey::MAX,
            buf: Vec::with_capacity(cap.min(4_096)),
        }
    }

    #[inline]
    fn push(&mut self, item: ExactMultiSortKey) {
        if self.k == 0 || item >= self.threshold {
            return;
        }
        self.buf.push(item);
        if self.buf.len() >= self.cap {
            self.compact();
        }
    }

    fn compact(&mut self) {
        if self.buf.len() <= self.k {
            return;
        }
        self.buf.select_nth_unstable(self.k - 1);
        self.threshold = self.buf[self.k - 1];
        self.buf.truncate(self.k);
    }

    fn into_sorted(mut self) -> Vec<ExactMultiSortKey> {
        if self.buf.len() > self.k {
            self.compact();
        }
        self.buf.sort_unstable();
        self.buf
    }
}

#[derive(Copy, Clone, Debug)]
struct TieBandWindow {
    prefix_exact_len: usize,
    min_ranks: [u32; MAX_SORT_CHAIN_KEYS],
    max_ranks: [u32; MAX_SORT_CHAIN_KEYS],
    lo_rank: u32,
    hi_rank: u32,
}

#[derive(Copy, Clone, Debug, Default)]
struct VaultBandCounts {
    strictly_before: u64,
    band_total: u64,
    band_delta: u64,
}

/// Evaluates canonical display-rounded `BiophysicsSummaryDto` scalar for any continuous-float sort key.
#[inline]
fn eval_exact_continuous_float_key(comp: &AaComposition, key: FilterSortOrder) -> Option<u32> {
    let (val, desc) = match key {
        FilterSortOrder::GravyAsc => ((comp.gravy() * 1000.0).round() / 1000.0, false),
        FilterSortOrder::GravyDesc => ((comp.gravy() * 1000.0).round() / 1000.0, true),
        FilterSortOrder::PiAsc => ((comp.isoelectric_point() * 100.0).round() / 100.0, false),
        FilterSortOrder::PiDesc => ((comp.isoelectric_point() * 100.0).round() / 100.0, true),
        FilterSortOrder::ChargeAsc => ((comp.net_charge_ph74() * 100.0).round() / 100.0, false),
        FilterSortOrder::ChargeDesc => ((comp.net_charge_ph74() * 100.0).round() / 100.0, true),
        FilterSortOrder::AliphaticIndexAsc => {
            ((comp.aliphatic_index() * 100.0).round() / 100.0, false)
        }
        FilterSortOrder::AliphaticIndexDesc => {
            ((comp.aliphatic_index() * 100.0).round() / 100.0, true)
        }
        FilterSortOrder::SeqEntropyAsc => (
            (comp.shannon_entropy_bits() * 1000.0).round() / 1000.0,
            false,
        ),
        FilterSortOrder::SeqEntropyDesc => (
            (comp.shannon_entropy_bits() * 1000.0).round() / 1000.0,
            true,
        ),
        FilterSortOrder::A280Asc => ((comp.uv280_extinction() * 1000.0).round() / 1000.0, false),
        FilterSortOrder::A280Desc => ((comp.uv280_extinction() * 1000.0).round() / 1000.0, true),
        FilterSortOrder::AromaticPctAsc => ((comp.aromatic_pct() * 100.0).round() / 100.0, false),
        FilterSortOrder::AromaticPctDesc => ((comp.aromatic_pct() * 100.0).round() / 100.0, true),
        FilterSortOrder::FcrAsc => (
            (comp.fraction_charged_residues() * 1000.0).round() / 1000.0,
            false,
        ),
        FilterSortOrder::FcrDesc => (
            (comp.fraction_charged_residues() * 1000.0).round() / 1000.0,
            true,
        ),
        FilterSortOrder::MwAsc => ((comp.molecular_weight_da() * 100.0).round() / 100.0, false),
        FilterSortOrder::MwDesc => ((comp.molecular_weight_da() * 100.0).round() / 100.0, true),
        _ => return None,
    };
    Some(f32_to_sortable_u32(val, desc))
}

/// Returns the inclusive unified rank interval `(row_lo, row_hi)` for continuous-float key `key` on `raw_id`.
///
/// For normal rows and `PVOVF1` vaults, returns a point interval `(r, r)`. For legacy pre-`PVOVF1`
/// vaults (`soa.overflow().is_none()`) hitting a saturation sentinel on `A280` or `Charge`, returns
/// the full unbounded sentinel interval `[sent_lo ..= sent_hi]` (`INV-DSL-FLOAT-PRECISION-1`).
#[inline]
fn eval_continuous_key_rank_interval(
    env: &MultiKeyEvalEnv<'_>,
    key: FilterSortOrder,
    raw_id: u32,
    cursors: &mut MultiKeyCursors,
    key_idx: usize,
) -> (u32, u32) {
    if matches!(key, FilterSortOrder::MwAsc | FilterSortOrder::MwDesc) {
        let (mw_lo, mw_hi) = resolve_mw_sound_interval_for_seq(
            env.ctx.view,
            env.ctx.stride_first_seq,
            env.soa.as_ref(),
            raw_id,
            &mut cursors.cluster[key_idx],
        );
        return if key == FilterSortOrder::MwDesc {
            (
                f32_to_sortable_u32(mw_hi, true),
                f32_to_sortable_u32(mw_lo, true),
            )
        } else {
            (
                f32_to_sortable_u32(mw_lo, false),
                f32_to_sortable_u32(mw_hi, false),
            )
        };
    }
    let Some(ref soa) = env.soa else {
        return (0, u32::MAX);
    };
    if soa.overflow().is_none()
        && let Some((spec, dir)) = OverflowSortSpec::from_filter_sort_order(key)
        && let Some(raw_u8) = spec.raw_u8_at(soa, raw_id as usize)
        && spec.is_raw_u8_sentinel(raw_u8)
    {
        return legacy_sentinel_rank_interval(spec, dir, raw_u8);
    }
    let (r, _) = env.eval_key_rank(
        key,
        raw_id,
        &mut cursors.cluster[key_idx],
        Some(&mut cursors.join[key_idx]),
    );
    (r, r)
}

#[inline]
const fn legacy_sentinel_rank_interval(
    spec: OverflowSortSpec,
    dir: SortDirection,
    raw_u8: u8,
) -> (u32, u32) {
    match (spec, dir) {
        (OverflowSortSpec::A280, SortDirection::Asc) => (509, u16::MAX as u32),
        (OverflowSortSpec::A280, SortDirection::Desc) => (0, (!509u16) as u32),
        (OverflowSortSpec::Charge, SortDirection::Asc) => {
            if raw_u8 <= 1 {
                (0, biased_charge_x10(-633))
            } else {
                (biased_charge_x10(633), u32::MAX)
            }
        }
        (OverflowSortSpec::Charge, SortDirection::Desc) => {
            if raw_u8 == u8::MAX {
                (0, !biased_charge_x10(633))
            } else {
                (!biased_charge_x10(-633), u32::MAX)
            }
        }
        _ => (0, u32::MAX),
    }
}

struct ExactPrefixEvalState {
    cursors: MultiKeyCursors,
    decode_cache: Option<(ClusterId, CentroidProfile, Bytes)>,
    seq_scratch: Vec<Residue>,
}

impl ExactPrefixEvalState {
    fn with_scratch_capacity(cap: usize) -> Self {
        Self {
            cursors: MultiKeyCursors::new(),
            decode_cache: None,
            seq_scratch: Vec::with_capacity(cap),
        }
    }
}

#[inline]
fn eval_exact_prefix_ranks<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'_, S, E>,
    env: &MultiKeyEvalEnv<'_>,
    keys: &[FilterSortOrder],
    prefix_exact_len: usize,
    raw_id: u32,
    state: &mut ExactPrefixEvalState,
) -> [u32; MAX_SORT_CHAIN_KEYS] {
    let mut ranks = [0u32; MAX_SORT_CHAIN_KEYS];
    for (i, &key) in keys[..prefix_exact_len].iter().enumerate() {
        let (r, hit_sent) = env.eval_key_rank(
            key,
            raw_id,
            &mut state.cursors.cluster[i],
            Some(&mut state.cursors.join[i]),
        );
        ranks[i] = if hit_sent {
            if let Some((spec, dir)) = OverflowSortSpec::from_filter_sort_order(key) {
                eval.decode_exact_unified_rank_for_spec(
                    raw_id,
                    spec,
                    dir,
                    &mut state.decode_cache,
                    &mut state.seq_scratch,
                )
            } else {
                r
            }
        } else {
            r
        };
    }
    ranks
}

fn build_multi_key_env<'a, S: VaultStorage + 'a, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'a, S, E>,
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    key_limit: usize,
    filter_expr: Option<&'a FilterExpr>,
    p3d_ctx: Option<P3dSortContext<'a>>,
) -> MultiKeyEvalEnv<'a> {
    let (stride_first_seq, superblocks) =
        eval.resolve_cluster_sort_chain_aux(view, bitmap, bitmap.len(), chain);
    let ctx = SortIndexCtx {
        view,
        meta_idx: eval.reader().metadata(),
        stride_first_seq,
        superblocks,
        filter_expr,
        p3d: p3d_ctx,
        float_precision: FilterFloatPrecision::Exact,
    };
    let keys = chain.as_slice();
    let needs_hinge = keys[..key_limit].iter().any(|k| k.is_hinge_rmsd_sort());
    let hinge_table = match (needs_hinge, p3d_ctx) {
        (true, Some(pc)) => PrecomputedHingeRmsdTable::build_for_bitmap(pc, bitmap),
        _ => PrecomputedHingeRmsdTable::EMPTY,
    };
    MultiKeyEvalEnv {
        ctx,
        soa: view.soa_biophys(),
        hinge_table,
    }
}

struct StepAVaultRankWindow {
    lo: Vec<RankedMultiKeySeqId>,
    hi: Option<Vec<RankedMultiKeySeqId>>,
}

fn step_a_collect_vault_rank_window<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'_, S, E>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    prefix_exact_len: usize,
    k: usize,
    filter_expr: Option<&FilterExpr>,
) -> StepAVaultRankWindow {
    if k == 0 || bitmap.is_empty() {
        return StepAVaultRankWindow {
            lo: Vec::new(),
            hi: None,
        };
    }
    let reader = eval.reader();
    let view = reader.index_view();
    let seq_lens_len = view.seq_lens().len();
    let keys = chain.as_slice();
    let key_j = keys[prefix_exact_len];
    let p3d_opt = keys[..=prefix_exact_len]
        .iter()
        .any(|k| k.is_p3d_sort())
        .then(|| eval.structure_vault())
        .flatten();
    let p3d_view_opt = p3d_opt.map(|p| p.index_view());
    let p3d_ctx = build_exact_p3d_sort_ctx(
        eval,
        p3d_opt.map(std::sync::Arc::as_ref),
        p3d_view_opt.as_ref(),
    );
    let env = build_multi_key_env(
        eval,
        &view,
        bitmap,
        chain,
        prefix_exact_len + 1,
        filter_expr,
        p3d_ctx,
    );
    let has_interval_ranks = matches!(key_j, FilterSortOrder::MwAsc | FilterSortOrder::MwDesc)
        || (env.soa.as_ref().is_some_and(|s| s.overflow().is_none())
            && OverflowSortSpec::from_filter_sort_order(key_j).is_some());
    let mut sel_lo = MultiKeyTopKSelector::with_capacity(k, false, 0);
    let mut sel_hi = has_interval_ranks.then(|| MultiKeyTopKSelector::with_capacity(k, false, 0));
    let mut state = ExactPrefixEvalState::with_scratch_capacity(0);

    for raw_id in bitmap {
        if (raw_id as usize) >= seq_lens_len {
            break;
        }
        let mut ranks =
            eval_exact_prefix_ranks(eval, &env, keys, prefix_exact_len, raw_id, &mut state);
        let skip_lo = prefix_exact_len > 0 && ranks[0] > sel_lo.threshold().ranks[0];
        let skip_hi = sel_hi
            .as_ref()
            .is_none_or(|sh| prefix_exact_len > 0 && ranks[0] > sh.threshold().ranks[0]);
        if skip_lo && skip_hi {
            continue;
        }
        let (row_lo, row_hi) = eval_continuous_key_rank_interval(
            &env,
            key_j,
            raw_id,
            &mut state.cursors,
            prefix_exact_len,
        );
        if !skip_lo {
            ranks[prefix_exact_len] = row_lo;
            sel_lo.push(MultiSortCandidate { ranks, raw_id });
        }
        if let Some(sh) = sel_hi.as_mut()
            && !skip_hi
        {
            ranks[prefix_exact_len] = row_hi;
            sh.push(MultiSortCandidate { ranks, raw_id });
        }
    }
    StepAVaultRankWindow {
        lo: sel_lo
            .into_sorted()
            .into_iter()
            .map(MultiSortCandidate::into_ranked)
            .collect(),
        hi: sel_hi.map(|sh| {
            sh.into_sorted()
                .into_iter()
                .map(MultiSortCandidate::into_ranked)
                .collect()
        }),
    }
}

fn step_b_count_vault_band<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'_, S, E>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    window: TieBandWindow,
    filter_expr: Option<&FilterExpr>,
) -> VaultBandCounts {
    if bitmap.is_empty() {
        return VaultBandCounts::default();
    }
    let reader = eval.reader();
    let view = reader.index_view();
    let seq_lens_len = view.seq_lens().len();
    let multi_end = view.header().multi_member_seq_end;
    let keys = chain.as_slice();
    let j = window.prefix_exact_len;
    let key_j = keys[j];
    let p3d_opt = keys[..j]
        .iter()
        .any(|k| k.is_p3d_sort())
        .then(|| eval.structure_vault())
        .flatten();
    let p3d_view_opt = p3d_opt.map(|p| p.index_view());
    let p3d_ctx = build_exact_p3d_sort_ctx(
        eval,
        p3d_opt.map(std::sync::Arc::as_ref),
        p3d_view_opt.as_ref(),
    );
    let env = build_multi_key_env(eval, &view, bitmap, chain, j + 1, filter_expr, p3d_ctx);
    let mut state = ExactPrefixEvalState::with_scratch_capacity(0);
    let mut counts = VaultBandCounts::default();

    for raw_id in bitmap {
        if (raw_id as usize) >= seq_lens_len {
            break;
        }
        let ranks = eval_exact_prefix_ranks(eval, &env, keys, j, raw_id, &mut state);
        let min_prefix_cmp = ranks[..j].cmp(&window.min_ranks[..j]);
        if min_prefix_cmp == core::cmp::Ordering::Less {
            counts.strictly_before += 1;
            continue;
        }
        let max_prefix_cmp = ranks[..j].cmp(&window.max_ranks[..j]);
        if max_prefix_cmp == core::cmp::Ordering::Greater {
            continue;
        }
        let (row_lo, row_hi) =
            eval_continuous_key_rank_interval(&env, key_j, raw_id, &mut state.cursors, j);
        if min_prefix_cmp == core::cmp::Ordering::Equal && row_hi < window.lo_rank {
            counts.strictly_before += 1;
            continue;
        }
        if max_prefix_cmp == core::cmp::Ordering::Equal && row_lo > window.hi_rank {
            continue;
        }
        counts.band_total += 1;
        if u64::from(raw_id) < multi_end
            && let Some(sid) = SeqId::new(raw_id)
            && view.seq_entry(sid).is_some_and(|e| e.local_delta_len > 0)
        {
            counts.band_delta += 1;
        }
    }
    counts
}

fn decode_row_for_exact_sort<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'_, S, E>,
    p3d_bridge: Option<&(
        pvault_storage::p3d::P3dPackedResidueTable<'_>,
        &crate::p3d_join::P3dJoinIndex,
    )>,
    cursor_join_idx: &mut usize,
    seq_cluster_cache: &mut Option<(ClusterId, CentroidProfile, Bytes)>,
    seq_scratch: &mut Vec<Residue>,
    seq_id: SeqId,
) -> bool {
    let raw_id = seq_id.get();
    if let Some((p3d_table, join_idx)) = p3d_bridge
        && join_idx.acc_matches.contains(raw_id)
        && let Some(je) = join_idx.lookup_anchored_seq_entry_from(seq_id, cursor_join_idx)
        && let Some(slice) =
            p3d_table.resolve_residue_slice(je.chain_id, je.chain_start_0based, je.chain_atom_len)
        && slice.unpack_into(seq_scratch)
    {
        return true;
    }
    eval.reader()
        .decode_sequence_with_cluster_cache(seq_id, seq_cluster_cache, seq_scratch)
        .is_ok()
}

fn eval_exact_secondary_from_decoded<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'_, S, E>,
    soa: Option<&SoaBiophysView<'_>>,
    key: FilterSortOrder,
    raw_id: u32,
    comp: &AaComposition,
    seq_scratch: &[Residue],
) -> u32 {
    if let Some(exact_f32_rank) = eval_exact_continuous_float_key(comp, key) {
        return exact_f32_rank;
    }
    let Some((spec, dir)) = OverflowSortSpec::from_filter_sort_order(key) else {
        return u32::MAX;
    };
    let seq_len = u16::try_from(seq_scratch.len()).unwrap_or(u16::MAX);
    match spec {
        OverflowSortSpec::Cys => dir.to_u16_primary(comp.cys_count()),
        OverflowSortSpec::CysPct => {
            dir.to_u16_primary(exact_residue_pct_bp(comp.cys_count(), seq_len))
        }
        OverflowSortSpec::ProPct => {
            dir.to_u16_primary(exact_residue_pct_bp(comp.pro_count(), seq_len))
        }
        OverflowSortSpec::LongestIdr
        | OverflowSortSpec::TmHelices
        | OverflowSortSpec::CoiledCoils => {
            let reader = eval.reader();
            let sp_override = if reader.has_curated_signal_peptide() {
                let flag = soa.is_some_and(|s| s.has_signal_peptide(raw_id as usize));
                pvault_core::biophysics::SignalPeptideOverride::curated_flag(flag)
            } else {
                pvault_core::biophysics::SignalPeptideOverride::Predicted
            };
            let termini = SeqId::new(raw_id)
                .map_or(pvault_core::types::SequenceTermini::NONE, |sid| {
                    reader.seq_termini_at(sid)
                });
            let poly = pvault_core::types::PolypeptideSlice::with_termini(seq_scratch, termini);
            let topo = pvault_core::biophysics::eval_construct_topology_residues_with_sp(
                poly,
                sp_override,
            );
            match spec {
                OverflowSortSpec::LongestIdr => dir.to_u16_primary(topo.longest_idr),
                OverflowSortSpec::TmHelices => u32::from(dir.to_u8_bucket(topo.tm_helices)),
                OverflowSortSpec::CoiledCoils => u32::from(dir.to_u8_bucket(topo.coiled_coils)),
                _ => u32::MAX,
            }
        }
        OverflowSortSpec::A280 | OverflowSortSpec::Charge => u32::MAX,
    }
}

fn build_exact_p3d_sort_ctx<'a, S: VaultStorage + 'a, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'a, S, E>,
    p3d_opt: Option<
        &'a pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
    p3d_view_opt: Option<&'a pvault_storage::p3d::P3dPinnedIndexView<'a>>,
) -> Option<P3dSortContext<'a>> {
    p3d_opt.zip(p3d_view_opt).map(|(p3d, p3d_view)| {
        let is_coindexed = eval.is_coindexed_p3d();
        let join_idx = (!is_coindexed).then(|| eval.p3d_join_bitmaps()).flatten();
        P3dSortContext {
            p3d,
            p3d_view,
            join_idx,
            is_coindexed,
        }
    })
}

#[derive(Copy, Clone)]
struct ExactSecondaryRow<'a> {
    raw_id: u32,
    first_float_idx: usize,
    comp: &'a AaComposition,
}

fn fill_exact_secondary_keys<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'_, S, E>,
    env: &MultiKeyEvalEnv<'_>,
    keys: &[FilterSortOrder],
    row: ExactSecondaryRow<'_>,
    state: &mut ExactPrefixEvalState,
    exact_keys: &mut [u32; MAX_SORT_CHAIN_KEYS],
) {
    for (k_idx, &key) in keys.iter().enumerate().skip(row.first_float_idx + 1) {
        exact_keys[k_idx] = if let Some(f32_rank) = eval_exact_continuous_float_key(row.comp, key) {
            f32_rank
        } else {
            let (r, hit_sent) = env.eval_key_rank(
                key,
                row.raw_id,
                &mut state.cursors.cluster[k_idx],
                Some(&mut state.cursors.join[k_idx]),
            );
            if hit_sent {
                eval_exact_secondary_from_decoded(
                    eval,
                    env.soa.as_ref(),
                    key,
                    row.raw_id,
                    row.comp,
                    &state.seq_scratch,
                )
            } else {
                r
            }
        };
    }
}

fn step_c_stream_vault_band<S: VaultStorage, E: DslVaultEnv<S> + ?Sized>(
    eval: DslEval<'_, S, E>,
    bitmap: &RoaringBitmap,
    chain: FilterSortChain,
    window: TieBandWindow,
    vault_rank: u32,
    need: usize,
    filter_expr: Option<&FilterExpr>,
) -> Vec<ExactMultiSortKey> {
    if need == 0 || bitmap.is_empty() {
        return Vec::new();
    }
    let view = eval.reader().index_view();
    let seq_lens_len = view.seq_lens().len();
    let keys = chain.as_slice();
    let j = window.prefix_exact_len;
    let key_j = keys[j];
    let p3d_opt = chain
        .has_p3d_sort()
        .then(|| eval.structure_vault())
        .flatten();
    let p3d_view_opt = p3d_opt.map(|p| p.index_view());
    let p3d_ctx = build_exact_p3d_sort_ctx(
        eval,
        p3d_opt.map(std::sync::Arc::as_ref),
        p3d_view_opt.as_ref(),
    );
    let env = build_multi_key_env(eval, &view, bitmap, chain, keys.len(), filter_expr, p3d_ctx);
    let p3d_bridge = eval
        .structure_vault()
        .and_then(|p3d| Some((p3d.packed_residue_table()?, eval.warm_p3d_join_bitmaps()?)));

    let mut sel = ExactTopKSelector::with_capacity(need);
    let mut state = ExactPrefixEvalState::with_scratch_capacity(512);
    let mut cursor_join_idx = 0usize;

    for raw_id in bitmap {
        if (raw_id as usize) >= seq_lens_len {
            break;
        }
        let mut exact_keys = eval_exact_prefix_ranks(eval, &env, keys, j, raw_id, &mut state);
        let min_prefix_cmp = exact_keys[..j].cmp(&window.min_ranks[..j]);
        if min_prefix_cmp == core::cmp::Ordering::Less {
            continue;
        }
        let max_prefix_cmp = exact_keys[..j].cmp(&window.max_ranks[..j]);
        if max_prefix_cmp == core::cmp::Ordering::Greater {
            continue;
        }
        let (row_lo, row_hi) =
            eval_continuous_key_rank_interval(&env, key_j, raw_id, &mut state.cursors, j);
        if (min_prefix_cmp == core::cmp::Ordering::Equal && row_hi < window.lo_rank)
            || (max_prefix_cmp == core::cmp::Ordering::Equal && row_lo > window.hi_rank)
        {
            continue;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        if !decode_row_for_exact_sort(
            eval,
            p3d_bridge.as_ref(),
            &mut cursor_join_idx,
            &mut state.decode_cache,
            &mut state.seq_scratch,
            seq_id,
        ) {
            continue;
        }
        let comp = AaComposition::from_residues(&state.seq_scratch);
        exact_keys[j] = eval_exact_continuous_float_key(&comp, key_j).unwrap_or(u32::MAX);
        fill_exact_secondary_keys(
            eval,
            &env,
            keys,
            ExactSecondaryRow {
                raw_id,
                first_float_idx: j,
                comp: &comp,
            },
            &mut state,
            &mut exact_keys,
        );
        sel.push(ExactMultiSortKey {
            keys: exact_keys,
            vault_rank,
            raw_seq_id: raw_id,
        });
    }
    sel.into_sorted()
}

fn sort_merged_step_a_ranks(rows: &mut [(usize, RankedMultiKeySeqId)]) {
    rows.sort_unstable_by(|(va, a), (vb, b)| {
        a.ranks
            .cmp(&b.ranks)
            .then_with(|| va.cmp(vb))
            .then_with(|| a.raw_seq_id.cmp(&b.raw_seq_id))
    });
}

fn step_a_discover_tie_band_window<'a, S, E>(
    envs: &[(DslEval<'a, S, E>, &'a RoaringBitmap, Option<&'a FilterExpr>)],
    sort_chain: FilterSortChain,
    j: usize,
    offset_usize: usize,
    take_count: usize,
    k: usize,
) -> Option<TieBandWindow>
where
    S: VaultStorage + 'a,
    E: DslVaultEnv<S> + ?Sized,
{
    let per_vault: Vec<StepAVaultRankWindow> = if envs.len() == 1 {
        let (eval, bm, expr) = envs[0];
        vec![step_a_collect_vault_rank_window(
            eval, bm, sort_chain, j, k, expr,
        )]
    } else {
        envs.par_iter()
            .map(|&(eval, bm, expr)| {
                step_a_collect_vault_rank_window(eval, bm, sort_chain, j, k, expr)
            })
            .collect()
    };
    let any_hi = per_vault.iter().any(|w| w.hi.is_some());
    let mut lo_merged: Vec<(usize, RankedMultiKeySeqId)> = per_vault
        .iter()
        .enumerate()
        .flat_map(|(v_idx, w)| w.lo.iter().copied().map(move |r| (v_idx, r)))
        .collect();
    sort_merged_step_a_ranks(&mut lo_merged);
    let end = offset_usize.saturating_add(take_count).min(lo_merged.len());
    if offset_usize >= end {
        return None;
    }
    let min_ranks = lo_merged[offset_usize].1.ranks;
    let max_ranks = if any_hi {
        // Order-statistic upper bound: `x_(end-1) <= H_(end-1)` across interval-valued legacy sentinels.
        let mut hi_merged: Vec<(usize, RankedMultiKeySeqId)> = per_vault
            .iter()
            .enumerate()
            .flat_map(|(v_idx, w)| {
                w.hi.as_deref()
                    .unwrap_or(&w.lo)
                    .iter()
                    .copied()
                    .map(move |r| (v_idx, r))
            })
            .collect();
        sort_merged_step_a_ranks(&mut hi_merged);
        let hi_end = offset_usize.saturating_add(take_count).min(hi_merged.len());
        if offset_usize >= hi_end {
            return None;
        }
        hi_merged[hi_end - 1].1.ranks
    } else {
        lo_merged[end - 1].1.ranks
    };
    let (lo_rank, hi_rank) =
        exact_tie_band_rank_bounds(sort_chain.as_slice()[j], min_ranks[j], max_ranks[j]);
    Some(TieBandWindow {
        prefix_exact_len: j,
        min_ranks,
        max_ranks,
        lo_rank,
        hi_rank,
    })
}

/// Executes Count-Before-Collect Adjacent-Bin-Widened Streaming Top-$K$ `Exact` tie-band sort
/// across one or more `(DslEval, RoaringBitmap, Option<&FilterExpr>)` targets (`INV-DSL-FLOAT-PRECISION-1`).
///
/// Returns exact `[page.offset .. page.offset + page.limit)` `(vault_idx, raw_seq_id)` winners.
pub(crate) fn select_exact_tie_band_multi_env<'a, S, E>(
    envs: &[(DslEval<'a, S, E>, &'a RoaringBitmap, Option<&'a FilterExpr>)],
    page: FilterPageRequest,
) -> anyhow::Result<Vec<(usize, u32)>>
where
    S: VaultStorage + 'a,
    E: DslVaultEnv<S> + ?Sized,
{
    let sort_chain = page.effective_sort_chain();
    let Some(j) = sort_chain
        .as_slice()
        .iter()
        .position(|k| k.is_quantized_continuous_float())
    else {
        return Ok(Vec::new());
    };
    let window_u64 = page.offset.saturating_add(u64::from(page.limit));
    if window_u64 > MAX_SORT_WINDOW {
        anyhow::bail!(
            "Sorted pagination window (offset {} + limit {} = {}) exceeds MAX_SORT_WINDOW ({}) for sort='{}'; refine your WHERE filter or use seq_id_asc / seq_id_desc for deep pagination",
            page.offset,
            page.limit,
            window_u64,
            MAX_SORT_WINDOW,
            sort_chain.format_wire()
        );
    }
    let total: u64 = envs.iter().map(|(_, bm, _)| bm.len()).sum();
    if page.limit == 0 || page.offset >= total {
        return Ok(Vec::new());
    }
    let available = total.saturating_sub(page.offset);
    let take_count = usize::try_from(available.min(u64::from(page.limit))).unwrap_or(0);
    if take_count == 0 {
        return Ok(Vec::new());
    }
    let offset_usize = usize::try_from(page.offset).unwrap_or(0);
    let k = usize::try_from(window_u64.min(total)).unwrap_or(take_count);

    // Step A: Bounded rank window discovery (`k = offset + take_count`, `retain_ties = false`).
    let Some(tie_window) =
        step_a_discover_tie_band_window(envs, sort_chain, j, offset_usize, take_count, k)
    else {
        return Ok(Vec::new());
    };

    // Step B: Zero-allocation count-before-collect & fail-closed `QueryBudgetScope` check.
    let per_vault_counts: Vec<VaultBandCounts> = if envs.len() == 1 {
        let (eval, bm, expr) = envs[0];
        vec![step_b_count_vault_band(
            eval, bm, sort_chain, tie_window, expr,
        )]
    } else {
        envs.par_iter()
            .map(|&(eval, bm, expr)| {
                step_b_count_vault_band(eval, bm, sort_chain, tie_window, expr)
            })
            .collect()
    };
    let mut total_strictly_before = 0u64;
    let mut total_band = 0u64;
    let mut total_delta = 0u64;
    for c in &per_vault_counts {
        total_strictly_before = total_strictly_before.saturating_add(c.strictly_before);
        total_band = total_band.saturating_add(c.band_total);
        total_delta = total_delta.saturating_add(c.band_delta);
    }
    enforce_exact_scan_candidate_budget(total_band, total_delta)?;

    let rel_offset =
        usize::try_from(page.offset.saturating_sub(total_strictly_before)).unwrap_or(0);
    let need = rel_offset.saturating_add(take_count);
    if need == 0 || total_band == 0 {
        return Ok(Vec::new());
    }

    // Step C: Bounded O(K <= MAX_SORT_WINDOW) streaming exact key selection.
    let mut winners: Vec<ExactMultiSortKey> = if envs.len() == 1 {
        let (eval, bm, expr) = envs[0];
        step_c_stream_vault_band(eval, bm, sort_chain, tie_window, 0, need, expr)
    } else {
        let mut combined: Vec<ExactMultiSortKey> = envs
            .par_iter()
            .enumerate()
            .filter(|(v_idx, _)| per_vault_counts[*v_idx].band_total > 0)
            .flat_map(|(v_idx, &(eval, bm, expr))| {
                let v_rank = u32::try_from(v_idx).unwrap_or(u32::MAX);
                step_c_stream_vault_band(eval, bm, sort_chain, tie_window, v_rank, need, expr)
            })
            .collect();
        if combined.len() > need {
            combined.select_nth_unstable(need - 1);
            combined.truncate(need);
        }
        combined.sort_unstable();
        combined
    };

    // Step D: Slice exact `[rel_offset .. rel_offset + take_count)` winners.
    let slice_end = rel_offset.saturating_add(take_count).min(winners.len());
    if rel_offset >= slice_end {
        return Ok(Vec::new());
    }
    Ok(winners
        .drain(rel_offset..slice_end)
        .map(|item| (item.vault_rank as usize, item.raw_seq_id))
        .collect())
}
