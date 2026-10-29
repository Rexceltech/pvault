//! Pass 3A exact-member 5-bit PROSITE motif and biophysics evaluators (`pvault_query::dsl::eval::fused::motif_eval`).

use bytes::Bytes;
use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::PrositePattern;
use pvault_core::types::{ClusterId, ClusterMemberRole, EditZoneMask, Residue, SeqId};
use pvault_storage::syncmer_index::filter_seq_bitmap_by_terminal_signature;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::backend::VaultStorage;
use crate::dsl::ast::{
    MAX_EXACT_MOTIF_CANDIDATES, MAX_EXACT_MOTIF_DELTA_CANDIDATES, NumericPredicate,
    PredicatePolarity,
};
use crate::reader::{CentroidProfile, SoaBiophysScanConfig, SoaScanFlags, VaultSearchExt};
use crate::service::VaultService;

use super::plan::compile_biophys_and_motif_bounds;

/// Policy governing whether exact PROSITE/ELM motif evaluation initializes a cold [`crate::service::P3dJoinIndex`]
/// or reuses an already-populated cache (`INV-LAZY-P3D-JOIN-ON-1D-AND-CENTROID-MOTIFS`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MotifP3dBridgePolicy {
    /// Zero delta candidates within budget (`delta_cands == 0 && total_cands <= MAX_EXACT_MOTIF_CANDIDATES`):
    /// every candidate already resides uncompressed in 5-bit `CentroidAaArena`, so only use `p3d_join_cache.get()`
    /// if already initialized.
    ReuseWarmCacheOnly,
    /// Delta candidates are present (`delta_cands > 0`): initialize `p3d_join_bitmaps()` so `.p3d`-backed
    /// delta members bypass `.pvpack` decompression.
    InitializeForDeltaMembers,
    /// Every candidate in `active_base` is a verified subset of `p3d_join_bitmaps().acc_matches`.
    AllCandidatesInP3d,
}

impl MotifP3dBridgePolicy {
    #[inline]
    const fn is_all_in_p3d(self) -> bool {
        matches!(self, Self::AllCandidatesInP3d)
    }
}

impl<S: VaultStorage> VaultService<S> {
    pub(in crate::dsl::eval) fn eval_fused_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        biophys_preds: &[(BiophysicsMetric, &NumericPredicate<f32>)],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        if candidates.is_some_and(RoaringBitmap::is_empty)
            || (biophys_preds.is_empty() && motif_preds.is_empty())
        {
            return Ok(RoaringBitmap::new());
        }
        let compiled_biophys = compile_biophys_and_motif_bounds(biophys_preds, motif_preds);
        self.eval_exact_member_biophysics_and_motifs(
            candidates,
            &compiled_biophys,
            motif_preds,
            false,
        )
    }

    pub(crate) fn eval_exact_member_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        compiled_biophys: &[CompiledBiophysPredicate],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
        only_centroids: bool,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let owned_base;
        let active_base = if compiled_biophys.is_empty() {
            if let Some(bm) = candidates {
                bm
            } else {
                owned_base = self.full_universe_bitmap();
                &owned_base
            }
        } else {
            let cfg = SoaBiophysScanConfig {
                compiled_biophys,
                seq_len_bounds: None,
                flags: SoaScanFlags::INCLUDE_SINGLETONS
                    .with_flag_if(SoaScanFlags::ONLY_CENTROIDS, only_centroids),
            };
            owned_base = reader.filter_by_cluster_zone_and_seq_predicate_opt(
                candidates,
                cfg,
                |_, _| true,
                |_, _| true,
            );
            if motif_preds.is_empty() || owned_base.is_empty() {
                return Ok(owned_base);
            }
            &owned_base
        };

        if motif_preds.is_empty() {
            return Ok(active_base.clone());
        }

        let multi_end = reader.index_view().header().multi_member_seq_end;
        let multi_end_u32 = u32::try_from(multi_end).unwrap_or(u32::MAX);
        let (mut pruned_bm, mut unanchored_motifs) = (None, Vec::new());
        let Some(rem_motifs) = self.prefilter_motif_candidates_stage1(
            active_base,
            motif_preds,
            only_centroids,
            multi_end_u32,
            &mut pruned_bm,
            &mut unanchored_motifs,
        )?
        else {
            return Ok(pruned_bm.unwrap_or_default());
        };

        let active_base = pruned_bm.as_ref().unwrap_or(active_base);
        let delta_cands = if only_centroids {
            0
        } else {
            active_base.range_cardinality(0..multi_end_u32)
        };
        let bridge_policy = self.resolve_motif_p3d_bridge_policy(active_base, delta_cands)?;
        let all_in_p3d = bridge_policy.is_all_in_p3d();

        let _centroids_guard = (!all_in_p3d && active_base.len() >= 4096)
            .then(|| reader.scoped_sequential_centroids());
        let _zones_guard = (!all_in_p3d && delta_cands >= 4096).then(|| {
            pvault_storage::backend::ScopedSequentialGuard::member_edit_zones(reader.storage())
        });
        let total_cands = usize::try_from(active_base.len()).unwrap_or(usize::MAX);
        if total_cands >= 256 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = total_cands.div_ceil(target_chunks).max(64);
            let num_chunks = total_cands.div_ceil(chunk_len);
            return (0..num_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start_rank = chunk_idx * chunk_len;
                    let count = (total_cands - start_rank).min(chunk_len);
                    let Some(start_seq) = u32::try_from(start_rank)
                        .ok()
                        .and_then(|r| active_base.select(r))
                    else {
                        return Ok(RoaringBitmap::new());
                    };
                    let mut iter = active_base.iter();
                    iter.advance_to(start_seq);
                    self.eval_exact_member_motif_iter(
                        iter.take(count).peekable(),
                        rem_motifs,
                        bridge_policy,
                    )
                })
                .try_reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    Ok(a)
                });
        }
        self.eval_exact_member_motif_iter(active_base.iter().peekable(), rem_motifs, bridge_policy)
    }

    fn resolve_motif_p3d_bridge_policy(
        &self,
        active_base: &RoaringBitmap,
        delta_cands: u64,
    ) -> anyhow::Result<MotifP3dBridgePolicy> {
        let zero_delta_within_budget =
            delta_cands == 0 && active_base.len() <= MAX_EXACT_MOTIF_CANDIDATES;
        let all_in_p3d = self
            .structure_vault()
            .is_some_and(|p3d| p3d.has_packed_residues())
            && if zero_delta_within_budget {
                self.warm_p3d_join_bitmaps()
            } else {
                self.p3d_join_bitmaps()
            }
            .is_some_and(|j| {
                active_base.len() <= j.acc_matches.len() && active_base.is_subset(&j.acc_matches)
            });
        if all_in_p3d {
            return Ok(MotifP3dBridgePolicy::AllCandidatesInP3d);
        }
        enforce_exact_motif_candidate_budget(active_base.len(), delta_cands)?;
        Ok(if zero_delta_within_budget {
            MotifP3dBridgePolicy::ReuseWarmCacheOnly
        } else {
            MotifP3dBridgePolicy::InitializeForDeltaMembers
        })
    }

    /// Stage 1 exact terminal-signature and centroid/singleton `SyncmerIndex` prefiltering (`INV-MOTIF-CANDIDATE-GUARD`).
    ///
    /// Returns `Ok(None)` when evaluation completes early (either because `pruned_bm` became empty or
    /// because all motif predicates were evaluated via `scan_centroids_prosite` with `delta_cands == 0`).
    fn prefilter_motif_candidates_stage1<'a>(
        &self,
        active_base: &RoaringBitmap,
        motif_preds: &'a [(&'a PrositePattern, PredicatePolarity)],
        only_centroids: bool,
        multi_end_u32: u32,
        pruned_bm: &mut Option<RoaringBitmap>,
        unanchored_motifs: &'a mut Vec<(&'a PrositePattern, PredicatePolarity)>,
    ) -> anyhow::Result<Option<&'a [(&'a PrositePattern, PredicatePolarity)]>> {
        let reader = self.reader();
        if let Some(syncmer_view) = reader.index_view().syncmer_index() {
            let index_view = reader.index_view();
            for &(pat, pol) in motif_preds {
                if matches!(pol, PredicatePolarity::Positive) {
                    let cur_bm = pruned_bm.as_ref().unwrap_or(active_base);
                    if let Some(filtered) = filter_seq_bitmap_by_terminal_signature(
                        syncmer_view,
                        pat,
                        &index_view,
                        cur_bm,
                    ) {
                        if filtered.is_empty() {
                            *pruned_bm = Some(RoaringBitmap::new());
                            return Ok(None);
                        }
                        *pruned_bm = Some(filtered);
                    }
                }
            }
        }

        let cur_active = pruned_bm.as_ref().unwrap_or(active_base);
        let initial_delta_cands = if only_centroids {
            0
        } else {
            cur_active.range_cardinality(0..multi_end_u32)
        };
        if initial_delta_cands > 0 {
            return Ok(Some(motif_preds));
        }

        for &(pat, pol) in motif_preds {
            if pat.strict_syncmer_anchors().is_empty() && pat.terminal_query().is_none() {
                if matches!(pol, PredicatePolarity::Negated) {
                    let cur_bm = pruned_bm.as_ref().unwrap_or(active_base);
                    enforce_exact_motif_candidate_budget(cur_bm.len(), 0)?;
                }
                unanchored_motifs.push((pat, pol));
            } else {
                let cur_bm = pruned_bm.as_ref().unwrap_or(active_base);
                if matches!(pol, PredicatePolarity::Negated)
                    && pat.strict_syncmer_anchors().is_empty()
                {
                    enforce_exact_motif_candidate_budget(cur_bm.len(), 0)?;
                }
                let hits = reader.scan_centroids_prosite(pat, Some(cur_bm));
                match pol {
                    PredicatePolarity::Positive => {
                        if hits.is_empty() {
                            *pruned_bm = Some(RoaringBitmap::new());
                            return Ok(None);
                        }
                        *pruned_bm = Some(hits);
                    }
                    PredicatePolarity::Negated => {
                        if !hits.is_empty() {
                            let diff = cur_bm - hits;
                            if diff.is_empty() {
                                *pruned_bm = Some(RoaringBitmap::new());
                                return Ok(None);
                            }
                            *pruned_bm = Some(diff);
                        }
                    }
                }
            }
        }
        if unanchored_motifs.is_empty() {
            if pruned_bm.is_none() {
                *pruned_bm = Some(active_base.clone());
            }
            return Ok(None);
        }
        Ok(Some(unanchored_motifs.as_slice()))
    }

    fn eval_exact_member_motif_iter<I: Iterator<Item = u32>>(
        &self,
        mut iter: std::iter::Peekable<I>,
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
        bridge_policy: MotifP3dBridgePolicy,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let mut out = RoaringBitmap::new();
        let (mut run_start, mut run_end) = (0u32, 0u32);
        let min_positive_len = min_positive_motif_len(motif_preds);
        let view = reader.index_view();
        let multi_end = view.header().multi_member_seq_end;
        let arena = view.centroid_aa_arena();
        let all_in_p3d = bridge_policy.is_all_in_p3d();
        let p3d_bridge = self.structure_vault().and_then(|p3d| {
            let table = p3d.packed_residue_table()?;
            let join_idx = match bridge_policy {
                MotifP3dBridgePolicy::ReuseWarmCacheOnly => self.warm_p3d_join_bitmaps()?,
                MotifP3dBridgePolicy::InitializeForDeltaMembers
                | MotifP3dBridgePolicy::AllCandidatesInP3d => self.p3d_join_bitmaps()?,
            };
            Some((table, join_idx))
        });
        let prefer_p3d_first = p3d_bridge.is_some() && (all_in_p3d || view.num_clusters() > 65_536);
        let range_a_ctx = RangeAMotifEvalCtx {
            p3d_bridge: p3d_bridge.as_ref(),
            all_in_p3d,
            min_positive_len,
            motif_preds,
        };

        with_tls_motif_chunk_scratch(|scratch| {
            while let Some(raw_id) = iter.next() {
                let Some(seq_id) = SeqId::new(raw_id) else {
                    continue;
                };
                if prefer_p3d_first
                    && let Some(p3d_hit) = try_eval_p3d_motif_fast_path(
                        p3d_bridge.as_ref(),
                        all_in_p3d,
                        seq_id,
                        min_positive_len,
                        motif_preds,
                        &mut scratch.cursor_join_idx,
                        &mut scratch.seq_scratch,
                    )
                {
                    if p3d_hit {
                        append_run_id(&mut out, &mut run_start, &mut run_end, raw_id);
                    }
                    continue;
                }
                let matched = if u64::from(raw_id) >= multi_end {
                    view.resolve_singleton_len_and_offset_from(
                        seq_id,
                        &mut scratch.singleton_offset_cursor,
                    )
                    .is_some_and(|(seq_len, centroid_offset)| {
                        seq_len >= min_positive_len
                            && evaluate_centroid_motif_hit(
                                arena,
                                centroid_offset,
                                seq_len,
                                motif_preds,
                            )
                    })
                } else {
                    scratch.eval_range_a_member(
                        reader,
                        &view,
                        &range_a_ctx,
                        seq_id,
                        iter.peek().copied(),
                    )?
                };
                if matched {
                    append_run_id(&mut out, &mut run_start, &mut run_end, raw_id);
                }
            }
            if run_start < run_end {
                flush_run_ids(&mut out, run_start, run_end);
            }
            Ok(out)
        })
    }
}

pub(crate) fn enforce_exact_motif_candidate_budget(
    total_cands: u64,
    delta_cands: u64,
) -> anyhow::Result<()> {
    if delta_cands <= MAX_EXACT_MOTIF_DELTA_CANDIDATES && total_cands <= MAX_EXACT_MOTIF_CANDIDATES
    {
        return Ok(());
    }
    anyhow::bail!(
        "Exact PROSITE/ELM motif evaluation requires scanning {total_cands} candidate sequences ({delta_cands} multi-member cluster candidates), exceeding the interactive exact-member budget (max {MAX_EXACT_MOTIF_DELTA_CANDIDATES} multi-member delta candidates / {MAX_EXACT_MOTIF_CANDIDATES} total candidates); narrow the query with selective filters (tax_id, family, gene, reviewed, has_3d, len, or stricter 1D biophysics) or add `is_centroid = true` to restrict to cluster representatives"
    )
}

/// Reusable flat 1D CSR cache storing per-predicate `EditZoneMask` spans for the active cluster centroid (`INV-CSR-CENTROID-ZONE-CACHE`).
struct CentroidZoneCache {
    cluster_id: Option<ClusterId>,
    centroid_all_ok: bool,
    pred_offsets: Vec<u32>,
    span_masks: Vec<EditZoneMask>,
}

impl CentroidZoneCache {
    fn new() -> Self {
        Self {
            cluster_id: None,
            centroid_all_ok: false,
            pred_offsets: Vec::with_capacity(8),
            span_masks: Vec::with_capacity(16),
        }
    }

    #[inline]
    fn reset_and_trim_high_water(&mut self) {
        self.cluster_id = None;
        self.centroid_all_ok = false;
        self.pred_offsets.clear();
        if self.pred_offsets.capacity() > 1024 {
            self.pred_offsets.shrink_to(1024);
        }
        self.span_masks.clear();
        if self.span_masks.capacity() > 4096 {
            self.span_masks.shrink_to(4096);
        }
    }

    #[inline]
    fn span_masks_for_pred(&self, pred_idx: usize) -> &[EditZoneMask] {
        let Some(&start) = self.pred_offsets.get(pred_idx) else {
            return &[];
        };
        let Some(&end) = self.pred_offsets.get(pred_idx + 1) else {
            return &[];
        };
        self.span_masks
            .get(start as usize..end as usize)
            .unwrap_or(&[])
    }
}

const MAX_RETAINED_MOTIF_RESIDUE_CAP: usize = 65_536;

std::thread_local! {
    static TLS_MOTIF_CHUNK_SCRATCH: std::cell::RefCell<Option<MemberMotifChunkScratch>> =
        const { std::cell::RefCell::new(None) };
}

struct TlsMotifChunkScratchGuard {
    scratch: Option<MemberMotifChunkScratch>,
}

impl TlsMotifChunkScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let mut scratch = TLS_MOTIF_CHUNK_SCRATCH
            .with(|cell| cell.borrow_mut().take())
            .unwrap_or_else(MemberMotifChunkScratch::new);
        scratch.reset_and_trim_high_water();
        Self {
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut MemberMotifChunkScratch {
        self.scratch
            .get_or_insert_with(MemberMotifChunkScratch::new)
    }
}

impl Drop for TlsMotifChunkScratchGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(mut scratch) = self.scratch.take() {
            scratch.reset_and_trim_high_water();
            TLS_MOTIF_CHUNK_SCRATCH.with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    *slot = Some(scratch);
                }
            });
        }
    }
}

#[inline]
fn with_tls_motif_chunk_scratch<R>(f: impl FnOnce(&mut MemberMotifChunkScratch) -> R) -> R {
    let mut guard = TlsMotifChunkScratchGuard::acquire();
    f(guard.get_mut())
}

struct MemberMotifChunkScratch {
    cursor_join_idx: usize,
    cursor_cluster_idx: usize,
    singleton_offset_cursor: Option<(usize, u64)>,
    seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)>,
    centroid_zone_cache: CentroidZoneCache,
    centroid_aa_scratch: Vec<Residue>,
    seq_scratch: Vec<Residue>,
}

impl MemberMotifChunkScratch {
    fn new() -> Self {
        Self {
            cursor_join_idx: 0,
            cursor_cluster_idx: 0,
            singleton_offset_cursor: None,
            seq_cluster_cache: None,
            centroid_zone_cache: CentroidZoneCache::new(),
            centroid_aa_scratch: Vec::with_capacity(512),
            seq_scratch: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn reset_and_trim_high_water(&mut self) {
        self.cursor_join_idx = 0;
        self.cursor_cluster_idx = 0;
        self.singleton_offset_cursor = None;
        self.seq_cluster_cache = None;
        self.centroid_zone_cache.reset_and_trim_high_water();
        self.centroid_aa_scratch.clear();
        if self.centroid_aa_scratch.capacity() > MAX_RETAINED_MOTIF_RESIDUE_CAP {
            self.centroid_aa_scratch
                .shrink_to(MAX_RETAINED_MOTIF_RESIDUE_CAP);
        }
        self.seq_scratch.clear();
        if self.seq_scratch.capacity() > MAX_RETAINED_MOTIF_RESIDUE_CAP {
            self.seq_scratch.shrink_to(MAX_RETAINED_MOTIF_RESIDUE_CAP);
        }
    }

    #[inline]
    fn eval_range_a_member<S: VaultStorage>(
        &mut self,
        reader: &pvault_storage::reader::VaultReader<S>,
        view: &pvault_storage::format::PinnedIndexView<'_>,
        ctx: &RangeAMotifEvalCtx<'_>,
        seq_id: SeqId,
        next_raw_id: Option<u32>,
    ) -> anyhow::Result<bool> {
        let Some((cluster_id, cluster_meta)) =
            view.cluster_id_for_seq_from(seq_id, self.cursor_cluster_idx)
        else {
            return Ok(false);
        };
        self.cursor_cluster_idx = cluster_id.get() as usize;
        let Some((entry, role)) =
            view.resolve_cluster_member_with_id(cluster_id, &cluster_meta, seq_id)
        else {
            return Ok(false);
        };
        if entry.seq_len < ctx.min_positive_len {
            return Ok(false);
        }
        let arena = view.centroid_aa_arena();
        match role {
            ClusterMemberRole::Centroid => Ok(evaluate_centroid_motif_hit(
                arena,
                cluster_meta.centroid_data_offset,
                cluster_meta.centroid_len,
                ctx.motif_preds,
            )),
            ClusterMemberRole::DeltaRecord { .. } => {
                let delta_ctx = DeltaFastPathContext {
                    arena,
                    cluster_id,
                    centroid_data_offset: cluster_meta.centroid_data_offset,
                    centroid_len: cluster_meta.centroid_len,
                    member_zone: view
                        .seq_dir()
                        .member_edit_zone(seq_id, cluster_id, cluster_meta.first_seq_id)
                        .unwrap_or(EditZoneMask::ALL),
                    p3d_bridge: ctx.p3d_bridge,
                    all_in_p3d: ctx.all_in_p3d,
                    seq_id,
                    min_positive_len: ctx.min_positive_len,
                    motif_preds: ctx.motif_preds,
                };
                let target = pvault_storage::reader::ResolvedMemberDecodeTarget {
                    cluster_id,
                    cluster_meta: &cluster_meta,
                    entry: &entry,
                    role,
                    has_more_in_cluster: next_raw_id
                        .is_some_and(|n| cluster_meta.seq_id_range().contains(&n)),
                };
                self.eval_delta_member(reader, &delta_ctx, target)
            }
        }
    }

    #[inline]
    fn eval_delta_member<S: VaultStorage>(
        &mut self,
        reader: &pvault_storage::reader::VaultReader<S>,
        ctx: &DeltaFastPathContext<'_>,
        target: pvault_storage::reader::ResolvedMemberDecodeTarget<'_>,
    ) -> anyhow::Result<bool> {
        if let Some(d) = evaluate_delta_fast_paths(
            ctx,
            &mut self.cursor_join_idx,
            &mut self.centroid_aa_scratch,
            &mut self.centroid_zone_cache,
            &mut self.seq_scratch,
        ) {
            return Ok(d);
        }
        decode_and_match_delta_member(
            reader,
            target,
            ctx.motif_preds,
            &mut self.seq_cluster_cache,
            &mut self.seq_scratch,
        )
    }
}

#[inline]
fn decode_and_match_delta_member<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
    target: pvault_storage::reader::ResolvedMemberDecodeTarget<'_>,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    seq_cluster_cache: &mut Option<(ClusterId, CentroidProfile, Bytes)>,
    seq_scratch: &mut Vec<Residue>,
) -> anyhow::Result<bool> {
    reader.decode_resolved_member_with_cluster_cache(target, seq_cluster_cache, seq_scratch)?;
    Ok(motif_preds
        .iter()
        .all(|(pat, pol)| pol.apply(pat.is_match(seq_scratch))))
}

struct RangeAMotifEvalCtx<'a> {
    p3d_bridge: Option<&'a (
        crate::p3d::P3dPackedResidueTable<'a>,
        &'a crate::service::P3dJoinIndex,
    )>,
    all_in_p3d: bool,
    min_positive_len: u16,
    motif_preds: &'a [(&'a PrositePattern, PredicatePolarity)],
}

struct DeltaFastPathContext<'a> {
    arena: &'a [u8],
    cluster_id: ClusterId,
    centroid_data_offset: u64,
    centroid_len: u16,
    member_zone: EditZoneMask,
    p3d_bridge: Option<&'a (
        crate::p3d::P3dPackedResidueTable<'a>,
        &'a crate::service::P3dJoinIndex,
    )>,
    all_in_p3d: bool,
    seq_id: SeqId,
    min_positive_len: u16,
    motif_preds: &'a [(&'a PrositePattern, PredicatePolarity)],
}

#[inline]
fn try_eval_p3d_motif_fast_path(
    p3d_bridge: Option<&(
        crate::p3d::P3dPackedResidueTable<'_>,
        &crate::service::P3dJoinIndex,
    )>,
    all_in_p3d: bool,
    seq_id: SeqId,
    min_positive_len: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    cursor_join_idx: &mut usize,
    seq_scratch: &mut Vec<Residue>,
) -> Option<bool> {
    let (p3d_table, join_idx) = p3d_bridge?;
    if !all_in_p3d && !join_idx.acc_matches.contains(seq_id.get()) {
        return None;
    }
    let join_entry = join_idx.lookup_anchored_seq_entry_from(seq_id, cursor_join_idx)?;
    if join_entry.slice_len < min_positive_len {
        return Some(false);
    }
    match p3d_table.resolve_residue_slice(
        join_entry.chain_id,
        join_entry.chain_start_0based,
        join_entry.slice_len,
    )? {
        crate::p3d::P3dResidueSlice::FullChainPacked { packed_5bit, len } => {
            Some(matches_packed_motifs(packed_5bit, len, motif_preds))
        }
        slice @ crate::p3d::P3dResidueSlice::SubChainWindow { .. } => {
            if slice.unpack_into(seq_scratch) {
                Some(
                    motif_preds
                        .iter()
                        .all(|(pat, pol)| pol.apply(pat.is_match(seq_scratch))),
                )
            } else {
                None
            }
        }
    }
}

#[inline]
fn evaluate_delta_fast_paths(
    ctx: &DeltaFastPathContext<'_>,
    cursor_join_idx: &mut usize,
    centroid_aa_scratch: &mut Vec<Residue>,
    centroid_zone_cache: &mut CentroidZoneCache,
    seq_scratch: &mut Vec<Residue>,
) -> Option<bool> {
    resolve_centroid_zone_cache(
        ctx.arena,
        ctx.cluster_id,
        ctx.centroid_data_offset,
        ctx.centroid_len,
        ctx.motif_preds,
        centroid_aa_scratch,
        centroid_zone_cache,
    )
    .and_then(|cache| evaluate_member_via_edit_zones(ctx.member_zone, cache, ctx.motif_preds))
    .or_else(|| {
        try_eval_p3d_motif_fast_path(
            ctx.p3d_bridge,
            ctx.all_in_p3d,
            ctx.seq_id,
            ctx.min_positive_len,
            ctx.motif_preds,
            cursor_join_idx,
            seq_scratch,
        )
    })
}

#[inline]
fn min_positive_motif_len(motif_preds: &[(&PrositePattern, PredicatePolarity)]) -> u16 {
    motif_preds
        .iter()
        .filter(|(_, pol)| matches!(pol, PredicatePolarity::Positive))
        .map(|(pat, _)| u16::try_from(pat.min_len()).unwrap_or(u16::MAX))
        .max()
        .unwrap_or(0)
}

#[inline]
fn flush_run_ids(out: &mut RoaringBitmap, start: u32, end: u32) {
    if end.saturating_sub(start) <= 8 {
        for v in start..end {
            if out.try_push(v).is_err() {
                out.insert(v);
            }
        }
    } else {
        out.insert_range(start..end);
    }
}

#[inline]
fn append_run_id(out: &mut RoaringBitmap, run_start: &mut u32, run_end: &mut u32, raw_id: u32) {
    if *run_start < *run_end && raw_id == *run_end {
        *run_end = raw_id.saturating_add(1);
    } else {
        if *run_start < *run_end {
            flush_run_ids(out, *run_start, *run_end);
        }
        *run_start = raw_id;
        *run_end = raw_id.saturating_add(1);
    }
}

#[inline]
fn evaluate_centroid_motif_hit(
    arena: &[u8],
    centroid_data_offset: u64,
    centroid_len: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> bool {
    let Ok(off_usize) = usize::try_from(centroid_data_offset) else {
        return false;
    };
    let aa_bytes = packed_5bit_byte_len(centroid_len as usize);
    arena
        .get(off_usize..off_usize + aa_bytes)
        .is_some_and(|aa_slice| matches_packed_motifs(aa_slice, centroid_len, motif_preds))
}

#[inline]
fn resolve_centroid_zone_cache<'a>(
    arena: &[u8],
    cluster_id: ClusterId,
    centroid_data_offset: u64,
    centroid_len: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    centroid_aa_scratch: &mut Vec<Residue>,
    cache: &'a mut CentroidZoneCache,
) -> Option<&'a CentroidZoneCache> {
    if cache.cluster_id != Some(cluster_id) {
        let len_usize = usize::from(centroid_len);
        let off = usize::try_from(centroid_data_offset).ok()?;
        let aa_bytes = packed_5bit_byte_len(len_usize);
        let aa_slice = arena.get(off..off + aa_bytes)?;
        if !unpack_residues_5bit_into(aa_slice, len_usize, centroid_aa_scratch) {
            return None;
        }
        cache.pred_offsets.clear();
        cache.span_masks.clear();
        cache.pred_offsets.push(0);
        let mut all_ok = true;
        for &(pat, pol) in motif_preds {
            let spans = pat.find_all_spans(centroid_aa_scratch);
            let is_hit = !spans.is_empty();
            if !pol.apply(is_hit) {
                all_ok = false;
            }
            for s in spans {
                cache.span_masks.push(EditZoneMask::from_col_span(
                    (s.start_pos.get() - 1) as usize,
                    (s.end_pos.get() - 1) as usize,
                    len_usize,
                ));
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "total motif match spans per centroid sequence is bounded by sequence length <= u16::MAX"
            )]
            cache.pred_offsets.push(cache.span_masks.len() as u32);
        }
        cache.cluster_id = Some(cluster_id);
        cache.centroid_all_ok = all_ok;
    }
    Some(cache)
}

#[inline]
fn evaluate_member_via_edit_zones(
    member_zone: EditZoneMask,
    cache: &CentroidZoneCache,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> Option<bool> {
    if member_zone.is_unmodified() {
        return Some(cache.centroid_all_ok);
    }
    let mut all_proven_true = true;
    for (pred_idx, &(_, pol)) in motif_preds.iter().enumerate() {
        let zone_list = cache.span_masks_for_pred(pred_idx);
        let has_preserved_centroid_span = zone_list
            .iter()
            .any(|&span_mask| !member_zone.intersects(span_mask));
        if has_preserved_centroid_span {
            if !pol.apply(true) {
                return Some(false);
            }
        } else {
            all_proven_true = false;
        }
    }
    all_proven_true.then_some(true)
}

#[inline]
fn matches_packed_motifs(
    aa_slice: &[u8],
    len: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> bool {
    motif_preds
        .iter()
        .all(|(pat, pol)| pol.apply(pat.is_match_packed(aa_slice, len)))
}
