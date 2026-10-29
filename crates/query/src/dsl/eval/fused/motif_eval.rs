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
use crate::dsl::ast::{MAX_EXACT_BIOPHYSICS_CANDIDATES, NumericPredicate, PredicatePolarity};
use crate::reader::{CentroidProfile, SoaBiophysScanConfig, SoaScanFlags, VaultSearchExt};
use crate::service::VaultService;

use super::plan::compile_biophys_and_motif_bounds;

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
        self.eval_exact_member_biophysics_and_motifs(candidates, &compiled_biophys, motif_preds)
    }

    pub(crate) fn eval_centroid_motif_fallback(
        &self,
        candidates: Option<&RoaringBitmap>,
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> RoaringBitmap {
        let reader = self.reader();
        let mut current: Option<RoaringBitmap> = candidates.cloned();
        let mut unanchored: Vec<(&PrositePattern, PredicatePolarity)> = Vec::new();

        for &(pat, pol) in motif_preds {
            if pat.strict_syncmer_anchors().is_empty() && pat.terminal_query().is_none() {
                unanchored.push((pat, pol));
            } else {
                match pol {
                    PredicatePolarity::Positive => {
                        let hits = reader.scan_centroids_prosite(pat, current.as_ref());
                        if hits.is_empty() {
                            return RoaringBitmap::new();
                        }
                        current = Some(hits);
                    }
                    PredicatePolarity::Negated => {
                        let hits = reader.scan_centroids_prosite(pat, current.as_ref());
                        if !hits.is_empty() {
                            let base = current.unwrap_or_else(|| self.full_universe_bitmap());
                            let diff = base - hits;
                            if diff.is_empty() {
                                return RoaringBitmap::new();
                            }
                            current = Some(diff);
                        }
                    }
                }
            }
        }

        if unanchored.is_empty() {
            return current.unwrap_or_else(|| self.full_universe_bitmap());
        }

        let view = reader.index_view();
        let arena = view.centroid_aa_arena();
        let _seq_guard = current
            .is_none()
            .then(|| reader.scoped_sequential_centroids());
        reader.filter_by_cluster_predicate_opt(current.as_ref(), |cid, cmeta| {
            let len = cmeta.centroid_len;
            let Some(off) = view.canonical_seq_offset(cid) else {
                return false;
            };
            let Ok(off_usize) = usize::try_from(off) else {
                return false;
            };
            let aa_bytes = packed_5bit_byte_len(len as usize);
            let Some(aa_slice) = arena.get(off_usize..off_usize + aa_bytes) else {
                return false;
            };
            matches_packed_motifs(aa_slice, len, &unanchored)
        })
    }

    pub(super) fn eval_exact_member_biophysics_and_motifs(
        &self,
        candidates: Option<&RoaringBitmap>,
        compiled_biophys: &[CompiledBiophysPredicate],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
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
                flags: SoaScanFlags::INCLUDE_SINGLETONS,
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

        let mut term_pruned: Option<RoaringBitmap> = None;
        if let Some(syncmer_view) = reader.index_view().syncmer_index() {
            let index_view = reader.index_view();
            for &(pat, pol) in motif_preds {
                if matches!(pol, PredicatePolarity::Positive) {
                    let cur_bm = term_pruned.as_ref().unwrap_or(active_base);
                    if let Some(filtered) = filter_seq_bitmap_by_terminal_signature(
                        syncmer_view,
                        pat,
                        &index_view,
                        cur_bm,
                    ) {
                        if filtered.is_empty() {
                            return Ok(RoaringBitmap::new());
                        }
                        term_pruned = Some(filtered);
                    }
                }
            }
        }
        let active_base = term_pruned.as_ref().unwrap_or(active_base);

        let all_in_p3d = self
            .structure_vault()
            .is_some_and(|p3d| p3d.has_packed_residues())
            && self.p3d_join_bitmaps().is_some_and(|j| {
                active_base.len() <= j.acc_matches.len() && active_base.is_subset(&j.acc_matches)
            });
        if !all_in_p3d && active_base.len() > MAX_EXACT_BIOPHYSICS_CANDIDATES {
            return Ok(self.eval_centroid_motif_fallback(Some(active_base), motif_preds));
        }
        let _zones_guard = (!all_in_p3d && active_base.len() >= 4096).then(|| {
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
                        motif_preds,
                        all_in_p3d,
                    )
                })
                .try_reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    Ok(a)
                });
        }
        self.eval_exact_member_motif_iter(active_base.iter().peekable(), motif_preds, all_in_p3d)
    }

    fn eval_exact_member_motif_iter<I: Iterator<Item = u32>>(
        &self,
        mut iter: std::iter::Peekable<I>,
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
        all_in_p3d: bool,
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let mut out = RoaringBitmap::new();
        let (mut run_start, mut run_end) = (0u32, 0u32);
        let min_positive_len = min_positive_motif_len(motif_preds);
        let view = reader.index_view();
        let (seq_dir, arena) = (view.seq_dir(), view.centroid_aa_arena());
        let p3d_bridge = self
            .structure_vault()
            .and_then(|p3d| Some((p3d.packed_residue_table()?, self.p3d_join_bitmaps()?)));
        let prefer_p3d_first = p3d_bridge.is_some() && (all_in_p3d || view.num_clusters() > 65_536);
        let mut scratch = MemberMotifChunkScratch::new();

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
            let Some((cluster_id, cluster_meta)) =
                view.cluster_id_for_seq_from(seq_id, scratch.cursor_cluster_idx)
            else {
                continue;
            };
            scratch.cursor_cluster_idx = cluster_id.get() as usize;
            let Some((entry, role)) = view.resolve_cluster_member(&cluster_meta, seq_id) else {
                continue;
            };
            if entry.seq_len < min_positive_len {
                continue;
            }
            let matched = match role {
                ClusterMemberRole::Centroid => evaluate_centroid_motif_hit(
                    &view,
                    arena,
                    cluster_id,
                    cluster_meta.centroid_len,
                    motif_preds,
                ),
                ClusterMemberRole::DeltaRecord { .. } => {
                    let ctx = DeltaFastPathContext {
                        view: &view,
                        arena,
                        cluster_id,
                        centroid_len: cluster_meta.centroid_len,
                        member_zone: seq_dir
                            .member_edit_zone(seq_id, cluster_id, cluster_meta.first_seq_id)
                            .unwrap_or(EditZoneMask::ALL),
                        p3d_bridge: p3d_bridge.as_ref(),
                        all_in_p3d,
                        seq_id,
                        min_positive_len,
                        motif_preds,
                    };
                    let target = pvault_storage::reader::ResolvedMemberDecodeTarget {
                        cluster_id,
                        cluster_meta: &cluster_meta,
                        entry: &entry,
                        role,
                        has_more_in_cluster: iter
                            .peek()
                            .is_some_and(|&n| cluster_meta.seq_id_range().contains(&n)),
                    };
                    scratch.eval_delta_member(reader, &ctx, target)?
                }
            };
            if matched {
                append_run_id(&mut out, &mut run_start, &mut run_end, raw_id);
            }
        }
        if run_start < run_end {
            flush_run_ids(&mut out, run_start, run_end);
        }
        Ok(out)
    }
}

struct MemberMotifChunkScratch {
    cursor_join_idx: usize,
    cursor_cluster_idx: usize,
    seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)>,
    centroid_zone_cache: Option<(ClusterId, Vec<Vec<EditZoneMask>>, bool)>,
    centroid_aa_scratch: Vec<Residue>,
    seq_scratch: Vec<Residue>,
}

impl MemberMotifChunkScratch {
    fn new() -> Self {
        Self {
            cursor_join_idx: 0,
            cursor_cluster_idx: 0,
            seq_cluster_cache: None,
            centroid_zone_cache: None,
            centroid_aa_scratch: Vec::with_capacity(512),
            seq_scratch: Vec::with_capacity(512),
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

struct DeltaFastPathContext<'a> {
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    arena: &'a [u8],
    cluster_id: ClusterId,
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
    centroid_zone_cache: &mut Option<(ClusterId, Vec<Vec<EditZoneMask>>, bool)>,
    seq_scratch: &mut Vec<Residue>,
) -> Option<bool> {
    resolve_centroid_zone_cache(
        ctx.view,
        ctx.arena,
        ctx.cluster_id,
        ctx.centroid_len,
        ctx.motif_preds,
        centroid_aa_scratch,
        centroid_zone_cache,
    )
    .and_then(|(s, ok)| evaluate_member_via_edit_zones(ctx.member_zone, s, ok, ctx.motif_preds))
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
    view: &pvault_storage::format::PinnedIndexView<'_>,
    arena: &[u8],
    cluster_id: ClusterId,
    centroid_len: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> bool {
    let Some(off) = view.canonical_seq_offset(cluster_id) else {
        return false;
    };
    let Ok(off_usize) = usize::try_from(off) else {
        return false;
    };
    let aa_bytes = packed_5bit_byte_len(centroid_len as usize);
    arena
        .get(off_usize..off_usize + aa_bytes)
        .is_some_and(|aa_slice| matches_packed_motifs(aa_slice, centroid_len, motif_preds))
}

#[inline]
fn resolve_centroid_zone_cache<'a>(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    arena: &[u8],
    cluster_id: ClusterId,
    centroid_len: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
    centroid_aa_scratch: &mut Vec<Residue>,
    cache: &'a mut Option<(ClusterId, Vec<Vec<EditZoneMask>>, bool)>,
) -> Option<(&'a [Vec<EditZoneMask>], bool)> {
    if cache
        .as_ref()
        .is_none_or(|(cached_cid, _, _)| *cached_cid != cluster_id)
    {
        let len_usize = usize::from(centroid_len);
        let off = usize::try_from(view.canonical_seq_offset(cluster_id)?).ok()?;
        let aa_bytes = packed_5bit_byte_len(len_usize);
        let aa_slice = arena.get(off..off + aa_bytes)?;
        if !unpack_residues_5bit_into(aa_slice, len_usize, centroid_aa_scratch) {
            return None;
        }
        let mut masks = Vec::with_capacity(motif_preds.len());
        let mut all_ok = true;
        for &(pat, pol) in motif_preds {
            let spans = pat.find_all_spans(centroid_aa_scratch);
            let is_hit = !spans.is_empty();
            if !pol.apply(is_hit) {
                all_ok = false;
            }
            let zone_list: Vec<EditZoneMask> = spans
                .into_iter()
                .map(|s| {
                    EditZoneMask::from_col_span(
                        (s.start_pos.get() - 1) as usize,
                        (s.end_pos.get() - 1) as usize,
                        len_usize,
                    )
                })
                .collect();
            masks.push(zone_list);
        }
        *cache = Some((cluster_id, masks, all_ok));
    }
    let (_, masks, all_ok) = cache.as_ref()?;
    Some((masks.as_slice(), *all_ok))
}

#[inline]
fn evaluate_member_via_edit_zones(
    member_zone: EditZoneMask,
    span_masks_per_pred: &[Vec<EditZoneMask>],
    centroid_all_ok: bool,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> Option<bool> {
    if member_zone.is_unmodified() {
        return Some(centroid_all_ok);
    }
    let mut all_proven_true = true;
    for (zone_list, &(_, pol)) in span_masks_per_pred.iter().zip(motif_preds.iter()) {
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
