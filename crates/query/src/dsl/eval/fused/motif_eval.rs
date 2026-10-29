//! Pass 3A exact-member 5-bit PROSITE motif and biophysics evaluators (`pvault_query::dsl::eval::fused::motif_eval`).

use bytes::Bytes;
use pvault_core::biophysics::{BiophysicsMetric, CompiledBiophysPredicate};
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::search::PrositePattern;
use pvault_core::types::{ClusterId, ClusterMemberRole, Residue, SeqId};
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
            if pat.strict_syncmer_anchors().is_empty() {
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

        if active_base.len() > MAX_EXACT_BIOPHYSICS_CANDIDATES {
            return Ok(self.eval_centroid_motif_fallback(Some(active_base), motif_preds));
        }
        if active_base.len() >= 256 {
            let candidates: Vec<u32> = active_base.iter().collect();
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = candidates.len().div_ceil(target_chunks).max(64);
            return candidates
                .par_chunks(chunk_len)
                .map(|chunk| self.eval_exact_member_motif_chunk(chunk, motif_preds))
                .try_reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    Ok(a)
                });
        }
        let candidates: Vec<u32> = active_base.iter().collect();
        self.eval_exact_member_motif_chunk(&candidates, motif_preds)
    }

    #[inline]
    fn try_eval_p3d_motif_fast_path(
        p3d_bridge: Option<(
            &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
            &crate::service::P3dJoinIndex,
        )>,
        seq_id: SeqId,
        min_positive_len: u16,
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
        cursor_join_idx: &mut usize,
        seq_scratch: &mut Vec<Residue>,
    ) -> Option<bool> {
        let (p3d, join_idx) = p3d_bridge?;
        if !join_idx.acc_matches.contains(seq_id.get()) {
            return None;
        }
        let join_entry = join_idx.lookup_anchored_seq_entry_from(seq_id, cursor_join_idx)?;
        if join_entry.slice_len < min_positive_len {
            return Some(false);
        }
        match p3d.resolve_residue_slice(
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

    fn eval_exact_member_motif_chunk(
        &self,
        chunk: &[u32],
        motif_preds: &[(&PrositePattern, PredicatePolarity)],
    ) -> anyhow::Result<RoaringBitmap> {
        let reader = self.reader();
        let mut out = RoaringBitmap::new();
        let mut run_start = 0u32;
        let mut run_end = 0u32;

        let min_positive_len: u16 = motif_preds
            .iter()
            .filter(|(_, pol)| matches!(pol, PredicatePolarity::Positive))
            .map(|(pat, _)| u16::try_from(pat.min_len()).unwrap_or(u16::MAX))
            .max()
            .unwrap_or(0);

        let view = reader.index_view();
        let arena = view.centroid_aa_arena();
        let p3d_bridge = self.structure_vault().and_then(|p3d| {
            if p3d.has_packed_residues() {
                Some((p3d.as_ref(), self.p3d_join_bitmaps()?))
            } else {
                None
            }
        });
        let mut cursor_join_idx = 0usize;
        let mut cursor_cluster_idx = 0usize;
        let mut seq_cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::with_capacity(512);

        for (idx, &raw_id) in chunk.iter().enumerate() {
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let matched = if let Some(p3d_hit) = Self::try_eval_p3d_motif_fast_path(
                p3d_bridge,
                seq_id,
                min_positive_len,
                motif_preds,
                &mut cursor_join_idx,
                &mut seq_scratch,
            ) {
                p3d_hit
            } else {
                let Some((cluster_id, cluster_meta)) =
                    view.cluster_id_for_seq_from(seq_id, cursor_cluster_idx)
                else {
                    continue;
                };
                cursor_cluster_idx = cluster_id.get() as usize;
                let Some((entry, role)) = view.resolve_cluster_member(&cluster_meta, seq_id) else {
                    continue;
                };
                if entry.seq_len < min_positive_len {
                    continue;
                }
                match role {
                    ClusterMemberRole::Centroid => matches_centroid_packed_motifs(
                        &view,
                        arena,
                        cluster_id,
                        cluster_meta.centroid_len,
                        motif_preds,
                    ),
                    ClusterMemberRole::DeltaRecord { .. } => {
                        let has_more_in_cluster = chunk.get(idx + 1).is_some_and(|&next_raw| {
                            cluster_meta.seq_id_range().contains(&next_raw)
                        });
                        reader.decode_resolved_member_with_cluster_cache(
                            pvault_storage::reader::ResolvedMemberDecodeTarget {
                                cluster_id,
                                cluster_meta: &cluster_meta,
                                entry: &entry,
                                role,
                                has_more_in_cluster,
                            },
                            &mut seq_cluster_cache,
                            &mut seq_scratch,
                        )?;
                        motif_preds
                            .iter()
                            .all(|(pat, pol)| pol.apply(pat.is_match(&seq_scratch)))
                    }
                }
            };

            if matched {
                if run_start < run_end && raw_id == run_end {
                    run_end = raw_id.saturating_add(1);
                } else {
                    if run_start < run_end {
                        out.insert_range(run_start..run_end);
                    }
                    run_start = raw_id;
                    run_end = raw_id.saturating_add(1);
                }
            }
        }
        if run_start < run_end {
            out.insert_range(run_start..run_end);
        }
        Ok(out)
    }
}

#[inline]
fn matches_centroid_packed_motifs(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    arena: &[u8],
    cluster_id: ClusterId,
    len: u16,
    motif_preds: &[(&PrositePattern, PredicatePolarity)],
) -> bool {
    let Some(off) = view.canonical_seq_offset(cluster_id) else {
        return false;
    };
    let Ok(off_usize) = usize::try_from(off) else {
        return false;
    };
    let aa_bytes = packed_5bit_byte_len(len as usize);
    arena
        .get(off_usize..off_usize + aa_bytes)
        .is_some_and(|aa_slice| matches_packed_motifs(aa_slice, len, motif_preds))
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
