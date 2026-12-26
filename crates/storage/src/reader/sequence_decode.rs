//! Centroid Arena Unpacking, rANS Delta Decoding, and Transitive `.a3m` Projection (`pvault_storage::reader::sequence_decode`).

use super::VaultReader;
use crate::backend::VaultStorage;
use pvault_codec::delta_codec::{
    DeltaDecodeContext, MemberMotifDecodeOutcome, decode_record_to_sequence_and_span_with_lut_into,
    decode_record_to_sequence_or_preserve_span_with_lut_into,
    decode_record_to_sequence_with_lut_into,
    decode_record_to_transitive_query_a3m_sliced_with_lut_into,
    decode_record_to_transitive_query_a3m_with_lut_into,
};
use pvault_core::delta::{transcode_to_a3m, transcode_to_a3m_into};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::types::{
    AlignedCoreSpan, ByteExtent, ClusterId, ClusterMemberRole, EmittedRowSpan, EntropyBin,
    InsertJunction, QueryCol, QueryColSpan0, RawClusterMeta, RawSeqEntry, Residue, SeqId,
    SequenceDelta,
};

/// Unpacked 1D centroid profile from Section 3 (`CentroidArena`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CentroidProfile {
    pub residues: Vec<Residue>,
    pub entropy_bins: Vec<EntropyBin>,
}

/// Reconstructed `.a3m` Multiple Sequence Alignment row for a cluster member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedA3mRow {
    pub seq_id: SeqId,
    pub a3m_ascii: Vec<u8>,
}

impl AlignedA3mRow {
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.a3m_ascii).unwrap_or("")
    }
}

/// Borrowed cluster and query alignment context for zero-intermediate-allocation transitive `.a3m` projection.
#[derive(Copy, Clone, Debug)]
pub struct TransitiveQueryContext<'a> {
    pub cluster_id: ClusterId,
    pub meta: &'a RawClusterMeta,
    pub profile: &'a CentroidProfile,
    pub query: &'a [Residue],
    pub q_to_c: &'a SequenceDelta,
    pub block_bytes: &'a [u8],
}

/// Pre-resolved cluster member metadata and lookahead hint for [`VaultReader::decode_resolved_member_with_cluster_cache`].
#[derive(Copy, Clone, Debug)]
pub struct ResolvedMemberDecodeTarget<'a> {
    pub cluster_id: ClusterId,
    pub cluster_meta: &'a RawClusterMeta,
    pub entry: &'a RawSeqEntry,
    pub role: ClusterMemberRole,
    pub has_more_in_cluster: bool,
}

impl<S: VaultStorage> VaultReader<S> {
    /// Unpacks the 5-bit `CentroidArena` sequence and 2-bit column `EntropyBin` profile for
    /// `cluster_id` into reusable `profile` buffers (`0` heap allocations after warmup).
    pub fn unpack_centroid_profile_into(
        &self,
        cluster_id: ClusterId,
        profile: &mut CentroidProfile,
    ) -> anyhow::Result<()> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid ClusterId {}", cluster_id.get()))?;
        let len = meta.centroid_len as usize;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
        )]
        let offset = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len);

        let arena = view.centroid_aa_arena();
        let aa_slice = arena
            .get(offset..offset + aa_bytes)
            .ok_or_else(|| anyhow::anyhow!("Centroid AA slice out of bounds"))?;
        if !unpack_residues_5bit_into(aa_slice, len, &mut profile.residues) {
            anyhow::bail!("Invalid 5-bit AA in CentroidArena");
        }
        if !view.unpack_centroid_entropy_into(cluster_id, &mut profile.entropy_bins) {
            anyhow::bail!("Centroid entropy slice out of bounds");
        }
        Ok(())
    }

    /// `cluster_id` directly from the pinned Section 3 `CentroidArena` (zero I/O).
    pub fn unpack_centroid_profile(
        &self,
        cluster_id: ClusterId,
    ) -> anyhow::Result<CentroidProfile> {
        let mut profile = CentroidProfile {
            residues: Vec::new(),
            entropy_bins: Vec::new(),
        };
        self.unpack_centroid_profile_into(cluster_id, &mut profile)?;
        Ok(profile)
    }

    /// Returns the `.pvpack` [`ByteExtent`] for a non-centroid cluster member `seq_id`,
    /// or `None` if `seq_id` is a cluster centroid or out of bounds (`INV-PHASE2-PREFETCH-AND-PROJECTION`).
    #[inline]
    #[must_use]
    pub fn member_delta_extent(&self, seq_id: SeqId) -> Option<ByteExtent> {
        let view = self.index_view();
        let cluster_id = view.cluster_id_for_seq(seq_id)?;
        let cluster_meta = view.cluster_meta(cluster_id)?;
        let (_, role) = view.resolve_cluster_member(cluster_id, &cluster_meta, seq_id)?;
        let ClusterMemberRole::DeltaRecord { offset, byte_len } = role else {
            return None;
        };
        let shard = cluster_meta.delta_shard_id()?;
        Some(ByteExtent::new(
            shard,
            cluster_meta.delta_block_offset + offset.as_u64(),
            byte_len,
        ))
    }

    /// Appends exact per-member `.pvpack` [`ByteExtent`]s for non-centroid `seq_ids` into `out`
    /// (`INV-EXACT-MEMBER-PREFETCH-5`), skipping centroids and out-of-bounds IDs so sparse cluster
    /// samplers never over-prefetch unused sibling members from giant clusters.
    pub fn collect_member_delta_extents(&self, seq_ids: &[SeqId], out: &mut Vec<ByteExtent>) {
        if seq_ids.is_empty() {
            return;
        }
        let view = self.index_view();
        out.reserve(seq_ids.len());
        let mut cached_cluster: Option<(ClusterId, RawClusterMeta)> = None;
        for &seq_id in seq_ids {
            let Some(cluster_id) = view.cluster_id_for_seq(seq_id) else {
                continue;
            };
            let meta = match cached_cluster {
                Some((cid, meta)) if cid == cluster_id => meta,
                _ => {
                    let Some(m) = view.cluster_meta(cluster_id) else {
                        continue;
                    };
                    cached_cluster = Some((cluster_id, m));
                    m
                }
            };
            let Some((_, ClusterMemberRole::DeltaRecord { offset, byte_len })) =
                view.resolve_cluster_member(cluster_id, &meta, seq_id)
            else {
                continue;
            };
            if let Some(shard) = meta.delta_shard_id() {
                out.push(ByteExtent::new(
                    shard,
                    meta.delta_block_offset + offset.as_u64(),
                    byte_len,
                ));
            }
        }
    }

    /// Prefetches exact per-member `.pvpack` delta extents for `seq_ids` via coalesced batched
    /// `MADV_WILLNEED` (`INV-EXACT-MEMBER-PREFETCH-5`).
    pub fn prefetch_member_deltas(&self, seq_ids: &[SeqId]) {
        if seq_ids.is_empty() {
            return;
        }
        let mut extents = Vec::with_capacity(seq_ids.len());
        self.collect_member_delta_extents(seq_ids, &mut extents);
        if !extents.is_empty() {
            self.storage.advise_willneed_extents(&extents);
        }
    }

    /// Decodes a single sequence `SeqId` using the 3-stage `Plan -> Fetch -> Decode` pipeline.
    pub fn decode_sequence(&self, seq_id: SeqId) -> anyhow::Result<Vec<Residue>> {
        self.decode_sequence_and_aligned_span(seq_id)
            .map(|(residues, _)| residues)
    }

    /// Decodes a single sequence `SeqId` together with its $O(1)$ [`AlignedCoreSpan`]
    /// (`1..=seq_len` on centroids/singletons, `n_prefix_len + 1 ..= seq_len - c_suffix_len`
    /// on non-centroid `PVPACK11` frames) in a single forward pass with `0` extra `.pvpack` reads.
    pub fn decode_sequence_and_aligned_span(
        &self,
        seq_id: SeqId,
    ) -> anyhow::Result<(Vec<Residue>, AlignedCoreSpan)> {
        let view = self.index_view();
        let cluster_id = view
            .cluster_id_for_seq(seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let cluster_meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterMeta missing"))?;
        let (entry, role) = view
            .resolve_cluster_member(cluster_id, &cluster_meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("Member {} resolution failed", seq_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;

        let ClusterMemberRole::DeltaRecord { offset, byte_len } = role else {
            return Ok((
                profile.residues,
                AlignedCoreSpan::full_length(entry.seq_len),
            ));
        };

        let shard = cluster_meta
            .delta_shard_id()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId"))?;
        let extent = ByteExtent::new(
            shard,
            cluster_meta.delta_block_offset + offset.as_u64(),
            byte_len,
        );

        let ctx = DeltaDecodeContext {
            tables: &view.header().global_rans_cdfs,
            luts: &self.decode_luts,
            centroid: &profile.residues,
            col_entropy_bins: &profile.entropy_bins,
            pct_id_to_centroid: entry.pct_id_to_centroid,
        };
        let mut out = Vec::with_capacity(entry.seq_len as usize);
        let span = if let Some(record_slice) = self.storage.borrow_extent(extent)? {
            decode_record_to_sequence_and_span_with_lut_into(
                &ctx,
                record_slice,
                entry.seq_len,
                &mut out,
            )?
        } else {
            let record_bytes = self.storage.fetch_extent(extent)?;
            decode_record_to_sequence_and_span_with_lut_into(
                &ctx,
                &record_bytes,
                entry.seq_len,
                &mut out,
            )?
        };
        Ok((out, span))
    }

    #[inline]
    fn ensure_cluster_profile_cached<'a>(
        &self,
        cluster_id: ClusterId,
        current_cluster: &'a mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
    ) -> anyhow::Result<&'a mut (ClusterId, CentroidProfile, bytes::Bytes)> {
        if let Some((cid, profile, block_bytes)) = current_cluster {
            if *cid != cluster_id {
                self.unpack_centroid_profile_into(cluster_id, profile)?;
                *cid = cluster_id;
                *block_bytes = bytes::Bytes::new();
            }
        } else {
            let profile = self.unpack_centroid_profile(cluster_id)?;
            *current_cluster = Some((cluster_id, profile, bytes::Bytes::new()));
        }
        current_cluster
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Cluster cache unexpectedly empty"))
    }

    #[inline]
    fn decode_record_slice_with_optional_span(
        ctx: &DeltaDecodeContext<'_>,
        rec: &[u8],
        centroid_span_0based: Option<(usize, usize)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<MemberMotifDecodeOutcome> {
        if let Some(span) = centroid_span_0based {
            decode_record_to_sequence_or_preserve_span_with_lut_into(ctx, rec, span, out_residues)
        } else {
            decode_record_to_sequence_with_lut_into(ctx, rec, out_residues)?;
            Ok(MemberMotifDecodeOutcome::DecodedFullSequence)
        }
    }

    fn decode_resolved_member_inner(
        &self,
        target: ResolvedMemberDecodeTarget<'_>,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        centroid_span_0based: Option<(usize, usize)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<MemberMotifDecodeOutcome> {
        let cluster_meta = target.cluster_meta;
        let entry = target.entry;
        let role = target.role;
        let has_more_in_cluster = target.has_more_in_cluster;
        let (_, profile, block_bytes) = current_cluster
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Cluster cache unexpectedly empty"))?;

        out_residues.clear();
        match role {
            ClusterMemberRole::Centroid => {
                if centroid_span_0based.is_some() {
                    Ok(MemberMotifDecodeOutcome::PreservedCentroidMatch)
                } else {
                    out_residues.extend_from_slice(&profile.residues);
                    Ok(MemberMotifDecodeOutcome::DecodedFullSequence)
                }
            }
            ClusterMemberRole::DeltaRecord { offset, byte_len } => {
                out_residues.reserve(entry.seq_len as usize);
                let ctx = DeltaDecodeContext {
                    tables: &self.header().global_rans_cdfs,
                    luts: &self.decode_luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let shard = cluster_meta
                    .delta_shard_id()
                    .ok_or_else(|| anyhow::anyhow!("Invalid ShardId"))?;
                let record_extent = ByteExtent::new(
                    shard,
                    cluster_meta.delta_block_offset + offset.as_u64(),
                    byte_len,
                );
                if let Some(record_slice) = self.storage.borrow_extent(record_extent)? {
                    Self::decode_record_slice_with_optional_span(
                        &ctx,
                        record_slice,
                        centroid_span_0based,
                        out_residues,
                    )
                } else if block_bytes.is_empty() && !has_more_in_cluster {
                    let record_bytes = self.storage.fetch_extent(record_extent)?;
                    Self::decode_record_slice_with_optional_span(
                        &ctx,
                        &record_bytes,
                        centroid_span_0based,
                        out_residues,
                    )
                } else {
                    if block_bytes.is_empty() {
                        let extent = cluster_meta
                            .delta_extent()
                            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                        *block_bytes = self.storage.fetch_extent(extent)?;
                    }
                    let rec = role
                        .slice_from_block(block_bytes)
                        .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                    Self::decode_record_slice_with_optional_span(
                        &ctx,
                        rec,
                        centroid_span_0based,
                        out_residues,
                    )
                }
            }
        }
    }

    /// Decodes a pre-resolved cluster member `(cluster_id, cluster_meta, entry, role)` into reusable
    /// `out_residues`, reusing `CentroidProfile` allocations in place across cluster transitions.
    ///
    /// When `target.has_more_in_cluster` is `false` and the cluster's delta block is not yet cached, fetches
    /// only the single member's record extent rather than the full cluster delta block.
    pub fn decode_resolved_member_with_cluster_cache(
        &self,
        target: ResolvedMemberDecodeTarget<'_>,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<()> {
        let _ = self.ensure_cluster_profile_cached(target.cluster_id, current_cluster)?;
        let _ = self.decode_resolved_member_inner(target, current_cluster, None, out_residues)?;
        Ok(())
    }

    /// Single-pass centroid-span-aware variant of [`Self::decode_resolved_member_with_cluster_cache`] (`B4`).
    ///
    /// Lazily resolves and caches `resolve_centroid_span(&profile.residues)` once per `cluster_id`
    /// in `centroid_span_cache`, and short-circuits rANS decoding with [`MemberMotifDecodeOutcome::PreservedCentroidMatch`]
    /// whenever the member preserves the centroid's positive unanchored match interval verbatim.
    pub fn decode_resolved_member_or_preserve_span_with_cluster_cache(
        &self,
        target: ResolvedMemberDecodeTarget<'_>,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        centroid_span_cache: &mut Option<(ClusterId, Option<(usize, usize)>)>,
        resolve_centroid_span: impl FnOnce(&[Residue]) -> Option<(usize, usize)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<MemberMotifDecodeOutcome> {
        let cluster_id = target.cluster_id;
        let (_, profile, _) = self.ensure_cluster_profile_cached(cluster_id, current_cluster)?;
        let span = match *centroid_span_cache {
            Some((cid, cached_span)) if cid == cluster_id => cached_span,
            _ => {
                let s = resolve_centroid_span(&profile.residues);
                *centroid_span_cache = Some((cluster_id, s));
                s
            }
        };
        self.decode_resolved_member_inner(target, current_cluster, span, out_residues)
    }

    /// Decodes a sequence `SeqId` into reusable `out_residues` while caching the active cluster's
    /// [`CentroidProfile`] and coalesced Section 5 delta block across contiguous ascending `SeqId`s.
    pub fn decode_sequence_with_cluster_cache(
        &self,
        seq_id: SeqId,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<()> {
        let view = self.index_view();
        let start_idx = current_cluster
            .as_ref()
            .map_or(0, |(cid, _, _)| cid.get() as usize);
        let (cluster_id, cluster_meta) = view
            .cluster_id_for_seq_from(seq_id, start_idx)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let (entry, role) = view
            .resolve_cluster_member(cluster_id, &cluster_meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("Member {} resolution failed", seq_id.get()))?;
        self.decode_resolved_member_with_cluster_cache(
            ResolvedMemberDecodeTarget {
                cluster_id,
                cluster_meta: &cluster_meta,
                entry: &entry,
                role,
                has_more_in_cluster: true,
            },
            current_cluster,
            out_residues,
        )
    }

    /// Single-member transitive MSA projection into a caller-supplied `out` buffer:
    /// Resolves `seq_id` inside `tctx.meta`, streams `Delta(C_k -> S_i)` from `tctx.block_bytes`
    /// (or reuses `tctx.q_to_c` when `seq_id` is the centroid), and fuses
    /// `Delta(Q -> C_k) o Delta(C_k -> S_i)` directly into `.a3m` ASCII bytes (optionally sliced to
    /// `cols`) in a single pass with zero intermediate `SequenceDelta` or `Vec<u8>` allocations,
    /// returning `(AlignedCoreSpan, EmittedRowSpan)` with `0` extra `.pvpack` reads (`INV-A3M-SPAN-BIJECTION-1`).
    pub fn project_member_to_query_a3m_into(
        &self,
        tctx: &TransitiveQueryContext<'_>,
        seq_id: SeqId,
        cols: Option<QueryColSpan0>,
        out: &mut Vec<u8>,
    ) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
        let view = self.index_view();
        let (entry, role) = view
            .resolve_cluster_member(tctx.cluster_id, tctx.meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        if matches!(role, ClusterMemberRole::Centroid) {
            let aligned_span = AlignedCoreSpan::full_length(entry.seq_len);
            let row_span = match cols {
                None => {
                    let prev_len = out.len();
                    transcode_to_a3m_into(tctx.query, tctx.q_to_c, out)?;
                    let emitted = out[prev_len..]
                        .iter()
                        .filter(|&&b| b != b'-' && b != b'.')
                        .count();
                    if emitted == 0 {
                        EmittedRowSpan::EMPTY
                    } else {
                        EmittedRowSpan {
                            member_start_1based: 1,
                            emitted_non_gap_len: u16::try_from(emitted).unwrap_or(u16::MAX),
                        }
                    }
                }
                Some(win) => {
                    let full = transcode_to_a3m(tctx.query, tctx.q_to_c)?;
                    slice_a3m_window_into(&full, win, out)
                }
            };
            return Ok((aligned_span, row_span));
        }
        let rec = role
            .slice_from_block(tctx.block_bytes)
            .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
        let ctx = DeltaDecodeContext::new(
            &self.header().global_rans_cdfs,
            &self.decode_luts,
            &tctx.profile.residues,
            &tctx.profile.entropy_bins,
            entry.pct_id_to_centroid,
        );
        match cols {
            Some(win) => decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                &ctx,
                rec,
                entry.seq_len,
                tctx.query.len(),
                tctx.q_to_c,
                win,
                out,
            ),
            None => decode_record_to_transitive_query_a3m_with_lut_into(
                &ctx,
                rec,
                entry.seq_len,
                tctx.query.len(),
                tctx.q_to_c,
                out,
            ),
        }
    }

    /// Decodes a single cluster member's full amino-acid sequence into `out` using an existing
    /// `TransitiveQueryContext` (`block_bytes` + `profile`) with zero redundant extent I/O (`INV-CF-EXPANDALN-RESCUE-1`).
    pub fn decode_cluster_member_residues_into(
        &self,
        tctx: &TransitiveQueryContext<'_>,
        seq_id: SeqId,
        out: &mut Vec<Residue>,
    ) -> anyhow::Result<()> {
        let view = self.index_view();
        let (entry, role) = view
            .resolve_cluster_member(tctx.cluster_id, tctx.meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        out.clear();
        if matches!(role, ClusterMemberRole::Centroid) {
            out.extend_from_slice(&tctx.profile.residues);
            return Ok(());
        }
        let rec = role
            .slice_from_block(tctx.block_bytes)
            .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
        let ctx = DeltaDecodeContext::new(
            &self.header().global_rans_cdfs,
            &self.decode_luts,
            &tctx.profile.residues,
            &tctx.profile.entropy_bins,
            entry.pct_id_to_centroid,
        );
        out.reserve(entry.seq_len as usize);
        let _ = decode_record_to_sequence_and_span_with_lut_into(&ctx, rec, entry.seq_len, out)?;
        Ok(())
    }
}

fn slice_a3m_window_into(
    a3m_ascii: &[u8],
    cols: QueryColSpan0,
    out: &mut Vec<u8>,
) -> EmittedRowSpan {
    let start = cols.start().as_usize();
    let end = usize::from(cols.end_exclusive());
    if start >= end {
        return EmittedRowSpan::EMPTY;
    }
    let mut ref_col = 0usize;
    let mut pre_window_residues = 0usize;
    let mut emitted_residues = 0usize;
    for &b in a3m_ascii {
        let is_res = b != b'-' && b != b'.';
        if b.is_ascii_lowercase() {
            if InsertJunction::<QueryCol>::from_emitted_match_cols(ref_col)
                .is_some_and(|j| j.in_half_open_window(start, end))
            {
                out.push(b);
                if is_res {
                    emitted_residues += 1;
                }
            } else if ref_col <= start && is_res {
                pre_window_residues += 1;
            }
        } else {
            if ref_col >= start && ref_col < end {
                out.push(b);
                if is_res {
                    emitted_residues += 1;
                }
            } else if ref_col < start && is_res {
                pre_window_residues += 1;
            }
            ref_col += 1;
            if ref_col > end {
                break;
            }
        }
    }
    if emitted_residues == 0 {
        EmittedRowSpan::EMPTY
    } else {
        EmittedRowSpan {
            member_start_1based: u16::try_from(pre_window_residues.saturating_add(1))
                .unwrap_or(u16::MAX),
            emitted_non_gap_len: u16::try_from(emitted_residues).unwrap_or(u16::MAX),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_a3m_window_preserves_leading_i0_insertions_at_origin() -> anyhow::Result<()> {
        let span =
            |s: u16, l: u16| QueryColSpan0::from_raw(s, l).ok_or_else(|| anyhow::anyhow!("span"));
        let full = b"gmkACdeF";
        let mut out = Vec::new();

        let s0 = slice_a3m_window_into(full, span(0, 3)?, &mut out);
        assert_eq!(out, b"gmkACdeF");
        assert_eq!(
            s0,
            EmittedRowSpan {
                member_start_1based: 1,
                emitted_non_gap_len: 8,
            }
        );

        out.clear();
        let s1 = slice_a3m_window_into(full, span(0, 2)?, &mut out);
        assert_eq!(out, b"gmkACde");
        assert_eq!(
            s1,
            EmittedRowSpan {
                member_start_1based: 1,
                emitted_non_gap_len: 7,
            }
        );

        out.clear();
        let s2 = slice_a3m_window_into(full, span(1, 2)?, &mut out);
        assert_eq!(out, b"CdeF");
        assert_eq!(
            s2,
            EmittedRowSpan {
                member_start_1based: 5,
                emitted_non_gap_len: 4,
            }
        );
        Ok(())
    }
}
