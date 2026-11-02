//! Centroid Arena Unpacking, rANS Delta Decoding, and Transitive `.a3m` Projection (`pvault_storage::reader::sequence_decode`).

use super::VaultReader;
use crate::backend::VaultStorage;
use pvault_codec::delta_codec::{
    DeltaDecodeContext, MemberMotifDecodeOutcome, decode_record_to_a3m_with_lut_into,
    decode_record_to_aa_composition_with_lut,
    decode_record_to_sequence_or_preserve_span_with_lut_into,
    decode_record_to_sequence_with_lut_into,
    decode_record_to_transitive_query_a3m_sliced_with_lut_into,
    decode_record_to_transitive_query_a3m_with_lut_into,
};
use pvault_core::biophysics::AaComposition;
use pvault_core::delta::{transcode_to_a3m, transcode_to_a3m_into};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{
    ByteExtent, ClusterId, ClusterMemberRole, ColumnWindow, EntropyBin, RawClusterMeta,
    RawSeqEntry, Residue, SeqId, SequenceDelta,
};
use rayon::prelude::*;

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

    /// Decodes a single sequence `SeqId` using the 3-stage `Plan -> Fetch -> Decode` pipeline.
    pub fn decode_sequence(&self, seq_id: SeqId) -> anyhow::Result<Vec<Residue>> {
        let view = self.index_view();
        let cluster_id = view
            .cluster_id_for_seq(seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let cluster_meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterMeta missing"))?;
        let (entry, role) = view
            .resolve_cluster_member_with_id(cluster_id, &cluster_meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("Member {} resolution failed", seq_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;

        let ClusterMemberRole::DeltaRecord { offset, byte_len } = role else {
            return Ok(profile.residues);
        };

        let shard = cluster_meta
            .delta_shard_id()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId"))?;
        let extent = ByteExtent::new(
            shard,
            cluster_meta.delta_block_offset + offset.as_u64(),
            u32::from(byte_len),
        );

        let ctx = DeltaDecodeContext {
            tables: &view.header().global_rans_cdfs,
            luts: &self.decode_luts,
            centroid: &profile.residues,
            col_entropy_bins: &profile.entropy_bins,
            pct_id_to_centroid: entry.pct_id_to_centroid,
        };
        let mut out = Vec::with_capacity(entry.seq_len as usize);
        if let Some(record_slice) = self.storage.borrow_extent(extent)? {
            decode_record_to_sequence_with_lut_into(&ctx, record_slice, &mut out)?;
        } else {
            let record_bytes = self.storage.fetch_extent(extent)?;
            decode_record_to_sequence_with_lut_into(&ctx, &record_bytes, &mut out)?;
        }
        Ok(out)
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
        let view = self.index_view();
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
                    tables: &view.header().global_rans_cdfs,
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
                    u32::from(byte_len),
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
            .resolve_cluster_member_with_id(cluster_id, &cluster_meta, seq_id)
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

    /// Computes the 20-amino-acid composition [`AaComposition`] of `cluster_id`'s centroid directly
    /// from the pinned Section 3 `CentroidArena` (zero I/O), reusing `scratch` to avoid heap allocation.
    pub fn unpack_centroid_aa_composition_into(
        &self,
        cluster_id: ClusterId,
        scratch: &mut Vec<Residue>,
    ) -> anyhow::Result<AaComposition> {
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
        let aa_slice = view
            .centroid_aa_arena()
            .get(offset..offset + aa_bytes)
            .ok_or_else(|| anyhow::anyhow!("Centroid AA slice out of bounds"))?;
        if !unpack_residues_5bit_into(aa_slice, len, scratch) {
            anyhow::bail!("Invalid 5-bit AA in CentroidArena");
        }
        Ok(AaComposition::from_residues(scratch))
    }

    /// Decodes a sequence `SeqId`'s 20-amino-acid composition [`AaComposition`] in $O(\Delta)$ time
    /// without materializing the member `Vec<Residue>`, caching the active cluster's
    /// [`CentroidProfile`], centroid [`AaComposition`], and coalesced Section 5 delta block across
    /// contiguous ascending `SeqId`s.
    pub fn decode_aa_composition_with_cluster_cache(
        &self,
        seq_id: SeqId,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, AaComposition, bytes::Bytes)>,
    ) -> anyhow::Result<AaComposition> {
        let view = self.index_view();
        let cluster_id = view
            .cluster_id_for_seq(seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let cluster_meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterMeta missing"))?;
        let (entry, role) = view
            .resolve_cluster_member_with_id(cluster_id, &cluster_meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("Member {} resolution failed", seq_id.get()))?;

        if current_cluster
            .as_ref()
            .is_none_or(|(cid, _, _, _)| *cid != cluster_id)
        {
            let profile = self.unpack_centroid_profile(cluster_id)?;
            let centroid_comp = AaComposition::from_residues(&profile.residues);
            *current_cluster = Some((cluster_id, profile, centroid_comp, bytes::Bytes::new()));
        }
        let (_, profile, centroid_comp, block_bytes) = current_cluster
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Cluster cache unexpectedly empty"))?;

        match role {
            ClusterMemberRole::Centroid => Ok(*centroid_comp),
            ClusterMemberRole::DeltaRecord { .. } => {
                if block_bytes.is_empty() {
                    let extent = cluster_meta
                        .delta_extent()
                        .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                    *block_bytes = self.storage.fetch_extent(extent)?;
                }
                let rec = role
                    .slice_from_block(block_bytes)
                    .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: &self.decode_luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                decode_record_to_aa_composition_with_lut(&ctx, *centroid_comp, rec)
            }
        }
    }

    /// Reconstructs all member sequences in `cluster_id` in **at most 1 contiguous byte-range read**,
    /// decoding members in parallel via `rayon`.
    pub fn reconstruct_cluster_sequences(
        &self,
        cluster_id: ClusterId,
    ) -> anyhow::Result<Vec<(SeqId, Vec<Residue>)>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        let owned_block;
        let block_bytes: &[u8] = if let Some(slice) = self.storage.borrow_extent(extent)? {
            slice
        } else {
            owned_block = self.storage.fetch_extent(extent)?;
            &owned_block
        };

        let first_id = meta.first_seq_id;
        let count = meta.member_count;
        let tables = &view.header().global_rans_cdfs;
        let luts = &*self.decode_luts;

        (0..count)
            .into_par_iter()
            .with_min_len(64)
            .map(|m_idx| {
                let raw_id = first_id + m_idx;
                let seq_id =
                    SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
                let (entry, role) = view
                    .resolve_cluster_member_with_id(cluster_id, &meta, seq_id)
                    .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;
                let Some(rec) = role.slice_from_block(block_bytes) else {
                    return Ok((seq_id, profile.residues.clone()));
                };
                let ctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let mut seq = Vec::with_capacity(entry.seq_len as usize);
                decode_record_to_sequence_with_lut_into(&ctx, rec, &mut seq)?;
                Ok((seq_id, seq))
            })
            .collect()
    }

    /// Reconstructs the complete intra-cluster `.a3m` MSA for `cluster_id` in **1 contiguous byte-range read**
    /// and zero dynamic programming, with optional zero-I/O `min_pct_id` and `min_cov`
    /// diversity filtering via `RawSeqEntry`.
    pub fn reconstruct_cluster_a3m(
        &self,
        cluster_id: ClusterId,
        min_pct_id: u8,
        min_cov: u8,
    ) -> anyhow::Result<Vec<AlignedA3mRow>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        let owned_block;
        let block_bytes: &[u8] = if let Some(slice) = self.storage.borrow_extent(extent)? {
            slice
        } else {
            owned_block = self.storage.fetch_extent(extent)?;
            &owned_block
        };

        let first_id = meta.first_seq_id;
        let count = meta.member_count;
        let tables = &view.header().global_rans_cdfs;
        let luts = &*self.decode_luts;

        (0..count)
            .into_par_iter()
            .with_min_len(64)
            .filter_map(|m_idx| {
                let raw_id = first_id + m_idx;
                let seq_id = SeqId::new(raw_id)?;
                let entry = view.seq_entry_in_cluster(cluster_id, first_id, seq_id)?;
                if m_idx > 0
                    && (entry.pct_id_to_centroid < min_pct_id || entry.cov_to_centroid < min_cov)
                {
                    return None;
                }
                Some(raw_id)
            })
            .map(|raw_id| {
                let seq_id =
                    SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
                let (entry, role) = view
                    .resolve_cluster_member_with_id(cluster_id, &meta, seq_id)
                    .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;
                let Some(rec) = role.slice_from_block(block_bytes) else {
                    let mut a3m_ascii = Vec::with_capacity(profile.residues.len());
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_ascii,
                        &profile.residues,
                    );
                    return Ok(AlignedA3mRow { seq_id, a3m_ascii });
                };
                let ctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let mut a3m_ascii = Vec::with_capacity(profile.residues.len() + 8);
                decode_record_to_a3m_with_lut_into(&ctx, rec, &mut a3m_ascii)?;
                Ok(AlignedA3mRow { seq_id, a3m_ascii })
            })
            .collect()
    }

    /// Single-member transitive MSA projection into a caller-supplied `out` buffer:
    /// Resolves `seq_id` inside `tctx.meta`, streams `Delta(C_k -> S_i)` from `tctx.block_bytes`
    /// (or reuses `tctx.q_to_c` when `seq_id` is the centroid), and fuses
    /// `Delta(Q -> C_k) o Delta(C_k -> S_i)` directly into `.a3m` ASCII bytes (optionally sliced to
    /// `cols`) in a single pass with zero intermediate `SequenceDelta` or `Vec<u8>` allocations.
    pub fn project_member_to_query_a3m_into(
        &self,
        tctx: &TransitiveQueryContext<'_>,
        seq_id: SeqId,
        cols: Option<ColumnWindow>,
        out: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        let view = self.index_view();
        let (entry, role) = view
            .resolve_cluster_member(tctx.meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let Some(rec) = role.slice_from_block(tctx.block_bytes) else {
            return match cols {
                None => transcode_to_a3m_into(tctx.query, tctx.q_to_c, out),
                Some(win) => {
                    let full = transcode_to_a3m(tctx.query, tctx.q_to_c)?;
                    slice_a3m_window_into(&full, win, out);
                    Ok(())
                }
            };
        };
        let ctx = DeltaDecodeContext::new(
            &view.header().global_rans_cdfs,
            &self.decode_luts,
            &tctx.profile.residues,
            &tctx.profile.entropy_bins,
            entry.pct_id_to_centroid,
        );
        match cols {
            Some(win) => decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                &ctx,
                rec,
                tctx.query.len(),
                tctx.q_to_c,
                win,
                out,
            ),
            None => decode_record_to_transitive_query_a3m_with_lut_into(
                &ctx,
                rec,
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
            .resolve_cluster_member(tctx.meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        out.clear();
        let Some(rec) = role.slice_from_block(tctx.block_bytes) else {
            out.extend_from_slice(&tctx.profile.residues);
            return Ok(());
        };
        let ctx = DeltaDecodeContext::new(
            &view.header().global_rans_cdfs,
            &self.decode_luts,
            &tctx.profile.residues,
            &tctx.profile.entropy_bins,
            entry.pct_id_to_centroid,
        );
        out.reserve(entry.seq_len as usize);
        decode_record_to_sequence_with_lut_into(&ctx, rec, out)?;
        Ok(())
    }

    /// Single-member transitive MSA projection:
    /// Resolves `seq_id` inside `meta`, streams `Delta(C_k -> S_i)` from `block_bytes` (or reuses
    /// `q_to_c` when `seq_id` is the centroid), and fuses `Delta(Q -> C_k) o Delta(C_k -> S_i)`
    /// directly into `.a3m` ASCII bytes in a single pass with zero intermediate `SequenceDelta` allocations.
    pub fn project_member_to_query_a3m(
        &self,
        meta: &RawClusterMeta,
        seq_id: SeqId,
        profile: &CentroidProfile,
        query: &[Residue],
        q_to_c: &SequenceDelta,
        block_bytes: &[u8],
    ) -> anyhow::Result<Vec<u8>> {
        let tctx = TransitiveQueryContext {
            meta,
            profile,
            query,
            q_to_c,
            block_bytes,
        };
        let mut out = Vec::with_capacity(query.len() + 16);
        self.project_member_to_query_a3m_into(&tctx, seq_id, None, &mut out)?;
        Ok(out)
    }

    /// Transitive MSA Projection:
    /// Aligns `query` (`Q`) once against `cluster_id`'s Centroid (`C_k`) to obtain `Delta(Q -> C_k)`,
    /// fetches the cluster delta block in 1 I/O operation, and composes `Delta(Q -> C_k) o Delta(C_k -> S_i)`
    /// across all members in parallel in `O(L_Q + L_C + |Delta|)` time without running DP on members!
    pub fn project_transitive_cluster_a3m(
        &self,
        query: &[Residue],
        cluster_id: ClusterId,
    ) -> anyhow::Result<Vec<AlignedA3mRow>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;

        let aln = align_query_to_centroid(query, &profile.residues);
        let q_to_c = &aln.query_to_centroid;

        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        let owned_block;
        let block_bytes: &[u8] = if let Some(slice) = self.storage.borrow_extent(extent)? {
            slice
        } else {
            owned_block = self.storage.fetch_extent(extent)?;
            &owned_block
        };

        let first_id = meta.first_seq_id;
        let count = meta.member_count;

        (0..count)
            .into_par_iter()
            .with_min_len(64)
            .map(|m_idx| {
                let raw_id = first_id + m_idx;
                let seq_id =
                    SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
                let a3m_ascii = self.project_member_to_query_a3m(
                    &meta,
                    seq_id,
                    &profile,
                    query,
                    q_to_c,
                    block_bytes,
                )?;
                Ok(AlignedA3mRow { seq_id, a3m_ascii })
            })
            .collect()
    }
}

fn slice_a3m_window_into(a3m_ascii: &[u8], cols: ColumnWindow, out: &mut Vec<u8>) {
    let start = cols.start.0 as usize;
    let end = usize::from(cols.end_exclusive());
    let mut ref_col = 0usize;
    for &b in a3m_ascii {
        if b.is_ascii_lowercase() {
            if ref_col > start && ref_col <= end {
                out.push(b);
            }
        } else {
            if ref_col >= start && ref_col < end {
                out.push(b);
            }
            ref_col += 1;
            if ref_col > end {
                break;
            }
        }
    }
}
